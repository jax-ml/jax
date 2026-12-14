/* Copyright 2024 The JAX Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "jaxlib/mosaic/dialect/gpu/mosaic_gpu.h"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Conversion/LLVMCommon/MemRefBuilder.h"
#include "mlir/Conversion/LLVMCommon/StructBuilder.h"
#include "mlir/Dialect/Bufferization/IR/BufferizableOpInterface.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/Utils/Utils.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"
#include "mlir/Support/LLVM.h"
#include "xla/tsl/platform/errors.h"

namespace mosaic_gpu {
namespace {

using ::testing::HasSubstr;
using ::testing::UnorderedElementsAre;
using ::testing::status::StatusIs;

template <typename T1, typename T2, typename... Ts>
absl::StatusOr<mlir::func::FuncOp> FromCppFunc(
    mlir::ModuleOp module,
    absl::Status (*f)(mlir::OpBuilder&, mlir::TypedValue<T1>,
                      mlir::TypedValue<T2>, Ts...),
    T1 type1, T2 type2, Ts... varargs) {
  mlir::MLIRContext* context = module->getContext();
  mlir::OpBuilder b(context);
  b.setInsertionPointToEnd(module.getBody());

  auto fn = mlir::func::FuncOp::create(b, b.getUnknownLoc(), "function_wrapper",
                                       b.getFunctionType({type1, type2}, {}));
  fn.addEntryBlock();
  b.setInsertionPointToStart(&fn.front());

  ABSL_RETURN_IF_ERROR(f(b, mlir::cast<mlir::TypedValue<T1>>(fn.getArgument(0)),
                         mlir::cast<mlir::TypedValue<T2>>(fn.getArgument(1)),
                         varargs...));

  mlir::func::ReturnOp::create(b, b.getUnknownLoc());

  if (mlir::failed(mlir::verify(module))) {
    return absl::InternalError("Failed to verify generated module");
  }

  return fn;
}

class MosaicGpuTest : public ::testing::Test {
 public:
  MosaicGpuTest()
      : builder_(&context_),
        module_(mlir::OwningOpRef<mlir::ModuleOp>(
            mlir::ModuleOp::create(builder_.getUnknownLoc(), "module"))) {
    RegisterErrorRecordingHandler();
    context_.loadDialect<mlir::func::FuncDialect, mlir::LLVM::LLVMDialect,
                         mlir::memref::MemRefDialect, MosaicGPUDialect>();
    builder_.setInsertionPointToEnd(module_->getBody());
    mosaic_gpu::DeclareRuntimeFunctions(builder_);
  }

  void ExpectLastErrorContains(std::string_view substring) {
    EXPECT_THAT(last_error_message_, HasSubstr(substring));
  }

 protected:
  mlir::MLIRContext context_;
  mlir::OpBuilder builder_;
  mlir::OwningOpRef<mlir::ModuleOp> module_;
  std::string last_error_message_;

 private:
  void RegisterErrorRecordingHandler() {
    // Make sure to make the context single-threaded to avoid race conditions
    // when recording the last error message.
    context_.disableMultithreading();
    mlir::DiagnosticEngine& diagnostic_engine = context_.getDiagEngine();
    diagnostic_engine.registerHandler([&](mlir::Diagnostic& diagnostic) {
      last_error_message_ = diagnostic.str();
    });
  }
};

TEST_F(MosaicGpuTest, InitTmaDescriptorRequiresSliceShapeHasTheCorrectRank) {
  std::vector<int64_t> shape{1, 2, 3};
  std::vector<int64_t> slice_shape{1, 2};

  mlir::LLVM::LLVMPointerType pointer_type =
      mlir::LLVM::LLVMPointerType::get(&context_);
  mlir::MemRefType memref_type =
      mlir::MemRefType::get(shape, builder_.getF32Type());

  EXPECT_THAT(
      FromCppFunc(*module_, mosaic_gpu::InitTmaDescriptor, pointer_type,
                  memref_type, mlir::ArrayRef<int64_t>(slice_shape)),
      StatusIs(
          absl::StatusCode::kFailedPrecondition,
          HasSubstr(
              "Slice shape should have the same rank as the target tensor")));
}

TEST_F(MosaicGpuTest, InitTmaDescriptorGracefullyRejectsSubByteTypes) {
  std::vector<int64_t> shape{1, 2, 3};
  std::vector<int64_t> slice_shape{1, 2, 3};

  mlir::LLVM::LLVMPointerType pointer_type =
      mlir::LLVM::LLVMPointerType::get(&context_);
  mlir::MemRefType memref_type =
      mlir::MemRefType::get(shape, builder_.getI4Type());

  EXPECT_THAT(FromCppFunc(*module_, mosaic_gpu::InitTmaDescriptor, pointer_type,
                          memref_type, mlir::ArrayRef<int64_t>(slice_shape)),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("Sub-byte types are not yet supported")));
}

TEST_F(MosaicGpuTest, InitTmaDescriptorProducesACallToRuntime) {
  std::vector<int64_t> shape{1, 2, 3};
  std::vector<int64_t> slice_shape{1, 2, 3};

  mlir::LLVM::LLVMPointerType pointer_type =
      mlir::LLVM::LLVMPointerType::get(&context_);
  mlir::MemRefType memref_type =
      mlir::MemRefType::get(shape, builder_.getF32Type());

  absl::StatusOr<mlir::func::FuncOp> fn_or =
      FromCppFunc(*module_, mosaic_gpu::InitTmaDescriptor, pointer_type,
                  memref_type, mlir::ArrayRef<int64_t>(slice_shape));
  ASSERT_OK(fn_or);

  llvm::SmallVector<mlir::func::CallOp> call_ops =
      llvm::to_vector(fn_or->getBlocks().front().getOps<mlir::func::CallOp>());
  EXPECT_EQ(call_ops.size(), 1);
  EXPECT_EQ(call_ops.front().getCallee().str(),
            mosaic_gpu::kRuntimeTmaDescriptorInitializerName);
}

TEST_F(MosaicGpuTest, AsyncLoadWithoutBarrierAllowsZerosOobFillMode) {
  // A barrier-less load lowers to cp.async, which bounds the source size of
  // each transfer and lets the hardware zero-fill the remainder. It therefore
  // honours `zeros` without a barrier, unlike TMA.
  mlir::MemRefType memref_type =
      mlir::MemRefType::get({4, 8}, builder_.getF32Type());
  mlir::Type i32 = builder_.getI32Type();

  auto fn = mlir::func::FuncOp::create(
      builder_, builder_.getUnknownLoc(), "async_load_without_barrier",
      builder_.getFunctionType({memref_type, memref_type, i32, i32}, {}));
  fn.addEntryBlock();

  mlir::OpBuilder::InsertionGuard guard(builder_);
  builder_.setInsertionPointToStart(&fn.front());
  AsyncLoadOp::create(
      builder_, builder_.getUnknownLoc(), /*source=*/fn.getArgument(0),
      /*destination=*/fn.getArgument(1), /*barrier=*/mlir::Value(),
      /*indices=*/mlir::ValueRange{fn.getArgument(2), fn.getArgument(3)},
      /*leader_tracked=*/nullptr, /*predicate=*/mlir::Value(),
      /*gmem_peer_id=*/mlir::Value(),
      /*slice_lengths=*/builder_.getDenseI64ArrayAttr({4, 8}),
      /*collective=*/builder_.getArrayAttr({}),
      /*oob_fill_mode=*/OOBFillMode::kZeros);
  mlir::func::ReturnOp::create(builder_, builder_.getUnknownLoc());

  EXPECT_TRUE(mlir::succeeded(mlir::verify(*module_)));
}

TEST_F(MosaicGpuTest, RuntimeFunctionsAreRegistered) {
  // Deliberately introduce a new module to explicitly register the runtime
  // functions.
  mlir::OwningOpRef<mlir::ModuleOp> module_op =
      mlir::ModuleOp::create(builder_.getUnknownLoc(), "new_module");
  builder_.setInsertionPointToEnd(module_op->getBody());
  mosaic_gpu::DeclareRuntimeFunctions(builder_);

  llvm::SmallVector<mlir::func::FuncOp> func_ops =
      llvm::to_vector(module_op->getBody()->getOps<mlir::func::FuncOp>());
  EXPECT_EQ(func_ops.size(), 1);

  absl::flat_hash_set<std::string> func_names;
  for (mlir::func::FuncOp& func_op : func_ops) {
    func_names.insert(func_op.getSymName().str());
  }

  EXPECT_THAT(
      func_names,
      UnorderedElementsAre(mosaic_gpu::kRuntimeTmaDescriptorInitializerName));
}

}  // anonymous namespace
}  // namespace mosaic_gpu
