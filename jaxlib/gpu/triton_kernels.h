/* Copyright 2023 The JAX Authors.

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

#ifndef JAXLIB_GPU_TRITON_H_
#define JAXLIB_GPU_TRITON_H_

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <variant>
#include <vector>

#include "absl/functional/function_ref.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "jaxlib/gpu/triton.pb.h"
#include "jaxlib/gpu/vendor.h"
#include "xla/ffi/api/kernel_api.h"
#include "xla/ffi/api/kernel_c_api.h"
#include "xla/ffi/ffi.h"
#include "xla/ffi/kernel_registry_ffi.h"
#include "xla/service/custom_call_status.h"

namespace xla::ffi {
struct RecordContext;
}  // namespace xla::ffi

namespace jax::JAX_GPU_NAMESPACE {

void TritonKernelCall(gpuStream_t stream, void** buffers, const char* opaque,
                      size_t opaque_len, XlaCustomCallStatus* status);

XLA_FFI_DECLARE_HANDLER_SYMBOL(kTritonKernelCallFfi);
XLA_FFI_DECLARE_HANDLER_SYMBOL(kTritonKernelCallFfiInitialize);
XLA_FFI_DECLARE_HANDLER_SYMBOL(kTritonKernelCallFfiInstantiate);
XLA_FFI_DECLARE_HANDLER_SYMBOL(kTritonKernelCallFfiPrepare);
XLA_FFI_DECLARE_HANDLER_SYMBOL(kTritonKernelCallFfiRecord);

class ModuleImage;
class KernelCall;

// The result of the instantiate function in FFI, containing the fully compiled
// kernel down to machine code (e.g. CUBIN).
// For autotuned kernels, all candidates are compiled down to machine code.
//
// This is the structure that is serialized during AOT compilation in XLA.
struct TritonKernelInstantiateResult {
  // An autotuning candidate. `image` is set once by `InitCandidates`; `kernel`
  // is the candidate's handle in XLA's kernel registry, set during Initialize.
  struct Candidate {
    const ModuleImage* image = nullptr;
    std::atomic<const XLA_FFI_Kernel*> kernel{nullptr};
  };

  jax_triton::TritonCustomCallStateProto proto;
  std::atomic<KernelCall*> cached_kernel_call{nullptr};
  // Owns the fallback KernelCall created when Record runs before Execute
  // autotunes, so `cached_kernel_call` stays pinned locally without touching
  // the process-global cache. Written at most once by the thread that wins the
  // `cached_kernel_call` CAS.
  std::unique_ptr<KernelCall> owned_fallback_call;
  // Registered handle of `cached_kernel_call`.
  std::atomic<const XLA_FFI_Kernel*> registered_kernel{nullptr};
  // One entry per autotuning candidate in `proto`, empty otherwise.
  std::vector<Candidate> candidates;

  TritonKernelInstantiateResult() { proto.set_version(2); }
  ~TritonKernelInstantiateResult();

  absl::Status InitCandidates();

  static absl::StatusOr<std::string> Serialize(
      const TritonKernelInstantiateResult& instantiate_result) {
    return instantiate_result.proto.SerializeAsString();
  }

  static absl::StatusOr<std::unique_ptr<TritonKernelInstantiateResult>>
  Deserialize(absl::string_view data) {
    auto instantiate_result = std::make_unique<TritonKernelInstantiateResult>();
    if (!instantiate_result->proto.ParseFromString(data)) {
      return absl::InvalidArgumentError(
          "Failed to parse TritonCustomCallStateProto");
    }
    if (instantiate_result->proto.version() != 2) {
      return absl::InvalidArgumentError(
          "Unsupported TritonCustomCallStateProto version");
    }
    if (absl::Status status = instantiate_result->InitCandidates();
        !status.ok()) {
      return status;
    }
    return instantiate_result;
  }
};

class Kernel {
 public:
  Kernel(std::string kernel_name, uint32_t num_warps, uint32_t num_ctas,
         uint32_t shared_mem_bytes, std::string ptx, std::string ttir,
         int compute_capability,
         std::optional<uint32_t> global_scratch_size = std::nullopt,
         std::optional<uint32_t> global_scratch_align = std::nullopt,
         ModuleImage* module_image = nullptr);

  // Registers the kernel's CUBIN with XLA's kernel registry for the current
  // device. `existing_kernel` is a handle from an earlier call, or null.
  absl::StatusOr<const XLA_FFI_Kernel*> Register(
      ::xla::ffi::InitializeKernelRegistry& kernel_registry,
      const XLA_FFI_Kernel* existing_kernel) const;
  absl::StatusOr<gpuFunction_t> GetFunction(gpuStream_t stream);
  absl::Status Launch(gpuStream_t stream, uint32_t grid[3], void** params);

  static absl::StatusOr<Kernel> FromProto(
      const jax_triton::TritonKernel& proto);
  jax_triton::TritonKernel ToProto() const;

  // Returns true if we can launch the kernel without crashing.
  bool CanLaunchOnDevice(gpuDevice_t) const;

  const std::string& kernel_name() const { return kernel_name_; }
  uint32_t block_dim_x() const { return block_dim_x_; }
  uint32_t num_ctas() const { return num_ctas_; }
  uint32_t shared_mem_bytes() const { return shared_mem_bytes_; }
  const std::string& ptx() const { return ptx_; }
  int compute_capability() const { return compute_capability_; }
  std::optional<uint32_t> global_scratch_size() const {
    return global_scratch_size_;
  }
  std::optional<uint32_t> global_scratch_align() const {
    return global_scratch_align_;
  }
  const ModuleImage* module_image() const { return module_image_; }

 private:
  std::string kernel_name_;
  uint32_t block_dim_x_;
  uint32_t num_ctas_;
  uint32_t shared_mem_bytes_;
  std::string ptx_;
  std::string ttir_;
  int compute_capability_;
  std::optional<uint32_t> global_scratch_size_;
  std::optional<uint32_t> global_scratch_align_;

  ModuleImage* module_image_ = nullptr;
};

class KernelCall {
 public:
  struct Parameter {
    struct Array {
      size_t bytes_to_zero;
      size_t ptr_divisibility;
    };

    struct TmaDescriptor {
      uint32_t elem_type;  // CUtensorMapDataType enum value.
      uint32_t swizzle;    // CUtensorMapSwizzle enum value.
      std::vector<uint64_t> shape;
      std::vector<uint64_t> strides;  // Element strides.
      std::vector<uint32_t> block_shape;
      uint32_t oob_fill;  // 0 = none, 1 = NaN-request-zero-FMA.
    };

    static absl::StatusOr<Parameter> FromProto(
        const jax_triton::TritonKernelCall_Parameter& proto);
    jax_triton::TritonKernelCall_Parameter ToProto() const;

    std::variant<Array, bool, int32_t, uint32_t, int64_t, uint64_t, float,
                 double, TmaDescriptor>
        value;
  };

  KernelCall(Kernel kernel, uint32_t grid_0, uint32_t grid_1, uint32_t grid_2,
             std::vector<Parameter> parameters);

  // Loads and launches the module without XLA's kernel registry (legacy custom
  // call).
  absl::Status Launch(gpuStream_t stream, void** buffers);
  // Launches `kernel`, registered during Initialize, through `kernel_registry`.
  absl::Status Launch(gpuStream_t stream, void** buffers,
                      ::xla::ffi::ExecuteKernelRegistry& kernel_registry,
                      const XLA_FFI_Kernel* kernel);
  absl::Status Record(void** buffers, const XLA_FFI_Kernel* kernel,
                      ::xla::ffi::RecordContext& record_ctx);

  static absl::StatusOr<KernelCall> FromProto(
      const jax_triton::TritonKernelCall& proto);
  jax_triton::TritonKernelCall ToProto() const;

  // Returns true if we can launch the kernel without crashing.
  bool CanLaunchOnDevice(gpuDevice_t) const;

  const Kernel& kernel() const { return kernel_; }

 private:
  // Packs the kernel args, adds the global scratch and profiling buffers, and
  // passes the args to `launch`.
  absl::Status LaunchImpl(
      gpuStream_t stream, void** buffers,
      absl::FunctionRef<absl::Status(std::vector<::xla::ffi::KernelArg>&)>
          launch);

  Kernel kernel_;
  uint32_t grid_[3];
  std::vector<Parameter> parameters_;
};

class AutotunedKernelCall {
 public:
  struct Config {
    KernelCall kernel_call;
    std::string description;
  };

  AutotunedKernelCall(
      std::string name, std::vector<Config> configs,
      std::vector<std::tuple<size_t, size_t, size_t>> input_output_aliases);

  // Benchmarks each launchable config by calling `launch` on it and returns the
  // fastest one. `launch` must enqueue the kernel on `stream` using `buffers`:
  // timing events are recorded on `stream`, and aliased inputs in `buffers` are
  // restored after autotuning.
  static absl::StatusOr<KernelCall> Autotune(
      AutotunedKernelCall kernel_call, gpuStream_t stream, void** buffers,
      absl::FunctionRef<absl::Status(KernelCall&)> launch);

  static absl::StatusOr<AutotunedKernelCall> FromProto(
      const jax_triton::TritonAutotunedKernelCall& proto);
  jax_triton::TritonAutotunedKernelCall ToProto() const;

 private:
  std::string name_;
  std::vector<Config> configs_;
  // (input buffer idx, output buffer idx, size)
  std::vector<std::tuple<size_t, size_t, size_t>> input_output_aliases_;
};

}  // namespace jax::JAX_GPU_NAMESPACE

#endif  // JAXLIB_GPU_TRITON_H_
