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
#include "jaxlib/mosaic/gpu/target.h"

#include <memory>
#include <string>

#include "absl/base/no_destructor.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "xla/stream_executor/cuda/assemble_compilation_provider.h"
#include "xla/stream_executor/cuda/compilation_provider.h"
#include "xla/stream_executor/cuda/compilation_provider_options.h"
#include "xla/stream_executor/cuda/ptx_compiler_support.h"

namespace mosaic::gpu {

namespace se = stream_executor;

absl::StatusOr<se::cuda::CompilationProvider*>
GetAssemblyToBinaryCompilationProvider() {
  static absl::NoDestructor<
      absl::StatusOr<std::unique_ptr<se::cuda::CompilationProvider>>>
      compilation_provider([]() {
        constexpr bool enable_driver_compilation = false;
        // Defaults mirror those used in `xla/debug_options_flags.cc`, except
        // that nvJitLink is disabled because Mosaic GPU compiles a single
        // self-contained PTX module and nvJitLink's relocatable compilation
        // causes ptxas to ignore `setmaxnreg` (C7504).
        se::cuda::CompilationProviderOptions opts(
            se::cuda::CompilationProviderOptions::NvJitLinkMode::kDisabled,
            /*enable_libnvptxcompiler=*/se::IsLibNvPtxCompilerSupported(),
            enable_driver_compilation, std::string(kDefaultCudaDataDir));
        return se::cuda::AssembleCompilationProvider(opts);
      }());

  if (!compilation_provider->ok()) {
    return compilation_provider->status();
  }
  return (*compilation_provider)->get();
}

}  // namespace mosaic::gpu
