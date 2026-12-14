/* Copyright 2026 The JAX Authors.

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

#include "jaxlib/mosaic/gpu/launch_config.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <numeric>

extern "C" {

// Called by the JIT'd host function to populate `cfg`. Lives alongside
// MosaicKernelSpec (in xla_cuda_plugin.so, not libmosaic_gpu_runtime.so) so
// heap allocations and deallocations stay within the same DSO / static libc++.
void mosaic_gpu_build_kernel_spec(mosaic::gpu::MosaicKernelSpec* cfg,
                                  uint32_t grid_x, uint32_t grid_y,
                                  uint32_t grid_z, uint32_t cluster_x,
                                  uint32_t cluster_y, uint32_t cluster_z,
                                  uint32_t block_x, uint32_t block_y,
                                  uint32_t block_z, uint32_t smem_bytes,
                                  int32_t uses_pdl, int32_t num_args,
                                  void** arg_ptrs, const int32_t* arg_bytes) {
  // Prevent C++ exceptions (e.g., std::bad_alloc) from unwinding across the
  // extern "C" / LLVM-JIT boundary and static libc++abi boundaries.
#if defined(__cpp_exceptions)
  try {
#endif
    cfg->grid = {grid_x, grid_y, grid_z};
    cfg->block = {block_x, block_y, block_z};
    cfg->cluster = {cluster_x, cluster_y, cluster_z};
    cfg->smem_bytes = smem_bytes;
    cfg->uses_pdl = uses_pdl;

    cfg->Clear();
    // Pre-allocate space for arguments.
    cfg->Reserve(num_args,
                 std::accumulate(arg_bytes, arg_bytes + num_args, size_t{0}));

    for (int32_t i = 0; i < num_args; ++i) {
      if (arg_bytes[i] > 0) {  // Host (byval) argument: copy the blob.
        cfg->AddHostArg(arg_ptrs[i], arg_bytes[i]);
      } else {  // Device pointer argument: the slot holds the pointer value.
        cfg->AddDeviceArg(*reinterpret_cast<void**>(arg_ptrs[i]));
      }
    }
#if defined(__cpp_exceptions)
  } catch (...) {
    std::abort();
  }
#endif
}

}  // extern "C"
