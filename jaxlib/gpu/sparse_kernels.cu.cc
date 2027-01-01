/* Copyright 2027 The JAX Authors.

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

#include "jaxlib/gpu/sparse_kernels.h"

#include <algorithm>
#include <cstdint>
#include <cuda/std/cmath>
#include <cuda/std/complex>

#include "jaxlib/gpu/vendor.h"
#include "xla/ffi/api/ffi.h"

namespace jax {
namespace JAX_GPU_NAMESPACE {
namespace {

// Partial pivoting can introduce a second superdiagonal in U.
template <typename T>
struct UpperRow {
  T diag;
  T upper;
  T upper2;
};

// Use Gaussian elimination with partial pivoting for multiple right-hand
// sides. One warp solves up to 32 columns of the same system. Each lane
// applies identical row operations to its own RHS, so only lane 0 stores U.
template <typename T>
__global__ void TridiagonalSolveMultiRhsKernel(int64_t batch, int m, int n,
                                               const T* dl, const T* d,
                                               const T* du, const T* b,
                                               T* out) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= n) return;

  extern __shared__ __align__(16) unsigned char storage[];
  auto* u = reinterpret_cast<UpperRow<T>*>(storage);

  for (int64_t system = blockIdx.y; system < batch; system += gridDim.y) {
    const int64_t offset = system * m;
    // B and X are column major and may alias. Read each entry before
    // overwriting it with the result of forward elimination.
    const T* rhs = b + (system * n + col) * m;
    T* x = out + (system * n + col) * m;
    T pivot = d[offset];
    T superdiag = du[offset];
    T y = rhs[0];
    for (int i = 0; i < m - 1; ++i) {
      const int64_t next = offset + i + 1;
      const T lower = dl[next];
      const T next_diag = d[next];
      const T next_super = i + 2 < m ? du[next] : T(0);
      const T next_y = rhs[i + 1];

      // Only rows i and i + 1 are pivot candidates.
      using ::cuda::std::abs;
      const bool swap = abs(pivot) < abs(lower);
      const T diag = swap ? lower : pivot;
      const T upper = swap ? next_diag : superdiag;
      const T factor = (swap ? pivot : lower) / diag;
      if (threadIdx.x == 0) {
        u[i] = {diag, upper, swap ? next_super : T(0)};
      }
      pivot = (swap ? superdiag : next_diag) - factor * upper;
      superdiag = swap ? -factor * next_super : next_super;
      x[i] = swap ? next_y : y;
      y = (swap ? y : next_y) - factor * x[i];
    }
    __syncthreads();

    // Back substitute using the two previously solved rows.
    T x1 = y / pivot;
    T x2 = T(0);
    x[m - 1] = x1;
    for (int i = m - 2; i >= 0; --i) {
      x[i] = (x[i] - u[i].upper * x1 - u[i].upper2 * x2) / u[i].diag;
      x2 = x1;
      x1 = x[i];
    }
    // Finish reading U before lane 0 reuses it for another system.
    __syncthreads();
  }
}

}  // namespace

cudaError_t LaunchTridiagonalSolveMultiRhs(
    gpuStream_t stream, int64_t batch, int m, int n, xla::ffi::DataType dtype,
    const void* dl, const void* d, const void* du, const void* b, void* out) {
  constexpr int kThreads = 32;
  const dim3 grid(1 + (n - 1) / kThreads, std::min<int64_t>(batch, 65535));
  auto launch = [&]<typename T>() {
    TridiagonalSolveMultiRhsKernel<T>
        <<<grid, kThreads, m * sizeof(UpperRow<T>), stream>>>(
            batch, m, n, static_cast<const T*>(dl), static_cast<const T*>(d),
            static_cast<const T*>(du), static_cast<const T*>(b),
            static_cast<T*>(out));
    return cudaGetLastError();
  };
  switch (dtype) {
    case xla::ffi::F32:
      return launch.operator()<float>();
    case xla::ffi::F64:
      return launch.operator()<double>();
    case xla::ffi::C64:
      return launch.operator()<::cuda::std::complex<float>>();
    case xla::ffi::C128:
      return launch.operator()<::cuda::std::complex<double>>();
    default:
      return cudaErrorInvalidValue;
  }
}

}  // namespace JAX_GPU_NAMESPACE
}  // namespace jax
