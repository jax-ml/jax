/* Copyright 2021 The JAX Authors.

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

#include <cstdint>

#include "jaxlib/cpu/lapack_kernels.h"

// From a Python binary, JAX obtains its LAPACK/BLAS kernels from Scipy, but
// a C++ user should link against LAPACK directly. This is needed when using
// JAX-generated HLO from C++.

namespace ffi = xla::ffi;

#ifdef JAX_LAPACK_ILP64
using LapackInt = int64_t;
#ifndef JAX_LAPACK_FUNC_SUFFIX
#define JAX_LAPACK_FUNC_SUFFIX _64_
#endif
#else
using LapackInt = int32_t;
#ifndef JAX_LAPACK_FUNC_SUFFIX
#define JAX_LAPACK_FUNC_SUFFIX _
#endif
#endif

#define JAX_LAPACK_CONCAT_IMPL(a, b) a##b
#define JAX_LAPACK_CONCAT(a, b) JAX_LAPACK_CONCAT_IMPL(a, b)
#define JAX_LAPACK_FN(name) JAX_LAPACK_CONCAT(name, JAX_LAPACK_FUNC_SUFFIX)

extern "C" {

jax::TriMatrixEquationSolver<ffi::DataType::F32, LapackInt>::FnType
    JAX_LAPACK_FN(strsm);
jax::TriMatrixEquationSolver<ffi::DataType::F64, LapackInt>::FnType
    JAX_LAPACK_FN(dtrsm);
jax::TriMatrixEquationSolver<ffi::DataType::C64, LapackInt>::FnType
    JAX_LAPACK_FN(ctrsm);
jax::TriMatrixEquationSolver<ffi::DataType::C128, LapackInt>::FnType
    JAX_LAPACK_FN(ztrsm);

jax::LuDecomposition<ffi::DataType::F32, LapackInt>::FnType JAX_LAPACK_FN(
    sgetrf);
jax::LuDecomposition<ffi::DataType::F64, LapackInt>::FnType JAX_LAPACK_FN(
    dgetrf);
jax::LuDecomposition<ffi::DataType::C64, LapackInt>::FnType JAX_LAPACK_FN(
    cgetrf);
jax::LuDecomposition<ffi::DataType::C128, LapackInt>::FnType JAX_LAPACK_FN(
    zgetrf);

jax::QrFactorization<ffi::DataType::F32, LapackInt>::FnType JAX_LAPACK_FN(
    sgeqrf);
jax::QrFactorization<ffi::DataType::F64, LapackInt>::FnType JAX_LAPACK_FN(
    dgeqrf);
jax::QrFactorization<ffi::DataType::C64, LapackInt>::FnType JAX_LAPACK_FN(
    cgeqrf);
jax::QrFactorization<ffi::DataType::C128, LapackInt>::FnType JAX_LAPACK_FN(
    zgeqrf);

jax::PivotingQrFactorization<ffi::DataType::F32, LapackInt>::FnType
    JAX_LAPACK_FN(sgeqp3);
jax::PivotingQrFactorization<ffi::DataType::F64, LapackInt>::FnType
    JAX_LAPACK_FN(dgeqp3);
jax::PivotingQrFactorization<ffi::DataType::C64, LapackInt>::FnType
    JAX_LAPACK_FN(cgeqp3);
jax::PivotingQrFactorization<ffi::DataType::C128, LapackInt>::FnType
    JAX_LAPACK_FN(zgeqp3);

jax::OrthogonalQr<ffi::DataType::F32, LapackInt>::FnType JAX_LAPACK_FN(sorgqr);
jax::OrthogonalQr<ffi::DataType::F64, LapackInt>::FnType JAX_LAPACK_FN(dorgqr);
jax::OrthogonalQr<ffi::DataType::C64, LapackInt>::FnType JAX_LAPACK_FN(cungqr);
jax::OrthogonalQr<ffi::DataType::C128, LapackInt>::FnType JAX_LAPACK_FN(zungqr);

jax::OrthogonalQrMultiply<ffi::DataType::F32, LapackInt>::FnType JAX_LAPACK_FN(
    sormqr);
jax::OrthogonalQrMultiply<ffi::DataType::F64, LapackInt>::FnType JAX_LAPACK_FN(
    dormqr);
jax::OrthogonalQrMultiply<ffi::DataType::C64, LapackInt>::FnType JAX_LAPACK_FN(
    cunmqr);
jax::OrthogonalQrMultiply<ffi::DataType::C128, LapackInt>::FnType JAX_LAPACK_FN(
    zunmqr);

jax::CholeskyFactorization<ffi::DataType::F32, LapackInt>::FnType JAX_LAPACK_FN(
    spotrf);
jax::CholeskyFactorization<ffi::DataType::F64, LapackInt>::FnType JAX_LAPACK_FN(
    dpotrf);
jax::CholeskyFactorization<ffi::DataType::C64, LapackInt>::FnType JAX_LAPACK_FN(
    cpotrf);
jax::CholeskyFactorization<ffi::DataType::C128, LapackInt>::FnType
    JAX_LAPACK_FN(zpotrf);

jax::SingularValueDecomposition<ffi::DataType::F32, LapackInt>::FnType
    JAX_LAPACK_FN(sgesdd);
jax::SingularValueDecomposition<ffi::DataType::F64, LapackInt>::FnType
    JAX_LAPACK_FN(dgesdd);
jax::SingularValueDecompositionComplex<ffi::DataType::C64, LapackInt>::FnType
    JAX_LAPACK_FN(cgesdd);
jax::SingularValueDecompositionComplex<ffi::DataType::C128, LapackInt>::FnType
    JAX_LAPACK_FN(zgesdd);

jax::SingularValueDecompositionQR<ffi::DataType::F32, LapackInt>::FnType
    JAX_LAPACK_FN(sgesvd);
jax::SingularValueDecompositionQR<ffi::DataType::F64, LapackInt>::FnType
    JAX_LAPACK_FN(dgesvd);
jax::SingularValueDecompositionQRComplex<ffi::DataType::C64, LapackInt>::FnType
    JAX_LAPACK_FN(cgesvd);
jax::SingularValueDecompositionQRComplex<ffi::DataType::C128, LapackInt>::FnType
    JAX_LAPACK_FN(zgesvd);

jax::EigenvalueDecompositionSymmetric<ffi::DataType::F32, LapackInt>::FnType
    JAX_LAPACK_FN(ssyevd);
jax::EigenvalueDecompositionSymmetric<ffi::DataType::F64, LapackInt>::FnType
    JAX_LAPACK_FN(dsyevd);
jax::EigenvalueDecompositionHermitian<ffi::DataType::C64, LapackInt>::FnType
    JAX_LAPACK_FN(cheevd);
jax::EigenvalueDecompositionHermitian<ffi::DataType::C128, LapackInt>::FnType
    JAX_LAPACK_FN(zheevd);

jax::EigenvalueDecomposition<ffi::DataType::F32, LapackInt>::FnType
    JAX_LAPACK_FN(sgeev);
jax::EigenvalueDecomposition<ffi::DataType::F64, LapackInt>::FnType
    JAX_LAPACK_FN(dgeev);
jax::EigenvalueDecompositionComplex<ffi::DataType::C64, LapackInt>::FnType
    JAX_LAPACK_FN(cgeev);
jax::EigenvalueDecompositionComplex<ffi::DataType::C128, LapackInt>::FnType
    JAX_LAPACK_FN(zgeev);

jax::SchurDecomposition<ffi::DataType::F32, LapackInt>::FnType JAX_LAPACK_FN(
    sgees);
jax::SchurDecomposition<ffi::DataType::F64, LapackInt>::FnType JAX_LAPACK_FN(
    dgees);
jax::SchurDecompositionComplex<ffi::DataType::C64, LapackInt>::FnType
    JAX_LAPACK_FN(cgees);
jax::SchurDecompositionComplex<ffi::DataType::C128, LapackInt>::FnType
    JAX_LAPACK_FN(zgees);

jax::HessenbergDecomposition<ffi::DataType::F32, LapackInt>::FnType
    JAX_LAPACK_FN(sgehrd);
jax::HessenbergDecomposition<ffi::DataType::F64, LapackInt>::FnType
    JAX_LAPACK_FN(dgehrd);
jax::HessenbergDecomposition<ffi::DataType::C64, LapackInt>::FnType
    JAX_LAPACK_FN(cgehrd);
jax::HessenbergDecomposition<ffi::DataType::C128, LapackInt>::FnType
    JAX_LAPACK_FN(zgehrd);

jax::TridiagonalReduction<ffi::DataType::F32, LapackInt>::FnType JAX_LAPACK_FN(
    ssytrd);
jax::TridiagonalReduction<ffi::DataType::F64, LapackInt>::FnType JAX_LAPACK_FN(
    dsytrd);
jax::TridiagonalReduction<ffi::DataType::C64, LapackInt>::FnType JAX_LAPACK_FN(
    chetrd);
jax::TridiagonalReduction<ffi::DataType::C128, LapackInt>::FnType JAX_LAPACK_FN(
    zhetrd);

jax::TridiagonalSolver<ffi::DataType::F32, LapackInt>::FnType JAX_LAPACK_FN(
    sgtsv);
jax::TridiagonalSolver<ffi::DataType::F64, LapackInt>::FnType JAX_LAPACK_FN(
    dgtsv);
jax::TridiagonalSolver<ffi::DataType::C64, LapackInt>::FnType JAX_LAPACK_FN(
    cgtsv);
jax::TridiagonalSolver<ffi::DataType::C128, LapackInt>::FnType JAX_LAPACK_FN(
    zgtsv);

}  // extern "C"

namespace jax {

namespace {

template <typename KernelType, typename KernelType::FnType& Fn,
          typename... Args>
void AssignDirectKernelFnImpl(void (*)(Args...)) {
  AssignKernelFn<KernelType>([](Args... args) { Fn(args...); });
}

// Wraps each BLAS/LAPACK symbol in a direct-call lambda so strict CFI checks do
// not compare JAX's std::complex* declarations against C/Fortran provider
// signatures. Taking Fn by reference (not pointer) keeps the call direct at -O0
// and under classic CFI instead of decaying to an indirect call.
template <typename KernelType, typename KernelType::FnType& Fn>
void AssignDirectKernelFn() {
  AssignDirectKernelFnImpl<KernelType, Fn>(
      static_cast<typename KernelType::FnType*>(nullptr));
}

}  // namespace

static auto init = []() -> int {
  AssignDirectKernelFn<TriMatrixEquationSolver<ffi::DataType::F32, LapackInt>,
                       JAX_LAPACK_FN(strsm)>();
  AssignDirectKernelFn<TriMatrixEquationSolver<ffi::DataType::F64, LapackInt>,
                       JAX_LAPACK_FN(dtrsm)>();
  AssignDirectKernelFn<TriMatrixEquationSolver<ffi::DataType::C64, LapackInt>,
                       JAX_LAPACK_FN(ctrsm)>();
  AssignDirectKernelFn<TriMatrixEquationSolver<ffi::DataType::C128, LapackInt>,
                       JAX_LAPACK_FN(ztrsm)>();

  AssignDirectKernelFn<LuDecomposition<ffi::DataType::F32, LapackInt>,
                       JAX_LAPACK_FN(sgetrf)>();
  AssignDirectKernelFn<LuDecomposition<ffi::DataType::F64, LapackInt>,
                       JAX_LAPACK_FN(dgetrf)>();
  AssignDirectKernelFn<LuDecomposition<ffi::DataType::C64, LapackInt>,
                       JAX_LAPACK_FN(cgetrf)>();
  AssignDirectKernelFn<LuDecomposition<ffi::DataType::C128, LapackInt>,
                       JAX_LAPACK_FN(zgetrf)>();

  AssignDirectKernelFn<QrFactorization<ffi::DataType::F32, LapackInt>,
                       JAX_LAPACK_FN(sgeqrf)>();
  AssignDirectKernelFn<QrFactorization<ffi::DataType::F64, LapackInt>,
                       JAX_LAPACK_FN(dgeqrf)>();
  AssignDirectKernelFn<QrFactorization<ffi::DataType::C64, LapackInt>,
                       JAX_LAPACK_FN(cgeqrf)>();
  AssignDirectKernelFn<QrFactorization<ffi::DataType::C128, LapackInt>,
                       JAX_LAPACK_FN(zgeqrf)>();

  AssignDirectKernelFn<PivotingQrFactorization<ffi::DataType::F32, LapackInt>,
                       JAX_LAPACK_FN(sgeqp3)>();
  AssignDirectKernelFn<PivotingQrFactorization<ffi::DataType::F64, LapackInt>,
                       JAX_LAPACK_FN(dgeqp3)>();
  AssignDirectKernelFn<PivotingQrFactorization<ffi::DataType::C64, LapackInt>,
                       JAX_LAPACK_FN(cgeqp3)>();
  AssignDirectKernelFn<PivotingQrFactorization<ffi::DataType::C128, LapackInt>,
                       JAX_LAPACK_FN(zgeqp3)>();

  AssignDirectKernelFn<OrthogonalQr<ffi::DataType::F32, LapackInt>,
                       JAX_LAPACK_FN(sorgqr)>();
  AssignDirectKernelFn<OrthogonalQr<ffi::DataType::F64, LapackInt>,
                       JAX_LAPACK_FN(dorgqr)>();
  AssignDirectKernelFn<OrthogonalQr<ffi::DataType::C64, LapackInt>,
                       JAX_LAPACK_FN(cungqr)>();
  AssignDirectKernelFn<OrthogonalQr<ffi::DataType::C128, LapackInt>,
                       JAX_LAPACK_FN(zungqr)>();

  AssignDirectKernelFn<OrthogonalQrMultiply<ffi::DataType::F32, LapackInt>,
                       JAX_LAPACK_FN(sormqr)>();
  AssignDirectKernelFn<OrthogonalQrMultiply<ffi::DataType::F64, LapackInt>,
                       JAX_LAPACK_FN(dormqr)>();
  AssignDirectKernelFn<OrthogonalQrMultiply<ffi::DataType::C64, LapackInt>,
                       JAX_LAPACK_FN(cunmqr)>();
  AssignDirectKernelFn<OrthogonalQrMultiply<ffi::DataType::C128, LapackInt>,
                       JAX_LAPACK_FN(zunmqr)>();

  AssignDirectKernelFn<CholeskyFactorization<ffi::DataType::F32, LapackInt>,
                       JAX_LAPACK_FN(spotrf)>();
  AssignDirectKernelFn<CholeskyFactorization<ffi::DataType::F64, LapackInt>,
                       JAX_LAPACK_FN(dpotrf)>();
  AssignDirectKernelFn<CholeskyFactorization<ffi::DataType::C64, LapackInt>,
                       JAX_LAPACK_FN(cpotrf)>();
  AssignDirectKernelFn<CholeskyFactorization<ffi::DataType::C128, LapackInt>,
                       JAX_LAPACK_FN(zpotrf)>();

  AssignDirectKernelFn<
      SingularValueDecomposition<ffi::DataType::F32, LapackInt>,
      JAX_LAPACK_FN(sgesdd)>();
  AssignDirectKernelFn<
      SingularValueDecomposition<ffi::DataType::F64, LapackInt>,
      JAX_LAPACK_FN(dgesdd)>();
  AssignDirectKernelFn<
      SingularValueDecompositionComplex<ffi::DataType::C64, LapackInt>,
      JAX_LAPACK_FN(cgesdd)>();
  AssignDirectKernelFn<
      SingularValueDecompositionComplex<ffi::DataType::C128, LapackInt>,
      JAX_LAPACK_FN(zgesdd)>();

  AssignDirectKernelFn<
      SingularValueDecompositionQR<ffi::DataType::F32, LapackInt>,
      JAX_LAPACK_FN(sgesvd)>();
  AssignDirectKernelFn<
      SingularValueDecompositionQR<ffi::DataType::F64, LapackInt>,
      JAX_LAPACK_FN(dgesvd)>();
  AssignDirectKernelFn<
      SingularValueDecompositionQRComplex<ffi::DataType::C64, LapackInt>,
      JAX_LAPACK_FN(cgesvd)>();
  AssignDirectKernelFn<
      SingularValueDecompositionQRComplex<ffi::DataType::C128, LapackInt>,
      JAX_LAPACK_FN(zgesvd)>();

  AssignDirectKernelFn<
      EigenvalueDecompositionSymmetric<ffi::DataType::F32, LapackInt>,
      JAX_LAPACK_FN(ssyevd)>();
  AssignDirectKernelFn<
      EigenvalueDecompositionSymmetric<ffi::DataType::F64, LapackInt>,
      JAX_LAPACK_FN(dsyevd)>();
  AssignDirectKernelFn<
      EigenvalueDecompositionHermitian<ffi::DataType::C64, LapackInt>,
      JAX_LAPACK_FN(cheevd)>();
  AssignDirectKernelFn<
      EigenvalueDecompositionHermitian<ffi::DataType::C128, LapackInt>,
      JAX_LAPACK_FN(zheevd)>();

  AssignDirectKernelFn<EigenvalueDecomposition<ffi::DataType::F32, LapackInt>,
                       JAX_LAPACK_FN(sgeev)>();
  AssignDirectKernelFn<EigenvalueDecomposition<ffi::DataType::F64, LapackInt>,
                       JAX_LAPACK_FN(dgeev)>();
  AssignDirectKernelFn<
      EigenvalueDecompositionComplex<ffi::DataType::C64, LapackInt>,
      JAX_LAPACK_FN(cgeev)>();
  AssignDirectKernelFn<
      EigenvalueDecompositionComplex<ffi::DataType::C128, LapackInt>,
      JAX_LAPACK_FN(zgeev)>();

  AssignDirectKernelFn<TridiagonalReduction<ffi::DataType::F32, LapackInt>,
                       JAX_LAPACK_FN(ssytrd)>();
  AssignDirectKernelFn<TridiagonalReduction<ffi::DataType::F64, LapackInt>,
                       JAX_LAPACK_FN(dsytrd)>();
  AssignDirectKernelFn<TridiagonalReduction<ffi::DataType::C64, LapackInt>,
                       JAX_LAPACK_FN(chetrd)>();
  AssignDirectKernelFn<TridiagonalReduction<ffi::DataType::C128, LapackInt>,
                       JAX_LAPACK_FN(zhetrd)>();

  AssignDirectKernelFn<SchurDecomposition<ffi::DataType::F32, LapackInt>,
                       JAX_LAPACK_FN(sgees)>();
  AssignDirectKernelFn<SchurDecomposition<ffi::DataType::F64, LapackInt>,
                       JAX_LAPACK_FN(dgees)>();
  AssignDirectKernelFn<SchurDecompositionComplex<ffi::DataType::C64, LapackInt>,
                       JAX_LAPACK_FN(cgees)>();
  AssignDirectKernelFn<
      SchurDecompositionComplex<ffi::DataType::C128, LapackInt>,
      JAX_LAPACK_FN(zgees)>();

  AssignDirectKernelFn<HessenbergDecomposition<ffi::DataType::F32, LapackInt>,
                       JAX_LAPACK_FN(sgehrd)>();
  AssignDirectKernelFn<HessenbergDecomposition<ffi::DataType::F64, LapackInt>,
                       JAX_LAPACK_FN(dgehrd)>();
  AssignDirectKernelFn<HessenbergDecomposition<ffi::DataType::C64, LapackInt>,
                       JAX_LAPACK_FN(cgehrd)>();
  AssignDirectKernelFn<HessenbergDecomposition<ffi::DataType::C128, LapackInt>,
                       JAX_LAPACK_FN(zgehrd)>();

  AssignDirectKernelFn<TridiagonalSolver<ffi::DataType::F32, LapackInt>,
                       JAX_LAPACK_FN(sgtsv)>();
  AssignDirectKernelFn<TridiagonalSolver<ffi::DataType::F64, LapackInt>,
                       JAX_LAPACK_FN(dgtsv)>();
  AssignDirectKernelFn<TridiagonalSolver<ffi::DataType::C64, LapackInt>,
                       JAX_LAPACK_FN(cgtsv)>();
  AssignDirectKernelFn<TridiagonalSolver<ffi::DataType::C128, LapackInt>,
                       JAX_LAPACK_FN(zgtsv)>();

  lapack_kernels_initialized = true;
  return 0;
}();

#undef JAX_LAPACK_FN
#undef JAX_LAPACK_CONCAT
#undef JAX_LAPACK_CONCAT_IMPL

}  // namespace jax
