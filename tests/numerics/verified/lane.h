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

#ifndef JAX_TESTS_NUMERICS_VERIFIED_LANE_H_
#define JAX_TESTS_NUMERICS_VERIFIED_LANE_H_

#pragma STDC FP_CONTRACT OFF

#if defined(__FAST_MATH__) || \
    (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__)
#error \
    "Verified numerics kernels require strict IEEE-754 arithmetic (no -ffast-math / -ffinite-math-only)."
#endif

// Bit-exact lane arithmetic primitives matching Lean's `KernelIR.Expr.eval`
// (`UInt32`, `UInt64`, `Int64`, `Bool`) with zero C++ undefined behavior.
//
// `ScalarLane` executes verified kernels with zero
// dependency on `untrusted/`.

#include <bit>
#include <cfenv>  // NOLINT(build/c++11)
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

#if defined(__SSE2__)
#include <xmmintrin.h>
#endif

#include "absl/status/status.h"
#include "tsl/platform/denormal.h"

namespace jax::numerics_verified {

static_assert(std::numeric_limits<double>::is_iec559,
              "Verified numerics kernels require IEEE-754 binary64.");

// Single-point scalar lane backend (used for unit testing and scalar Ziv
// precision-escalation retries). Every operation matches Lean's `UInt32`,
// `UInt64`, `Int64`, and `Bool` bit-for-bit without C++ undefined behavior.
struct ScalarLane {
  static constexpr size_t kWidth = 1;

  using U32 = uint32_t;
  using U64 = uint64_t;
  using I64 = int64_t;
  using F64 = double;
  using Mask = bool;

  static U32 ConstU32(uint32_t v) { return v; }
  static U64 ConstU64(uint64_t v) { return v; }
  static I64 ConstI64(int64_t v) { return v; }
  static F64 ConstF64Bits(uint64_t bits) { return std::bit_cast<double>(bits); }
  static Mask ConstMask(bool v) { return v; }

  static U64 U32ToU64(U32 x) { return static_cast<uint64_t>(x); }
  static U32 U64ToU32(U64 x) { return static_cast<uint32_t>(x); }
  static I64 U32ToI64(U32 x) {
    return static_cast<int64_t>(static_cast<uint64_t>(x));
  }
  static I64 U64ToI64(U64 x) { return static_cast<int64_t>(x); }
  static U64 I64ToU64(I64 x) { return static_cast<uint64_t>(x); }
  static U32 MaskToU32(Mask m) { return m ? 1u : 0u; }
  static U64 MaskToU64(Mask m) { return m ? 1ull : 0ull; }

  static U32 AddU32(U32 a, U32 b) { return a + b; }
  static U32 SubU32(U32 a, U32 b) { return a - b; }
  static U32 MulU32(U32 a, U32 b) { return a * b; }
  static U64 WidenMul32(U32 a, U32 b) {
    return static_cast<uint64_t>(a) * static_cast<uint64_t>(b);
  }
  static U32 AndU32(U32 a, U32 b) { return a & b; }
  static U32 OrU32(U32 a, U32 b) { return a | b; }
  static U32 ShlU32(U32 a, U32 b) { return a << (b & 31u); }
  static U32 ShrU32(U32 a, U32 b) { return a >> (b & 31u); }
  static U32 ClzU32(U32 a) {
    return static_cast<uint32_t>(std::countl_zero(a));
  }

  static U64 AddU64(U64 a, U64 b) { return a + b; }
  static U64 SubU64(U64 a, U64 b) { return a - b; }
  static U64 MulU64(U64 a, U64 b) { return a * b; }
  static U64 DivU64(U64 a, U64 b) { return b == 0 ? 0ull : (a / b); }
  static U64 AndU64(U64 a, U64 b) { return a & b; }
  static U64 OrU64(U64 a, U64 b) { return a | b; }
  static U64 ShlU64(U64 a, U64 b) { return a << (b & 63ull); }
  static U64 ShrU64(U64 a, U64 b) { return a >> (b & 63ull); }
  static U32 ClzU64(U64 a) {
    return static_cast<uint32_t>(std::countl_zero(a));
  }

  // Signed Int64 arithmetic via unsigned two's-complement casts (zero UB).
  static I64 AddI64(I64 a, I64 b) {
    return static_cast<int64_t>(static_cast<uint64_t>(a) +
                                static_cast<uint64_t>(b));
  }
  static I64 SubI64(I64 a, I64 b) {
    return static_cast<int64_t>(static_cast<uint64_t>(a) -
                                static_cast<uint64_t>(b));
  }
  static I64 NegI64(I64 a) {
    return static_cast<int64_t>(0ull - static_cast<uint64_t>(a));
  }

  // IEEE-754 binary64 bitcasts, RNE arithmetic, and ordered comparisons.
  // Guarded by `#pragma STDC FP_CONTRACT OFF` (and compiled with
  // `-ffp-contract=off`) so only `FmaF64` uses fused multiply-add.
  static F64 U64BitsToF64(U64 x) { return std::bit_cast<double>(x); }
  static U64 F64ToU64Bits(F64 x) { return std::bit_cast<uint64_t>(x); }
  static F64 AddF64(F64 a, F64 b) { return a + b; }
  static F64 SubF64(F64 a, F64 b) { return a - b; }
  static F64 MulF64(F64 a, F64 b) { return a * b; }
  static F64 DivF64(F64 a, F64 b) { return a / b; }
  static F64 SqrtF64(F64 a) { return std::sqrt(a); }
  static F64 FmaF64(F64 a, F64 b, F64 c) { return std::fma(a, b, c); }
  static F64 NegF64(F64 a) {
    return std::bit_cast<double>(std::bit_cast<uint64_t>(a) ^
                                 uint64_t{0x8000000000000000ULL});
  }
  static F64 AbsF64(F64 a) {
    return std::bit_cast<double>(std::bit_cast<uint64_t>(a) &
                                 uint64_t{0x7fffffffffffffffULL});
  }
  static Mask LtF64(F64 a, F64 b) { return a < b; }
  static Mask LeF64(F64 a, F64 b) { return a <= b; }
  static Mask EqF64(F64 a, F64 b) { return a == b; }

  static Mask EqU32(U32 a, U32 b) { return a == b; }
  static Mask LtU32(U32 a, U32 b) { return a < b; }
  static Mask LeU32(U32 a, U32 b) { return a <= b; }
  static Mask EqU64(U64 a, U64 b) { return a == b; }
  static Mask LtU64(U64 a, U64 b) { return a < b; }
  static Mask LeU64(U64 a, U64 b) { return a <= b; }
  static Mask EqI64(I64 a, I64 b) { return a == b; }
  static Mask LtI64(I64 a, I64 b) { return a < b; }
  static Mask LeI64(I64 a, I64 b) { return a <= b; }

  static Mask AndMask(Mask a, Mask b) { return a && b; }
  static Mask OrMask(Mask a, Mask b) { return a || b; }
  static Mask XorMask(Mask a, Mask b) { return a != b; }
  static Mask NotMask(Mask a) { return !a; }

  template <typename T>
  static T Select(Mask c, T t, T f) {
    return c ? t : f;
  }
};

// Verifies the IEEE-754 binary64 floating-point environment required by the
// verified numerics kernels: round-to-nearest-even (`FE_TONEAREST` and, on
// SSE2, `MXCSR` `_MM_ROUND_NEAREST`) and no flush-to-zero / denormals-are-zero.
inline absl::Status CheckFpEnvironment() {
  if (std::fegetround() != FE_TONEAREST) {
    return absl::FailedPreconditionError(
        "Verified numerics requires FE_TONEAREST rounding mode");
  }
#if defined(__SSE2__)
  if (_MM_GET_ROUNDING_MODE() != _MM_ROUND_NEAREST) {
    return absl::FailedPreconditionError(
        "Verified numerics requires MXCSR round-to-nearest-even "
        "(_MM_ROUND_NEAREST)");
  }
#endif
  const tsl::port::DenormalState denormal = tsl::port::GetDenormalState();
  if (denormal.flush_to_zero() || denormal.denormals_are_zero()) {
    return absl::FailedPreconditionError(
        "Verified numerics requires subnormal arithmetic (FTZ/DAZ disabled)");
  }
  return absl::OkStatus();
}

}  // namespace jax::numerics_verified

#endif  // JAX_TESTS_NUMERICS_VERIFIED_LANE_H_
