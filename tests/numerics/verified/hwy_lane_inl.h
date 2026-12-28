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

// Per-target Highway SIMD lane backends (`HwyRegLane`) with zero dependency on
// `untrusted/`.
//
// Callers inside `HWY_NAMESPACE` must separately re-include
// `untrusted/generated_*_inl.h` (with `JAX_VERIFIED_REINCLUDE_KERNELS` and
// `JAX_VERIFIED_GENERATED_NAMESPACE per_target_generated`).
//
// Intentionally lacks a traditional once-only include guard because Highway's
// `foreach_target.h` re-includes the enclosing `.cc` file once per enabled ISA
// target (`N_SSE4`, `N_AVX2`, `N_AVX3`, `N_NEON`, etc.).
// NOLINT(build/header_guard)

#pragma STDC FP_CONTRACT OFF

#if defined(__FAST_MATH__) || \
    (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__)
#error \
    "Verified numerics kernels require strict IEEE-754 arithmetic (no -ffast-math / -ffinite-math-only)."
#endif

namespace hn = hwy::HWY_NAMESPACE;

// Direct SIMD-register Highway backend (`Vec256` = 4 lanes on AVX2,
// `Vec512` = 8 lanes on AVX-512, `Vec128` = 2 lanes on SSE4/NEON) with zero
// intermediate array `Load`/`Store` wrappers.
struct HwyRegLane {
  static_assert(HWY_TARGET != HWY_SCALAR && !HWY_HAVE_SCALABLE &&
                    HWY_HAVE_INTEGER64,
                "HwyRegLane requires fixed-width 64-bit SIMD.");
  using DU64 = hn::ScalableTag<uint64_t>;
  using DI64 = hn::ScalableTag<int64_t>;
  using DF64 = hn::ScalableTag<double>;
  using DU32 = hn::Rebind<uint32_t, DU64>;
  static constexpr size_t kWidth = HWY_LANES(uint64_t);

  using U32 = hn::Vec<DU32>;
  using U64 = hn::Vec<DU64>;
  using I64 = hn::Vec<DI64>;
  using F64 = hn::Vec<DF64>;
  // Canonical all-zeros (false) or all-ones (true) per 64-bit lane.
  struct Mask {
    hn::Vec<DU64> v;
  };

  static HWY_INLINE U32 ConstU32(uint32_t c) { return hn::Set(DU32(), c); }
  static HWY_INLINE U64 ConstU64(uint64_t c) { return hn::Set(DU64(), c); }
  static HWY_INLINE I64 ConstI64(int64_t c) { return hn::Set(DI64(), c); }
  static HWY_INLINE F64 ConstF64Bits(uint64_t bits) {
    return hn::Set(DF64(), std::bit_cast<double>(bits));
  }
  static HWY_INLINE Mask ConstMask(bool c) {
    return Mask{hn::Set(DU64(), c ? ~uint64_t{0} : uint64_t{0})};
  }

  static HWY_INLINE U64 U32ToU64(U32 x) { return hn::PromoteTo(DU64(), x); }
  static HWY_INLINE U32 U64ToU32(U64 x) { return hn::TruncateTo(DU32(), x); }
  static HWY_INLINE I64 U32ToI64(U32 x) {
    return hn::BitCast(DI64(), hn::PromoteTo(DU64(), x));
  }
  static HWY_INLINE I64 U64ToI64(U64 x) { return hn::BitCast(DI64(), x); }
  static HWY_INLINE U64 I64ToU64(I64 x) { return hn::BitCast(DU64(), x); }
  static HWY_INLINE U32 MaskToU32(Mask m) {
    return hn::TruncateTo(DU32(), hn::And(m.v, hn::Set(DU64(), 1ull)));
  }
  static HWY_INLINE U64 MaskToU64(Mask m) {
    return hn::And(m.v, hn::Set(DU64(), 1ull));
  }

  static HWY_INLINE U32 AddU32(U32 a, U32 b) { return hn::Add(a, b); }
  static HWY_INLINE U32 SubU32(U32 a, U32 b) { return hn::Sub(a, b); }
  static HWY_INLINE U32 MulU32(U32 a, U32 b) { return hn::Mul(a, b); }
  static HWY_INLINE U64 WidenMul32(U32 a, U32 b) {
    const hn::Repartition<uint32_t, DU64> du32_rep;
#if HWY_IS_BIG_ENDIAN
    return hn::MulOdd(hn::BitCast(du32_rep, hn::PromoteTo(DU64(), a)),
                      hn::BitCast(du32_rep, hn::PromoteTo(DU64(), b)));
#else
    return hn::MulEven(hn::BitCast(du32_rep, hn::PromoteTo(DU64(), a)),
                       hn::BitCast(du32_rep, hn::PromoteTo(DU64(), b)));
#endif
  }
  static HWY_INLINE U32 AndU32(U32 a, U32 b) { return hn::And(a, b); }
  static HWY_INLINE U32 OrU32(U32 a, U32 b) { return hn::Or(a, b); }
  static HWY_INLINE U32 ShlU32(U32 a, U32 b) {
    return hn::Shl(a, hn::And(b, hn::Set(DU32(), 31u)));
  }
  static HWY_INLINE U32 ShrU32(U32 a, U32 b) {
    return hn::Shr(a, hn::And(b, hn::Set(DU32(), 31u)));
  }
  static HWY_INLINE U32 ClzU32(U32 a) { return hn::LeadingZeroCount(a); }

  static HWY_INLINE U64 AddU64(U64 a, U64 b) { return hn::Add(a, b); }
  static HWY_INLINE U64 SubU64(U64 a, U64 b) { return hn::Sub(a, b); }
  static HWY_INLINE U64 MulU64(U64 a, U64 b) { return hn::Mul(a, b); }
  static HWY_INLINE U64 DivU64(U64 a, U64 b) {
    const DU64 d;
    const auto nonzero = hn::Ne(b, hn::Zero(d));
    const U64 safe_a = hn::IfThenElseZero(nonzero, a);
    const U64 safe_b = hn::IfThenElse(nonzero, b, hn::Set(d, 1ull));
    return hn::IfThenElseZero(nonzero, hn::Div(safe_a, safe_b));
  }
  static HWY_INLINE U64 AndU64(U64 a, U64 b) { return hn::And(a, b); }
  static HWY_INLINE U64 OrU64(U64 a, U64 b) { return hn::Or(a, b); }
  static HWY_INLINE U64 ShlU64(U64 a, U64 b) {
    return hn::Shl(a, hn::And(b, hn::Set(DU64(), 63ull)));
  }
  static HWY_INLINE U64 ShrU64(U64 a, U64 b) {
    return hn::Shr(a, hn::And(b, hn::Set(DU64(), 63ull)));
  }
  static HWY_INLINE U32 ClzU64(U64 a) {
    return hn::TruncateTo(DU32(), hn::LeadingZeroCount(a));
  }

  static HWY_INLINE I64 AddI64(I64 a, I64 b) {
    return hn::BitCast(DI64(),
                       hn::Add(hn::BitCast(DU64(), a), hn::BitCast(DU64(), b)));
  }
  static HWY_INLINE I64 SubI64(I64 a, I64 b) {
    return hn::BitCast(DI64(),
                       hn::Sub(hn::BitCast(DU64(), a), hn::BitCast(DU64(), b)));
  }
  static HWY_INLINE I64 NegI64(I64 a) {
    return hn::BitCast(DI64(),
                       hn::Sub(hn::Zero(DU64()), hn::BitCast(DU64(), a)));
  }

  static HWY_INLINE Mask EqU32(U32 a, U32 b) {
    const hn::Rebind<int32_t, DU64> di32;
    const auto m32 = hn::BitCast(di32, hn::VecFromMask(DU32(), hn::Eq(a, b)));
    return Mask{hn::BitCast(DU64(), hn::PromoteTo(DI64(), m32))};
  }
  static HWY_INLINE Mask LtU32(U32 a, U32 b) {
    const hn::Rebind<int32_t, DU64> di32;
    const auto m32 = hn::BitCast(di32, hn::VecFromMask(DU32(), hn::Lt(a, b)));
    return Mask{hn::BitCast(DU64(), hn::PromoteTo(DI64(), m32))};
  }
  static HWY_INLINE Mask LeU32(U32 a, U32 b) {
    const hn::Rebind<int32_t, DU64> di32;
    const auto m32 = hn::BitCast(di32, hn::VecFromMask(DU32(), hn::Le(a, b)));
    return Mask{hn::BitCast(DU64(), hn::PromoteTo(DI64(), m32))};
  }
  static HWY_INLINE Mask EqU64(U64 a, U64 b) {
    return Mask{hn::VecFromMask(DU64(), hn::Eq(a, b))};
  }
  static HWY_INLINE Mask LtU64(U64 a, U64 b) {
    return Mask{hn::VecFromMask(DU64(), hn::Lt(a, b))};
  }
  static HWY_INLINE Mask LeU64(U64 a, U64 b) {
    return Mask{hn::VecFromMask(DU64(), hn::Le(a, b))};
  }
  static HWY_INLINE Mask EqI64(I64 a, I64 b) {
    return Mask{hn::BitCast(DU64(), hn::VecFromMask(DI64(), hn::Eq(a, b)))};
  }
  static HWY_INLINE Mask LtI64(I64 a, I64 b) {
    return Mask{hn::BitCast(DU64(), hn::VecFromMask(DI64(), hn::Lt(a, b)))};
  }
  static HWY_INLINE Mask LeI64(I64 a, I64 b) {
    return Mask{hn::BitCast(DU64(), hn::VecFromMask(DI64(), hn::Le(a, b)))};
  }

  static HWY_INLINE Mask AndMask(Mask a, Mask b) {
    return Mask{hn::And(a.v, b.v)};
  }
  static HWY_INLINE Mask OrMask(Mask a, Mask b) {
    return Mask{hn::Or(a.v, b.v)};
  }
  static HWY_INLINE Mask XorMask(Mask a, Mask b) {
    return Mask{hn::Xor(a.v, b.v)};
  }
  static HWY_INLINE Mask NotMask(Mask a) { return Mask{hn::Not(a.v)}; }

  static HWY_INLINE U32 Select(Mask c, U32 t, U32 f) {
    return hn::BitwiseIfThenElse(hn::TruncateTo(DU32(), c.v), t, f);
  }
  static HWY_INLINE Mask Select(Mask c, Mask t, Mask f) {
    return Mask{hn::BitwiseIfThenElse(c.v, t.v, f.v)};
  }
  static HWY_INLINE U64 Select(Mask c, U64 t, U64 f) {
    return hn::BitwiseIfThenElse(c.v, t, f);
  }
  static HWY_INLINE I64 Select(Mask c, I64 t, I64 f) {
    return hn::BitwiseIfThenElse(hn::BitCast(DI64(), c.v), t, f);
  }

  static HWY_INLINE F64 U64BitsToF64(U64 x) { return hn::BitCast(DF64(), x); }
  static HWY_INLINE U64 F64ToU64Bits(F64 x) { return hn::BitCast(DU64(), x); }
  static HWY_INLINE F64 AddF64(F64 a, F64 b) { return hn::Add(a, b); }
  static HWY_INLINE F64 SubF64(F64 a, F64 b) { return hn::Sub(a, b); }
  static HWY_INLINE F64 MulF64(F64 a, F64 b) { return hn::Mul(a, b); }
  static HWY_INLINE F64 DivF64(F64 a, F64 b) { return hn::Div(a, b); }
  static HWY_INLINE F64 SqrtF64(F64 a) { return hn::Sqrt(a); }
  static HWY_INLINE F64 FmaF64(F64 a, F64 b, F64 c) {
#if HWY_NATIVE_FMA
    return hn::MulAdd(a, b, c);
#else
    HWY_ALIGN double av[kWidth], bv[kWidth], cv[kWidth], rv[kWidth];
    hn::Store(a, DF64(), av);
    hn::Store(b, DF64(), bv);
    hn::Store(c, DF64(), cv);
    for (size_t w = 0; w < kWidth; ++w) rv[w] = std::fma(av[w], bv[w], cv[w]);
    return hn::Load(DF64(), rv);
#endif
  }
  static HWY_INLINE F64 NegF64(F64 a) { return hn::Neg(a); }
  static HWY_INLINE F64 AbsF64(F64 a) { return hn::Abs(a); }
  static HWY_INLINE Mask LtF64(F64 a, F64 b) {
    return Mask{hn::BitCast(DU64(), hn::VecFromMask(DF64(), hn::Lt(a, b)))};
  }
  static HWY_INLINE Mask LeF64(F64 a, F64 b) {
    return Mask{hn::BitCast(DU64(), hn::VecFromMask(DF64(), hn::Le(a, b)))};
  }
  static HWY_INLINE Mask EqF64(F64 a, F64 b) {
    return Mask{hn::BitCast(DU64(), hn::VecFromMask(DF64(), hn::Eq(a, b)))};
  }
  static HWY_INLINE F64 Select(Mask c, F64 t, F64 f) {
    return hn::BitwiseIfThenElse(hn::BitCast(DF64(), c.v), t, f);
  }
};

#ifdef JAX_TESTS_NUMERICS_VERIFIED_TUPLE_H_
// `HWY_ATTR`-safe helpers for constructing and indexing right-nested `Pair`
// tuples holding Highway SIMD vectors.
HWY_INLINE Unit HwyMakeTuple() { return Unit{}; }

template <typename T>
HWY_INLINE T HwyMakeTuple(const T& v) {
  return v;
}

template <typename T0, typename T1, typename... Ts>
HWY_INLINE Tuple<T0, T1, Ts...> HwyMakeTuple(const T0& v0, const T1& v1,
                                             const Ts&... vs) {
  return {v0, (HwyMakeTuple)(v1, vs...)};
}

template <size_t I, size_t N, typename T>
HWY_INLINE const auto& HwyGet(const T& t) {
  static_assert(I < N, "HwyGet<I, N> index out of bounds");
  if constexpr (I == 0 && N == 1) {
    return t;
  } else if constexpr (I == 0) {
    return t.v0;
  } else {
    return HwyGet<I - 1, N - 1>(t.v1);
  }
}
#endif  // JAX_TESTS_NUMERICS_VERIFIED_TUPLE_H_
