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

#include <array>
#include <cfenv>  // NOLINT(build/c++11)
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "hwy/highway.h"
#include "third_party/py/jax/tests/numerics/verified/constants.h"
#include "third_party/py/jax/tests/numerics/verified/trusted/lane.h"
#include "third_party/py/jax/tests/numerics/verified/trusted/tuple.h"
#include "xla/tsl/platform/test.h"

namespace jax::numerics_verified {
#include "third_party/py/jax/tests/numerics/verified/trusted/hwy_lane_inl.h"
namespace {

template <typename Lane>
using Bound = Tuple<typename Lane::U64, typename Lane::I64>;

template <size_t N, typename Lane>
using Ball = Pair<
    typename Lane::Mask,
    Pair<std::array<typename Lane::U32, N>,
         Pair<typename Lane::I64, Pair<Bound<Lane>, typename Lane::Mask>>>>;

template <typename Lane>
using F64Ball =
    Tuple<typename Lane::F64, typename Lane::F64, typename Lane::Mask>;

template <size_t N, typename DstLane, typename SrcBall>
Ball<N, DstLane> BroadcastBall(const SrcBall& s) {
  Ball<N, DstLane> out;
  out.v0 = DstLane::ConstMask(s.v0);
  for (size_t i = 0; i < N; ++i) out.v1.v0[i] = DstLane::ConstU32(s.v1.v0[i]);
  out.v1.v1.v0 = DstLane::ConstI64(Get<2, 5>(s));
  out.v1.v1.v1.v0.v0 = DstLane::ConstU64(Get<3, 5>(s).v0);
  out.v1.v1.v1.v0.v1 = DstLane::ConstI64(Get<3, 5>(s).v1);
  out.v1.v1.v1.v1 = DstLane::ConstMask(Get<4, 5>(s));
  return out;
}

// Thin wrappers around Lean-generated single-argument/single-return kernels.
template <size_t N, typename Lane>
Ball<N, Lane> BallFromI64(typename Lane::I64 val) {
  return generated::BallFromI64<N, Lane>(val);
}

template <size_t N, typename Lane>
Ball<N, Lane> BallFromFloat64Bits(typename Lane::U64 bits) {
  return generated::BallFromFloat64Bits<N, Lane>(bits);
}

template <size_t N, typename Lane>
Ball<N, Lane> BallNeg(const Ball<N, Lane>& a) {
  return generated::BallNeg<N, Lane>(a);
}

template <size_t N, typename Lane>
Ball<N, Lane> BallScale2(const Ball<N, Lane>& a, typename Lane::I64 shift) {
  return generated::BallScale2<N, Lane>({a, shift});
}

template <size_t N, typename Lane>
Ball<N, Lane> BallAdd(const Ball<N, Lane>& a, const Ball<N, Lane>& b) {
  return generated::BallAdd<N, Lane>({a, b});
}

template <size_t N, typename Lane>
Ball<N, Lane> BallSub(const Ball<N, Lane>& a, const Ball<N, Lane>& b) {
  return generated::BallSub<N, Lane>({a, b});
}

template <size_t N, typename Lane>
Ball<N, Lane> BallMul(const Ball<N, Lane>& a, const Ball<N, Lane>& b) {
  return generated::BallMul<N, Lane>({a, b});
}

template <size_t N, typename Lane>
Ball<N, Lane> BallDiv(const Ball<N, Lane>& a, const Ball<N, Lane>& b) {
  return generated::BallDiv<N, Lane>({a, b});
}

template <size_t N, typename Lane>
Ball<N, Lane> BallSqrt(const Ball<N, Lane>& a) {
  return generated::BallSqrt<N, Lane>(a);
}

template <size_t N, typename Lane>
Ball<N, Lane> BallExp(const Ball<N, Lane>& x, const Ball<N, Lane>& ln2,
                      size_t num_terms = 3 * N + 2) {
  return generated::BallExp<N, Lane>({num_terms, {x, ln2}});
}

uint64_t DoubleToBits(double x) {
  uint64_t b = 0;
  std::memcpy(&b, &x, sizeof(double));
  return b;
}

double BitsToDouble(uint64_t b) {
  double x = 0.0;
  std::memcpy(&x, &b, sizeof(double));
  return x;
}

// Convert a modest-exponent Ball<N, ScalarLane> to double midpoint for quick
// sanity assertions (in addition to full-precision ball containment checks).
template <size_t N>
double MidToDouble(const Ball<N, ScalarLane>& b) {
  double acc = 0.0;
  for (size_t idx = 0; idx < N; ++idx) {
    const size_t i = N - 1 - idx;
    acc = std::ldexp(acc, 28) + static_cast<double>(b.v1.v0[i]);
  }
  const double val = std::ldexp(acc, static_cast<int>(b.v1.v1.v0));
  return b.v0 ? -val : val;
}

// Rigorous check that two Ball<N, ScalarLane> intervals overlap (`|a_mid -
// b_mid| <= r_a + r_b`), evaluated at full N-digit precision.
template <size_t N>
bool BallsOverlap(const Ball<N, ScalarLane>& a, const Ball<N, ScalarLane>& b) {
  if (!a.v1.v1.v1.v1 || !b.v1.v1.v1.v1) return false;
  const auto diff = BallSub<N, ScalarLane>(a, b);
  if (!diff.v1.v1.v1.v1) return false;
  auto [lower_bound, strictly_disjoint] =
      generated::BallLowerAbsBound<N, ScalarLane>(diff);
  (void)lower_bound;
  return !strictly_disjoint;
}

// Check that `b` contains the exact integer/dyadic ball `exact` (`exact.rad
// == 0`) by checking that `0` is contained in `b - exact`.
template <size_t N>
bool BallContainsExact(const Ball<N, ScalarLane>& b,
                       const Ball<N, ScalarLane>& exact) {
  return BallsOverlap<N>(b, exact);
}

// Extract the integer floor of a positive Ball<N, ScalarLane> as a decimal
// string (for comparing 70+ digits of pi and ln(2)).
template <size_t N>
std::string FloorDecimalString(const Ball<N, ScalarLane>& b) {
  // Shift b.mid by b.exp to get integer digits in base 2^28.
  std::array<uint32_t, N> int_digits{};
  if (b.v1.v1.v0 >= 0) {
    int_digits = generated::BigUIntShlBits<N, ScalarLane>(
                     {b.v1.v0, static_cast<uint32_t>(b.v1.v1.v0)})
                     .v0;
  } else {
    int_digits = generated::BigUIntShrBits<N, ScalarLane>(
                     {b.v1.v0, static_cast<uint32_t>(-b.v1.v1.v0)})
                     .v0;
  }
  std::string rev_digits;
  while (true) {
    if (generated::BigUIntIsZero<N, ScalarLane>(int_digits)) break;
    auto [q, q_rest] =
        generated::BigUIntDivU32<N, ScalarLane>({int_digits, 10u});
    auto [rem, ok] = q_rest;
    (void)ok;
    rev_digits.push_back(static_cast<char>('0' + rem));
    int_digits = q;
  }
  if (rev_digits.empty()) return "0";
  return std::string(rev_digits.rbegin(), rev_digits.rend());
}

// Verifies BallFromFloat64Bits decodes finite zeros, normals, subnormals, and
// DBL_MAX with zero radius, and marks infinities/NaN invalid.
TEST(BallTest, FromFloat64BitsDecodesNormalsSubnormalsAndSpecials) {
  constexpr size_t N = 10;
  const double min_sub = std::numeric_limits<double>::denorm_min();  // 2^-1074
  const double min_norm = std::numeric_limits<double>::min();        // 2^-1022
  const double max_fin = std::numeric_limits<double>::max();

  for (double v : {0.0, -0.0, 1.0, -1.0, 0.5, -0.25, 1.0 - std::ldexp(1.0, -53),
                   min_sub, -min_sub, min_norm, -min_norm, max_fin, -max_fin}) {
    const auto b = BallFromFloat64Bits<N, ScalarLane>(DoubleToBits(v));
    ASSERT_TRUE(b.v1.v1.v1.v1) << "v=" << v;
    EXPECT_EQ(b.v1.v1.v1.v0.v0, 0ull);
    EXPECT_DOUBLE_EQ(MidToDouble(b), v);
  }

  for (double non_fin : {std::numeric_limits<double>::infinity(),
                         -std::numeric_limits<double>::infinity(),
                         std::numeric_limits<double>::quiet_NaN()}) {
    const auto b = BallFromFloat64Bits<N, ScalarLane>(DoubleToBits(non_fin));
    EXPECT_FALSE(b.v1.v1.v1.v1);
  }
}

// Verifies 280-bit (N=10) ball containment and radius tightness across
// division/sqrt identities, exact/inexact deep cancellation, subnormal zero
// addition, and invalidation on zero-straddling div or negative sqrt.
TEST(BallTest, AlgebraicIdentitiesCancellationAndSubnormals) {
  constexpr size_t N = 10;  // 280 bits
  const auto zero = BallFromI64<N, ScalarLane>(0);
  const auto one = BallFromI64<N, ScalarLane>(1);
  const auto two = BallFromI64<N, ScalarLane>(2);
  const auto three = BallFromI64<N, ScalarLane>(3);
  const auto seven = BallFromI64<N, ScalarLane>(7);

  // (1 / 3) * 3 and (1 / 7) * 7 contain 1 with ~280-bit tightness.
  const auto third = BallDiv<N, ScalarLane>(one, three);
  ASSERT_TRUE(third.v1.v1.v1.v1);
  const auto third_times_3 = BallMul<N, ScalarLane>(third, three);
  EXPECT_TRUE(BallContainsExact(third_times_3, one));
  EXPECT_LT(third_times_3.v1.v1.v1.v0.v1 + 30, -270);

  const auto seventh = BallDiv<N, ScalarLane>(one, seven);
  const auto seventh_times_7 = BallMul<N, ScalarLane>(seventh, seven);
  EXPECT_TRUE(BallContainsExact(seventh_times_7, one));
  EXPECT_LT(seventh_times_7.v1.v1.v1.v0.v1 + 30, -270);

  // sqrt(2)^2 contains 2; sqrt(2^-1074)^2 contains 2^-1074; sqrt(2^-1073)^2
  // contains 2^-1073 (testing both even and odd extreme subnormal exponents).
  const auto s2 = BallSqrt<N, ScalarLane>(two);
  ASSERT_TRUE(s2.v1.v1.v1.v1);
  const auto s2_sq = BallMul<N, ScalarLane>(s2, s2);
  EXPECT_TRUE(BallContainsExact(s2_sq, two));
  EXPECT_LT(s2_sq.v1.v1.v1.v0.v1 + 30, -270);

  for (int exp_val : {-1074, -1073, -1, 0, 1, 1023}) {
    const auto p2 = BallScale2<N, ScalarLane>(one, exp_val);
    const auto sp2 = BallSqrt<N, ScalarLane>(p2);
    ASSERT_TRUE(sp2.v1.v1.v1.v1) << "exp=" << exp_val;
    const auto sp2_sq = BallMul<N, ScalarLane>(sp2, sp2);
    EXPECT_TRUE(BallContainsExact(sp2_sq, p2)) << "exp=" << exp_val;
  }

  // Deep cancellation: ((1 + 2^-200) - 1) * 2^200 == 1 exactly in 280-bit mid.
  const auto tiny = BallScale2<N, ScalarLane>(one, -200);
  const auto one_plus_tiny = BallAdd<N, ScalarLane>(one, tiny);
  const auto cancelled = BallSub<N, ScalarLane>(one_plus_tiny, one);
  const auto recovered = BallScale2<N, ScalarLane>(cancelled, 200);
  EXPECT_TRUE(BallContainsExact(recovered, one));
  EXPECT_EQ(recovered.v1.v1.v1.v0.v0, 0ull);

  // Inexact deep cancellation: ((1 + 2^-200 / 3) - 1) * 2^200 encloses 1/3
  // with >70 bits of remaining certified accuracy.
  const auto tiny_third = BallDiv<N, ScalarLane>(tiny, three);
  const auto one_plus_tiny_third = BallAdd<N, ScalarLane>(one, tiny_third);
  const auto cancelled_third = BallSub<N, ScalarLane>(one_plus_tiny_third, one);
  const auto recovered_third = BallScale2<N, ScalarLane>(cancelled_third, 200);
  const auto recovered_times_3 = BallMul<N, ScalarLane>(recovered_third, three);
  EXPECT_TRUE(BallContainsExact(recovered_times_3, one));
  EXPECT_GT(recovered_times_3.v1.v1.v1.v0.v0, 0ull);
  EXPECT_LT(recovered_times_3.v1.v1.v1.v0.v1 + 30, -70);

  // Adding zero to 2^-1074 preserves exact value and zero radius.
  const auto min_sub = BallScale2<N, ScalarLane>(one, -1074);
  const auto z_plus_sub = BallAdd<N, ScalarLane>(zero, min_sub);
  const auto sub_plus_z = BallAdd<N, ScalarLane>(min_sub, zero);
  EXPECT_TRUE(BallContainsExact(z_plus_sub, min_sub));
  EXPECT_TRUE(BallContainsExact(sub_plus_z, min_sub));
  EXPECT_EQ(z_plus_sub.v1.v1.v1.v0.v0, 0ull);
  EXPECT_EQ(sub_plus_z.v1.v1.v1.v0.v0, 0ull);

  // Division by ball containing zero and sqrt of negative ball mark
  // valid=false.
  Ball<N, ScalarLane> straddle_zero = zero;
  straddle_zero.v1.v1.v1.v0.v0 = 0x20000000ull;
  straddle_zero.v1.v1.v1.v0.v1 = -100;
  EXPECT_FALSE((BallDiv<N, ScalarLane>(one, straddle_zero).v1.v1.v1.v1));
  EXPECT_FALSE((BallSqrt<N, ScalarLane>(straddle_zero).v1.v1.v1.v1));
  EXPECT_FALSE(
      (BallSqrt<N, ScalarLane>(BallNeg<N, ScalarLane>(one)).v1.v1.v1.v1));

  // Exact [0, 0] sqrt succeeds with exact [0, 0].
  const auto sqrt_zero = BallSqrt<N, ScalarLane>(zero);
  EXPECT_TRUE(sqrt_zero.v1.v1.v1.v1);
  EXPECT_EQ(sqrt_zero.v1.v1.v1.v0.v0, 0ull);
  EXPECT_DOUBLE_EQ(MidToDouble(sqrt_zero), 0.0);
}

// Verifies Lean-certified pi and ln(2) match 70+ decimal digits and all derived
// CertifiedConstants fields satisfy their defining algebraic identities.
TEST(BallTest, PiAndLn2Match70DecimalDigits) {
  constexpr size_t N = 10;  // 280 bits (~84 decimal digits)
  const auto& c = CertifiedConstants<N>::Get();
  ASSERT_TRUE(c.ln2.v1.v1.v1.v1);
  ASSERT_TRUE(c.pi.v1.v1.v1.v1);
  EXPECT_LT(c.ln2.v1.v1.v1.v0.v1 + 30, -270);
  EXPECT_LT(c.pi.v1.v1.v1.v0.v1 + 30, -268);

  // Multiply by 10^70 and compare decimal expansion.
  auto ten = BallFromI64<N, ScalarLane>(10);
  auto pow10 = BallFromI64<N, ScalarLane>(1);
  for (int i = 0; i < 70; ++i) {
    pow10 = BallMul<N, ScalarLane>(pow10, ten);
  }

  const auto pi_scaled = BallMul<N, ScalarLane>(c.pi, pow10);
  const auto ln2_scaled = BallMul<N, ScalarLane>(c.ln2, pow10);

  EXPECT_EQ(FloorDecimalString(pi_scaled),
            "314159265358979323846264338327950288419716939937510582097494459230"
            "78164");
  EXPECT_EQ(
      FloorDecimalString(ln2_scaled),
      "6931471805599453094172321214581765680755001343602552541206800094933936");

  // Verify all derived fields from Lean-extracted `BallMathConstants`.
  const auto one = BallFromI64<N, ScalarLane>(1);
  const auto two = BallFromI64<N, ScalarLane>(2);
  ASSERT_TRUE(c.sqrt2.v1.v1.v1.v1);
  ASSERT_TRUE(c.inv_sqrt2.v1.v1.v1.v1);
  ASSERT_TRUE(c.sqrt_pi.v1.v1.v1.v1);
  ASSERT_TRUE(c.inv_sqrt_pi.v1.v1.v1.v1);
  ASSERT_TRUE(c.two_over_sqrt_pi.v1.v1.v1.v1);
  ASSERT_TRUE(c.sqrt_two_over_pi.v1.v1.v1.v1);
  ASSERT_TRUE(c.sqrt_two_pi.v1.v1.v1.v1);

  EXPECT_TRUE(BallContainsExact(BallMul<N, ScalarLane>(c.sqrt2, c.sqrt2), two));
  EXPECT_TRUE(
      BallContainsExact(BallMul<N, ScalarLane>(c.sqrt2, c.inv_sqrt2), one));
  EXPECT_TRUE(BallsOverlap(BallMul<N, ScalarLane>(c.sqrt_pi, c.sqrt_pi), c.pi));
  EXPECT_TRUE(
      BallContainsExact(BallMul<N, ScalarLane>(c.sqrt_pi, c.inv_sqrt_pi), one));
  EXPECT_TRUE(BallContainsExact(
      BallMul<N, ScalarLane>(c.sqrt_pi, c.two_over_sqrt_pi), two));
  EXPECT_TRUE(BallContainsExact(
      BallMul<N, ScalarLane>(
          BallMul<N, ScalarLane>(c.sqrt_two_over_pi, c.sqrt_two_over_pi), c.pi),
      two));
  EXPECT_TRUE(BallsOverlap(BallMul<N, ScalarLane>(c.sqrt_two_pi, c.sqrt_two_pi),
                           BallScale2<N, ScalarLane>(c.pi, 1)));
}

// Verifies BallExp identities (exp(0)=1, exp(+-ln 2), exp(x)*exp(-x)=1, and
// exp(a+b)=exp(a)*exp(b)) including extreme tail exponents down to -10000.
TEST(BallTest, ExpIdentitiesAndExtremeGaussianTails) {
  constexpr size_t N = 10;
  const auto& c = CertifiedConstants<N>::Get();
  const auto zero = BallFromI64<N, ScalarLane>(0);
  const auto one = BallFromI64<N, ScalarLane>(1);
  const auto two = BallFromI64<N, ScalarLane>(2);
  const auto half = BallScale2<N, ScalarLane>(one, -1);

  // exp(0) contains 1; exp(ln 2) contains 2; exp(-ln 2) contains 1/2.
  EXPECT_TRUE(BallContainsExact(BallExp<N, ScalarLane>(zero, c.ln2), one));
  const auto exp_ln2 = BallExp<N, ScalarLane>(c.ln2, c.ln2);
  EXPECT_TRUE(BallContainsExact(exp_ln2, two));
  EXPECT_LT(exp_ln2.v1.v1.v1.v0.v1 + 30, -265);

  const auto exp_neg_ln2 =
      BallExp<N, ScalarLane>(BallNeg<N, ScalarLane>(c.ln2), c.ln2);
  EXPECT_TRUE(BallContainsExact(exp_neg_ln2, half));

  // Homomorphism exp(x) * exp(-x) == 1 and exp(a + b) overlaps exp(a) * exp(b),
  // including extreme tail exponent x = -745 (exp(-745) ~ 2^-1074.8) and
  // -10000.
  for (double xd : {-10000.0, -745.0, -100.25, -1.5, -0.001953125, -1e-30,
                    1e-30, 0.125, 0.693147, 3.75, 50.5, 709.0}) {
    const auto xb = BallFromFloat64Bits<N, ScalarLane>(DoubleToBits(xd));
    const auto nxb = BallNeg<N, ScalarLane>(xb);
    const auto ex = BallExp<N, ScalarLane>(xb, c.ln2);
    const auto enx = BallExp<N, ScalarLane>(nxb, c.ln2);
    ASSERT_TRUE(ex.v1.v1.v1.v1) << "xd=" << xd;
    ASSERT_TRUE(enx.v1.v1.v1.v1) << "xd=" << xd;
    const auto prod = BallMul<N, ScalarLane>(ex, enx);
    EXPECT_TRUE(BallContainsExact(prod, one)) << "xd=" << xd;

    if (std::abs(xd) <= 300.0) {
      const auto yb = BallFromFloat64Bits<N, ScalarLane>(DoubleToBits(1.75));
      const auto lhs =
          BallExp<N, ScalarLane>(BallAdd<N, ScalarLane>(xb, yb), c.ln2);
      const auto rhs =
          BallMul<N, ScalarLane>(ex, BallExp<N, ScalarLane>(yb, c.ln2));
      EXPECT_TRUE(BallsOverlap(lhs, rhs)) << "xd=" << xd;
    }
  }
}

// Verifies HwyRegLane SIMD execution of BallAdd, BallDiv, and BallExp matches
// ScalarLane bit-for-bit across limbs, exponents, radii, and validity masks.
TEST(BallTest, HwyRegLaneExpAndAlgebraMatchScalar) {
  constexpr size_t N = 10;
  constexpr size_t W = HwyRegLane::kWidth;
  using Batch = HwyRegLane;
  namespace hn = hwy::HWY_NAMESPACE;

  const auto& c = CertifiedConstants<N>::Get();
  const auto ln2_b = BroadcastBall<N, Batch>(c.ln2);

  const std::array<double, 8> xs = {0.0,    -745.0, -10.5, -0.25,
                                    1e-100, 0.3,    2.5,   100.0};
  const std::array<double, 8> ys = {1.0,   2.0,   -3.5, 0.125,
                                    1e-50, -0.75, 16.0, 0.5};

  HWY_ALIGN uint64_t x_arr[W], y_arr[W];
  for (size_t w = 0; w < W; ++w) {
    x_arr[w] = DoubleToBits(xs[w % xs.size()]);
    y_arr[w] = DoubleToBits(ys[w % ys.size()]);
  }
  const auto x_bits = hn::Load(Batch::DU64(), x_arr);
  const auto y_bits = hn::Load(Batch::DU64(), y_arr);

  const auto xb = BallFromFloat64Bits<N, Batch>(x_bits);
  const auto yb = BallFromFloat64Bits<N, Batch>(y_bits);
  const auto sum_b = BallAdd<N, Batch>(xb, yb);
  const auto div_b = BallDiv<N, Batch>(xb, yb);
  const auto exp_b = BallExp<N, Batch>(xb, ln2_b);

  HWY_ALIGN uint32_t sum_m[W], div_m[W], exp_m[W];
  HWY_ALIGN int64_t exp_e[W], exp_re[W];
  HWY_ALIGN uint64_t sum_v[W], div_v[W], exp_v[W], exp_rm[W];
  hn::Store(HwyGet<4, 5>(sum_b).v, Batch::DU64(), sum_v);
  hn::Store(HwyGet<4, 5>(div_b).v, Batch::DU64(), div_v);
  hn::Store(HwyGet<4, 5>(exp_b).v, Batch::DU64(), exp_v);
  hn::Store(HwyGet<2, 5>(exp_b), Batch::DI64(), exp_e);
  hn::Store(HwyGet<3, 5>(exp_b).v0, Batch::DU64(), exp_rm);
  hn::Store(HwyGet<3, 5>(exp_b).v1, Batch::DI64(), exp_re);

  for (size_t w = 0; w < W; ++w) {
    const auto xs_s = BallFromFloat64Bits<N, ScalarLane>(x_arr[w]);
    const auto ys_s = BallFromFloat64Bits<N, ScalarLane>(y_arr[w]);
    const auto sum_s = BallAdd<N, ScalarLane>(xs_s, ys_s);
    const auto div_s = BallDiv<N, ScalarLane>(xs_s, ys_s);
    const auto exp_s = BallExp<N, ScalarLane>(xs_s, c.ln2);
    EXPECT_EQ(sum_v[w] != 0ull, sum_s.v1.v1.v1.v1);
    EXPECT_EQ(div_v[w] != 0ull, div_s.v1.v1.v1.v1);
    EXPECT_EQ(exp_v[w] != 0ull, exp_s.v1.v1.v1.v1);
    EXPECT_EQ(exp_e[w], exp_s.v1.v1.v0);
    EXPECT_EQ(exp_rm[w], exp_s.v1.v1.v1.v0.v0);
    EXPECT_EQ(exp_re[w], exp_s.v1.v1.v1.v0.v1);
  }
  for (size_t i = 0; i < N; ++i) {
    hn::Store(sum_b.v1.v0[i], Batch::DU32(), sum_m);
    hn::Store(div_b.v1.v0[i], Batch::DU32(), div_m);
    hn::Store(exp_b.v1.v0[i], Batch::DU32(), exp_m);
    for (size_t w = 0; w < W; ++w) {
      const auto xs_s = BallFromFloat64Bits<N, ScalarLane>(x_arr[w]);
      const auto ys_s = BallFromFloat64Bits<N, ScalarLane>(y_arr[w]);
      EXPECT_EQ(sum_m[w], (Get<1, 5>(BallAdd<N, ScalarLane>(xs_s, ys_s))[i]));
      EXPECT_EQ(div_m[w], (Get<1, 5>(BallDiv<N, ScalarLane>(xs_s, ys_s))[i]));
      EXPECT_EQ(exp_m[w], (Get<1, 5>(BallExp<N, ScalarLane>(xs_s, c.ln2))[i]));
    }
  }
}

// Verifies BoundScale2 rejects two's-complement int64 exponent wraparound and
// out-of-range (>2^40) exponents while allowing valid in-range and zero bounds.
TEST(BallTest, BoundScale2RejectsInt64ExponentWraparound) {
  constexpr int64_t kI64Max = std::numeric_limits<int64_t>::max();
  constexpr int64_t kI64Min = std::numeric_limits<int64_t>::min();
  constexpr int64_t kMaxBoundExp = 1ll << 40;

  // INT64_MAX + INT64_MAX wraps to -2 in two's complement; must be rejected.
  Bound<ScalarLane> max_bnd{1ull, kI64Max};
  EXPECT_FALSE((generated::BoundScale2<10, ScalarLane>({max_bnd, kI64Max}).v1));

  // INT64_MIN + INT64_MIN wraps to 0 in two's complement; must be rejected.
  Bound<ScalarLane> min_bnd{1ull, kI64Min};
  EXPECT_FALSE((generated::BoundScale2<10, ScalarLane>({min_bnd, kI64Min}).v1));

  // Out-of-range a.exp or shift individually must be rejected.
  EXPECT_FALSE((generated::BoundScale2<10, ScalarLane>({max_bnd, 0ll}).v1));

  Bound<ScalarLane> unit_bnd{1ull, 0ll};
  EXPECT_FALSE(
      (generated::BoundScale2<10, ScalarLane>({unit_bnd, kI64Max}).v1));

  Bound<ScalarLane> over_exp{0x20000000ull, kMaxBoundExp + 1};
  EXPECT_FALSE((generated::BoundScale2<10, ScalarLane>({over_exp, -10ll}).v1));

  // Valid in-range scaling still succeeds.
  Bound<ScalarLane> normal_bnd{0x20000000ull, 10ll};
  {
    auto [out, ok] = generated::BoundScale2<10, ScalarLane>({normal_bnd, -3ll});
    EXPECT_TRUE(ok);
    EXPECT_EQ(out.v0, 0x20000000ull);
    EXPECT_EQ(out.v1, 7ll);
  }

  Bound<ScalarLane> zero_bnd{0ull, 0ll};
  {
    auto [out, ok] = generated::BoundScale2<10, ScalarLane>({zero_bnd, 100ll});
    EXPECT_TRUE(ok);
    EXPECT_EQ(out.v0, 0ull);
    EXPECT_EQ(out.v1, 0ll);
  }
}

// Verifies FTZ ULP error continuity across the (sub_span, tiny) gap, flushing
// of both-subnormal pairs, NaN propagation, and out-of-range emin rejection.
TEST(BallTest, UlpFtzSubSpanGapIsContinuous) {
  // float32 parameters: p=24, emin=-126, emax=127, ftz=true.
  // tiny = 2^-126, ulp_tiny = 2^-149, sub_span = 2^-126 - 2^-149.
  constexpr size_t N = 10;
  constexpr uint32_t kP = 24u;
  constexpr int64_t kEmin = -126;
  constexpr int64_t kEmax = 127;

  const double tiny = std::ldexp(1.0, -126);
  const double ulp_tiny = std::ldexp(1.0, -149);
  const double half_ulp_tiny = std::ldexp(1.0, -150);
  const double quarter_ulp_tiny = std::ldexp(1.0, -151);
  const double sub_span = tiny - ulp_tiny;

  const auto ref_tiny = BallFromFloat64Bits<N, ScalarLane>(DoubleToBits(tiny));
  ASSERT_TRUE(ref_tiny.v1.v1.v1.v1);

  // c in (sub_span, tiny), same sign as ref = +tiny:
  // collapse(c) = c - sub_span = +0.5 * ulp_tiny, collapse(ref) = +ulp_tiny,
  // so ULP error = (0.5 - 1.0) = -0.5 ULP (matches _ulp_diff_mpmath).
  const double c_pos_gap = tiny - half_ulp_tiny;
  {
    auto [err_bits, _p_zm_decided] =
        generated::UlpFromBall<N, ScalarLane>(MakeTuple(
            DoubleToBits(c_pos_gap), ref_tiny, kP, kEmin, kEmax, /*ftz=*/true));
    auto [zm, decided] = _p_zm_decided;
    EXPECT_TRUE(decided);
    EXPECT_FALSE(zm);
    EXPECT_DOUBLE_EQ(BitsToDouble(err_bits), -0.5);
  }

  // Opposite sign: c = -(tiny - 0.5 * ulp_tiny), ref = +tiny:
  // collapse(c) = -0.5 * ulp_tiny, collapse(ref) = +ulp_tiny -> -1.5 ULP.
  {
    auto [err_bits, _p_zm_decided] = generated::UlpFromBall<N, ScalarLane>(
        MakeTuple(DoubleToBits(-c_pos_gap), ref_tiny, kP, kEmin, kEmax,
                  /*ftz=*/true));
    auto [zm, decided] = _p_zm_decided;
    EXPECT_TRUE(decided);
    EXPECT_FALSE(zm);
    EXPECT_DOUBLE_EQ(BitsToDouble(err_bits), -1.5);
  }

  // Direct UlpComputeErrBall check for c in (sub_span, tiny):
  {
    auto [err_ball, eb_rest] = generated::UlpComputeErrBall<N, ScalarLane>(
        MakeTuple(DoubleToBits(c_pos_gap), ref_tiny,
                  MakeTuple(kP, kEmin, kEmax, /*ftz=*/true),
                  MakeTuple(/*ulp_exp=*/int64_t{-149}, /*near_ovf=*/false,
                            /*tny_lt=*/false, /*r_is_neg=*/false,
                            /*same_sign=*/true)));
    auto [ftz_both_sub, err_prep_dec] = eb_rest;
    EXPECT_FALSE(ftz_both_sub);
    EXPECT_TRUE(err_prep_dec);
    EXPECT_TRUE(err_ball.v1.v1.v1.v1);
    EXPECT_DOUBLE_EQ(MidToDouble(err_ball), -0.5);
  }

  // Boundary c == sub_span collapses to 0 -> -1.0 ULP.
  {
    auto [err_bits, _p_zm_decided] =
        generated::UlpFromBall<N, ScalarLane>(MakeTuple(
            DoubleToBits(sub_span), ref_tiny, kP, kEmin, kEmax, /*ftz=*/true));
    auto [zm, decided] = _p_zm_decided;
    (void)zm;
    EXPECT_TRUE(decided);
    EXPECT_DOUBLE_EQ(BitsToDouble(err_bits), -1.0);
  }

  // Both c and ref strictly < tiny (even inside (sub_span, tiny)) flush to 0.
  const auto ref_sub =
      BallFromFloat64Bits<N, ScalarLane>(DoubleToBits(tiny - quarter_ulp_tiny));
  {
    auto [err_bits, _p_zm_decided] =
        generated::UlpFromBall<N, ScalarLane>(MakeTuple(
            DoubleToBits(c_pos_gap), ref_sub, kP, kEmin, kEmax, /*ftz=*/true));
    auto [zm, decided] = _p_zm_decided;
    (void)zm;
    EXPECT_TRUE(decided);
    EXPECT_DOUBLE_EQ(BitsToDouble(err_bits), 0.0);
  }

  // Opposite-sign both subnormal inside (sub_span, tiny) also flush to 0.
  {
    auto [err_bits, _p_zm_decided] =
        generated::UlpFromBall<N, ScalarLane>(MakeTuple(
            DoubleToBits(-c_pos_gap), ref_sub, kP, kEmin, kEmax, /*ftz=*/true));
    auto [zm, decided] = _p_zm_decided;
    (void)zm;
    EXPECT_TRUE(decided);
    EXPECT_DOUBLE_EQ(BitsToDouble(err_bits), 0.0);
  }

  // NaN computed value against a finite reference returns quiet NaN err_bits.
  {
    auto [err_bits, _p_zm_decided] = generated::UlpFromBall<N, ScalarLane>(
        MakeTuple(DoubleToBits(std::numeric_limits<double>::quiet_NaN()),
                  ref_tiny, kP, kEmin, kEmax, /*ftz=*/false));
    auto [zm, decided] = _p_zm_decided;
    EXPECT_TRUE(decided);
    EXPECT_FALSE(zm);
    EXPECT_TRUE(std::isnan(BitsToDouble(err_bits)));
  }

  // Out-of-range emin invalidates tiny; under ftz=true, err_prep_dec must be
  // false even when use_direct would otherwise trigger.
  const auto one = BallFromI64<N, ScalarLane>(1);
  auto [err_ball, eb_rest] = generated::UlpComputeErrBall<N, ScalarLane>(
      MakeTuple(DoubleToBits(1.0), one,
                MakeTuple(kP, int64_t{1ll << 41}, kEmax, /*ftz=*/true),
                MakeTuple(/*ulp_exp=*/int64_t{-23}, /*near_ovf=*/false,
                          /*tny_lt=*/false, /*r_is_neg=*/false,
                          /*same_sign=*/true)));
  auto [ftz_both_sub, err_prep_dec] = eb_rest;
  (void)err_ball;
  (void)ftz_both_sub;
  EXPECT_FALSE(err_prep_dec);
}

// Verifies BallLn2, BallArctanInvU32, and BallExp reject out-of-range series
// counts (0, >1e8, 2^32+1, SIZE_MAX), invalid m, and N=1 immediately.
TEST(BallTest, OutOfRangeSeriesCountsRejectedImmediately) {
  constexpr size_t N = 10;
  constexpr size_t kWrapTerms = (1ull << 32) + 1ull;
  constexpr size_t kMaxSize = std::numeric_limits<size_t>::max();
  const auto& c = CertifiedConstants<N>::Get();
  const auto zero = BallFromI64<N, ScalarLane>(0);
  const auto one = BallFromI64<N, ScalarLane>(1);

  // BallLn2: valid iff 1 <= num_terms <= 100000000.
  for (size_t bad : {size_t{0}, size_t{100000001}, kWrapTerms, kMaxSize}) {
    EXPECT_FALSE((generated::BallLn2<N, ScalarLane>(bad).v1.v1.v1.v1))
        << "BallLn2 num_terms=" << bad;
  }
  EXPECT_TRUE((generated::BallLn2<N, ScalarLane>(1u).v1.v1.v1.v1));

  // BallArctanInvU32: valid iff 1 <= num_terms <= 100000000 and 2 <= m <=
  // 65535.
  for (size_t bad : {size_t{0}, size_t{100000001}, kWrapTerms, kMaxSize}) {
    EXPECT_FALSE(
        (generated::BallArctanInvU32<N, ScalarLane>({bad, 5u}).v1.v1.v1.v1))
        << "BallArctanInvU32 num_terms=" << bad;
  }
  {
    EXPECT_FALSE(
        (generated::BallArctanInvU32<N, ScalarLane>({1u, 1u}).v1.v1.v1.v1));
    EXPECT_FALSE(
        (generated::BallArctanInvU32<N, ScalarLane>({1u, 65536u}).v1.v1.v1.v1));
    EXPECT_TRUE(
        (generated::BallArctanInvU32<N, ScalarLane>({1u, 5u}).v1.v1.v1.v1));
  }

  // BallExp: valid iff 1 <= num_terms <= 100000000 and N >= 2.
  for (size_t bad : {size_t{0}, size_t{100000001}, kWrapTerms, kMaxSize}) {
    EXPECT_FALSE((generated::BallExp<N, ScalarLane>(MakeTuple(bad, zero, c.ln2))
                      .v1.v1.v1.v1))
        << "BallExp num_terms=" << bad;
  }
  {
    auto out =
        generated::BallExp<N, ScalarLane>(MakeTuple(uint64_t{1}, zero, c.ln2));
    EXPECT_TRUE(out.v1.v1.v1.v1);
    EXPECT_TRUE(BallContainsExact(out, one));
  }
  {
    // Verify N = 1 compiles cleanly and rejects at runtime.
    Ball<1, ScalarLane> x1 = BallFromI64<1, ScalarLane>(0);
    Ball<1, ScalarLane> ln2_1 = BallFromI64<1, ScalarLane>(1);
    EXPECT_FALSE(
        (generated::BallExp<1, ScalarLane>(MakeTuple(uint64_t{10}, x1, ln2_1))
             .v1.v1.v1.v1));
  }
}

// Verifies CheckFpEnvironment succeeds under default RNE and rejects FE_UPWARD.
TEST(BallTest, CheckFpEnvironmentSucceeds) {
  // Default process FP environment must be IEEE-754 RNE with FTZ/DAZ disabled.
  EXPECT_EQ(CheckFpEnvironment(), nullptr);
  const int orig_round = std::fegetround();
  if (std::fesetround(FE_UPWARD) == 0) {
    EXPECT_NE(CheckFpEnvironment(), nullptr);
    ASSERT_EQ(std::fesetround(orig_round), 0);
    EXPECT_EQ(CheckFpEnvironment(), nullptr);
  }
}

// Verifies Tier-0 F64Ball interval enclosure for add/sub/div, rejection of
// zero-straddling divisors, 2^900 overflow guard, and invalid propagation.
TEST(BallTest, F64BallArithmeticAndGuards) {
  constexpr size_t N = 1;

  // 1. Add: 0.1 + 0.2 must enclose exact 3/10.
  {
    auto [lo, _p_hi_valid] = generated::F64BallAdd<N, ScalarLane>(
        {{0.1, {0.1, true}}, {0.2, {0.2, true}}});
    auto [hi, valid] = _p_hi_valid;
    ASSERT_TRUE(valid);
    EXPECT_LT(lo, hi);
    EXPECT_LE(lo, 0.3);
    EXPECT_GE(hi, 0.3);
  }

  // 2. Sub: 1.0 - 1.0 is exact 0.
  {
    auto [lo, _p_hi_valid] = generated::F64BallSub<N, ScalarLane>(
        {{1.0, {1.0, true}}, {1.0, {1.0, true}}});
    auto [hi, valid] = _p_hi_valid;
    ASSERT_TRUE(valid);
    EXPECT_LE(lo, 0.0);
    EXPECT_GE(hi, 0.0);
  }

  // 3. Div: 1.0 / 3.0 encloses 1/3; dividing by interval containing 0 fails.
  {
    auto [lo, _p_hi_valid] = generated::F64BallDiv<N, ScalarLane>(
        {{1.0, {1.0, true}}, {3.0, {3.0, true}}});
    auto [hi, valid] = _p_hi_valid;
    ASSERT_TRUE(valid);
    EXPECT_LT(lo * 3.0, 1.0 + 1e-14);
    EXPECT_GT(hi * 3.0, 1.0 - 1e-14);
  }

  EXPECT_FALSE((generated::F64BallDiv<N, ScalarLane>(
                    {{1.0, {1.0, true}}, {-0.1, {0.1, true}}})
                    .v1.v1));

  // 4. Overflow beyond 2^900 band fails; invalid input propagates.
  const double big = std::ldexp(1.0, 900);
  EXPECT_FALSE((generated::F64BallAdd<N, ScalarLane>(
                    {{big, {big, true}}, {big, {big, true}}})
                    .v1.v1));

  EXPECT_FALSE((generated::F64BallAdd<N, ScalarLane>(
                    {{1.0, {1.0, false}}, {1.0, {1.0, true}}})
                    .v1.v1));
}

// Verifies UlpFromF64Ball agrees with high-precision UlpFromBall on decided
// cases across f16/bf16/f32/f64, and defers (decided=false) on ambiguous edges.
TEST(BallTest, UlpFromF64BallVsUlpFromBall) {
  constexpr size_t N = 10;
  const double f32_ulp = std::ldexp(1.0, -23);
  struct Case {
    double c;
    double ref_lo;
    double ref_hi;
    uint32_t p;
    int64_t emin;
    int64_t emax;
    bool ftz;
    bool expect_decided;
  };
  const std::vector<Case> cases = {
      // Exact zero-error hits across float32, float16, bfloat16, and float64.
      {1.5, 1.5, 1.5, 24u, -126, 127, false, true},
      {-1.5, -1.5, -1.5, 11u, -14, 15, false, true},
      {3.25, 3.25, 3.25, 8u, -126, 127, false, true},
      {1.25, 1.25, 1.25, 53u, -1022, 1023, false, true},
      // Nonzero errors cleanly inside a half-ULP bucket (including FTZ).
      {1.0 + 0.25 * f32_ulp, 1.0, 1.0 + 1e-12, 24u, -126, 127, false, true},
      {1.0 - 0.75 * f32_ulp, 1.0, 1.0 + 1e-12, 24u, -126, 127, false, true},
      {-1.0 - 1.25 * f32_ulp, -1.0 - 1e-12, -1.0, 24u, -126, 127, false, true},
      {1.0 + 0.501 * f32_ulp, 1.0, 1.0 + 1e-12, 24u, -126, 127, false, true},
      {1.0 + 0.499 * f32_ulp, 1.0, 1.0 + 1e-12, 24u, -126, 127, false, true},
      {1.0 + 0.25 * f32_ulp, 1.0, 1.0 + 1e-12, 24u, -126, 127, true, true},
      // Undecided: straddles 0.5-ULP boundary, straddles 0-ULP, or lies in
      // subnormal/near-underflow guard zone requiring higher-precision
      // fallback.
      {1.0 + 0.5 * f32_ulp, 1.0 - 1e-12, 1.0 + 1e-12, 24u, -126, 127, false,
       false},
      {1.0, 0.999999999999, 1.000000000001, 24u, -126, 127, false, false},
      {std::ldexp(1.0, -130), std::ldexp(1.0, -130),
       std::ldexp(1.0, -130) + std::ldexp(1.0, -160), 24u, -126, 127, false,
       false},
      {std::ldexp(1.0, -1000), std::ldexp(1.0, -1000) - std::ldexp(1.0, -1050),
       std::ldexp(1.0, -1000), 53u, -1022, 1023, false, false},
  };

  for (size_t i = 0; i < cases.size(); ++i) {
    const auto& tc = cases[i];
    auto [err_f64, f64_rest] = generated::UlpFromF64Ball<N, ScalarLane>(
        MakeTuple(DoubleToBits(tc.c), MakeTuple(tc.ref_lo, tc.ref_hi, true),
                  tc.p, tc.emin, tc.emax, tc.ftz));
    auto [zm_f64, dec_f64] = f64_rest;
    EXPECT_EQ(dec_f64, tc.expect_decided) << "case=" << i;
    if (!dec_f64) continue;
    EXPECT_FALSE(zm_f64) << "case=" << i;

    const double mid = 0.5 * tc.ref_lo + 0.5 * tc.ref_hi;
    const auto ref_ball = BallFromFloat64Bits<N, ScalarLane>(DoubleToBits(mid));
    auto [err_ball, _p_zm_ball_dec_ball] =
        generated::UlpFromBall<N, ScalarLane>(MakeTuple(
            DoubleToBits(tc.c), ref_ball, tc.p, tc.emin, tc.emax, tc.ftz));
    auto [zm_ball, dec_ball] = _p_zm_ball_dec_ball;
    ASSERT_TRUE(dec_ball) << "case=" << i;
    EXPECT_EQ(zm_f64, zm_ball) << "case=" << i;
    const double e_f64 = BitsToDouble(err_f64);
    const double e_ball = BitsToDouble(err_ball);
    if (e_ball == 0.0) {
      EXPECT_EQ(err_f64, 0ull) << "case=" << i;
    } else {
      EXPECT_EQ(e_f64 > 0.0, e_ball > 0.0) << "case=" << i;
      EXPECT_EQ(std::floor(2.0 * std::abs(e_f64)),
                std::floor(2.0 * std::abs(e_ball)))
          << "case=" << i << " e_f64=" << e_f64 << " e_ball=" << e_ball;
      EXPECT_EQ(std::ceil(2.0 * std::abs(e_f64)),
                std::ceil(2.0 * std::abs(e_ball)))
          << "case=" << i << " e_f64=" << e_f64 << " e_ball=" << e_ball;
    }
  }
}

// Verifies HwyRegLane SIMD F64BallMul matches ScalarLane bit-for-bit on bounds
// and validity across mixed signs, scales, and zero-straddling intervals.
TEST(BallTest, F64Tier0HwyParity) {
  constexpr size_t N = 1;
  constexpr size_t W = 8;
  using RegLane = HwyRegLane;
  namespace hn = hwy::HWY_NAMESPACE;

  const std::array<double, W> a_lo_arr = {1.0,   -3.5,  0.25, -1.0,
                                          1e-20, 1e100, 0.0,  -2.0};
  const std::array<double, W> a_hi_arr = {1.0001,  -3.4,    0.5,   1.0,
                                          1.1e-20, 1.1e100, 1e-10, 2.0};
  const std::array<double, W> b_lo_arr = {3.0,  2.0,  -0.5, 1.5,
                                          0.75, 1e50, 0.5,  -1.0};
  const std::array<double, W> b_hi_arr = {3.0001, 2.1,    -0.25, 2.5,
                                          0.8,    1.1e50, 0.6,   1.0};

  const hn::ScalableTag<uint64_t> du64;
  const hn::ScalableTag<double> df64;
  const size_t lanes = hn::Lanes(du64);
  if (lanes <= W) {
    const auto r_true = RegLane::ConstMask(true);
    auto [r_out_lo, _p_r_out_hi_r_out_v] = generated::F64BallMul<N, RegLane>(
        {HwyMakeTuple(hn::LoadU(df64, a_lo_arr.data()),
                      hn::LoadU(df64, a_hi_arr.data()), r_true),
         HwyMakeTuple(hn::LoadU(df64, b_lo_arr.data()),
                      hn::LoadU(df64, b_hi_arr.data()), r_true)});
    auto [r_out_hi, r_out_v] = _p_r_out_hi_r_out_v;
    alignas(64) std::array<double, W> got_lo{}, got_hi{};
    alignas(64) std::array<uint64_t, W> got_v{};
    hn::StoreU(r_out_lo, df64, got_lo.data());
    hn::StoreU(r_out_hi, df64, got_hi.data());
    hn::StoreU(RegLane::Select(r_out_v, RegLane::ConstU64(1ull),
                               RegLane::ConstU64(0ull)),
               du64, got_v.data());
    for (size_t w = 0; w < lanes; ++w) {
      auto [s_lo, _p_s_hi_s_v] = generated::F64BallMul<N, ScalarLane>(
          {{a_lo_arr[w], {a_hi_arr[w], true}},
           {b_lo_arr[w], {b_hi_arr[w], true}}});
      auto [s_hi, s_v] = _p_s_hi_s_v;
      EXPECT_EQ(got_v[w] != 0ull, s_v) << "w=" << w;
      EXPECT_EQ(DoubleToBits(got_lo[w]), DoubleToBits(s_lo)) << "w=" << w;
      EXPECT_EQ(DoubleToBits(got_hi[w]), DoubleToBits(s_hi)) << "w=" << w;
    }
  }
}

// Verifies Tier-1 double-double DDBall arithmetic (add/sub/mul/div/sqrt/exp)
// and UlpFromDDBall agree with double to within 0.5 ULP.
TEST(BallTest, DDBallArithmeticAndUlp) {
  constexpr size_t N = 4;
  auto dd_from_f64 = [](double x) {
    return generated::DDBallFromF64Bits<N, ScalarLane>(DoubleToBits(x));
  };
  auto expect_dd_close_f64 = [&](const auto& dd_ball, double expected,
                                 const char* label) {
    auto [err_bits, _p_zm_dec] = generated::UlpFromDDBall<N, ScalarLane>(
        MakeTuple(DoubleToBits(expected), dd_ball, 53u, int64_t{-1022},
                  int64_t{1023}, /*ftz=*/false));
    auto [zm, dec] = _p_zm_dec;
    ASSERT_TRUE(dec) << label;
    EXPECT_FALSE(zm) << label;
    EXPECT_LE(std::abs(BitsToDouble(err_bits)), 0.5) << label;
  };

  const auto one = dd_from_f64(1.0);
  const auto three = dd_from_f64(3.0);
  const auto seven = dd_from_f64(7.0);
  const auto third = generated::DDBallDiv<N, ScalarLane>({one, three});
  const auto ln2_dd =
      MakeTuple(0.6931471805599453, 2.3190468138462996e-17, 1e-30, true);
  expect_dd_close_f64(third, 1.0 / 3.0, "1 / 3");
  expect_dd_close_f64(generated::DDBallAdd<N, ScalarLane>({three, third}),
                      3.0 + 1.0 / 3.0, "3 + 1/3");
  expect_dd_close_f64(generated::DDBallSub<N, ScalarLane>({seven, third}),
                      7.0 - 1.0 / 3.0, "7 - 1/3");
  expect_dd_close_f64(generated::DDBallMul<N, ScalarLane>({seven, third}),
                      7.0 / 3.0, "7 * 1/3");
  expect_dd_close_f64(generated::DDBallSqrt<N, ScalarLane>(dd_from_f64(2.0)),
                      std::sqrt(2.0), "sqrt(2)");
  expect_dd_close_f64(generated::DDBallExp<N, ScalarLane>({one, ln2_dd}),
                      std::exp(1.0), "exp(1)");
}

}  // namespace
}  // namespace jax::numerics_verified
