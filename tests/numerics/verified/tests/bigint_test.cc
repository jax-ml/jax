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
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "absl/numeric/int128.h"
#include "tests/numerics/verified/lane.h"
#include "tests/numerics/verified/tuple.h"  // IWYU pragma: keep
#include "xla/tsl/platform/test.h"

#ifndef HWY_DISABLED_TARGETS
#define HWY_DISABLED_TARGETS                                                  \
  (HWY_AVX3_DL | HWY_AVX3_ZEN4 | HWY_AVX3_SPR | HWY_AVX10_2 | HWY_NEON_BF16 | \
   HWY_ALL_SVE | HWY_RVV)
#endif

#undef HWY_TARGET_INCLUDE
// clang-format off
#define HWY_TARGET_INCLUDE "tests/numerics/verified/tests/bigint_test.cc"
// clang-format on
#include "hwy/foreach_target.h"
#include "hwy/highway.h"

HWY_BEFORE_NAMESPACE();
namespace jax::numerics_verified {
namespace HWY_NAMESPACE {

namespace per_target_generated {
#include "tests/numerics/verified/untrusted/generated_base_inl.h"
}  // namespace per_target_generated
#include "tests/numerics/verified/hwy_lane_inl.h"

namespace {

// Base-2^28 limb mask; N=2 limbs hold 56-bit unsigned integers (max kMax56).
constexpr uint32_t kDigitMask = 0x0fffffffu;
constexpr uint64_t kMax56 = (uint64_t{1} << 56) - 1ull;

struct ScalarHarness {
  using Lane = ScalarLane;
  static constexpr size_t kWidth = 1;

  static uint32_t LoadU32(const uint32_t* p) { return p[0]; }
  static uint64_t LoadU64(const uint64_t* p) { return p[0]; }
  static bool LoadMask(const bool* p) { return p[0]; }

  static void ExpectU32(uint32_t v, const uint32_t* exp) {
    EXPECT_EQ(v, exp[0]);
  }
  static void ExpectMask(bool v, const bool* exp) { EXPECT_EQ(v, exp[0]); }
};

struct HwyHarness {
  using Lane = HwyRegLane;
  static constexpr size_t kWidth = HwyRegLane::kWidth;

  static HWY_INLINE HwyRegLane::U32 LoadU32(const uint32_t* p) {
    return hn::LoadU(HwyRegLane::DU32(), p);
  }
  static HWY_INLINE HwyRegLane::U64 LoadU64(const uint64_t* p) {
    return hn::LoadU(HwyRegLane::DU64(), p);
  }
  static HWY_INLINE HwyRegLane::Mask LoadMask(const bool* p) {
    HWY_ALIGN uint64_t raw[kWidth];
    for (size_t w = 0; w < kWidth; ++w) {
      raw[w] = p[w] ? ~uint64_t{0} : uint64_t{0};
    }
    return HwyRegLane::Mask{hn::Load(HwyRegLane::DU64(), raw)};
  }

  static HWY_INLINE void ExpectU32(HwyRegLane::U32 v, const uint32_t* exp) {
    HWY_ALIGN uint32_t got[kWidth];
    hn::Store(v, HwyRegLane::DU32(), got);
    for (size_t w = 0; w < kWidth; ++w) EXPECT_EQ(got[w], exp[w]);
  }
  static HWY_INLINE void ExpectMask(HwyRegLane::Mask v, const bool* exp) {
    HWY_ALIGN uint64_t got[kWidth];
    hn::Store(v.v, HwyRegLane::DU64(), got);
    for (size_t w = 0; w < kWidth; ++w) {
      EXPECT_EQ(got[w], exp[w] ? ~uint64_t{0} : uint64_t{0});
    }
  }
};

template <size_t N>
std::array<uint32_t, N> ToDigits(uint64_t v) {
  std::array<uint32_t, N> out{};
  for (size_t i = 0; i < N; ++i) {
    out[i] = static_cast<uint32_t>(v & kDigitMask);
    v >>= 28;
  }
  return out;
}

template <size_t N>
std::array<uint32_t, N> ToDigits128(absl::uint128 v) {
  std::array<uint32_t, N> out{};
  for (size_t i = 0; i < N; ++i) {
    out[i] = static_cast<uint32_t>(absl::Uint128Low64(v) & kDigitMask);
    v >>= 28;
  }
  return out;
}

template <typename H, size_t N>
std::array<typename H::Lane::U32, N> LoadDigits(
    const std::array<uint32_t, N> (&vals)[H::kWidth]) {
  std::array<typename H::Lane::U32, N> out{};
  for (size_t i = 0; i < N; ++i) {
    uint32_t buf[H::kWidth];
    for (size_t w = 0; w < H::kWidth; ++w) buf[w] = vals[w][i];
    out[i] = H::LoadU32(buf);
  }
  return out;
}

template <typename H, size_t N>
void ExpectDigits(const std::array<typename H::Lane::U32, N>& got,
                  const std::array<uint32_t, N> (&exp)[H::kWidth]) {
  for (size_t i = 0; i < N; ++i) {
    uint32_t buf[H::kWidth];
    for (size_t w = 0; w < H::kWidth; ++w) buf[w] = exp[w][i];
    H::ExpectU32(got[i], buf);
  }
}

// Checks 28-bit limb masking, uint64->limb conversion (including >56-bit
// truncation at N=2), zero detection, per-lane select, and (<, ==) comparison.
template <typename H>
void RunBasicOps() {
  using L = typename H::Lane;
  constexpr size_t kW = H::kWidth;
  constexpr size_t N = 2;

  // BigUIntMaskBits: clears top 4 bits of every limb.
  const std::vector<std::array<uint32_t, N>> mask_in = {
      {0x00000000u, 0x00000000u},
      {0xffffffffu, 0x12345678u},
      {0xf0000001u, 0x80000000u},
      {0x0fffffffu, 0xdeadbeefu},
  };
  for (size_t base = 0; base < mask_in.size(); base += kW) {
    std::array<uint32_t, N> in_buf[kW], exp_buf[kW];
    for (size_t w = 0; w < kW; ++w) {
      in_buf[w] = mask_in[(base + w) % mask_in.size()];
      for (size_t i = 0; i < N; ++i) exp_buf[w][i] = in_buf[w][i] & kDigitMask;
    }
    ExpectDigits<H, N>(
        per_target_generated::BigUIntMaskBits<N, L>(LoadDigits<H, N>(in_buf)),
        exp_buf);
  }

  // BigUIntFromU64: splits 64-bit unsigned into base-2^28 limbs (truncates
  // >56b).
  const std::vector<uint64_t> from_u64_vals = {
      0ull, 1ull, 0x0fffffffull, 0x10000000ull, kMax56, ~uint64_t{0}};
  for (size_t base = 0; base < from_u64_vals.size(); base += kW) {
    uint64_t in_buf[kW];
    std::array<uint32_t, N> exp_buf[kW];
    for (size_t w = 0; w < kW; ++w) {
      in_buf[w] = from_u64_vals[(base + w) % from_u64_vals.size()];
      exp_buf[w] = ToDigits<N>(in_buf[w]);
    }
    ExpectDigits<H, N>(
        per_target_generated::BigUIntFromU64<N, L>(H::LoadU64(in_buf)),
        exp_buf);
  }

  // BigUIntIsZero, BigUIntSelect, BigUIntCmp.
  const std::vector<uint64_t> vals = {0ull, 1ull, 0x0fffffffull, 0x10000000ull,
                                      kMax56};
  const size_t total_pairs = vals.size() * vals.size();
  for (size_t base = 0; base < total_pairs; base += kW) {
    std::array<uint32_t, N> a_buf[kW], b_buf[kW], sel_exp[kW];
    bool z_exp[kW], c_buf[kW], lt_exp[kW], eq_exp[kW];
    for (size_t w = 0; w < kW; ++w) {
      const size_t idx = (base + w) % total_pairs;
      const uint64_t a = vals[idx / vals.size()];
      const uint64_t b = vals[idx % vals.size()];
      a_buf[w] = ToDigits<N>(a);
      b_buf[w] = ToDigits<N>(b);
      z_exp[w] = (a == 0ull);
      c_buf[w] = ((w + base) % 2 == 0);
      sel_exp[w] = c_buf[w] ? a_buf[w] : b_buf[w];
      lt_exp[w] = (a < b);
      eq_exp[w] = (a == b);
    }
    const auto va = LoadDigits<H, N>(a_buf);
    const auto vb = LoadDigits<H, N>(b_buf);
    H::ExpectMask(per_target_generated::BigUIntIsZero<N, L>(va), z_exp);
    ExpectDigits<H, N>(per_target_generated::BigUIntSelect<N, L>(
                           HwyMakeTuple(H::LoadMask(c_buf), va, vb)),
                       sel_exp);
    auto [lt, eq] = per_target_generated::BigUIntCmp<N, L>({va, vb});
    H::ExpectMask(lt, lt_exp);
    H::ExpectMask(eq, eq_exp);
  }
}

// Checks 2-limb add/sub with carry/borrow and 32-bit scalar multiply/divide
// (including d == 0 setting ok = false).
template <typename H>
void RunAddSubMulDivU32() {
  using L = typename H::Lane;
  constexpr size_t kW = H::kWidth;
  constexpr size_t N = 2;
  const std::vector<uint64_t> vals = {
      0ull, 1ull, 0x0fffffffull, 0x10000000ull, 0x123456789abcdeull, kMax56};

  // BigUIntAdd and BigUIntSub.
  for (size_t i = 0; i < vals.size(); ++i) {
    for (size_t base = 0; base < vals.size(); base += kW) {
      std::array<uint32_t, N> a_buf[kW], b_buf[kW], sum_exp[kW], diff_exp[kW];
      uint32_t carry_exp[kW];
      bool borrow_exp[kW];
      for (size_t w = 0; w < kW; ++w) {
        const uint64_t a = vals[(i + w) % vals.size()];
        const uint64_t b = vals[(base + w) % vals.size()];
        a_buf[w] = ToDigits<N>(a);
        b_buf[w] = ToDigits<N>(b);
        const absl::uint128 s = absl::uint128(a) + absl::uint128(b);
        sum_exp[w] = ToDigits<N>(absl::Uint128Low64(s) & kMax56);
        carry_exp[w] = static_cast<uint32_t>(absl::Uint128Low64(s >> 56));
        borrow_exp[w] = (a < b);
        const uint64_t d = (a >= b) ? (a - b) : ((kMax56 + 1ull + a) - b);
        diff_exp[w] = ToDigits<N>(d & kMax56);
      }
      const auto va = LoadDigits<H, N>(a_buf);
      const auto vb = LoadDigits<H, N>(b_buf);
      auto [sum, carry] = per_target_generated::BigUIntAdd<N, L>({va, vb});
      ExpectDigits<H, N>(sum, sum_exp);
      H::ExpectU32(carry, carry_exp);
      auto [diff, borrow] = per_target_generated::BigUIntSub<N, L>({va, vb});
      ExpectDigits<H, N>(diff, diff_exp);
      H::ExpectMask(borrow, borrow_exp);
    }
  }

  // BigUIntMulU32 and BigUIntDivU32 (including d == 0).
  const std::vector<uint32_t> factors = {0u, 1u, 7u, 0x0fffffffu, 0xffffffffu};
  for (size_t i = 0; i < vals.size(); ++i) {
    for (size_t base = 0; base < factors.size(); base += kW) {
      std::array<uint32_t, N> a_buf[kW], prod_exp[kW], q_exp[kW];
      uint32_t m_buf[kW], carry_exp[kW], rem_exp[kW];
      bool ok_exp[kW];
      for (size_t w = 0; w < kW; ++w) {
        const uint64_t a = vals[(i + w) % vals.size()];
        const uint32_t m = factors[(base + w) % factors.size()];
        a_buf[w] = ToDigits<N>(a);
        m_buf[w] = m;
        const absl::uint128 p = absl::uint128(a) * absl::uint128(m);
        prod_exp[w] = ToDigits<N>(absl::Uint128Low64(p) & kMax56);
        carry_exp[w] = static_cast<uint32_t>(absl::Uint128Low64(p >> 56));
        ok_exp[w] = (m != 0u);
        if (m != 0u) {
          q_exp[w] = ToDigits<N>(a / m);
          rem_exp[w] = static_cast<uint32_t>(a % m);
        } else {
          q_exp[w] = ToDigits<N>(0ull);
          rem_exp[w] = 0u;
        }
      }
      const auto va = LoadDigits<H, N>(a_buf);
      const auto vm = H::LoadU32(m_buf);
      auto [prod, carry] = per_target_generated::BigUIntMulU32<N, L>({va, vm});
      ExpectDigits<H, N>(prod, prod_exp);
      H::ExpectU32(carry, carry_exp);

      const auto div_res = per_target_generated::BigUIntDivU32<N, L>({va, vm});
      const auto& q = HwyGet<0, 3>(div_res);
      const auto& rem = HwyGet<1, 3>(div_res);
      const auto& ok = HwyGet<2, 3>(div_res);
      H::ExpectMask(ok, ok_exp);
      for (size_t idx = 0; idx < N; ++idx) {
        uint32_t masked_exp[kW];
        for (size_t w = 0; w < kW; ++w) {
          masked_exp[w] = ok_exp[w] ? q_exp[w][idx] : 0u;
        }
        H::ExpectU32(L::Select(ok, q[idx], L::ConstU32(0u)), masked_exp);
      }
      H::ExpectU32(L::Select(ok, rem, L::ConstU32(0u)), rem_exp);
    }
  }
}

// Checks exact 56-bit ClzBits across all bit positions and ShrBits/ShlBits
// (with sticky/overflow flags) across limb-boundary and >= 56-bit shifts.
template <typename H>
void RunClzAndShifts() {
  using L = typename H::Lane;
  constexpr size_t kW = H::kWidth;
  constexpr size_t N = 2;

  // BigUIntClzBits: exact leading-zero bit count in 56 bits.
  std::vector<uint64_t> clz_vals = {0ull};
  for (uint32_t k = 0; k < 56; ++k) clz_vals.push_back(uint64_t{1} << k);
  clz_vals.push_back(kMax56);
  for (size_t base = 0; base < clz_vals.size(); base += kW) {
    std::array<uint32_t, N> a_buf[kW];
    uint32_t exp[kW];
    for (size_t w = 0; w < kW; ++w) {
      const uint64_t a = clz_vals[(base + w) % clz_vals.size()];
      a_buf[w] = ToDigits<N>(a);
      if (a == 0ull) {
        exp[w] = 56u;
      } else {
        uint32_t msb = 55u;
        while ((a & (uint64_t{1} << msb)) == 0ull) --msb;
        exp[w] = 55u - msb;
      }
    }
    H::ExpectU32(
        per_target_generated::BigUIntClzBits<N, L>(LoadDigits<H, N>(a_buf)),
        exp);
  }

  // BigUIntShrBits and BigUIntShlBits across 0, 1, 27, 28, 29, 55, 56, 60.
  const std::vector<uint32_t> shifts = {0u, 1u, 27u, 28u, 29u, 55u, 56u, 60u};
  const uint64_t test_val = 0x0abcde1234567full;
  for (size_t base = 0; base < shifts.size(); base += kW) {
    std::array<uint32_t, N> a_buf[kW], shr_exp[kW], shl_exp[kW];
    uint32_t s_buf[kW];
    bool sticky_exp[kW], ovf_exp[kW];
    for (size_t w = 0; w < kW; ++w) {
      const uint32_t s = shifts[(base + w) % shifts.size()];
      const uint64_t a = (w % 2 == 0) ? test_val : kMax56;
      a_buf[w] = ToDigits<N>(a);
      s_buf[w] = s;
      if (s >= 56u) {
        shr_exp[w] = ToDigits<N>(0ull);
        sticky_exp[w] = (a != 0ull);
        shl_exp[w] = ToDigits<N>(0ull);
        ovf_exp[w] = (a != 0ull);
      } else {
        shr_exp[w] = ToDigits<N>(a >> s);
        sticky_exp[w] = (s > 0u) && ((a & ((uint64_t{1} << s) - 1ull)) != 0ull);
        shl_exp[w] = ToDigits<N>((a << s) & kMax56);
        ovf_exp[w] = (s > 0u) && ((a >> (56u - s)) != 0ull);
      }
    }
    const auto va = LoadDigits<H, N>(a_buf);
    const auto vs = H::LoadU32(s_buf);
    auto [r_out, sticky] = per_target_generated::BigUIntShrBits<N, L>({va, vs});
    ExpectDigits<H, N>(r_out, shr_exp);
    H::ExpectMask(sticky, sticky_exp);

    auto [l_out, ovf] = per_target_generated::BigUIntShlBits<N, L>({va, vs});
    ExpectDigits<H, N>(l_out, shl_exp);
    H::ExpectMask(ovf, ovf_exp);
  }
}

// Checks 2N-limb MulFull, N-limb MulHi (with inexact flag), 2N-by-N Div
// (exact, inexact, div-by-zero, quotient overflow), and 2N-limb Sqrt.
template <typename H>
void RunMulDivSqrt() {
  using L = typename H::Lane;
  constexpr size_t kW = H::kWidth;
  constexpr size_t N = 2;
  const std::vector<uint64_t> vals = {
      0ull, 1ull, 0x0fffffffull, 0x10000000ull, 0x123456789abcdeull, kMax56};

  // BigUIntMulFull and BigUIntMulHi.
  for (size_t i = 0; i < vals.size(); ++i) {
    for (size_t base = 0; base < vals.size(); base += kW) {
      std::array<uint32_t, N> a_buf[kW], b_buf[kW], hi_exp[kW];
      std::array<uint32_t, 2 * N> full_exp[kW];
      bool inex_exp[kW];
      for (size_t w = 0; w < kW; ++w) {
        const uint64_t a = vals[(i + w) % vals.size()];
        const uint64_t b = vals[(base + w) % vals.size()];
        a_buf[w] = ToDigits<N>(a);
        b_buf[w] = ToDigits<N>(b);
        const absl::uint128 p = absl::uint128(a) * absl::uint128(b);
        full_exp[w] = ToDigits128<2 * N>(p);
        hi_exp[w] = ToDigits<N>(absl::Uint128Low64(p >> 56));
        inex_exp[w] = ((absl::Uint128Low64(p) & kMax56) != 0);
      }
      const auto va = LoadDigits<H, N>(a_buf);
      const auto vb = LoadDigits<H, N>(b_buf);
      ExpectDigits<H, 2 * N>(
          per_target_generated::BigUIntMulFull<N, L>({va, vb}), full_exp);
      auto [hi, inex] = per_target_generated::BigUIntMulHi<N, L>({va, vb});
      ExpectDigits<H, N>(hi, hi_exp);
      H::ExpectMask(inex, inex_exp);
    }
  }

  // BigUIntDiv: exact, inexact, div-by-zero, and overflow (aHi >= b).
  struct DivCase {
    uint64_t hi;
    uint64_t lo;
    uint64_t b;
  };
  const std::vector<DivCase> div_cases = {
      {0ull, 42ull, 7ull},  // exact division
      {0ull, 43ull, 7ull},  // inexact division (remainder 1)
      {0ull, 42ull, 0ull},  // division by zero -> ok = false
      {5ull, 0ull, 5ull},   // quotient overflow (aHi == b) -> ok = false
      {0x123456789ull, 0xabcdef0123456ull, 0x200000000ull},
      // Near-1/2 quotient boundary: (2^31 - 1) * 2^56 / 2^31 and +1.
      {0x7fffffffull, 0ull, 0x80000000ull},
      {0x7fffffffull, 1ull, 0x80000000ull},
      // Largest valid numerator (aHi = kMax56 - 1 < b = kMax56).
      {kMax56 - 1ull, kMax56, kMax56},
  };
  for (size_t base = 0; base < div_cases.size(); base += kW) {
    std::array<uint32_t, N> hi_buf[kW], lo_buf[kW], b_buf[kW], q_exp[kW];
    bool inex_exp[kW], ok_exp[kW];
    for (size_t w = 0; w < kW; ++w) {
      const auto& c = div_cases[(base + w) % div_cases.size()];
      hi_buf[w] = ToDigits<N>(c.hi);
      lo_buf[w] = ToDigits<N>(c.lo);
      b_buf[w] = ToDigits<N>(c.b);
      ok_exp[w] = (c.b != 0ull) && (c.hi < c.b);
      if (ok_exp[w]) {
        const absl::uint128 a =
            (absl::uint128(c.hi) << 56) | absl::uint128(c.lo);
        q_exp[w] = ToDigits<N>(absl::Uint128Low64(a / absl::uint128(c.b)));
        inex_exp[w] = (a % absl::uint128(c.b)) != 0;
      } else {
        q_exp[w] = ToDigits<N>(0ull);
        inex_exp[w] = false;
      }
    }
    const auto div_res = per_target_generated::BigUIntDiv<N, L>(
        HwyMakeTuple(LoadDigits<H, N>(hi_buf), LoadDigits<H, N>(lo_buf),
                     LoadDigits<H, N>(b_buf)));
    const auto& q = HwyGet<0, 3>(div_res);
    const auto& inex = HwyGet<1, 3>(div_res);
    const auto& ok = HwyGet<2, 3>(div_res);
    H::ExpectMask(ok, ok_exp);
    for (size_t i = 0; i < N; ++i) {
      uint32_t masked_exp[kW];
      for (size_t w = 0; w < kW; ++w) {
        masked_exp[w] = ok_exp[w] ? q_exp[w][i] : 0u;
      }
      H::ExpectU32(L::Select(ok, q[i], L::ConstU32(0u)), masked_exp);
    }
    H::ExpectMask(L::AndMask(ok, inex), inex_exp);
  }

  // BigUIntSqrt: exact squares and inexact values up to 112 bits.
  // For each root s, tests s^2 (exact), s^2 + 1, and (s+1)^2 - 1 (both floor to
  // s).
  struct SqrtCase {
    absl::uint128 a;
    uint64_t s;
    bool inex;
  };
  const std::vector<uint64_t> roots = {0ull,
                                       1ull,
                                       2ull,
                                       17ull,
                                       (uint64_t{1} << 28) - 1ull,
                                       uint64_t{1} << 28,
                                       0x123456789abcdull,
                                       kMax56};
  std::vector<SqrtCase> sqrt_cases;
  for (uint64_t s : roots) {
    const absl::uint128 sq = absl::uint128(s) * absl::uint128(s);
    sqrt_cases.push_back({sq, s, false});
    if (s > 0 && s < kMax56) {
      sqrt_cases.push_back({sq + 1, s, true});
      const absl::uint128 next_sq = absl::uint128(s + 1) * absl::uint128(s + 1);
      sqrt_cases.push_back({next_sq - 1, s, true});
    }
  }
  for (size_t base = 0; base < sqrt_cases.size(); base += kW) {
    std::array<uint32_t, N> hi_buf[kW], lo_buf[kW], s_exp[kW];
    bool inex_exp[kW];
    for (size_t w = 0; w < kW; ++w) {
      const auto& c = sqrt_cases[(base + w) % sqrt_cases.size()];
      lo_buf[w] = ToDigits<N>(absl::Uint128Low64(c.a) & kMax56);
      hi_buf[w] = ToDigits<N>(absl::Uint128Low64(c.a >> 56));
      s_exp[w] = ToDigits<N>(c.s);
      inex_exp[w] = c.inex;
    }
    auto [s, inex] = per_target_generated::BigUIntSqrt<N, L>(
        {LoadDigits<H, N>(hi_buf), LoadDigits<H, N>(lo_buf)});
    ExpectDigits<H, N>(s, s_exp);
    H::ExpectMask(inex, inex_exp);
  }
}

// Checks N=4 (112-bit) multi-limb ripple carry/borrow, 84-bit cross-limb
// shifts, ClzBits, and full-width Div and Sqrt.
template <typename H>
void RunMultiLimbN4() {
  using L = typename H::Lane;
  constexpr size_t kW = H::kWidth;
  constexpr size_t N = 4;
  const std::array<uint32_t, N> kAllMax = {kDigitMask, kDigitMask, kDigitMask,
                                           kDigitMask};
  const std::array<uint32_t, N> kOne = {1u, 0u, 0u, 0u};
  const std::array<uint32_t, N> kZero = {0u, 0u, 0u, 0u};

  // Ripple carry across all 4 limbs: all-max + 1 == 0 with carry 1.
  std::array<uint32_t, N> a_buf[kW], b_buf[kW], sum_exp[kW], diff_exp[kW];
  uint32_t carry_exp[kW], clz_exp[kW];
  bool borrow_exp[kW];
  for (size_t w = 0; w < kW; ++w) {
    a_buf[w] = kAllMax;
    b_buf[w] = kOne;
    sum_exp[w] = kZero;
    carry_exp[w] = 1u;
    diff_exp[w] = kAllMax;
    borrow_exp[w] = true;
    clz_exp[w] = (w % 2 == 0) ? 112u : 83u;
  }
  auto [sum, carry] = per_target_generated::BigUIntAdd<N, L>(
      {LoadDigits<H, N>(a_buf), LoadDigits<H, N>(b_buf)});
  ExpectDigits<H, N>(sum, sum_exp);
  H::ExpectU32(carry, carry_exp);

  // Ripple borrow across all 4 limbs: 0 - 1 == all-max with borrow true.
  auto [diff, borrow] = per_target_generated::BigUIntSub<N, L>(
      {LoadDigits<H, N>(sum_exp), LoadDigits<H, N>(b_buf)});
  ExpectDigits<H, N>(diff, diff_exp);
  H::ExpectMask(borrow, borrow_exp);

  // Cross-limb shift: 1 << 84 == limb 3 bit 0, then >> 84 == 1.
  std::array<uint32_t, N> one_buf[kW], shl84_exp[kW];
  uint32_t shift_buf[kW];
  bool no_flag[kW];
  for (size_t w = 0; w < kW; ++w) {
    one_buf[w] = kOne;
    shl84_exp[w] = {0u, 0u, 0u, 1u};
    shift_buf[w] = 84u;
    no_flag[w] = false;
  }
  auto [shl84, ovf] = per_target_generated::BigUIntShlBits<N, L>(
      {LoadDigits<H, N>(one_buf), H::LoadU32(shift_buf)});
  ExpectDigits<H, N>(shl84, shl84_exp);
  H::ExpectMask(ovf, no_flag);
  auto [shr84, sticky] = per_target_generated::BigUIntShrBits<N, L>(
      {shl84, H::LoadU32(shift_buf)});
  ExpectDigits<H, N>(shr84, one_buf);
  H::ExpectMask(sticky, no_flag);

  // Full-width ClzBits on N=4 (112 bits): 0 -> 112, limb1=1 (bit 28) -> 83.
  std::array<uint32_t, N> clz_in[kW];
  for (size_t w = 0; w < kW; ++w) {
    clz_in[w] = (w % 2 == 0) ? kZero : std::array<uint32_t, N>{0u, 1u, 0u, 0u};
  }
  H::ExpectU32(
      per_target_generated::BigUIntClzBits<N, L>(LoadDigits<H, N>(clz_in)),
      clz_exp);

  // Full-width N=4 Div & Sqrt: (2^(112) * 1 + 0) / 2 == 2^111 (exact) and
  // sqrt(2^112 * 1 + 0) == 2^56 (exact, limb 2 = 1).
  std::array<uint32_t, N> hi_d[kW], lo_d[kW], b_d[kW], q_d[kW], s_d[kW];
  bool ok_true[kW];
  for (size_t w = 0; w < kW; ++w) {
    hi_d[w] = kOne;
    lo_d[w] = kZero;
    b_d[w] = {2u, 0u, 0u, 0u};
    q_d[w] = {0u, 0u, 0u, 1u << 27};
    s_d[w] = {0u, 0u, 1u, 0u};
    ok_true[w] = true;
  }
  const auto div4 = per_target_generated::BigUIntDiv<N, L>(HwyMakeTuple(
      LoadDigits<H, N>(hi_d), LoadDigits<H, N>(lo_d), LoadDigits<H, N>(b_d)));
  const auto& q4 = HwyGet<0, 3>(div4);
  const auto& inex4 = HwyGet<1, 3>(div4);
  const auto& ok4 = HwyGet<2, 3>(div4);
  ExpectDigits<H, N>(q4, q_d);
  H::ExpectMask(inex4, no_flag);
  H::ExpectMask(ok4, ok_true);

  auto [s4, sq_inex4] = per_target_generated::BigUIntSqrt<N, L>(
      {LoadDigits<H, N>(hi_d), LoadDigits<H, N>(lo_d)});
  ExpectDigits<H, N>(s4, s_d);
  H::ExpectMask(sq_inex4, no_flag);
}

}  // namespace

void ScalarBasicOps() { RunBasicOps<ScalarHarness>(); }
void HwyBasicOps() { RunBasicOps<HwyHarness>(); }

void ScalarAddSubMulDivU32() { RunAddSubMulDivU32<ScalarHarness>(); }
void HwyAddSubMulDivU32() { RunAddSubMulDivU32<HwyHarness>(); }

void ScalarClzAndShifts() { RunClzAndShifts<ScalarHarness>(); }
void HwyClzAndShifts() { RunClzAndShifts<HwyHarness>(); }

void ScalarMulDivSqrt() { RunMulDivSqrt<ScalarHarness>(); }
void HwyMulDivSqrt() { RunMulDivSqrt<HwyHarness>(); }

void ScalarMultiLimbN4() { RunMultiLimbN4<ScalarHarness>(); }
void HwyMultiLimbN4() { RunMultiLimbN4<HwyHarness>(); }

}  // namespace HWY_NAMESPACE
}  // namespace jax::numerics_verified
HWY_AFTER_NAMESPACE();

#if HWY_ONCE

namespace jax::numerics_verified {
namespace {

HWY_EXPORT(ScalarBasicOps);
HWY_EXPORT(HwyBasicOps);
HWY_EXPORT(ScalarAddSubMulDivU32);
HWY_EXPORT(HwyAddSubMulDivU32);
HWY_EXPORT(ScalarClzAndShifts);
HWY_EXPORT(HwyClzAndShifts);
HWY_EXPORT(ScalarMulDivSqrt);
HWY_EXPORT(HwyMulDivSqrt);
HWY_EXPORT(ScalarMultiLimbN4);
HWY_EXPORT(HwyMultiLimbN4);

struct LaneParam {
  bool is_scalar;
  int64_t target;
};

std::vector<LaneParam> GetLaneParams() {
  std::vector<LaneParam> params;
  params.push_back({true, 0});
  for (int64_t target : hwy::SupportedAndGeneratedTargets()) {
    params.push_back({false, target});
  }
  return params;
}

std::string LaneParamName(const ::testing::TestParamInfo<LaneParam>& info) {
  if (info.param.is_scalar) return "Scalar";
  const char* raw = hwy::TargetName(info.param.target);
  std::string name;
  for (const char* p = raw; *p != '\0'; ++p) {
    name.push_back(std::isalnum(static_cast<unsigned char>(*p)) ? *p : '_');
  }
  if (name == "Scalar") return "HwyScalar";
  return name;
}

class BigIntTest : public ::testing::TestWithParam<LaneParam> {
 protected:
  void TearDown() override { hwy::SetSupportedTargetsForTest(0); }

  template <typename ScalarFn, typename HwyFn>
  void RunForParam(ScalarFn scalar_fn, HwyFn hwy_fn) {
    if (GetParam().is_scalar) {
      hwy::SetSupportedTargetsForTest(0);
      scalar_fn();
    } else {
      hwy::SetSupportedTargetsForTest(GetParam().target);
      hwy_fn();
    }
  }
};

// Tests limb masking, FromU64, IsZero, Select, and Cmp across all lanes.
TEST_P(BigIntTest, BasicOps) {
  RunForParam([] { HWY_DYNAMIC_DISPATCH(ScalarBasicOps)(); },
              [] { HWY_DYNAMIC_DISPATCH(HwyBasicOps)(); });
}

// Tests 2-limb Add/Sub and 32-bit scalar MulU32/DivU32 across all lanes.
TEST_P(BigIntTest, AddSubMulDivU32) {
  RunForParam([] { HWY_DYNAMIC_DISPATCH(ScalarAddSubMulDivU32)(); },
              [] { HWY_DYNAMIC_DISPATCH(HwyAddSubMulDivU32)(); });
}

// Tests 56-bit ClzBits and ShrBits/ShlBits sticky/overflow across all lanes.
TEST_P(BigIntTest, ClzAndShifts) {
  RunForParam([] { HWY_DYNAMIC_DISPATCH(ScalarClzAndShifts)(); },
              [] { HWY_DYNAMIC_DISPATCH(HwyClzAndShifts)(); });
}

// Tests 2-limb MulFull, MulHi, 2N-by-N Div, and 2N-limb Sqrt across all lanes.
TEST_P(BigIntTest, MulDivSqrt) {
  RunForParam([] { HWY_DYNAMIC_DISPATCH(ScalarMulDivSqrt)(); },
              [] { HWY_DYNAMIC_DISPATCH(HwyMulDivSqrt)(); });
}

// Tests 4-limb (112-bit) ripple carry/borrow, shifts, ClzBits, Div, and Sqrt.
TEST_P(BigIntTest, MultiLimbN4) {
  RunForParam([] { HWY_DYNAMIC_DISPATCH(ScalarMultiLimbN4)(); },
              [] { HWY_DYNAMIC_DISPATCH(HwyMultiLimbN4)(); });
}

INSTANTIATE_TEST_SUITE_P(AllLanes, BigIntTest,
                         ::testing::ValuesIn(GetLaneParams()), LaneParamName);

}  // namespace
}  // namespace jax::numerics_verified

#endif  // HWY_ONCE
