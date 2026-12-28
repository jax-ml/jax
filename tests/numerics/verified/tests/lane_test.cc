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

#include "tests/numerics/verified/lane.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cfenv>  // NOLINT(build/c++11)
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <string>
#include <vector>

#if defined(__SSE2__)
#include <xmmintrin.h>
#endif

#include "absl/numeric/int128.h"
#include "absl/status/status.h"
#include "absl/types/span.h"
#include "xla/tsl/platform/test.h"
#include "tsl/platform/denormal.h"

#ifndef HWY_DISABLED_TARGETS
#define HWY_DISABLED_TARGETS                                                  \
  (HWY_AVX3_DL | HWY_AVX3_ZEN4 | HWY_AVX3_SPR | HWY_AVX10_2 | HWY_NEON_BF16 | \
   HWY_ALL_SVE | HWY_RVV)
#endif

#undef HWY_TARGET_INCLUDE
// clang-format off
#define HWY_TARGET_INCLUDE "tests/numerics/verified/tests/lane_test.cc"
// clang-format on
#include "hwy/foreach_target.h"
#include "hwy/highway.h"

HWY_BEFORE_NAMESPACE();
namespace jax::numerics_verified {
namespace HWY_NAMESPACE {

#include "tests/numerics/verified/hwy_lane_inl.h"

namespace {

struct F64 {
  uint64_t bits;
  constexpr bool operator==(const F64& o) const { return bits == o.bits; }
};

constexpr F64 F64FromDouble(double v) {
  return F64{std::bit_cast<uint64_t>(v)};
}

struct ScalarHarness {
  using Lane = ScalarLane;
  static constexpr size_t kWidth = 1;

  static uint32_t Load(const uint32_t* p) { return p[0]; }
  static uint64_t Load(const uint64_t* p) { return p[0]; }
  static int64_t Load(const int64_t* p) { return p[0]; }
  static double Load(const F64* p) { return std::bit_cast<double>(p[0].bits); }
  static bool Load(const bool* p) { return p[0]; }

  static void Store(uint32_t v, uint32_t* out) { out[0] = v; }
  static void Store(uint64_t v, uint64_t* out) { out[0] = v; }
  static void Store(int64_t v, int64_t* out) { out[0] = v; }
  static void Store(double v, F64* out) {
    out[0] = F64{std::bit_cast<uint64_t>(v)};
  }
  static void Store(bool v, bool* out) { out[0] = v; }
};

struct HwyHarness {
  using Lane = HwyRegLane;
  static constexpr size_t kWidth = HwyRegLane::kWidth;

  static HWY_INLINE HwyRegLane::U32 Load(const uint32_t* p) {
    return hn::LoadU(HwyRegLane::DU32(), p);
  }
  static HWY_INLINE HwyRegLane::U64 Load(const uint64_t* p) {
    return hn::LoadU(HwyRegLane::DU64(), p);
  }
  static HWY_INLINE HwyRegLane::I64 Load(const int64_t* p) {
    return hn::LoadU(HwyRegLane::DI64(), p);
  }
  static HWY_INLINE HwyRegLane::F64 Load(const F64* p) {
    uint64_t bits[kWidth];
    for (size_t w = 0; w < kWidth; ++w) bits[w] = p[w].bits;
    return hn::BitCast(HwyRegLane::DF64(), hn::LoadU(HwyRegLane::DU64(), bits));
  }
  static HWY_INLINE HwyRegLane::Mask Load(const bool* p) {
    HWY_ALIGN uint64_t raw[kWidth];
    for (size_t w = 0; w < kWidth; ++w) {
      raw[w] = p[w] ? ~uint64_t{0} : uint64_t{0};
    }
    return HwyRegLane::Mask{hn::Load(HwyRegLane::DU64(), raw)};
  }

  static HWY_INLINE void Store(HwyRegLane::U32 v, uint32_t* out) {
    hn::StoreU(v, HwyRegLane::DU32(), out);
  }
  static HWY_INLINE void Store(HwyRegLane::U64 v, uint64_t* out) {
    hn::StoreU(v, HwyRegLane::DU64(), out);
  }
  static HWY_INLINE void Store(HwyRegLane::I64 v, int64_t* out) {
    hn::StoreU(v, HwyRegLane::DI64(), out);
  }
  static HWY_INLINE void Store(HwyRegLane::F64 v, F64* out) {
    uint64_t bits[kWidth];
    hn::StoreU(hn::BitCast(HwyRegLane::DU64(), v), HwyRegLane::DU64(), bits);
    for (size_t w = 0; w < kWidth; ++w) out[w] = F64{bits[w]};
  }
  static HWY_INLINE void Store(HwyRegLane::Mask v, bool* out) {
    HWY_ALIGN uint64_t raw[kWidth];
    hn::Store(v.v, HwyRegLane::DU64(), raw);
    for (size_t w = 0; w < kWidth; ++w) {
      EXPECT_TRUE(raw[w] == 0ull || raw[w] == ~uint64_t{0})
          << "non-canonical mask lane " << w << ": " << raw[w];
      out[w] = raw[w] != 0ull;
    }
  }
};

template <typename In, typename Out>
struct UnaryCase {
  In in;
  Out expected;
};

template <typename A, typename B, typename Out>
struct BinaryCase {
  A a;
  B b;
  Out expected;
};

template <typename A, typename B, typename C, typename Out>
struct TernaryCase {
  A a;
  B b;
  C c;
  Out expected;
};

template <typename H, typename In, typename Out, typename OpFn>
void CheckUnary(OpFn op, absl::Span<const UnaryCase<In, Out>> cases) {
  constexpr size_t kW = H::kWidth;
  for (size_t base = 0; base < cases.size(); base += kW) {
    const size_t n = std::min(kW, cases.size() - base);
    In in_buf[kW] = {};
    for (size_t w = 0; w < n; ++w) in_buf[w] = cases[base + w].in;
    Out got[kW];
    H::Store(op(H::Load(in_buf)), got);
    for (size_t w = 0; w < n; ++w) {
      EXPECT_EQ(got[w], cases[base + w].expected) << "case " << (base + w);
    }
  }
}

template <typename H, typename In, typename Out, typename OpFn>
void CheckUnary(OpFn op, std::initializer_list<UnaryCase<In, Out>> cases) {
  CheckUnary<H>(op, absl::MakeConstSpan(cases.begin(), cases.size()));
}

template <typename H, typename A, typename B, typename Out, typename OpFn>
void CheckBinary(OpFn op, absl::Span<const BinaryCase<A, B, Out>> cases) {
  constexpr size_t kW = H::kWidth;
  for (size_t base = 0; base < cases.size(); base += kW) {
    const size_t n = std::min(kW, cases.size() - base);
    A a_buf[kW] = {};
    B b_buf[kW] = {};
    for (size_t w = 0; w < n; ++w) {
      a_buf[w] = cases[base + w].a;
      b_buf[w] = cases[base + w].b;
    }
    Out got[kW];
    H::Store(op(H::Load(a_buf), H::Load(b_buf)), got);
    for (size_t w = 0; w < n; ++w) {
      EXPECT_EQ(got[w], cases[base + w].expected) << "case " << (base + w);
    }
  }
}

template <typename H, typename A, typename B, typename Out, typename OpFn>
void CheckBinary(OpFn op, std::initializer_list<BinaryCase<A, B, Out>> cases) {
  CheckBinary<H>(op, absl::MakeConstSpan(cases.begin(), cases.size()));
}

template <typename H, typename A, typename B, typename C, typename Out,
          typename OpFn>
void CheckTernary(OpFn op, absl::Span<const TernaryCase<A, B, C, Out>> cases) {
  constexpr size_t kW = H::kWidth;
  for (size_t base = 0; base < cases.size(); base += kW) {
    const size_t n = std::min(kW, cases.size() - base);
    A a_buf[kW] = {};
    B b_buf[kW] = {};
    C c_buf[kW] = {};
    for (size_t w = 0; w < n; ++w) {
      a_buf[w] = cases[base + w].a;
      b_buf[w] = cases[base + w].b;
      c_buf[w] = cases[base + w].c;
    }
    Out got[kW];
    H::Store(op(H::Load(a_buf), H::Load(b_buf), H::Load(c_buf)), got);
    for (size_t w = 0; w < n; ++w) {
      EXPECT_EQ(got[w], cases[base + w].expected) << "case " << (base + w);
    }
  }
}

template <typename H, typename A, typename B, typename C, typename Out,
          typename OpFn>
void CheckTernary(OpFn op,
                  std::initializer_list<TernaryCase<A, B, C, Out>> cases) {
  CheckTernary<H>(op, absl::MakeConstSpan(cases.begin(), cases.size()));
}

// Checks constant broadcasts across all lanes and integer/mask conversions:
// zero-extension (U32ToU64, U32ToI64), low-32-bit truncation (U64ToU32),
// two's-complement bit-casts (U64ToI64, I64ToU64), and 0/1 mask conversion.
template <typename H>
void RunConstantsAndConversions() {
  using L = typename H::Lane;
  constexpr size_t kW = H::kWidth;
  constexpr int64_t kI64Min = std::numeric_limits<int64_t>::min();
  constexpr int64_t kI64Max = std::numeric_limits<int64_t>::max();

  for (uint32_t v : {0u, 1u, 0x7fffffffu, 0x80000000u, 0xffffffffu}) {
    uint32_t got[kW];
    H::Store(L::ConstU32(v), got);
    for (size_t w = 0; w < kW; ++w) EXPECT_EQ(got[w], v);
  }
  for (uint64_t v :
       {0ull, 1ull, 0x7fffffffffffffffull, 0x8000000000000000ull, ~0ull}) {
    uint64_t got[kW];
    H::Store(L::ConstU64(v), got);
    for (size_t w = 0; w < kW; ++w) EXPECT_EQ(got[w], v);
  }
  for (int64_t v : {kI64Min, int64_t{-1}, int64_t{0}, int64_t{1}, kI64Max}) {
    int64_t got[kW];
    H::Store(L::ConstI64(v), got);
    for (size_t w = 0; w < kW; ++w) EXPECT_EQ(got[w], v);
  }
  for (bool v : {false, true}) {
    bool got[kW];
    H::Store(L::ConstMask(v), got);
    for (size_t w = 0; w < kW; ++w) EXPECT_EQ(got[w], v);
  }

  CheckUnary<H, uint32_t, uint64_t>(L::U32ToU64,
                                    {
                                        {0u, 0ull},
                                        {1u, 1ull},
                                        {0x7fffffffu, 0x7fffffffull},
                                        {0x80000000u, 0x80000000ull},
                                        {0xffffffffu, 0xffffffffull},
                                    });
  CheckUnary<H, uint64_t, uint32_t>(L::U64ToU32,
                                    {
                                        {0ull, 0u},
                                        {0x123456789abcdef0ull, 0x9abcdef0u},
                                        {0xffffffff00000000ull, 0u},
                                        {0xffffffffffffffffull, 0xffffffffu},
                                    });
  CheckUnary<H, uint32_t, int64_t>(
      L::U32ToI64, {
                       {0u, 0ll},
                       {1u, 1ll},
                       {0x7fffffffu, 0x7fffffffll},
                       // Zero-extend, not sign-extend, above 2^31.
                       {0x80000000u, 0x80000000ll},
                       {0xffffffffu, 4294967295ll},
                   });
  // Two's-complement bit-casts across the sign bit (INT64_MAX, INT64_MIN, -1).
  CheckUnary<H, uint64_t, int64_t>(L::U64ToI64,
                                   {
                                       {0ull, 0ll},
                                       {1ull, 1ll},
                                       {0x7fffffffffffffffull, kI64Max},
                                       {0x8000000000000000ull, kI64Min},
                                       {~0ull, -1ll},
                                   });
  CheckUnary<H, int64_t, uint64_t>(L::I64ToU64,
                                   {
                                       {0ll, 0ull},
                                       {1ll, 1ull},
                                       {kI64Max, 0x7fffffffffffffffull},
                                       {kI64Min, 0x8000000000000000ull},
                                       {-1ll, ~0ull},
                                   });
  CheckUnary<H, bool, uint32_t>(
      L::MaskToU32, {{false, 0u}, {true, 1u}, {false, 0u}, {true, 1u}});
  CheckUnary<H, bool, uint64_t>(
      L::MaskToU64, {{false, 0ull}, {true, 1ull}, {false, 0ull}, {true, 1ull}});
}

// Checks 32-bit unsigned add, sub, and mul with modular wraparound at 2^32,
// plus WidenMul32 producing exact full 64-bit products without truncation.
template <typename H>
void RunU32Arithmetic() {
  using L = typename H::Lane;
  constexpr std::array<uint32_t, 6> kVals = {
      0u, 1u, 2u, 0x7fffffffu, 0x80000000u, 0xffffffffu};

  std::vector<BinaryCase<uint32_t, uint32_t, uint32_t>> add_cases;
  std::vector<BinaryCase<uint32_t, uint32_t, uint32_t>> sub_cases;
  std::vector<BinaryCase<uint32_t, uint32_t, uint32_t>> mul_cases;
  std::vector<BinaryCase<uint32_t, uint32_t, uint64_t>> wmul_cases;
  for (uint32_t a : kVals) {
    for (uint32_t b : kVals) {
      const uint64_t full_sum = static_cast<uint64_t>(a) + b;
      const uint64_t full_diff = (static_cast<uint64_t>(a) + (1ull << 32)) - b;
      const uint64_t full_prod = static_cast<uint64_t>(a) * b;
      add_cases.push_back({a, b, static_cast<uint32_t>(full_sum)});
      sub_cases.push_back({a, b, static_cast<uint32_t>(full_diff)});
      mul_cases.push_back({a, b, static_cast<uint32_t>(full_prod)});
      wmul_cases.push_back({a, b, full_prod});
    }
  }
  add_cases.push_back({0xffffffffu, 1u, 0u});
  sub_cases.push_back({0u, 1u, 0xffffffffu});
  wmul_cases.push_back({0xffffffffu, 0xffffffffu, 0xfffffffe00000001ull});
  wmul_cases.push_back({0x80000000u, 2u, 0x100000000ull});

  CheckBinary<H>(L::AddU32, absl::MakeConstSpan(add_cases));
  CheckBinary<H>(L::SubU32, absl::MakeConstSpan(sub_cases));
  CheckBinary<H>(L::MulU32, absl::MakeConstSpan(mul_cases));
  CheckBinary<H>(L::WidenMul32, absl::MakeConstSpan(wmul_cases));
}

// Checks 32-bit bitwise AND/OR, shift-count masking modulo 32 with logical
// zero-fill for ShlU32/ShrU32, and ClzU32 for all bit positions plus clz(0)=32.
template <typename H>
void RunU32BitwiseShiftsAndClz() {
  using L = typename H::Lane;

  CheckBinary<H, uint32_t, uint32_t, uint32_t>(
      L::AndU32, {
                     {0x0f0f0f0fu, 0x00ff00ffu, 0x000f000fu},
                     {0xffffffffu, 0x80000000u, 0x80000000u},
                     {0xaaaaaaaau, 0x55555555u, 0u},
                     {0u, 0xffffffffu, 0u},
                 });
  CheckBinary<H, uint32_t, uint32_t, uint32_t>(
      L::OrU32, {
                    {0x0f0f0f0fu, 0x00ff00ffu, 0x0fff0fffu},
                    {0xaaaaaaaau, 0x55555555u, 0xffffffffu},
                    {0u, 0x80000000u, 0x80000000u},
                    {0u, 0u, 0u},
                });
  CheckBinary<H, uint32_t, uint32_t, uint32_t>(
      L::ShlU32, {
                     {1u, 0u, 1u},
                     {1u, 1u, 2u},
                     {1u, 31u, 0x80000000u},
                     // Shift counts >= 32 must wrap modulo 32.
                     {1u, 32u, 1u},
                     {1u, 33u, 2u},
                     {1u, 63u, 0x80000000u},
                     {1u, 0xffffffffu, 0x80000000u},
                     {0x12345678u, 4u, 0x23456780u},
                 });
  CheckBinary<H, uint32_t, uint32_t, uint32_t>(
      L::ShrU32,
      {
          {0x80000000u, 0u, 0x80000000u},
          {0x80000000u, 1u, 0x40000000u},
          {0x80000000u, 31u, 1u},
          // Shift counts >= 32 must wrap modulo 32 (logical zero-fill).
          {0x80000000u, 32u, 0x80000000u},
          {0x80000000u, 33u, 0x40000000u},
          {0x80000000u, 63u, 1u},
          {0x80000000u, 0xffffffffu, 1u},
          {0x12345678u, 4u, 0x01234567u},
      });

  // Test every single-bit value (2^k) and prefix of ones (2^(k+1)-1), plus 0.
  std::vector<UnaryCase<uint32_t, uint32_t>> clz_cases;
  clz_cases.push_back({0u, 32u});
  for (uint32_t k = 0; k < 32; ++k) {
    const uint32_t bit = uint32_t{1} << k;
    const uint32_t all_ones = (k == 31) ? 0xffffffffu : ((bit << 1) - 1u);
    clz_cases.push_back({bit, 31u - k});
    clz_cases.push_back({all_ones, 31u - k});
  }
  clz_cases.push_back({0xffffffffu, 0u});
  CheckUnary<H>(L::ClzU32, absl::MakeConstSpan(clz_cases));
}

// Checks 64-bit unsigned add, sub, and mul with modular wraparound at 2^64
// across 32-bit, 63-bit, and max-value boundary pairs.
template <typename H>
void RunU64Arithmetic() {
  using L = typename H::Lane;
  constexpr std::array<uint64_t, 7> kVals = {
      0ull,
      1ull,
      (1ull << 32) - 1ull,
      1ull << 32,
      (1ull << 63) - 1ull,
      1ull << 63,
      ~uint64_t{0},
  };

  std::vector<BinaryCase<uint64_t, uint64_t, uint64_t>> add_cases;
  std::vector<BinaryCase<uint64_t, uint64_t, uint64_t>> sub_cases;
  std::vector<BinaryCase<uint64_t, uint64_t, uint64_t>> mul_cases;
  for (uint64_t a : kVals) {
    for (uint64_t b : kVals) {
      const absl::uint128 sum = absl::uint128(a) + absl::uint128(b);
      const absl::uint128 diff =
          (absl::uint128(a) + (absl::uint128(1) << 64)) - absl::uint128(b);
      const absl::uint128 prod = absl::uint128(a) * absl::uint128(b);
      add_cases.push_back({a, b, absl::Uint128Low64(sum)});
      sub_cases.push_back({a, b, absl::Uint128Low64(diff)});
      mul_cases.push_back({a, b, absl::Uint128Low64(prod)});
    }
  }
  CheckBinary<H>(L::AddU64, absl::MakeConstSpan(add_cases));
  CheckBinary<H>(L::SubU64, absl::MakeConstSpan(sub_cases));
  CheckBinary<H>(L::MulU64, absl::MakeConstSpan(mul_cases));
}

// Checks 64-bit unsigned floor division, including division by zero returning
// 0 (with mixed zero/nonzero SIMD lanes) and high-bit rounding boundaries near
// 2^53, 2^62, 2^63, and UINT64_MAX.
template <typename H>
void RunDivU64() {
  using L = typename H::Lane;
  constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();

  // Interleave zero-divisor and nonzero-divisor cases so adjacent SIMD lanes
  // exercise mixed zero/nonzero divisors simultaneously.
  std::vector<BinaryCase<uint64_t, uint64_t, uint64_t>> cases = {
      {0ull, 0ull, 0ull},
      {42ull, 7ull, 6ull},
      {1ull, 0ull, 0ull},
      {kMax, kMax, 1ull},
      {42ull, 0ull, 0ull},
      {kMax - 1ull, kMax, 0ull},
      {kMax, 0ull, 0ull},
      {kMax, kMax - 1ull, 1ull},
      {kMax, 1ull, kMax},
      {0ull, 1ull, 0ull},
      {kMax, (1ull << 63) + 1ull, 1ull},
      {kMax, (1ull << 63) - 1ull, 2ull},
      // Exact quotient and +/-1 dividend edges just above 2^53 (binary64
      // significand precision) and 2^62, catching FP-reciprocal off-by-one
      // bugs.
      {((1ull << 53) + 3ull) * 2ull - 1ull, (1ull << 53) + 3ull, 1ull},
      {((1ull << 53) + 3ull) * 2ull, (1ull << 53) + 3ull, 2ull},
      {((1ull << 53) + 3ull) * 2ull + 1ull, (1ull << 53) + 3ull, 2ull},
      {((1ull << 53) + 1ull) * 2047ull - 1ull, (1ull << 53) + 1ull, 2046ull},
      {((1ull << 53) + 1ull) * 2047ull, (1ull << 53) + 1ull, 2047ull},
      {((1ull << 53) + 1ull) * 2047ull + 1ull, (1ull << 53) + 1ull, 2047ull},
      {((1ull << 62) + 1ull) * 2ull - 1ull, (1ull << 62) + 1ull, 1ull},
      {((1ull << 62) + 1ull) * 2ull, (1ull << 62) + 1ull, 2ull},
      {((1ull << 62) + 1ull) * 2ull + 1ull, (1ull << 62) + 1ull, 2ull},
  };

  // All-pairs boundary matrix around 0, 2^32, 2^53, 2^62, 2^63, and UINT64_MAX.
  constexpr std::array<uint64_t, 16> kDivEdges = {
      0ull,
      1ull,
      2ull,
      3ull,
      7ull,
      (1ull << 32) - 1ull,
      1ull << 32,
      (1ull << 32) + 1ull,
      (1ull << 53) - 1ull,
      (1ull << 53) + 1ull,
      (1ull << 62) - 1ull,
      (1ull << 62) + 1ull,
      (1ull << 63) - 1ull,
      1ull << 63,
      kMax - 1ull,
      kMax,
  };
  for (uint64_t a : kDivEdges) {
    for (uint64_t b : kDivEdges) {
      const uint64_t expected =
          b == 0 ? 0ull
                 : absl::Uint128Low64(absl::uint128(a) / absl::uint128(b));
      cases.push_back({a, b, expected});
    }
  }
  CheckBinary<H>(L::DivU64, absl::MakeConstSpan(cases));

  // Zero divisors must not raise FE_DIVBYZERO or FE_INVALID (e.g. via
  // float-based SIMD integer division paths on AVX3), even when the dividend
  // is UINT64_MAX.
  const std::vector<BinaryCase<uint64_t, uint64_t, uint64_t>> zero_div_cases = {
      {0ull, 0ull, 0ull}, {42ull, 7ull, 6ull}, {1ull, 0ull, 0ull},
      {kMax, 0ull, 0ull}, {42ull, 0ull, 0ull}, {kMax, kMax, 1ull},
  };
  std::feclearexcept(FE_ALL_EXCEPT);
  CheckBinary<H>(L::DivU64, absl::MakeConstSpan(zero_div_cases));
  volatile int fp_flags = std::fetestexcept(FE_DIVBYZERO | FE_INVALID);
  EXPECT_EQ(fp_flags, 0);
}

// Checks 64-bit bitwise AND/OR, shift-count masking modulo 64 with logical
// zero-fill for ShlU64/ShrU64, and ClzU64 for all bit positions plus clz(0)=64.
template <typename H>
void RunU64BitwiseShiftsAndClz() {
  using L = typename H::Lane;

  CheckBinary<H, uint64_t, uint64_t, uint64_t>(
      L::AndU64,
      {
          {0x0f0f0f0f0f0f0f0full, 0x00ff00ff00ff00ffull, 0x000f000f000f000full},
          {~0ull, 0x8000000000000000ull, 0x8000000000000000ull},
          {0xaaaaaaaaaaaaaaaaull, 0x5555555555555555ull, 0ull},
          {0ull, ~0ull, 0ull},
      });
  CheckBinary<H, uint64_t, uint64_t, uint64_t>(
      L::OrU64,
      {
          {0x0f0f0f0f0f0f0f0full, 0x00ff00ff00ff00ffull, 0x0fff0fff0fff0fffull},
          {0xaaaaaaaaaaaaaaaaull, 0x5555555555555555ull, ~0ull},
          {0ull, 0x8000000000000000ull, 0x8000000000000000ull},
          {0ull, 0ull, 0ull},
      });
  CheckBinary<H, uint64_t, uint64_t, uint64_t>(
      L::ShlU64, {
                     {1ull, 0ull, 1ull},
                     {1ull, 1ull, 2ull},
                     {1ull, 31ull, 0x80000000ull},
                     {1ull, 32ull, 0x100000000ull},
                     {1ull, 63ull, 0x8000000000000000ull},
                     // Shift counts >= 64 must wrap modulo 64.
                     {1ull, 64ull, 1ull},
                     {1ull, 65ull, 2ull},
                     {1ull, ~0ull, 0x8000000000000000ull},
                 });
  CheckBinary<H, uint64_t, uint64_t, uint64_t>(
      L::ShrU64,
      {
          {0x8000000000000000ull, 0ull, 0x8000000000000000ull},
          {0x8000000000000000ull, 1ull, 0x4000000000000000ull},
          {0x8000000000000000ull, 31ull, 0x100000000ull},
          {0x8000000000000000ull, 32ull, 0x80000000ull},
          {0x8000000000000000ull, 63ull, 1ull},
          // Shift counts >= 64 must wrap modulo 64 (logical zero-fill).
          {0x8000000000000000ull, 64ull, 0x8000000000000000ull},
          {0x8000000000000000ull, 65ull, 0x4000000000000000ull},
          {0x8000000000000000ull, ~0ull, 1ull},
      });

  // Test every single-bit value (2^k) and prefix of ones (2^(k+1)-1), plus 0.
  std::vector<UnaryCase<uint64_t, uint32_t>> clz_cases;
  clz_cases.push_back({0ull, 64u});
  for (uint32_t k = 0; k < 64; ++k) {
    const uint64_t bit = uint64_t{1} << k;
    const uint64_t all_ones = (k == 63) ? ~uint64_t{0} : ((bit << 1) - 1ull);
    clz_cases.push_back({bit, 63u - k});
    clz_cases.push_back({all_ones, 63u - k});
  }
  clz_cases.push_back({~uint64_t{0}, 0u});
  CheckUnary<H>(L::ClzU64, absl::MakeConstSpan(clz_cases));
}

// Checks signed 64-bit two's-complement add, sub, and negation, including
// wraparound across INT64_MAX/INT64_MIN and NegI64(INT64_MIN) == INT64_MIN.
template <typename H>
void RunI64Arithmetic() {
  using L = typename H::Lane;
  constexpr int64_t kMin = std::numeric_limits<int64_t>::min();
  constexpr int64_t kMax = std::numeric_limits<int64_t>::max();

  CheckBinary<H, int64_t, int64_t, int64_t>(
      L::AddI64, {
                     {0ll, 0ll, 0ll},
                     {1ll, -1ll, 0ll},
                     // Two's-complement wraparound across INT64_MAX/INT64_MIN.
                     {kMax, 1ll, kMin},
                     {kMin, -1ll, kMax},
                     {kMin, kMin, 0ll},
                     {kMax, kMax, -2ll},
                     {-1234567890123ll, 1234567890123ll, 0ll},
                 });
  CheckBinary<H, int64_t, int64_t, int64_t>(L::SubI64, {
                                                           {0ll, 0ll, 0ll},
                                                           {kMin, 1ll, kMax},
                                                           {kMax, -1ll, kMin},
                                                           {0ll, kMin, kMin},
                                                           {kMin, kMin, 0ll},
                                                           {1ll, 2ll, -1ll},
                                                       });
  CheckUnary<H, int64_t, int64_t>(
      L::NegI64, {
                     {0ll, 0ll},
                     {1ll, -1ll},
                     {-1ll, 1ll},
                     {kMax, kMin + 1ll},
                     // Two's-complement negation of INT64_MIN wraps to itself.
                     {kMin, kMin},
                     {-1234567890123ll, 1234567890123ll},
                 });
}

// Checks Eq, Lt, and Le ordering across sign-bit and extremal boundaries for
// unsigned 32-bit, unsigned 64-bit, and signed 64-bit integers.
template <typename H>
void RunComparisons() {
  using L = typename H::Lane;
  constexpr int64_t kI64Min = std::numeric_limits<int64_t>::min();
  constexpr int64_t kI64Max = std::numeric_limits<int64_t>::max();

  // Strictly increasing chains crossing the sign bit (0x7fff... / 0x8000...)
  // catch signed-vs-unsigned comparison bugs on SIMD backends.
  constexpr std::array<uint32_t, 5> kU32Chain = {0u, 1u, 0x7fffffffu,
                                                 0x80000000u, 0xffffffffu};
  std::vector<BinaryCase<uint32_t, uint32_t, bool>> eq32, lt32, le32;
  for (size_t i = 0; i < kU32Chain.size(); ++i) {
    for (size_t j = 0; j < kU32Chain.size(); ++j) {
      eq32.push_back({kU32Chain[i], kU32Chain[j], i == j});
      lt32.push_back({kU32Chain[i], kU32Chain[j], i < j});
      le32.push_back({kU32Chain[i], kU32Chain[j], i <= j});
    }
  }
  CheckBinary<H>(L::EqU32, absl::MakeConstSpan(eq32));
  CheckBinary<H>(L::LtU32, absl::MakeConstSpan(lt32));
  CheckBinary<H>(L::LeU32, absl::MakeConstSpan(le32));

  constexpr std::array<uint64_t, 5> kU64Chain = {
      0ull, 1ull, 0x7fffffffffffffffull, 0x8000000000000000ull, ~0ull};
  std::vector<BinaryCase<uint64_t, uint64_t, bool>> eq64, lt64, le64;
  for (size_t i = 0; i < kU64Chain.size(); ++i) {
    for (size_t j = 0; j < kU64Chain.size(); ++j) {
      eq64.push_back({kU64Chain[i], kU64Chain[j], i == j});
      lt64.push_back({kU64Chain[i], kU64Chain[j], i < j});
      le64.push_back({kU64Chain[i], kU64Chain[j], i <= j});
    }
  }
  CheckBinary<H>(L::EqU64, absl::MakeConstSpan(eq64));
  CheckBinary<H>(L::LtU64, absl::MakeConstSpan(lt64));
  CheckBinary<H>(L::LeU64, absl::MakeConstSpan(le64));

  constexpr std::array<int64_t, 8> kI64Chain = {
      kI64Min, -1234567890123ll, -2ll, -1ll, 0ll, 1ll, 2ll, kI64Max};
  std::vector<BinaryCase<int64_t, int64_t, bool>> eqi64, lti64, lei64;
  for (size_t i = 0; i < kI64Chain.size(); ++i) {
    for (size_t j = 0; j < kI64Chain.size(); ++j) {
      eqi64.push_back({kI64Chain[i], kI64Chain[j], i == j});
      lti64.push_back({kI64Chain[i], kI64Chain[j], i < j});
      lei64.push_back({kI64Chain[i], kI64Chain[j], i <= j});
    }
  }
  CheckBinary<H>(L::EqI64, absl::MakeConstSpan(eqi64));
  CheckBinary<H>(L::LtI64, absl::MakeConstSpan(lti64));
  CheckBinary<H>(L::LeI64, absl::MakeConstSpan(lei64));
}

// Checks mask boolean ops (AND, OR, XOR, NOT) with canonical all-0/all-1 lane
// representation enforced on store, plus per-lane Select for U32/U64/I64/Mask.
template <typename H>
void RunMasksAndSelect() {
  using L = typename H::Lane;
  constexpr int64_t kI64Min = std::numeric_limits<int64_t>::min();
  constexpr int64_t kI64Max = std::numeric_limits<int64_t>::max();

  CheckBinary<H, bool, bool, bool>(L::AndMask, {{false, false, false},
                                                {false, true, false},
                                                {true, false, false},
                                                {true, true, true}});
  CheckBinary<H, bool, bool, bool>(L::OrMask, {{false, false, false},
                                               {false, true, true},
                                               {true, false, true},
                                               {true, true, true}});
  CheckBinary<H, bool, bool, bool>(L::XorMask, {{false, false, false},
                                                {false, true, true},
                                                {true, false, true},
                                                {true, true, false}});
  CheckUnary<H, bool, bool>(
      L::NotMask, {{false, true}, {true, false}, {false, true}, {true, false}});

  auto select_fn = [](auto c, auto t, auto f) { return L::Select(c, t, f); };
  CheckTernary<H, bool, uint32_t, uint32_t, uint32_t>(
      select_fn, {
                     {true, 0x11111111u, 0x22222222u, 0x11111111u},
                     {false, 0x33333333u, 0x44444444u, 0x44444444u},
                     {true, 0xffffffffu, 0u, 0xffffffffu},
                     {false, 0x80000000u, 1u, 1u},
                 });
  CheckTernary<H, bool, uint64_t, uint64_t, uint64_t>(
      select_fn, {
                     {true, 0x1111111111111111ull, 0x2222222222222222ull,
                      0x1111111111111111ull},
                     {false, 0x3333333333333333ull, 0x4444444444444444ull,
                      0x4444444444444444ull},
                     {true, ~0ull, 0ull, ~0ull},
                     {false, 1ull << 63, 1ull, 1ull},
                 });
  CheckTernary<H, bool, int64_t, int64_t, int64_t>(
      select_fn, {
                     {true, kI64Min, kI64Max, kI64Min},
                     {false, kI64Min, kI64Max, kI64Max},
                     {true, -1ll, 1ll, -1ll},
                     {false, -1ll, 1ll, 1ll},
                 });
  CheckTernary<H, bool, bool, bool, bool>(select_fn,
                                          {
                                              {true, true, false, true},
                                              {false, true, false, false},
                                              {true, false, true, false},
                                              {false, false, true, true},
                                          });
}

}  // namespace

namespace {

// Canonical IEEE-754 binary64 bit patterns for boundary and NaN tests.
constexpr F64 kPosZero{0x0000000000000000ull};
constexpr F64 kNegZero{0x8000000000000000ull};
constexpr F64 kPosSubMin{0x0000000000000001ull};  // 2^-1074 (min subnormal)
constexpr F64 kNegSubMin{0x8000000000000001ull};
constexpr F64 kPosDblMin{0x0010000000000000ull};  // 2^-1022 (min normal)
constexpr F64 kNegDblMin{0x8010000000000000ull};
constexpr F64 kPosDblMax{0x7fefffffffffffffull};  // (2 - 2^-52) * 2^1023
constexpr F64 kNegDblMax{0xffefffffffffffffull};
constexpr F64 kPosInf{0x7ff0000000000000ull};
constexpr F64 kNegInf{0xfff0000000000000ull};
constexpr F64 kPosQNaN{0x7ff8000000000000ull};  // canonical quiet NaN
constexpr F64 kNegQNaN{0xfff8000000000000ull};
constexpr F64 kPayloadNaN{0x7ff8000000001234ull};  // quiet NaN with payload
constexpr F64 kSNaN{0x7ff0000000000001ull};        // signaling NaN

constexpr bool IsF64NaN(F64 f) {
  return (((f.bits >> 52) & 0x7ffull) == 0x7ffull) &&
         ((f.bits & 0x000fffffffffffffull) != 0ull);
}

// Checks exact 64-bit preservation for ConstF64Bits, U64BitsToF64,
// F64ToU64Bits, sign-bit flipping/clearing (NegF64, AbsF64), and per-lane
// Select across signed zeros, subnormals, infinities, and
// quiet/signaling/payload NaNs.
template <typename H>
void RunF64BitcastsSignAndSelect() {
  using L = typename H::Lane;
  constexpr size_t kW = H::kWidth;
  constexpr std::array<F64, 15> kAllBits = {
      kPosZero,
      kNegZero,
      F64FromDouble(1.0),
      F64FromDouble(-1.0),
      kPosSubMin,
      kNegSubMin,
      kPosDblMin,
      kPosDblMax,
      kNegDblMax,
      kPosInf,
      kNegInf,
      kPosQNaN,
      kNegQNaN,
      kPayloadNaN,
      kSNaN,
  };

  for (F64 f : kAllBits) {
    F64 got[kW];
    H::Store(L::ConstF64Bits(f.bits), got);
    for (size_t w = 0; w < kW; ++w) EXPECT_EQ(got[w].bits, f.bits);
  }

  std::vector<UnaryCase<uint64_t, F64>> u64_to_f64;
  std::vector<UnaryCase<F64, uint64_t>> f64_to_u64;
  std::vector<UnaryCase<F64, F64>> neg_cases, abs_cases;
  for (F64 f : kAllBits) {
    u64_to_f64.push_back({f.bits, f});
    f64_to_u64.push_back({f, f.bits});
    neg_cases.push_back({f, F64{f.bits ^ (uint64_t{1} << 63)}});
    abs_cases.push_back({f, F64{f.bits & ~(uint64_t{1} << 63)}});
  }
  CheckUnary<H>(L::U64BitsToF64, absl::MakeConstSpan(u64_to_f64));
  CheckUnary<H>(L::F64ToU64Bits, absl::MakeConstSpan(f64_to_u64));
  CheckUnary<H>(L::NegF64, absl::MakeConstSpan(neg_cases));
  CheckUnary<H>(L::AbsF64, absl::MakeConstSpan(abs_cases));

  auto select_fn = [](auto c, auto t, auto f) { return L::Select(c, t, f); };
  CheckTernary<H, bool, F64, F64, F64>(
      select_fn, {
                     {true, kNegZero, kPosZero, kNegZero},
                     {false, kNegZero, kPosZero, kPosZero},
                     {true, kPayloadNaN, kPosQNaN, kPayloadNaN},
                     {false, kPayloadNaN, kSNaN, kSNaN},
                 });
}

// Checks IEEE-754 binary64 round-to-nearest-even arithmetic (Add, Sub, Mul,
// Div, Sqrt, Fma) across subnormals, overflow, signed zeros, invalid/NaN
// propagation, and fused FmaF64 versus unfused AddF64(MulF64).
template <typename H>
void RunF64ArithmeticAndRounding() {
  using L = typename H::Lane;
  constexpr size_t kW = H::kWidth;

  CheckBinary<H, F64, F64, F64>(
      L::AddF64,
      {
          // Ties-to-even at 1.0: midpoint rounds down to even (1.0) and up to
          // even (1 + 2^-51).
          {F64FromDouble(1.0), F64FromDouble(0x1p-53), F64FromDouble(1.0)},
          {F64FromDouble(1.0 + 0x1p-52), F64FromDouble(0x1p-53),
           F64FromDouble(1.0 + 0x1p-51)},
          // Subnormal addition (no FTZ/DAZ).
          {kPosSubMin, kPosSubMin, F64{0x0000000000000002ull}},
          // Overflow threshold: DBL_MAX + 0.5 ULP (2^970) overflows to +inf,
          // while just below 0.5 ULP stays DBL_MAX.
          {kPosDblMax, F64FromDouble(0x1p970), kPosInf},
          {kPosDblMax, F64FromDouble(0x1p970 - 0x1p917), kPosDblMax},
          // IEEE-754 signed-zero addition rules in RNE.
          {kNegZero, kNegZero, kNegZero},
          {kPosZero, kNegZero, kPosZero},
          {kNegZero, kPosZero, kPosZero},
      });
  CheckBinary<H, F64, F64, F64>(
      L::SubF64,
      {
          // Normal-to-subnormal step: 2^-1022 - 2^-1074 = max subnormal.
          {F64FromDouble(0x1p-1022), F64FromDouble(0x1p-1074),
           F64{0x000fffffffffffffull}},
          {kNegZero, kPosZero, kNegZero},
          {kPosZero, kNegZero, kPosZero},
          {F64FromDouble(1.0), F64FromDouble(1.0), kPosZero},
      });
  CheckBinary<H, F64, F64, F64>(
      L::MulF64, {
                     {F64FromDouble(0x1p-1022), F64FromDouble(0.5),
                      F64FromDouble(0x1p-1023)},
                     {kNegZero, F64FromDouble(2.0), kNegZero},
                     {kNegZero, F64FromDouble(-2.0), kPosZero},
                     {kPosDblMax, F64FromDouble(2.0), kPosInf},
                     {kNegDblMax, F64FromDouble(2.0), kNegInf},
                 });
  CheckBinary<H, F64, F64, F64>(
      L::DivF64,
      {
          {F64FromDouble(1.0), kPosZero, kPosInf},
          {F64FromDouble(1.0), kNegZero, kNegInf},
          {F64FromDouble(-1.0), kPosInf, kNegZero},
          {F64FromDouble(1.0), kPosInf, kPosZero},
          {F64FromDouble(3.0), F64FromDouble(2.0), F64FromDouble(1.5)},
      });
  CheckUnary<H, F64, F64>(
      L::SqrtF64, {
                      {kPosZero, kPosZero},
                      {kNegZero, kNegZero},
                      {F64FromDouble(4.0), F64FromDouble(2.0)},
                      {F64FromDouble(2.0), F64FromDouble(0x1.6a09e667f3bcdp+0)},
                      {kPosInf, kPosInf},
                  });

  // Fused FMA vs unfused add(mul): (1 + 2^-27)(1 - 2^-27) - 1 = -2^-54 exact
  // with FMA, whereas unfused rounds the product to 1.0 and cancels to +0.0.
  constexpr F64 kFA = F64FromDouble(1.0 + 0x1p-27);
  constexpr F64 kFB = F64FromDouble(1.0 - 0x1p-27);
  constexpr F64 kFC = F64FromDouble(-1.0);
  CheckTernary<H, F64, F64, F64, F64>(
      L::FmaF64, {
                     {kFA, kFB, kFC, F64FromDouble(-0x1p-54)},
                     {F64FromDouble(1.0), F64FromDouble(2.0),
                      F64FromDouble(3.0), F64FromDouble(5.0)},
                 });
  CheckTernary<H, F64, F64, F64, F64>(
      [](auto a, auto b, auto c) { return L::AddF64(L::MulF64(a, b), c); },
      {{kFA, kFB, kFC, kPosZero}});

  auto expect_bin_nan = [&](F64 a, F64 b, auto op) {
    F64 ab[kW] = {}, bb[kW] = {}, got[kW];
    ab[0] = a;
    bb[0] = b;
    H::Store(op(H::Load(ab), H::Load(bb)), got);
    EXPECT_TRUE(IsF64NaN(got[0]));
  };
  auto expect_un_nan = [&](F64 a, auto op) {
    F64 ab[kW] = {}, got[kW];
    ab[0] = a;
    H::Store(op(H::Load(ab)), got);
    EXPECT_TRUE(IsF64NaN(got[0]));
  };
  auto expect_ter_nan = [&](F64 a, F64 b, F64 c, auto op) {
    F64 ab[kW] = {}, bb[kW] = {}, cb[kW] = {}, got[kW];
    ab[0] = a;
    bb[0] = b;
    cb[0] = c;
    H::Store(op(H::Load(ab), H::Load(bb), H::Load(cb)), got);
    EXPECT_TRUE(IsF64NaN(got[0]));
  };

  // Invalid operations (0/0, inf-inf, 0*inf, sqrt(-1), etc.) must yield NaN.
  expect_bin_nan(kPosZero, kPosZero, L::DivF64);
  expect_bin_nan(kPosInf, kPosInf, L::SubF64);
  expect_bin_nan(kPosInf, kNegInf, L::AddF64);
  expect_bin_nan(kPosZero, kPosInf, L::MulF64);
  expect_bin_nan(kPosInf, kPosInf, L::DivF64);
  expect_un_nan(F64FromDouble(-1.0), L::SqrtF64);
  expect_ter_nan(kPosZero, kPosInf, F64FromDouble(1.0), L::FmaF64);
  expect_ter_nan(F64FromDouble(1.0), kPosInf, kNegInf, L::FmaF64);

  // Quiet NaN in any operand position must propagate NaN.
  expect_bin_nan(kPosQNaN, F64FromDouble(1.0), L::AddF64);
  expect_bin_nan(F64FromDouble(1.0), kPosQNaN, L::AddF64);
  expect_bin_nan(kPosQNaN, F64FromDouble(1.0), L::SubF64);
  expect_bin_nan(F64FromDouble(1.0), kPosQNaN, L::SubF64);
  expect_bin_nan(kPosQNaN, F64FromDouble(1.0), L::MulF64);
  expect_bin_nan(F64FromDouble(1.0), kPosQNaN, L::MulF64);
  expect_bin_nan(kPosQNaN, F64FromDouble(1.0), L::DivF64);
  expect_bin_nan(F64FromDouble(1.0), kPosQNaN, L::DivF64);
  expect_un_nan(kPosQNaN, L::SqrtF64);
  expect_ter_nan(kPosQNaN, F64FromDouble(1.0), F64FromDouble(1.0), L::FmaF64);
  expect_ter_nan(F64FromDouble(1.0), kPosQNaN, F64FromDouble(1.0), L::FmaF64);
  expect_ter_nan(F64FromDouble(1.0), F64FromDouble(1.0), kPosQNaN, L::FmaF64);
}

// Checks ordered binary64 EqF64, LtF64, and LeF64 across subnormals, normals,
// and infinities, including -0.0 == +0.0 and unordered NaNs returning false.
template <typename H>
void RunF64Comparisons() {
  using L = typename H::Lane;
  constexpr std::array<F64, 11> kOrdered = {
      kNegInf,  kNegDblMax, F64FromDouble(-1.0), kNegDblMin,         kNegSubMin,
      kPosZero, kPosSubMin, kPosDblMin,          F64FromDouble(1.0), kPosDblMax,
      kPosInf,
  };
  std::vector<BinaryCase<F64, F64, bool>> eq_c, lt_c, le_c;
  for (size_t i = 0; i < kOrdered.size(); ++i) {
    for (size_t j = 0; j < kOrdered.size(); ++j) {
      eq_c.push_back({kOrdered[i], kOrdered[j], i == j});
      lt_c.push_back({kOrdered[i], kOrdered[j], i < j});
      le_c.push_back({kOrdered[i], kOrdered[j], i <= j});
    }
  }
  for (F64 a : {kPosZero, kNegZero}) {
    for (F64 b : {kPosZero, kNegZero}) {
      eq_c.push_back({a, b, true});
      lt_c.push_back({a, b, false});
      le_c.push_back({a, b, true});
    }
  }
  for (F64 nan_f : {kPosQNaN, kNegQNaN, kPayloadNaN, kSNaN}) {
    for (F64 other : {kPosZero, F64FromDouble(1.0), kPosInf, nan_f}) {
      eq_c.push_back({nan_f, other, false});
      eq_c.push_back({other, nan_f, false});
      lt_c.push_back({nan_f, other, false});
      lt_c.push_back({other, nan_f, false});
      le_c.push_back({nan_f, other, false});
      le_c.push_back({other, nan_f, false});
    }
  }
  CheckBinary<H>(L::EqF64, absl::MakeConstSpan(eq_c));
  CheckBinary<H>(L::LtF64, absl::MakeConstSpan(lt_c));
  CheckBinary<H>(L::LeF64, absl::MakeConstSpan(le_c));
}

}  // namespace

void ScalarConstantsAndConversions() {
  RunConstantsAndConversions<ScalarHarness>();
}
void HwyConstantsAndConversions() { RunConstantsAndConversions<HwyHarness>(); }

void ScalarU32Arithmetic() { RunU32Arithmetic<ScalarHarness>(); }
void HwyU32Arithmetic() { RunU32Arithmetic<HwyHarness>(); }

void ScalarU32BitwiseShiftsAndClz() {
  RunU32BitwiseShiftsAndClz<ScalarHarness>();
}
void HwyU32BitwiseShiftsAndClz() { RunU32BitwiseShiftsAndClz<HwyHarness>(); }

void ScalarU64Arithmetic() { RunU64Arithmetic<ScalarHarness>(); }
void HwyU64Arithmetic() { RunU64Arithmetic<HwyHarness>(); }

void ScalarDivU64() { RunDivU64<ScalarHarness>(); }
void HwyDivU64() { RunDivU64<HwyHarness>(); }

void ScalarU64BitwiseShiftsAndClz() {
  RunU64BitwiseShiftsAndClz<ScalarHarness>();
}
void HwyU64BitwiseShiftsAndClz() { RunU64BitwiseShiftsAndClz<HwyHarness>(); }

void ScalarI64Arithmetic() { RunI64Arithmetic<ScalarHarness>(); }
void HwyI64Arithmetic() { RunI64Arithmetic<HwyHarness>(); }

void ScalarComparisons() { RunComparisons<ScalarHarness>(); }
void HwyComparisons() { RunComparisons<HwyHarness>(); }

void ScalarMasksAndSelect() { RunMasksAndSelect<ScalarHarness>(); }
void HwyMasksAndSelect() { RunMasksAndSelect<HwyHarness>(); }

void ScalarF64BitcastsSignAndSelect() {
  RunF64BitcastsSignAndSelect<ScalarHarness>();
}
void HwyF64BitcastsSignAndSelect() {
  RunF64BitcastsSignAndSelect<HwyHarness>();
}

void ScalarF64ArithmeticAndRounding() {
  RunF64ArithmeticAndRounding<ScalarHarness>();
}
void HwyF64ArithmeticAndRounding() {
  RunF64ArithmeticAndRounding<HwyHarness>();
}

void ScalarF64Comparisons() { RunF64Comparisons<ScalarHarness>(); }
void HwyF64Comparisons() { RunF64Comparisons<HwyHarness>(); }

}  // namespace HWY_NAMESPACE
}  // namespace jax::numerics_verified
HWY_AFTER_NAMESPACE();

#if HWY_ONCE

namespace jax::numerics_verified {
namespace {

HWY_EXPORT(ScalarConstantsAndConversions);
HWY_EXPORT(HwyConstantsAndConversions);
HWY_EXPORT(ScalarU32Arithmetic);
HWY_EXPORT(HwyU32Arithmetic);
HWY_EXPORT(ScalarU32BitwiseShiftsAndClz);
HWY_EXPORT(HwyU32BitwiseShiftsAndClz);
HWY_EXPORT(ScalarU64Arithmetic);
HWY_EXPORT(HwyU64Arithmetic);
HWY_EXPORT(ScalarDivU64);
HWY_EXPORT(HwyDivU64);
HWY_EXPORT(ScalarU64BitwiseShiftsAndClz);
HWY_EXPORT(HwyU64BitwiseShiftsAndClz);
HWY_EXPORT(ScalarI64Arithmetic);
HWY_EXPORT(HwyI64Arithmetic);
HWY_EXPORT(ScalarComparisons);
HWY_EXPORT(HwyComparisons);
HWY_EXPORT(ScalarMasksAndSelect);
HWY_EXPORT(HwyMasksAndSelect);
HWY_EXPORT(ScalarF64BitcastsSignAndSelect);
HWY_EXPORT(HwyF64BitcastsSignAndSelect);
HWY_EXPORT(ScalarF64ArithmeticAndRounding);
HWY_EXPORT(HwyF64ArithmeticAndRounding);
HWY_EXPORT(ScalarF64Comparisons);
HWY_EXPORT(HwyF64Comparisons);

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

class LaneTest : public ::testing::TestWithParam<LaneParam> {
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

// Tests constant broadcasts and integer/mask conversions.
TEST_P(LaneTest, ConstantsAndConversions) {
  RunForParam([] { HWY_DYNAMIC_DISPATCH(ScalarConstantsAndConversions)(); },
              [] { HWY_DYNAMIC_DISPATCH(HwyConstantsAndConversions)(); });
}

// Tests 32-bit unsigned modular arithmetic and 64-bit widening multiply.
TEST_P(LaneTest, U32Arithmetic) {
  RunForParam([] { HWY_DYNAMIC_DISPATCH(ScalarU32Arithmetic)(); },
              [] { HWY_DYNAMIC_DISPATCH(HwyU32Arithmetic)(); });
}

// Tests 32-bit bitwise ops, modulo-32 logical shifts, and ClzU32.
TEST_P(LaneTest, U32BitwiseShiftsAndClz) {
  RunForParam([] { HWY_DYNAMIC_DISPATCH(ScalarU32BitwiseShiftsAndClz)(); },
              [] { HWY_DYNAMIC_DISPATCH(HwyU32BitwiseShiftsAndClz)(); });
}

// Tests 64-bit unsigned modular add, sub, and mul.
TEST_P(LaneTest, U64Arithmetic) {
  RunForParam([] { HWY_DYNAMIC_DISPATCH(ScalarU64Arithmetic)(); },
              [] { HWY_DYNAMIC_DISPATCH(HwyU64Arithmetic)(); });
}

// Tests 64-bit unsigned floor division, zero divisors, and high-bit edges.
TEST_P(LaneTest, DivU64) {
  RunForParam([] { HWY_DYNAMIC_DISPATCH(ScalarDivU64)(); },
              [] { HWY_DYNAMIC_DISPATCH(HwyDivU64)(); });
}

// Tests 64-bit bitwise ops, modulo-64 logical shifts, and ClzU64.
TEST_P(LaneTest, U64BitwiseShiftsAndClz) {
  RunForParam([] { HWY_DYNAMIC_DISPATCH(ScalarU64BitwiseShiftsAndClz)(); },
              [] { HWY_DYNAMIC_DISPATCH(HwyU64BitwiseShiftsAndClz)(); });
}

// Tests signed 64-bit two's-complement add, sub, and negation overflow.
TEST_P(LaneTest, I64Arithmetic) {
  RunForParam([] { HWY_DYNAMIC_DISPATCH(ScalarI64Arithmetic)(); },
              [] { HWY_DYNAMIC_DISPATCH(HwyI64Arithmetic)(); });
}

// Tests unsigned U32/U64 and signed I64 equality and ordering comparisons.
TEST_P(LaneTest, Comparisons) {
  RunForParam([] { HWY_DYNAMIC_DISPATCH(ScalarComparisons)(); },
              [] { HWY_DYNAMIC_DISPATCH(HwyComparisons)(); });
}

// Tests mask boolean ops, canonical mask lanes, and per-lane Select.
TEST_P(LaneTest, MasksAndSelect) {
  RunForParam([] { HWY_DYNAMIC_DISPATCH(ScalarMasksAndSelect)(); },
              [] { HWY_DYNAMIC_DISPATCH(HwyMasksAndSelect)(); });
}

// Tests exact f64 bit-casts, sign-bit ops, and Select including -0.0 and NaNs.
TEST_P(LaneTest, F64BitcastsSignAndSelect) {
  RunForParam([] { HWY_DYNAMIC_DISPATCH(ScalarF64BitcastsSignAndSelect)(); },
              [] { HWY_DYNAMIC_DISPATCH(HwyF64BitcastsSignAndSelect)(); });
}

// Tests IEEE-754 RNE f64 arithmetic, NaNs, and fused vs unfused FmaF64.
TEST_P(LaneTest, F64ArithmeticAndRounding) {
  RunForParam([] { HWY_DYNAMIC_DISPATCH(ScalarF64ArithmeticAndRounding)(); },
              [] { HWY_DYNAMIC_DISPATCH(HwyF64ArithmeticAndRounding)(); });
}

// Tests ordered f64 comparisons, signed-zero equality, and unordered NaNs.
TEST_P(LaneTest, F64Comparisons) {
  RunForParam([] { HWY_DYNAMIC_DISPATCH(ScalarF64Comparisons)(); },
              [] { HWY_DYNAMIC_DISPATCH(HwyF64Comparisons)(); });
}

// Tests that the default FP environment uses IEEE-754 RNE without FTZ/DAZ.
TEST(FpEnvironmentTest, DefaultIsIeee754RneNoFtz) {
  EXPECT_TRUE(CheckFpEnvironment().ok());
  if (std::fesetround(FE_UPWARD) == 0) {
    EXPECT_EQ(CheckFpEnvironment().code(),
              absl::StatusCode::kFailedPrecondition);
    EXPECT_EQ(std::fesetround(FE_TONEAREST), 0);
    EXPECT_TRUE(CheckFpEnvironment().ok());
  }
#if defined(__SSE2__)
  {
    const unsigned int saved_rm = _MM_GET_ROUNDING_MODE();
    _MM_SET_ROUNDING_MODE(_MM_ROUND_UP);
    EXPECT_EQ(CheckFpEnvironment().code(),
              absl::StatusCode::kFailedPrecondition);
    _MM_SET_ROUNDING_MODE(saved_rm);
    EXPECT_TRUE(CheckFpEnvironment().ok());
  }
#endif
  {
    tsl::port::ScopedFlushDenormal flush;
    EXPECT_EQ(CheckFpEnvironment().code(),
              absl::StatusCode::kFailedPrecondition);
  }
  EXPECT_TRUE(CheckFpEnvironment().ok());
}

INSTANTIATE_TEST_SUITE_P(AllLanes, LaneTest,
                         ::testing::ValuesIn(GetLaneParams()), LaneParamName);

}  // namespace
}  // namespace jax::numerics_verified

#endif  // HWY_ONCE
