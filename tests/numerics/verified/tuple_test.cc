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

#include "third_party/py/jax/tests/numerics/verified/trusted/tuple.h"

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "xla/tsl/platform/test.h"

#ifndef HWY_DISABLED_TARGETS
#define HWY_DISABLED_TARGETS                                                  \
  (HWY_AVX3_DL | HWY_AVX3_ZEN4 | HWY_AVX3_SPR | HWY_AVX10_2 | HWY_NEON_BF16 | \
   HWY_ALL_SVE | HWY_RVV)
#endif

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE \
  "third_party/py/jax/tests/numerics/verified/tuple_test.cc"
#include "hwy/foreach_target.h"
#include "hwy/highway.h"

HWY_BEFORE_NAMESPACE();
namespace jax::numerics_verified {
namespace HWY_NAMESPACE {

#include "third_party/py/jax/tests/numerics/verified/trusted/hwy_lane_inl.h"

namespace {

void HwyMakeTupleAndGetImpl() {
  constexpr size_t kWidth = HwyRegLane::kWidth;

  HWY_ALIGN uint32_t in_u32[kWidth];
  HWY_ALIGN uint32_t in_u32_b[kWidth];
  HWY_ALIGN uint64_t in_u64[kWidth];
  HWY_ALIGN int64_t in_i64[kWidth];
  HWY_ALIGN uint64_t in_mask[kWidth];
  for (size_t w = 0; w < kWidth; ++w) {
    in_u32[w] = static_cast<uint32_t>(100 + w * 7);
    in_u32_b[w] = static_cast<uint32_t>(0x12340000u + w * 13);
    in_u64[w] = 0x100000000ull + static_cast<uint64_t>(w) * 101ull;
    in_i64[w] = (w % 2 == 0) ? static_cast<int64_t>(w + 1) * 17
                             : -static_cast<int64_t>(w + 1) * 29;
    in_mask[w] = (w % 2 == 0) ? ~uint64_t{0} : uint64_t{0};
  }

  const HwyRegLane::U32 v_u32 = hn::Load(HwyRegLane::DU32(), in_u32);
  const HwyRegLane::U32 v_u32_b = hn::Load(HwyRegLane::DU32(), in_u32_b);
  const HwyRegLane::U64 v_u64 = hn::Load(HwyRegLane::DU64(), in_u64);
  const HwyRegLane::I64 v_i64 = hn::Load(HwyRegLane::DI64(), in_i64);
  const HwyRegLane::Mask v_mask{hn::Load(HwyRegLane::DU64(), in_mask)};

  auto check_u32 = [](HwyRegLane::U32 v, const uint32_t* expected) {
    HWY_ALIGN uint32_t out[kWidth];
    hn::Store(v, HwyRegLane::DU32(), out);
    for (size_t w = 0; w < kWidth; ++w) {
      EXPECT_EQ(out[w], expected[w]) << "lane " << w;
    }
  };
  auto check_u64 = [](HwyRegLane::U64 v, const uint64_t* expected) {
    HWY_ALIGN uint64_t out[kWidth];
    hn::Store(v, HwyRegLane::DU64(), out);
    for (size_t w = 0; w < kWidth; ++w) {
      EXPECT_EQ(out[w], expected[w]) << "lane " << w;
    }
  };
  auto check_i64 = [](HwyRegLane::I64 v, const int64_t* expected) {
    HWY_ALIGN int64_t out[kWidth];
    hn::Store(v, HwyRegLane::DI64(), out);
    for (size_t w = 0; w < kWidth; ++w) {
      EXPECT_EQ(out[w], expected[w]) << "lane " << w;
    }
  };
  auto check_mask = [](HwyRegLane::Mask v, const uint64_t* expected) {
    HWY_ALIGN uint64_t out[kWidth];
    hn::Store(v.v, HwyRegLane::DU64(), out);
    for (size_t w = 0; w < kWidth; ++w) {
      EXPECT_EQ(out[w], expected[w]) << "lane " << w;
    }
  };

  // 0-tuple (Unit).
  const Unit u = HwyMakeTuple();
  static_assert(std::is_same_v<decltype(u), const Unit>);
  (void)u;

  // 1-tuple.
  const auto t1 = HwyMakeTuple(v_u32);
  check_u32(HwyGet<0, 1>(t1), in_u32);

  // 2-tuple.
  const auto t2 = HwyMakeTuple(v_u32, v_u64);
  check_u32(HwyGet<0, 2>(t2), in_u32);
  check_u64(HwyGet<1, 2>(t2), in_u64);

  // 3-tuple.
  const auto t3 = HwyMakeTuple(v_u32, v_i64, v_mask);
  check_u32(HwyGet<0, 3>(t3), in_u32);
  check_i64(HwyGet<1, 3>(t3), in_i64);
  check_mask(HwyGet<2, 3>(t3), in_mask);

  // 5-tuple holding distinct per-lane U32, U64, I64, Mask, and U32 vectors.
  const auto t5 = HwyMakeTuple(v_u32, v_u64, v_i64, v_mask, v_u32_b);
  check_u32(HwyGet<0, 5>(t5), in_u32);
  check_u64(HwyGet<1, 5>(t5), in_u64);
  check_i64(HwyGet<2, 5>(t5), in_i64);
  check_mask(HwyGet<3, 5>(t5), in_mask);
  check_u32(HwyGet<4, 5>(t5), in_u32_b);
}

}  // namespace
}  // namespace HWY_NAMESPACE
}  // namespace jax::numerics_verified
HWY_AFTER_NAMESPACE();

#if HWY_ONCE

namespace jax::numerics_verified {
namespace {

HWY_EXPORT(HwyMakeTupleAndGetImpl);

// Verifies that Unit and Pair are pure C++ aggregates supporting brace
// initialization, CTAD, .v0/.v1 field access, and structured bindings.
TEST(TupleTest, UnitAndPairAggregates) {
  static_assert(std::is_aggregate_v<Unit>);
  static_assert(std::is_aggregate_v<Pair<int, double>>);
  static_assert(std::is_same_v<Tuple<>, Unit>);
  static_assert(std::is_same_v<Tuple<int>, int>);
  static_assert(std::is_same_v<Tuple<int, uint64_t>, Pair<int, uint64_t>>);
  static_assert(
      std::is_same_v<Tuple<int, double, bool>, Pair<int, Pair<double, bool>>>);

  const Unit u{};
  (void)u;

  const Pair<int, uint64_t> p{1, 2ull};
  EXPECT_EQ(p.v0, 1);
  EXPECT_EQ(p.v1, 2ull);
  const auto [b0, b1] = p;
  EXPECT_EQ(b0, 1);
  EXPECT_EQ(b1, 2ull);

  // C++20 CTAD with aggregate Pair construction.
  const Pair deduced{3, 4.5};
  static_assert(std::is_same_v<decltype(deduced), const Pair<int, double>>);
  EXPECT_EQ(deduced.v0, 3);
  EXPECT_EQ(deduced.v1, 4.5);
}

// Verifies MakeTuple and Get<I, N> on right-nested Pair tuples, including
// mutable access and trailing Pair elements.
TEST(TupleTest, MakeTupleAndGet) {
  const Unit u = MakeTuple();
  (void)u;
  EXPECT_EQ(MakeTuple(42), 42);

  auto t5 = MakeTuple(1, 2, 3, 4, 5);
  static_assert(std::is_same_v<decltype(t5), Tuple<int, int, int, int, int>>);
  EXPECT_EQ((Get<0, 5>(t5)), 1);
  EXPECT_EQ((Get<1, 5>(t5)), 2);
  EXPECT_EQ((Get<2, 5>(t5)), 3);
  EXPECT_EQ((Get<3, 5>(t5)), 4);
  EXPECT_EQ((Get<4, 5>(t5)), 5);

  // Mutable reference access via Get<I, N>.
  Get<3, 5>(t5) = 40;
  EXPECT_EQ((Get<3, 5>(t5)), 40);

  // Trailing element is itself a Pair: Get<1, 2> must not unwrap into it.
  const auto nested = MakeTuple(10, Pair{20, 30});
  static_assert(
      std::is_same_v<decltype(nested), const Pair<int, Pair<int, int>>>);
  EXPECT_EQ((Get<0, 2>(nested)), 10);
  const auto& tail = Get<1, 2>(nested);
  EXPECT_EQ(tail.v0, 20);
  EXPECT_EQ(tail.v1, 30);

  // Nested Pair inside a 5-tuple (matching APBall's Bound field at index 3).
  const auto ball_like =
      MakeTuple(true, 1u, int64_t{-2}, Pair{3ull, int64_t{-4}}, false);
  EXPECT_TRUE((Get<0, 5>(ball_like)));
  EXPECT_EQ((Get<1, 5>(ball_like)), 1u);
  EXPECT_EQ((Get<2, 5>(ball_like)), -2);
  EXPECT_EQ((Get<3, 5>(ball_like).v0), 3ull);
  EXPECT_EQ((Get<3, 5>(ball_like).v1), -4);
  EXPECT_FALSE((Get<4, 5>(ball_like)));
}

// Verifies HwyMakeTuple and HwyGet across all supported and generated Highway
// SIMD targets for 0-, 1-, 2-, 3-, and 5-tuples holding per-lane vectors.
TEST(TupleTest, HwyMakeTupleAndGet) {
  for (int64_t target : hwy::SupportedAndGeneratedTargets()) {
    SCOPED_TRACE(hwy::TargetName(target));
    hwy::SetSupportedTargetsForTest(target);
    HWY_DYNAMIC_DISPATCH(HwyMakeTupleAndGetImpl)();
  }
  hwy::SetSupportedTargetsForTest(0);
}

}  // namespace
}  // namespace jax::numerics_verified

#endif  // HWY_ONCE
