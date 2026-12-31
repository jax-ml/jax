/* Copyright 2026 The JAX Authors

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

#include "jaxlib/hlo_sharding_spec_cache.h"

#include <cstdint>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/hash/hash_testing.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "xla/array.h"
#include "xla/hlo/ir/hlo_sharding.h"
#include "xla/hlo/ir/mesh_and_axis.h"
#include "xla/hlo/ir/named_sharding.h"
#include "xla/hlo/ir/tile_assignment.h"
#include "xla/python/ifrt/rtti.h"
#include "xla/python/ifrt/sharding_spec.h"
#include "xla/python/pjrt_ifrt/xla_sharding_spec.h"
#include "xla/xla_data.pb.h"

namespace jax {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::testing::HasSubstr;

// Wrapper binding `internal::HloShardingReprEq` and
// `internal::AbslHashHloShardingRepr` for
// `absl::VerifyTypeImplementsAbslHashCorrectly`.
struct HloShardingReprValue {
  xla::HloSharding sharding;

  bool operator==(const HloShardingReprValue& other) const {
    return internal::HloShardingReprEq{}(sharding, other.sharding);
  }

  template <typename H>
  friend H AbslHashValue(H h, const HloShardingReprValue& value) {
    return internal::AbslHashHloShardingRepr(std::move(h), value.sharding);
  }
};

// Wrapper binding `internal::HloShardingSpecCacheKeyEq` and
// `internal::HloShardingSpecCacheKeyHash` for
// `absl::VerifyTypeImplementsAbslHashCorrectly`.
struct HloShardingSpecCacheKeyValue {
  std::pair<int, xla::HloSharding> key;

  bool operator==(const HloShardingSpecCacheKeyValue& other) const {
    return internal::HloShardingSpecCacheKeyEq{}(key, other.key);
  }

  template <typename H>
  friend H AbslHashValue(H h, const HloShardingSpecCacheKeyValue& value) {
    return H::combine(std::move(h), value.key.first,
                      internal::HloShardingReprView{value.key.second});
  }
};

// Creates an `OpMetadata` carrying a non-empty `op_name` for metadata-ignoring
// equality and hash tests.
xla::OpMetadata MakeOpMetadata(const char* name) {
  xla::OpMetadata metadata;
  metadata.set_op_name(name);
  return metadata;
}

TEST(HloShardingReprTest, VerifyAbslHashCorrectlyAcrossAllNonTupleNonV3Modes) {
  const xla::OpMetadata meta_a = MakeOpMetadata("op_a");
  const xla::OpMetadata meta_b = MakeOpMetadata("op_b");

  // Basic leaf modes, including different OpMetadata (must compare/hash equal).
  const xla::HloSharding rep = xla::HloSharding::Replicate();
  const xla::HloSharding rep_meta = xla::HloSharding::Replicate({meta_a});
  const xla::HloSharding manual = xla::HloSharding::Manual();
  const xla::HloSharding unknown = xla::HloSharding::Unknown();
  const xla::HloSharding unreduced = xla::HloSharding::Unreduced();
  xla::HloSharding unreduced_max = xla::HloSharding::Unreduced();
  unreduced_max.set_reduction_op(xla::ReductionOp::kMax);

  // SingleDevice variants.
  const xla::HloSharding single_0 =
      xla::HloSharding::SingleDevice(/*device_id=*/0);
  const xla::HloSharding single_0_meta =
      xla::HloSharding::SingleDevice(/*device_id=*/0, {meta_b});
  const xla::HloSharding single_1 =
      xla::HloSharding::SingleDevice(/*device_id=*/1);
  const xla::HloSharding single_neg1 =
      xla::HloSharding::SingleDevice(/*device_id=*/-1);

  // V2 IotaTile variants: canonical, transposed, PartialTile, Subgroup,
  // ShardGroup, and non-default ReductionOp.
  const xla::HloSharding iota_2x2 = xla::HloSharding::IotaTile({2, 2});
  const xla::HloSharding iota_2x2_meta =
      xla::HloSharding::IotaTile({2, 2}, {meta_a});
  const xla::HloSharding iota_4x1 = xla::HloSharding::IotaTile({4, 1});
  const xla::HloSharding iota_2x2_transposed =
      xla::HloSharding::IotaTile(/*tile_assignment_dims=*/{2, 2},
                                 /*reshape_dims=*/{2, 2},
                                 /*transpose_perm=*/{1, 0});
  const xla::HloSharding iota_noncanonical_same =
      xla::HloSharding::IotaTile(/*tile_assignment_dims=*/{2, 2},
                                 /*reshape_dims=*/{1, 2, 1, 2},
                                 /*transpose_perm=*/{0, 1, 2, 3});
  const xla::HloSharding partial_tile =
      xla::HloSharding::PartialTile(xla::TileAssignment({2, 2}));
  const xla::HloSharding subgroup_manual = xla::HloSharding::Subgroup(
      xla::TileAssignment({2, 2}), {xla::OpSharding::MANUAL});
  const xla::HloSharding subgroup_unreduced = xla::HloSharding::Subgroup(
      xla::TileAssignment({2, 2}), {xla::OpSharding::UNREDUCED});
  xla::HloSharding subgroup_unreduced_min = subgroup_unreduced;
  subgroup_unreduced_min.set_reduction_op(xla::ReductionOp::kMin);
  xla::HloSharding iota_shard_as_0 = iota_2x2;
  iota_shard_as_0.SetShardGroup(
      xla::HloSharding::ShardAs(/*shard_group_id=*/0));

  // V1 explicit-array Tile variants, including dense arrays equal to V2
  // `IotaTile`/`Subgroup` (must stay distinct from V2 without materializing
  // V2), plus V1 Subgroup, ShardGroup, and non-default ReductionOp variants.
  const xla::HloSharding v1_same_as_iota =
      xla::HloSharding::Tile(xla::Array<int64_t>({2, 2}, {0, 1, 2, 3}));
  const xla::HloSharding v1_same_as_iota_meta = xla::HloSharding::Tile(
      xla::Array<int64_t>({2, 2}, {0, 1, 2, 3}), {meta_b});
  const xla::HloSharding v1_permuted =
      xla::HloSharding::Tile(xla::Array<int64_t>({2, 2}, {0, 2, 1, 3}));
  const xla::HloSharding v1_partial_tile =
      xla::HloSharding::PartialTile(xla::Array<int64_t>({2, 2}, {0, 2, 1, 3}));
  const xla::HloSharding v1_subgroup_same_as_iota = xla::HloSharding::Subgroup(
      xla::Array<int64_t>({2, 2}, {0, 1, 2, 3}), {xla::OpSharding::MANUAL});
  const xla::HloSharding v1_subgroup_manual = xla::HloSharding::Subgroup(
      xla::Array<int64_t>({2, 2}, {0, 2, 1, 3}), {xla::OpSharding::MANUAL});
  const xla::HloSharding v1_subgroup_unreduced = xla::HloSharding::Subgroup(
      xla::Array<int64_t>({2, 2}, {0, 2, 1, 3}), {xla::OpSharding::UNREDUCED});
  xla::HloSharding v1_subgroup_unreduced_min = v1_subgroup_unreduced;
  v1_subgroup_unreduced_min.set_reduction_op(xla::ReductionOp::kMin);
  xla::HloSharding v1_shard_as_0 = v1_permuted;
  v1_shard_as_0.SetShardGroup(xla::HloSharding::ShardAs(/*shard_group_id=*/0));
  xla::HloSharding v1_shard_like_0 = v1_permuted;
  v1_shard_like_0.SetShardGroup(
      xla::HloSharding::ShardLike(/*shard_group_id=*/0));
  xla::HloSharding v1_max = v1_permuted;
  v1_max.set_reduction_op(xla::ReductionOp::kMax);

  // ShardGroup variants on Replicate (including shard_group_id == -1).
  xla::HloSharding rep_shard_as_0 = xla::HloSharding::Replicate();
  rep_shard_as_0.SetShardGroup(xla::HloSharding::ShardAs(/*shard_group_id=*/0));
  xla::HloSharding rep_shard_as_1 = xla::HloSharding::Replicate();
  rep_shard_as_1.SetShardGroup(xla::HloSharding::ShardAs(/*shard_group_id=*/1));
  xla::HloSharding rep_shard_like_0 = xla::HloSharding::Replicate();
  rep_shard_like_0.SetShardGroup(
      xla::HloSharding::ShardLike(/*shard_group_id=*/0));
  xla::HloSharding rep_shard_as_neg1 = xla::HloSharding::Replicate();
  rep_shard_as_neg1.SetShardGroup(
      xla::HloSharding::ShardAs(/*shard_group_id=*/-1));

  // Verify V2/V1 pairs that are equal under `HloSharding::operator==` stay
  // distinct under representation-level equality, while metadata and canonical
  // iota equivalence classes agree.
  EXPECT_EQ(iota_2x2, v1_same_as_iota);
  EXPECT_FALSE(internal::HloShardingReprEq{}(iota_2x2, v1_same_as_iota));
  EXPECT_EQ(subgroup_manual, v1_subgroup_same_as_iota);
  EXPECT_FALSE(
      internal::HloShardingReprEq{}(subgroup_manual, v1_subgroup_same_as_iota));
  EXPECT_TRUE(internal::HloShardingReprEq{}(iota_2x2, iota_noncanonical_same));
  EXPECT_TRUE(internal::HloShardingReprEq{}(rep, rep_meta));
  EXPECT_TRUE(
      internal::HloShardingReprEq{}(v1_same_as_iota, v1_same_as_iota_meta));
  EXPECT_FALSE(internal::HloShardingReprEq{}(v1_subgroup_unreduced,
                                             v1_subgroup_unreduced_min));
  EXPECT_FALSE(internal::HloShardingReprEq{}(v1_permuted, v1_shard_as_0));
  EXPECT_FALSE(internal::HloShardingReprEq{}(v1_shard_as_0, v1_shard_like_0));
  EXPECT_FALSE(internal::HloShardingReprEq{}(v1_permuted, v1_max));

  EXPECT_TRUE(absl::VerifyTypeImplementsAbslHashCorrectly({
      HloShardingReprValue{rep},
      HloShardingReprValue{rep_meta},
      HloShardingReprValue{manual},
      HloShardingReprValue{unknown},
      HloShardingReprValue{unreduced},
      HloShardingReprValue{unreduced_max},
      HloShardingReprValue{single_0},
      HloShardingReprValue{single_0_meta},
      HloShardingReprValue{single_1},
      HloShardingReprValue{single_neg1},
      HloShardingReprValue{iota_2x2},
      HloShardingReprValue{iota_2x2_meta},
      HloShardingReprValue{iota_4x1},
      HloShardingReprValue{iota_2x2_transposed},
      HloShardingReprValue{iota_noncanonical_same},
      HloShardingReprValue{partial_tile},
      HloShardingReprValue{subgroup_manual},
      HloShardingReprValue{subgroup_unreduced},
      HloShardingReprValue{subgroup_unreduced_min},
      HloShardingReprValue{iota_shard_as_0},
      HloShardingReprValue{v1_same_as_iota},
      HloShardingReprValue{v1_same_as_iota_meta},
      HloShardingReprValue{v1_permuted},
      HloShardingReprValue{v1_partial_tile},
      HloShardingReprValue{v1_subgroup_same_as_iota},
      HloShardingReprValue{v1_subgroup_manual},
      HloShardingReprValue{v1_subgroup_unreduced},
      HloShardingReprValue{v1_subgroup_unreduced_min},
      HloShardingReprValue{v1_shard_as_0},
      HloShardingReprValue{v1_shard_like_0},
      HloShardingReprValue{v1_max},
      HloShardingReprValue{rep_shard_as_0},
      HloShardingReprValue{rep_shard_as_1},
      HloShardingReprValue{rep_shard_like_0},
      HloShardingReprValue{rep_shard_as_neg1},
  }));

  EXPECT_TRUE(absl::VerifyTypeImplementsAbslHashCorrectly({
      HloShardingSpecCacheKeyValue{{4, rep}},
      HloShardingSpecCacheKeyValue{{8, rep}},
      HloShardingSpecCacheKeyValue{{4, iota_2x2}},
      HloShardingSpecCacheKeyValue{{4, v1_same_as_iota}},
      HloShardingSpecCacheKeyValue{{4, v1_subgroup_unreduced_min}},
  }));
}

TEST(HloShardingSpecCacheTest, LargeV2AndV3ShardingsNeverMaterialize) {
  // 16 * 16 * 36 * 30 = 276,480 devices across 4 dimensions.
  const xla::HloSharding large_iota =
      xla::HloSharding::IotaTile(/*tile_assignment_dims=*/{120, 2304},
                                 /*reshape_dims=*/{30, 4, 16, 16, 9},
                                 /*transpose_perm=*/{0, 2, 1, 3, 4});
  const xla::HloSharding large_iota_copy = large_iota;
  const xla::HloSharding large_iota_other =
      xla::HloSharding::IotaTile(/*tile_assignment_dims=*/{120, 2304},
                                 /*reshape_dims=*/{30, 4, 16, 16, 9},
                                 /*transpose_perm=*/{0, 1, 2, 3, 4});
  const xla::HloSharding v1_small =
      xla::HloSharding::Tile(xla::Array<int64_t>({2, 2}, {0, 1, 2, 3}));

  ASSERT_EQ(large_iota.tile_assignment().array_ptr(), nullptr);
  ASSERT_EQ(large_iota_copy.tile_assignment().array_ptr(), nullptr);
  ASSERT_EQ(large_iota_other.tile_assignment().array_ptr(), nullptr);

  // Direct hashing and equality checks must not materialize.
  EXPECT_EQ(internal::HloShardingReprHash{}(large_iota),
            internal::HloShardingReprHash{}(large_iota_copy));
  EXPECT_TRUE(internal::HloShardingReprEq{}(large_iota, large_iota_copy));
  EXPECT_FALSE(internal::HloShardingReprEq{}(large_iota, large_iota_other));
  EXPECT_FALSE(internal::HloShardingReprEq{}(large_iota, v1_small));
  EXPECT_EQ(large_iota.tile_assignment().array_ptr(), nullptr);
  EXPECT_EQ(large_iota_copy.tile_assignment().array_ptr(), nullptr);
  EXPECT_EQ(large_iota_other.tile_assignment().array_ptr(), nullptr);

  // V2 vs. V1 with identical dense array must stay distinct without
  // materializing the V2 `TileAssignment`.
  const xla::HloSharding small_iota = xla::HloSharding::IotaTile({2, 2});
  const xla::HloSharding small_v1_same =
      xla::HloSharding::Tile(xla::Array<int64_t>({2, 2}, {0, 1, 2, 3}));
  ASSERT_EQ(small_iota.tile_assignment().array_ptr(), nullptr);
  EXPECT_FALSE(internal::HloShardingReprEq{}(small_iota, small_v1_same));
  EXPECT_EQ(
      internal::HloShardingReprHash{}(small_iota),
      internal::HloShardingReprHash{}(xla::HloSharding::IotaTile({2, 2})));
  EXPECT_EQ(small_iota.tile_assignment().array_ptr(), nullptr);

  // Cache miss and cache hit through `internal::HloShardingSpecCache` must not
  // materialize the lookup key, stored cache key, or stored `HloShardingSpec`.
  constexpr int kNumDevices = 276480;
  internal::HloShardingSpecCache cache(/*capacity=*/16);

  absl::StatusOr<xla::ifrt::ShardingSpecRef> first =
      cache.GetOrCreate(kNumDevices, large_iota);
  ASSERT_THAT(first, IsOk());
  EXPECT_EQ(cache.size(), 1);
  absl::StatusOr<xla::ifrt::ShardingSpecRef> second =
      cache.GetOrCreate(kNumDevices, large_iota_copy);
  ASSERT_THAT(second, IsOk());
  EXPECT_EQ(cache.size(), 1);
  EXPECT_EQ(first->get(), second->get());

  EXPECT_EQ(large_iota.tile_assignment().array_ptr(), nullptr);
  EXPECT_EQ(large_iota_copy.tile_assignment().array_ptr(), nullptr);

  const xla::ifrt::HloShardingSpec* spec =
      xla::ifrt::dyn_cast<xla::ifrt::HloShardingSpec>(first->get());
  ASSERT_NE(spec, nullptr);
  EXPECT_EQ(spec->xla_hlo_sharding().tile_assignment().array_ptr(), nullptr);

  // Inserting both V2 and V1 with identical dense arrays into `cache` keeps
  // the V2 entry unmaterialized.
  ASSERT_THAT(cache.GetOrCreate(/*num_devices=*/4, small_iota), IsOk());
  ASSERT_THAT(cache.GetOrCreate(/*num_devices=*/4, small_v1_same), IsOk());
  EXPECT_EQ(cache.size(), 3);
  EXPECT_EQ(small_iota.tile_assignment().array_ptr(), nullptr);

  int visited = 0;
  int iota_visited = 0;
  cache.ForEach([&visited, &iota_visited](
                    const std::pair<int, xla::HloSharding>& key,
                    const absl::StatusOr<xla::ifrt::ShardingSpecRef>& value) {
    ++visited;
    if (key.second.tile_assignment().iota().has_value()) {
      ++iota_visited;
      EXPECT_EQ(key.second.tile_assignment().array_ptr(), nullptr);
    }
    ASSERT_THAT(value, IsOk());
  });
  EXPECT_EQ(visited, 3);
  EXPECT_EQ(iota_visited, 2);

  // Process-global `GetOrCreateHloShardingSpec` must also avoid materializing
  // the input `HloSharding` and the cached `HloShardingSpec`.
  absl::StatusOr<xla::ifrt::ShardingSpecRef> global_first =
      GetOrCreateHloShardingSpec(kNumDevices, large_iota);
  ASSERT_THAT(global_first, IsOk());
  absl::StatusOr<xla::ifrt::ShardingSpecRef> global_second =
      GetOrCreateHloShardingSpec(kNumDevices, large_iota_copy);
  ASSERT_THAT(global_second, IsOk());
  EXPECT_EQ(global_first->get(), global_second->get());
  EXPECT_EQ(large_iota.tile_assignment().array_ptr(), nullptr);
  EXPECT_EQ(large_iota_copy.tile_assignment().array_ptr(), nullptr);
  const xla::ifrt::HloShardingSpec* global_spec =
      xla::ifrt::dyn_cast<xla::ifrt::HloShardingSpec>(global_first->get());
  ASSERT_NE(global_spec, nullptr);
  EXPECT_EQ(global_spec->xla_hlo_sharding().tile_assignment().array_ptr(),
            nullptr);

  // Repeated lookups on a large V3 `NamedSharding` must remain
  // zero-materialization on the iota mesh and must bypass the LRU cache.
  const xla::Mesh large_v3_mesh(/*axes_sizes=*/{30, 9216},
                                /*axes_names=*/{"slice", "local"});
  const xla::HloSharding large_v3(xla::NamedSharding(
      large_v3_mesh, {xla::NamedSharding::DimensionSharding(
                         {xla::AxisRef(0)}, /*is_closed=*/true)}));
  ASSERT_EQ(large_v3.named_sharding().mesh().device_assignment().array_ptr(),
            nullptr);
  const int size_before_v3 = cache.size();
  EXPECT_THAT(cache.GetOrCreate(kNumDevices, large_v3),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("does not support XLA HloShardingV3")));
  EXPECT_EQ(large_v3.named_sharding().mesh().device_assignment().array_ptr(),
            nullptr);
  EXPECT_EQ(cache.size(), size_before_v3);

  EXPECT_THAT(cache.GetOrCreate(kNumDevices, large_v3),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("does not support XLA HloShardingV3")));
  EXPECT_EQ(large_v3.named_sharding().mesh().device_assignment().array_ptr(),
            nullptr);
  EXPECT_EQ(cache.size(), size_before_v3);
}

TEST(HloShardingSpecCacheTest,
     PreLockBypassPreservesErrorPrecedenceAndSkipsCache) {
  internal::HloShardingSpecCache cache(/*capacity=*/32);

  const xla::HloSharding rep = xla::HloSharding::Replicate();
  const xla::HloSharding tuple_sharding =
      xla::HloSharding::FlatTuple({rep, rep});
  const xla::HloSharding v3_rep = xla::HloSharding::ToV3Sharding(rep);
  const xla::HloSharding v3_tuple =
      xla::HloSharding::FlatTuple({v3_rep, v3_rep});
  const xla::HloSharding v3_iota =
      xla::HloSharding::ToV3Sharding(xla::HloSharding::IotaTile({2, 2}));

  // `num_devices < 1` takes precedence over valid, tuple, and V3 shardings.
  EXPECT_THAT(cache.GetOrCreate(/*num_devices=*/0, rep),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("requires at least 1 shard")));
  EXPECT_THAT(cache.GetOrCreate(/*num_devices=*/-1, rep),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("requires at least 1 shard")));
  EXPECT_THAT(cache.GetOrCreate(/*num_devices=*/0, tuple_sharding),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("requires at least 1 shard")));
  EXPECT_THAT(cache.GetOrCreate(/*num_devices=*/0, v3_rep),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("requires at least 1 shard")));
  EXPECT_EQ(cache.size(), 0);

  // `IsTuple()` takes precedence over `UseNamedShardingLeaf()` (including on a
  // tuple of V3 leaves, which would violate `UseNamedShardingLeaf()`'s
  // non-tuple precondition if checked out of order).
  EXPECT_THAT(cache.GetOrCreate(/*num_devices=*/2, tuple_sharding),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("does not support tuple sharding")));
  EXPECT_THAT(cache.GetOrCreate(/*num_devices=*/2, tuple_sharding),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("does not support tuple sharding")));
  EXPECT_THAT(cache.GetOrCreate(/*num_devices=*/2, v3_tuple),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("does not support tuple sharding")));
  EXPECT_EQ(cache.size(), 0);

  // `UseNamedShardingLeaf()` bypasses the cache on first and repeat calls.
  EXPECT_THAT(cache.GetOrCreate(/*num_devices=*/4, v3_rep),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("does not support XLA HloShardingV3")));
  EXPECT_THAT(cache.GetOrCreate(/*num_devices=*/4, v3_rep),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("does not support XLA HloShardingV3")));
  EXPECT_THAT(cache.GetOrCreate(/*num_devices=*/4, v3_iota),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("does not support XLA HloShardingV3")));
  EXPECT_EQ(cache.size(), 0);
}

TEST(HloShardingSpecCacheTest, NegativeCachingAndBidirectionalV2V3Isolation) {
  internal::HloShardingSpecCache cache(/*capacity=*/32);

  // Non-bypass invalid inputs are negative-cached in the LRU cache.
  const xla::HloSharding iota_2x2 = xla::HloSharding::IotaTile({2, 2});
  EXPECT_THAT(cache.GetOrCreate(/*num_devices=*/3, iota_2x2),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_EQ(cache.size(), 1);
  EXPECT_THAT(cache.GetOrCreate(/*num_devices=*/3, iota_2x2),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_EQ(cache.size(), 1);

  // Invalid V1 device ID out of range [0, num_devices).
  const xla::HloSharding invalid_v1 =
      xla::HloSharding::Tile(xla::Array<int64_t>({2}, {0, 2}));
  EXPECT_THAT(cache.GetOrCreate(/*num_devices=*/2, invalid_v1),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("device 2 must be in [0, 2)")));
  EXPECT_EQ(cache.size(), 2);
  EXPECT_THAT(cache.GetOrCreate(/*num_devices=*/2, invalid_v1),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_EQ(cache.size(), 2);

  // Unknown, ShardGroup, and negative SingleDevice are negative-cached.
  EXPECT_THAT(cache.GetOrCreate(/*num_devices=*/2, xla::HloSharding::Unknown()),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_EQ(cache.size(), 3);
  EXPECT_THAT(cache.GetOrCreate(/*num_devices=*/2, xla::HloSharding::Unknown()),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_EQ(cache.size(), 3);

  xla::HloSharding shard_group_rep = xla::HloSharding::Replicate();
  shard_group_rep.SetShardGroup(
      xla::HloSharding::ShardAs(/*shard_group_id=*/0));
  EXPECT_THAT(cache.GetOrCreate(/*num_devices=*/2, shard_group_rep),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_EQ(cache.size(), 4);
  EXPECT_THAT(cache.GetOrCreate(/*num_devices=*/2, shard_group_rep),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_EQ(cache.size(), 4);

  EXPECT_THAT(
      cache.GetOrCreate(/*num_devices=*/2,
                        xla::HloSharding::SingleDevice(/*device_id=*/-1)),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_EQ(cache.size(), 5);
  EXPECT_THAT(
      cache.GetOrCreate(/*num_devices=*/2,
                        xla::HloSharding::SingleDevice(/*device_id=*/-1)),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_EQ(cache.size(), 5);

  // V3-first -> V2-second: rejected V3 Replicate must not poison a subsequent
  // valid V2 Replicate sharding that compares equal under
  // `HloSharding::operator==`.
  const xla::HloSharding v2_rep = xla::HloSharding::Replicate();
  const xla::HloSharding v3_rep = xla::HloSharding::ToV3Sharding(v2_rep);
  ASSERT_EQ(v3_rep, v2_rep);
  EXPECT_THAT(cache.GetOrCreate(/*num_devices=*/4, v3_rep),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("does not support XLA HloShardingV3")));
  EXPECT_EQ(cache.size(), 5);

  absl::StatusOr<xla::ifrt::ShardingSpecRef> v2_rep_spec =
      cache.GetOrCreate(/*num_devices=*/4, v2_rep);
  ASSERT_THAT(v2_rep_spec, IsOk());
  EXPECT_EQ(cache.size(), 6);
  absl::StatusOr<xla::ifrt::ShardingSpecRef> v2_rep_spec_hit =
      cache.GetOrCreate(/*num_devices=*/4, v2_rep);
  ASSERT_THAT(v2_rep_spec_hit, IsOk());
  EXPECT_EQ(cache.size(), 6);
  EXPECT_EQ(v2_rep_spec->get(), v2_rep_spec_hit->get());

  // V3-first -> V2-second for tiled IotaTile.
  const xla::HloSharding v3_iota_2x2 = xla::HloSharding::ToV3Sharding(iota_2x2);
  ASSERT_EQ(v3_iota_2x2, iota_2x2);
  EXPECT_THAT(cache.GetOrCreate(/*num_devices=*/4, v3_iota_2x2),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("does not support XLA HloShardingV3")));
  EXPECT_EQ(cache.size(), 6);

  absl::StatusOr<xla::ifrt::ShardingSpecRef> v2_iota_spec =
      cache.GetOrCreate(/*num_devices=*/4, iota_2x2);
  ASSERT_THAT(v2_iota_spec, IsOk());
  EXPECT_EQ(cache.size(), 7);

  // V1 Tile with identical dense array remains distinct from V2 IotaTile.
  const xla::HloSharding v1_2x2 =
      xla::HloSharding::Tile(xla::Array<int64_t>({2, 2}, {0, 1, 2, 3}));
  ASSERT_EQ(v1_2x2, iota_2x2);
  absl::StatusOr<xla::ifrt::ShardingSpecRef> v1_spec =
      cache.GetOrCreate(/*num_devices=*/4, v1_2x2);
  ASSERT_THAT(v1_spec, IsOk());
  EXPECT_EQ(cache.size(), 8);
  EXPECT_NE(v1_spec->get(), v2_iota_spec->get());

  // V3-first -> V1-second for non-iota V1 mesh.
  const xla::HloSharding v1_permuted =
      xla::HloSharding::Tile(xla::Array<int64_t>({2, 2}, {0, 2, 1, 3}));
  const xla::HloSharding v3_permuted =
      xla::HloSharding::ToV3Sharding(v1_permuted);
  ASSERT_EQ(v3_permuted, v1_permuted);
  EXPECT_THAT(cache.GetOrCreate(/*num_devices=*/4, v3_permuted),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("does not support XLA HloShardingV3")));
  EXPECT_EQ(cache.size(), 8);
  absl::StatusOr<xla::ifrt::ShardingSpecRef> v1_permuted_spec =
      cache.GetOrCreate(/*num_devices=*/4, v1_permuted);
  ASSERT_THAT(v1_permuted_spec, IsOk());
  EXPECT_EQ(cache.size(), 9);

  // Reverse-order V2-first -> V3-second isolation: a cached valid V2 entry must
  // never cause an equivalent V3 `NamedSharding` lookup to return `Ok`.
  internal::HloShardingSpecCache reverse_cache(/*capacity=*/16);

  absl::StatusOr<xla::ifrt::ShardingSpecRef> rev_rep_first =
      reverse_cache.GetOrCreate(/*num_devices=*/4, v2_rep);
  ASSERT_THAT(rev_rep_first, IsOk());
  EXPECT_EQ(reverse_cache.size(), 1);
  EXPECT_THAT(reverse_cache.GetOrCreate(/*num_devices=*/4, v3_rep),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("does not support XLA HloShardingV3")));
  EXPECT_EQ(reverse_cache.size(), 1);
  absl::StatusOr<xla::ifrt::ShardingSpecRef> rev_rep_hit =
      reverse_cache.GetOrCreate(/*num_devices=*/4, v2_rep);
  ASSERT_THAT(rev_rep_hit, IsOk());
  EXPECT_EQ(rev_rep_first->get(), rev_rep_hit->get());

  absl::StatusOr<xla::ifrt::ShardingSpecRef> rev_iota_first =
      reverse_cache.GetOrCreate(/*num_devices=*/4, iota_2x2);
  ASSERT_THAT(rev_iota_first, IsOk());
  EXPECT_EQ(reverse_cache.size(), 2);
  EXPECT_THAT(reverse_cache.GetOrCreate(/*num_devices=*/4, v3_iota_2x2),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("does not support XLA HloShardingV3")));
  EXPECT_EQ(reverse_cache.size(), 2);
  absl::StatusOr<xla::ifrt::ShardingSpecRef> rev_iota_hit =
      reverse_cache.GetOrCreate(/*num_devices=*/4, iota_2x2);
  ASSERT_THAT(rev_iota_hit, IsOk());
  EXPECT_EQ(rev_iota_first->get(), rev_iota_hit->get());

  // Reverse-order V1-first -> V3-second isolation for non-iota V1 Tile.
  absl::StatusOr<xla::ifrt::ShardingSpecRef> rev_v1_first =
      reverse_cache.GetOrCreate(/*num_devices=*/4, v1_permuted);
  ASSERT_THAT(rev_v1_first, IsOk());
  EXPECT_EQ(reverse_cache.size(), 3);
  EXPECT_THAT(reverse_cache.GetOrCreate(/*num_devices=*/4, v3_permuted),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("does not support XLA HloShardingV3")));
  EXPECT_EQ(reverse_cache.size(), 3);

  // Confirm negative-cached entry is served from the LRU cache: refreshing
  // recency on a cached error keeps it live across eviction of an older entry.
  internal::HloShardingSpecCache small_cache(/*capacity=*/2);
  EXPECT_THAT(small_cache.GetOrCreate(/*num_devices=*/3, iota_2x2),
              StatusIs(absl::StatusCode::kInvalidArgument));
  ASSERT_THAT(small_cache.GetOrCreate(/*num_devices=*/4, v2_rep), IsOk());
  EXPECT_EQ(small_cache.size(), 2);
  // Touch the negative-cached entry so `v2_rep` becomes LRU, then insert
  // `iota_2x2` to evict `v2_rep`.
  EXPECT_THAT(small_cache.GetOrCreate(/*num_devices=*/3, iota_2x2),
              StatusIs(absl::StatusCode::kInvalidArgument));
  ASSERT_THAT(small_cache.GetOrCreate(/*num_devices=*/4, iota_2x2), IsOk());
  EXPECT_EQ(small_cache.size(), 2);
  int cached_errors = 0;
  int cached_valid = 0;
  small_cache.ForEach(
      [&cached_errors, &cached_valid](
          const std::pair<int, xla::HloSharding>& key,
          const absl::StatusOr<xla::ifrt::ShardingSpecRef>& value) {
        if (value.ok()) {
          ++cached_valid;
          EXPECT_EQ(key.first, 4);
        } else {
          ++cached_errors;
          EXPECT_EQ(key.first, 3);
        }
      });
  EXPECT_EQ(cached_errors, 1);
  EXPECT_EQ(cached_valid, 1);
}

TEST(HloShardingSpecCacheTest, ProcessGlobalCacheReturnsErrorsAndValidSpecs) {
  const xla::HloSharding v2_rep = xla::HloSharding::Replicate();
  const xla::HloSharding v3_rep = xla::HloSharding::ToV3Sharding(v2_rep);
  const xla::HloSharding v2_iota = xla::HloSharding::IotaTile({2, 2});
  const xla::HloSharding v3_iota = xla::HloSharding::ToV3Sharding(v2_iota);

  EXPECT_THAT(GetOrCreateHloShardingSpec(/*num_devices=*/4, v3_rep),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("does not support XLA HloShardingV3")));

  absl::StatusOr<xla::ifrt::ShardingSpecRef> first =
      GetOrCreateHloShardingSpec(/*num_devices=*/4, v2_rep);
  ASSERT_THAT(first, IsOk());
  absl::StatusOr<xla::ifrt::ShardingSpecRef> second =
      GetOrCreateHloShardingSpec(/*num_devices=*/4, v2_rep);
  ASSERT_THAT(second, IsOk());
  EXPECT_EQ(first->get(), second->get());

  // Reverse order on process-global cache: V3 remains rejected after valid V2
  // entries are cached.
  EXPECT_THAT(GetOrCreateHloShardingSpec(/*num_devices=*/4, v3_rep),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("does not support XLA HloShardingV3")));

  absl::StatusOr<xla::ifrt::ShardingSpecRef> iota_first =
      GetOrCreateHloShardingSpec(/*num_devices=*/4, v2_iota);
  ASSERT_THAT(iota_first, IsOk());
  EXPECT_THAT(GetOrCreateHloShardingSpec(/*num_devices=*/4, v3_iota),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("does not support XLA HloShardingV3")));

  EXPECT_THAT(GetOrCreateHloShardingSpec(/*num_devices=*/0, v2_rep),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("requires at least 1 shard")));
  EXPECT_THAT(
      GetOrCreateHloShardingSpec(
          /*num_devices=*/2, xla::HloSharding::FlatTuple({v2_rep, v2_rep})),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("does not support tuple sharding")));
  EXPECT_THAT(GetOrCreateHloShardingSpec(/*num_devices=*/3, v2_iota),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

}  // namespace
}  // namespace jax
