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

#ifndef JAXLIB_HLO_SHARDING_SPEC_CACHE_H_
#define JAXLIB_HLO_SHARDING_SPEC_CACHE_H_

#include <cstddef>
#include <optional>
#include <utility>
#include <vector>

#include "absl/base/thread_annotations.h"
#include "absl/functional/function_ref.h"
#include "absl/hash/hash.h"
#include "absl/log/check.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/mutex.h"
#include "xla/array.h"
#include "xla/hlo/ir/hlo_sharding.h"
#include "xla/hlo/ir/tile_assignment.h"
#include "xla/pjrt/lru_cache.h"
#include "xla/python/ifrt/sharding_spec.h"
#include "xla/xla_data.pb.h"

namespace jax {

namespace internal {

// Combines the representation-level hash state of a non-tuple, non-V3
// `sharding` into `h`. Ignores `OpMetadata` to match
// `xla::HloSharding::operator==`, keeps V2 iota and V1 explicit-array
// representations distinct, and never calls `TileAssignment::ToArray()`.
template <typename H>
H AbslHashHloShardingRepr(H h, const xla::HloSharding& sharding) {
  CHECK(!sharding.IsTuple() && !sharding.UseNamedShardingLeaf());
  const xla::HloSharding::ShardGroup& shard_group = sharding.GetShardGroup();
  h = H::combine(std::move(h), sharding.IsReplicated(),
                 sharding.IsSingleDevice(), sharding.IsManual(),
                 sharding.IsUnknown(), sharding.IsUnreduced(),
                 sharding.ReplicateOnLastTileDim(), sharding.subgroup_types(),
                 shard_group.shard_group_id, shard_group.shard_as,
                 shard_group.shard_like, sharding.reduction_op());
  if (const std::optional<xla::IotaTileAssignment>& iota =
          sharding.tile_assignment().iota();
      iota.has_value()) {
    return H::combine(std::move(h), /*is_iota=*/true, iota->dims(),
                      iota->reshape_dims(), iota->transpose_perm());
  }
  return H::combine(std::move(h), /*is_iota=*/false,
                    sharding.tile_assignment().array());
}

// Helper view for hashing non-tuple, non-V3 `xla::HloSharding` by
// representation via `absl::Hash`.
struct HloShardingReprView {
  const xla::HloSharding& sharding;

  template <typename H>
  friend H AbslHashValue(H h, const HloShardingReprView& view) {
    return AbslHashHloShardingRepr(std::move(h), view.sharding);
  }
};

// Representation-level hasher for non-tuple, non-V3 `xla::HloSharding`.
struct HloShardingReprHash {
  size_t operator()(const xla::HloSharding& sharding) const {
    return absl::HashOf(HloShardingReprView{sharding});
  }
};

// Representation-level equality comparator for non-tuple, non-V3
// `xla::HloSharding`.
struct HloShardingReprEq {
  bool operator()(const xla::HloSharding& a, const xla::HloSharding& b) const;
};

// Representation-level hasher for `(num_devices, hlo_sharding)` LRU cache keys.
struct HloShardingSpecCacheKeyHash {
  size_t operator()(const std::pair<int, xla::HloSharding>& key) const {
    return absl::HashOf(key.first, HloShardingReprView{key.second});
  }
};

// Representation-level equality comparator for `(num_devices, hlo_sharding)`
// LRU cache keys.
struct HloShardingSpecCacheKeyEq {
  bool operator()(const std::pair<int, xla::HloSharding>& a,
                  const std::pair<int, xla::HloSharding>& b) const {
    return a.first == b.first && HloShardingReprEq{}(a.second, b.second);
  }
};

using HloShardingSpecLRUCache =
    xla::LRUCache<std::pair<int, xla::HloSharding>,
                  absl::StatusOr<xla::ifrt::ShardingSpecRef>,
                  HloShardingSpecCacheKeyHash, HloShardingSpecCacheKeyEq>;

// Thread-safe LRU cache of `xla::ifrt::ShardingSpecRef` keyed by
// `(num_devices, xla::HloSharding)` representation. Bypasses the lock and cache
// for non-positive `num_devices`, tuple shardings, and V3 `NamedSharding`s by
// delegating directly to `xla::ifrt::HloShardingSpec::CreateIfValid`.
class HloShardingSpecCache {
 public:
  explicit HloShardingSpecCache(int capacity);

  HloShardingSpecCache(const HloShardingSpecCache&) = delete;
  HloShardingSpecCache& operator=(const HloShardingSpecCache&) = delete;

  // Looks up or creates the `xla::ifrt::ShardingSpecRef` for
  // `(num_devices, hlo_sharding)`.
  absl::StatusOr<xla::ifrt::ShardingSpecRef> GetOrCreate(
      int num_devices, xla::HloSharding hlo_sharding);

  // Returns the number of entries currently stored in the LRU cache.
  int size() const;

  // Invokes `fn` on every entry currently stored in the LRU cache.
  void ForEach(
      absl::FunctionRef<void(const std::pair<int, xla::HloSharding>&,
                             const absl::StatusOr<xla::ifrt::ShardingSpecRef>&)>
          fn) const;

 private:
  mutable absl::Mutex mu_;
  HloShardingSpecLRUCache::LRUList lru_list_ ABSL_GUARDED_BY(mu_);
  HloShardingSpecLRUCache cache_ ABSL_GUARDED_BY(mu_);
};

}  // namespace internal

// Looks up or creates the `xla::ifrt::ShardingSpecRef` for
// `(num_devices, hlo_sharding)` in the process-global LRU cache using
// `xla::ifrt::HloShardingSpec::CreateIfValid`. Non-positive `num_devices`,
// tuple shardings, and V3 `NamedSharding`s bypass the cache and delegate
// directly to `CreateIfValid`; other invalid inputs are negative-cached.
absl::StatusOr<xla::ifrt::ShardingSpecRef> GetOrCreateHloShardingSpec(
    int num_devices, xla::HloSharding hlo_sharding);

}  // namespace jax

#endif  // JAXLIB_HLO_SHARDING_SPEC_CACHE_H_
