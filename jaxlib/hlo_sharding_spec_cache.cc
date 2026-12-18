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

#include <utility>

#include "absl/base/no_destructor.h"
#include "absl/functional/function_ref.h"
#include "absl/log/check.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/mutex.h"
#include "xla/hlo/ir/hlo_sharding.h"
#include "xla/python/ifrt/sharding_spec.h"
#include "xla/python/pjrt_ifrt/xla_sharding_spec.h"

namespace jax {
namespace {

constexpr int kHloShardingSpecCacheCapacity = 4096;

}  // namespace

namespace internal {

bool HloShardingReprEq::operator()(const xla::HloSharding& a,
                                   const xla::HloSharding& b) const {
  CHECK(!a.IsTuple() && !a.UseNamedShardingLeaf());
  CHECK(!b.IsTuple() && !b.UseNamedShardingLeaf());
  if (a.tile_assignment().iota().has_value() !=
      b.tile_assignment().iota().has_value()) {
    return false;
  }
  return a == b;
}

HloShardingSpecCache::HloShardingSpecCache(int capacity)
    : lru_list_(capacity), cache_(&lru_list_) {}

absl::StatusOr<xla::ifrt::ShardingSpecRef> HloShardingSpecCache::GetOrCreate(
    int num_devices, xla::HloSharding hlo_sharding) {
  // Bypass the lock and cache in `HloShardingSpec::CreateIfValid`'s exact
  // error-precedence order (`num_devices < 1`, `IsTuple()`,
  // `UseNamedShardingLeaf()`). Checking `IsTuple()` before
  // `UseNamedShardingLeaf()` also satisfies `UseNamedShardingLeaf()`'s
  // non-tuple precondition.
  if (num_devices < 1 || hlo_sharding.IsTuple() ||
      hlo_sharding.UseNamedShardingLeaf()) {
    return xla::ifrt::HloShardingSpec::CreateIfValid(num_devices,
                                                     std::move(hlo_sharding));
  }
  const std::pair<int, xla::HloSharding> key(num_devices,
                                             std::move(hlo_sharding));
  absl::MutexLock lock(mu_);
  return cache_.GetOrCreateIfAbsent(
      key,
      [](const std::pair<int, xla::HloSharding>& k)
          -> absl::StatusOr<xla::ifrt::ShardingSpecRef> {
        return xla::ifrt::HloShardingSpec::CreateIfValid(k.first, k.second);
      });
}

int HloShardingSpecCache::size() const {
  absl::MutexLock lock(mu_);
  return cache_.Size();
}

void HloShardingSpecCache::ForEach(
    absl::FunctionRef<void(const std::pair<int, xla::HloSharding>&,
                           const absl::StatusOr<xla::ifrt::ShardingSpecRef>&)>
        fn) const {
  absl::MutexLock lock(mu_);
  cache_.ForEach(fn);
}

}  // namespace internal

absl::StatusOr<xla::ifrt::ShardingSpecRef> GetOrCreateHloShardingSpec(
    int num_devices, xla::HloSharding hlo_sharding) {
  static absl::NoDestructor<internal::HloShardingSpecCache> cache(
      kHloShardingSpecCacheCapacity);
  return cache->GetOrCreate(num_devices, std::move(hlo_sharding));
}

}  // namespace jax
