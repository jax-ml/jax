/* Copyright 2022 The JAX Authors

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

#include "jaxlib/sharding.h"

#include <Python.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include "absl/container/inlined_vector.h"
#include "absl/hash/hash.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/types/span.h"
#include "nanobind/nanobind.h"
#include "nanobind/stl/optional.h"  // IWYU pragma: keep
#include "nanobind/stl/pair.h"  // IWYU pragma: keep
#include "nanobind/stl/string.h"  // IWYU pragma: keep
#include "nanobind/stl/string_view.h"  // IWYU pragma: keep
#include "jaxlib/hash_util.h"
#include "jaxlib/nb_class_ptr.h"
#include "jaxlib/py_client.h"
#include "jaxlib/py_device.h"  // IWYU pragma: keep
#include "jaxlib/py_device_list.h"
#include "xla/hlo/ir/hlo_sharding.h"
#include "xla/pjrt/status_casters.h"
#include "xla/python/ifrt/device_list.h"
#include "xla/python/safe_static_init.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/xla_data.pb.h"

namespace jax {

namespace nb = nanobind;

// Gets `PyDeviceList` from a JAX Sharding.
absl::StatusOr<nb_class_ptr<PyDeviceList>> GetPyDeviceList(
    nb::handle sharding) {
  if (sharding.type().is(NamedSharding::type())) {
    ABSL_ASSIGN_OR_RETURN(
        auto ns_device_list,
        nb::cast<const NamedSharding*>(sharding)->internal_device_list());
    return ns_device_list;
  } else if (sharding.type().is(SingleDeviceSharding::type())) {
    return nb::cast<const SingleDeviceSharding*>(sharding)
        ->internal_device_list();
  } else if (sharding.type().is(GSPMDSharding::type())) {
    return nb::cast<const GSPMDSharding*>(sharding)->internal_device_list();
  } else {
    return nb::cast<nb_class_ptr<PyDeviceList>>(
        sharding.attr("_internal_device_list"));
  }
}

nb::object CheckAndCanonicalizeMemoryKind(
    nb::object memory_kind, const nb_class_ptr<PyDeviceList>& device_list) {
  if (!memory_kind.is_none()) {
    // If memory kind is not None, check if it's supported by the devices
    // mentioned in the Sharding.
    auto supported_memory_kinds = PyDeviceList::MemoryKinds(device_list);
    if (absl::IsUnimplemented(supported_memory_kinds.status())) {
      // TODO(b/473586037): Implement
      // PjRtDeviceDescription::default_memory_space() for all backends so this
      // fallback isn't necessary.
      return nb::none();
    }
    if (!supported_memory_kinds.ok()) {
      supported_memory_kinds = nb::tuple();
    }
    for (nb::handle supported_memory_kind : *supported_memory_kinds) {
      if (supported_memory_kind.equal(memory_kind)) {
        return memory_kind;
      }
    }
    auto addressable_device_list =
        PyDeviceList::AddressableDeviceList(device_list);
    if (addressable_device_list->Len() == 0) {
      // If the device list is not addressable, we can't check if the memory
      // kind is supported, so we assume it is.
      return memory_kind;
    }
    nb::object device_kind =
        addressable_device_list->GetItem(0).attr("device_kind");
    std::string_view device_kind_str = nb::cast<std::string_view>(device_kind);
    auto py_str_formatter = [](std::string* out, nb::handle h) {
      *out += nb::cast<std::string_view>(nb::str(h));
    };
    throw nb::value_error(
        absl::StrCat(
            "Could not find memory addressable by device ", device_kind_str,
            ". Device ", device_kind_str,
            " can address the following memory kinds: ",
            absl::StrJoin(*supported_memory_kinds, ", ", py_str_formatter),
            ". Got memory kind: ", nb::cast<std::string_view>(memory_kind))
            .c_str());
  }
  // If memory kind is None, canonicalize to default memory.
  absl::StatusOr<nb::object> default_memory_kind =
      PyDeviceList::DefaultMemoryKind(device_list);
  if (!default_memory_kind.ok()) {
    return nb::none();
  }
  return *std::move(default_memory_kind);
}

// This list is to check for valid memory kinds when an AbstractMesh is passed
// to NamedSharding.
constexpr auto valid_memory_kinds = std::to_array<std::string_view>({
    "device",
    "pinned_host",
    "unpinned_host",
});

NamedSharding::NamedSharding(nb::object mesh, nb::object spec,
                             nb::object memory_kind,
                             nb::object logical_device_ids)
    : Sharding(/*num_devices=*/[&mesh]() {
        return nb::cast<int>(mesh.attr("size"));
      }()),
      mesh_(std::move(mesh)),
      spec_(std::move(spec)),
      memory_kind_(std::move(memory_kind)),
      logical_device_ids_(std::move(logical_device_ids)) {
  nb::object idl = nb::object(mesh_.attr("_internal_device_list"));
  if (idl.is_none()) {
    internal_device_list_ = std::nullopt;
  } else {
    internal_device_list_ = nb::cast<nb_class_ptr<PyDeviceList>>(idl);
  }
  if (internal_device_list_) {
    memory_kind_ =
        CheckAndCanonicalizeMemoryKind(memory_kind_, *internal_device_list_);
  } else {
    if (!memory_kind_.is_none() &&
        (std::find(valid_memory_kinds.begin(), valid_memory_kinds.end(),
                   nb::cast<std::string_view>(memory_kind_)) ==
         valid_memory_kinds.end())) {
      throw nb::value_error(
          absl::StrCat("Got invalid memory kind: ",
                       nb::cast<std::string_view>(memory_kind_),
                       ". Valid memory kinds are: ",
                       absl::StrJoin(valid_memory_kinds, ", "))
              .c_str());
    }
  }

  // TODO(phawkins): this leaks a reference to the check_pspec function.
  // A better way to fix this would be to move PartitionSpec and this check into
  // C++.
  static xla::SafeStatic<nb::object> check_pspec_init;
  nb::object& check_pspec = check_pspec_init.Get([]() {
    nb::module_ si = nb::module_::import_("jax._src.named_sharding");
    return std::make_unique<nb::object>(si.attr("check_pspec"));
  });
  check_pspec(mesh_, spec_);
}

/*static*/ PyObject* NamedSharding::type_ = nullptr;

/*static*/ void NamedSharding::InitializeType() {
  // Intentionally leaks a reference.
  type_ = nanobind::type<NamedSharding>().inc_ref().ptr();
}

bool NamedSharding::operator==(const NamedSharding& other) const {
  // Caution: you may need to update EqualShardingsForJit in jax_jit.cc as well.
  return mesh().equal(other.mesh()) && spec().equal(other.spec()) &&
         memory_kind().equal(other.memory_kind()) &&
         logical_device_ids().equal(other.logical_device_ids());
}

bool NamedSharding::Eq(const nanobind::object& other) const {
  if (!other.ptr() || other.is_none()) {
    return false;
  }
  const NamedSharding* other_sharding;
  if (!nb::try_cast<const NamedSharding*>(other, other_sharding)) {
    return false;
  }
  return this == other_sharding || *this == *other_sharding;
}

nb::int_ NamedSharding::Hash() const {
  // Caution: you may need to update HashShardingForJit in jax_jit.cc as well.
  return nb::cast<nb::int_>(hash_.Get([&]() {
    size_t h =
        absl::HashOf(nb::hash(mesh_), nb::hash(spec_), nb::hash(memory_kind_),
                     nb::hash(logical_device_ids_));
    return nb::cast(jax::AbslHashToPythonHash(h));
  }));
}

nanobind::object MakeSingleDeviceSharding(nanobind::object device,
                                          nanobind::object memory_kind) {
  nanobind::object make_single_device_sharding;
  try {
    make_single_device_sharding =
        nb::module_::import_("jax._src.sharding_impls")
            .attr("make_single_device_sharding");
  } catch (nb::python_error& e) {
  }
  if (make_single_device_sharding) {
    return make_single_device_sharding(
        std::move(device), nb::arg("memory_kind") = std::move(memory_kind));
  }
  return make_nb_class<SingleDeviceSharding>(std::move(device),
                                             std::move(memory_kind));
}

SingleDeviceSharding::SingleDeviceSharding(nb::object device,
                                           nb::object memory_kind)
    : Sharding(/*num_devices=*/1),
      device_(device),
      memory_kind_(std::move(memory_kind)),
      internal_device_list_(
          make_nb_class<PyDeviceList>(nb::make_tuple(std::move(device)))) {
  memory_kind_ =
      CheckAndCanonicalizeMemoryKind(memory_kind_, internal_device_list_);
}

/*static*/ PyObject* SingleDeviceSharding::type_ = nullptr;

/*static*/ void SingleDeviceSharding::InitializeType() {
  // Intentionally leaks a reference.
  type_ = nanobind::type<SingleDeviceSharding>().inc_ref().ptr();
}

SingleDeviceSharding::SingleDeviceSharding(nb_class_ptr<PyClient> client,
                                           xla::ifrt::DeviceListRef device_list,
                                           nb::object memory_kind)
    : Sharding(/*num_devices=*/1),
      device_(client->GetPyDevice(device_list->devices().front())),
      memory_kind_(std::move(memory_kind)),
      internal_device_list_(make_nb_class<PyDeviceList>(
          std::move(client), std::move(device_list))) {
  memory_kind_ =
      CheckAndCanonicalizeMemoryKind(memory_kind_, internal_device_list_);
}

GSPMDSharding::GSPMDSharding(nb_class_ptr<PyDeviceList> devices,
                             xla::HloSharding op_sharding,
                             nb::object memory_kind)
    : Sharding(/*num_devices=*/nb::len(devices.ptr())),
      devices_(std::move(devices)),
      hlo_sharding_(std::move(op_sharding)),
      memory_kind_(std::move(memory_kind)) {
  internal_device_list_ = devices_;
  // Convert HloShardingV3 to V2 as JAX expects tiled sharding for shardings
  // returned by XLA.
  hlo_sharding_ = xla::HloSharding::V3ToV2Sharding(hlo_sharding_);
  // This checks in python if the memory kind is correct for the given
  // devices. Currently in python this check is optimized but we want to
  // move that check to C++ after which we can remove this call.
  CHECK(devices_->Len() != 0)
      << "Devices given to GSPMDSharding must not be empty";
  memory_kind_ =
      CheckAndCanonicalizeMemoryKind(memory_kind_, internal_device_list_);
}

/*static*/ PyObject* GSPMDSharding::type_ = nullptr;

/*static*/ void GSPMDSharding::InitializeType() {
  // Intentionally leaks a reference.
  type_ = nanobind::type<GSPMDSharding>().inc_ref().ptr();
}

namespace {

// Keeps `try_cast`'s default `convert=true` to accept `__index__` ints (e.g.,
// `np.integer`), which unlike `convert=false` also accepts `bool`.
std::optional<int64_t> TryCastNonNegativeInt64(nb::handle obj) {
  int64_t value = 0;
  if (nb::isinstance<nb::bool_>(obj) || !nb::try_cast<int64_t>(obj, value) ||
      value < 0) {
    return std::nullopt;
  }
  return value;
}

struct DimSharding {
  // Major-to-minor mesh axes with size > 1; empty emits `slice(None)`.
  absl::InlinedVector<size_t, 2> axes;
  int64_t shard_size = 0;
};

struct ShardLayout {
  absl::InlinedVector<int64_t, 8> axis_sizes;
  absl::InlinedVector<int64_t, 8> axis_strides;
  absl::InlinedVector<DimSharding, 8> dims;
  absl::InlinedVector<size_t, 8> replicated_axes;
};

// Linearizes `flat_idx`'s mesh coordinates along major-to-minor `axes` (0 if
// empty).
int64_t AxisIndex(const ShardLayout& layout, int64_t flat_idx,
                  absl::Span<const size_t> axes) {
  int64_t idx = 0;
  for (size_t a : axes) {
    idx = idx * layout.axis_sizes[a] +
          (flat_idx / layout.axis_strides[a]) % layout.axis_sizes[a];
  }
  return idx;
}

nb::tuple ShardIndex(const ShardLayout& layout, int64_t flat_idx,
                     nb::handle full_slice) {
  nb::tuple_builder index(layout.dims.size());
  for (const DimSharding& dim_spec : layout.dims) {
    if (dim_spec.axes.empty()) {
      index.put(full_slice);
    } else {
      const int64_t k = AxisIndex(layout, flat_idx, dim_spec.axes);
      index.put(
          nb::slice(k * dim_spec.shard_size, (k + 1) * dim_spec.shard_size));
    }
  }
  return index.commit();
}

int64_t ShardReplicaId(const ShardLayout& layout, int64_t flat_idx) {
  return AxisIndex(layout, flat_idx, layout.replicated_axes);
}

// Returns `std::nullopt` if `dim_axes` exceeds rank or a sharded dim isn't a
// divisible non-negative int64, leaving symbolic dims and shape errors to
// Python. Throws on invalid `axis_sizes` or `dim_axes`.
std::optional<ShardLayout> ParseShardLayout(int num_devices,
                                            nb::tuple axis_sizes,
                                            nb::tuple dim_axes,
                                            nb::sequence global_shape) {
  const size_t num_axes = axis_sizes.size();
  ShardLayout layout;
  layout.axis_sizes.resize(num_axes);
  layout.axis_strides.resize(num_axes);
  int64_t total_devices = 1;
  for (size_t a = num_axes; a > 0; --a) {
    std::optional<int64_t> axis_size =
        TryCastNonNegativeInt64(axis_sizes[a - 1]);
    if (!axis_size.has_value() || *axis_size == 0 ||
        total_devices > std::numeric_limits<int64_t>::max() / *axis_size) {
      throw nb::value_error("axis_sizes must be positive ints fitting int64");
    }
    layout.axis_sizes[a - 1] = *axis_size;
    layout.axis_strides[a - 1] = total_devices;
    total_devices *= *axis_size;
  }
  if (total_devices != num_devices) {
    throw nb::value_error("product(axis_sizes) must equal len(device_list)");
  }

  const size_t rank = nb::len(global_shape);
  if (dim_axes.size() > rank) {
    return std::nullopt;
  }

  layout.dims.resize(rank);
  absl::InlinedVector<bool, 8> seen_axis(num_axes, false);
  absl::InlinedVector<bool, 8> is_sharded(num_axes, false);
  for (size_t d = 0; d < dim_axes.size(); ++d) {
    nb::handle entry = dim_axes[d];
    if (!nb::isinstance<nb::tuple>(entry)) {
      throw nb::type_error("dim_axes entries must be tuples");
    }
    int64_t num_shards = 1;
    for (nb::handle axis_obj : nb::borrow<nb::tuple>(entry)) {
      std::optional<int64_t> raw_axis = TryCastNonNegativeInt64(axis_obj);
      if (!raw_axis.has_value() ||
          static_cast<uint64_t>(*raw_axis) >= num_axes) {
        throw nb::value_error("dim_axes entry out of range");
      }
      const size_t axis = static_cast<size_t>(*raw_axis);
      if (seen_axis[axis]) {
        throw nb::value_error("duplicate axis in dim_axes");
      }
      seen_axis[axis] = true;
      // Drop size-1 axes so 1-shard dims emit `slice(None)`, not `slice(0, n)`.
      if (layout.axis_sizes[axis] > 1) {
        layout.dims[d].axes.push_back(axis);
        num_shards *= layout.axis_sizes[axis];
      }
    }
    if (layout.dims[d].axes.empty()) {
      continue;
    }
    std::optional<int64_t> dim = TryCastNonNegativeInt64(global_shape[d]);
    if (!dim.has_value() || *dim % num_shards != 0) {
      return std::nullopt;
    }
    layout.dims[d].shard_size = *dim / num_shards;
    // Zero-sized dims keep `dims[d].axes` to emit `slice(0, 0)`, but all shards
    // share that slice so their axes also stay in `replicated_axes`.
    if (*dim != 0) {
      for (size_t axis : layout.dims[d].axes) {
        is_sharded[axis] = true;
      }
    }
  }

  // Ascending mesh-axis order (largest row-major stride first) numbers
  // replicas in first-seen device order, matching `device_replica_id_map`.
  for (size_t a = 0; a < num_axes; ++a) {
    if (!is_sharded[a] && layout.axis_sizes[a] > 1) {
      layout.replicated_axes.push_back(a);
    }
  }
  return layout;
}

// Returns `({device: slice_tuple}, {device: replica_id})` for addressable
// devices of a row-major mesh in `addressable_device_list` order, or
// `std::nullopt` if `device_list` is fully addressable or `ParseShardLayout`
// returns `std::nullopt`. `dim_axes` maps each leading array dim to a
// major-to-minor tuple of mesh-axis indices; omitted mesh axes are replicated.
std::optional<std::pair<nb::dict, nb::dict>> NamedAddressableShardMap(
    nb_class_ptr<PyDeviceList> device_list, nb::tuple axis_sizes,
    nb::tuple dim_axes, nb::sequence global_shape) {
  std::optional<ShardLayout> layout =
      ParseShardLayout(device_list->Len(), axis_sizes, dim_axes, global_shape);
  if (!layout.has_value()) {
    return std::nullopt;
  }
  std::optional<absl::Span<const int64_t>> addr_indices =
      PyDeviceList::AddressableDeviceIndices(device_list);
  if (!addr_indices.has_value()) {
    return std::nullopt;
  }

  nb::slice full_slice = nb::slice(nb::none(), nb::none(), nb::none());
  nb::dict index_by_device;
  nb::dict replica_id_by_device;
  for (int64_t flat_idx : *addr_indices) {
    nb::object dev = device_list->GetItem(static_cast<int>(flat_idx));
    index_by_device[dev] = ShardIndex(*layout, flat_idx, full_slice);
    replica_id_by_device[dev] = nb::int_(ShardReplicaId(*layout, flat_idx));
  }
  return std::make_pair(std::move(index_by_device),
                        std::move(replica_id_by_device));
}

}  // namespace

void RegisterSharding(nb::module_& m) {
  nb::class_<Sharding>(m, "Sharding").def(nb::init<>());

  nb::class_<NamedSharding, Sharding>(m, "NamedSharding", nb::dynamic_attr())
      .def(nb::init<nb::object, nb::object, nb::object, nb::object>(),
           nb::arg("mesh"), nb::arg("spec"),
           nb::arg("memory_kind").none() = nb::none(),
           nb::arg("_logical_device_ids").none() = nb::none())
      .def_prop_ro("mesh", &NamedSharding::mesh)
      .def_prop_ro("spec", &NamedSharding::spec)
      .def_prop_ro("_memory_kind", &NamedSharding::memory_kind)
      .def_prop_ro("_logical_device_ids", &NamedSharding::logical_device_ids)
      .def_prop_ro("_internal_device_list",
                   [](const NamedSharding& s) {
                     return xla::ValueOrThrow(s.internal_device_list());
                   })
      .def("__eq__", &NamedSharding::Eq, nb::arg(), nb::is_operator())
      .def("__hash__", &NamedSharding::Hash);
  NamedSharding::InitializeType();

  nb::class_<SingleDeviceSharding, Sharding>(m, "SingleDeviceSharding",
                                             nb::dynamic_attr())
      .def(nb::init<nb::object, nb::object>(), nb::arg("device"),
           nb::arg("memory_kind").none() = nb::none())
      .def_prop_ro("_device", &SingleDeviceSharding::device)
      .def_prop_ro("_memory_kind", &SingleDeviceSharding::memory_kind)
      .def_prop_ro("_internal_device_list",
                   &SingleDeviceSharding::internal_device_list);
  SingleDeviceSharding::InitializeType();

  nb::class_<GSPMDSharding, Sharding>(m, "GSPMDSharding", nb::dynamic_attr())
      // NOTE: We explicitly list the two PyDeviceList ctors first since they
      // are the fast path and PyDeviceList conforms to `nb::sequence` so we
      // can silently fall back to the slow sequence ctor(s).
      .def(nb::init<nb_class_ptr<PyDeviceList>, xla::OpSharding, nb::object>(),
           nb::arg("devices"), nb::arg("op_sharding"),
           nb::arg("memory_kind").none() = nb::none())
      .def(nb::init<nb_class_ptr<PyDeviceList>, xla::HloSharding, nb::object>(),
           nb::arg("devices"), nb::arg("op_sharding"),
           nb::arg("memory_kind").none() = nb::none())
      .def(nb::init<nb::typed<nb::sequence, PyDevice>, xla::OpSharding,
                    nb::object>(),
           nb::arg("devices"), nb::arg("op_sharding"),
           nb::arg("memory_kind").none() = nb::none())
      .def(nb::init<nb::typed<nb::sequence, PyDevice>, xla::HloSharding,
                    nb::object>(),
           nb::arg("devices"), nb::arg("op_sharding"),
           nb::arg("memory_kind").none() = nb::none())
      .def_prop_ro("_devices", &GSPMDSharding::devices)
      .def_prop_ro("_hlo_sharding", &GSPMDSharding::hlo_sharding)
      .def_prop_ro("_memory_kind", &GSPMDSharding::memory_kind)
      .def_prop_ro("_internal_device_list",
                   &GSPMDSharding::internal_device_list);
  GSPMDSharding::InitializeType();

  m.def("named_addressable_shard_map", &NamedAddressableShardMap,
        nb::arg("device_list"), nb::arg("axis_sizes"), nb::arg("dim_axes"),
        nb::arg("global_shape"));
}

}  // namespace jax
