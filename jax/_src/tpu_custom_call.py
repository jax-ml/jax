# Copyright 2023 The JAX Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""JAX bindings for Mosaic."""

from __future__ import annotations

import base64
import collections.abc
from collections.abc import Callable, Hashable, Sequence
import dataclasses
import enum
import io
import json
import logging
from typing import Any, TypedDict

from jax._src import api
from jax._src import cloud_tpu_init
from jax._src import config
from jax._src import core
from jax._src import dispatch
from jax._src import sharding_impls
from jax._src.frozen_dict import FrozenDict
from jax._src.interpreters import batching
from jax._src.interpreters import mlir
from jax._src.lib import tpu
from jaxlib.mlir import ir
from jaxlib.mlir.passmanager import PassManager

try:
  from absl import flags
  FLAGS = flags.FLAGS
except ImportError:
  FLAGS = {}

_AUTO_COLLECTIVE_ID_LIMIT = 25
_AUTO_COLLECTIVE_BASE_ID = 7000

_extra_dialect_loaders: list[Callable[[ir.Context], None]] = []

# TODO(b/489398450): Remove this
def register_extra_dialect(loader: Callable[[ir.Context], None]):
  _extra_dialect_loaders.append(loader)


# Hook to override get_ir_version.
# TODO(b/499085720): Remove this in favor of something principled.
ir_version_override: Callable[[], int | None] | None = None


# Controls the IR serialization version. Upon incrementing the
# default version in xla/mosaic/dialect/tpu/transforms/serde.cc we must
# continue to use the old serialization version when in forward compatibility
# mode: for 1 month when exporting, or when using old cloud TPU.
#
# This can be achieved by adding:
#    if ctx.is_forward_compat() or backend is None or not is_libtpu_at_least(<version>):
#       return <previous_serialization_version>
#    return None
#
# We should also add a TODO to remove the conditional one month later.
# TODO(slebedev): Bump to 19 after 2026-11-21.
# TODO(praveenbatra): Bump to 21 after 2026-12-30.
# TODO(slebedev): Bump to 22 after 2027-01-09.
# TODO(b/553486062): Bump to 23 after 2027-01-15.
# TODO(b/542678892): Bump to 24 after 2027-01-19.
_FWD_COMPAT_VERSION = 15
def get_ir_version(ctx: mlir.LoweringRuleContext) -> int | None:
  backend = ctx.module_context.get_backend(optional=True)
  if ctx.is_forward_compat() or backend is None:
    return _FWD_COMPAT_VERSION
  if ir_version_override is not None:
    return ir_version_override()
  if not cloud_tpu_init.is_libtpu_at_least("0.0.55"):
    return 20
  if not cloud_tpu_init.is_libtpu_at_least("0.0.56"):
    return 22
  return None


tpu_custom_call_p = core.Primitive("tpu_custom_call")
tpu_custom_call_p.multiple_results = True
dispatch.simple_impl(tpu_custom_call_p)


def tpu_custom_call_batcher(axis_data, args, dims, **kwargs):
  if axis_data.size != 1:
    raise NotImplementedError(
        "tpu_custom_call does not support non-trivial batching."
    )
  unbatched_args = tuple(
      a if (d is None or d is None) else a[d]
      for a, d in zip(args, dims, strict=True)
  )
  out_unbatched = tpu_custom_call_p.bind(*unbatched_args, **kwargs)
  out = tuple(o[None] for o in out_unbatched)
  return out, (0,) * len(out)
batching.fancy_primitive_batchers[tpu_custom_call_p] = tpu_custom_call_batcher


class MemorySpace(enum.Enum):
  HBM = enum.auto()
  VMEM = enum.auto()
  SEMAPHORE_MEM = enum.auto()
  SMEM = enum.auto()
  HOST = enum.auto()
  SC_SCALAR_SEMAPHORE_MEM = enum.auto()
  SC_VECTOR_SEMAPHORE_MEM = enum.auto()
  SC_SCALAR_SMEM = enum.auto()
  SC_VECTOR_SMEM = enum.auto()
  SC_VECTOR_VMEM = enum.auto()

  @property
  def color(self) -> int:
    if self == MemorySpace.HBM:
      return 0
    elif self == MemorySpace.VMEM:
      return 1
    elif self == MemorySpace.SEMAPHORE_MEM:
      return 2
    elif self == MemorySpace.SC_SCALAR_SEMAPHORE_MEM:
      return 8
    elif self == MemorySpace.SC_VECTOR_SEMAPHORE_MEM:
      return 10
    elif self == MemorySpace.SMEM:
      return 4
    elif self == MemorySpace.HOST:
      return 5
    elif self == MemorySpace.SC_SCALAR_SMEM:
      return 11
    elif self == MemorySpace.SC_VECTOR_SMEM:
      return 12
    elif self == MemorySpace.SC_VECTOR_VMEM:
      return 15
    else:
      raise ValueError("invalid memory space: " + str(self))


class CostEstimate(TypedDict):
  flops: int
  transcendentals: int
  bytes_accessed: int
  remote_bytes_transferred: int

  def to_json(self) -> bytes:  # pyrefly: ignore[bad-class-definition]
    return (
        f'{{"flops": {self["flops"]}, "transcendentals":'
        f' {self["transcendentals"]}, "bytes_accessed":'
        f' {self["bytes_accessed"]}, "remote_bytes_transferred":'
        f' {self["remote_bytes_transferred"]}}}'
    ).encode("ascii")


class TpuSideEffectType(enum.Enum):
  # No side effects, can be deduplicated / removed if unused.
  PURE = "pure"
  # Cannot be deduplicated, but can be removed if unused.
  DATAFLOW_SIDE_EFFECTING = "dataflow_side_effecting"
  # Cannot be deduplicated or removed.
  SIDE_EFFECTING = "side_effecting"


class Tiling(enum.Enum):
  COMPACT = "TILING_COMPACT"
  SPARSE_CORE = "TILING_SPARSE_CORE"


class OptLevel(enum.Enum):
  O0 = "O0"
  O1 = "O1"
  O2 = "O2"
  O3 = "O3"


@dataclasses.dataclass(frozen=True, slots=True)
class SparseCoreConfig:
  tiling: Tiling
  opt_level: OptLevel | None
  active_core_count: int | None


@dataclasses.dataclass(frozen=True, slots=True)
class CustomCallBackendConfig:
  """Represents an unserialized backend config for custom calls."""
  lowered_module_asm: bytes
  lowered_module_asm_version: int | None
  has_communication: bool
  collective_id: int | None
  cost_estimate: CostEstimate | None
  needs_hlo_passes: bool
  needs_layout_passes: bool
  vmem_limit_bytes: int | None
  flags: dict[str, bool | int | float] | None
  allow_input_fusion: Sequence[bool] | None
  serialization_format: int | None
  internal_scratch_in_bytes: int | None
  output_memory_spaces: tuple[MemorySpace | None, ...] | None
  disable_bounds_checks: bool
  disable_semaphore_checks: bool
  input_memory_spaces: tuple[MemorySpace | None, ...] | None
  skip_device_barrier: bool
  shape_invariant_numerics: bool
  sparse_core_config: SparseCoreConfig | None = None
  debug_locations: bytes | None = None
  is_mixed_tc_sc: bool = False

  def __post_init__(self):
    if self.allow_input_fusion is not None:
      object.__setattr__(self, "allow_input_fusion",
                         tuple(self.allow_input_fusion))
    if self.cost_estimate is not None:
      object.__setattr__(self, "cost_estimate",
                         FrozenDict(self.cost_estimate))

  # We omit the body while printing, because primitive params get embedded
  # in HLO metadata, and the body blows up its size.
  def __repr__(self):
    return "CustomCallBackendConfig(<omitted>)"

  def downgrade_lowered_module_asm(
      self, version: int
  ) -> CustomCallBackendConfig:
    """Downgrades the lowered module asm to the given version."""
    assert (
        self.lowered_module_asm_version is None
        or self.lowered_module_asm_version > version
    )
    ctx = mlir.make_ir_context()
    tpu.register_dialect(ctx)
    for loader in _extra_dialect_loaders:
      loader(ctx)
    with ctx, ir.Location.unknown():
      ctx.allow_unregistered_dialects = True
      module = ir.Module.parse(self.lowered_module_asm)
      pipeline = PassManager.parse(
          "builtin.module(mosaic-serde{serialize=false},mosaic-serde{serialize=true"
          f" target-version={version}}})",
      )
      pipeline.enable_verifier(config.enable_checks.value)
      pipeline.run(module.operation)
      bytecode_buffer = io.BytesIO()
      module.operation.write_bytecode(bytecode_buffer, desired_version=0)
      new_lowered_module_asm = bytecode_buffer.getvalue()
    return dataclasses.replace(
        self,
        lowered_module_asm=new_lowered_module_asm,
        lowered_module_asm_version=version,
    )

  def to_json(
      self,
      *,
      use_core_ids: bool,
      include_debug_locations: bool,
  ) -> bytes:
    """Serializes the backend config into JSON."""
    # We format the JSON ourselves, because json.dumps seems to be overly slow.
    config = io.BytesIO()
    config.write(b'{"custom_call_config": {"body": "')
    config.write(base64.b64encode(self.lowered_module_asm))
    config.write(b'"')
    if self.has_communication:
      config.write(b', "has_communication": ')
      config.write(str(self.has_communication).lower().encode("ascii"))
    if self.collective_id is not None:
      config.write(b', "collective_id": ')
      config.write(str(self.collective_id).encode("ascii"))
    if self.cost_estimate is not None:
      config.write(b', "cost_estimate": ')
      config.write(_compact_json_object(**self.cost_estimate))
    if self.needs_hlo_passes:
      config.write(b', "needs_hlo_passes": ')
      config.write(str(self.needs_hlo_passes).lower().encode("ascii"))
    if self.serialization_format is not None:
      config.write(b', "serialization_format": ')
      config.write(str(self.serialization_format).lower().encode("ascii"))
    if self.needs_layout_passes:
      config.write(b', "needs_layout_passes": ')
      config.write(str(self.needs_layout_passes).lower().encode("ascii"))
    if not self.shape_invariant_numerics:
      config.write(b', "shape_invariant_numerics": ')
      config.write(str(self.shape_invariant_numerics).lower().encode("ascii"))
    if self.allow_input_fusion is not None:
      config.write(b', "allow_input_fusion": [')
      for i, value in enumerate(self.allow_input_fusion):
        config.write(b"true" if value else b"false")
        if i + 1 != len(self.allow_input_fusion):
          config.write(b",")
      config.write(b"]")
    if self.internal_scratch_in_bytes is not None:
      config.write(b', "internal_scratch_in_bytes": ')
      config.write(str(self.internal_scratch_in_bytes).encode("ascii"))
    if self.output_memory_spaces is not None:
      is_tuple = len(self.output_memory_spaces) > 1
      comma = False
      for i, memory_space in enumerate(self.output_memory_spaces):
        if memory_space is None:
          continue
        if comma:
          config.write(b",")
        else:
          config.write(b', "output_memory_space_colors": [')
        if is_tuple:
          config.write(
              f'{{"color":{memory_space.color},"shape_index":[{i}]}}'.encode(
                  "ascii"
              )
          )
        else:
          config.write(f'{{"color":{memory_space.color}}}'.encode("ascii"))
        comma = True
      if comma:
        config.write(b"]")
    if self.input_memory_spaces is not None:
      comma = False
      for i, memory_space in enumerate(self.input_memory_spaces):
        if memory_space is None:
          continue
        if memory_space is MemorySpace.SMEM:
          # TODO(sharadmv): Add support for SMEM (though atm, XLA will not
          # page out SMEM arrays).
          continue
        if memory_space not in (
            MemorySpace.HBM,
            MemorySpace.VMEM,
            MemorySpace.SMEM,
        ):
          raise NotImplementedError(
              "input_memory_space_colors only supports HBM, VMEM and SMEM"
          )
        if comma:
          config.write(b",")
        else:
          config.write(b', "input_memory_space_colors": [')
        config.write(
            f'{{"operand_index":{i},"color":{memory_space.color}}}'
            .encode("ascii")
        )
        comma = True
      if comma:
        config.write(b"]")
    if self.disable_bounds_checks:
      config.write(b', "disable_bounds_checks": ')
      config.write(str(self.disable_bounds_checks).lower().encode("ascii"))
    if self.disable_semaphore_checks:
      config.write(b', "disable_semaphore_checks": ')
      config.write(str(self.disable_semaphore_checks).lower().encode("ascii"))
    if self.skip_device_barrier:
      config.write(b', "skip_device_barrier": ')
      config.write(str(self.skip_device_barrier).lower().encode("ascii"))
    if include_debug_locations and self.debug_locations:
      config.write(b', "debug_locations": "')
      config.write(base64.b64encode(self.debug_locations))
      config.write(b'"')
    config.write(b"}")  # End of custom_call_config.
    sc_config = self.sparse_core_config
    if sc_config is not None:
      config.write(b', "sparse_core_config": ')
      sparse_core_config: dict[str, Any] = {}
      if use_core_ids and sc_config.active_core_count == 1:
        sparse_core_config["core_ids"] = ["0"]
      sparse_core_config["tiling"] = sc_config.tiling.value
      if sc_config.opt_level is not None:
        sparse_core_config["comp_env"] = {
            "backend_opt_level": sc_config.opt_level.value
        }
      config.write(_compact_json_object(**sparse_core_config))
    if self.vmem_limit_bytes is not None:
      config.write(
          b', "scoped_memory_configs": [{"memory_space":1, "offset": 0,'
          b' "size": '
      )
      config.write(str(self.vmem_limit_bytes).encode("ascii"))
      config.write(b'}]')
    if self.flags is not None:
      config.write(b', "flag_configs": [')
      for i, (flag, value) in enumerate(self.flags.items()):
        config.write(b'{"flag_type": "')
        config.write(flag.encode("ascii"))
        config.write(b'", "value": {')
        if isinstance(value, bool):
          config.write(b'"boolean_value": ')
          config.write(b"true" if value else b"false")
        elif isinstance(value, int):
          config.write(b'"integer_value": ')
          config.write(str(value).encode("ascii"))
        elif isinstance(value, float):
          config.write(b'"double_value": ')
          config.write(str(value).encode("ascii"))
        else:
          raise ValueError("invalid flag value: " + str(value))
        config.write(b"}}")
        if i + 1 != len(self.flags):
          config.write(b",")
      config.write(b"]")
    if (
        not use_core_ids
        and sc_config is not None
        and sc_config.active_core_count == 1
    ):
      config.write(b', "megachip_parallelism_config": {"cores": ["0"]}')
    config.write(b"}")
    return config.getvalue()


def _compact_json_object(**kwargs: Any) -> bytes:
  return json.dumps(
      kwargs, sort_keys=True, indent=0, separators=(",", ":")
  ).encode("ascii")


@tpu_custom_call_p.def_abstract_eval
def _tpu_custom_call_abstract_eval(*_, out_avals, **__):
  return out_avals


def _avals_to_layouts(avals) -> Sequence[Sequence[int]]:
  return [tuple(range(a.ndim - 1, -1, -1)) for a in avals]


# Shared `FusedLoc` metadata key read by XLA's StableHLO/MHLO-to-HLO conversion
# to re-inject unzipped Mosaic debug locations into `tpu_custom_call`'s
# `backend_config`.
_XLA_DEBUG_LOCATIONS_ATTR = "xla.debug_locations"


def _attach_debug_locations(
    loc: ir.Location, debug_locations: bytes
) -> ir.Location:
  """Attaches base64-encoded `debug_locations` as `FusedLoc` metadata.

  The metadata dictionary is nested inside non-frame `NameLoc` wrappers so
  `InlinedCall` and StableHLO-to-HLO location export preserve `op_type`,
  `op_name`, and `stack_frame_id`.
  """
  # `ir.Location.current` returns a base `Location`; downcast via `from_attr`
  # before checking concrete subclasses.
  loc = ir.Location.from_attr(loc.attr)
  outer_names: list[str] = []
  while isinstance(loc, ir.NameLoc) and not isinstance(
      loc.child_loc, ir.FileLineColLoc
  ):
    outer_names.append(loc.name_str)
    loc = loc.child_loc
  debug_locs_attr = ir.StringAttr.get(base64.b64encode(debug_locations))
  fused = ir.Location.fused(
      [loc],
      metadata=ir.DictAttr.get({_XLA_DEBUG_LOCATIONS_ATTR: debug_locs_attr}),
  )
  for name in reversed(outer_names):
    fused = ir.Location.name(name, childLoc=fused)
  return fused


def _tpu_custom_call_lowering(
    ctx: mlir.LoweringRuleContext,
    *in_nodes,
    config: CustomCallBackendConfig,
    has_side_effects: TpuSideEffectType,
    kernel_name: str | None,
    out_avals: Any,
    input_output_aliases: tuple[tuple[int, int], ...],
    metadata: Any | None,
) -> ir.OpResultList:
  result_types, _ = mlir.ir_tree_registry.flatten([mlir.aval_to_ir_types(ctx.module_context, aval) for aval in out_avals])
  axis_context = ctx.module_context.axis_context
  if isinstance(axis_context, sharding_impls.SPMDAxisContext):
    manual_axes = axis_context.manual_axes | set(axis_context.mesh.manual_axes)
    if (axis_context.manual_axes and
        manual_axes != frozenset(axis_context.mesh.axis_names)):
      raise NotImplementedError(
          "Mosaic kernels cannot be automatically partitioned. Please wrap the"
          " call in a shard_map."
      )
  elif isinstance(axis_context, sharding_impls.ShardingContext):
    if axis_context.num_devices != 1:
      raise NotImplementedError(
          "Mosaic kernels cannot be automatically partitioned. Please wrap the"
          " call in a shard_map."
      )
  elif config.has_communication:
    raise NotImplementedError(
        "Replica lowering for Mosaic kernels not implemented."
    )
  if all(core.is_constant_shape(aval_out.shape) for aval_out in ctx.avals_out):
    result_shapes = None
  else:
    result_shapes, _ = mlir.ir_tree_registry.flatten([
        mlir.shape_tensor(ctx.module_context, mlir.eval_dynamic_shape(ctx, aval_out.shape))
        for aval_out in ctx.avals_out
    ])
  extra_attributes: dict[str, ir.Attribute] | None = None
  # Add kernel_name and kernel_metadata as attributes to the custom call op.
  # This is because we do not want to pollute the backend_config with this
  # information.
  if kernel_name is not None:
    extra_attributes = dict(kernel_name=ir.StringAttr.get(kernel_name))
  if config.is_mixed_tc_sc:
    _check_mixed_tc_sc_supported(ctx)
  # If the IR version we originally generated the ASM string with is not the
  # same as the one we should have used, we need to downgrade the ASM string.
  ir_version = get_ir_version(ctx)
  if (
      ir_version is not None and
      ir_version != config.lowered_module_asm_version
  ):
    config = config.downgrade_lowered_module_asm(ir_version)
  # TODO(b/536052236): Always use core_ids after 2026-11-06.
  use_core_ids = not ctx.is_forward_compat()
  # TODO(hyeontaek): Always emit unzipped debug locations via `FusedLoc`
  # metadata (and enable unzipping in forward-compat mode / `jax.export`) after
  # 2027-01-17, once XLA's StableHLO/MHLO-to-HLO `FusedLoc` re-injection has
  # rolled past the 1-month forward-compatibility window and the minimum
  # `libtpu` pin includes `0.0.56`.
  use_fused_loc_debug_locations = (
      not ctx.is_forward_compat()
      and cloud_tpu_init.is_libtpu_at_least("0.0.56")
  )
  call_loc = ir.Location.current
  if call_loc is None:
    call_loc = ir.Location.unknown()
  if config.debug_locations and use_fused_loc_debug_locations:
    call_loc = _attach_debug_locations(call_loc, config.debug_locations)
  with call_loc:
    call = mlir.custom_call(
        "tpu_custom_call",
        result_types=result_types,
        operands=in_nodes,
        backend_config=config.to_json(
            use_core_ids=use_core_ids,
            include_debug_locations=not use_fused_loc_debug_locations,
        ),
        api_version=1,
        has_side_effect=has_side_effects != TpuSideEffectType.PURE,
        operand_output_aliases=dict(input_output_aliases),
        operand_layouts=_avals_to_layouts(ctx.avals_in),
        result_layouts=_avals_to_layouts(ctx.avals_out),
        result_shapes=result_shapes,
        extra_attributes=extra_attributes,
    )
  metadata_dict: dict[str, ir.Attribute] = {}
  if metadata is not None:
    metadata_dict["kernel_metadata"] = ir.StringAttr.get(
        _compact_json_object(**metadata)
    )
  assert isinstance(has_side_effects, TpuSideEffectType)
  if has_side_effects == TpuSideEffectType.DATAFLOW_SIDE_EFFECTING:
    metadata_dict["xla_allow_dce_side_effecting_op"] = ir.StringAttr.get("true")
  if metadata_dict:
    call.attributes["mhlo.frontend_attributes"] = ir.DictAttr.get(metadata_dict)
  mlir.wrap_compute_type_in_place(ctx, call.operation)
  mlir.wrap_xla_metadata_in_place(ctx, call.operation)
  return call.results


mlir.register_lowering(tpu_custom_call_p, _tpu_custom_call_lowering,
                       platform="tpu")


def _lower_mosaic_module_to_asm(
    module: ir.Module,
    *,
    ir_version: int | None = None,
    unzip_debug_locations: bool = True,
) -> tuple[bytes, tuple[bool, bool], bytes | None]:
  has_communication, has_custom_barrier = tpu.private_has_communication(
      module.operation
  )
  # We'll mutate the module, so clone it
  ctx = module.context
  with ctx, module.operation.location as _:
    module_op = module.operation.clone(ip=False)
    prev_allow_unregistered_dialects = ctx.allow_unregistered_dialects
    ctx.allow_unregistered_dialects = True
    target_version = (
        f"target-version={ir_version}" if ir_version is not None else ""
    )
    try:
      pipeline = PassManager.parse(
          "builtin.module(mosaic-serde{serialize=true " + target_version + "})"
      )
      pipeline.enable_verifier(config.enable_checks.value)
      pipeline.run(module_op)
      if unzip_debug_locations and hasattr(
          tpu, "private_unzip_debug_locations"
      ):
        debug_locations = tpu.private_unzip_debug_locations(module_op.operation)
      else:
        debug_locations = None
    finally:
      ctx.allow_unregistered_dialects = prev_allow_unregistered_dialects
    bytecode_buffer = io.BytesIO()
    module_op.write_bytecode(bytecode_buffer, desired_version=0)
    asm = bytecode_buffer.getvalue()
    return (
        asm,
        (
            has_communication,
            has_custom_barrier,
        ),
        debug_locations,
    )


_TC_CORE_TYPE = "#tpu.core_type<tc>"
_SC_SCALAR_CORE_TYPE = "#tpu.core_type<sc_scalar_subcore>"
_SC_CORE_TYPES = frozenset((
    _SC_SCALAR_CORE_TYPE,
    "#tpu.core_type<sc_vector_subcore>",
))


# TODO(rdyro): Remove once libtpu 0.0.55 is older than the forward-compat
# window.
def _check_mixed_tc_sc_supported(
    ctx: mlir.LoweringRuleContext | None,
) -> None:
  if not cloud_tpu_init.is_libtpu_at_least("0.0.55") or (
      ctx is not None and ctx.is_forward_compat()
  ):
    raise NotImplementedError(
        "Mixed TensorCore and SparseCore kernels require libtpu >= 0.0.55"
        " and are not supported in forward-compatibility mode."
    )


def _get_core_types(module: ir.Module) -> set[str]:
  """Returns the set of ``tpu.core_type`` attributes on top-level funcs."""
  seen_core_types: set[str] = set()
  for op in module.body.operations:
    if op.operation.name != "func.func" or "tpu.core_type" not in op.attributes:
      continue
    core_type = str(op.attributes["tpu.core_type"])
    if core_type != _TC_CORE_TYPE and core_type not in _SC_CORE_TYPES:
      raise ValueError(f"Unknown core type: {core_type}")
    seen_core_types.add(core_type)
  return seen_core_types


def _get_active_sparsecore_count(module: ir.Module) -> int | None:

  def get_core_parallel_dim_size(
      dim_semantics: ir.ArrayAttr,
      iter_bounds: ir.DenseI64ArrayAttr,
      other_subkernel_core_dim_size: int | None = None) -> int | None:

    if len(iter_bounds) != len(dim_semantics):
      raise ValueError(
          "The iteration bounds and dimension semantics attributes must have"
          " the same number of elements."
      )

    subkernel_core_dim_size = None

    for dim_idx, (dim_size, dim_sem) in enumerate(
        zip(iter_bounds, dim_semantics)
    ):
      if str(dim_sem) != "#tpu.dimension_semantics<core_parallel>":
        continue

      if ir.ShapedType.is_dynamic_size(dim_size):
        raise ValueError(
            "The iteration bound corresponding to the core-parallel dimension "
            f"{dim_idx} must be statically known."
        )
      if subkernel_core_dim_size is not None:
        raise ValueError(
            "A single Mosaic subkernel cannot contain multiple core sharding "
            "dimensions."
        )
      if (
          other_subkernel_core_dim_size is not None
          and other_subkernel_core_dim_size != dim_size
      ):
        raise ValueError(
            "The iteration bound corresponding to the core-parallel dimension "
            "be the same across all subkernels."
        )
      subkernel_core_dim_size = dim_size

    return subkernel_core_dim_size

  core_parallel_dim_size = None

  for op in module.body.operations:
    if (
        op.operation.name != "func.func"
        or "tpu.core_type" not in op.attributes
        or str(op.attributes["tpu.core_type"]) not in _SC_CORE_TYPES
    ):
      continue

    if (
        "iteration_bounds" not in op.attributes
        or "dimension_semantics" not in op.attributes
    ):
      continue

    try:
      iter_bounds = ir.DenseI64ArrayAttr(op.attributes["iteration_bounds"])
    except ValueError as e:
      e.add_note("The iteration bounds attribute must be an array.")
      raise
    try:
      dim_semantics = ir.ArrayAttr(op.attributes["dimension_semantics"])
    except ValueError as e:
      e.add_note("The dimension semantics attribute must be an array.")
      raise

    func_core_count = get_core_parallel_dim_size(
        dim_semantics=dim_semantics,
        iter_bounds=iter_bounds,
        other_subkernel_core_dim_size=core_parallel_dim_size,
    )
    if func_core_count is not None:
      core_parallel_dim_size = func_core_count

  return core_parallel_dim_size


def _lower_to_custom_call_config(
    module: ir.Module,
    *,
    vmem_limit_bytes: int | None,
    cost_estimate: CostEstimate | None,
    flags: dict[str, bool | int | float] | None,
    allow_input_fusion: Sequence[bool] | None,
    internal_scratch_in_bytes: int | None,
    collective_id: int | None,
    collective_id_tag: Hashable | None = None,
    serialization_format: int | None,
    output_memory_spaces: tuple[MemorySpace | None, ...] | None = None,
    ir_version: int | None = None,
    disable_bounds_checks: bool = False,
    disable_semaphore_checks: bool = False,
    input_memory_spaces: tuple[MemorySpace | None, ...] | None = None,
    skip_device_barrier: bool = False,
    allow_collective_id_without_custom_barrier: bool = False,
    shape_invariant_numerics: bool = False,
    needs_layout_passes: bool | None = None,
    tiling: Tiling | None = None,
    opt_level: OptLevel | None = None,
    ctx: mlir.LoweringRuleContext | None = None,
) -> CustomCallBackendConfig:
  seen_core_types = _get_core_types(module)
  has_tc_func = _TC_CORE_TYPE in seen_core_types
  has_sc_func = bool(_SC_CORE_TYPES & seen_core_types)
  if has_tc_func and has_sc_func:
    _check_mixed_tc_sc_supported(ctx)
    if needs_layout_passes is False:
      raise ValueError(
          "needs_layout_passes=False is not supported for kernels with both"
          " TensorCore and SparseCore subkernels."
      )
  needs_hlo_passes = config.jax_mosaic_allow_hlo.value
  # TC kernels (including unannotated modules) always require layout passes.
  needs_layout_passes = needs_layout_passes or has_tc_func or not has_sc_func
  unzip_debug_locations = (
      config.jax_mosaic_unzip_debug_locations.value
      and (ctx is None or not ctx.is_forward_compat())
  )
  (
      lowered_module_asm,
      (
          has_communication,
          has_custom_barrier,
      ),
      debug_locations,
  ) = _lower_mosaic_module_to_asm(
      module,
      ir_version=ir_version,
      unzip_debug_locations=unzip_debug_locations,
  )
  # TODO(rdyro): Remove once TensorCore participates in mixed-MPMD cross-chip
  # barriers.
  if (
      has_tc_func
      and has_sc_func
      and (
          has_custom_barrier
          or (has_communication and not skip_device_barrier)
      )
  ):
    tc_has_communication = non_scs_has_custom_barrier = False
    for op in module.body.operations:
      if op.operation.name != "func.func":
        continue
      core_type = (
          str(op.attributes["tpu.core_type"])
          if "tpu.core_type" in op.attributes
          else None
      )
      if core_type == _SC_SCALAR_CORE_TYPE:
        continue
      op_comm, op_barrier = tpu.private_has_communication(op.operation)
      non_scs_has_custom_barrier |= op_barrier
      if core_type not in _SC_CORE_TYPES:
        tc_has_communication |= op_comm
    if non_scs_has_custom_barrier:
      raise NotImplementedError(
          "get_barrier_semaphore() is only supported on SparseCore scalar"
          " subcore in mixed TensorCore and SparseCore kernels. Call"
          " get_barrier_semaphore() from a SparseCore scalar subcore"
          " subkernel instead."
      )
    if tc_has_communication and not has_custom_barrier:
      raise NotImplementedError(
          "Cross-chip TensorCore communication in mixed TensorCore and"
          " SparseCore kernels requires a SparseCore scalar subcore custom"
          " barrier (get_barrier_semaphore()) unless"
          " skip_device_barrier=True."
      )
  active_core_count = (
      _get_active_sparsecore_count(module) if has_sc_func else None
  )
  return _lowered_to_custom_call_config(
      lowered_module_asm,
      lowered_module_asm_version=ir_version,
      vmem_limit_bytes=vmem_limit_bytes,
      cost_estimate=cost_estimate,
      flags=flags,
      allow_input_fusion=allow_input_fusion,
      internal_scratch_in_bytes=internal_scratch_in_bytes,
      collective_id=collective_id,
      collective_id_tag=collective_id_tag,
      has_tc_func=has_tc_func,
      has_sc_func=has_sc_func,
      serialization_format=serialization_format,
      has_custom_barrier=has_custom_barrier,
      has_communication=has_communication,
      needs_hlo_passes=needs_hlo_passes,
      needs_layout_passes=needs_layout_passes,
      output_memory_spaces=output_memory_spaces,
      disable_bounds_checks=disable_bounds_checks,
      disable_semaphore_checks=disable_semaphore_checks,
      active_core_count=active_core_count,
      input_memory_spaces=input_memory_spaces,
      skip_device_barrier=skip_device_barrier,
      allow_collective_id_without_custom_barrier=allow_collective_id_without_custom_barrier,
      shape_invariant_numerics=shape_invariant_numerics,
      tiling=tiling,
      opt_level=opt_level,
      ctx=ctx,
      debug_locations=debug_locations,
  )


def _lowered_to_custom_call_config(
    lowered_module_asm: bytes,
    *,
    lowered_module_asm_version: int | None,
    vmem_limit_bytes: int | None,
    cost_estimate: CostEstimate | None,
    flags: dict[str, bool | int | float] | None,
    allow_input_fusion: Sequence[bool] | None,
    internal_scratch_in_bytes: int | None,
    collective_id: int | None,
    collective_id_tag: Hashable | None = None,
    serialization_format: int | None,
    has_custom_barrier: bool,
    has_communication: bool,
    needs_hlo_passes: bool,
    needs_layout_passes: bool,
    has_tc_func: bool,
    has_sc_func: bool,
    output_memory_spaces: tuple[MemorySpace | None, ...] | None = None,
    disable_bounds_checks: bool = False,
    disable_semaphore_checks: bool = False,
    active_core_count: int | None = None,
    input_memory_spaces: tuple[MemorySpace | None, ...] | None = None,
    skip_device_barrier: bool = False,
    allow_collective_id_without_custom_barrier: bool = False,
    shape_invariant_numerics: bool = False,
    tiling: Tiling | None = None,
    opt_level: OptLevel | None = None,
    kernel_name: str | None = None,
    ctx: mlir.LoweringRuleContext | None = None,
    debug_locations: bytes | None = None,
):
  config_mode = config.jax_pallas_auto_assign_collective_ids.value
  id_limit = config.jax_pallas_auto_assign_collective_ids_limit.value

  # When not in override mode, collective id and tag cannot both be specified.
  if (config_mode != "override"
      and collective_id is not None and collective_id_tag is not None):
    raise ValueError(
        "Conflicting collective_id specified: CompilerParams has"
        f" {collective_id!r} but get_barrier_semaphore has"
        f" {collective_id_tag!r}. Specify only one or switch to "
        " jax_pallas_auto_assign_collective_ids='override'."
    )

  # Potentially create an auto-key for the collective id.
  auto_key = None
  collective_id = None if config_mode == "override" else collective_id
  if collective_id is not None and config_mode == "yes":
    # collective id is an int, but we're supposed to be auto-assigning one.
    logging.warning(
        f"{collective_id=} in {kernel_name=} should be None when"
        " auto-assigning collective ids."
    )
  elif collective_id is None:
    # Auto-assign a collective id key based on the tag or the module hash.
    if collective_id_tag is not None:
      auto_key = ("tag", collective_id_tag, skip_device_barrier)
    elif config_mode in ("yes", "override"):
      auto_key = (
          "module", hash(lowered_module_asm), skip_device_barrier
      )

  # Now check if the collective_id is specified or auto_key is set.
  if (
      (has_custom_barrier or collective_id is not None or auto_key is not None)
      and ctx is not None
      and ctx.module_context.pallas_collective_id_mapping is not None
  ):
    mapping = ctx.module_context.pallas_collective_id_mapping
    if auto_key is not None:
      collective_id, is_new = mapping.get_or_allocate_id(auto_key)
      if is_new and len(mapping.auto) > id_limit:
        raise ValueError(
            "The number of auto-assigned collective ids for pallas kernels"
            f" exceeded the limit of {id_limit}. Consider manually annotating"
            f" the kernels with collective ids: {mapping}"
        )
    elif isinstance(collective_id, int):
      manual_key = ("module", hash(lowered_module_asm), skip_device_barrier)
      mapping.register_manual_id(manual_key, collective_id)

  # If we didn't resolve the collective_id to an integer by now, raise an error.
  if not (collective_id is None or isinstance(collective_id, int)):
    raise ValueError(
        f"collective_id={collective_id!r} could not be resolved to an integer"
        f" in {kernel_name=}."
    )

  if has_custom_barrier:
    if collective_id is None:
      raise ValueError(
          "collective_id has to be specified when using a custom barrier "
          "(cannot auto-allocate without lowering context)"
      )
  elif collective_id is not None and not allow_collective_id_without_custom_barrier:
    raise ValueError(
        "collective_id has to be unspecified or None when not using a custom"
        " barrier"
    )
  if vmem_limit_bytes is not None and not isinstance(vmem_limit_bytes, int):
    raise ValueError(
        "vmem_limit_bytes must be an int: provided with a"
        f" {type(vmem_limit_bytes)}."
    )
  if has_sc_func:
    if tiling is Tiling.SPARSE_CORE and has_tc_func:
      raise ValueError(
          "Tiling.SPARSE_CORE is not supported for kernels with TensorCore"
          " subkernels."
      )
    # TODO(rdyro): Remove once XLA propagates scoped_memory_configs onto the
    # outer async-start.
    if has_tc_func and vmem_limit_bytes is not None:
      raise NotImplementedError(
          "vmem_limit_bytes= is not yet supported for mixed TensorCore and"
          " SparseCore kernels."
      )
    sparse_core_config = SparseCoreConfig(
        tiling=tiling if tiling is not None else Tiling.COMPACT,
        opt_level=opt_level,
        active_core_count=active_core_count,
    )
  else:
    if tiling is not None:
      raise ValueError(
          "explicit tiling is only supported for SparseCore kernels."
      )
    if opt_level is not None:
      raise ValueError(
          "explicit opt_level is only supported for SparseCore kernels."
      )
    sparse_core_config = None
  return CustomCallBackendConfig(
      lowered_module_asm,
      lowered_module_asm_version,
      has_communication,
      collective_id,
      cost_estimate,
      needs_hlo_passes,
      needs_layout_passes,
      vmem_limit_bytes,
      flags,
      allow_input_fusion,
      serialization_format,
      internal_scratch_in_bytes,
      output_memory_spaces,
      disable_bounds_checks,
      disable_semaphore_checks,
      input_memory_spaces=input_memory_spaces,
      skip_device_barrier=skip_device_barrier,
      shape_invariant_numerics=shape_invariant_numerics,
      sparse_core_config=sparse_core_config,
      debug_locations=debug_locations,
      is_mixed_tc_sc=has_tc_func and has_sc_func,
  )


def lower_module_to_custom_call(
    ctx: mlir.LoweringRuleContext,
    *in_nodes: ir.Value,
    module: ir.Module,
    out_type: Any,
    kernel_name: str,
    cost_estimate: CostEstimate | None,
    vmem_limit_bytes: int | None,
    flags: dict[str, bool | int | float] | None,
    allow_input_fusion: Sequence[bool] | None,
    input_output_aliases: tuple[tuple[int, int], ...],
    internal_scratch_in_bytes: int | None,
    collective_id: int | None = None,
    collective_id_tag: Hashable | None = None,
    has_side_effects: bool | TpuSideEffectType = False,
    serialization_format: int | None,
    output_memory_spaces: tuple[MemorySpace | None, ...] | None,
    disable_bounds_checks: bool = False,
    disable_semaphore_checks: bool = False,
    input_memory_spaces: tuple[MemorySpace | None, ...] | None,
    metadata: Any | None = None,
    skip_device_barrier: bool = False,
    allow_collective_id_without_custom_barrier: bool = False,
    shape_invariant_numerics: bool = False,
    needs_layout_passes: bool | None = None,
    tiling: Tiling | None = None,
    opt_level: OptLevel | None = None,
) -> Sequence[ir.Value]:
  if isinstance(has_side_effects, bool):
    has_side_effects = (
        TpuSideEffectType.PURE
        if not has_side_effects
        else TpuSideEffectType.SIDE_EFFECTING
    )
  config = _lower_to_custom_call_config(
      module,
      vmem_limit_bytes=vmem_limit_bytes,
      cost_estimate=cost_estimate,
      flags=flags,
      allow_input_fusion=allow_input_fusion,
      internal_scratch_in_bytes=internal_scratch_in_bytes,
      collective_id=collective_id,
      collective_id_tag=collective_id_tag,
      serialization_format=serialization_format,
      output_memory_spaces=output_memory_spaces,
      ir_version=get_ir_version(ctx),
      disable_bounds_checks=disable_bounds_checks,
      disable_semaphore_checks=disable_semaphore_checks,
      input_memory_spaces=input_memory_spaces,
      skip_device_barrier=skip_device_barrier,
      allow_collective_id_without_custom_barrier=allow_collective_id_without_custom_barrier,
      shape_invariant_numerics=shape_invariant_numerics,
      needs_layout_passes=needs_layout_passes,
      tiling=tiling,
      opt_level=opt_level,
      ctx=ctx,
  )
  return _tpu_custom_call_lowering(
      ctx,
      *in_nodes,
      config=config,
      has_side_effects=has_side_effects,
      kernel_name=kernel_name,
      out_avals=out_type,
      input_output_aliases=input_output_aliases,
      metadata=metadata,
  )


def as_tpu_kernel(
    module: ir.Module,
    out_type: Any,
    *,
    cost_estimate: CostEstimate | None = None,
    kernel_name: str | None = None,
    vmem_limit_bytes: int | None = None,
    flags: dict[str, bool | int | float] | None = None,
    allow_input_fusion: Sequence[bool] | None = None,
    input_output_aliases: tuple[tuple[int, int], ...] = (),
    internal_scratch_in_bytes: int | None = None,
    collective_id: int | None = None,
    has_side_effects: TpuSideEffectType = TpuSideEffectType.PURE,
    serialization_format: int | None = 1,
    output_memory_spaces: tuple[MemorySpace | None, ...] | None = None,
    disable_bounds_checks: bool = False,
    disable_semaphore_checks: bool = False,
    input_memory_spaces: tuple[MemorySpace | None, ...] | None = None,
    shape_invariant_numerics: bool = False,
    needs_layout_passes: bool | None = None,
    metadata: Any | None = None,
    tiling: Tiling | None = None,
    _ir_version: int | None = None,
    opt_level: OptLevel | None = None,
) -> Callable[..., Any]:
  """Turns an MLIR Mosaic kernel into a JAX-compatible function."""
  config = _lower_to_custom_call_config(
      module,
      vmem_limit_bytes=vmem_limit_bytes,
      cost_estimate=cost_estimate,
      flags=flags,
      allow_input_fusion=allow_input_fusion,
      internal_scratch_in_bytes=internal_scratch_in_bytes,
      collective_id=collective_id,
      serialization_format=serialization_format,
      output_memory_spaces=output_memory_spaces,
      disable_bounds_checks=disable_bounds_checks,
      disable_semaphore_checks=disable_semaphore_checks,
      input_memory_spaces=input_memory_spaces,
      shape_invariant_numerics=shape_invariant_numerics,
      needs_layout_passes=needs_layout_passes,
      ir_version=_ir_version,
      tiling=tiling,
      opt_level=opt_level,
  )
  return _as_jax_callable(
      config,
      has_side_effects,
      out_type,
      kernel_name=kernel_name,
      input_output_aliases=input_output_aliases,
      metadata=metadata,
  )


def lowered_as_tpu_kernel(
    lowered_module: ir.Module,
    out_type: Any,
    *,
    collective_id: int | None = None,
    cost_estimate: CostEstimate | None = None,
    needs_hlo_passes: bool = False,
    needs_layout_passes: bool = False,
    has_communication: bool = False,
    has_side_effects: bool | TpuSideEffectType = False,
    has_custom_barrier: bool = False,
    kernel_name: str | None = None,
    vmem_limit_bytes: int | None = None,
    flags: dict[str, bool | int | float] | None = None,
    allow_input_fusion: Sequence[bool] | None = None,
    input_output_aliases: tuple[tuple[int, int], ...] = (),
    serialization_format: int | None = 1,
    internal_scratch_in_bytes: int | None = None,
    disable_bounds_checks: bool = False,
    disable_semaphore_checks: bool = False,
    metadata: Any | None = None,
    allow_collective_id_without_custom_barrier: bool = False,
    tiling: Tiling | None = None,
    opt_level: OptLevel | None = None,
) -> Callable[..., Any]:
  seen_core_types = _get_core_types(lowered_module)
  has_tc_func = _TC_CORE_TYPE in seen_core_types
  has_sc_func = bool(_SC_CORE_TYPES & seen_core_types)
  ctx = lowered_module.context
  with ctx, lowered_module.operation.location as _:
    module_op = lowered_module.operation.clone(ip=False)
    # Temporarily allow unregistered dialects for serialization.
    prev_allow_unregistered_dialects = ctx.allow_unregistered_dialects
    ctx.allow_unregistered_dialects = True
    # We hardcode a specific version both here and below, since this path is
    # only used by some internal tests that don't need serialization, but we do
    # need a concrete version on the module.
    current_ir_version = 24
    try:
      pipeline = PassManager.parse(
          "builtin.module(mosaic-serde{serialize=true"
          f" target-version={current_ir_version}}})"
      )
      pipeline.enable_verifier(config.enable_checks.value)
      pipeline.run(module_op)
    finally:
      ctx.allow_unregistered_dialects = prev_allow_unregistered_dialects
    bytecode_buffer = io.BytesIO()
    module_op.write_bytecode(bytecode_buffer, desired_version=0)
    lowered_module_asm = bytecode_buffer.getvalue()

  if isinstance(has_side_effects, bool):
    has_side_effects = (
        TpuSideEffectType.PURE
        if not has_side_effects
        else TpuSideEffectType.DATAFLOW_SIDE_EFFECTING
    )
  custom_call_config = _lowered_to_custom_call_config(
      lowered_module_asm,
      lowered_module_asm_version=current_ir_version,
      vmem_limit_bytes=vmem_limit_bytes,
      cost_estimate=cost_estimate,
      flags=flags,
      allow_input_fusion=allow_input_fusion,
      internal_scratch_in_bytes=internal_scratch_in_bytes,
      collective_id=collective_id,
      has_tc_func=has_tc_func,
      has_sc_func=has_sc_func,
      serialization_format=serialization_format,
      has_custom_barrier=has_custom_barrier,
      has_communication=has_communication,
      needs_hlo_passes=needs_hlo_passes,
      needs_layout_passes=needs_layout_passes,
      disable_bounds_checks=disable_bounds_checks,
      disable_semaphore_checks=disable_semaphore_checks,
      allow_collective_id_without_custom_barrier=allow_collective_id_without_custom_barrier,
      tiling=tiling,
      opt_level=opt_level,
      kernel_name=kernel_name,
  )
  return _as_jax_callable(
      custom_call_config,
      has_side_effects,
      out_type,
      kernel_name=kernel_name,
      input_output_aliases=input_output_aliases,
      metadata=metadata,
  )


def _as_jax_callable(
    config: CustomCallBackendConfig,
    has_side_effects: TpuSideEffectType,
    out_type: Any,
    *,
    kernel_name: str | None,
    input_output_aliases: tuple[tuple[int, int], ...],
    metadata: Any | None,
) -> Callable[..., Any]:
  unpack = False
  if not isinstance(out_type, collections.abc.Iterable):
    out_type = (out_type,)
    unpack = True
  out_avals = tuple(ty if isinstance(ty, core.ShapedArray) else
                    core.typeof(ty) for ty in out_type)

  # We use jax.jit to make sure we hit the fast compilation cache.
  def apply_kernel(*args):
    result = tpu_custom_call_p.bind(
        *args,
        config=config,
        has_side_effects=has_side_effects,
        kernel_name=kernel_name,
        out_avals=out_avals,
        input_output_aliases=input_output_aliases,
        metadata=metadata,
    )
    return result[0] if unpack else result

  return api.jit(apply_kernel)
