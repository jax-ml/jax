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

"""Module for lowering JAX to Mosaic-compatible MLIR dialects."""
from __future__ import annotations

from collections.abc import Callable, Collection, Hashable, Mapping, Sequence
import contextlib
import dataclasses
import functools
import math
import string
from typing import Any, Literal, TYPE_CHECKING, cast

from jax._src import ad_util
from jax._src import api
from jax._src import api_util
from jax._src import checkify
from jax._src import config
from jax._src import core as jax_core
from jax._src import custom_derivatives
from jax._src import debugging
from jax._src import dtypes
from jax._src import flattree as ft
from jax._src import lax
from jax._src import mesh as mesh_lib
from jax._src import numpy as jnp
from jax._src import pjit
from jax._src import random as jax_random
from jax._src import source_info_util
from jax._src import state
from jax._src import tpu_custom_call
from jax._src import traceback_util
from jax._src import tree_util
from jax._src import util
from jax._src import xla_bridge
from jax._src.cloud_tpu_init import is_libtpu_at_least
from jax._src.export import shape_poly
from jax._src.export._export import export
from jax._src.interpreters import mlir
from jax._src.interpreters import partial_eval as pe
from jax._src.lax import ann
from jax._src.lax import control_flow
from jax._src.lax import lax as lax_internal
from jax._src.lax.control_flow import BranchesPlatforms
from jax._src.lib import jax_mlir_ext
from jax._src.lib import xla_client
from jax._src.lib.mlir import ir
from jax._src.lib.mlir.dialects import arith
from jax._src.lib.mlir.dialects import cf
from jax._src.lib.mlir.dialects import func
from jax._src.lib.mlir.dialects import math as mlir_math
from jax._src.lib.mlir.dialects import memref
from jax._src.lib.mlir.dialects import scf
from jax._src.lib.mlir.dialects import vector
from jax._src.pallas import core as pallas_core
from jax._src.pallas import primitives
from jax._src.pallas import utils as pallas_utils
from jax._src.pallas.fuser import custom_fusion_lib
from jax._src.pallas.mosaic import core as tpu_core
from jax._src.pallas.mosaic import error_handling
from jax._src.pallas.mosaic import primitives as tpu_primitives
from jax._src.pallas.mosaic import random as pl_random
from jax._src.pallas.mosaic import sc_core
from jax._src.pallas.mosaic import tpu_info
from jax._src.random import prng
from jax._src.random import threefry2x32
from jax._src.state import indexing
from jax._src.state import primitives as state_primitives
from jax._src.state import types as state_types
from jax._src.typing import Array, DTypeLike
from jax._src.util import foreach
from jax._src.util import safe_map
from jax._src.util import safe_zip
from jax._src.util import split_list
from jax.experimental.mosaic.dialects import tpu
import numpy as np

NDIndexer = indexing.NDIndexer
AnyMemorySpace = (
    pallas_core.MemorySpace
    | tpu_core.MemorySpace
    | pallas_core.CoreMemorySpace
    | jax_core.MemorySpace
)
TPUMemorySpace = (
    tpu_core.MemorySpace
    | pallas_core.CoreMemorySpace
    | Literal[pallas_core.MemorySpace.ANY]
    | Literal[jax_core.MemorySpace.Host]
)
VMEM = tpu_core.MemorySpace.VMEM
SMEM = tpu_core.MemorySpace.SMEM
HBM = tpu_core.MemorySpace.HBM
HOST = jax_core.MemorySpace.Host
SEMAPHORE = tpu_core.MemorySpace.SEMAPHORE
ANY = pallas_core.MemorySpace.ANY
# Booleans are stored as the following type in memrefs.
BOOL_MEMREF_TYPE = np.dtype('int32')
INT8_BOOL_MEMREF_TYPE = np.dtype('int8')


def get_bool_memref_type(
    kernel_type: tpu_core.CoreType | None, forward_compatible: bool
) -> np.dtype:
  if (kernel_type is tpu_core.CoreType.TC and not forward_compatible
      and is_libtpu_at_least("0.0.56") and tpu_info.is_tpu_device()
      and tpu_info.get_tpu_info().generation >= 6):
    return INT8_BOOL_MEMREF_TYPE
  return BOOL_MEMREF_TYPE

type ShapedAbstractValue = pallas_utils.ShapedAbstractValue

# The value interpreted as a dynamic dimension by MLIR.
MLIR_DYNAMIC = -9223372036854775808

# TODO(mvoz): Find a way to make this a contract we can share with the
# export specialization step in XLA export.
DIM_UPPER_BOUND = np.iinfo(np.int32).max
DIM_LOWER_BOUND = -128

partial = functools.partial
map, unsafe_map = safe_map, map
zip, unsafe_zip = safe_zip, zip

# Extended types that should not be converted to physical types in lowering.
PHYSICAL_EXTENDED_DTYPES = {pallas_core.semaphore_dtype}

_dma_unflatten = tpu_primitives._dma_unflatten
_get_ref_and_transforms = tpu_primitives._get_ref_and_transforms
_dma_tree_leaves = tpu_primitives._dma_tree_leaves


# TODO(slebedev): Make this a TypeIs function, once we migrate to Pyrefly.
def should_physicalize_dtype(dtype: DTypeLike) -> bool:
  """Returns whether a dtype should be lowered to a physical type."""
  return (
      jnp.issubdtype(dtype, dtypes.extended) and
      not any(jnp.issubdtype(dtype, t) for t in PHYSICAL_EXTENDED_DTYPES)
  )


def _maybe_physicalize_block_shape(aval, block_shape):
  if should_physicalize_dtype(aval.dtype):
    physical_element_aval = jax_core.physical_element_aval(aval.dtype)
    block_shape += physical_element_aval.shape
  return block_shape


# Note - On Export Placeholders
#
# Since the vector dialect used by Mosaic does not support dynamic shapes,
# we replace all top-level symbolic dimensions with placeholder
# constants (between max(int32) - 128 and max(int32)) and we keep a
# mapping from the placeholder constants to SHLO functions that encode
# the symbolic dimension expression, as a function of the dimension
# variables.
#
# The calling convention of the produced MLIR module is the same as
# regular mosaic module, except we add on two new attributes to the custom call
# *per* intermediary placeholder dimension.
#
# The attributes are:
#
# tpu.dynamic_dimension_mapping_indices_<placeholder>
# tpu.dynamic_dimension_mapping_module_<placeholder>
#
# This first attribute is an array of dictionaries that has the index of
# the operand index and the specific dimension index within that operand,
# that are used to compute the symbolic dimension expression.
# The second attribute is the MLIR module that contains the SHLO functions that
# compute the symbolic dimension expression for the placeholder.


class LoweringDynamicShapeEnv:

  def __init__(self):
    self.dim_expr_to_placeholder: dict[shape_poly._DimExpr, Any] = {}
    self.placeholder_to_dim_expr: dict[Any, shape_poly._DimExpr] = {}

  def snapshot(self) -> frozenset[tuple[shape_poly._DimExpr, Any]]:
    return frozenset(self.dim_expr_to_placeholder.items())

  def to_placeholder(self, dim_expr: Any) -> ir.Value:
    if jax_core.is_constant_dim(dim_expr):
      # avoid ints, these are not dynamic
      return dim_expr
    if dim_expr not in self.dim_expr_to_placeholder:
      next_val = DIM_UPPER_BOUND - len(self.dim_expr_to_placeholder)
      if next_val < DIM_LOWER_BOUND:
        # In practice, even with the largest of programs, we see rarely see
        # anything even close to this limit. It is arbitrary, and can be safely
        # increased if needed.
        raise ValueError(
            "Too many dynamic shapes in the input. Mosaic currently only"
            " supports up to 128 dynamic dimension values."
        )
      self.dim_expr_to_placeholder[dim_expr] = next_val
      # Reverse mapping - this is consumed to generate a table that is either
      # input<>placeholder or intermediary computation<>placeholder.
      self.placeholder_to_dim_expr[next_val] = dim_expr
    return self.dim_expr_to_placeholder[dim_expr]


DynamicShapeReplacementFn = Callable[
    [tuple[jax_core.DimSize, ...]], tuple[int, ...]
]


@dataclasses.dataclass
class LoweringContext:
  grid_sizes: tuple[int, ...]  # Includes both user and vmap axes.
  grid_names: tuple[Hashable, ...] | None
  vmapped_dims: tuple[int, ...]  # Indices of vmapped grid dimensions.
  user_grid_indices: Sequence[ir.Value] | None
  block_shapes: Sequence[tuple[int | pallas_core.Squeezed, ...] | None]
  name_stack: source_info_util.NameStack
  jax_mesh_context: pallas_utils.MeshInfo | None
  kernel_type: tpu_core.CoreType
  traceback_caches: mlir.TracebackCaches
  forward_compatible: bool
  backend: xla_client.Client | None
  dynamic_shape_replacement_fn: DynamicShapeReplacementFn
  lowering_cache: dict[PallasLoweringCacheKey, func.FuncOp]
  # Accumulator offsets for each MXU, in units of MXU entries.
  accumulator_offsets: list[int] | None = None
  dynamic_shape_env: LoweringDynamicShapeEnv | None = None
  needs_layout_passes: bool = False
  fuse_transposed_lhs_in_matmul: bool = False
  core_axis_names: tuple[Hashable, ...] = ()
  ir_version: int | None = None
  bool_memref_type: np.dtype = BOOL_MEMREF_TYPE

  replace = dataclasses.replace

  @property
  def grid_rank(self):
    return len(self.grid_sizes)

  @contextlib.contextmanager
  def grid_name_context(self):
    # TODO(b/355036977): generalize this across other platforms
    if not self.grid_names:
      yield
      return
    grid_names = tuple(
        n for i, n in enumerate(self.grid_names) if i not in self.vmapped_dims
    )
    valid_grid_sizes = tuple(
        d for i, d in enumerate(self.grid_sizes) if i not in self.vmapped_dims
    )
    grid_env = zip(grid_names, valid_grid_sizes)
    with jax_core.extend_axis_env_nd(grid_env):
      yield

  def get_program_id(self, axis: int) -> ir.Value:
    if self.user_grid_indices is None:
      raise ValueError("program id was requested but no grid was provided.")
    return self.user_grid_indices[axis]

  def get_num_programs(self, axis: int) -> ir.Value:
    vmapped_axes = set(self.vmapped_dims)
    seen_user_axes = 0
    for i in range(self.grid_rank):
      seen_user_axes += int(i not in vmapped_axes)
      if seen_user_axes == axis + 1:
        break
    else:
      raise ValueError(f"Invalid axis {axis} for num_programs")
    return tpu.iteration_bound(i)

  def alloc_accumulator(self, aval: state.AbstractRef) -> AccRef:
    info = tpu_info.get_tpu_info()
    if not info.num_accumulators:
      raise ValueError(
          f"Accumulators are not available on TPU {info.chip_version}"
      )
    # Lazily initialize accumulator offsets. This avoids the dependency on
    # `get_tpu_info()` when creating the `LoweringContext`.
    if self.accumulator_offsets is None:
      self.accumulator_offsets = [0] * info.num_mxus
    assert isinstance(aval.memory_space, tpu_core.AccMemorySpace)
    mxu_id = aval.memory_space.mxu_id
    assert 0 <= mxu_id < len(self.accumulator_offsets)
    base_entry = self.accumulator_offsets[mxu_id]
    num_rows = math.prod(aval.shape[:-1])
    assert num_rows % info.num_sublanes == 0
    assert aval.shape[-1] == info.mxu_column_size
    num_entries = num_rows // info.num_sublanes
    if info.num_accumulators < base_entry + num_entries:
      raise ValueError(
          f"Accumulator space overflow while attempting to allocate ref of "
          f"shape {aval.shape} at offset {base_entry} on MXU "
          f"{mxu_id}. The shape requires {num_entries} entries, but only "
          f"{info.num_accumulators - base_entry} are available. "
          "This is expected behavior when too many accumulators are live at the "
          "same time. If you think this shouldn't happen (i.e. you have tried "
          "to deallocate accumulators that are no longer in use), please "
          "report a bug at "
          "https://github.com/google/jax/issues/new?assignees=bchetioui"
      )
    self.accumulator_offsets[mxu_id] += num_entries
    vregs_per_entry = info.mxu_column_size // info.num_lanes
    return AccRef(
        base_address=base_entry * vregs_per_entry,
        shape=aval.shape,
        dtype=aval.dtype,
        mxu_id=mxu_id,
    )


@dataclasses.dataclass
class PipelinedLoweringContext(LoweringContext):

  @classmethod
  def from_mosaic_grid_mapping(
      cls,
      mgm: MosaicGridMapping,
      jaxpr_indices: Sequence[ir.Value],
      kernel_type: tpu_core.CoreType,
      forward_compatible: bool,
      backend: Any | None,
      dynamic_shape_replacement_fn: DynamicShapeReplacementFn,
      fuse_transposed_lhs_in_matmul: bool,
      lowering_cache: dict[PallasLoweringCacheKey, func.FuncOp],
      dynamic_shape_env: LoweringDynamicShapeEnv | None = None,
      ir_version: int | None = None,
      bool_memref_type: np.dtype = BOOL_MEMREF_TYPE,
  ):
    arg_block_shapes = [
        *mgm.scalar_prefetch_block_shapes,
        *mgm.operand_block_shapes,
        *mgm.scratch_block_shapes,
    ]
    if mgm.grid_names is not None:
      core_axis_names = tuple(
          n
          for i, (n, s) in enumerate(
              zip(mgm.grid_names, mgm._dimension_semantics)
          )
          if n is not None and i not in mgm.vmapped_dims and s != "arbitrary"
      )
    else:
      core_axis_names = ()
    return cls(
        grid_sizes=cast(tuple[int, ...], mgm.grid),
        grid_names=mgm.grid_names,
        vmapped_dims=mgm.vmapped_dims,
        user_grid_indices=jaxpr_indices,
        block_shapes=arg_block_shapes,
        name_stack=source_info_util.NameStack(),
        jax_mesh_context=mgm.mesh_info,
        kernel_type=kernel_type,
        traceback_caches=mlir.TracebackCaches(),
        forward_compatible=forward_compatible,
        backend=backend,
        dynamic_shape_replacement_fn=dynamic_shape_replacement_fn,
        fuse_transposed_lhs_in_matmul=fuse_transposed_lhs_in_matmul,
        lowering_cache=lowering_cache,
        dynamic_shape_env=dynamic_shape_env,
        core_axis_names=core_axis_names,
        ir_version=ir_version,
        bool_memref_type=bool_memref_type,
    )


@dataclasses.dataclass
class UnpipelinedLoweringContext(LoweringContext):

  @classmethod
  def from_mesh(
      cls,
      mesh_shape: Sequence[tuple[jax_core.AxisName, int]],
      jaxpr: jax_core.Jaxpr,
      jax_mesh: mesh_lib.Mesh | None,
      core_type: tpu_core.CoreType,
      forward_compatible: bool,
      backend: Any | None,
      lowering_cache: dict[PallasLoweringCacheKey, func.FuncOp],
      needs_layout_passes: bool = False,
      mesh_indices: Sequence[ir.Value] = (),
      fuse_transposed_lhs_in_matmul: bool = False,
      ir_version: int | None = None,
      bool_memref_type: np.dtype = BOOL_MEMREF_TYPE,
  ):
    mesh_size = tuple(mesh_shape[i][1] for i in range(len(mesh_shape)))
    mesh_names = tuple(mesh_shape[i][0] for i in range(len(mesh_shape)))
    arg_block_shapes = tuple(
        _maybe_physicalize_block_shape(
            v.aval, v.aval.shape  # pyrefly: ignore[missing-attribute]
        )
        for v in jaxpr.invars
    )
    jax_mesh_context = (
        pallas_utils.MeshInfo.from_mesh(jax_mesh)
        if jax_mesh is not None
        else None
    )
    return cls(
        grid_sizes=mesh_size,
        grid_names=mesh_names,
        vmapped_dims=(),
        user_grid_indices=mesh_indices,
        block_shapes=arg_block_shapes,
        name_stack=source_info_util.NameStack(),
        jax_mesh_context=jax_mesh_context,
        kernel_type=core_type,
        traceback_caches=mlir.TracebackCaches(),
        forward_compatible=forward_compatible,
        backend=backend,
        dynamic_shape_replacement_fn=lambda x: x,
        needs_layout_passes=needs_layout_passes,
        fuse_transposed_lhs_in_matmul=fuse_transposed_lhs_in_matmul,
        lowering_cache=lowering_cache,
        core_axis_names=mesh_names,
        ir_version=ir_version,
        bool_memref_type=bool_memref_type,
    )


def _physical_aval(aval: ShapedAbstractValue) -> ShapedAbstractValue:
  assert isinstance(aval, jax_core.AbstractValue)
  return cast(ShapedAbstractValue, jax_core.physical_aval(aval))


@dataclasses.dataclass(frozen=True)
class PallasLoweringCacheKey:
  """Key used when caching the lowering of an equation."""
  primitive: jax_core.Primitive
  kernel_type: tpu_core.CoreType
  avals_in: tuple[ShapedAbstractValue, ...]
  avals_out: tuple[ShapedAbstractValue, ...]
  params: tuple[tuple[str, Hashable], ...]
  block_shapes: tuple[tuple[int | pallas_core.Squeezed, ...] | None, ...]
  grid_arity: int
  forward_compatible: bool = False
  ir_version: int | None = None
  needs_layout_passes: bool = False
  fuse_transposed_lhs_in_matmul: bool = False
  grid_sizes: tuple[int, ...] = ()
  vmapped_dims: tuple[int, ...] = ()
  grid_names: tuple[Hashable, ...] | None = None
  core_axis_names: tuple[Hashable, ...] = ()
  jax_mesh_context: pallas_utils.MeshInfo | None = None
  dynamic_shape_env: frozenset[tuple[shape_poly._DimExpr, Any]] | None = None
  bool_memref_type: np.dtype = BOOL_MEMREF_TYPE


class UncacheablePrimitiveError(Exception):
  pass


def _emit_detached_func(
    name: str,
    input_types: Sequence[ir.Type],
    output_types: Sequence[ir.Type],
    body_builder: Callable[[list[ir.Value]], Sequence[ir.Value]],
) -> func.FuncOp:
  """Helper to emit a detached FuncOp.

  The function is emitted with an unknown location, so that it does not capture
  the location of the first callsite. Each callsite adds its own location when
  the function is inlined.
  """
  with ir.Location.unknown():
    ftype = ir.FunctionType.get(input_types, output_types)
    func_op = func.FuncOp(name, ftype, ip=False)
    entry_block = func_op.add_entry_block()
    try:
      with ir.InsertionPoint(entry_block):
        outs = body_builder(list(entry_block.arguments))
        func.return_(list(outs))
    except Exception:
      func_op.operation.erase()
      raise
  return func_op


def _emit_pallas_lowering_rule_as_fun(
    ctx: LoweringContext,
    primitive: jax_core.Primitive,
    rule: Callable,
    rule_context: LoweringRuleContext,
    invals: Sequence[ir.Value],
    **params,
) -> func.FuncOp:
  """Emits the contents of a Pallas lowering rule as a detached function."""

  input_types = []
  user_grid_indices = (
      ctx.user_grid_indices
      if primitive in _primitives_needing_grid
      else None
  )
  if user_grid_indices is not None:
    input_types.extend(val.type for val in user_grid_indices)
  input_types.extend(val.type for val in invals)

  output_types = map(rule_context.aval_to_ir_type, rule_context.avals_out)

  func_name = f"_pallas_{primitive.name}"

  def body_builder(block_args: list[ir.Value]) -> list[ir.Value]:
    if user_grid_indices is not None:
      grid_arity = len(user_grid_indices)
      grid_args = block_args[:grid_arity]
      rule_args = block_args[grid_arity:]
    else:
      grid_args = None
      rule_args = block_args
    sub_ctx = rule_context.replace(
        lowering_context=ctx.replace(
            user_grid_indices=grid_args,
            name_stack=source_info_util.NameStack(),
        ),
    )
    outs = rule(sub_ctx, *rule_args, **params)

    flat_outs = list(outs) if primitive.multiple_results else [outs]
    flat_outs = [_ensure_valid_argument(x, aval)
                 for x, aval in zip(flat_outs, rule_context.avals_out)]

    if any(not isinstance(x, ir.Value) for x in flat_outs):
      # TODO(phawkins): this is probably from KeyScalarBundle primarily. Handle
      # this case and remove the exception.
      raise UncacheablePrimitiveError("Lowering rule returned non-ir.Value")
    # Pyrefly can't tell that flat_outs is a list[ir.Value].
    return flat_outs  # pyrefly: ignore[bad-return]

  return _emit_detached_func(func_name, input_types, output_types, body_builder)


@dataclasses.dataclass
class LoweringRuleContext:
  lowering_context: LoweringContext
  avals_in: Sequence[ShapedAbstractValue]
  avals_out: Sequence[ShapedAbstractValue]
  block_shapes: Sequence[tuple[int | pallas_core.Squeezed, ...] | None]

  replace = dataclasses.replace

  @property
  def forward_compatible(self):
    return self.lowering_context.forward_compatible

  def is_libtpu_at_least(self, version_str: str) -> bool:
    return is_libtpu_at_least(version_str)

  @property
  def bool_memref_type(self) -> np.dtype:
    return self.lowering_context.bool_memref_type

  def aval_to_ir_type(
      self,
      aval,
      *,
      shape=None,
      memory_space=None,
      is_kernel_boundary=False,
      allow_extended_types=True,
  ):
    return aval_to_ir_type(
        self.lowering_context.dynamic_shape_replacement_fn,
        aval,
        shape=shape,
        memory_space=memory_space,
        is_kernel_boundary=is_kernel_boundary,
        allow_extended_types=allow_extended_types,
        kernel_type=self.lowering_context.kernel_type,
        bool_memref_type=self.lowering_context.bool_memref_type,
    )


def _memory_space_to_mosaic_attribute(
    memory_space: AnyMemorySpace | None,
    kernel_type: tpu_core.CoreType,
) -> ir.Attribute:
  tpu_memory_space = tpu_core.memory_space_to_tpu_memory_space(
      memory_space, kernel_type
  )
  match tpu_memory_space:
    case pallas_core.MemorySpace.ANY:
      return ir.Attribute.parse("#tpu.memory_space<any>")
    case tpu_core.MemorySpace() as ms:
      return ir.Attribute.parse(f"#tpu.memory_space<{ms}>")
    case pallas_core.CoreMemorySpace() as cms:
      return ir.Attribute.parse(
          f"#tpu.memory_space<{cms.memory_space}, {cms.mesh.core_type}>"
      )
    case jax_core.MemorySpace.Host:
      return ir.Attribute.parse("#tpu.memory_space<host>")
    case _:
      raise NotImplementedError(f"Invalid memory space: {tpu_memory_space!r}")


def _dtype_to_ir_type(dtype: DTypeLike,
                      is_kernel_boundary: bool = False,
                      bool_memref_type: np.dtype = BOOL_MEMREF_TYPE) -> ir.Type:
  if jnp.issubdtype(dtype, pallas_core.semaphore_dtype):
    if jnp.issubdtype(dtype, tpu_core.dma_semaphore):
      return ir.Type.parse("!tpu.dma_semaphore")
    elif jnp.issubdtype(dtype, pallas_core.semaphore):
      return ir.Type.parse("!tpu.semaphore")
    elif jnp.issubdtype(dtype, pallas_core.barrier_semaphore):
      return ir.Type.parse("!tpu.semaphore")
    else:
      raise NotImplementedError
  if jnp.issubdtype(dtype, dtypes.extended):
    raise NotImplementedError(f"Extended dtype {dtype} is unsupported.")
  if is_kernel_boundary and jnp.issubdtype(dtype, jnp.bool):
    dtype = bool_memref_type
  # TODO(justinfu): Remove after mosaic supports unsigned types.
  # This conversion makes mosaic interpret all unsigned types as signed types.
  type = mlir.dtype_to_ir_type(jnp.dtype(dtype))
  if isinstance(type, ir.IntegerType):
    return ir.IntegerType.get_signless(type.width)
  else:
    return type


def aval_to_ir_type(
    dynamic_shape_replacement_fn: DynamicShapeReplacementFn,
    aval,
    *,
    shape=None,
    memory_space: AnyMemorySpace | None = None,
    is_kernel_boundary: bool = False,
    allow_extended_types: bool = True,
    kernel_type: tpu_core.CoreType,
    bool_memref_type: np.dtype = BOOL_MEMREF_TYPE,
):
  if isinstance(aval, pallas_core.AbstractRefUnion):
    raise NotImplementedError(
        "RefUnion is not supported in `scratch_shapes` or `scratch_types` on"
        " TPU; use `pl.run_scoped` instead."
    )
  if allow_extended_types and should_physicalize_dtype(aval.dtype):
    if isinstance(aval, state.AbstractRef):
      # pyrefly: ignore[bad-argument-type]
      inner_aval = _physical_aval(aval.inner_aval)
      physical_aval = aval.update(inner_aval=inner_aval)
    else:
      physical_aval = _physical_aval(aval)
    if shape is not None:
      shape = jax_core.physical_shape(shape, aval.dtype)
    return aval_to_ir_type(
        dynamic_shape_replacement_fn,
        aval=physical_aval,
        shape=shape,
        memory_space=memory_space,
        is_kernel_boundary=is_kernel_boundary,
        allow_extended_types=False,
        kernel_type=kernel_type,
        bool_memref_type=bool_memref_type,
    )
  if isinstance(aval, tpu_core.AbstractSemaphore):
    if aval.sem_type is tpu_core.SemaphoreType.DMA:
      sem_type = ir.Type.parse("!tpu.dma_semaphore")
    elif aval.sem_type is tpu_core.SemaphoreType.REGULAR:
      sem_type = ir.Type.parse("!tpu.semaphore")
    elif aval.sem_type is tpu_core.SemaphoreType.BARRIER:
      sem_type = ir.Type.parse("!tpu.semaphore")
    else:
      raise ValueError(f"Cannot allocate {aval.sem_type}.")
    memspace = _memory_space_to_mosaic_attribute(SEMAPHORE, kernel_type)
    return ir.MemRefType.get((), sem_type, memory_space=memspace)
  if isinstance(aval, state.AbstractRef):
    if shape is None:
      shape = aval.shape
    if memory_space is None:
      memory_space = aval.memory_space
    memspace = _memory_space_to_mosaic_attribute(memory_space, kernel_type)
    shape = dynamic_shape_replacement_fn(shape)
    return ir.MemRefType.get(shape,
      _dtype_to_ir_type(
          aval.dtype, is_kernel_boundary=True, bool_memref_type=bool_memref_type),
      memory_space=memspace)
  if isinstance(aval, jax_core.ShapedArray):
    if shape is None:
      shape = aval.shape
    if not shape:
      return _dtype_to_ir_type(
          aval.dtype, is_kernel_boundary=is_kernel_boundary,
          bool_memref_type=bool_memref_type)
    shape = dynamic_shape_replacement_fn(shape)
    return ir.VectorType.get(
        dynamic_shape_replacement_fn(shape),
        _dtype_to_ir_type(
            aval.dtype, is_kernel_boundary=is_kernel_boundary,
            bool_memref_type=bool_memref_type))
  raise NotImplementedError(aval)


def ir_constant(x: Any, mlir_type: ir.Type | None = None) -> ir.Value:
  if mlir_type is None:
    dtype = getattr(x, "dtype", None)
    if dtype is None:
      if isinstance(x, bool):
        mlir_type = ir.IntegerType.get_signless(1)
      elif isinstance(x, int):
        mlir_type = ir.IntegerType.get_signless(32)
      elif isinstance(x, float):
        mlir_type = ir.F32Type.get()
      else:
        raise ValueError(f"Cannot determine dtype for {x}")
    else:
      mlir_type = _dtype_to_ir_type(dtype)
  if isinstance(x, (bool, int, float)):
    return jax_mlir_ext.arith_constant(x, mlir_type)
  if jnp.issubdtype(x.dtype, np.integer):
    return jax_mlir_ext.arith_constant(int(x), mlir_type)
  elif jnp.issubdtype(x.dtype, jnp.floating):
    return jax_mlir_ext.arith_constant(float(x), mlir_type)
  elif x.dtype == jnp.bool_:
    return jax_mlir_ext.arith_constant(bool(x), mlir_type)
  raise NotImplementedError(x.dtype)


lowering_rules: dict[tpu_core.CoreType, dict[jax_core.Primitive, Callable]]
lowering_rules = {kernel_type: {} for kernel_type in tpu_core.CoreType}
skip_mlir_conversions = set()

# TODO(phawkins): currently we are excluding higher-order primitives other
# than jit_p because we have not yet taught them to propagate the implicit
# grid arguments.
_uncacheable_primitives: set[jax_core.Primitive] = {
    lax.while_p,
    lax.scan_p,
    lax.cond_p,
    primitives.run_scoped_p,
    custom_derivatives.custom_jvp_call_p,
    custom_derivatives.custom_vjp_call_p,
    primitives.num_programs_p,
}

# Primitives that need access to the user grid during their lowering.
_primitives_needing_grid: set[jax_core.Primitive] = {
    primitives.semaphore_signal_p,
    tpu_primitives.dma_start_p,
    tpu_primitives.dma_wait_p,
    primitives.program_id_p,
    lax.axis_index_p,
    pjit.jit_p,
    jax_core.eval_jaxpr_p,
    custom_fusion_lib.custom_fusion_p,
}


def _is_acc_aval(aval: Any) -> bool:
  return isinstance(aval, state.AbstractRef) and isinstance(
      aval.memory_space, tpu_core.AccMemorySpace
  )


def _is_cacheable_eqn(eqn: jax_core.JaxprEqn) -> bool:
  if eqn.primitive is pjit.jit_p:
    return _is_cacheable_jaxpr(eqn.params["jaxpr"])
  # Currently we cannot cache eval_jaxpr_p or custom_fusion_p when a pltpu.ACC
  # ref is created internally (or when the sub-jaxpr contains other uncacheable
  # ops), so for the time-being we exclude those cases.
  if eqn.primitive is jax_core.eval_jaxpr_p:
    return _is_cacheable_jaxpr(eqn.params["call_jaxpr"])
  if eqn.primitive is custom_fusion_lib.custom_fusion_p:
    jaxpr = eqn.params["pallas_jaxpr"]
    if jaxpr is None:
      jaxpr = eqn.params["jaxpr"]
    return _is_cacheable_jaxpr(jaxpr)
  return eqn.primitive not in _uncacheable_primitives and not any(
      _is_acc_aval(v.aval) for v in eqn.outvars
  )


@util.weakref_lru_cache(trace_context_in_key=False)
def _is_cacheable_jaxpr(jaxpr: jax_core.Jaxpr) -> bool:
  """Returns whether a sub-jaxpr can be lowered into a cached FuncOp."""
  return not jaxpr.constvars and all(
      _is_cacheable_eqn(eqn) for eqn in jaxpr.eqns
  )


def register_lowering_rule(
    prim: jax_core.Primitive,
    *,
    kernel_types: Collection[tpu_core.CoreType] = (tpu_core.CoreType.TC,),
    ensure_mlir_values: bool = True,
) -> Callable[..., Any]:
  def decorator[T: Callable[..., Any]](rule: T) -> T:
    for kernel_type in kernel_types:
      lowering_rules[kernel_type][prim] = rule
      if not ensure_mlir_values:
        skip_mlir_conversions.add((prim, kernel_type))
    return rule

  return decorator


def _get_aval_physical_dtype_shape(aval):
  if should_physicalize_dtype(aval.dtype):
    physical_aval = _physical_aval(aval)
    return physical_aval.shape[len(aval.shape) :]
  else:
    return ()


def _canonicalize_dimension_semantic(
    dimension_semantic: tpu_core.DimensionSemantics,
) -> tpu_core.LiteralDimensionSemantics:
  if isinstance(dimension_semantic, tpu_core.GridDimensionSemantics):
    return cast(tpu_core.LiteralDimensionSemantics, dimension_semantic.value)
  return dimension_semantic


@dataclasses.dataclass(init=False)
class MosaicGridMapping:
  grid: pallas_core.GridMappingGrid | None
  grid_names: tuple[Hashable, ...] | None
  jaxpr: jax_core.Jaxpr
  block_mappings: tuple[pallas_core.BlockMapping, ...]
  vmapped_dims: tuple[int, ...]
  scalar_prefetch_types: tuple[ir.Type, ...]
  operand_types: tuple[ir.Type, ...]
  scratch_types: tuple[ir.Type, ...]
  grid_types: tuple[ir.Type, ...]
  scalar_prefetch_block_shapes: tuple[tuple[int, ...], ...]
  operand_block_shapes: tuple[tuple[int | pallas_core.Squeezed, ...], ...]
  scratch_block_shapes: tuple[tuple[int, ...] | None, ...]
  mesh_info: pallas_utils.MeshInfo | None
  get_grid_indices: Callable[..., Any]

  def __init__(
      self,
      jaxpr: jax_core.Jaxpr,
      grid_mapping: pallas_core.GridMapping,
      dimension_semantics: Sequence[tpu_core.DimensionSemantics] | None,
      mesh: mesh_lib.Mesh | None,
      dynamic_shape_replacement_fn: DynamicShapeReplacementFn,
      kernel_type: tpu_core.CoreType,
      bool_memref_type: np.dtype = BOOL_MEMREF_TYPE,
  ):
    self.grid = grid_mapping.grid
    self.grid_names = grid_mapping.grid_names
    self.jaxpr = jaxpr
    self.block_mappings = grid_mapping.block_mappings
    self.vmapped_dims = grid_mapping.vmapped_dims
    # TODO(mvoz): Generalize to not need this
    user_grid = tuple(
        g for i, g in enumerate(self.grid) if i not in self.vmapped_dims
    )
    if dimension_semantics is None:
      dimension_semantics = ("arbitrary",) * len(user_grid)
    dimension_semantics: tuple[str, ...] = tuple(
        _canonicalize_dimension_semantic(s) for s in dimension_semantics
    )
    if len(user_grid) != len(dimension_semantics):
      raise ValueError(
          "Length of grid does not match length of dimension semantics."
          f" len(grid)={len(user_grid)}, {len(dimension_semantics)=}"
      )
    assert len(self.vmapped_dims) + len(dimension_semantics) == len(
        self.grid
    ), (
        f"Misconfigured grid: {self.vmapped_dims=}, {dimension_semantics=},"
        f" {self.grid=}"
    )
    # dimension_semantics is user provided and won't take into account vmap
    # dimensions. Here we add in parallel dimensions for the vmaps.
    semantics_iter = iter(dimension_semantics)
    self._dimension_semantics = tuple(
        next(semantics_iter) if i not in self.vmapped_dims else "parallel"
        for i in range(len(self.grid))
    )

    _get_arg_type = functools.partial(
        aval_to_ir_type, dynamic_shape_replacement_fn, kernel_type=kernel_type,
        bool_memref_type=bool_memref_type,
    )

    in_avals = [
        cast(ShapedAbstractValue, invar.aval) for invar in self.jaxpr.invars
    ]
    # jaxpr has signature [*scalar_prefetch, *consts, *in_ops, *out_ops, *scratch]
    scalar_prefetch_avals = in_avals[grid_mapping.slice_index_ops]
    operand_avals = in_avals[grid_mapping.slice_block_ops]
    scratch_avals = in_avals[grid_mapping.slice_scratch_ops]
    self.scalar_prefetch_types = tuple(
        _get_arg_type(aval) for aval in scalar_prefetch_avals
    )
    scalar_prefetch_block_shapes = tuple(
        aval.shape for aval in scalar_prefetch_avals)
    self.scalar_prefetch_block_shapes = tuple(
        map(_maybe_physicalize_block_shape, scalar_prefetch_avals,
            scalar_prefetch_block_shapes))
    operands_types = []
    operand_block_shapes = []
    for aval, bm in zip(operand_avals, self.block_mappings):
      shape = pallas_core._get_block_shape(bm.block_shape)
      # Keep around squeezed as a sentinel for the lowering rules.
      block_shape = tuple(
          pallas_core.squeezed
          if isinstance(b, pallas_core.Squeezed)
          else pallas_core._get_block_dim_size(b)
          for b in bm.block_shape
      )
      block_shape = _maybe_physicalize_block_shape(aval, block_shape)
      operands_types.append(_get_arg_type(aval, shape=shape))
      operand_block_shapes.append(block_shape)
    self.operand_types = tuple(operands_types)
    self.operand_block_shapes = tuple(operand_block_shapes)
    self.scratch_types = tuple(_get_arg_type(aval) for aval in scratch_avals)
    self.scratch_block_shapes = tuple(
        aval.shape if not isinstance(aval, tpu_core.AbstractSemaphore) else None
        for aval in scratch_avals
    )
    self.grid_types = (_get_arg_type(pallas_core.index_map_grid_aval),) * len(
        self.grid
    )

    self._prepare_mesh_info(mesh)

    if grid_mapping.get_grid_indices is None:
      # Avoid using self.vmapped_dims within the function, since doing so will
      # introduce a self->_get_grid_indices->self reference cycle that means
      # MosaicGridMapping instances can only ever be deleted by GC, rather than
      # by their reference counts going to 0.
      vmapped_dims = self.vmapped_dims
      def _get_grid_indices(indices, maybe_include_mapped_dims: bool):
        if maybe_include_mapped_dims:
          return indices
        return tuple(
            idx for i, idx in enumerate(indices) if i not in vmapped_dims
        )

      self.get_grid_indices = _get_grid_indices
    else:
      self.get_grid_indices = grid_mapping.get_grid_indices

  def _prepare_mesh_info(self, mesh: mesh_lib.Mesh | None):
    if not self.has_communication:
      self.mesh_info = None
      return
    if mesh is None:
      raise ValueError(
          "Cannot use communication in pallas_call without shard_map."
      )
    axis_names = mesh.axis_names
    if self.grid_names is not None:
      if any(a in self.grid_names for a in axis_names):
        raise ValueError(
            "Cannot shadow axis mesh axis names with grid names. mesh axis"
            f" names: {mesh.axis_names}, grid names: {self.grid_names}"
        )
    self.mesh_info = pallas_utils.MeshInfo.from_mesh(mesh)

  def maybe_compress_grid(self):
    # If we have many leading parallel dimensions, we should "compress" them
    # into one so we can load balance across cores as best as we can.
    # TODO(sharadmv): implement this optimization
    pass

  @functools.cached_property
  def has_communication(self) -> bool:
    nonlocal_axis_names = set()
    def _get_nonlocal_axis_names(jaxpr: jax_core.Jaxpr):
      axis_name_effects = {
          e.name
          for e in jaxpr.effects
          if isinstance(e, jax_core.NamedAxisEffect)
          and (not self.grid_names or e.name not in self.grid_names)
      }
      # Comms effects catch the case where we have comms but don't actually have
      # a named axis effect. We can remove these once all comms primitives
      # require an axis name.
      comms_effects = {
          "comms"
          for e in jaxpr.effects
          if isinstance(e, pallas_core.CommsEffect)
      }
      return comms_effects | axis_name_effects
    nonlocal_axis_names.update(_get_nonlocal_axis_names(self.jaxpr))
    for bm in self.block_mappings:
      nonlocal_axis_names.update(
          _get_nonlocal_axis_names(bm.index_map_jaxpr)
      )
    return bool(nonlocal_axis_names)

  def get_dimension_semantics(self) -> ir.ArrayAttr:
    return _get_dimension_semantics(self._dimension_semantics)


def _get_dimension_semantics(
    dimension_semantics: Sequence[str],
) -> ir.ArrayAttr:

  def _get_semantics(s: str | None) -> str:
    if s is None:
      return "#tpu.dimension_semantics<arbitrary>"
    return f"#tpu.dimension_semantics<{s}>"

  return ir.ArrayAttr.get(
      map(
          ir.Attribute.parse,
          map(_get_semantics, dimension_semantics),
      )
  )


def _check_block_mappings(
    block_mappings: tuple[pallas_core.BlockMapping, ...],
    lowering_context: mlir.LoweringRuleContext,
    debug_info: jax_core.DebugInfo,
    kernel_type: tpu_core.CoreType,
    bool_memref_type: np.dtype = BOOL_MEMREF_TYPE,
) -> None:
  del lowering_context  # originally needed for forward compat
  for bm in block_mappings:
    dtype = bm.array_aval.dtype
    array_shape = bm.array_aval.shape
    if should_physicalize_dtype(dtype):
      physical_element_aval = jax_core.physical_element_aval(dtype)
      physical_dtype = physical_element_aval.dtype
      physical_array_shape = jax_core.physical_shape(array_shape, dtype)
      physical_block_shape = bm.block_shape + tuple(
          pallas_core.Blocked(i) for i in physical_element_aval.shape)
    else:
      physical_dtype = dtype
      physical_array_shape = array_shape
      physical_block_shape = bm.block_shape

    rank = len(physical_block_shape)
    # TODO(necula): add tests for SMEM blocks with trivial windowing
    # We support scalars too
    block_memory_space = bm.block_aval.memory_space
    if block_memory_space is None:
      block_memory_space = pallas_core.MemorySpace.DEFAULT
    memory_space = tpu_core.memory_space_to_tpu_memory_space(
        block_memory_space, kernel_type
    )
    if memory_space == tpu_core.MemorySpace.SMEM and bm.has_trivial_window():
      continue
    if (
        tpu_core.unwrap_core_memory_space(memory_space)
        == tpu_core.MemorySpace.SEMAPHORE
    ):
      continue

    def err_details():
      return (f"Block spec for {bm.origin} in pallas_call {debug_info.func_src_info} "
              "has block shape "
              f"{physical_block_shape}, array shape {physical_array_shape}, "
              # TODO(necula): add index_map source location info
              f"and index_map {bm.index_map_jaxpr}, in "
              f"memory space {bm.block_aval.memory_space!r}."
              "\nSee details at https://docs.jax.dev/en/latest/pallas/grid_blockspec.html#pallas-blockspec")
    if rank < 1:
      raise ValueError(
          "The Pallas TPU lowering currently supports only blocks of "
          "rank >= 1. " + err_details())

    if (
        memory_space is ANY or memory_space == tpu_core.MemorySpace.HBM
    ) and not bm.has_trivial_window():
      raise ValueError(
          "The Pallas TPU lowering currently supports in memory space ANY "
          "only blocks having the same block shape as the array shape "
          "and a trivial index_map (returning all 0s)." + err_details())

    unmapped_bs = pallas_core._get_block_shape(physical_block_shape)
    bs0, as0 = unmapped_bs[-1], physical_array_shape[-1]
    if rank >= 2:
      bs1, as1 = unmapped_bs[-2], physical_array_shape[-2]
    else:
      bs1, as1 = 1, 1

    if bm.array_aval.dtype == jnp.bool_:
      bitwidth = dtypes.itemsize_bits(bool_memref_type)
    else:
      bitwidth = dtypes.itemsize_bits(physical_dtype)
    packing = 32 // bitwidth

    if rank >= 2:
      # VMEM blocks with 1, 2 or 4 rows are retiled by the pipeline DMAs. A
      # block needs at least as many rows as are packed into a sublane.
      retiled = (
          bs1 in (1, 2, 4)
          and bs1 >= packing
          and tpu_core.unwrap_core_memory_space(memory_space)
          == tpu_core.MemorySpace.VMEM
          and is_libtpu_at_least("0.0.54")
      )
      evenly_divisible = (bs0 == as0 or bs0 % 128 == 0) and (
          bs1 == as1 or bs1 % 8 == 0 or retiled
      )
      if not evenly_divisible:
        extra_msg = ""
        if pallas_core.dynamic_shapes_export_enabled():
          extra_msg = (
              " In dynamic shape export - your kernel symbolic args must be"
              " annotated with constraints where the computation *after*"
              " applying any grid mapping is divisible by 8 and 128"
              " respectively. Ex: (mod(floordiv(m_dim, grid_size), 8) == 0))"
          )
        raise ValueError(
            "The Pallas TPU lowering currently requires that the last two "
            "dimensions of your block shape are divisible by 8 and 128 "
            "respectively, or be equal to the respective dimensions of the "
            "overall array. The second to last dimension of a VMEM block "
            "may also be 1, 2 or 4, if it is at least 32 // dtype bitwidth. "
            + extra_msg
            + err_details()
        )
    else:
      assert rank == 1
      sublane_count = tpu_info.get_tpu_info().num_sublanes
      lane_count = tpu_info.get_tpu_info().num_lanes
      min_tiling = lane_count * packing
      chunk_size = sublane_count * lane_count
      feasible_block_size = (
          bs0 == as0
          or bs0 % chunk_size == 0
          or (bs0 >= min_tiling and (bs0 & (bs0 - 1)) == 0)  # power of 2
      )
      if not feasible_block_size:
        raise ValueError(
            "The Pallas TPU lowering currently requires that rank 1 block"
            " shapes, either 1) the first (and only) dimension of the block"
            " shape is equal to the first (and only) dimension of the array"
            " shape, or 2) the first (and only) dimension of the block shape"
            f" is a multiple of {chunk_size}, or 3) the first (and only)"
            " dimension of the block shape is a power of 2 and at least the"
            f" tiling size ({min_tiling} = 128 * (32 // {bitwidth})) of the"
            " array shape. "
            + err_details()
        )


def lower_jaxpr_to_pipelined_module(
    lowering_context: mlir.LoweringRuleContext,
    grid_mapping: pallas_core.GridMapping,
    jaxpr: jax_core.Jaxpr,
    *,
    dimension_semantics: Sequence[tpu_core.DimensionSemantics] | None,
    kernel_type: tpu_core.CoreType,
    mesh: mesh_lib.Mesh | None = None,
    dynamic_shape_replacement_enabled: bool = False,
    fuse_transposed_lhs_in_matmul: bool = False,
) -> ir.Module:
  module = ir.Module.create()
  lower_jaxpr_into_pipelined_module(
      lowering_context,
      module,
      grid_mapping,
      jaxpr,
      name=mlir.sanitize_name(jaxpr.debug_info.func_name),
      dimension_semantics=dimension_semantics,
      kernel_type=kernel_type,
      mesh=mesh,
      dynamic_shape_replacement_enabled=dynamic_shape_replacement_enabled,
      fuse_transposed_lhs_in_matmul=fuse_transposed_lhs_in_matmul,
  )
  return module


def lower_jaxpr_into_pipelined_module(
    lowering_context: mlir.LoweringRuleContext,
    module: ir.Module,
    grid_mapping: pallas_core.GridMapping,
    jaxpr: jax_core.Jaxpr,
    *,
    name: str,
    dimension_semantics: Sequence[tpu_core.DimensionSemantics] | None,
    kernel_type: tpu_core.CoreType,
    mesh: mesh_lib.Mesh | None = None,
    dynamic_shape_replacement_enabled: bool = False,
    fuse_transposed_lhs_in_matmul: bool = False,
) -> None:
  backend = lowering_context.module_context.get_backend(optional=True)
  # NOTE: We should bump this periodically
  if not is_libtpu_at_least("0.0.53"):
    platform_version = xla_bridge.get_backend().platform_version
    raise RuntimeError(
        "Pallas TPU requires a recent libtpu version (at least 0.0.53). Found"
        f" version string:\n{platform_version}"
    )
  debug_info = jaxpr.debug_info
  _mosaic_lowering_dynamic_shape_env = None
  if dynamic_shape_replacement_enabled:
    _mosaic_lowering_dynamic_shape_env = LoweringDynamicShapeEnv()

    def dynamic_shape_replacement_fn(
        shape: jax_core.Shape,
    ) -> tuple[Any, ...]:
      assert _mosaic_lowering_dynamic_shape_env is not None
      return tuple(
          _mosaic_lowering_dynamic_shape_env.to_placeholder(dim_expr)
          if jax_core.is_dim(dim_expr)
          else dim_expr
          for dim_expr in shape
      )

  else:
    dynamic_shape_replacement_fn = lambda x: x

  # Verify that we have legal block mappings to catch errors early.
  forward_compatible = lowering_context.is_forward_compat()
  bool_memref_type = get_bool_memref_type(kernel_type, forward_compatible)
  _check_block_mappings(
      grid_mapping.block_mappings, lowering_context, debug_info, kernel_type,
      bool_memref_type,
  )

  mosaic_grid_mapping = MosaicGridMapping(
      jaxpr,
      grid_mapping,
      dimension_semantics,
      mesh,
      dynamic_shape_replacement_fn,
      kernel_type,
      bool_memref_type,
  )
  mosaic_grid_mapping.maybe_compress_grid()
  num_grid = len(mosaic_grid_mapping.grid_types)
  arg_types = [
      *mosaic_grid_mapping.grid_types,
      *mosaic_grid_mapping.scalar_prefetch_types,
      *mosaic_grid_mapping.operand_types,
      *mosaic_grid_mapping.scratch_types,
  ]

  def get_jaxpr_indices(grid_indices):
    return mosaic_grid_mapping.get_grid_indices(
        grid_indices, maybe_include_mapped_dims=False
    )

  cache = lowering_context.module_context.pallas_lowering_cache
  ir_version = tpu_custom_call.get_ir_version(lowering_context)
  sym_tab = ir.SymbolTable(module.operation)

  def ctx_factory(jaxpr_indices):
    return PipelinedLoweringContext.from_mosaic_grid_mapping(
        mosaic_grid_mapping,
        jaxpr_indices,
        kernel_type=kernel_type,
        forward_compatible=forward_compatible,
        backend=backend,
        dynamic_shape_replacement_fn=dynamic_shape_replacement_fn,
        fuse_transposed_lhs_in_matmul=fuse_transposed_lhs_in_matmul,
        lowering_cache=cache,
        dynamic_shape_env=_mosaic_lowering_dynamic_shape_env,
        ir_version=ir_version,
        bool_memref_type=bool_memref_type,
    )

  with ir.InsertionPoint(module.body):
    func_op = _lower_jaxpr_to_func_common(
        jaxpr,
        name=name,
        arg_types=arg_types,
        num_grid=num_grid,
        get_jaxpr_indices=get_jaxpr_indices,
        ctx_factory=ctx_factory,
        dynamic_shape_replacement_enabled=dynamic_shape_replacement_enabled,
    )
  func_op.attributes["tpu.core_type"] = ir.Attribute.parse(
      f"#tpu.core_type<{kernel_type}>"
  )
  module.body.append(func_op)
  assert name not in sym_tab, f"Function name {name} already exists in symbol table."
  sym_tab.insert(func_op)
  module.operation.attributes["sym_name"] = ir.StringAttr.get(name)
  window_params = []
  static_grid = None
  grid = mosaic_grid_mapping.grid
  if not grid and any(
      not bm.has_trivial_window() for bm in grid_mapping.block_mappings
  ):
    raise NotImplementedError(
        "Non-trivial windowing is not supported for grid-free pallas_call."
    )
  if grid:
    for i, bm in enumerate(grid_mapping.block_mappings):
      func_name = f"transform_{i}"
      # ANY and SEMAPHORE operands don't support windowing and require empty window_params.
      block_memory_space = bm.block_aval.memory_space
      if block_memory_space is None:
        block_memory_space = pallas_core.MemorySpace.DEFAULT
      tpu_memory_space = tpu_core.memory_space_to_tpu_memory_space(
          block_memory_space, kernel_type
      )
      inner_tpu_ms = tpu_core.unwrap_core_memory_space(tpu_memory_space)
      if (
          tpu_memory_space is ANY
          or inner_tpu_ms == tpu_core.MemorySpace.HBM
          or inner_tpu_ms == tpu_core.MemorySpace.SEMAPHORE
      ):
        # We checked above that the block does not require windowing.
        window_params.append(ir.DictAttr.get())
        continue

      with ir.InsertionPoint(module.body):
        mlir_func = lower_jaxpr_to_transform_func(
            bm.index_map_jaxpr,
            bm.block_aval,
            name=func_name,
            mosaic_grid_mapping=mosaic_grid_mapping,
            kernel_type=kernel_type,
            forward_compatible=forward_compatible,
            dynamic_shape_replacement_fn=dynamic_shape_replacement_fn,
            backend=backend,
            lowering_cache=cache,
            dynamic_shape_env=_mosaic_lowering_dynamic_shape_env,
            ir_version=ir_version,
            bool_memref_type=bool_memref_type,
        )
      assert mlir_func.verify(), mlir_func
      block_shape = list(pallas_core._get_block_shape(bm.block_shape))

      # Force single-buffering pipelining for trivial windowing in VMEM.
      pipeline_mode = bm.pipeline_mode
      if (
          tpu_memory_space == tpu_core.MemorySpace.VMEM
          and bm.has_trivial_window()
      ):
        pipeline_mode = pallas_core.Buffered(1)

      # If we have an extended dtype, we need to add the block shape for the
      # remaining physical dtype.
      block_shape += list(_get_aval_physical_dtype_shape(bm.block_aval.inner_aval))
      block_shape = dynamic_shape_replacement_fn(block_shape)
      window_shape = ir.DenseI64ArrayAttr.get(block_shape)
      block_params: dict[str, ir.Attribute] = dict(
          window_bounds=window_shape,
          transform_indices=ir.FlatSymbolRefAttr.get(func_name),
      )
      for bd in bm.block_shape:
        if not isinstance(
            bd, (pallas_core.Element, pallas_core.Squeezed, pallas_core.Blocked)
        ):
          raise NotImplementedError(
              "Unsupported block dimension type: "
              f"{type(bd)} for block shape: {bm.block_shape}"
          )
      is_element_block = [isinstance(bd, pallas_core.Element)
                          for bd in bm.block_shape]
      if any(is_element_block):
        is_element_or_squeezed_block = [
            isinstance(bd, (pallas_core.Element, pallas_core.Squeezed))
            for bd in bm.block_shape
        ]
        if not all(is_element_or_squeezed_block):
          raise NotImplementedError(
              "All block dimensions must be Elements or none of them can be"
              " Elements."
          )
        padding = [
            bd.padding if isinstance(bd, pallas_core.Element) else (0, 0)
            for bd in bm.block_shape
        ]
        pad_low, pad_high = map(list, zip(*padding))
        block_params["window_kind"] = ir.Attribute.parse(
            f"#tpu.element_window<{pad_low},{pad_high}>"
        )
      if pipeline_mode is not None:
        if not isinstance(pipeline_mode, pallas_core.Buffered):
          raise LoweringException(
              f"Unsupported pipeline mode: {pipeline_mode}."
          )
        if pipeline_mode.use_lookahead:
          raise NotImplementedError(
              "Lookahead is not supported for XLA pipeline emitter lowering."
          )
        buffer_count = pipeline_mode.buffer_count
        if not isinstance(buffer_count, int):
          raise LoweringException(
              "Separate input/output buffer counts are only supported by"
              f" emit_pipeline. Got {buffer_count}."
          )
        if buffer_count < 1 or buffer_count > 2:
          raise LoweringException(
              "Only single (1) and double (2) buffering are supported. Got"
              f" {buffer_count}."
          )
        pipeline_mode_str = "synchronous" if buffer_count == 1 else "double_buffered"
        block_params["pipeline_mode"] = ir.Attribute.parse(
            f"#tpu.pipeline_mode<{pipeline_mode_str}>"
        )
        if pipeline_mode.revisit is not None:
          if (
              pipeline_mode.revisit == pallas_core.RevisitMode.ANY
              and buffer_count > 1
          ):
            raise LoweringException(
                "RevisitMode.ANY is not supported with double buffering."
            )
          block_params["revisit_mode"] = ir.Attribute.parse(
              f"#tpu.revisit_mode<{pipeline_mode.revisit.value}>"
          )
      window_params.append(ir.DictAttr.get(block_params))
      module.body.append(mlir_func)
      sym_tab.insert(mlir_func)
    func_op.attributes["window_params"] = ir.ArrayAttr.get(window_params)

    static_grid = [
        MLIR_DYNAMIC if b is pallas_core.dynamic_grid_dim else b for b in grid
    ]
    static_grid = dynamic_shape_replacement_fn(static_grid)
    func_op.attributes["iteration_bounds"] = ir.DenseI64ArrayAttr.get(static_grid)
  func_op.attributes["scalar_prefetch"] = ir.IntegerAttr.get(
      ir.IntegerType.get_signless(64), len(mosaic_grid_mapping.scalar_prefetch_types))
  func_op.attributes["scratch_operands"] = ir.IntegerAttr.get(
      ir.IntegerType.get_signless(64), len(mosaic_grid_mapping.scratch_types))
  func_op.attributes["dimension_semantics"] = (
      mosaic_grid_mapping.get_dimension_semantics()
  )
  if dynamic_shape_replacement_enabled:
    if _mosaic_lowering_dynamic_shape_env is None:
      raise ValueError(
          "Dynamic shape env is None, invariant violated. Unreachable?"
      )

    # Now we can use jax to compute the dynamic shape graph

    if static_grid is not None:
      grid_vars = [
          _mosaic_lowering_dynamic_shape_env.placeholder_to_dim_expr.get(g, g)
          for g in static_grid
      ]
    else:
      grid_vars = []

    invars = cast(
        list[jax_core.ShapedArray], [invar.aval for invar in jaxpr.invars]
    )
    # Faux shape for grid, just to get the avals
    invars.append(jax_core.ShapedArray(grid_vars, jnp.int32))
    args_dimvars = shape_poly.all_dim_vars(invars)

    # This is dimexpr var -> placeholder value for when we jit the dim expr
    env: dict[str, Any] = {}
    for aval in args_dimvars:
      env[aval] = _mosaic_lowering_dynamic_shape_env.to_placeholder(aval)

    # We store the location of each dimvar, so we can map it back
    # to the argument and dimension index. During specialization phase of Mosaic
    # use this information to grab the concrete value from specialized TPU
    # custom call and replace the placeholder.
    # TODO(slebedev): Use a TypedDict here.
    location_of_dimvar: dict[str, dict[str, int]] = {}

    # Populate location_of_dimvar from input shapes.
    for operand_idx, aval in enumerate(lowering_context.avals_in):
      for dimension_idx, dim in enumerate(getattr(aval, "shape", [])):
        location_of_dimvar.setdefault(
            str(dim),
            {"operand_index": operand_idx, "dimension_index": dimension_idx},
        )

    # Dynamic grid bounds have to go at the front.
    if mosaic_grid_mapping.grid:
      dynamic_dims = (
          d for d in mosaic_grid_mapping.grid if pallas_core.is_dynamic_dim(d)
      )
      for operand_idx, dim in enumerate(dynamic_dims):
        location_of_dimvar.setdefault(
            str(dim), {"operand_index": operand_idx, "dimension_index": -1}
        )

    for (
        placeholder,
        dim_expr,
    ) in _mosaic_lowering_dynamic_shape_env.placeholder_to_dim_expr.items():
      top_level_names = list(env.keys())
      if dim_expr not in top_level_names:
        jitted_eval = api.jit(
            jax_core.evaluate_shape,
            static_argnames=(
                "shape",
                "dim_vars",
            ),
            keep_unused=True,
        )
        stablehlo = export(
            jitted_eval, platforms=[xla_bridge.devices()[0].platform]
        )(
            (dim_expr,), tuple(args_dimvars), *(env[v] for v in args_dimvars)
        ).mlir_module()
        arg_names = args_dimvars
        # See Note - On Export Placeholders for more details.
        module.operation.attributes[
            "tpu.dynamic_dimension_mapping_module_" + str(placeholder)
        ] = ir.StringAttr.get(stablehlo)
        arg_locs_attr = []
        for arg_name in arg_names:
          if arg_name not in location_of_dimvar:
            raise ValueError(
                f"Unable to find location of dimvar {arg_name} in dim_map"
                f" {location_of_dimvar}"
            )
          loc = location_of_dimvar[arg_name]
          op_idx = ir.IntegerAttr.get(
              ir.IntegerType.get_signless(64), loc["operand_index"]
          )
          dim_idx = ir.IntegerAttr.get(
              ir.IntegerType.get_signless(64), loc["dimension_index"]
          )
          loc_attr = ir.DictAttr.get({
              "operand_index": op_idx,
              "dimension_index": dim_idx,
          })
          arg_locs_attr.append(loc_attr)
        module.operation.attributes[
            "tpu.dynamic_dimension_mapping_indices_" + str(placeholder)
        ] = ir.ArrayAttr.get(arg_locs_attr)


def _get_mesh_shape_and_semantics(
    mesh: pallas_core.Mesh,
) -> tuple[tuple[tuple[jax_core.AxisName, int], ...], tuple[str, ...]]:
  match mesh:
    case (
        tpu_core.TensorCoreMesh()
        | sc_core.ScalarSubcoreMesh()
        | sc_core.VectorSubcoreMesh()
    ):
      if isinstance(mesh, tpu_core.TensorCoreMesh) and len(mesh.shape) > 1:
        raise NotImplementedError(
            "TensorCoreMesh with more than one dimension is not supported."
        )
      dimension_semantics = tuple(
          _canonicalize_dimension_semantic(s) for s in mesh.dimension_semantics
      )
      mesh_shape = tuple(mesh.shape.items())
    case _:
      # Do some duck-typing to get the mesh shape and dimension semantics.
      if hasattr(mesh, "shape") and hasattr(mesh, "dimension_semantics"):
        dimension_semantics = tuple(
            _canonicalize_dimension_semantic(s)
            for s in mesh.dimension_semantics
        )
        mesh_shape = tuple(mesh.shape.items())
      else:
        raise ValueError(f"Unsupported mesh type: {mesh}")
  return mesh_shape, dimension_semantics


_ALLOWED_COMPILER_PIPELINE_MEMORY_SPACES = frozenset({
    (ANY, ANY),
    (ANY, HBM),
    (ANY, VMEM),
    (ANY, SMEM),
    (HBM, ANY),
    (HBM, HBM),
    (HBM, VMEM),
    (HBM, SMEM),
    (VMEM, VMEM),
    (VMEM, ANY),
    (SMEM, SMEM),
    (SMEM, ANY),
    (SEMAPHORE, SEMAPHORE),
})


def _has_unpadded_trivial_window(bm: pallas_core.BlockMapping) -> bool:
  return (
      bm.has_trivial_window()
      and bm.block_aval.shape == bm.array_aval.shape
      and not any(
          isinstance(bd, pallas_core.Element) and bd.padding != (0, 0)
          for bd in bm.block_shape
      )
  )


def _match_emit_pipeline_eqn(
    jaxpr: jax_core.Jaxpr,
    *,
    num_inputs: int,
    num_scratch: int,
    pallas_mesh: pallas_core.Mesh,
    input_output_aliases: Mapping[int, int],
) -> tuple[dict[str, Any], Any, pallas_core.GridMapping, list[jax_core.Var]]:
  if len(jaxpr.eqns) != 1 or jaxpr.eqns[0].primitive.name != "emit_pipeline":
    raise ValueError(
        "use_compiler_pipeline_emitter requires pltpu.emit_pipeline to be the"
        " only top-level equation in the kernel jaxpr (traced with"
        " jax_use_emit_pipeline_primitive=True), got"
        f" {[e.primitive for e in jaxpr.eqns]}."
    )

  eqn = jaxpr.eqns[0]
  params = eqn.params
  prim_args = params["args_tree"].unflatten(eqn.invars)
  if prim_args.all_index_map_consts:
    raise NotImplementedError(
        "Scalar prefetch is not yet supported with"
        " use_compiler_pipeline_emitter."
    )
  if prim_args.dynamic_grid_spec:
    raise NotImplementedError(
        "Dynamic grid bounds are not yet supported with"
        " use_compiler_pipeline_emitter."
    )
  if (
      prim_args.allocations is not None
      or params["tiling"] is not None
      or params["no_pipelining"]
      or params["output_wait_read_only"]
      or params["core_axis"] is not None
      or params["core_axis_name"] is not None
  ):
    raise NotImplementedError(
        "Unsupported pltpu.emit_pipeline options for"
        " use_compiler_pipeline_emitter."
    )

  scratch_avals = (
      tuple(v.aval for v in jaxpr.invars[-num_scratch:]) if num_scratch else ()
  )
  grid_mapping: pallas_core.GridMapping = params["grid_mapping"].replace(
      scratch_avals=scratch_avals,
  )
  if grid_mapping.vmapped_dims:
    raise NotImplementedError(
        "vmap is not yet supported with use_compiler_pipeline_emitter."
    )
  dim_semantics = tuple(
      _canonicalize_dimension_semantic(s) for s in params["dimension_semantics"]
  )
  if len(dim_semantics) != len(grid_mapping.static_grid) or any(
      s not in ("parallel", "arbitrary") for s in dim_semantics
  ):
    raise ValueError(
        f"Invalid dimension_semantics for grid {grid_mapping.static_grid}:"
        f" {params['dimension_semantics']}."
    )

  io_invars = jaxpr.invars[grid_mapping.slice_block_ops]
  scratch_invars = jaxpr.invars[-num_scratch:] if num_scratch else []
  num_aliased = (
      len(jaxpr.invars) - num_scratch - len(grid_mapping.block_mappings)
  )
  out_to_in = {o: i for i, o in input_output_aliases.items()}
  aliased_in_idxs = [
      out_to_in.get(grid_mapping.num_outputs + k, -1)
      for k in range(max(num_aliased, 0))
  ]
  refs, _ = tree_util.tracing_registry.flatten(
      params["refs_tree"].unflatten(prim_args.refs_flat),
      lambda x: isinstance(x, state.TransformedRef),
  )
  if (
      num_aliased < 0
      or any(not 0 <= i < grid_mapping.num_inputs for i in aliased_in_idxs)
      or grid_mapping.num_inputs != num_inputs
      or tuple(refs) != tuple(io_invars)
  ):
    raise ValueError(
        "pltpu.emit_pipeline inputs and outputs must match the kernel"
        " input/output Refs positionally without slicing, transforms, or"
        " omission when use_compiler_pipeline_emitter=True."
    )
  num_grid = len(grid_mapping.static_grid)
  body_jaxpr: jax_core.Jaxpr = params["body_jaxpr"]
  body_in_vars = {
      v: i
      for i, v in enumerate(
          body_jaxpr.invars[
              2 * num_grid + 1 : 2 * num_grid + 1 + grid_mapping.num_inputs
          ]
      )
  }
  mutated_in_set = set(aliased_in_idxs) | {
      body_in_vars[e.input]
      for e in body_jaxpr.effects
      if isinstance(e, (state.WriteEffect, state.AccumEffect))
      and e.input in body_in_vars
  }
  for idx, (v, bm) in enumerate(zip(io_invars, grid_mapping.block_mappings)):
    ms = tpu_core.memory_space_to_tpu_memory_space(
        pallas_core.get_memory_space_aval(v.aval), tpu_core.CoreType.TC
    )
    bm_ms = tpu_core.memory_space_to_tpu_memory_space(
        bm.block_aval.memory_space or pallas_core.MemorySpace.DEFAULT,
        tpu_core.CoreType.TC,
    )
    if (ms, bm_ms) not in _ALLOWED_COMPILER_PIPELINE_MEMORY_SPACES:
      raise ValueError(
          "Unsupported kernel/BlockSpec memory space pair"
          f" ({ms}, {bm_ms}) for use_compiler_pipeline_emitter."
      )
    if idx in mutated_in_set and bm_ms not in (ANY, HBM, ms):
      raise ValueError(
          "Mutated input Refs with use_compiler_pipeline_emitter require a"
          " BlockSpec in ANY, HBM, or a matching memory_space; got ref in"
          f" {ms} with BlockSpec in {bm_ms}."
      )
    if (
        idx in mutated_in_set
        or bm_ms == SEMAPHORE
        or (idx >= grid_mapping.num_inputs and ms == SMEM)
    ) and not _has_unpadded_trivial_window(bm):
      raise ValueError(
          "Non-trivial or padded windows are not supported for mutated input"
          " Refs, SEMAPHORE refs, or SMEM outputs with"
          " use_compiler_pipeline_emitter."
      )
  if aliased_in_idxs:
    grid_mapping = grid_mapping.replace(
        block_mappings=(
            *grid_mapping.block_mappings,
            *(grid_mapping.block_mappings[i] for i in aliased_in_idxs),
        ),
        num_outputs=grid_mapping.num_outputs + len(aliased_in_idxs),
    )
  if not set(prim_args.body_consts).issubset(scratch_invars):
    raise ValueError(
        "pltpu.emit_pipeline body may only close over top-level kernel"
        " scratch Refs when use_compiler_pipeline_emitter=True."
    )
  all_effects = set(params["body_jaxpr"].effects).union(
      *(bm.index_map_jaxpr.effects for bm in grid_mapping.block_mappings)
  )
  if any(
      isinstance(e, jax_core.NamedAxisEffect) and e.name in pallas_mesh.shape
      for e in all_effects
  ):
    raise NotImplementedError(
        "Querying pallas_mesh axes is not yet supported with"
        " use_compiler_pipeline_emitter."
    )
  return params, prim_args, grid_mapping, scratch_invars


def lower_emit_pipeline_into_pipelined_module(
    lowering_context: mlir.LoweringRuleContext,
    module: ir.Module,
    jaxpr: jax_core.Jaxpr,
    *,
    name: str,
    pallas_mesh: pallas_core.Mesh,
    jax_mesh: mesh_lib.Mesh | None,
    dynamic_shape_replacement_enabled: bool = False,
    num_inputs: int,
    num_scratch: int,
    input_output_aliases: Mapping[int, int],
    fuse_transposed_lhs_in_matmul: bool = False,
) -> None:
  if pallas_mesh is None:
    raise ValueError("Mesh must be provided.")
  if pallas_mesh.core_type != tpu_core.CoreType.TC:
    raise ValueError(
        "use_compiler_pipeline_emitter is only supported on TensorCore."
    )
  if (
      getattr(pallas_mesh, "num_cores", 1) > 1
      or math.prod(pallas_mesh.shape.values()) > 1
  ):
    raise NotImplementedError(
        "use_compiler_pipeline_emitter does not yet support multi-core"
        " TensorCoreMesh."
    )
  params, prim_args, grid_mapping, scratch_invars = _match_emit_pipeline_eqn(
      jaxpr,
      num_inputs=num_inputs,
      num_scratch=num_scratch,
      pallas_mesh=pallas_mesh,
      input_output_aliases=input_output_aliases,
  )

  num_grid = len(grid_mapping.static_grid)
  body_jaxpr: jax_core.Jaxpr = params["body_jaxpr"]
  io_vars = body_jaxpr.invars[2 * num_grid + 1 :]
  num_aliased_outs = len(grid_mapping.block_mappings) - len(io_vars)
  assert num_aliased_outs >= 0

  def new_body(*args):
    io_args, _, scratch_args = split_list(
        args, [len(io_vars), num_aliased_outs]
    )
    scratch_by_invar = dict(zip(scratch_invars, scratch_args))
    consts = [scratch_by_invar[v] for v in prim_args.body_consts]
    idx = [primitives.program_id(i) for i in range(num_grid)]
    sizes = [jnp.int32(primitives.num_programs(i)) for i in range(num_grid)]
    local_idx = jnp.int32(0)
    if params["_explicit_indices"]:
      for i, s in zip(idx, sizes):
        local_idx = local_idx * s + i
    return jax_core.eval_jaxpr(
        body_jaxpr, consts, *idx, local_idx, *sizes, *io_args
    )

  in_avals = [
      *(v.aval for v in io_vars),
      *(bm.block_aval for bm in grid_mapping.block_mappings[len(io_vars) :]),
      *grid_mapping.scratch_avals,
  ]
  with grid_mapping.trace_env():
    pipelined_jaxpr, _ = pe.trace_to_jaxpr_nocache(
        new_body,
        ft.flatten_args(*in_avals),
        jaxpr.debug_info.with_unknown_names(),
    )
  assert not pipelined_jaxpr.consts
  # The compiler shards PARALLEL dims across all physical TensorCores on a
  # megacore device, so always emit ARBITRARY to honor single-core execution.
  lower_jaxpr_into_pipelined_module(
      lowering_context,
      module,
      grid_mapping,
      pipelined_jaxpr,
      name=name,
      dimension_semantics=("arbitrary",) * num_grid,
      kernel_type=tpu_core.CoreType.TC,
      mesh=jax_mesh,
      dynamic_shape_replacement_enabled=dynamic_shape_replacement_enabled,
      fuse_transposed_lhs_in_matmul=fuse_transposed_lhs_in_matmul,
  )


def lower_jaxpr_into_unpipelined_module(
    lowering_context: mlir.LoweringRuleContext,
    module: ir.Module,
    jaxpr: jax_core.Jaxpr,
    *,
    name: str,
    pallas_mesh: pallas_core.Mesh,
    jax_mesh: mesh_lib.Mesh | None,
    dynamic_shape_replacement_enabled: bool = False,
    num_scratch: int,
    needs_layout_passes: bool = False,
    fuse_transposed_lhs_in_matmul: bool = False,
    bool_memref_type: np.dtype = BOOL_MEMREF_TYPE,
) -> None:
  if pallas_mesh is None:
    raise ValueError("Mesh must be provided.")
  if dynamic_shape_replacement_enabled:
    raise NotImplementedError(
        "Dynamic shape replacement is not supported for unpipelined lowering."
    )
  backend = lowering_context.module_context.get_backend(optional=True)
  # NOTE: We should bump this periodically
  if not is_libtpu_at_least("0.0.53"):
    platform_version = xla_bridge.get_backend().platform_version
    raise RuntimeError(
        "Pallas TPU requires a recent libtpu version (at least 0.0.53). Found"
        f" version string:\n{platform_version}"
    )
  sym_tab = ir.SymbolTable(module.operation)
  cache = lowering_context.module_context.pallas_lowering_cache
  ir_version = tpu_custom_call.get_ir_version(lowering_context)
  mesh_shape, dimension_semantics = _get_mesh_shape_and_semantics(pallas_mesh)
  num_grid = len(mesh_shape)
  mesh_index_types = [jax_core.ShapedArray((), jnp.int32)] * len(mesh_shape)
  arg_jax_types = [*mesh_index_types, *[v.aval for v in jaxpr.invars]]
  arg_mlir_types = [
      aval_to_ir_type(
          lambda x: x, v, kernel_type=pallas_mesh.core_type,
          bool_memref_type=bool_memref_type)
      for v in arg_jax_types
  ]

  def ctx_factory(mesh_indices):
    return UnpipelinedLoweringContext.from_mesh(
        mesh_shape,
        jaxpr,
        jax_mesh,
        core_type=pallas_mesh.core_type,
        forward_compatible=lowering_context.is_forward_compat(),
        backend=backend,
        needs_layout_passes=needs_layout_passes,
        mesh_indices=mesh_indices,
        fuse_transposed_lhs_in_matmul=fuse_transposed_lhs_in_matmul,
        lowering_cache=cache,
        ir_version=ir_version,
        bool_memref_type=bool_memref_type,
    )

  with ir.InsertionPoint(module.body):
    func_op = _lower_jaxpr_to_func_common(
        jaxpr,
        name=name,
        arg_types=arg_mlir_types,
        num_grid=num_grid,
        get_jaxpr_indices=lambda idx: idx,
        ctx_factory=ctx_factory,
        dynamic_shape_replacement_enabled=False,
        core_type=pallas_mesh.core_type,
    )

  func_op.attributes["tpu.core_type"] = ir.Attribute.parse(
      f"#tpu.core_type<{pallas_mesh.core_type}>"
  )
  module.body.append(func_op)
  assert name not in sym_tab, f"Function name {name} already exists in symbol table."
  sym_tab.insert(func_op)
  module.operation.attributes["sym_name"] = ir.StringAttr.get(name)
  grid = tuple(m[1] for m in mesh_shape)
  func_op.attributes["iteration_bounds"] = ir.DenseI64ArrayAttr.get(grid)
  func_op.attributes["scalar_prefetch"] = ir.IntegerAttr.get(
      ir.IntegerType.get_signless(64), 0)
  func_op.attributes["scratch_operands"] = ir.IntegerAttr.get(
      ir.IntegerType.get_signless(64), num_scratch)
  func_op.attributes["dimension_semantics"] = _get_dimension_semantics(
      dimension_semantics
  )

  # TODO(sharadmv): Relax compiler checks to allow for no windowing.
  # Set up trivial windowing.
  window_params = []
  for v in jaxpr.invars[:-num_scratch] if num_scratch > 0 else jaxpr.invars:
    aval = v.aval
    assert isinstance(aval, state.AbstractRef), aval
    block_memory_space = aval.memory_space
    if block_memory_space is None:
      block_memory_space = pallas_core.MemorySpace.ANY
    tpu_memory_space = tpu_core.memory_space_to_tpu_memory_space(
        block_memory_space, pallas_mesh.core_type
    )

    # TODO(slebedev): Update the SparseCore compiler to allow this.
    is_sc = pallas_mesh.core_type in (
        tpu_core.CoreType.SC_SCALAR_SUBCORE,
        tpu_core.CoreType.SC_VECTOR_SUBCORE,
    )
    inner_tpu_ms = tpu_core.unwrap_core_memory_space(tpu_memory_space)
    if not is_sc and (
        tpu_memory_space is ANY
        or inner_tpu_ms == tpu_core.MemorySpace.HBM
        or inner_tpu_ms == SEMAPHORE
    ):
      window_params.append(ir.DictAttr.get())
      continue

    rank = len(aval.shape)
    exprs = [ir.AffineConstantExpr.get(0)] * rank
    affine_map = ir.AffineMap.get(len(grid), 0, exprs)
    block_params = dict[str, ir.Attribute](
        transform_indices=ir.AffineMapAttr.get(affine_map),
    )
    window_params.append(ir.DictAttr.get(block_params))
  func_op.attributes["window_params"] = ir.ArrayAttr.get(window_params)


def lower_jaxpr_to_transform_func(
    jaxpr: jax_core.Jaxpr,
    aval: jax_core.AbstractValue,
    *,
    name: str,
    mosaic_grid_mapping: MosaicGridMapping,
    kernel_type: tpu_core.CoreType,
    forward_compatible: bool,
    backend: Any | None,
    dynamic_shape_replacement_fn: DynamicShapeReplacementFn,
    lowering_cache: dict[PallasLoweringCacheKey, func.FuncOp],
    dynamic_shape_env: LoweringDynamicShapeEnv | None = None,
    ir_version: int | None = None,
    bool_memref_type: np.dtype = BOOL_MEMREF_TYPE,
) -> func.FuncOp:
  num_grid = len(mosaic_grid_mapping.grid_types)
  arg_types = [
      *mosaic_grid_mapping.grid_types,
      *mosaic_grid_mapping.scalar_prefetch_types,
  ]
  def body_func(*args):
    grid_indices, scalar_prefetch = split_list(args, [num_grid])
    jaxpr_indices = mosaic_grid_mapping.get_grid_indices(
        grid_indices, maybe_include_mapped_dims=True
    )
    arg_block_shapes = [
        *[()] * len(jaxpr_indices),
        *mosaic_grid_mapping.scalar_prefetch_block_shapes,
    ]

    lowering_context = LoweringContext(
        grid_sizes=cast(tuple[int, ...], mosaic_grid_mapping.grid),
        grid_names=mosaic_grid_mapping.grid_names,
        vmapped_dims=mosaic_grid_mapping.vmapped_dims,
        user_grid_indices=None,
        block_shapes=arg_block_shapes,
        name_stack=source_info_util.NameStack(),
        jax_mesh_context=mosaic_grid_mapping.mesh_info,
        kernel_type=kernel_type,
        traceback_caches=mlir.TracebackCaches(),
        forward_compatible=forward_compatible,
        backend=backend,
        dynamic_shape_replacement_fn=dynamic_shape_replacement_fn,
        lowering_cache=lowering_cache,
        dynamic_shape_env=dynamic_shape_env,
        ir_version=ir_version,
        bool_memref_type=bool_memref_type,
    )
    out = jaxpr_subcomp(lowering_context, jaxpr, *jaxpr_indices,
                        *scalar_prefetch)
    assert isinstance(aval, state.AbstractRef), aval
    # If we have an extended dtype, we need to add 0s for the block indices
    # for the remaining physical dtype.
    out += [ir_constant(0, mlir_type=_dtype_to_ir_type(jnp.int32))] * len(
        _get_aval_physical_dtype_shape(aval.inner_aval)
    )
    return out

  body_func.__name__ = name
  body: Any = func.FuncOp.from_py_func(*arg_types, name=name)(body_func)
  try:
    body.func_op.verify()
  except ir.MLIRError as e:
    raise error_handling.mlir_error_to_verification_error(e) from e
  return body.func_op


def _lower_jaxpr_to_func_common(
    jaxpr: jax_core.Jaxpr,
    *,
    name: str,
    arg_types: list[ir.Type],
    num_grid: int,
    get_jaxpr_indices: Callable[[list[ir.Value]], list[ir.Value]],
    ctx_factory: Callable[[list[ir.Value]], LoweringContext],
    dynamic_shape_replacement_enabled: bool = False,
    core_type: tpu_core.CoreType | None = None,
) -> func.FuncOp:
  def body_func(*args):
    grid_indices = list(args[:num_grid])
    other_args = list(args[num_grid:])

    jaxpr_indices = get_jaxpr_indices(grid_indices)
    lowering_context = ctx_factory(jaxpr_indices)

    return jaxpr_subcomp(lowering_context, jaxpr, *other_args)

  body_func.__name__ = name
  body: Any = func.FuncOp.from_py_func(*arg_types, name=name)(body_func)
  func_op = cast(func.FuncOp, body.func_op)

  if arg_names := jaxpr.debug_info.arg_names:
    for arg, name in zip(func_op.arguments[num_grid:], arg_names):
      arg.set_location(ir.Location.name(name, arg.location))

  if core_type is not None:
    func_op.attributes["tpu.core_type"] = ir.Attribute.parse(
        f"#tpu.core_type<{core_type}>"
    )

  if dynamic_shape_replacement_enabled:
    # Skip verification for dynamic shape replacement - you can potentially
    # produce ir like ex: add(x[placeholder_0, placeholder_1], y[128, 128])
    # which is not valid, but we don't care since we'll run the verifier again
    # after the dynamic shape replacement pass.
    return body.func_op
  try:
    func_op.verify()
  except ir.MLIRError as e:
    raise error_handling.mlir_error_to_verification_error(e) from e
  return func_op


def lower_fun(
    fun: Callable,
    *,
    in_avals: Any | None = None,
) -> Callable:
  """Converts a traceable JAX function `fun` into a lowering rule.

  Can handle PyTree arguments if `in_avals` is provided dynamically, otherwise
  assumes flat arguments matching `ctx.avals_in`.
  """

  def f_lowered(ctx: LoweringRuleContext, *args, **params):
    if in_avals is None:
      # `args` correspond 1:1 to `ctx.avals_in`. Don't flatten them: lowering
      # values such as `KeyScalarBundle` and `AccRef` are pytrees in the
      # tracing registry, but each of them corresponds to a single aval.
      if len(args) != len(ctx.avals_in):
        raise ValueError(
            f"Expected {len(ctx.avals_in)} arguments, got {len(args)}."
        )
      flat_args = args
      args_avals = tuple(ctx.avals_in)
      sub_block_shapes = ctx.block_shapes
    else:
      args_ft = ft.flatten(args)
      in_avals_ft = ft.flatten(in_avals)
      if args_ft.tree != in_avals_ft.tree:
        raise ValueError(
            "args and in_avals pytrees mismatch:\\nargs tree:"
            f" {args_ft.tree}\\navals tree: {in_avals_ft.tree}\\nargs: {args}\\navals:"
            f" {in_avals}"
        )
      flat_args = args_ft.vals
      args_avals = in_avals
      sub_block_shapes = [None] * len(flat_args)

    in_avals_ft = ft.flatten_static_argnums_argnames(
        args_avals, params, (), params.keys())
    debug_info = api_util.debug_info(
        "mosaic lower_fun", fun, args_avals, params,
        static_argnames=tuple(params.keys())
    )

    closed_jaxpr, out_avals_ft = pe.trace_to_jaxpr(
        fun, in_avals_ft, debug_info, requires_low=True
    )

    if closed_jaxpr.consts:
      raise NotImplementedError("lower_fun should not capture constvars")
    jaxpr = pe.convert_constvars_jaxpr(closed_jaxpr)
    sub_lowering_ctx = ctx.lowering_context.replace(
        block_shapes=sub_block_shapes
    )
    out = jaxpr_subcomp(sub_lowering_ctx, jaxpr, *flat_args)
    return out_avals_ft.update(out).unflatten()

  return f_lowered


class LoweringException(Exception):
  pass


def _compute_name_stack_updates(
    old_name_stack: list[str],
    new_name_stack: list[str]
) -> tuple[list[str], list[str]]:
  """Computes the popped/pushed items to the name stack after an update.

  Args:
    old_name_stack: The name stack prior to the update.
    new_name_stack: The name stack after the update.

  Returns:
    popped: A list of names popped from the name stack as part of the update.
    pushed: A list of names pushed to the name stack as part of the update.
  """
  common_prefix_idx = 0
  for i, (old, new) in enumerate(unsafe_zip(old_name_stack, new_name_stack)):
    if old == new:
      common_prefix_idx = i+1
    else:
      break
  return old_name_stack[common_prefix_idx:], new_name_stack[common_prefix_idx:]


def jaxpr_subcomp(
    ctx: LoweringContext,
    jaxpr: jax_core.Jaxpr,
    *args: ir.Value | AccRef | _RefUnionBundle,
) -> list[ir.Value]:
  assert not jaxpr.constvars
  env = {}
  block_shape_env = {}

  def read_block_shape(atom: jax_core.Atom):
    if isinstance(atom, jax_core.Literal):
      return None
    # Not all refs may have block shapes (e.g. those introduced with
    # `jax.empty_ref`), but lowering expects them to exist---so we just return
    # the shape of the ref in this case.
    if atom not in block_shape_env and isinstance(atom.aval, state.AbstractRef):
      return atom.aval.shape
    return block_shape_env.get(atom, None)

  def read_env(atom: jax_core.Atom):
    return atom.val if isinstance(atom, jax_core.Literal) else env[atom]

  def write_env(var: jax_core.Var, val):
    is_valid_type = isinstance(
        val, (ir.Value, KeyScalarBundle, AccRef, _RefUnionBundle)
    )
    assert is_valid_type, type(val)
    env[var] = val

  for invar, bs in zip(jaxpr.invars, ctx.block_shapes):
    block_shape_env[invar] = bs
  foreach(write_env, jaxpr.invars, args)

  initial_name_stack = [scope.name for scope in ctx.name_stack.stack]
  current_name_stack: list[str] = []
  # TODO(justinfu): Handle transform scopes.
  current_name_stack.extend(initial_name_stack)
  for eqn in jaxpr.eqns:
    invals = map(read_env, eqn.invars)
    eqn_name_stack = ctx.name_stack + eqn.source_info.name_stack
    loc = mlir.source_info_to_location(
        ctx, eqn.primitive, eqn_name_stack, eqn.source_info.traceback
    )
    with (source_info_util.user_context(eqn.source_info.traceback), loc,
          eqn.ctx.manager):
      if eqn.primitive in lowering_rules[ctx.kernel_type]:
        if (eqn.primitive, ctx.kernel_type) not in skip_mlir_conversions:
          invals = [
              _ensure_valid_argument(x, cast(ShapedAbstractValue, v.aval))
              for x, v in zip(invals, eqn.invars)
          ]
        avals_in = cast(tuple[ShapedAbstractValue, ...],
                        tuple(v.aval for v in eqn.invars))
        avals_out = cast(tuple[ShapedAbstractValue, ...],
                         tuple(v.aval for v in eqn.outvars))
        block_shapes = tuple(read_block_shape(x) for x in eqn.invars)

        # Insert trace_start and trace_stop ops on named_scope boundaries.
        name_stack = [scope.name for scope in eqn_name_stack.stack]
        popped, pushed = _compute_name_stack_updates(
            current_name_stack, name_stack)
        current_name_stack = name_stack
        for _ in popped:
          tpu.trace_stop()
        for name in pushed:
          tpu.trace_start(message=name, level=10)

        cache_entry = None
        cache_key = None
        rule_context = None

        # TODO(phawkins): allow KeyScalarBundle/AccRef here as well as ir.Value.
        can_cache = _is_cacheable_eqn(eqn) and all(
            isinstance(x, ir.Value) for x in invals
        )
        if can_cache:
          grid_arity = (
              len(ctx.user_grid_indices)
              if (eqn.primitive in _primitives_needing_grid and ctx.user_grid_indices is not None)
              else 0
          )
          cache_key = PallasLoweringCacheKey(
              primitive=eqn.primitive,
              kernel_type=ctx.kernel_type,
              avals_in=avals_in,
              avals_out=avals_out,
              params=tuple(sorted(eqn.params.items())),
              block_shapes=block_shapes,
              grid_arity=grid_arity,
              forward_compatible=ctx.forward_compatible,
              ir_version=ctx.ir_version,
              needs_layout_passes=ctx.needs_layout_passes,
              fuse_transposed_lhs_in_matmul=ctx.fuse_transposed_lhs_in_matmul,
              grid_sizes=ctx.grid_sizes,
              vmapped_dims=ctx.vmapped_dims,
              grid_names=ctx.grid_names,
              core_axis_names=ctx.core_axis_names,
              jax_mesh_context=ctx.jax_mesh_context,
              dynamic_shape_env=(
                  ctx.dynamic_shape_env.snapshot()
                  if ctx.dynamic_shape_env is not None
                  else None
              ),
              bool_memref_type=ctx.bool_memref_type,
          )
          cache_entry = ctx.lowering_cache.get(cache_key, None)

        if cache_entry is None:
          rule_context = LoweringRuleContext(
              ctx,
              cast(Sequence[ShapedAbstractValue], avals_in),
              cast(Sequence[ShapedAbstractValue], avals_out),
              block_shapes,
          )
          if cache_key is not None:
            try:
              cache_entry = _emit_pallas_lowering_rule_as_fun(
                  ctx, eqn.primitive,
                  lowering_rules[ctx.kernel_type][eqn.primitive],
                  rule_context, cast(list[ir.Value], invals), **eqn.params
              )
              if ctx.dynamic_shape_env is not None:
                cache_key = dataclasses.replace(
                    cache_key,
                    dynamic_shape_env=ctx.dynamic_shape_env.snapshot(),
                )
              ctx.lowering_cache[cache_key] = cache_entry
            except UncacheablePrimitiveError:
              pass

        if cache_entry is not None:
          call_args = []
          if eqn.primitive in _primitives_needing_grid and ctx.user_grid_indices is not None:
            call_args.extend(ctx.user_grid_indices)
          assert all(isinstance(x, ir.Value) for x in invals)
          call_args.extend(invals)  # pyrefly: ignore[bad-argument-type]
          outs = jax_mlir_ext.inlined_func_call(
            cache_entry.operation, call_args)

          ans = outs if eqn.primitive.multiple_results else outs[0]
        else:
          # Region rules lower their bodies with `ctx.name_stack`, so set it to
          # the full name stack of the equation while the rule runs. Set it in
          # place rather than copying `ctx`, so that state such as
          # `accumulator_offsets` stays shared.
          saved_name_stack = ctx.name_stack
          ctx.name_stack = eqn_name_stack
          try:
            assert rule_context is not None
            ans = lowering_rules[ctx.kernel_type][eqn.primitive](
                rule_context, *invals, **eqn.params
            )
          except LoweringException:
            raise  # We only add the extra info to the innermost exception.
          except Exception as e:
            if not config.jax_pallas_verbose_errors.value:
              raise
            msg = (f"{type(e).__name__}: {e}\n" +
                  "Additional diagnostics: \n" +
                  f"Failing jaxpr equation: {eqn}\n")
            new_error = LoweringException(msg)
            # We insert the traceback here so that the user code shows
            # up in the traceback for the post-transform error.
            if eqn.source_info.traceback is not None:
              tb = eqn.source_info.traceback.as_python_traceback()
              new_error.__traceback__ = traceback_util.filter_traceback(tb)
            raise new_error from e
          finally:
            ctx.name_stack = saved_name_stack
      else:
        raise NotImplementedError(
            "Unimplemented primitive in Pallas TPU lowering for"
            f" {ctx.kernel_type}: {eqn.primitive.name}. Please file an issue at"
            " https://github.com/jax-ml/jax/issues/new/choose."
        )
      if eqn.primitive.multiple_results:
        foreach(write_env, eqn.outvars, cast(Any, ans))
      else:
        write_env(eqn.outvars[0], ans)

  # Drain the name stack at the end of a jaxpr and insert trace_stop ops.
  popped, pushed = _compute_name_stack_updates(
      current_name_stack, initial_name_stack)
  for _ in popped:
    tpu.trace_stop()
  assert len(pushed) == 0

  outvals = map(read_env, jaxpr.outvars)
  outvals = [
      ir_constant(x) if isinstance(var, jax_core.Literal) else x
      for x, var in zip(outvals, jaxpr.outvars)
  ]
  return outvals


def _ensure_mlir_value(val: object, aval: ShapedAbstractValue) -> ir.Value:
  if isinstance(val, ir.Value):
    return val
  elif isinstance(val, (np.generic, np.ndarray, int, float)):
    return ir_constant(val, _dtype_to_ir_type(aval.dtype))
  else:
    raise RuntimeError(
        f"Unsupported argument to a JAX primitive of type: {type(val)}"
    )


def _ensure_valid_argument(
    val: object, aval: ShapedAbstractValue
) -> ir.Value | AccRef | KeyScalarBundle | _RefUnionBundle:
  if isinstance(val, (AccRef, KeyScalarBundle, _RefUnionBundle)):
    return val
  return _ensure_mlir_value(val, aval)


@register_lowering_rule(state_primitives.get_p, ensure_mlir_values=False)
def _get_lowering_rule(
    ctx: LoweringRuleContext, ref, *idx, tree,
):
  indexers = tree_util.tree_unflatten(tree, idx)
  indexers_avals = tree_util.tree_unflatten(tree, ctx.avals_in[1:])
  # Call _load_lowering_rule (since it's more general)
  ref_aval, *_ = ctx.avals_in
  args_flat, args_tree = tree_util.tree_flatten((ref, indexers, None))
  avals_flat = tree_util.tree_leaves((ref_aval, indexers_avals, None))
  ctx = ctx.replace(
      avals_in=avals_flat,
      block_shapes=[ctx.block_shapes[0], *[None] * (len(avals_flat) - 1)],
  )
  return _load_lowering_rule(ctx, *args_flat, args_tree=args_tree)


@register_lowering_rule(state_primitives.swap_p, ensure_mlir_values=False)
def _swap_lowering_rule(
    ctx: LoweringRuleContext,
    ref,
    val,
    *idx,
    tree
):
  indexers = tree_util.tree_unflatten(tree, idx)
  indexers_avals = tree_util.tree_unflatten(tree, ctx.avals_in[2:])
  # Call _masked_swap_lowering_rule (since it's more general)
  ref_aval, val_aval, *_ = ctx.avals_in
  assert isinstance(ref_aval, state.AbstractRef)
  if isinstance(ref_aval.memory_space, tpu_core.AccMemorySpace):
    raise ValueError("Storing into an accumulator is not supported.")
  args_flat, args_tree = tree_util.tree_flatten((ref, indexers, val, None))
  avals_flat = tree_util.tree_leaves(
      (ref_aval, indexers_avals, val_aval, None)
  )
  ctx = ctx.replace(
      avals_in=avals_flat,
      block_shapes=[ctx.block_shapes[0], *[None] * (len(avals_flat) - 1)],
  )
  return _masked_swap_lowering_rule(ctx, *args_flat, args_tree=args_tree)


def _make_index(s):
  if isinstance(s, (int, np.ndarray)):
    return ir_constant(s, ir.IndexType.get())
  if s.type == ir.IndexType.get():
    return s
  return arith.index_cast(ir.IndexType.get(), s)


def _maybe_cast_to_index(cast_to_index, x):
  if cast_to_index:
    return _make_index(x)
  return _ensure_mlir_value(x, aval=pallas_core.index_map_grid_aval)


def _index_to_start_size_stride(
    idx: Any, cast_to_index: bool
) -> tuple[ir.Value, int | ir.Value, int, bool]:
  assert not isinstance(idx, slice)
  if isinstance(idx, indexing.Slice):
    start = _maybe_cast_to_index(cast_to_index, idx.start)
    size = idx.size
    stride = idx.stride
    squeeze = False
  elif isinstance(idx, int):
    start = _maybe_cast_to_index(cast_to_index, idx)
    size = 1
    stride = 1
    squeeze = True
  else:
    if np.shape(idx):
      raise ValueError(f"Can only use ()-shaped and slice indexing: {idx}")
    start = _maybe_cast_to_index(cast_to_index, idx)
    size = 1
    stride = 1
    squeeze = True
  return start, size, stride, squeeze  # pyrefly: ignore[bad-return]


def _indexer_to_start_size_stride(
    indexer: NDIndexer,
    ref_block_shape: tuple[int | pallas_core.Squeezed, ...],
    *,
    cast_to_index: bool,
) -> tuple[
    tuple[ir.Value, ...],
    tuple[int | ir.Value, ...],
    tuple[int, ...],
    tuple[bool, ...],
    tuple[int | pallas_core.Squeezed, ...],
]:
  indices_iter = iter(indexer.indices)
  starts, sizes, strides, squeeze_dims = [], [], [], []
  for s in ref_block_shape:
    match s:
      case pallas_core.Squeezed():
        start = _maybe_cast_to_index(cast_to_index, 0)
        size = 1
        stride = 1
        squeeze_dim = True
      case _:
        idx = cast(Any, next(indices_iter))
        start, size, stride, squeeze_dim = _index_to_start_size_stride(
            idx, cast_to_index
        )
    starts.append(start)
    sizes.append(size)
    strides.append(stride)
    squeeze_dims.append(squeeze_dim)
  next_index = next(indices_iter, None)
  assert next_index is None, (indexer.indices, ref_block_shape)
  new_ref_block_shape = tuple(s for s, squeeze in zip(sizes, squeeze_dims)
                              if not squeeze)
  return (
      tuple(starts),
      tuple(sizes),
      tuple(strides),
      tuple(squeeze_dims),
      new_ref_block_shape,
  )


def _slice_memref(
    ref: ir.Value,
    indexer: NDIndexer,
    ref_aval: state.AbstractRef,
    ref_block_shape: tuple[int | pallas_core.Squeezed, ...],
) -> tuple[ir.Value, tuple[int | pallas_core.Squeezed, ...]]:
  assert ref_block_shape is not None
  starts, sizes, strides, squeeze_dims, ref_block_shape = (
      _indexer_to_start_size_stride(
          indexer,
          ref_block_shape,
          cast_to_index=False,
      )
  )
  if not all((s is None or s == 1) for s in strides):
    raise NotImplementedError("Strided slices of references are unsupported.")

  ir_dynamic_size = ir.ShapedType.get_dynamic_size()
  static_starts: list[int] = []
  for s in starts:
    if not isinstance(s, ir.Value):
      static_starts.append(s)
    elif (v := _fold_and_get_constant_value(s)) is not None:
      static_starts.append(v)
    else:
      static_starts.append(ir_dynamic_size)

  static_sizes: list[int] = []
  dynamic_sizes: list[ir.Value] = []
  for s in sizes:
    if not isinstance(s, ir.Value):
      static_sizes.append(s)
    elif (v := _fold_and_get_constant_value(s)) is not None:
      static_sizes.append(v)
    else:
      static_sizes.append(ir_dynamic_size)
      dynamic_sizes.append(s)

  ref_ty = ir.MemRefType(ref.type)
  out_ty = ir.MemRefType.get(
      static_sizes, ref_ty.element_type, memory_space=ref_ty.memory_space
  )
  out = tpu.memref_slice(out_ty, ref, starts, dynamic_sizes)
  if any(squeeze_dims):
    # We need to squeeze out some dimensions.
    ref_ty = out_ty
    del out_ty
    out_ty = ir.MemRefType.get(
        [dim for i, dim in enumerate(ref_ty.shape) if not squeeze_dims[i]],
        ref_ty.element_type,
        memory_space=ref_ty.memory_space
    )
    out = tpu.memref_squeeze(out_ty, out)
  return out, ref_block_shape


def _bitcast_memref(
    ref: ir.Value,
    bitcaster: state_types.BitcastTransform,
    ref_aval: state.AbstractRef,
    ref_block_shape: tuple[int | pallas_core.Squeezed, ...],
) -> tuple[ir.Value, tuple[int | pallas_core.Squeezed, ...]]:
  src_bitwidth = dtypes.itemsize_bits(ref_aval.dtype)
  dst_bitwidth = dtypes.itemsize_bits(bitcaster.dtype)
  if src_bitwidth != dst_bitwidth:
    if len(ref_block_shape) < 2:
      raise NotImplementedError(
          "Bitcast 1D ref with bitwidth change is not supported."
      )
    if ref_block_shape[-2] is pallas_core.squeezed:
      raise NotImplementedError(
          "Bitcast a ref whose 2nd minormost dimension is squeezed when"
          " bitwidth changes."
      )
  out_aval = bitcaster.transform_type(ref_aval)
  ref_ty = ir.MemRefType(ref.type)
  target_ref_ty = ir.MemRefType.get(
      out_aval.shape,
      _dtype_to_ir_type(out_aval.dtype),
      memory_space=ref_ty.memory_space,
  )
  new_ref_block_shape = list(ref_block_shape)
  if (
      len(new_ref_block_shape) >= 2
      and new_ref_block_shape[-2] is not pallas_core.squeezed
  ):
    new_ref_block_shape[-2] = (
        # pyrefly: ignore[unsupported-operation]  # pyrefly#1094
        new_ref_block_shape[-2] * src_bitwidth // dst_bitwidth
    )
  return (
      tpu.memref_bitcast(target_ref_ty, ref),
      tuple(new_ref_block_shape),
  )


def _reshape_memref(
    ref: ir.Value,
    reshaper: state_types.ReshapeTransform,
    ref_aval: state.AbstractRef,
    ref_block_shape: tuple[int | pallas_core.Squeezed, ...],
) -> tuple[ir.Value, tuple[int, ...]]:
  if len(ref_block_shape) < 2:
    raise NotImplementedError("Reshape 1D ref is not supported.")
  if (
      ref_block_shape[-2] is pallas_core.squeezed
      or ref_block_shape[-1] is pallas_core.squeezed
  ):
    raise NotImplementedError(
        "Reshape a ref with squeezed dimension on last two dimensions."
    )
  num_elements = math.prod(map(pallas_core.get_block_size, ref_block_shape))
  if num_elements != math.prod(reshaper.shape):
    raise ValueError(
        f"Reshape a ref with different number of elements: {ref_block_shape} "
        f"vs {reshaper.shape}"
    )
  ref_ty = ir.MemRefType(ref.type)
  target_ref_ty = ir.MemRefType.get(
      reshaper.shape,
      ref_ty.element_type,
      memory_space=ref_ty.memory_space,
  )
  return (
      tpu.memref_reshape(target_ref_ty, ref),
      reshaper.shape,
  )


def _pad_memref(
    ref: ir.Value,
    padder: pallas_core.PadTransform,
    ref_block_shape: tuple[int | pallas_core.Squeezed, ...],
) -> tuple[ir.Value, tuple[int | pallas_core.Squeezed, ...]]:
  ref_ty = ir.MemRefType(ref.type)
  padded_iter = iter(padder.shape)
  new_shape: list[int] = []
  new_block_shape: list[int | pallas_core.Squeezed] = []
  for ir_dim, s in zip(ref_ty.shape, ref_block_shape):
    if isinstance(s, pallas_core.Squeezed):
      new_shape.append(ir_dim)
      new_block_shape.append(s)
    else:
      d = next(padded_iter)
      new_shape.append(d)
      new_block_shape.append(d)
  assert next(padded_iter, None) is None
  target_ref_ty = ir.MemRefType.get(
      new_shape,
      ref_ty.element_type,
      memory_space=ref_ty.memory_space,
  )
  return (
      tpu.memref_pad(target_ref_ty, ref),  # pyrefly: ignore[missing-attribute]
      tuple(new_block_shape),
  )


def _memory_space_cast_memref(
    ref: ir.Value[ir.MemRefType],
    caster: state_types.MemorySpaceCastTransform,
    ref_block_shape: tuple[int | pallas_core.Squeezed, ...],
    kernel_type: tpu_core.CoreType,
) -> tuple[ir.Value, tuple[int | pallas_core.Squeezed, ...]]:
  target_memory_space = _memory_space_to_mosaic_attribute(
      caster.memory_space, kernel_type
  )
  target_ref_ty = ir.MemRefType.get(
      ref.type.shape,
      ref.type.element_type,
      memory_space=target_memory_space,
  )
  return memref.memory_space_cast(target_ref_ty, ref), ref_block_shape


def _slice_shared_memref(
    ref: ir.Value,
    ref_aval: state.AbstractRef,
    ref_block_shape: tuple[int | pallas_core.Squeezed, ...],
) -> tuple[ir.Value, tuple[int | pallas_core.Squeezed, ...]]:
  if isinstance(ref_block_shape[-1], pallas_core.Squeezed):
    raise NotImplementedError(
        "Cannot slice subcore VMEM from a ref with a squeezed trailing"
        " dimension."
    )
  ref_ty = ir.MemRefType(ref.type)
  vmem_memory_space = ir.Attribute.parse("#tpu.memory_space<vmem>")
  num_subcores = sc_core.get_sparse_core_info().num_subcores
  vmem_shape = (*ref_ty.shape[:-1], ref_ty.shape[-1] // num_subcores)
  target_ref_ty = ir.MemRefType.get(
      vmem_shape,
      _dtype_to_ir_type(ref_aval.dtype),
      memory_space=vmem_memory_space,
  )
  new_block_shape = (
      *ref_block_shape[:-1],
      ref_block_shape[-1] // num_subcores,
  )
  return tpu.shared_memref_slice(target_ref_ty, ref), new_block_shape


def _transform_ref(
    ref,
    ref_ty,
    ref_block_shape,
    transforms=(),
    *,
    kernel_type: tpu_core.CoreType = tpu_core.CoreType.TC,
):
  # Unwrap the refs if they are TransformedRefs.
  if transforms == () and isinstance(ref, state.TransformedRef):
    ref, transforms = _get_ref_and_transforms(ref)
  if isinstance(ref_ty, state.TransformedRef):
    ref_ty, _ = _get_ref_and_transforms(ref_ty)
  if isinstance(ref_block_shape, state.TransformedRef):
    ref_block_shape, _ = _get_ref_and_transforms(ref_block_shape)
  assert not isinstance(ref_ty, state.TransformedRef)
  assert not isinstance(ref_block_shape, state.TransformedRef)
  assumption = None
  for transform in transforms:
    match transform:
      case pallas_core.ExtractAliasedRef(_, idx):
        ref = ref.refs[idx]
        member_aval = transform.transform_type(ref_ty)
        ref_block_shape = _maybe_physicalize_block_shape(
            member_aval, member_aval.shape
        )
      case NDIndexer():
        ref, ref_block_shape = _slice_memref(
            ref, transform, ref_ty, ref_block_shape
        )
      case state_types.BitcastTransform():
        ref, ref_block_shape = _bitcast_memref(
            ref, transform, ref_ty, ref_block_shape
        )
      case state_types.ReshapeTransform():
        ref, ref_block_shape = _reshape_memref(
            ref, transform, ref_ty, ref_block_shape
        )
      case pallas_core.PadTransform():
        if kernel_type != tpu_core.CoreType.TC:
          raise NotImplementedError(
              f"pad_ref is only supported on TensorCore. Got {kernel_type}."
          )
        ref, ref_block_shape = _pad_memref(ref, transform, ref_block_shape)
      case state_types.MemorySpaceCastTransform():
        ref, ref_block_shape = _memory_space_cast_memref(
            ref, transform, ref_block_shape, kernel_type
        )
      case sc_core.SharedMemRefSliceTransform():
        if kernel_type != tpu_core.CoreType.SC_VECTOR_SUBCORE:
          raise ValueError(
              "Slicing VMEM_SHARED to VMEM is supported only on"
              f" SC_VECTOR_SUBCORE. Got {kernel_type}."
          )
        ref, ref_block_shape = _slice_shared_memref(
            ref, ref_ty, ref_block_shape
        )
      case state_types.SelectTransform():
        raise NotImplementedError(
            "_transform_ref() only supports single ref transforms. Got:"
            f" {ref = }, {ref_ty = }, {ref_block_shape = }, {transforms = }"
        )
      case tpu_core.AccessAssumptionTransform(new_assumption):
        assumption = (
            new_assumption
            if assumption is None
            else assumption.union(new_assumption)
        )
      case _:
        raise NotImplementedError(f"Unsupported transform: {transform}")
    ref_ty = transform.transform_type(ref_ty)
  if assumption is not None:
    if assumption.no_hazard or assumption.no_hazard_no_deps:
      memory_space = getattr(ref_ty, "memory_space", None)
      if isinstance(memory_space, pallas_core.CoreMemorySpace):
        memory_space = memory_space.memory_space
      if memory_space != tpu_core.MemorySpace.VMEM:
        raise ValueError(
            "Hazard overrides ('no_hazard' or 'no_hazard_no_deps') are only"
            f" valid for VMEM references, but got memory space: {memory_space}"
        )
    ref = tpu.annotate(
        ref,
        no_store=assumption.no_store,
        no_bank_conflict=assumption.no_bank_conflict,
        no_hazard=assumption.no_hazard,
        no_hazard_no_deps=assumption.no_hazard_no_deps,
    )
  return ref, ref_block_shape


@register_lowering_rule(
    tpu_primitives.has_memory_space_p,
    kernel_types=[*tpu_core.CoreType]
)
def _has_memory_space_lowering_rule(
    ctx: LoweringRuleContext, ref, *, memory_space
):
  target_memory_space = _memory_space_to_mosaic_attribute(
      memory_space, ctx.lowering_context.kernel_type
  )
  return tpu.memref_memory_space_is(ref, target_memory_space)


@functools.partial(
    tree_util._register_dataclass,
    data_fields=["scalars"],
    meta_fields=["key_shape"],
    registry=ft.tracing_registry,
)
@dataclasses.dataclass(frozen=True)
class KeyScalarBundle:
  """A container class for PRNG key data.

  We pass around keys as a KeyScalarBundle in the lowering pass rather than
  as a vector, since we want the key data to live in scalar registers rather
  than vector registers. This special dataclass exists so we can return
  multiple scalar values from load_op, because the load_op primitive does
  not allow multiple results.

  Attributes:
    scalars: A list of OpResults representing scalar key data during the
      lowering pass.
  """
  key_shape: tuple[int, ...]
  scalars: Sequence[ir.OpResult]


@functools.partial(
    tree_util._register_dataclass,
    data_fields=["refs"],
    meta_fields=[],
    registry=ft.tracing_registry,
)
@dataclasses.dataclass(frozen=True)
class _RefUnionBundle:
  refs: tuple[ir.Value, ...]

def _canonicalize_transforms_to_indexer(
      ref_aval,
      transforms,
      transforms_avals,
):
  if not transforms:
    prev_transforms, idx = [], NDIndexer.make_trivial_indexer(ref_aval.shape)
  else:
    if not isinstance(transforms[-1], NDIndexer):
      new_ref_aval = state.transform_type(transforms, ref_aval)
      assert isinstance(new_ref_aval, state.AbstractRef)
      idx = NDIndexer.make_trivial_indexer(new_ref_aval.shape)
      prev_transforms = transforms
    else:
      (*prev_transforms, idx) = transforms
      (*_, idx_aval) = transforms_avals
      if any(
          (not isinstance(a, primitives.Slice) and a.shape)
          for a in idx_aval.indices
      ):
        raise ValueError("Cannot do int indexing on TPU")
  return prev_transforms, idx


@register_lowering_rule(primitives.load_p, ensure_mlir_values=False)
def _load_lowering_rule(ctx: LoweringRuleContext, *args_flat, args_tree):
  ref, transforms, mask = args_tree.unflatten(args_flat)
  ref_aval, transforms_avals, _ = args_tree.unflatten(ctx.avals_in)
  prev_transforms, idx = _canonicalize_transforms_to_indexer(
      ref_aval, transforms, transforms_avals
  )
  if mask is not None:
    raise NotImplementedError
  if isinstance(ref_aval.memory_space, tpu_core.AccMemorySpace):
    raise ValueError(
        "Loading from an accumulator is not supported. Use `matmul_pop` "
        "instead, which will additionally zero out the accumulator."
    )

  ref_block_shape, *_ = ctx.block_shapes
  ref, ref_block_shape = _transform_ref(
      ref,
      ref_aval,
      ref_block_shape,
      prev_transforms,
      kernel_type=ctx.lowering_context.kernel_type,
  )
  ref_type = ir.MemRefType(ref.type)
  is_smem_load = str(ref_type.memory_space) == "#tpu.memory_space<smem>"
  (aval_out,) = ctx.avals_out
  if isinstance(aval_out.dtype, prng.KeyTy) and pl_random.is_pallas_impl(
      aval_out.dtype._impl
  ):
    # TODO(justinfu): Merge this with standard extended dtype handling.
    if not is_smem_load:
      raise ValueError("PRNG keys must be loaded from SMEM. Did you set "
                       "the memory space to MemorySpace.SMEM in the "
                       "BlockSpec for the PRNG key input?")
    return _prng_key_load_lowering_rule(ctx, *args_flat, args_tree=args_tree)
  if should_physicalize_dtype(aval_out.dtype):
    # pyrefly: ignore[bad-argument-type]
    physical_element_aval = jax_core.physical_element_aval(aval_out.dtype)
    idx = cast(NDIndexer, idx)
    if idx.int_indexer_shape:
      raise NotImplementedError()
    elt_slices = [
        indexing.Slice(0, size) for size in physical_element_aval.shape]
    idx = NDIndexer(
        indices=idx.indices + tuple(elt_slices),
        shape=idx.shape + physical_element_aval.shape,
        int_indexer_shape=(),
    )
    physical_out_dtype = physical_element_aval.dtype
    physical_out_shape = jax_core.physical_shape(
        aval_out.shape, aval_out.dtype
    )
  else:
    physical_out_dtype = aval_out.dtype
    physical_out_shape = aval_out.shape
  if not is_smem_load and not ref_block_shape:
    raise NotImplementedError(
        "Indexing into a ()-shaped Ref not yet supported on TPU.")
  starts, sizes, strides, _, _ = _indexer_to_start_size_stride(
      idx,
      ref_block_shape,
      cast_to_index=True,
  )
  need_stride = not all((s is None or s == 1) for s in strides)
  if is_smem_load:
    if ctx.avals_out[0].shape:
      raise ValueError("Can only load scalars from SMEM")
    return _maybe_cast_load_to_bool(ctx, aval_out, memref.load(ref, starts))
  elif str(ref_type.memory_space) != "#tpu.memory_space<vmem>":
    extra = ""
    if str(ref_type.memory_space) == "#tpu.memory_space<any>":
      extra = " ANY memory space can only be accessed using async_copy."
    raise ValueError(
        "Loads are only allowed on VMEM and SMEM references." + extra
    )
  load_aval = jax_core.ShapedArray(sizes, dtype=physical_out_dtype)
  if need_stride:
    load_val = tpu.strided_load(
        ctx.aval_to_ir_type(load_aval, is_kernel_boundary=True),
        ref,
        starts,
        strides,
    )
  else:
    load_val = vector.load(
        ctx.aval_to_ir_type(load_aval, is_kernel_boundary=True),
        ref,
        starts,
    )
  if load_aval != aval_out:
    if physical_out_shape:
      vec_type = ir.VectorType.get(
          ctx.lowering_context.dynamic_shape_replacement_fn(
              physical_out_shape
          ),
          _dtype_to_ir_type(physical_out_dtype,
                            is_kernel_boundary=True,
                            bool_memref_type=ctx.bool_memref_type))
      load_val = vector.shape_cast(vec_type, load_val)
    else:
      load_val = vector.extract(load_val, [], [0] * len(load_aval.shape))
  return _maybe_cast_load_to_bool(ctx, aval_out, load_val)

def _prng_key_load_lowering_rule(ctx: LoweringRuleContext, *args_flat, args_tree) -> KeyScalarBundle:
  """Lowering rule for loading PRNG keys from SMEM.

  PRNG key loads are currently lowered as a list of scalar loads from SMEM,
  rather than a single vector load.
  We store these scalars in a bundle type called KeyScalarBundle, which has
  special case handling for functions that consume the key such as set_seed.
  """
  ref, transforms, _ = args_tree.unflatten(args_flat)
  ref_aval, transforms_avals, _ = args_tree.unflatten(ctx.avals_in)
  prev_transforms, idx = _canonicalize_transforms_to_indexer(
      ref_aval, transforms, transforms_avals
  )
  (aval_out,) = ctx.avals_out
  assert isinstance(aval_out.dtype, prng.KeyTy)
  key_shape = aval_out.dtype._impl.key_shape
  ref_block_shape, *_ = ctx.block_shapes
  idx = cast(NDIndexer, idx)
  ref, ref_block_shape = _transform_ref(
      ref,
      ref_aval,
      ref_block_shape,
      prev_transforms,
      kernel_type=ctx.lowering_context.kernel_type,
  )

  if len(key_shape) != 2:
    raise NotImplementedError("Seed key_data must be 1D.")
  if key_shape[0] != 1:
    raise NotImplementedError("Leading dimension of seed key_data must be 1.")
  if not all(s == 1 for s in idx.shape):
    raise NotImplementedError("Can only load a single key per load.")
  assert ref_block_shape[-2:] == key_shape, f"{ref_block_shape=} {key_shape=}"

  load_ops = []
  for i in range(key_shape[1]):
    ref_shape = tuple(
        dim for dim in ref_block_shape if dim is not pallas_core.squeezed
    )
    scalar_idx = NDIndexer(
        indices=(*idx.indices, 0, i), shape=ref_shape, int_indexer_shape=()
    )
    starts, _, _, _, _ = _indexer_to_start_size_stride(
        scalar_idx,
        ref_block_shape,
        cast_to_index=True,
    )
    load_ops.append(memref.load(ref, starts))
  return KeyScalarBundle(scalars=load_ops, key_shape=tuple(key_shape))


def _maybe_cast_load_to_bool(
    ctx: LoweringRuleContext, out_aval, val: ir.Value
) -> ir.Value:
  """Casts a memref load value to bool if the requested value is a bool.

  Mosaic does not support boolean-type memrefs, since booleans
  typically live in mask registers. We instead load booleans as integers from
  memrefs and move them to mask registers on load using this function.

  Args:
    out_aval: The output aval of the load.
    val: The input value.

  Returns:
    The casted value.
  """
  if out_aval.dtype != jnp.bool_:
    return val
  pred = _cmpsi_lowering_types[lax.ne_p]
  predicate = ir.IntegerAttr.get(ir.IntegerType.get_signless(64), pred)
  if out_aval.shape:  # Vector case.
    load_vector_type = ctx.aval_to_ir_type(out_aval, is_kernel_boundary=True)
    const_zero = ir.IntegerAttr.get(load_vector_type.element_type, 0)
    vector_zeros = arith.constant(
        load_vector_type,
        ir.DenseElementsAttr.get_splat(load_vector_type, const_zero)
    )
    return arith.cmpi(predicate, val, vector_zeros)
  else:  # Scalar case.
    i32 = ir.IntegerType.get_signless(32)
    if val.type != i32:
      val = arith.extui(i32, val)
    const_zero = arith.constant(i32, ir.IntegerAttr.get(i32, 0))
    return arith.cmpi(predicate, val, const_zero)


def _maybe_cast_store_to_memref_type(
    ctx: LoweringRuleContext, expected_aval, val: ir.Value
) -> ir.Value:
  """Casts a boolean value back to an integer for storing in a memref."""
  if expected_aval.dtype != jnp.bool_:
    return val
  int_out_type = ctx.aval_to_ir_type(expected_aval, is_kernel_boundary=True)
  i32 = ir.IntegerType.get_signless(32)
  if not expected_aval.shape and int_out_type != i32:
    return arith.trunci(int_out_type, arith.extui(i32, val))
  return arith.extui(int_out_type, val)


@register_lowering_rule(primitives.swap_p, ensure_mlir_values=False)
def _masked_swap_lowering_rule(
    ctx: LoweringRuleContext, *args_flat, args_tree
):
  ref, transforms, val, mask = args_tree.unflatten(args_flat)
  ref_aval, transforms_avals, val_aval, mask_aval = args_tree.unflatten(
      ctx.avals_in
  )
  prev_transforms, idx = _canonicalize_transforms_to_indexer(
      ref_aval, transforms, transforms_avals
  )

  if mask is not None:
    if  val_aval.dtype.itemsize != 4:
      raise NotImplementedError("masked swap with non-32-bit data")
    if val_aval.shape != mask_aval.shape:
      raise ValueError(
          "Expected value and mask to have the same shape, but got"
          f" value shape {val_aval.shape} vs. mask shape {mask_aval.shape}."
      )

  ref_block_shape, *_ = ctx.block_shapes
  ref, ref_block_shape = _transform_ref(
      ref,
      ref_aval,
      ref_block_shape,
      prev_transforms,
      kernel_type=ctx.lowering_context.kernel_type,
  )

  ref_type = ir.MemRefType(ref.type)
  memory_space = str(ref_type.memory_space)
  is_smem_store = memory_space == "#tpu.memory_space<smem>"
  is_vmem_store = memory_space == "#tpu.memory_space<vmem>"
  (aval_out,) = ctx.avals_out
  if not isinstance(val, ir.Value):
    val = ir_constant(val, mlir_type=_dtype_to_ir_type(val_aval.dtype))
  if not is_smem_store and not ref_block_shape:
    raise NotImplementedError(
        "Indexing into a ()-shaped Ref not yet supported on TPU.")

  starts, _, strides, _, _ = _indexer_to_start_size_stride(
      idx,
      ref_block_shape,
      cast_to_index=True,
  )
  need_stride = not all((s is None or s == 1) for s in strides)

  if is_smem_store:
    if mask is not None:
      raise ValueError("SMEM store does not support masks")
    if val_aval.shape:
      raise ValueError("Can only store scalars to SMEM")
    result = memref.load(ref, starts)
    result = _maybe_cast_load_to_bool(ctx, val_aval, result)
    val = _maybe_cast_store_to_memref_type(ctx, val_aval, val)
    memref.store(val, ref, starts)
    return result

  if not is_vmem_store:
    extra = ""
    if memory_space == "#tpu.memory_space<any>":
      extra = " ANY memory space can only be accessed using async_copy."
    raise ValueError(
        "Loads and stores are only allowed on VMEM and SMEM references." + extra
    )

  # handling VMEM store below
  if not val_aval.shape:
    raise ValueError("Cannot store scalars to VMEM")

  mem_slice_shape = list(aval_out.shape)
  for i, a in enumerate(idx.indices):
    if not isinstance(a, primitives.Slice):
      mem_slice_shape.insert(i, 1)
  mem_slice_shape_iter = iter(mem_slice_shape)
  mem_slice_shape = [
      1 if b is pallas_core.squeezed else next(mem_slice_shape_iter)
      for b in ref_block_shape
  ]
  mem_aval = aval_out.update(
      shape=tuple(mem_slice_shape), sharding=jax_core.get_cur_mesh_sharding()
  )
  mem_aval_vec_type = ir.VectorType.get(
      ctx.lowering_context.dynamic_shape_replacement_fn(mem_aval.shape),
      _dtype_to_ir_type(mem_aval.dtype, is_kernel_boundary=True,
                        bool_memref_type=ctx.bool_memref_type)
  )
  if need_stride:
    result = tpu.strided_load(mem_aval_vec_type, ref, starts, strides)
  else:
    result = vector.load(mem_aval_vec_type, ref, starts)
  val = _maybe_cast_store_to_memref_type(ctx, val_aval, val)
  if mem_aval != aval_out:
    if not aval_out.shape:
      raise ValueError("Cannot swap scalars to VMEM.")
    # We are slicing a scalar so provided dummy 1 indices
    result_vec_type = ir.VectorType.get(
        ctx.lowering_context.dynamic_shape_replacement_fn(aval_out.shape),
        _dtype_to_ir_type(aval_out.dtype, is_kernel_boundary=True,
                          bool_memref_type=ctx.bool_memref_type))
    result = vector.shape_cast(result_vec_type, result)
    val_vec_type = ir.VectorType.get(
        ctx.lowering_context.dynamic_shape_replacement_fn(mem_aval.shape),
        _dtype_to_ir_type(mem_aval.dtype, is_kernel_boundary=True,
                          bool_memref_type=ctx.bool_memref_type))
    val = vector.shape_cast(val_vec_type, val)
    if mask is not None:
      mask_vec_type = ir.VectorType.get(
          ctx.lowering_context.dynamic_shape_replacement_fn(mem_aval.shape),
          _dtype_to_ir_type(mask_aval.dtype)
      )
      mask = vector.shape_cast(mask_vec_type, mask)
  result = _maybe_cast_load_to_bool(ctx, val_aval, result)

  if need_stride:
    if mask is not None:
      raise NotImplementedError("masked swap with strided store")
    tpu.strided_store(val, ref, starts, strides)
  else:
    tpu.vector_store(val, ref, starts, strides=[], mask=mask)
  return result


@register_lowering_rule(
    primitives.multiple_of_p, kernel_types=[*tpu_core.CoreType]
)
def _multiple_of_lowering_rule(ctx: LoweringRuleContext, val, *, values):
  del ctx
  for multiple in values:
    val = tpu.assume_multiple(val, multiple)
  return val


def reduce_lowering_rule(type_to_kind, type_to_identity):
  def _lowering_rule(ctx: LoweringRuleContext, x, *, axes, **kwargs):
    (x_aval,) = ctx.avals_in

    if jnp.issubdtype(x_aval.dtype, jnp.floating):
      kind = type_to_kind[jnp.floating]
      val = type_to_identity[jnp.floating]
      val = ir.FloatAttr.get(ctx.aval_to_ir_type(x_aval, shape=()), val)
    elif x_aval.dtype == jnp.int32:
      kind = type_to_kind[jnp.signedinteger]
      val = type_to_identity[jnp.signedinteger]
      val = ir.IntegerAttr.get(ir.IntegerType.get_signless(32), val)
    elif jnp.issubdtype(x_aval.dtype, jnp.unsignedinteger):
      raise NotImplementedError(
          "Reductions over unsigned integers not implemented."
      )
    else:
      raise NotImplementedError(
          f"Reductions over {x_aval.dtype} not implemented.")
    out_type = ctx.aval_to_ir_type(ctx.avals_out[0])
    if ctx.avals_out[0].shape:
      val = ir.DenseElementsAttr.get_splat(out_type, val)
    acc = arith.constant(out_type, val)
    return vector.multi_reduction(kind, x, acc, axes)
  return _lowering_rule


REDUCE_MAX_KINDS = {
    jnp.floating: vector.CombiningKind.MAXIMUMF,
    jnp.signedinteger: vector.CombiningKind.MAXSI,
    jnp.unsignedinteger: vector.CombiningKind.MAXUI,
}
REDUCE_MAX_IDENTITY = {
    jnp.floating: float("-inf"),
    jnp.signedinteger: np.iinfo(np.int32).min,
}
_reduce_max_lowering_rule = reduce_lowering_rule(
    REDUCE_MAX_KINDS, REDUCE_MAX_IDENTITY
)
register_lowering_rule(lax.reduce_max_p)(_reduce_max_lowering_rule)


REDUCE_MIN_KINDS = {
    jnp.floating: vector.CombiningKind.MINIMUMF,
    jnp.signedinteger: vector.CombiningKind.MINSI,
    jnp.unsignedinteger: vector.CombiningKind.MINUI,
}
REDUCE_MIN_IDENTITY = {
    jnp.floating: float("inf"),
    jnp.signedinteger: np.iinfo(np.int32).max,
}
_reduce_min_lowering_rule = reduce_lowering_rule(
    REDUCE_MIN_KINDS, REDUCE_MIN_IDENTITY
)
register_lowering_rule(lax.reduce_min_p)(_reduce_min_lowering_rule)


REDUCE_SUM_KINDS = {
    jnp.floating: vector.CombiningKind.ADD,
    jnp.signedinteger: vector.CombiningKind.ADD,
    jnp.unsignedinteger: vector.CombiningKind.ADD,
}
REDUCE_SUM_IDENTITY = {
    jnp.floating: 0.0,
    jnp.signedinteger: 0,
}
_reduce_sum_lowering_rule = reduce_lowering_rule(
    REDUCE_SUM_KINDS, REDUCE_SUM_IDENTITY
)
register_lowering_rule(lax.reduce_sum_p)(_reduce_sum_lowering_rule)


@register_lowering_rule(lax.reduce_and_p, kernel_types=[*tpu_core.CoreType])
def _reduce_and_lowering_rule(ctx: LoweringRuleContext, x, *, axes):
  def _proxy_reduce(arg, *, axes):
    # Mosaic currently only supports float reductions, so we cast the boolean
    # arg to a float and use reduce_min to implement reduce_and.
    # TODO(b/351017807): Implement this logic in Mosaic MultiDimReductionOp
    # instead.
    float_arg = jnp.where(arg, 1.0, 0.0)
    return jnp.min(float_arg, axis=axes) > 0.0
  proxy_lowering = lower_fun(_proxy_reduce)
  return proxy_lowering(ctx, x, axes=axes)


@register_lowering_rule(lax.reduce_or_p, kernel_types=[*tpu_core.CoreType])
def _reduce_or_lowering_rule(ctx: LoweringRuleContext, x, *, axes):
  def _proxy_reduce(arg, *, axes):
    # Mosaic currently only supports float reductions, so we cast the boolean
    # arg to a float and use reduce_max to implement reduce_or.
    # TODO(b/351017807): Implement this logic in Mosaic MultiDimReductionOp
    # instead.
    float_arg = jnp.where(arg, 1.0, 0.0)
    return jnp.max(float_arg, axis=axes) > 0.0
  proxy_lowering = lower_fun(_proxy_reduce)
  return proxy_lowering(ctx, x, axes=axes)


@register_lowering_rule(state_primitives.broadcast_to_p)
def _broadcast_to_lowering_rule(
    ctx: LoweringRuleContext, x, shape: Sequence[int]
):
  raise RuntimeError(
      "`broadcast_to` is not supported on TPU. Please consider using"
      " `jnp.broadcast_to` instead."
  )


@register_lowering_rule(
    lax.broadcast_in_dim_p, kernel_types=[*tpu_core.CoreType]
)
def _broadcast_in_dim_lowering_rule(
    ctx: LoweringRuleContext, val, *, shape, broadcast_dimensions, sharding
):
  del sharding
  (aval_in,) = ctx.avals_in
  (aval_out,) = ctx.avals_out
  if aval_in.shape == shape:
    return val

  if broadcast_dimensions:
    out_shape_list = [1] * len(shape)
    for i, s in zip(broadcast_dimensions, aval_in.shape):
      out_shape_list[i] = s
    out_shape = tuple(out_shape_list)
    out_type = ir.VectorType.get(
        ctx.lowering_context.dynamic_shape_replacement_fn(out_shape),
        _dtype_to_ir_type(aval_out.dtype)
    )
    val = vector.shape_cast(out_type, val)
    if out_shape == aval_out.shape:
      return val
  out_type = ir.VectorType.get(
      ctx.lowering_context.dynamic_shape_replacement_fn(aval_out.shape),
      _dtype_to_ir_type(aval_out.dtype)
  )
  return vector.broadcast(out_type, val)


def jax_dot_dims_to_tpu_dot_dot_dims(
    dimension_numbers,
    lhs_shape,
    rhs_shape,
    excluding_lhs_dims=frozenset(),
    excluding_rhs_dims=frozenset(),
):
  """Converts a jax dot dimension numbers to a tpu dot dimension numbers.

  Jax dot dimension numbers are given as a tuple of tuples of sequences of ints
  of the form ((lhs_contracting_dims, rhs_contracting_dims), (lhs_batch_dims,
  rhs_batch_dims)).

  TPU dot dimension numbers are given as an MLIR definition of the form
  #tpu.dot_dimension_numbers - which can be found in the tpu dilect definition
  # file, tpu.td .

  Args:
    dimension_numbers: The jax dot dimension numbers.
    lhs_shape: The shape of the left hand side.
    rhs_shape: The shape of the right hand side.
    excluding_lhs_dims: The dimensions of the left hand side to exclude. If
      specified, these dimensions won't be included in the dot dimension
      numbers. It's useful when dimensions are not used in contracting, batch,
      or non-contracting.
    excluding_rhs_dims: Same as `excluding_lhs_dims`, but for the right hand
      side.

  Returns:
    The tpu dot dimension numbers.
  """
  (contracting_dims, batch_dims) = dimension_numbers
  lhs_contracting_dims, rhs_contracting_dims = contracting_dims
  lhs_batch_dims, rhs_batch_dims = batch_dims

  lhs_total_dims = set(range(len(lhs_shape))) - excluding_lhs_dims
  rhs_total_dims = set(range(len(rhs_shape))) - excluding_rhs_dims

  lhs_non_contracting_dims = sorted(
      lhs_total_dims - set(lhs_contracting_dims) - set(lhs_batch_dims)
  )
  rhs_non_contracting_dims = sorted(
      rhs_total_dims - set(rhs_contracting_dims) - set(rhs_batch_dims)
  )

  # Create output_dim_order
  # Note: we assume that the output dimensions are ordered as batch dims, lhs_non_contracting_dims,
  # rhs_non_contracting_dims - this assumption is safe to make, as it is
  # the same one made in jax's dot_general.
  output_dim_order = []

  lhs_dim_map = {dim: idx for idx, dim in enumerate(range(len(lhs_shape)))}
  rhs_dim_map = {dim: idx for idx, dim in enumerate(range(len(rhs_shape)))}

  for dim in lhs_batch_dims:
    output_dim_order.append(0)
    output_dim_order.append(lhs_dim_map[dim])

  for dim in lhs_non_contracting_dims:
    output_dim_order.append(0)
    output_dim_order.append(lhs_dim_map[dim])

  for dim in rhs_non_contracting_dims:
    output_dim_order.append(1)
    output_dim_order.append(rhs_dim_map[dim])

  def format_dims(dims):
    return "[" + ", ".join(str(d) for d in dims) + "]"

  all_dims = (
      lhs_contracting_dims,
      rhs_contracting_dims,
      lhs_non_contracting_dims,
      rhs_non_contracting_dims,
      output_dim_order,
      lhs_batch_dims,
      rhs_batch_dims,
  )
  tpu_dim_numbers_str = (
      f"#tpu.dot_dimension_numbers<{','.join(map(format_dims, all_dims))}>"
  )

  return ir.Attribute.parse(tpu_dim_numbers_str)


def _parse_dot_precision_attr(
    ctx: LoweringRuleContext,
    precision,
    lhs_dtype: jnp.dtype,
    rhs_dtype: jnp.dtype,
) -> ir.Attribute | None:
  if isinstance(precision, tuple):
    if precision[0] != precision[1]:
      raise NotImplementedError("Per-operand dot precision unsupported")
    precision = precision[0]
  if precision in (
      lax.DotAlgorithmPreset.BF16_BF16_F32_X3,
      lax.DotAlgorithmPreset.BF16_BF16_F32_X6,
      lax.DotAlgorithmPreset.BF16_BF16_F32_X9,
  ) and (
      lhs_dtype not in (jnp.bfloat16, jnp.float32)
      or rhs_dtype not in (jnp.bfloat16, jnp.float32)
  ):
    raise NotImplementedError(
        f"Dot precision {precision} requires bfloat16 or float32 inputs,"
        f" got {lhs_dtype} and {rhs_dtype}."
    )
  match precision:
    case None | lax.Precision.DEFAULT:
      return None
    case lax.Precision.HIGH | lax.DotAlgorithmPreset.BF16_BF16_F32_X3:
      attr = "#tpu.contract_precision<bf16x3>"
    case lax.Precision.HIGHEST | lax.DotAlgorithmPreset.BF16_BF16_F32_X6:
      attr = "#tpu.contract_precision<fp32>"
    case lax.DotAlgorithmPreset.BF16_BF16_F32_X9:
      # TODO(ivyzheng): Remove once the libtpu version is rolled up.
      if ctx.forward_compatible or not ctx.is_libtpu_at_least("0.0.55"):
        raise NotImplementedError(
            "BF16_BF16_F32_X9 dot precision is not supported in"
            " forward-compatible mode and requires libtpu >= 0.0.55."
        )
      attr = "#tpu.contract_precision<bf16x9>"
    case _:
      raise NotImplementedError(f"Unsupported dot precision: {precision}")
  # Multi-pass contraction in LowerToLLO requires f32 operands; when neither
  # operand is f32, a single kBF16 pass is already exact.
  if lhs_dtype != jnp.float32 and rhs_dtype != jnp.float32:
    return None
  return ir.Attribute.parse(attr)


@register_lowering_rule(lax.dot_general_p)
def _dot_general_lowering_rule(
    ctx: LoweringRuleContext,
    x,
    y,
    dimension_numbers,
    precision,
    preferred_element_type,
    **_,
):
  for aval in ctx.avals_in:
    if jnp.issubdtype(aval.dtype, jnp.unsignedinteger):
      raise NotImplementedError(
          f"Unsigned integer dtype {aval.dtype} is not supported for"
          " dot_general (matmul) on the Pallas Mosaic TPU backend because"
          " dot_general interprets all integer inputs as signed. Consider"
          " casting to a signed type before the dot operation."
      )
  (lhs_dims, rhs_dims), _ = dimension_numbers
  lhs_aval, rhs_aval = ctx.avals_in
  (aval_out,) = ctx.avals_out
  out_type = ctx.aval_to_ir_type(aval_out)
  # tpu.matmul requires a 32-bit accumulator; accumulate in f32 and truncate for
  # bf16 outputs (likewise for the VPU matvec fast path).
  acc_dtype = jnp.float32 if aval_out.dtype == jnp.bfloat16 else aval_out.dtype
  acc_type = (
      out_type
      if acc_dtype == aval_out.dtype
      else ctx.aval_to_ir_type(aval_out.update(dtype=acc_dtype))
  )
  assert isinstance(acc_type, ir.ShapedType)
  val_type = ir.ShapedType(acc_type).element_type
  if any(
      isinstance(val_type, cls)
      for cls in [
          ir.F32Type,
          ir.Float8E5M2Type,
          ir.Float8E4M3FNType,
          ir.Float8E4M3B11FNUZType,
      ]
  ):
    val = ir.FloatAttr.get(val_type, 0.0)
  elif isinstance(val_type, ir.IntegerType):
    val = ir.IntegerAttr.get(val_type, 0)
  else:
    raise NotImplementedError(aval_out.dtype)
  precision_attr = _parse_dot_precision_attr(
      ctx, precision, lhs_aval.dtype, rhs_aval.dtype
  )

  # This is really a matrix-vector product. It only looks like matrix-matrix.
  if (
      lhs_dims == (1,)
      and rhs_dims == (1,)
      and rhs_aval.shape[0] == 1
      and lhs_aval.ndim == 2
      and rhs_aval.ndim == 2
      and (lhs_aval.dtype != jnp.float32 or rhs_aval.dtype != jnp.float32)
  ):
    if lhs_aval.dtype != acc_dtype:
      if acc_dtype != jnp.float32:
        raise NotImplementedError(f"Unsupported {preferred_element_type=}")
      x = arith.extf(ctx.aval_to_ir_type(lhs_aval.update(dtype=acc_dtype)), x)
    if rhs_aval.dtype != acc_dtype:
      if acc_dtype != jnp.float32:
        raise NotImplementedError(f"Unsupported {preferred_element_type=}")
      y = arith.extf(ctx.aval_to_ir_type(rhs_aval.update(dtype=acc_dtype)), y)
    if lhs_aval.shape != rhs_aval.shape:
      y = vector.broadcast(x.type, y)

    red_type = ctx.aval_to_ir_type(
        lhs_aval.update(shape=(lhs_aval.shape[0],), dtype=acc_dtype),
    )
    acc = arith.constant(
        red_type, ir.DenseElementsAttr.get_splat(red_type, val)
    )
    red = vector.multi_reduction(
        ir.Attribute.parse("#vector.kind<add>"),
        arith.mulf(x, y),
        acc,
        [1],
    )
    res = vector.shape_cast(acc_type, red)
    return arith.truncf(out_type, res) if acc_type != out_type else res

  tpu_dot_dims = jax_dot_dims_to_tpu_dot_dot_dims(
      dimension_numbers, lhs_aval.shape, rhs_aval.shape
  )
  # Multi-pass contraction (bf16x3 / fp32 / bf16x9) requires both operands to be
  # f32 in LowerToLLO; upcasting bf16 -> f32 is exact.
  if precision_attr is not None:
    if lhs_aval.dtype == jnp.bfloat16:
      x = arith.extf(
          ctx.aval_to_ir_type(lhs_aval.update(dtype=jnp.float32)), x
      )
    if rhs_aval.dtype == jnp.bfloat16:
      y = arith.extf(
          ctx.aval_to_ir_type(rhs_aval.update(dtype=jnp.float32)), y
      )

  out_tile = arith.constant(
      acc_type, ir.DenseElementsAttr.get_splat(acc_type, val)
  )
  # Contracting second minor is to transpose the lhs. Only try fusing if it's
  # an implicit transpose.
  implicit_transpose = (lhs_aval.ndim - 2) in lhs_dims
  res = tpu.matmul(
      acc_type,
      x,
      y,
      out_tile,
      dimension_numbers=tpu_dot_dims,
      precision=precision_attr,
      transpose_lhs_hint=not ctx.forward_compatible
      and ctx.lowering_context.fuse_transposed_lhs_in_matmul
      and implicit_transpose,
  )
  return arith.truncf(out_type, res) if acc_type != out_type else res


def jax_conv_dims_to_tpu_conv_dims(dimension_numbers):
  """Converts jax ConvDimensionNumbers to a tpu.ConvDimensionNumbersAttr."""
  lhs_spec = dimension_numbers.lhs_spec
  rhs_spec = dimension_numbers.rhs_spec
  out_spec = dimension_numbers.out_spec

  def format_dims(dims):
    return "[" + ", ".join(str(d) for d in dims) + "]"

  tpu_conv_dims_str = (
      f"#tpu.conv_dimension_numbers<{lhs_spec[0]}, {lhs_spec[1]}, "
      f"{format_dims(lhs_spec[2:])}, {rhs_spec[1]}, {rhs_spec[0]}, "
      f"{format_dims(rhs_spec[2:])}, {out_spec[0]}, {out_spec[1]}, "
      f"{format_dims(out_spec[2:])}>"
  )
  return ir.Attribute.parse(tpu_conv_dims_str)


def _parse_precision_attr(precision):
  if precision is not None:
    if isinstance(precision, tuple) and precision[0] != precision[1]:
      raise NotImplementedError("Per-operand conv precision unsupported")
    precision = precision[0] if isinstance(precision, tuple) else precision
  if precision is None or precision == lax.Precision.DEFAULT:
    return None
  elif precision == lax.Precision.HIGHEST:
    return ir.Attribute.parse("#tpu.contract_precision<fp32>")
  else:
    raise NotImplementedError(f"Unsupported conv precision: {precision}")


@register_lowering_rule(lax.conv_general_dilated_p)
def _conv_general_dilated_lowering_rule(
    ctx: LoweringRuleContext,
    lhs,
    rhs,
    *,
    window_strides,
    padding,
    lhs_dilation,
    rhs_dilation,
    dimension_numbers,
    feature_group_count,
    batch_group_count,
    precision=None,
    preferred_element_type=None,
    **_,
):
  return _conv_lowering_rule(
      ctx,
      lhs,
      rhs,
      dimension_numbers=dimension_numbers,
      window_strides=window_strides,
      padding=padding,
      lhs_dilation=lhs_dilation,
      rhs_dilation=rhs_dilation,
      feature_group_count=feature_group_count,
      batch_group_count=batch_group_count,
      precision=precision,
  )


@register_lowering_rule(tpu_primitives.conv_p)
def _conv_lowering_rule(
    ctx: LoweringRuleContext,
    *args,
    dimension_numbers,
    window_strides=None,
    padding=None,
    lhs_dilation=None,
    rhs_dilation=None,
    window_reversal=None,
    feature_group_count=1,
    batch_group_count=1,
    precision=None,
    **_,
):
  if not ctx.is_libtpu_at_least("0.1.0"):
    # When removing this, also remove the pyrefly ignore annotation for ConvOp
    # below.
    raise NotImplementedError("Requires libtpu >= 0.1.0")

  for aval in ctx.avals_in[:2]:
    if jnp.issubdtype(aval.dtype, jnp.unsignedinteger):
      raise NotImplementedError(
          f"Unsigned integer dtype {aval.dtype} is not supported for conv on"
          " the Pallas Mosaic TPU backend."
      )
  lhs, rhs = args[0], args[1]
  acc = args[2] if len(args) > 2 else None
  (aval_out,) = ctx.avals_out
  out_type = ctx.aval_to_ir_type(aval_out)
  if acc is None:
    assert isinstance(out_type, ir.ShapedType)
    val_type = ir.ShapedType(out_type).element_type
    if any(
        isinstance(val_type, cls)
        for cls in [
            ir.BF16Type,
            ir.F32Type,
            ir.Float8E5M2Type,
            ir.Float8E4M3FNType,
            ir.Float8E4M3B11FNUZType,
        ]
    ):
      val = ir.FloatAttr.get(val_type, 0.0)
    elif isinstance(val_type, ir.IntegerType):
      val = ir.IntegerAttr.get(val_type, 0)
    else:
      raise NotImplementedError(ctx.avals_out[0].dtype)
    acc = arith.constant(
        out_type, ir.DenseElementsAttr.get_splat(out_type, val)
    )
  tpu_conv_dims = jax_conv_dims_to_tpu_conv_dims(dimension_numbers)
  precision_attr = _parse_precision_attr(precision)

  num_spatial = len(dimension_numbers.lhs_spec) - 2
  if window_strides is None:
    window_strides = (1,) * num_spatial
  if padding is None:
    padding = ((0, 0),) * num_spatial
  if lhs_dilation is None:
    lhs_dilation = (1,) * num_spatial
  if rhs_dilation is None:
    rhs_dilation = (1,) * num_spatial
  if window_reversal is None:
    window_reversal = (False,) * num_spatial

  padding_flat = [int(p) for pair in padding for p in pair]

  return tpu.ConvOp(
      out_type,
      lhs,
      rhs,
      acc,
      window_strides=[int(s) for s in window_strides],
      padding=padding_flat,
      lhs_dilation=[int(d) for d in lhs_dilation],
      rhs_dilation=[int(d) for d in rhs_dilation],
      window_reversal=[bool(r) for r in window_reversal],
      feature_group_count=feature_group_count,
      batch_group_count=batch_group_count,
      precision=precision_attr,
      dimension_numbers=tpu_conv_dims,
  ).result


def _convert_helper(x: Array, *, to_dtype: jnp.dtype) -> Array:
  # Helper function for dtype conversion
  from_dtype = x.dtype
  from_bitwidth = dtypes.itemsize_bits(from_dtype)
  to_bitwidth = dtypes.itemsize_bits(to_dtype)
  if from_dtype == jnp.bool_:
    x = x.astype(jnp.int32)
    return _convert_helper(x, to_dtype=to_dtype)
  if to_dtype == jnp.bool_:
    # Lower float32 or (u)int32 -> bool to cmp neq %in, 0
    # TODO(apaszke,mvoz): Move the upcasts for cmpi to the Mosaic canonicalizer.
    if jnp.issubdtype(from_dtype, jnp.floating):
      if from_bitwidth < 32:
        x = x.astype(jnp.float32)
    elif jnp.issubdtype(from_dtype, jnp.integer):
      if from_bitwidth < 32:
        x = x.astype(jnp.int32)
    return x != jnp.asarray(0, dtype=x.dtype)
  if jnp.issubdtype(from_dtype, jnp.signedinteger):
    if from_bitwidth < 32:
      x = x.astype(jnp.int32)
    if jnp.issubdtype(to_dtype, jnp.floating) and to_bitwidth < 32:
      x = x.astype(jnp.float32)
    return x.astype(to_dtype)
  if jnp.issubdtype(from_dtype, jnp.unsignedinteger):
    if from_bitwidth < 32:
      x = x.astype(jnp.uint32)
    # unsigned -> float is unsupported. We fall through and raise at the bottom.
    if not jnp.issubdtype(to_dtype, jnp.floating):
      return x.astype(to_dtype)
  raise NotImplementedError(f"Unsupported cast: {from_dtype} -> {to_dtype}")


@register_lowering_rule(
    lax.convert_element_type_p, kernel_types=[*tpu_core.CoreType]
)
def _convert_element_type_lowering_rule(
    ctx: LoweringRuleContext, x, *, new_dtype, weak_type, sharding
):
  del weak_type
  del sharding
  out_aval = ctx.avals_out[0]
  in_aval = ctx.avals_in[0]
  old_dtype = in_aval.dtype
  out_type = ctx.aval_to_ir_type(out_aval)

  if old_dtype == new_dtype:
    return x

  if new_dtype.itemsize == 8:
    raise NotImplementedError("64-bit types are not supported")

  _from = lambda dtype: jnp.issubdtype(old_dtype, dtype)
  _to = lambda dtype: jnp.issubdtype(new_dtype, dtype)
  floating = jnp.floating
  integer = jnp.integer
  signed = jnp.signedinteger
  unsigned = jnp.unsignedinteger
  old_bitwidth = dtypes.itemsize_bits(old_dtype)
  new_bitwidth = dtypes.itemsize_bits(new_dtype)
  if _from(floating) and _to(floating):
    if old_bitwidth < new_bitwidth:
      return arith.extf(out_type, x)
    elif old_bitwidth > new_bitwidth:
      return arith.truncf(out_type, x)
  elif _from(integer) and _to(integer):
    if old_bitwidth < new_bitwidth:
      if _from(unsigned):
        return arith.extui(out_type, x)
      if _from(signed):
        return arith.extsi(out_type, x)
    elif old_bitwidth > new_bitwidth:
      return arith.trunci(out_type, x)
    elif jnp.iinfo(old_dtype).bits == jnp.iinfo(new_dtype).bits:
      # This case triggers when casting signed to unsigned or vice versa.
      return x
  elif _from(floating) and _to(signed):
    return arith.fptosi(out_type, x)
  elif _from(signed) and _to(floating):
    return arith.sitofp(out_type, x)
  elif _from(floating) and _to(unsigned):
    return arith.fptoui(out_type, x)
  elif _from(unsigned) and _to(floating):
    return arith.uitofp(out_type, x)
  elif old_dtype == jnp.bool_ and _to(integer):
    # bool is either 0 or 1 in integer representation hence unsigned.
    return arith.extui(out_type, x)
  return lower_fun(functools.partial(_convert_helper, to_dtype=new_dtype))(
      ctx, x
  )


@register_lowering_rule(jax_core.stage_p, kernel_types=[*tpu_core.CoreType])
def _stage_lowering_rule(ctx: LoweringRuleContext, x):
  return x


@register_lowering_rule(lax.reshape_p, kernel_types=[*tpu_core.CoreType])
def _reshape_lowering_rule(ctx: LoweringRuleContext, x, new_sizes, dimensions,
                           sharding):
  if dimensions is not None:
    raise NotImplementedError
  if any(d is None for d in new_sizes):
    raise NotImplementedError
  if not ctx.avals_in[0].shape:
    return vector.broadcast(ctx.aval_to_ir_type(ctx.avals_out[0]), x)
  if not ctx.avals_out[0].shape:
    return vector.extract(x, [], [0] * len(ctx.avals_in[0].shape))
  return vector.shape_cast(ctx.aval_to_ir_type(ctx.avals_out[0]), x)


@register_lowering_rule(lax.squeeze_p, kernel_types=[*tpu_core.CoreType])
def _squeeze_lowering_rule(ctx: LoweringRuleContext, x, dimensions):
  del dimensions  # Unused.
  (aval_in,) = ctx.avals_in
  (aval_out,) = ctx.avals_out
  if not aval_out.shape:
    if aval_out.dtype.itemsize != 4:
      raise ValueError(
          "Only arrays with 32-bit element types can be converted to scalars,"
          f" but got: {aval_out.dtype}. Try casting the input before squeezing"
          " the scalar."
      )
    return vector.extract(x, [], [0] * len(aval_in.shape))
  return vector.shape_cast(ctx.aval_to_ir_type(ctx.avals_out[0]), x)


@register_lowering_rule(lax.concatenate_p, kernel_types=[*tpu_core.CoreType])
def _concatenate_lowering_rule(ctx: LoweringRuleContext, *xs, dimension):
  del ctx  # Unused.
  return tpu.concatenate(xs, dimension=dimension)

@register_lowering_rule(lax_internal.stack_p, kernel_types=[*tpu_core.CoreType])
def _stack_lowering_rule(ctx: LoweringRuleContext, *xs, axis):
  x_aval = ctx.avals_in[0]

  new_shape = list(x_aval.shape)
  new_shape.insert(axis, 1)

  new_type = ir.VectorType.get(
      ctx.lowering_context.dynamic_shape_replacement_fn(tuple(new_shape)),
      _dtype_to_ir_type(x_aval.dtype)
  )

  if x_aval.shape:
    expanded_xs = [vector.shape_cast(new_type, x) for x in xs]
  else:
    expanded_xs = [vector.broadcast(new_type, x) for x in xs]
  if len(expanded_xs) == 1:
    return expanded_xs[0]
  return tpu.concatenate(expanded_xs, dimension=axis)


@register_lowering_rule(lax_internal.unstack_p, kernel_types=[*tpu_core.CoreType])
def _unstack_lowering_rule(ctx: LoweringRuleContext, x, *, axis):
  (x_aval,) = ctx.avals_in

  slice_size = list(x_aval.shape)
  starts = [0] * len(slice_size)
  strides = [1] * len(slice_size)

  (out_aval_example,) = ctx.avals_out[:1]
  out_type = ctx.aval_to_ir_type(out_aval_example)

  outs = []
  for i in range(x_aval.shape[axis]):
    starts[axis] = i
    slice_size[axis] = 1

    sliced_shape = list(x_aval.shape)
    sliced_shape[axis] = 1
    sliced_type = ir.VectorType.get(
        ctx.lowering_context.dynamic_shape_replacement_fn(tuple(sliced_shape)),
        _dtype_to_ir_type(x_aval.dtype)
    )

    slice_val = vector.extract_strided_slice(
        sliced_type, x, starts, slice_size, strides
    )
    if out_aval_example.shape:
      outs.append(vector.shape_cast(out_type, slice_val))
    else:
      outs.append(vector.extract(slice_val, [], [0]))

  return outs


@register_lowering_rule(lax.split_p, kernel_types=[*tpu_core.CoreType])
def _split_lowering_rule(
    ctx: LoweringRuleContext, x, *, sizes, axis
):
  (x_aval,) = ctx.avals_in
  slice_size = np.array(x_aval.shape, dtype=np.int64)
  starts = np.zeros_like(slice_size)
  strides = np.ones_like(slice_size)
  outs = []
  for size, aval_out in zip(sizes, ctx.avals_out):
    slice_size[axis] = size
    outs.append(
        vector.extract_strided_slice(
            # pyrefly: ignore[bad-argument-type]
            ctx.aval_to_ir_type(aval_out), x, starts, slice_size, strides
        )
    )
    starts[axis] += size
  return outs


@register_lowering_rule(
    lax.iota_p,
    kernel_types=(tpu_core.CoreType.TC, tpu_core.CoreType.SC_VECTOR_SUBCORE),
)
def _iota_lowering_rule(ctx: LoweringRuleContext, dtype, shape, dimension,
                        sharding):
  if (
      ctx.lowering_context.kernel_type == tpu_core.CoreType.TC
      and len(shape) == 1
  ):
    if dimension != 0:
      raise ValueError("Dimension must be 0 for 1D iota.")
    def _1d_iota_helper():
      iota_2d = lax.iota_p.bind(dtype=dtype,
                                shape=(1,) + shape,
                                dimension=1,
                                sharding=sharding)
      return iota_2d[0]
    return lower_fun(_1d_iota_helper)(ctx)
  out_type = ctx.aval_to_ir_type(ctx.avals_out[0])
  return tpu.iota(out_type, dimensions=[dimension])


@register_lowering_rule(lax.gather_p, kernel_types=[*tpu_core.CoreType])
def _gather_lowering_rule(
    ctx: LoweringRuleContext,
    x,
    indices,
    *,
    dimension_numbers,
    slice_sizes,
    unique_indices,
    indices_are_sorted,
    mode,
    fill_value,
    out_sharding,
):
  in_aval = ctx.avals_in[0]
  indices_aval = ctx.avals_in[1]
  out_aval = ctx.avals_out[0]

  if (
      len(in_aval.shape) != len(out_aval.shape)
      or indices_aval.shape[:-1] != out_aval.shape
      or indices_aval.shape[-1] != 1
  ):
    raise NotImplementedError("Only take_along_axis-like gathers supported")
  rank = len(out_aval.shape)

  # During lowering jnp.take_along_axis to lax.gather, we append extra dimension
  # to the end of the indices array. We should reshape it back to the original
  # shape before lowering to Mosaic and rely on MLIR canonicalization to remove
  # the reshapes.
  recovered_indices = vector.shape_cast(
      ir.VectorType.get(
          ctx.lowering_context.dynamic_shape_replacement_fn(out_aval.shape),
          indices.type.element_type,
      ),
      indices,
  )
  # Note: current support for lax.gather is still very limited.
  del fill_value

  (
      offset_dims,
      collapsed_slice_dims,
      start_index_map,
      operand_batching_dims,
      start_indices_batching_dims,
  ) = dimension_numbers
  if (
      slice_sizes == (1,) * rank
      and mode
      in (
          lax.GatherScatterMode.FILL_OR_DROP,
          lax.GatherScatterMode.PROMISE_IN_BOUNDS,
      )
      and not offset_dims
      and collapsed_slice_dims == start_index_map
      and operand_batching_dims == start_indices_batching_dims
      and len(collapsed_slice_dims) == 1
      and len(operand_batching_dims) == rank - 1
  ):
    (axis,) = collapsed_slice_dims
    if (
        ctx.lowering_context.kernel_type == tpu_core.CoreType.TC
        and axis < rank - 2
    ):
      raise NotImplementedError(
          "Only gathers along the two minormost dimensions supported on TC"
      )
    return tpu.dynamic_gather(x, recovered_indices, [axis])
  raise NotImplementedError("Unsupported gather")


@register_lowering_rule(lax.transpose_p)
def _transpose_lowering_rule(ctx: LoweringRuleContext, x, *, permutation):
  out_type = ctx.aval_to_ir_type(ctx.avals_out[0])
  return tpu.transpose(out_type, x, permutation)


def _bcast(
    x: ir.Value | object,
    y: ir.Value | object,
    x_aval: ShapedAbstractValue,
    y_aval: ShapedAbstractValue,
    out_aval: ShapedAbstractValue,
    dynamic_shape_replacement_fn: DynamicShapeReplacementFn,
) -> tuple[ir.Value, ir.Value]:
  x_dtype = x_aval.dtype
  y_dtype = y_aval.dtype
  if y_aval.weak_type:
    y_dtype = x_aval.dtype
  elif x_aval.weak_type:
    x_dtype = y_aval.dtype
  if not isinstance(x, ir.Value):
    if (y_type := getattr(y, "type", None)) == ir.IndexType.get():
      mlir_type = y_type
    else:
      mlir_type = _dtype_to_ir_type(x_dtype)
    x = ir_constant(x, mlir_type)
  if not isinstance(y, ir.Value):
    if (x_type := getattr(x, "type", None)) == ir.IndexType.get():
      mlir_type = x_type
    else:
      mlir_type = _dtype_to_ir_type(y_dtype)
    y = ir_constant(y, mlir_type)
  if x_aval.shape != out_aval.shape:
    x_ty = ir.VectorType.get(
        dynamic_shape_replacement_fn(out_aval.shape),
        _dtype_to_ir_type(x_dtype))
    x = vector.broadcast(x_ty, x)
  if y_aval.shape != out_aval.shape:
    y_ty = ir.VectorType.get(
        dynamic_shape_replacement_fn(out_aval.shape),
        _dtype_to_ir_type(y_dtype))
    y = vector.broadcast(y_ty, y)
  return x, y


@register_lowering_rule(
    lax.add_p, kernel_types=[*tpu_core.CoreType], ensure_mlir_values=False
)
@register_lowering_rule(ad_util.add_any_p, ensure_mlir_values=False)
def _add_lowering_rule(ctx: LoweringRuleContext, x, y):
  x, y = _bcast(x, y, ctx.avals_in[0], ctx.avals_in[1], ctx.avals_out[0],
      ctx.lowering_context.dynamic_shape_replacement_fn,
  )
  (aval_out,) = ctx.avals_out
  if jnp.issubdtype(aval_out.dtype, jnp.integer):
    return arith.addi(x, y)
  if jnp.issubdtype(aval_out.dtype, jnp.floating):
    return arith.addf(x, y)
  raise NotImplementedError(aval_out.dtype)


class FoldingError(Exception):
  pass


def _fold(x, fuel):
  if fuel <= 0:
    raise FoldingError()
  op_name = getattr(x.owner, "name", None)
  binop_folds = {
      "arith.maxsi": max,
      "arith.minsi": min,
  }
  if op_name == "arith.constant":
    if isinstance(x.type, ir.IntegerType):
      return ir.IntegerAttr(x.owner.attributes["value"]).value
    elif isinstance(x.type, ir.FloatType):
      return ir.FloatAttr(x.owner.attributes["value"]).value
    else:
      raise ValueError(f"Unsupported constant type: {x.type}")
  if op_name in binop_folds:
    return binop_folds[op_name](_fold(v, fuel - 1) for v in x.owner.operands)
  raise FoldingError()


def _fold_and_get_constant_value(x):
  try:
    return _fold(x, 10)
  except FoldingError:
    return None


@register_lowering_rule(ad_util.stop_gradient_p)
def _stop_gradient_lowering_rule(_: LoweringRuleContext, x):
  return x

@register_lowering_rule(
    lax.max_p, ensure_mlir_values=False, kernel_types=[*tpu_core.CoreType]
)
def _max_lowering_rule(ctx: LoweringRuleContext, x, y):
  x, y = _bcast(
      x,
      y,
      ctx.avals_in[0],
      ctx.avals_in[1],
      ctx.avals_out[0],
      ctx.lowering_context.dynamic_shape_replacement_fn,
  )
  (aval_out,) = ctx.avals_out
  if jnp.issubdtype(aval_out.dtype, jnp.signedinteger):
    return arith.maxsi(x, y)
  elif jnp.issubdtype(aval_out.dtype, jnp.unsignedinteger):
    return arith.maxui(x, y)
  elif jnp.issubdtype(aval_out.dtype, jnp.floating):
    return arith.maximumf(x, y)
  elif aval_out.dtype == jnp.bool_:
    return arith.ori(x, y)
  raise NotImplementedError(aval_out.dtype)


@register_lowering_rule(
    lax.min_p, ensure_mlir_values=False, kernel_types=[*tpu_core.CoreType]
)
def _min_lowering_rule(ctx: LoweringRuleContext, x, y):
  x, y = _bcast(
      x,
      y,
      ctx.avals_in[0],
      ctx.avals_in[1],
      ctx.avals_out[0],
      ctx.lowering_context.dynamic_shape_replacement_fn,
  )
  (aval_out,) = ctx.avals_out
  if jnp.issubdtype(aval_out.dtype, jnp.signedinteger):
    return arith.minsi(x, y)
  elif jnp.issubdtype(aval_out.dtype, jnp.unsignedinteger):
    return arith.minui(x, y)
  elif jnp.issubdtype(aval_out.dtype, jnp.floating):
    return arith.minimumf(x, y)
  elif aval_out.dtype == jnp.bool_:
    return arith.andi(x, y)
  raise NotImplementedError(aval_out.dtype)

def _reduce_index_helper(
    ctx: LoweringRuleContext, x, axes, index_dtype, reduction_kind):
  (x_aval,) = ctx.avals_in
  (out_aval,) = ctx.avals_out
  if (x_aval.dtype, index_dtype) not in (
      (jnp.float32, jnp.int32),
      (jnp.bfloat16, jnp.int16),
      (jnp.bfloat16, jnp.int32),
  ):
    raise NotImplementedError(
        f"Unsupported combination of input dtype ({x_aval.dtype}) and"
        f" index_dtype ({index_dtype}) for reduce_index"
    )
  if len(axes) != 1:
    raise NotImplementedError("Only single axis reduction supported")

  axis = axes[0]
  # Older libtpu versions (and the forward compatible serialization format,
  # which drops the reduced dimension) require reshaping 1D inputs to 2D first.
  supports_1d = ctx.is_libtpu_at_least("0.0.54") and not ctx.forward_compatible
  is_1d = len(x_aval.shape) == 1
  reshape_1d = is_1d and not supports_1d
  if reshape_1d:
    x = vector.shape_cast(
        ctx.aval_to_ir_type(
            jax_core.ShapedArray((1, *x_aval.shape), x_aval.dtype)
        ),
        x,
    )
    axis += 1
    in_shape = (1, *x_aval.shape)
  else:
    in_shape = x_aval.shape

  out_shape = (
      *in_shape[:axis],
      1,
      *in_shape[axis + 1 :],
  )
  native_dtype = jnp.int16 if x_aval.dtype == jnp.bfloat16 else jnp.int32
  native_out_type = ctx.aval_to_ir_type(
      jax_core.ShapedArray(out_shape, native_dtype)
  )
  result = tpu.reduce_index(native_out_type, x, axis, reduction_kind)

  if dtypes.itemsize_bits(out_aval.dtype) > dtypes.itemsize_bits(native_dtype):
    out_type = ctx.aval_to_ir_type(
        jax_core.ShapedArray(out_shape, out_aval.dtype)
    )
    # To make sure jnp.argmax/argmin always return int32, we need to convert
    # the int16 output of tpu.reduce_index to int32 when the input is bf16.
    # The reduced dimension can have up to 2^16 elements, so the int16
    # indices must be zero-extended.
    result = arith.extui(out_type, result)

  if is_1d:
    return vector.extract(result, [], [0] * len(out_shape))
  return tpu.reshape(ctx.aval_to_ir_type(out_aval), result)

@register_lowering_rule(lax.argmax_p, ensure_mlir_values=False)
def _argmax_lowering_rule(ctx: LoweringRuleContext, x, axes, index_dtype):
  return _reduce_index_helper(
      ctx, x, axes, index_dtype,
      ir.Attribute.parse("#tpu.reduction_kind<arg_max>")
  )

@register_lowering_rule(lax.argmin_p, ensure_mlir_values=False)
def _argmin_lowering_rule(ctx: LoweringRuleContext, x, axes, index_dtype):
  return _reduce_index_helper(
      ctx, x, axes, index_dtype,
      ir.Attribute.parse("#tpu.reduction_kind<arg_min>")
  )


def _top_k_impl(operand, *, k: int, axis: int = -1, carried_idx=None):
  # Note: This iterative argmax implementation assumes the input has at least k
  # values distinct from -inf. If the input contains fewer than k values
  # distinct from -inf, all remaining elements will be tied at -inf after
  # masking, which may cause repeated indices in the output. NaN handling is
  # also unspecified in Pallas top_k. We keep this behavior to avoid adding
  # expensive defensive masking logic.
  axis = axis % operand.ndim
  index_dtype = jnp.int16 if operand.dtype == jnp.bfloat16 else jnp.int32
  iota = lax.broadcasted_iota(index_dtype, operand.shape, axis)
  min_val = jnp.array(-jnp.inf, dtype=operand.dtype)
  vals = []
  idxs = []
  curr = operand
  for _ in range(k):
    idx = lax_internal.argmax(curr, axis=axis, index_dtype=index_dtype)
    val = jnp.max(curr, axis=axis)
    mask = iota == jnp.expand_dims(idx, axis)
    if carried_idx is not None:
      global_idx = jnp.max(
          jnp.where(mask, carried_idx.astype(jnp.int32), -1), axis=axis
      )
      idxs.append(global_idx)
    else:
      idxs.append(idx)
    vals.append(val)
    curr = jnp.where(mask, min_val, curr)

  vals_stacked = jnp.stack(vals, axis=axis)
  idxs_stacked = jnp.stack(idxs, axis=axis)
  if dtypes.itemsize_bits(idxs_stacked.dtype) < 32:
    # The reduced dimension can have up to 2^16 elements, so 16-bit indices
    # must be zero-extended.
    idxs_stacked = idxs_stacked.astype(jnp.uint16).astype(jnp.int32)

  return vals_stacked, idxs_stacked


@register_lowering_rule(lax.top_k_p, ensure_mlir_values=False)
def _top_k_lowering_rule(
    ctx: LoweringRuleContext,
    x,
    *,
    k: int,
    axis: int,
    is_stable: bool,
):
  input_dtype = ctx.avals_in[0].dtype
  if input_dtype not in (jnp.float32, jnp.bfloat16):
    raise NotImplementedError(
        f"Pallas top_k only supports float32 and bfloat16, got {input_dtype}"
    )
  if is_stable:
    raise NotImplementedError(
        "is_stable=True is not supported in Pallas top_k. For efficiency, only"
        " is_stable=False is supported"
    )

  ir_version = ctx.lowering_context.ir_version
  if (
      hasattr(tpu, "top_k")
      and (ir_version is None or ir_version >= 24)
      and k >= 1
  ):
    x_val = _ensure_mlir_value(x, ctx.avals_in[0])
    val_aval, idx_aval = ctx.avals_out
    axis_norm = axis % len(ctx.avals_in[0].shape)
    return list(
        tpu.top_k(
            ctx.aval_to_ir_type(val_aval),
            ctx.aval_to_ir_type(idx_aval),
            x_val,
            axis=axis_norm,
            largest=True,
            is_stable=False,
        )
    )

  return lower_fun(_top_k_impl)(ctx, x, k=k, axis=axis)


@register_lowering_rule(ann.approx_top_k_p, ensure_mlir_values=False)
def _approx_top_k_lowering_rule(
    ctx: LoweringRuleContext,
    x,
    *,
    k: int,
    reduction_dimension: int,
    recall_target: float,
    is_max_k: bool,
    reduction_input_size_override: int,
    aggregate_to_topk: bool,
):
  input_dtype = ctx.avals_in[0].dtype
  if input_dtype not in (jnp.float32, jnp.bfloat16):
    raise NotImplementedError(
        "Pallas approx_top_k only supports float32 and bfloat16, got"
        f" {input_dtype}"
    )
  if not is_max_k:
    raise NotImplementedError(
        "is_max_k=False (approx_min_k) is not supported in Pallas"
    )
  if not aggregate_to_topk:
    raise NotImplementedError(
        "aggregate_to_topk=False is not supported in Pallas approx_top_k"
    )

  def _approx_max_k_impl(
      operand,
      k: int,
      reduction_dimension: int = -1,
      recall_target: float = 0.95,
      reduction_input_size_override: int = -1,
      aggregate_to_topk: bool = True,
  ):
    del reduction_input_size_override, aggregate_to_topk
    if not 0.0 < recall_target <= 1.0:
      raise ValueError(f"recall_target must be in (0, 1], got {recall_target}")
    axis = reduction_dimension % operand.ndim
    n = operand.shape[axis]
    if k <= 1:
      num_bins = 1
    elif recall_target == 1.0:
      num_bins = n
    else:
      num_bins = math.ceil((k - 1) / (1.0 - recall_target))
    if axis == operand.ndim - 1:
      num_bins = ((num_bins + 128 - 1) // 128) * 128
    num_bins = min(num_bins, n)

    if num_bins == n:
      return _top_k_impl(operand, k=k, axis=axis)

    num_full_slices = n // num_bins
    remainder = n - num_full_slices * num_bins

    iota_shape = [1] * operand.ndim
    iota_shape[axis] = num_bins
    iota_1d = jnp.arange(num_bins, dtype=jnp.int32).reshape(iota_shape)

    # Initialize directly from the first full slice (i = 0).
    best_val = lax.slice_in_dim(operand, 0, num_bins, axis=axis)
    best_idx = jnp.broadcast_to(iota_1d, best_val.shape)

    for i in range(1, num_full_slices):
      seg = lax.slice_in_dim(
          operand, i * num_bins, (i + 1) * num_bins, axis=axis
      )
      gidx = i * num_bins + iota_1d
      take = seg > best_val
      best_val = jnp.where(take, seg, best_val)
      best_idx = jnp.where(take, gidx, best_idx)

    if remainder > 0:
      min_val = jnp.array(-jnp.inf, dtype=operand.dtype)
      tail = lax.slice_in_dim(operand, num_full_slices * num_bins, n, axis=axis)
      pad_config = [(0, 0, 0)] * operand.ndim
      pad_config[axis] = (0, num_bins - remainder, 0)
      seg = lax.pad(tail, min_val, pad_config)
      gidx = num_full_slices * num_bins + iota_1d
      take = seg > best_val
      best_val = jnp.where(take, seg, best_val)
      best_idx = jnp.where(take, gidx, best_idx)

    return _top_k_impl(best_val, k=k, axis=axis, carried_idx=best_idx)

  return lower_fun(_approx_max_k_impl)(
      ctx,
      x,
      k=k,
      reduction_dimension=reduction_dimension,
      recall_target=recall_target,
      reduction_input_size_override=reduction_input_size_override,
      aggregate_to_topk=aggregate_to_topk,
  )


@register_lowering_rule(
    lax.sub_p, kernel_types=[*tpu_core.CoreType], ensure_mlir_values=False
)
def _sub_lowering_rule(ctx: LoweringRuleContext, x, y):
  x, y = _bcast(
      x,
      y,
      ctx.avals_in[0],
      ctx.avals_in[1],
      ctx.avals_out[0],
      ctx.lowering_context.dynamic_shape_replacement_fn,
  )
  (aval_out,) = ctx.avals_out
  if jnp.issubdtype(aval_out.dtype, jnp.integer):
    return arith.subi(x, y)
  if jnp.issubdtype(aval_out.dtype, jnp.floating):
    return arith.subf(x, y)
  raise NotImplementedError(aval_out.dtype)


@register_lowering_rule(
    lax.mul_p, kernel_types=[*tpu_core.CoreType], ensure_mlir_values=False
)
def _mul_lowering_rule(ctx: LoweringRuleContext, x, y, *, out_dtype):
  if out_dtype is not None:
    x, y = map(_ensure_mlir_value, (x, y), ctx.avals_in)
    return lower_fun(
        lambda x, y: lax.mul(x.astype(out_dtype), y.astype(out_dtype))
    )(ctx, x, y)
  x, y = _bcast(
      x,
      y,
      ctx.avals_in[0],
      ctx.avals_in[1],
      ctx.avals_out[0],
      ctx.lowering_context.dynamic_shape_replacement_fn,
  )
  (aval_out,) = ctx.avals_out
  if jnp.issubdtype(aval_out.dtype, jnp.integer):
    return arith.muli(x, y)
  if jnp.issubdtype(aval_out.dtype, jnp.floating):
    return arith.mulf(x, y)
  raise NotImplementedError(aval_out.dtype)


@register_lowering_rule(
    lax_internal.mulhi_p,
    kernel_types=[*tpu_core.CoreType],
    ensure_mlir_values=False,
)
def _mulhi_lowering_rule(ctx: LoweringRuleContext, x, y):
  (aval_out,) = ctx.avals_out
  x, y = _bcast(
      x,
      y,
      ctx.avals_in[0],
      ctx.avals_in[1],
      aval_out,
      ctx.lowering_context.dynamic_shape_replacement_fn,
  )
  if aval_out.dtype == jnp.uint32:
    return arith.MulUIExtendedOp(x, y).high
  if aval_out.dtype == jnp.int32:
    return arith.MulSIExtendedOp(x, y).high
  raise NotImplementedError(f"Unsupported dtype for mulhi: {aval_out.dtype}")


@register_lowering_rule(
    lax.div_p, kernel_types=[*tpu_core.CoreType], ensure_mlir_values=False
)
def _div_lowering_rule(ctx: LoweringRuleContext, x, y):
  x, y = _bcast(
      x,
      y,
      ctx.avals_in[0],
      ctx.avals_in[1],
      ctx.avals_out[0],
      ctx.lowering_context.dynamic_shape_replacement_fn,
  )
  (aval_out,) = ctx.avals_out
  if jnp.issubdtype(aval_out.dtype, jnp.signedinteger):
    return arith.divsi(x, y)
  if jnp.issubdtype(aval_out.dtype, jnp.unsignedinteger):
    return arith.divui(x, y)
  elif jnp.issubdtype(aval_out.dtype, jnp.floating):
    return arith.divf(x, y)
  raise NotImplementedError(aval_out.dtype)


@register_lowering_rule(
    lax.rem_p, kernel_types=[*tpu_core.CoreType], ensure_mlir_values=False
)
def _rem_lowering_rule(ctx: LoweringRuleContext, x, y):
  x, y = _bcast(
      x,
      y,
      ctx.avals_in[0],
      ctx.avals_in[1],
      ctx.avals_out[0],
      ctx.lowering_context.dynamic_shape_replacement_fn,
  )
  (aval_out,) = ctx.avals_out
  if jnp.issubdtype(aval_out.dtype, jnp.signedinteger):
    return arith.remsi(x, y)
  if jnp.issubdtype(aval_out.dtype, jnp.unsignedinteger):
    return arith.remui(x, y)
  if jnp.issubdtype(aval_out.dtype, jnp.floating):
    return arith.remf(x, y)
  raise NotImplementedError(aval_out.dtype)


@register_lowering_rule(lax.abs_p, kernel_types=[*tpu_core.CoreType])
def _abs_lowering_rule(ctx: LoweringRuleContext, x):
  (aval_out,) = ctx.avals_out
  if jnp.issubdtype(aval_out.dtype, jnp.integer):
    return mlir_math.absi(x)
  if jnp.issubdtype(aval_out.dtype, jnp.floating):
    return mlir_math.absf(x)
  raise NotImplementedError(aval_out.dtype)


@register_lowering_rule(lax.neg_p, kernel_types=[*tpu_core.CoreType])
def _neg_lowering_rule(ctx: LoweringRuleContext, x):
  (x_aval,) = ctx.avals_in
  if jnp.issubdtype(x_aval.dtype, jnp.floating):
    return arith.negf(x)
  new_ctx = ctx.replace(
      avals_in=(jax_core.ShapedArray((), x_aval.dtype), x_aval),
      block_shapes=((), *ctx.block_shapes)
  )
  return _sub_lowering_rule(new_ctx, np.array(0, dtype=x_aval.dtype), x)


@register_lowering_rule(lax.sign_p, kernel_types=[*tpu_core.CoreType])
def _sign_lowering_rule(ctx: LoweringRuleContext, x):
  (x_aval,) = ctx.avals_in
  dtype = x_aval.dtype
  tpu_gen = tpu_info.get_tpu_info().generation
  tpu_has_native_bf16 = tpu_gen >= 4

  def _lower_fun(x):
    if jnp.issubdtype(x.dtype, jnp.floating):
      # On modern TPUs, stay in 16-bit for bf16.
      if dtype == jnp.bfloat16 and tpu_has_native_bf16:
        ix = lax_internal.bitcast_convert_type(x, jnp.uint16)
        sign_bit = lax.bitwise_and(ix, jnp.uint16(0x8000))
        sign_val_i = lax.bitwise_or(jnp.uint16(0x3F80), sign_bit)
        sign_val = lax_internal.bitcast_convert_type(sign_val_i, jnp.bfloat16)
        # By checking abs(x) > 0.0 we handle NaN and +/-0.0.
        return jnp.where(jnp.abs(x) > 0.0, sign_val, x)

      # f32 path for f32 inputs or older TPUs.
      x32 = x.astype(jnp.float32)
      ix = lax_internal.bitcast_convert_type(x32, jnp.uint32)
      sign_bit = lax.bitwise_and(ix, jnp.uint32(0x80000000))
      sign_val_i = lax.bitwise_or(jnp.uint32(0x3F800000), sign_bit)
      sign_val = lax_internal.bitcast_convert_type(sign_val_i, jnp.float32)
      # By checking abs(x32) > 0.0 we handle NaN and +/-0.0.
      res = jnp.where(jnp.abs(x32) > 0.0, sign_val, x32)

      if dtype == jnp.bfloat16:
        assert not tpu_has_native_bf16
        # Drop the rightmost 16 bits, which are all zero.
        res_i = lax_internal.bitcast_convert_type(res, jnp.uint32)
        res_u16 = lax.convert_element_type(
            lax.shift_right_logical(res_i, jnp.uint32(16)), jnp.uint16
        )
        return lax_internal.bitcast_convert_type(res_u16, jnp.bfloat16)
      return res.astype(dtype)

    if jnp.issubdtype(x.dtype, jnp.signedinteger):
      return (x > 0).astype(x.dtype) - (x < 0).astype(x.dtype)
    if jnp.issubdtype(x.dtype, jnp.unsignedinteger):
      return (x != 0).astype(x.dtype)
    raise ValueError(f"Unsupported dtype for sign: {x.dtype}")

  return lower_fun(_lower_fun)(ctx, x)


@register_lowering_rule(lax.nextafter_p)
def _nextafter_lowering_rule(ctx: LoweringRuleContext, x, y):
  return lower_fun(
      pallas_utils.nextafter_lowering_helper,
  )(ctx, x, y)


@register_lowering_rule(
    lax.rsqrt_p,
    kernel_types=(tpu_core.CoreType.TC, tpu_core.CoreType.SC_VECTOR_SUBCORE),
)
def _rsqrt_lowering_rule(ctx: LoweringRuleContext, x, accuracy=None):
  if accuracy is not None:
    raise NotImplementedError("Not implemented: accuracy")
  return mlir_math.rsqrt(x)


@register_lowering_rule(
    lax.sqrt_p,
    kernel_types=(tpu_core.CoreType.TC, tpu_core.CoreType.SC_VECTOR_SUBCORE),
)
def _sqrt_lowering_rule(ctx: LoweringRuleContext, x, accuracy=None):
  if accuracy is not None:
    raise NotImplementedError("Not implemented: accuracy")
  return mlir_math.sqrt(x)


@register_lowering_rule(lax.square_p)
def _square_lowering_rule(ctx: LoweringRuleContext, x):
  if jnp.issubdtype(ctx.avals_in[0].dtype, jnp.integer):
    return arith.muli(x, x)
  return arith.mulf(x, x)


@register_lowering_rule(lax.one_minus_square_p)
def _one_minus_square_lowering_rule(ctx: LoweringRuleContext, x):
  return lower_fun(lambda x: (1 + x) * (1 - x))(ctx, x)


@register_lowering_rule(lax.exp_p, kernel_types=[*tpu_core.CoreType])
def _exp_lowering_rule(ctx: LoweringRuleContext, x, accuracy=None):
  if accuracy is not None:
    raise NotImplementedError("Not implemented: accuracy")
  return mlir_math.exp(x)


@register_lowering_rule(lax.pow_p, ensure_mlir_values=False)
def _pow_lowering_rule(ctx: LoweringRuleContext, x, y):
  # jax accepts float base (x) and integer/float exponent (y), and integer
  # exponent is casted to float.
  out_type = ctx.aval_to_ir_type(ctx.avals_out[0])
  if jnp.issubdtype(ctx.avals_in[1].dtype, jnp.unsignedinteger):
    y = arith.uitofp(out_type, y)
  elif jnp.issubdtype(ctx.avals_in[1].dtype, jnp.signedinteger):
    y = arith.sitofp(out_type, y)
  if not isinstance(x, ir.Value) and x == 2.:
    return mlir_math.exp2(y)
  x, y = _bcast(
      x,
      y,
      ctx.avals_in[0],
      ctx.avals_in[1],
      ctx.avals_out[0],
      ctx.lowering_context.dynamic_shape_replacement_fn,
  )
  return mlir_math.powf(x, y)


@register_lowering_rule(lax.integer_pow_p)
def _integer_pow_lowering_rule(ctx: LoweringRuleContext, x, *, y):
  return lower_fun(lax_internal._integer_pow)(ctx, x, y=y)


@register_lowering_rule(lax.exp2_p, ensure_mlir_values=False)
def _exp2_lowering_rule(ctx: LoweringRuleContext, x, accuracy=None):
  if accuracy is not None:
    raise NotImplementedError("Not implemented: accuracy")
  return mlir_math.exp2(x)


@register_lowering_rule(lax.logistic_p)
def _logistic_lowering_rule(ctx: LoweringRuleContext, x, accuracy=None):
  if accuracy is not None:
    raise NotImplementedError("Not implemented: accuracy")

  if not hasattr(tpu, "logistic") or ctx.forward_compatible:
    neg_x = arith.negf(x)
    exp_neg_x = mlir_math.exp(neg_x)
    aval_out = ctx.avals_out[0]
    out_type = ctx.aval_to_ir_type(aval_out)
    if not aval_out.shape:
      one = ir_constant(1.0, mlir_type=out_type)
    else:
      one = vector.broadcast(
          out_type, ir_constant(1.0, _dtype_to_ir_type(aval_out.dtype))
      )
    denom = arith.addf(one, exp_neg_x)
    return arith.divf(one, denom)
  return tpu.logistic(x)


@register_lowering_rule(lax.sin_p)
def _sin_lowering_rule(ctx: LoweringRuleContext, x, accuracy=None):
  if accuracy is not None:
    raise NotImplementedError("Not implemented: accuracy")
  return mlir_math.sin(x)


@register_lowering_rule(lax.cos_p)
def _cos_lowering_rule(ctx: LoweringRuleContext, x, accuracy=None):
  if accuracy is not None:
    raise NotImplementedError("Not implemented: accuracy")
  return mlir_math.cos(x)


@register_lowering_rule(lax.tan_p)
def _tan_lowering_rule(ctx: LoweringRuleContext, x, accuracy=None):
  if accuracy is not None:
    raise NotImplementedError("Not implemented: accuracy")
  return mlir_math.tan(x)


@register_lowering_rule(lax.atan2_p, ensure_mlir_values=False)
def _atan2_lowering_rule(ctx: LoweringRuleContext, x, y, accuracy=None):
  if accuracy is not None:
    raise NotImplementedError("Not implemented: accuracy")

  x, y = _bcast(
      x,
      y,
      ctx.avals_in[0],
      ctx.avals_in[1],
      ctx.avals_out[0],
      ctx.lowering_context.dynamic_shape_replacement_fn,
  )
  return mlir_math.atan2(x, y)


@register_lowering_rule(
    lax.tanh_p,
    kernel_types=(tpu_core.CoreType.TC, tpu_core.CoreType.SC_VECTOR_SUBCORE),
)
def _tanh_lowering_rule(ctx: LoweringRuleContext, x, accuracy=None):
  if accuracy is not None:
    raise NotImplementedError("Not implemented: accuracy")
  return mlir_math.tanh(x)


@register_lowering_rule(
    lax.log_p,
    kernel_types=(tpu_core.CoreType.TC, tpu_core.CoreType.SC_VECTOR_SUBCORE),
)
def _log_lowering_rule(ctx: LoweringRuleContext, x, accuracy=None):
  if accuracy is not None:
    raise NotImplementedError("Not implemented: accuracy")
  return mlir_math.log(x)


@register_lowering_rule(
    lax.log2_p,
    kernel_types=(tpu_core.CoreType.TC, tpu_core.CoreType.SC_VECTOR_SUBCORE),
)
def _log2_lowering_rule(ctx: LoweringRuleContext, x, accuracy=None):
  if accuracy is not None:
    raise NotImplementedError("Not implemented: accuracy")
  if ctx.forward_compatible:
    aval_out = ctx.avals_out[0]
    out_type = ctx.aval_to_ir_type(aval_out)
    if not aval_out.shape:
      log2e = ir_constant(1.4426950408889634, mlir_type=out_type)
    else:
      log2e = vector.broadcast(
          out_type,
          ir_constant(1.4426950408889634, _dtype_to_ir_type(aval_out.dtype)),
      )
    return arith.mulf(mlir_math.log(x), log2e)
  return mlir_math.log2(x)


@register_lowering_rule(lax.log1p_p)
def _log1p_lowering_rule(ctx: LoweringRuleContext, x, accuracy=None):
  if accuracy is not None:
    raise NotImplementedError("Not implemented: accuracy")
  return mlir_math.log1p(x)


@register_lowering_rule(lax.erf_p)
def _erf_lowering_rule(ctx: LoweringRuleContext, x, accuracy=None):
  if accuracy is not None:
    raise NotImplementedError("Not implemented: accuracy")
  return mlir_math.erf(x)


@register_lowering_rule(
    lax.round_p,
    kernel_types=(tpu_core.CoreType.TC, tpu_core.CoreType.SC_VECTOR_SUBCORE),
)
def _round_lowering_rule(ctx: LoweringRuleContext, x, *, rounding_method):
  if rounding_method == 0:
    return mlir_math.round(x)
  elif rounding_method == 1:
    return mlir_math.roundeven(x)
  else:
    raise NotImplementedError(f"Unsupported rounding method: {rounding_method}")


@register_lowering_rule(lax.reduce_precision_p)
def _reduce_precision_lowering_rule(
    ctx: LoweringRuleContext, x, *, exponent_bits: int, mantissa_bits: int
):
  if hasattr(tpu, "reduce_precision"):
    return tpu.reduce_precision(
        x, exponent_bits=exponent_bits, mantissa_bits=mantissa_bits
    )
  raise NotImplementedError("reduce_precision is not supported")


@register_lowering_rule(lax.ceil_p)
def _ceil_lowering_rule(ctx: LoweringRuleContext, x):
  return mlir_math.ceil(x)


@register_lowering_rule(lax.floor_p)
def _floor_lowering_rule(ctx: LoweringRuleContext, x):
  return mlir_math.floor(x)


@register_lowering_rule(lax.clz_p)
def _clz_lowering_rule(ctx: LoweringRuleContext, x):
  return mlir_math.ctlz(x)


@register_lowering_rule(lax.population_count_p)
def _population_count_lowering_rule(ctx: LoweringRuleContext, x):
  aval_out = ctx.avals_out[0]
  if not aval_out.shape:
    raise ValueError("Population count is not supported on scalars")
  return mlir_math.ctpop(x)


# Mapping for signed integer comparisons.
_cmpsi_lowering_types = {
    lax.eq_p: arith.CmpIPredicate.eq,
    lax.ne_p: arith.CmpIPredicate.ne,
    lax.lt_p: arith.CmpIPredicate.slt,
    lax.le_p: arith.CmpIPredicate.sle,
    lax.gt_p: arith.CmpIPredicate.sgt,
    lax.ge_p: arith.CmpIPredicate.sge,
}

# Mapping for unsigned integer comparisons.
_cmpui_lowering_types = {
    lax.eq_p: arith.CmpIPredicate.eq,
    lax.ne_p: arith.CmpIPredicate.ne,
    lax.lt_p: arith.CmpIPredicate.ult,
    lax.le_p: arith.CmpIPredicate.ule,
    lax.gt_p: arith.CmpIPredicate.ugt,
    lax.ge_p: arith.CmpIPredicate.uge,
}

# Mapping for floating point comparisons.
_cmpf_lowering_types = {
    lax.eq_p: arith.CmpFPredicate.OEQ,
    lax.ne_p: arith.CmpFPredicate.UNE,
    lax.lt_p: arith.CmpFPredicate.OLT,
    lax.le_p: arith.CmpFPredicate.OLE,
    lax.gt_p: arith.CmpFPredicate.OGT,
    lax.ge_p: arith.CmpFPredicate.OGE,
}


# The relationship between comparison operations on booleans and boolean
# algebra is as follows:
# eq(x, y) = !(x ^ y)
# ne(x, y) = x ^ y
# lt(x, y) = !x && y
# le(x, y) = !x || y
# gt(x, y) = x && !y
# ge(x, y) = x || !y
def _cmp_boolean_lowering_helper(primitive, x: Array, y: Array):
  """A helper function for lowering comparison operations for boolean inputs.

  Args:
    primitive: A JAX primitive representing a comparison operation, which is
      one of the following: `lax.eq_p` (equals), `lax.ne_p` (not equals),
      `lax.lt_p` (less than), `lax.le_p` (less than or equal to),
      `lax.gt_p` (greater than), or `lax.ge_p` (greater than or equal to).
    x: A boolean array representing the first operand in the comparison.
    y: A boolean array representing the second operand in the comparison.

  Returns:
    A boolean array that is the result of applying the comparison operation
    between `x` and `y` based on the given primitive.

  Raises:
    ValueError: If an unsupported comparison primitive is provided.
  """
  if primitive == lax.eq_p:
    return jnp.logical_not(jnp.logical_xor(x, y))
  elif primitive == lax.ne_p:
    return jnp.logical_xor(x, y)
  elif primitive == lax.lt_p:
    return jnp.logical_and(jnp.logical_not(x), y)
  elif primitive == lax.le_p:
    return jnp.logical_or(jnp.logical_not(x), y)
  elif primitive == lax.gt_p:
    return jnp.logical_and(x, jnp.logical_not(y))
  elif primitive == lax.ge_p:
    return jnp.logical_or(x, jnp.logical_not(y))
  else:
    raise ValueError(f"Unsupported comparison primitive: {primitive}")


def _cmp_lowering_rule(primitive, ctx: LoweringRuleContext, x, y):
  x, y = _bcast(
      x,
      y,
      ctx.avals_in[0],
      ctx.avals_in[1],
      ctx.avals_out[0],
      ctx.lowering_context.dynamic_shape_replacement_fn,
  )
  x_aval, y_aval = ctx.avals_in
  if x_aval.dtype != y_aval.dtype:
    raise ValueError(
        f"Mixed dtype operands in cmp: {x_aval.dtype}, {y_aval.dtype}"
    )
  dtype = x_aval.dtype

  if jnp.issubdtype(dtype, jnp.bool_):
    return lower_fun(
        functools.partial(_cmp_boolean_lowering_helper, primitive),
    )(ctx, x, y)

  if jnp.issubdtype(dtype, jnp.integer):
    is_uint = jnp.issubdtype(dtype, jnp.unsignedinteger)
    pred = (
        _cmpui_lowering_types if is_uint else _cmpsi_lowering_types
    )[primitive]
    predicate = ir.IntegerAttr.get(ir.IntegerType.get_signless(64), pred)
    return arith.cmpi(predicate, x, y)

  if jnp.issubdtype(dtype, jnp.floating):
    pred = _cmpf_lowering_types[primitive]
    # Older TC compilers reject UNE but lower ONE to the same unordered
    # hardware compare.
    if (
        primitive == lax.ne_p
        and ctx.lowering_context.kernel_type == tpu_core.CoreType.TC
        and (ctx.forward_compatible or ctx.lowering_context.backend is None)
    ):
      pred = arith.CmpFPredicate.ONE
    predicate = ir.IntegerAttr.get(ir.IntegerType.get_signless(64), pred)
    return arith.cmpf(predicate, x, y)

  raise NotImplementedError(f"Unsupported dtype in cmp: {dtype}")


for prim in [lax.eq_p, lax.ne_p, lax.lt_p, lax.le_p, lax.gt_p, lax.ge_p]:
  register_lowering_rule(prim, kernel_types=[*tpu_core.CoreType])(
      functools.partial(_cmp_lowering_rule, prim)
  )


@register_lowering_rule(
    lax.and_p, kernel_types=[*tpu_core.CoreType], ensure_mlir_values=False
)
def _and_lowering_rule(ctx: LoweringRuleContext, x, y):
  x, y = _bcast(
      x,
      y,
      ctx.avals_in[0],
      ctx.avals_in[1],
      ctx.avals_out[0],
      ctx.lowering_context.dynamic_shape_replacement_fn,
  )
  return arith.andi(x, y)


@register_lowering_rule(lax.is_finite_p)
def _is_finite_lowering_rule(ctx: LoweringRuleContext, x):
  out_aval, = ctx.avals_out
  out_type = ctx.aval_to_ir_type(out_aval)
  return _not_lowering_rule(ctx, tpu.weird(out_type, x))


@register_lowering_rule(
    lax.or_p, kernel_types=[*tpu_core.CoreType], ensure_mlir_values=False
)
def _or_lowering_rule(ctx: LoweringRuleContext, x, y):
  x, y = _bcast(
      x,
      y,
      ctx.avals_in[0],
      ctx.avals_in[1],
      ctx.avals_out[0],
      ctx.lowering_context.dynamic_shape_replacement_fn,
  )
  return arith.ori(x, y)


@register_lowering_rule(lax.not_p, kernel_types=[*tpu_core.CoreType])
def _not_lowering_rule(ctx: LoweringRuleContext, x):
  # The primitive not_p is lowered to
  # https://github.com/openxla/stablehlo/blob/main/docs/spec.md#not
  # which is arithmetic for integers and logical for booleans.
  # Lowering to:
  # xor x, -1
  # covers both cases.
  out_aval = ctx.avals_out[0]
  out_scalar_type = _dtype_to_ir_type(out_aval.dtype)
  if not out_aval.shape:
    # Create a scalar constant.
    minus_one = ir_constant(-1, out_scalar_type)
  else:
    # Create a vector constant.
    out_type = ctx.aval_to_ir_type(out_aval)
    scalar_minus_one = ir.IntegerAttr.get(out_scalar_type, -1)
    minus_one = arith.constant(
        out_type, ir.DenseElementsAttr.get_splat(out_type, scalar_minus_one)
    )
  return arith.xori(x, minus_one)


@register_lowering_rule(lax.select_n_p, kernel_types=[*tpu_core.CoreType])
def _select_n_lowering_rule(ctx: LoweringRuleContext, pred, x, *args):
  if len(args) > 1:
    return lower_fun(pallas_utils.select_n_lowering_helper)(
        ctx, pred, x, *args
    )
  pred_aval, x_aval = ctx.avals_in[:2]
  if pred_aval.dtype != np.dtype(np.bool_):
    lower_ctx = LoweringRuleContext(
        ctx.lowering_context,
        avals_in=[pred_aval],
        avals_out=[pred_aval.update(dtype=np.bool_)],
        block_shapes=[None],
    )
    pred = lower_fun(lambda x: x != 0)(lower_ctx, pred)
  if not args:
    return x
  # Assume x and y, which we check above.
  y, = args
  return arith.select(pred, y, x)


def _clamp(min, operand, max):
  res = jnp.maximum(operand, min)
  return jnp.minimum(res, max)


@register_lowering_rule(lax.clamp_p, kernel_types=[*tpu_core.CoreType])
def _clamp_lowering_rule(ctx: LoweringRuleContext, min, operand, max):
  """Compute minimum_p(maximum_p(min, operand), max)."""
  return lower_fun(_clamp)(ctx, min, operand, max)


def _lower_jaxpr_to_for_loop(ctx: LoweringRuleContext,
                             jaxpr: jax_core.Jaxpr, start: int | ir.Value,
                             num_steps: int | ir.Value, consts, *args,
                             has_loop_index: bool,
                             unroll: int):
  is_static_start = not isinstance(start, ir.Value)
  is_static_steps = not isinstance(num_steps, ir.Value)

  if unroll == 0:
    if is_static_steps:
      unroll = num_steps
    else:
      raise ValueError(
        "Cannot fully unroll loop with dynamic number of steps (unroll=0)")

  is_full_static_unroll = (
      is_static_start and is_static_steps and num_steps == unroll
  )
  supports_late_unroll = not ctx.forward_compatible
  # TODO(apaszke): Remove forward_compatible check and associated code after 20.08.2026
  if unroll > 1 and (is_full_static_unroll or not supports_late_unroll):
    consts_ft = ft.flatten(consts)
    const_types = [val.type for val in consts_ft.vals]
    args_types = [val.type for val in args]

    user_grid_indices = ctx.lowering_context.user_grid_indices
    has_grid = user_grid_indices is not None
    grid_arity = len(user_grid_indices) if has_grid else 0

    func_arg_types = []
    if has_grid:
      func_arg_types.extend(val.type for val in user_grid_indices)
    func_arg_types.extend(const_types)
    if has_loop_index:
      func_arg_types.append(_dtype_to_ir_type(jnp.int32))
    func_arg_types.extend(args_types)

    def body_builder(block_args: list[ir.Value]) -> list[ir.Value]:
      if has_grid:
        block_grid_indices = block_args[:grid_arity]
        block_rest = block_args[grid_arity:]
      else:
        block_grid_indices = None
        block_rest = block_args

      lowering_context = ctx.lowering_context.replace(
          block_shapes=ctx.block_shapes,
          user_grid_indices=block_grid_indices,
          name_stack=source_info_util.NameStack(),
      )
      block_consts, block_rest = split_list(block_rest, [len(consts_ft)])
      return jaxpr_subcomp(
          lowering_context,
          jaxpr,
          *consts_ft.update(block_consts).unflatten(),
          *block_rest,
      )

    func_op = _emit_detached_func(
        "_unrolled_loop_body",
        func_arg_types,
        args_types,
        body_builder
    )

    def _run_body(i, args):
      call_args = []
      if has_grid:
        call_args.extend(user_grid_indices)
      call_args.extend(consts_ft.vals)
      if has_loop_index:
        call_args.append(i)
      call_args.extend(args)
      outs = jax_mlir_ext.inlined_func_call(func_op.operation, call_args)
      return outs
  else:
    def _run_body(i, args):
      lowering_context = ctx.lowering_context.replace(
          block_shapes=ctx.block_shapes)
      if has_loop_index:
        args = jaxpr_subcomp(lowering_context, jaxpr, *consts, i, *args)
      else:
        args = jaxpr_subcomp(lowering_context, jaxpr, *consts, *args)
      return args

  if is_full_static_unroll:
    # No need for an scf.For. We can just unroll completely
    for i in range(start, start + num_steps):
      args = _run_body(
          ir_constant(i, mlir_type=_dtype_to_ir_type(jnp.int32)), args
      )
    return args

  lbd = _ensure_mlir_value(start, pallas_core.index_map_grid_aval)
  remainder = 0
  main_range = 0
  ubd = lbd
  unroll_attr = None

  # TODO(apaszke): Remove forward_compatible check after 12.08.2026
  if (unroll > 1 and supports_late_unroll) or (
      unroll == 1 and not is_static_steps
  ):
    num_steps_val = _ensure_mlir_value(
        num_steps, pallas_core.index_map_grid_aval
    )
    main_ubd = ubd = arith.addi(lbd, num_steps_val)
    if unroll > 1:
      unroll_attr = ir.IntegerAttr.get(ir.IntegerType.get_signless(32), unroll)
      unroll = 1  # The attr takes over unrolling.

    has_main = True
    has_static_remainder = False
    has_dynamic_remainder = False
  elif is_static_steps:
    main_steps = num_steps // unroll
    remainder = num_steps % unroll

    main_range = main_steps * unroll
    main_ubd = arith.addi(
        lbd, ir_constant(main_range, mlir_type=_dtype_to_ir_type(jnp.int32))
    )

    has_main = main_steps > 0
    has_static_remainder = remainder > 0
    has_dynamic_remainder = False
  else:
    num_steps_val = _ensure_mlir_value(
        num_steps, pallas_core.index_map_grid_aval
    )
    ubd = arith.addi(lbd, num_steps_val)

    unroll_val = ir_constant(unroll, mlir_type=_dtype_to_ir_type(jnp.int32))
    main_steps_val = arith.divsi(num_steps_val, unroll_val)
    main_range_val = arith.muli(main_steps_val, unroll_val)
    main_ubd = arith.addi(lbd, main_range_val)

    has_main = True
    has_static_remainder = False
    has_dynamic_remainder = True

  if has_main:
    step_val = ir_constant(unroll, mlir_type=_dtype_to_ir_type(jnp.int32))
    main_for_op = scf.ForOp(lbd, main_ubd, step_val, args)
    if unroll_attr is not None:
      main_for_op.attributes["tpu.late_unroll"] = unroll_attr
    with ir.InsertionPoint(main_for_op.body):
      iv = main_for_op.induction_variable
      inner_args = main_for_op.inner_iter_args

      loop_args = inner_args
      for step_idx in range(unroll):
        if step_idx == 0:
          actual_i = iv
        else:
          actual_i = arith.addi(
              iv,
              ir_constant(step_idx, mlir_type=_dtype_to_ir_type(jnp.int32)),
          )
        loop_args = _run_body(actual_i, loop_args)
      scf.yield_(loop_args)
    args = main_for_op.results

  if has_static_remainder:
    for i in range(remainder):
      actual_i = arith.addi(
          lbd,
          ir_constant(
              main_range + i, mlir_type=_dtype_to_ir_type(jnp.int32)
          ),
      )
      args = _run_body(actual_i, args)

  elif has_dynamic_remainder:
    one_val = ir_constant(1, mlir_type=_dtype_to_ir_type(jnp.int32))
    rem_for_op = scf.ForOp(main_ubd, ubd, one_val, args)
    with ir.InsertionPoint(rem_for_op.body):
      iv = rem_for_op.induction_variable
      inner_args = rem_for_op.inner_iter_args
      inner_out = _run_body(iv, inner_args)
      scf.yield_(inner_out)
    args = rem_for_op.results

  return args


@register_lowering_rule(
    lax.scan_p, kernel_types=[*tpu_core.CoreType], ensure_mlir_values=False
)
def _scan_lowering_rule(
    ctx: LoweringRuleContext,
    *args,
    jaxpr: jax_core.Jaxpr,
    length: int,
    reverse: bool,
    unroll: int,
    ft_in,
    ft_out,
):
  num_consts, num_carry, _ = (len(g) for g in ft_in.unpack())
  # Can only handle fori_loop-like scans
  if reverse: raise NotImplementedError
  del reverse

  jaxpr_body, jaxpr_consts = jaxpr, jaxpr.consts
  if jaxpr_consts: raise NotImplementedError
  del jaxpr_consts

  jaxpr_body, has_loop_index = pallas_utils.pattern_match_scan_to_fori_loop(
      jaxpr_body, num_consts, num_carry
  )
  consts, args = split_list(args, [num_consts])
  consts_avals, args_avals = split_list(ctx.avals_in, [num_consts])
  if has_loop_index:
    loop_index_start, *args = args
    loop_index_start = loop_index_start
    args_avals = args_avals[1:]
  else:
    loop_index_start = 0
  consts = map(_ensure_valid_argument, consts, consts_avals)
  args = map(_ensure_valid_argument, args, args_avals)
  out = _lower_jaxpr_to_for_loop(
      ctx, jaxpr_body, loop_index_start, length,
      consts, *args, has_loop_index=has_loop_index,
      unroll=unroll)
  if has_loop_index:
    lbd = _ensure_mlir_value(loop_index_start, pallas_core.index_map_grid_aval)
    ubd = arith.addi(
        lbd, ir_constant(length, mlir_type=_dtype_to_ir_type(jnp.int32))
    )
    out = [ubd, *out]
  return out


def _lower_while_via_fori(
    ctx: LoweringRuleContext,
    *args,
    fori_jaxpr,
    cond_nconsts,
    cond_jaxpr,
    body_nconsts,
    body_jaxpr,
):
  _, body_consts, carry = split_list(args, [cond_nconsts, body_nconsts])
  (lb, ub), args = carry[:2], carry[2:]
  for_out = _lower_jaxpr_to_for_loop(
      ctx.replace(
          block_shapes=(
              *ctx.block_shapes[: body_nconsts + 1],
              *ctx.block_shapes[body_nconsts + 2 :],
          ),
      ),
      fori_jaxpr,
      lb,
      arith.subi(ub, lb),
      body_consts,
      *args,
      has_loop_index=True,
      unroll=1,
  )
  lb_aval = ctx.avals_in[cond_nconsts + body_nconsts]
  final_i = (
      arith.maxui(lb, ub)
      if jnp.issubdtype(lb_aval.dtype, jnp.unsignedinteger)
      else arith.maxsi(lb, ub)
  )
  return [final_i, ub, *for_out]


@register_lowering_rule(lax.while_p, kernel_types=[*tpu_core.CoreType])
def _while_lowering_rule(
    ctx: LoweringRuleContext,
    *args,
    cond_nconsts,
    cond_jaxpr,
    body_nconsts,
    body_jaxpr,
):
  # First try to lower via a simpler fori loop, which may optimize better.
  fori_jaxpr, _ = pallas_utils.pattern_match_while_to_fori_loop(
      cond_jaxpr, cond_nconsts, body_jaxpr, body_nconsts
  )
  if fori_jaxpr is not None:
    return _lower_while_via_fori(
        ctx,
        *args,
        fori_jaxpr=fori_jaxpr,
        cond_nconsts=cond_nconsts,
        cond_jaxpr=cond_jaxpr,
        body_nconsts=body_nconsts,
        body_jaxpr=body_jaxpr,
    )

  # If we fail conversion to fori, fallback to an ordinary while loop.
  cond_consts, body_consts, carry = split_list(
      args, [cond_nconsts, body_nconsts]
  )
  cond_const_block_shapes, body_const_block_shapes, carry_block_shapes = (
      split_list(ctx.block_shapes, [cond_nconsts, body_nconsts])
  )
  carry_types = [a.type for a in carry]
  while_op = scf.WhileOp(carry_types, carry)

  before_block = while_op.before.blocks.append(*carry_types)
  with ir.InsertionPoint.at_block_begin(before_block):
    cond_args = [*cond_consts, *before_block.arguments]
    [cond] = jaxpr_subcomp(
        ctx.lowering_context.replace(
            block_shapes=[*cond_const_block_shapes, *carry_block_shapes]
        ),
        cond_jaxpr,
        *cond_args,
    )
    scf.condition(cond, before_block.arguments)

  after_block = while_op.after.blocks.append(*carry_types)
  with ir.InsertionPoint.at_block_begin(after_block):
    body_args = [*body_consts, *after_block.arguments]
    loop_out = jaxpr_subcomp(
        ctx.lowering_context.replace(
            block_shapes=[*body_const_block_shapes, *carry_block_shapes],
        ),
        body_jaxpr,
        *body_args,
    )
    if loop_out:
      scf.yield_(loop_out)
  return list(while_op.results)


@register_lowering_rule(lax.cond_p, kernel_types=[*tpu_core.CoreType])
def _cond_lowering_rule(ctx: LoweringRuleContext, *args, branches, **params):
  index, *args = args
  constant_index = _fold_and_get_constant_value(index)

  if constant_index is not None:
    return jaxpr_subcomp(
        ctx.lowering_context.replace(block_shapes=ctx.block_shapes[1:]), branches[constant_index], *args
    )
  out_types = map(ctx.aval_to_ir_type, ctx.avals_out)
  lowering_context = ctx.lowering_context.replace(
      block_shapes=ctx.block_shapes[1:],
  )

  # Lower to a balanced binary tree of if/else, so that every branch is reached
  # after O(log N) comparisons instead of O(N) for a linear cascade.
  # `scf.IndexSwitchOp` is not an option, since it has no TPU lowering
  # (b/502722198). The index is assumed to be in bounds (`lax.switch` clamps
  # it).
  def lower_range(lo: int, hi: int) -> Sequence[ir.Value]:
    if hi - lo == 1:
      return jaxpr_subcomp(lowering_context, branches[lo], *args)
    mid = (lo + hi) // 2
    if hi - lo == 2:
      # Equivalent to `index >= mid` here. For two branches (e.g. `lax.cond`)
      # this emits `index != 0`, which folds away the `extui` of a boolean
      # predicate.
      pred = arith.cmpi(
          arith.CmpIPredicate.ne, index, ir_constant(lo, index.type)
      )
      then_range, else_range = (mid, hi), (lo, mid)
    else:
      pred = arith.cmpi(
          arith.CmpIPredicate.slt, index, ir_constant(mid, index.type)
      )
      then_range, else_range = (lo, mid), (mid, hi)
    if_op = scf.IfOp(pred, out_types, has_else=True)
    with ir.InsertionPoint(if_op.then_block):
      scf.yield_(lower_range(*then_range))
    assert if_op.else_block is not None
    with ir.InsertionPoint(if_op.else_block):
      scf.yield_(lower_range(*else_range))
    return if_op.results

  return lower_range(0, len(branches))


@register_lowering_rule(pjit.jit_p, kernel_types=[*tpu_core.CoreType])
def _pjit_lowering_rule(ctx: LoweringRuleContext, *args, jaxpr, **_):
  util.test_event("pallas_mosaic_pjit_lowering")
  lowering_context = ctx.lowering_context.replace(block_shapes=ctx.block_shapes)
  return jaxpr_subcomp(lowering_context, jaxpr, *args)


# TODO(jburnim): Lowering rules for SC and Mosaic GPU.

@register_lowering_rule(custom_fusion_lib.custom_fusion_p)
def _custom_fusion_lowering_rule(
    ctx: LoweringRuleContext,
    *args,
    jaxpr: jax_core.Jaxpr,
    num_consts: int,
    pallas_jaxpr: jax_core.Jaxpr | None,
    pallas_num_consts: int,
    **_,
):
  consts, pallas_consts, args = split_list(
      args, [num_consts, pallas_num_consts]
  )
  c_bs, p_bs, arg_bs = split_list(
      ctx.block_shapes, [num_consts, pallas_num_consts]
  )
  if pallas_jaxpr is None:
    pallas_jaxpr = jaxpr
    pallas_consts = consts
    p_bs = c_bs
  if pallas_jaxpr.constvars:
    pallas_jaxpr = pe.convert_constvars_jaxpr(pallas_jaxpr)
  lowering_context = ctx.lowering_context.replace(
      block_shapes=(*p_bs, *arg_bs)
  )
  return jaxpr_subcomp(
      lowering_context, pallas_jaxpr, *pallas_consts, *args
  )


@register_lowering_rule(jax_core.eval_jaxpr_p, kernel_types=[*tpu_core.CoreType])
def _eval_jaxpr_lowering_rule(ctx: LoweringRuleContext, *args, call_jaxpr, **_):
  lowering_context = ctx.lowering_context.replace(block_shapes=ctx.block_shapes)
  return jaxpr_subcomp(lowering_context, call_jaxpr, *args)


@register_lowering_rule(pjit.reshard_p, kernel_types=[*tpu_core.CoreType])
def _reshard_lowering_rule(ctx: LoweringRuleContext, x, *, dst_sharding,
                           concrete_mesh, reduction_order):
  return x


@register_lowering_rule(custom_derivatives.custom_jvp_call_p)
def _custom_jvp_call_lowering_rule(
    ctx: LoweringRuleContext,
    *args,
    call_jaxpr: jax_core.Jaxpr,
    jvp_jaxpr_fun,
    num_consts: int,
    symbolic_zeros: bool,
):
  del jvp_jaxpr_fun, num_consts, symbolic_zeros
  if call_jaxpr.consts:
    raise NotImplementedError(
        "Closed-over constants in custom_jvp are not supported in Mosaic TPU"
        " lowering. Pass constant arrays as explicit inputs or capture them via"
        " Refs instead."
    )
  lowering_context = ctx.lowering_context.replace(block_shapes=ctx.block_shapes)
  return jaxpr_subcomp(lowering_context, call_jaxpr, *args)


@register_lowering_rule(custom_derivatives.custom_vjp_call_p)
def _custom_vjp_call_lowering_rule(
    ctx: LoweringRuleContext,
    *args,
    call_jaxpr,
    fwd_jaxpr_thunk,
    out_trees,
    symbolic_zeros,
    bwd,
    num_consts,
):
  del fwd_jaxpr_thunk, out_trees, symbolic_zeros, bwd, num_consts
  if call_jaxpr.consts:
    raise NotImplementedError(
        "Closed-over constants in custom_vjp are not supported in Mosaic TPU"
        " lowering. Pass constant arrays as explicit inputs or capture them via"
        " Refs instead."
    )
  lowering_context = ctx.lowering_context.replace(block_shapes=ctx.block_shapes)
  return jaxpr_subcomp(lowering_context, call_jaxpr, *args)


@register_lowering_rule(debugging.debug_callback_p)
def _debug_callback_lowering_rule(ctx: LoweringRuleContext, *args, **kwargs):
  del ctx, args, kwargs
  # No-op debug callbacks in Mosaic for now
  return []


@register_lowering_rule(
    primitives.program_id_p, kernel_types=[*tpu_core.CoreType]
)
def _program_id_lowering_rule(ctx: LoweringRuleContext, *, axis: int):
  if ctx.lowering_context.user_grid_indices is None:
    raise ValueError(
        f"program id: {axis} was passed, but user did not provide a grid."
    )
  length = len(ctx.lowering_context.user_grid_indices)
  if axis not in range(length):
    raise ValueError(
        f"user passed in program id with axis: {axis}, but grid only has"
        f" length: {length}"
    )
  return ctx.lowering_context.user_grid_indices[axis]


@register_lowering_rule(
    primitives.num_programs_p, kernel_types=[*tpu_core.CoreType]
)
def _num_programs_lowering_rule(ctx: LoweringRuleContext, *, axis: int):
  vmapped_axes = set(ctx.lowering_context.vmapped_dims)
  seen_user_axes = 0
  for i in range(ctx.lowering_context.grid_rank):
    seen_user_axes += int(i not in vmapped_axes)
    if seen_user_axes == axis + 1:
      break
  else:
    raise ValueError(
        f"user passed in program id with axis: {axis}, but grid only has"
        f" length: {ctx.lowering_context.grid_rank}"
    )
  return tpu.iteration_bound(i)


@register_lowering_rule(lax_internal.tile_p)
def _tile_lowering_rule(ctx: LoweringRuleContext, x, *, reps):
  del ctx  # Unused.
  for axis, repeats in enumerate(reps):
    if repeats > 1:
      x = tpu.concatenate([x] * repeats, dimension=axis)
  return x


@register_lowering_rule(tpu_primitives.roll_p)
def _roll_lowering_rule(
    ctx: LoweringRuleContext, x, shift, *, axis, stride, stride_axis
):
  return tpu.dynamic_rotate(
      x,
      shift,
      axis,
      stride=stride,
      stride_dimension=stride_axis,
  )


@register_lowering_rule(lax.rev_p)
def _rev_lowering_rule(ctx: LoweringRuleContext, x, *, dimensions):
  x_aval, = ctx.avals_in
  shape = x_aval.shape
  dims = tuple(axis for axis in dimensions if shape[axis] > 1)
  if not dims:
    return x

  supports_i8_bool = (
      not ctx.forward_compatible and ctx.is_libtpu_at_least("0.0.56"))

  def _rev(val):
    rank = val.ndim
    for axis in dims:
      if axis < rank - 2:
        parts = lax.split(val, (1,) * shape[axis], axis)[::-1]
        val = lax.concatenate(parts, axis)
    minor_dims = tuple(axis for axis in dims if axis >= rank - 2)
    if not minor_dims:
      return val

    is_bool = val.dtype == jnp.bool_
    info = tpu_info.get_tpu_info()
    tpu_gen, lanes = info.generation, info.num_lanes
    bool_dtype = jnp.int8 if supports_i8_bool and tpu_gen >= 6 else jnp.int32
    bitwidth = (
        dtypes.itemsize_bits(bool_dtype) if is_bool
        else dtypes.itemsize_bits(val.dtype))
    if bitwidth not in (8, 16, 32):
      raise NotImplementedError(
          "lax.rev on Mosaic TPU only supports bool and 8-, 16-, or 32-bit"
          f" types, got {val.dtype}")
    lane_min_gen = (
        6 if bitwidth == 16 else (5 if rank == 1 and bitwidth == 8 else 4))
    sublane_min_gen = 5 if bitwidth == 32 else 6
    min_gen = max(
        lane_min_gen if axis == rank - 1 else sublane_min_gen
        for axis in minor_dims)
    if tpu_gen < min_gen:
      raise NotImplementedError(
          f"lax.rev of {val.dtype}{list(shape)} along dimensions={dimensions}"
          f" requires TPU v{min_gen}+, got TPU v{tpu_gen}")
    idx_dtype = {8: jnp.uint8, 16: jnp.uint16, 32: jnp.uint32}[bitwidth]
    sub_tile = info.num_sublanes * (32 // bitwidth)

    def rev_minor(arr, axis):
      axis_size = arr.shape[axis]
      tile = lanes if axis == arr.ndim - 1 else sub_tile
      # arith.xori lowers natively for i8/i16/i32; arith.subi needs i16/i32.
      fits_tile = axis_size <= tile and (
          bitwidth != 8 or axis_size & (axis_size - 1) == 0)
      chunk_size = axis_size if fits_tile else tile
      idx = lax.broadcasted_iota(
          idx_dtype, (*arr.shape[:axis], chunk_size, *arr.shape[axis + 1:]),
          axis)
      last = idx_dtype(chunk_size - 1)
      rev_idx = (
          last - idx if chunk_size & (chunk_size - 1)
          else lax.bitwise_xor(idx, last))[..., None]
      batch = tuple(i for i in range(arr.ndim) if i != axis)
      dnums = lax.GatherDimensionNumbers((), (axis,), (axis,), batch, batch)
      rem = axis_size % chunk_size
      sizes = (
          *[chunk_size] * (axis_size // chunk_size), *([rem] if rem else []))
      chunks = [lax.gather(chunk, rev_idx, dnums, (1,) * arr.ndim)
                for chunk in lax.split(arr, sizes, axis)]
      if not rem:
        return lax.concatenate(chunks[::-1], axis)
      else:
        # Reversed tail sits in `[chunk_size - rem, chunk_size)`; roll to 0.
        arr = lax.concatenate([*chunks[-2::-1], chunks[-1]], axis)
        arr = tpu_primitives.roll(arr, jnp.int32(rem), axis)
        return lax.slice_in_dim(arr, 0, axis_size, axis=axis)

    if is_bool:
      val = val.astype(bool_dtype)
    if rank == 1:
      axis_size, = shape
      if axis_size > lanes and tpu_gen >= sublane_min_gen:
        if pad := (-axis_size) % lanes:
          val = lax.concatenate([val[:pad], val], 0)
        folded = rev_minor(rev_minor(val.reshape(-1, lanes), 0), 1)
        val = folded.reshape(-1)[:axis_size]
      else:
        val = rev_minor(val.reshape(1, axis_size), 1).reshape(axis_size)
    else:
      for axis in minor_dims:
        val = rev_minor(val, axis)
    return val.astype(jnp.bool_) if is_bool else val

  return lower_fun(_rev)(ctx, x)


@register_lowering_rule(lax.slice_p, kernel_types=[*tpu_core.CoreType])
def _slice_lowering_rule(
    ctx: LoweringRuleContext, x, limit_indices, start_indices, strides
):
  """Lowers a slice to vector dialect."""
  (aval_out,) = ctx.avals_out
  out_type = ctx.aval_to_ir_type(aval_out)
  if strides is None:
    strides = [1] * len(start_indices)
  sizes = [l - s for l, s in zip(limit_indices, start_indices)]
  return vector.extract_strided_slice(
      out_type, x, start_indices, sizes, strides
  )


def _cumred_lowering_rule(
    ctx: LoweringRuleContext, x, *, axis: int, reverse: bool, combine,
    allow_bool: bool = False,
):
  (x_aval,) = ctx.avals_in
  supports_1d_and_bool = (
      not ctx.forward_compatible and ctx.is_libtpu_at_least("0.0.56"))
  is_bool = x_aval.dtype == jnp.bool_
  if ((is_bool and not (allow_bool and supports_1d_and_bool))
      or (not is_bool and x_aval.dtype not in (
          jnp.float32, jnp.bfloat16, jnp.int32, jnp.uint32))):
    raise NotImplementedError(
        f"Cumulative reduction does not support {x_aval.dtype} operands")
  n = x_aval.shape[axis]
  if not isinstance(n, int):
    raise NotImplementedError(
        "Cumulative reduction does not support dynamic axis size")
  if n <= 1:
    return x

  def _roll(arr, amount):
    if arr.ndim == 1 and not supports_1d_and_bool:
      return tpu_primitives.roll(arr[None], amount, 1)[0]
    return tpu_primitives.roll(arr, amount, axis)

  def _scan(cur):
    idx = lax.broadcasted_iota(jnp.int32, cur.shape, axis)
    for bit in range((n - 1).bit_length()):
      shift = 1 << bit
      if reverse:
        cur = jnp.where(
            idx < n - shift, combine(cur, _roll(cur, n - shift)), cur)
      else:
        cur = jnp.where(idx >= shift, combine(_roll(cur, shift), cur), cur)
    return cur

  return lower_fun(_scan)(ctx, x)
register_lowering_rule(lax.cumsum_p)(
    functools.partial(_cumred_lowering_rule, combine=lax.add))
register_lowering_rule(lax.cummax_p)(
    functools.partial(_cumred_lowering_rule, combine=lax.max, allow_bool=True))
register_lowering_rule(lax.cummin_p)(
    functools.partial(_cumred_lowering_rule, combine=lax.min, allow_bool=True))


@register_lowering_rule(lax.dynamic_slice_p)
def _dynamic_slice_lowering_rule(
    ctx: LoweringRuleContext, x, *start_indices, slice_sizes
):
  x_aval, *start_avals = ctx.avals_in
  supports_1d_and_bool = (
      not ctx.forward_compatible and ctx.is_libtpu_at_least("0.0.56"))
  if (
      (x_aval.dtype == jnp.bool_ and not supports_1d_and_bool)
      or (x_aval.dtype != jnp.bool_
          and dtypes.itemsize_bits(x_aval.dtype) not in (4, 8, 16, 32))
  ):
    raise NotImplementedError(
        f"dynamic_slice does not support {x_aval.dtype} operands"
    )
  if start_avals and start_avals[0].dtype not in (jnp.int32, jnp.uint32):
    raise NotImplementedError(
        "dynamic_slice only supports int32 and uint32 start_indices, got"
        f" {start_avals[0].dtype}"
    )

  def _dynamic_slice(x, *starts):
    for axis, (s, d, size) in enumerate(zip(starts, x.shape, slice_sizes)):
      if size != d:
        s = lax.clamp(s.dtype.type(0), s, s.dtype.type(d - size))
        if x.ndim == 1 and not supports_1d_and_bool:
          x = tpu_primitives.roll(x[None], d - s, 1)[0]
        else:
          x = tpu_primitives.roll(x, d - s, axis)
        x = lax.slice_in_dim(x, 0, size, axis=axis)
    return x

  return lower_fun(_dynamic_slice)(ctx, x, *start_indices)


@register_lowering_rule(
    lax.xor_p, kernel_types=[*tpu_core.CoreType], ensure_mlir_values=False
)
def _xor_lowering_rule(ctx: LoweringRuleContext, x, y):
  x, y = _bcast(
      x,
      y,
      ctx.avals_in[0],
      ctx.avals_in[1],
      ctx.avals_out[0],
      ctx.lowering_context.dynamic_shape_replacement_fn,
  )
  return arith.xori(x, y)


@register_lowering_rule(
    lax.shift_left_p,
    kernel_types=[*tpu_core.CoreType],
    ensure_mlir_values=False,
)
def _shift_left_lowering_rule(ctx: LoweringRuleContext, x, d):
  x, d = _bcast(
      x,
      d,
      ctx.avals_in[0],
      ctx.avals_in[1],
      ctx.avals_out[0],
      ctx.lowering_context.dynamic_shape_replacement_fn,
  )
  return arith.shli(x, d)


@register_lowering_rule(
    lax.shift_right_arithmetic_p,
    kernel_types=[*tpu_core.CoreType],
    ensure_mlir_values=False,
)
def _shift_right_arithmetic_lowering_rule(ctx: LoweringRuleContext, x, d):
  x, d = _bcast(
      x,
      d,
      ctx.avals_in[0],
      ctx.avals_in[1],
      ctx.avals_out[0],
      ctx.lowering_context.dynamic_shape_replacement_fn,
  )
  return arith.shrsi(x, d)


@register_lowering_rule(
    lax.shift_right_logical_p,
    kernel_types=[*tpu_core.CoreType],
    ensure_mlir_values=False,
)
def _shift_right_logical_lowering_rule(ctx: LoweringRuleContext, x, d):
  x, d = _bcast(
      x,
      d,
      ctx.avals_in[0],
      ctx.avals_in[1],
      ctx.avals_out[0],
      ctx.lowering_context.dynamic_shape_replacement_fn,
  )
  return arith.shrui(x, d)


@register_lowering_rule(lax.erf_inv_p)
def _erf_inv_lowering_rule(ctx: LoweringRuleContext, x):
  return lower_fun(
      pallas_utils.erf_inv_lowering_helper,
  )(ctx, x)


@register_lowering_rule(lax.fmuladd_p, kernel_types=[*tpu_core.CoreType])
def _fmuladd_lowering_rule(ctx: LoweringRuleContext, a, b, c):
  (aval_out,) = ctx.avals_out
  out_ty = ctx.aval_to_ir_type(aval_out)
  a, b, c = (
      vector.broadcast(out_ty, x) if x_aval.shape != aval_out.shape else x
      for x, x_aval in zip((a, b, c), ctx.avals_in)
  )
  return arith.addf(arith.mulf(a, b), c)


@register_lowering_rule(lax.polynomial_p, kernel_types=[*tpu_core.CoreType])
def _polynomial_lowering_rule(
    ctx: LoweringRuleContext, x, *coeffs, unroll=None
):
  return lower_fun(lax_internal.polynomial_lower)(
      ctx, x, *coeffs, unroll=unroll
  )


@register_lowering_rule(primitives.reciprocal_p)
def _reciprocal_lowering_rule(
    ctx: LoweringRuleContext, x, *, approx, full_range
):
  if not isinstance(x.type.element_type, (ir.F32Type, ir.BF16Type)):
    raise ValueError("Only float32 and bfloat16 are supported.")
  if (
      TYPE_CHECKING
      or ctx.forward_compatible
  ):
    return tpu.reciprocal(x, approx=approx)
  else:
    return tpu.reciprocal(x, approx=approx, full_range=full_range)


@register_lowering_rule(tpu_primitives.stochastic_round_p)
def _stochastic_round_lowering_rule(
    ctx: LoweringRuleContext, x, random_bits, *, target_dtype
):
  if not isinstance(x.type.element_type, ir.F32Type):
    raise ValueError("Only float32 input is supported.")
  if target_dtype not in [
      jnp.bfloat16,
      jnp.float8_e5m2,
      jnp.float8_e4m3fn,
      jnp.float8_e4m3b11fnuz,
      jnp.float4_e2m1fn,
      jnp.int4,
  ]:
    raise ValueError(f"Unsupported target dtype: {target_dtype}")
  (_, in_aval,) = ctx.avals_in
  out_type = ir.VectorType.get(
      ctx.lowering_context.dynamic_shape_replacement_fn(in_aval.shape),
      mlir.dtype_to_ir_type(jnp.dtype(target_dtype))
  )
  return tpu.stochastic_convert(out_type, x, random_bits)


@register_lowering_rule(tpu_primitives.pack_elementwise_p)
def _pack_elementwise_lowering_rule(
    ctx: LoweringRuleContext, *xs, packed_dtype
):
  in_aval = ctx.avals_in[0]
  out_aval = ctx.avals_out[0]
  packed_ir_type = _dtype_to_ir_type(packed_dtype)
  out_type = ir.VectorType.get(
      ctx.lowering_context.dynamic_shape_replacement_fn(in_aval.shape),
      _dtype_to_ir_type(out_aval.dtype))
  return tpu.pack_elementwise(out_type, xs, target_type=packed_ir_type)


@register_lowering_rule(tpu_primitives.unpack_elementwise_p)
def _unpack_elementwise_lowering_rule(
    ctx: LoweringRuleContext, x, index, packed_dtype, unpacked_dtype
):
  in_aval = ctx.avals_in[0]
  out_type = ir.VectorType.get(
      ctx.lowering_context.dynamic_shape_replacement_fn(in_aval.shape),
      _dtype_to_ir_type(unpacked_dtype)
  )
  return tpu.unpack_elementwise(
      out_type, x, source_type=_dtype_to_ir_type(packed_dtype), index=index)


@register_lowering_rule(
    tpu_primitives.bitcast_p, kernel_types=tpu_core.CoreType
)
def _bitcast_lowering_rule(ctx: LoweringRuleContext, x, *, ty, dim):
  del ty
  (in_aval,) = ctx.avals_in
  (out_aval,) = ctx.avals_out
  out_type = ctx.aval_to_ir_type(out_aval)
  if x.type == out_type:
    return x
  if dim == in_aval.ndim - 2:
    return tpu.bitcast(out_type, x)
  assert dim == in_aval.ndim - 1, (dim, in_aval.ndim)
  if ctx.lowering_context.kernel_type == tpu_core.CoreType.TC:
    if dtypes.itemsize_bits(in_aval.dtype) != dtypes.itemsize_bits(
        out_aval.dtype
    ):
      raise NotImplementedError(
          "Bitcasting along the minormost dimension between different"
          " bitwidths is not supported on TensorCore."
      )
    return tpu.bitcast(out_type, x)
  return vector.bitcast(out_type, x)


@register_lowering_rule(
    lax.bitcast_convert_type_p, kernel_types=[*tpu_core.CoreType]
)
def _bitcast_convert_type_lowering_rule(
    ctx: LoweringRuleContext, x, *, new_dtype
):
  (in_aval, ) = ctx.avals_in
  (out_aval,) = ctx.avals_out
  out_type = ctx.aval_to_ir_type(out_aval)
  if x.type == out_type:
    return x
  old_bitwidth = dtypes.itemsize_bits(in_aval.dtype)
  new_bitwidth = dtypes.itemsize_bits(new_dtype)
  if old_bitwidth != new_bitwidth:
    raise NotImplementedError("Changing bitwidths not supported.")
  if in_aval.shape:
    return tpu.bitcast(out_type, x)
  return arith.bitcast(out_type, x)


def _poison_memref(ref: ir.Value, memory_space: AnyMemorySpace):
  memref_type = ref.type
  elem_type = memref_type.element_type

  if isinstance(elem_type, ir.FloatType):
    poison_val = ir_constant(float("nan"), elem_type)
  elif isinstance(elem_type, ir.IntegerType):
    width = elem_type.width
    if width == 1:
      poison_val = ir_constant(True, elem_type)
    else:
      poison_val = ir_constant(-(1 << (width - 1)), elem_type)
  else:
    raise NotImplementedError(
        f"Unsupported element type for poisoning: {elem_type}"
    )

  shape = memref_type.shape
  zero = _make_index(0)
  match memory_space:
    case tpu_core.MemorySpace.VMEM:
      vector_type = ir.VectorType.get(shape, elem_type)
      poison_vec = vector.broadcast(vector_type, poison_val)
      vector.store(poison_vec, ref, [zero] * len(shape))
    case tpu_core.MemorySpace.SMEM:
      one = _make_index(1)
      bounds = [_make_index(d) for d in shape]

      # SMEM refs can be tiled, so loop per axis instead of flattening.
      def _store(dim_idx: int, indices: list[ir.Value]):
        if dim_idx == len(bounds):
          memref.store(poison_val, ref, indices)
          return
        loop = scf.ForOp(zero, bounds[dim_idx], one)
        with ir.InsertionPoint(loop.body):
          _store(dim_idx + 1, [*indices, loop.induction_variable])
          scf.yield_([])

      _store(0, [])
    case _:
      raise NotImplementedError(
          f"Buffer poisoning is not supported for {memory_space!r}."
      )


def _alloc_value(
    aval: jax_core.AbstractValue | ShapedAbstractValue, *, ctx: LoweringRuleContext
) -> ir.Value | AccRef | _RefUnionBundle:
  if isinstance(aval, pallas_core.AbstractRefUnion):
    if ctx.lowering_context.kernel_type is not tpu_core.CoreType.TC:
      raise NotImplementedError(
          "RefUnion is only supported on TensorCore, got"
          f" {ctx.lowering_context.kernel_type}."
      )
    # TODO(slebedev): Remove once minimum jaxlib includes `tpu.AllocaUnionOp`.
    if not hasattr(tpu, "AllocaUnionOp"):
      raise NotImplementedError("RefUnion requires a newer jaxlib.")
    # TODO(slebedev): Remove after 2027-01-09 once `_FWD_COMPAT_VERSION >= 22`.
    if ctx.forward_compatible or ctx.lowering_context.backend is None:
      raise NotImplementedError(
          "RefUnion is not supported in forward-compatible mode or without a"
          " TPU backend."
      )
    # TODO(slebedev): Remove once minimum libtpu is >= 0.0.55.
    if not ctx.is_libtpu_at_least("0.0.55"):
      raise NotImplementedError("RefUnion requires libtpu >= 0.0.55.")
    memory_space = tpu_core.memory_space_to_tpu_memory_space(
        aval.memory_space, ctx.lowering_context.kernel_type
    )
    if memory_space not in (VMEM, SMEM):
      raise ValueError(
          "RefUnion on TPU only supports VMEM and SMEM, got"
          f" {aval.memory_space}."
      )
    group_sizes = [
        len(leaves)
        for group in aval.refs
        if (leaves := tree_util.tree_leaves(group))
    ]
    result_types = map(ctx.aval_to_ir_type, tree_util.tree_leaves(aval.refs))
    op = tpu.AllocaUnionOp(result_types, group_sizes)
    if pallas_core.poison_buffers_enabled():
      for res in op.results:
        _poison_memref(res, memory_space)
    return _RefUnionBundle(tuple(op.results))
  if isinstance(aval, state.AbstractRef):
    kernel_type = ctx.lowering_context.kernel_type
    memory_space = tpu_core.memory_space_to_tpu_memory_space(
        aval.memory_space, kernel_type
    )
    if isinstance(memory_space, pallas_core.CoreMemorySpace):
      raise ValueError(
          f"Cannot allocate a Ref in {aval.memory_space!r} on {kernel_type!r}."
      )
    if isinstance(memory_space, tpu_core.AccMemorySpace):
      if kernel_type != tpu_core.CoreType.TC:
        raise ValueError(
            f"Cannot allocate accumulator memory space on {kernel_type!r}."
        )
      return ctx.lowering_context.alloc_accumulator(
          aval.update(memory_space=memory_space)
      )
    if jnp.issubdtype(aval.dtype, pallas_core.semaphore_dtype):
      if memory_space != SEMAPHORE:
        raise ValueError(
            f"Cannot allocate a semaphore in {memory_space!r};"
            " expected SEMAPHORE."
        )
      memref_type = ctx.aval_to_ir_type(aval, memory_space=SEMAPHORE)
      return tpu.sem_alloc(memref_type)
    memref_type = ctx.aval_to_ir_type(
        aval, is_kernel_boundary=True, memory_space=memory_space
    )
    assert isinstance(memref_type, ir.MemRefType)
    res = memref.alloca(memref_type, [], [])
    if pallas_core.poison_buffers_enabled():
      _poison_memref(res, memory_space)
    return res
  elif isinstance(aval, tpu_core.AbstractSemaphore):
    memref_type = ctx.aval_to_ir_type(aval, memory_space=SEMAPHORE)
    return tpu.sem_alloc(memref_type)
  raise NotImplementedError(f"Cannot allocate {type(aval)}.")


@register_lowering_rule(
    primitives.run_scoped_p, kernel_types=[*tpu_core.CoreType]
)
def _run_scoped_lowering_rule(
    ctx: LoweringRuleContext, *consts, jaxpr, collective_axes, **_
):
  if collective_axes:
    raise NotImplementedError("run_scoped lowering does not support collective axes")
  region = tpu.RegionOp(map(ctx.aval_to_ir_type, ctx.avals_out))
  in_avals = [v.aval for v in jaxpr.invars]
  with ctx.lowering_context.grid_name_context():
    jaxpr = pe.convert_constvars_jaxpr(jaxpr)
  info = tpu_info.get_tpu_info()
  if ctx.lowering_context.accumulator_offsets is None:
    ctx.lowering_context.accumulator_offsets = [0] * info.num_mxus
  old_accumulator_offsets = ctx.lowering_context.accumulator_offsets[:]
  with ir.InsertionPoint(region.body):
    args = map(lambda aval: _alloc_value(aval, ctx=ctx), in_avals)
    block_shapes = tuple(
        _maybe_physicalize_block_shape(a, a.shape)
        if isinstance(a, state.AbstractRef)
        and not isinstance(a, pallas_core.AbstractRefUnion)
        else None
        for a in in_avals
    )
    lowering_ctx = ctx.lowering_context.replace(
        block_shapes=(*ctx.block_shapes, *block_shapes)
    )
    out = jaxpr_subcomp(lowering_ctx, jaxpr, *consts, *args)
    tpu.yield_(out)
  ctx.lowering_context.accumulator_offsets = old_accumulator_offsets
  return region.results


@register_lowering_rule(jax_core.empty_ref_p)
def _empty_ref_lowering_rule(ctx: LoweringRuleContext, ty, memory_space, pin):
  del ty, memory_space, pin
  [aval_out] = ctx.avals_out
  return _alloc_value(aval_out, ctx=ctx)


def _device_id_to_logical(
    ctx: LoweringRuleContext, device_id,
    device_id_type: primitives.DeviceIdType,
    device_id_aval: Any,
    dest_mesh: pallas_core.Mesh | None = None,
):
  kernel_type = ctx.lowering_context.kernel_type
  if dest_mesh is None:
    dest_kernel_type = kernel_type
    core_axis_names = ctx.lowering_context.core_axis_names
  else:
    dest_kernel_type = dest_mesh.core_type
    core_axis_names = tuple(dest_mesh.shape.keys())

  spmd_core_axis_names = set(ctx.lowering_context.core_axis_names)
  mpmd_core_axis_names = set(core_axis_names) - spmd_core_axis_names

  def jax_fn(device_id_val):
    if device_id_val is None:
      logical_device_id, core_axis_indices = None, {}
    else:
      logical_device_id, core_axis_indices = primitives.device_id_to_logical(
          ctx.lowering_context.jax_mesh_context,
          device_id_val,
          device_id_type,
          lambda name: lax.axis_index(name),
      )
    # resolve core axis names
    specified_core_axes = set(core_axis_indices.keys())
    missing_mpmd_axes = mpmd_core_axis_names - specified_core_axes
    if dest_kernel_type != kernel_type and missing_mpmd_axes:
      raise ValueError(
          f"When addressing {dest_kernel_type} from {kernel_type} and"
          f" specifying axes={set(core_axis_indices.keys())} the following axes"
          f" are missing from the mesh: {missing_mpmd_axes}. My own grid names"
          f" are {ctx.lowering_context.grid_names}."
      )
    # Resolve the core_indices for every core axis name.
    core_index_map = {
        core_axis_name: core_axis_indices.pop(core_axis_name, None)
        for core_axis_name in core_axis_names
    }
    if core_axis_indices:
      raise ValueError(f"Unrecognized axes in device_id: {core_axis_indices}")

    # We resolve the axis indices in the code below. We already asserted that
    # the required axis names are present in the current kernel type's mesh.
    subcore_index = None
    if dest_kernel_type == tpu_core.CoreType.SC_VECTOR_SUBCORE:
      if (
          not mpmd_core_axis_names
          and dest_kernel_type == kernel_type
          and not specified_core_axes
      ):
        # Short-circuit if targeting the same core type and no core axes were
        # specified in device_id.
        return logical_device_id, None, None
      assert dest_mesh is None or isinstance(
          dest_mesh, sc_core.VectorSubcoreMesh
      ), f"Unrecognized dest_mesh: {type(dest_mesh)} != VectorSubcoreMesh"
      # VectorSubcoreMesh always has two axes for (core, subcore).
      core_axis_name, subcore_axis_name = core_axis_names
      if (core_id := core_index_map[core_axis_name]) is None:
        core_id = lax.axis_index(core_axis_name)
      if (subcore_id := core_index_map[subcore_axis_name]) is None:
        subcore_id = lax.axis_index(subcore_axis_name)
      core_index = core_id
      subcore_index = subcore_id
    elif dest_kernel_type == tpu_core.CoreType.SC_SCALAR_SUBCORE:
      if (
          not mpmd_core_axis_names
          and dest_kernel_type == kernel_type
          and not specified_core_axes
      ):
        # Short-circuit if targeting the same core type and no core axes were
        # specified in device_id.
        return logical_device_id, None, None
      assert dest_mesh is None or isinstance(
          dest_mesh, sc_core.ScalarSubcoreMesh
      ), f"Unrecognized dest_mesh: {type(dest_mesh)} != ScalarSubcoreMesh"
      # ScalarSubcoreMesh always has one axis.
      (axis_name,) = core_axis_names
      if (core_id := core_index_map[axis_name]) is None:
        if kernel_type == tpu_core.CoreType.SC_VECTOR_SUBCORE:
          # TODO(rdyro): Mosaic requires resolving the core axis when the
          # target is the scalar subcore, but the source is not. Remove this
          # branch once fixed. We assert earlier that we have this axis name
          # in our mesh.
          # TODO(rdyro): Consider removing this permissive cross-core
          # unspecified core axis special case.
          core_id = lax.axis_index(axis_name)
      core_index = core_id
    else:
      assert dest_kernel_type == tpu_core.CoreType.TC, (
          f"Unrecognized destination kernel type: {dest_kernel_type} != TC")
      core_indices = [v for v in core_index_map.values() if v is not None]
      if len(core_indices) == 0:
        core_index = None
      elif len(core_indices) == 1:
        (core_index,) = core_indices
      else:
        raise ValueError(
            f"Expected zero or one core index, got {core_index_map=}.")
    return logical_device_id, core_index, subcore_index

  with ctx.lowering_context.grid_name_context():
    return lower_fun(jax_fn, in_avals=(device_id_aval,))(ctx, device_id)


def _resolve_dest_mesh(
    sem_aval: state.AbstractRef | state.TransformedRef | None,
    kernel_type: tpu_core.CoreType,
) -> tuple[pallas_core.Mesh | None, tpu_core.CoreType]:
  if sem_aval is not None and isinstance(
      sem_aval.memory_space, pallas_core.CoreMemorySpace
  ):
    mesh = sem_aval.memory_space.mesh
    return mesh, mesh.core_type
  return None, kernel_type


@register_lowering_rule(
    primitives.semaphore_read_p, kernel_types=[*tpu_core.CoreType]
)
def _semaphore_read_lowering_rule(
    ctx: LoweringRuleContext,
    *args,
    args_tree,
):
  sem_aval, sem_transforms_avals = tree_util.tree_unflatten(args_tree, ctx.avals_in)
  primitives.check_sem_avals(
      sem_aval,
      sem_transforms_avals,
      "read",
      allowed_semaphore_types={
          tpu_core.dma_semaphore,
          pallas_core.semaphore,
          pallas_core.barrier_semaphore,
          pallas_core.SEMAPHORE_INTERPRET_DTYPE,
      },
  )
  kernel_type = ctx.lowering_context.kernel_type
  _, sem_core_type = _resolve_dest_mesh(sem_aval, kernel_type)
  if sem_core_type != kernel_type:
    raise ValueError(
        f"Cannot read semaphore in {sem_aval.memory_space!r} from"
        f" {kernel_type!r}."
    )
  sem, transforms = tree_util.tree_unflatten(args_tree, args)
  sem, _ = _transform_ref(
      sem,
      sem_aval,
      sem_aval.shape,
      transforms,
      kernel_type=kernel_type,
  )
  return tpu.sem_read(sem)


@register_lowering_rule(
    primitives.semaphore_signal_p, kernel_types=[*tpu_core.CoreType]
)
def _semaphore_signal_lowering_rule(
    ctx: LoweringRuleContext,
    *args,
    args_tree,
    device_id_type: primitives.DeviceIdType,
    _unsafe_no_write_effect: bool = False,
):
  del _unsafe_no_write_effect
  sem_aval, _, _, device_id_aval, _ = tree_util.tree_unflatten(args_tree, ctx.avals_in)
  sem, transforms, value, device_id, core_index = tree_util.tree_unflatten(
      args_tree, args
  )
  kernel_type = ctx.lowering_context.kernel_type
  sem, _ = _transform_ref(
      sem, sem_aval, sem_aval.shape, transforms, kernel_type=kernel_type
  )
  dest_mesh, dest_kernel_type = _resolve_dest_mesh(sem_aval, kernel_type)
  subcore_index = None
  if device_id is not None or dest_kernel_type != kernel_type:
    # TODO(rdyro): Unify the `core_index` argument to use core meshes instead.
    device_id, core_id, subcore_index = _device_id_to_logical(
        ctx, device_id, device_id_type, device_id_aval, dest_mesh=dest_mesh
    )
    if core_id is not None:
      if core_index is not None:
        raise ValueError(
            "Cannot specify both `core_index` and the core axis in `device_id`."
        )
      core_index = core_id
  tpu.sem_signal(sem, value, device_id=device_id, core_id=core_index,
                 subcore_id=subcore_index)
  return []


@register_lowering_rule(
    primitives.semaphore_wait_p, kernel_types=[*tpu_core.CoreType]
)
def _semaphore_wait_lowering_rule(
    ctx: LoweringRuleContext,
    *args,
    args_tree,
    decrement: bool,
    _unsafe_no_write_effect: bool = False,
):
  del _unsafe_no_write_effect
  sem_aval, _, _ = tree_util.tree_unflatten(args_tree, ctx.avals_in)
  sem, transforms, value = tree_util.tree_unflatten(args_tree, args)
  if not decrement:
    raise NotImplementedError("Non-decrementing wait is not supported.")
  kernel_type = ctx.lowering_context.kernel_type
  _, sem_core_type = _resolve_dest_mesh(sem_aval, kernel_type)
  if sem_core_type != kernel_type:
    raise ValueError(
        f"Cannot wait on semaphore in {sem_aval.memory_space!r} from"
        f" {kernel_type!r}."
    )
  sem, _ = _transform_ref(
      sem,
      sem_aval,
      sem_aval.shape,
      transforms,
      kernel_type=kernel_type,
  )
  tpu.sem_wait(sem, value)
  return []


@register_lowering_rule(tpu_primitives.dma_start_p)
def _dma_start_lowering_rule(
    ctx: LoweringRuleContext,
    *args,
    tree,
    device_id_type: primitives.DeviceIdType,
    priority: int,
    add: bool,
    _unsafe_no_write_effect: bool = False,
):
  del _unsafe_no_write_effect
  if add:
    raise NotImplementedError("DMA with add=True is not supported.")
  src_ref, dst_ref, sem, src_sem, device_id = _dma_unflatten(tree, args)
  if sem is None:
    raise NotImplementedError(
        "Local DMA semaphore cannot be None on TensorCore.")
  src_ref_aval, dst_ref_aval, sem_aval, src_sem_aval, device_id_aval = (
      _dma_unflatten(tree, ctx.avals_in)
  )
  block_shapes = _dma_unflatten(tree, ctx.block_shapes)
  kernel_type = ctx.lowering_context.kernel_type
  dest_mesh, dest_kernel_type = _resolve_dest_mesh(sem_aval, kernel_type)
  if (device_id is None and dest_kernel_type == kernel_type
      and src_sem is not None):
    raise NotImplementedError(
        "Source semaphore (`src_sem`) on a local copy without device_id is not"
        " implemented on TensorCore."
    )
  core_id = None
  subcore_id = None
  if device_id is not None or dest_kernel_type != kernel_type:
    device_id, core_id, subcore_id = _device_id_to_logical(
        ctx, device_id, device_id_type, device_id_aval, dest_mesh=dest_mesh
    )

  def _dma_start(src_ref, dst_ref, sem, src_sem) -> list[ir.Value]:
    tpu.enqueue_dma(
        source=src_ref,
        target=dst_ref,
        target_semaphore=sem,
        source_semaphore=src_sem,
        device_id=device_id,
        core_id=core_id,
        subcore_id=subcore_id,
        priority=priority,
    )
    return []

  return lower_with_transformed_refs(
      _dma_start,
      [src_ref, dst_ref, sem, src_sem],
      [src_ref_aval, dst_ref_aval, sem_aval, src_sem_aval],
      block_shapes[:4],
      kernel_type=kernel_type,
  )


@register_lowering_rule(tpu_primitives.dma_wait_p)
def _dma_wait_lowering_rule(ctx: LoweringRuleContext, *args, tree,
                            device_id_type: primitives.DeviceIdType,
                            is_wait_send: bool = False,
                            _unsafe_no_write_effect: bool = False):
  del _unsafe_no_write_effect
  src, dst, sem, src_sem, device_id = _dma_unflatten(tree, args)
  src_aval, dst_aval, sem_aval, src_sem_aval, device_id_aval = _dma_unflatten(
      tree, ctx.avals_in
  )
  block_shapes = _dma_unflatten(tree, ctx.block_shapes)

  if is_wait_send:
    # `wait_send` pre-swaps (src, dst, dst_sem, src_sem); undo it so that the
    # operands match the `enqueue_dma` they are awaiting.
    src, dst, src_aval, dst_aval = dst, src, dst_aval, src_aval
    sem, src_sem, sem_aval, src_sem_aval = src_sem, sem, src_sem_aval, sem_aval
    block_shapes = [block_shapes[i] for i in (1, 0, 3, 2, 4)]

  if sem is None:
    raise NotImplementedError("DMA semaphore cannot be None on TensorCore.")
  kernel_type = ctx.lowering_context.kernel_type
  dest_mesh, dest_kernel_type = _resolve_dest_mesh(sem_aval, kernel_type)
  if is_wait_send:
    if device_id is None and dest_kernel_type == kernel_type:
      raise NotImplementedError(
          "`wait_read` on a local copy without device_id is not implemented on"
          " TensorCore."
      )
    if src_sem is None:
      raise NotImplementedError(
          "Source semaphore (`src_sem`) cannot be None on TensorCore for"
          " `wait_read`/`wait_send`."
      )
  core_id = None
  subcore_id = None
  if device_id is not None or dest_kernel_type != kernel_type:
    device_id, core_id, subcore_id = _device_id_to_logical(
        ctx, device_id, device_id_type, device_id_aval, dest_mesh=dest_mesh
    )

  def _dma_wait(src_ref, dst_ref, sem, src_sem) -> list[ir.Value]:
    tpu.wait_dma(
        source=src_ref,
        target=dst_ref,
        source_semaphore=src_sem,
        target_semaphore=sem,
        device_id=device_id,
        core_id=core_id,
        subcore_id=subcore_id,
        wait_target=not is_wait_send,
    )
    return []

  # source_semaphore is on the sending core and unused when wait_target=True.
  return lower_with_transformed_refs(
      _dma_wait,
      [src, dst, sem, src_sem if is_wait_send else None],
      [src_aval, dst_aval, sem_aval, src_sem_aval if is_wait_send else None],
      block_shapes[:4],
      kernel_type=kernel_type,
  )


def lower_with_transformed_refs(
    f,
    args,
    avals,
    block_shapes=None,
    *,
    kernel_type: tpu_core.CoreType = tpu_core.CoreType.TC,
):
  """Lower f with args as potentially nested TransformedRefs."""
  # If block_shapes is not provided, infer them from the avals.
  if block_shapes is None:
    aval_leaves, tree = tpu_primitives._dma_flatten(avals)
    aval_shapes = tree_util.tree_map(lambda x: x.shape, aval_leaves)
    (block_shapes,) = _dma_unflatten(tree, aval_shapes)
  args = list(zip(args, avals, block_shapes))
  return _lower_transformed_refs(f, [], args, kernel_type=kernel_type)


def _lower_transformed_refs(
    f,
    args,
    rest_args,
    *,
    kernel_type: tpu_core.CoreType = tpu_core.CoreType.TC,
):
  """Recursively iterate through TransformedRefs and lower them in the call to f."""
  if rest_args == []:
    return f(*args)
  (ref, ref_ty, ref_block_shape), *rest_refs = rest_args

  if not isinstance(ref, state.TransformedRef):
    return _lower_transformed_refs(
        f, args + [ref], rest_refs, kernel_type=kernel_type
    )
  if not ref.multiref:
    return _lower_single_transformed_ref(
        f,
        ref,
        ref_ty,
        ref_block_shape,
        args,
        rest_refs,
        kernel_type=kernel_type,
    )
  return _lower_multiref_transformed_ref(
      f, ref, ref_ty, ref_block_shape, args, rest_refs, kernel_type=kernel_type
  )

def _lower_single_transformed_ref(
    f,
    ref,
    ref_ty,
    ref_block_shape,
    prev_args,
    rest_args,
    *,
    kernel_type: tpu_core.CoreType = tpu_core.CoreType.TC,
):
  """Let the lowering callback f run the single-ref transforms for `ref`."""
  assert isinstance(ref, state.TransformedRef) and not ref.multiref
  aval = ref_ty.ref
  if isinstance(aval, state.TransformedRef):
    aval = aval.type

  def new_f(*newf_args):
    prev, (x,), rest = split_list(newf_args, [len(prev_args), 1])
    block_shape = (
        None if isinstance(aval, pallas_core.AbstractRefUnion) else aval.shape
    )
    new_x, _ = _transform_ref(
        x, aval, block_shape, ref.transforms, kernel_type=kernel_type
    )
    return f(*prev, new_x, *rest)

  next_args = (ref.ref, ref_ty.ref, ref_block_shape.ref)
  return _lower_transformed_refs(
      new_f, prev_args, [next_args] + rest_args, kernel_type=kernel_type
  )


def _lower_multiref_transformed_ref(
    f,
    ref,
    ref_ty,
    ref_block_shape,
    args,
    rest_refs,
    *,
    kernel_type: tpu_core.CoreType = tpu_core.CoreType.TC,
):
  """Lower f with args as a multiref TransformedRef."""
  assert isinstance(ref, state.TransformedRef) and ref.multiref
  assert isinstance(ref.transforms[0], state_types.MultiRefTransform)
  match ref.transforms[0]:
    case state_types.SelectTransform(idx=idx):
      select_options = list(zip(ref.ref, ref_ty.ref, ref_block_shape.ref))
      return _select_to_ifop(
          f,
          args,
          rest_refs,
          cast(Any, idx),
          select_options,
          kernel_type=kernel_type,
      )
    case _:
      raise ValueError(f"Unsupported transform: {ref.transforms[0]}")


def _select_to_ifop(
    f,
    prev_refs,
    rest_refs,
    idx,
    options,
    *,
    kernel_type: tpu_core.CoreType = tpu_core.CoreType.TC,
):
  # TODO(b/502722198): Use IndexSwitchOp instead of nested IfOp if it's fixed.
  assert len(options) >= 2
  pred = arith.cmpi(arith.CmpIPredicate.eq, idx, ir_constant(0, idx.type))
  if_op = scf.IfOp(pred, [], has_else=True)
  with ir.InsertionPoint(if_op.then_block):
    out = _lower_transformed_refs(
        f, prev_refs, [options[0]] + rest_refs, kernel_type=kernel_type
    )
    scf.yield_(out)
  assert if_op.else_block is not None
  with ir.InsertionPoint(if_op.else_block):
    if len(options) > 2:
      idx = arith.subi(idx, ir_constant(1, idx.type))
      out = _select_to_ifop(
          f, prev_refs, rest_refs, idx, options[1:], kernel_type=kernel_type
      )
    else:
      out = _lower_transformed_refs(
          f, prev_refs, [options[1]] + rest_refs, kernel_type=kernel_type
      )
    scf.yield_(out)
  return if_op.results


@register_lowering_rule(lax.axis_index_p, kernel_types=[*tpu_core.CoreType])
def _axis_index_rule(ctx: LoweringRuleContext, *, axis_name: Hashable):
  grid_names = ctx.lowering_context.grid_names
  if grid_names and axis_name in grid_names:
    # We are querying a named axis corresponding to a grid dimension.
    #
    # NOTE: ``grid_names`` includes vmapped dimensions, but
    # ``user_grid_indices`` indexed by the ``_program_id_lowering_rule``,
    # excludes them. So, we map the full grid position to the logical axis by
    # discounting any preceding vmapped dimensions.
    full_axis = grid_names.index(axis_name)
    axis = full_axis - sum(
        d < full_axis for d in ctx.lowering_context.vmapped_dims
    )
    return _program_id_lowering_rule(ctx, axis=axis)
  # We are querying a named axis corresponding to a mesh dimension.
  device_id = tpu.device_id()
  mesh_context = ctx.lowering_context.jax_mesh_context
  if mesh_context is None:
    raise ValueError("Mesh context is not set.")
  mesh_shape = mesh_context.mesh_shape
  axis_names = mesh_context.axis_names
  axis_index = axis_names.index(axis_name)
  axis_size = ir_constant(mesh_shape[axis_index])
  minor_divisor = ir_constant(math.prod(mesh_shape[axis_index + 1 :]))
  # Unsigned variants are cheaper to evaluate.
  return arith.remui(arith.divui(device_id, minor_divisor), axis_size)


@register_lowering_rule(
    tpu_primitives.get_barrier_semaphore_p, kernel_types=[*tpu_core.CoreType]
)
def _get_barrier_semaphore_rule(ctx: LoweringRuleContext, *, tag: Any = None):
  del tag
  memref_type = ctx.aval_to_ir_type(ctx.avals_out[0])
  return tpu.sem_barrier(memref_type)


@register_lowering_rule(primitives.delay_p, kernel_types=[*tpu_core.CoreType])
def _delay_rule(ctx: LoweringRuleContext, nanos: ir.Value):
  tpu.delay(nanos)
  return []


@register_lowering_rule(
    tpu_primitives.request_p_state_p, kernel_types=[*tpu_core.CoreType]
)
def _request_p_state_rule(ctx: LoweringRuleContext, *, p_state: int):
  del ctx
  if tpu_info.get_tpu_info().generation < 7:
    raise NotImplementedError("request_p_state is only supported on TPU7x+")
  # TODO(b/581748519): Remove once the minimum jaxlib version includes
  # tpu.request_p_state.
  if not hasattr(tpu, "RequestPStateOp"):
    raise NotImplementedError(
        "request_p_state requires a jaxlib with tpu.request_p_state"
    )
  tpu.request_p_state(p_state)  # pyrefly: ignore[missing-attribute]
  return []


def _aval_to_log_format_spec(aval):
  if jnp.issubdtype(aval.dtype, jnp.floating):
    return "f"
  if jnp.issubdtype(aval.dtype, jnp.unsignedinteger):
    return "u"
  assert jnp.issubdtype(aval.dtype, jnp.signedinteger)
  return "s"


@register_lowering_rule(debugging.debug_print_p)
def _debug_print_rule(
    ctx: LoweringRuleContext,
    *dyn_args,
    fmt: str,
    ordered,
    partitioned,
    in_tree,
    static_args,
    np_printoptions,
    has_placeholders,
    logging_record,
):
  del partitioned, np_printoptions
  if ordered:
    raise NotImplementedError("Ordered debug_print is not supported on Pallas.")
  args, kwargs = debugging.merge_callback_args(in_tree, dyn_args, static_args)
  if kwargs:
    raise ValueError(
        "Only positional arguments are supported by debug_print on Pallas."
    )

  # TODO(slebedev): We can also support printing a single ref.
  is_scalar_inputs = [not aval.shape for aval in ctx.avals_in]
  is_all_scalars = all(is_scalar_inputs)
  is_single_vector = (
      len(is_scalar_inputs) == 1
      and not is_scalar_inputs[0]
      and isinstance(ctx.avals_in[0], jax_core.ShapedArray)
  )
  if not (is_all_scalars or is_single_vector):
    raise ValueError(
        "All inputs to debug_print must be all scalars or a single vector, but"
        f" got {ctx.avals_in}"
    )

  # Scalar case.
  if is_all_scalars:
    if has_placeholders:
      primitives.check_debug_print_format(fmt, *args)
      if not all(
          (isinstance(arg.type, ir.IntegerType) and arg.type.width == 32)
          or isinstance(arg.type, ir.F32Type)
          for arg in args
      ):
        raise TypeError(
            "All arguments must be 32-bit integers or floats when using"
            " placeholders (`{...}`). If you need to print values of"
            " other types, remove placeholders from the format string."
        )

      # TPU expects $0, $1 etc as placeholders. Infer the format spec
      # from the aval dtype.
      fmt = "".join(
          f"{text}${_aval_to_log_format_spec(ctx.avals_in[idx])}{idx}"
          if field is not None else text
          for idx, (text, field, _, _) in enumerate(
              string.Formatter().parse(fmt)
          )
      )

    tpu.log(args, fmt, formatted=has_placeholders)
    return ()

  # Vector case.
  # Copy the array to vmem for logging.
  # Note that the shape of the array must be explicitly provided here. This is
  # because the underlying implementation aligns shapes to tile boundaries,
  # potentially altering the original shape and making it unrecoverable.
  if len(ctx.avals_in) != 1:
    raise ValueError(
        "Only one vector input to debug_print is supported."
    )
  (aval,) = ctx.avals_in
  (arg,) = args

  if not has_placeholders or not fmt.endswith("{}"):
    raise ValueError("For vector input, the format string must end with {}.")

  fmt = fmt[:-2]

  region = tpu.RegionOp(())
  with ir.InsertionPoint(region.body):
    element_type = _dtype_to_ir_type(aval.dtype)
    ref_type = ir.MemRefType.get(
        aval.shape,
        element_type,
        memory_space=ir.Attribute.parse("#tpu.memory_space<vmem>"),
    )
    ref = memref.alloca(ref_type, [], [])

    index_type = ir.IndexType.get()
    zero = arith.constant(index_type, 0)
    indices = [zero] * len(aval.shape)
    vector.store(arg, ref, indices)
    tpu.log_buffer(ref, aval.shape, fmt)
    tpu.yield_([])
  return ()


@register_lowering_rule(tpu_primitives.prng_seed_p)
def _prng_seed_lowering_rule(ctx: LoweringRuleContext, *seeds):
  del ctx
  # In the KeyScalarBundle case we unpack the bundle and set the seed with
  # the list of scalars.
  if len(seeds) == 1 and isinstance(seeds[0], KeyScalarBundle):
    tpu.prng_set_seed_32(seeds[0].scalars)
    return []
  # For integer seeds, we can set the seed directly as PRNGSeed32Op natively
  # takes in a list of integers as input.
  all_integers = all(isinstance(seed.type, ir.IntegerType) for seed in seeds)
  if not all_integers:
    seed_types = [seed.type for seed in seeds]
    raise ValueError(f"All seed data must be scalar integers. Got {seed_types}")
  tpu.prng_set_seed_32(seeds)
  return []


@register_lowering_rule(tpu_primitives.prng_random_bits_p)
def _prng_random_bits_lowering_rule(ctx: LoweringRuleContext, *, shape):
  if len(shape) <= 1:
    # TODO(b/342054464): Support implicit dims for PRNGRandomBitsOp.
    raise NotImplementedError("random_bits only supports rank>=2 outputs.")
  out_aval = ctx.avals_out[0]
  out_type = ctx.aval_to_ir_type(out_aval)
  return tpu.prng_random_bits(out_type)


@register_lowering_rule(prng.random_seed_p)
def random_seed_lowering(ctx: LoweringRuleContext, seeds, *, impl):
  seed_lowering = lower_fun(impl.seed)
  return seed_lowering(ctx, seeds)


@register_lowering_rule(prng.random_bits_p)
def random_bits_lowering(ctx: LoweringRuleContext, keys, *, bit_width, shape,
                         num_streams, out_sharding, order=None):
  del out_sharding
  if order is not None:
    raise NotImplementedError(
        "random_bits with order= is not supported in Pallas.")
  assert bit_width == 32, "Only 32-bit PRNG supported."
  aval, = ctx.avals_in
  assert isinstance(aval.dtype, prng.KeyTy)
  impl = aval.dtype._impl
  if pl_random.is_pallas_impl(impl):
    if num_streams != 1:
      raise NotImplementedError("Pallas PRNG only supports num_streams=1.")
    def _proxy_fn(key, bit_width, shape):
      return (impl.random_bits(key, bit_width, shape),)
  else:
    def _proxy_fn(key, bit_width, shape):
      key = jax_random.key_data(key).astype(jnp.uint32)
      return prng._call_impl_random_bits(impl, key, bit_width, shape, num_streams)
  bits_lowering = lower_fun(_proxy_fn)
  return bits_lowering(ctx, keys, bit_width=bit_width, shape=shape)


@register_lowering_rule(prng.random_fold_in_p)
def random_fold_in_lowering(ctx: LoweringRuleContext, keys, msgs):
  keys_aval, msgs_aval = ctx.avals_in
  assert isinstance(keys_aval.dtype, prng.KeyTy)
  impl = keys_aval.dtype._impl
  fold_in_lowering = lower_fun(impl.fold_in)
  if pl_random.is_pallas_impl(impl):
    return fold_in_lowering(ctx, keys, msgs)
  else:
    ctx = dataclasses.replace(ctx,
                        avals_in=[_physical_aval(keys_aval), msgs_aval],
                        avals_out=map(_physical_aval, ctx.avals_out))
    return fold_in_lowering(ctx, keys, msgs)


@register_lowering_rule(prng.random_unwrap_p)
def random_unwrap_lowering(ctx: LoweringRuleContext, key):
  keys_aval = ctx.avals_in[0]
  assert isinstance(keys_aval.dtype, prng.KeyTy)
  impl = keys_aval.dtype._impl
  if not pl_random.is_pallas_impl(impl):
    return key
  raise ValueError(
      "key_data not support for Pallas PRNG keys. Use"
      " split_pallas_seed instead."
  )


@register_lowering_rule(prng.random_wrap_p)
def random_wrap_lowering(ctx: LoweringRuleContext, key_data, *, impl):
  del ctx
  if not pl_random.is_pallas_impl(impl):
    return key_data
  raise ValueError(
      "wrap_key_data not support for Pallas PRNG keys. Use"
      " wrap_pallas_seed instead."
  )


@register_lowering_rule(tpu_primitives.split_key_p)
def _split_key_lowering_rule(
    ctx: LoweringRuleContext, key_data: KeyScalarBundle
):
  return key_data.scalars


@register_lowering_rule(tpu_primitives.join_key_p)
def _join_key_lowering_rule(ctx: LoweringRuleContext, *scalars, impl):
  if not pl_random.is_pallas_impl(impl):
    return ValueError(f"Can only join Pallas keys. Got impl={impl}")
  return KeyScalarBundle(scalars=scalars, key_shape=tuple(impl.key_shape))


@register_lowering_rule(checkify.check_p, kernel_types=[*tpu_core.CoreType])
def _check_lowering_rule(
    ctx: LoweringRuleContext, *err_args, err_tree, debug
):
  del ctx  # Unused.

  if not debug:
    raise NotImplementedError(
        "Non-debug checks are not supported by the Mosaic backend."
        " Functionalize them via `jax.experimental.checkify`."
    )
  if not pallas_core.debug_checks_enabled():
    return []

  error = tree_util.tree_unflatten(err_tree, err_args)
  [pred] = error._pred.values()
  [exception_tree] = error._metadata.values()
  [payload] = error._payload.values()
  exception = tree_util.tree_unflatten(exception_tree, payload)
  assert isinstance(exception, checkify.FailedCheckError)
  assert isinstance(exception, checkify.FailedCheckError)

  # check_p has an inverted predicate compared to assert, so we need to compute
  # ``not pred`` here.
  minus_one = ir_constant(-1, _dtype_to_ir_type(jnp.bool))
  not_pred = arith.xori(pred, minus_one)
  cf.assert_(not_pred, exception.fmt_string)
  return []


@register_lowering_rule(threefry2x32.threefry2x32_p)
def _threefry2x32_lowering(ctx: LoweringRuleContext, k1, k2, m1, m2):
  def _lower_fun(k1, k2, m1, m2):
    with api.named_scope("threefry2x32"):
      res = threefry2x32._threefry2x32_lowering(k1, k2, m1, m2, use_rolled_loops=False)
    return res

  threefry_lowering = lower_fun(_lower_fun)
  return threefry_lowering(ctx, k1, k2, m1, m2)


@register_lowering_rule(prng.iota_2x32_shape_p)
def _iota_2x32_shape_lowering(
    ctx: LoweringRuleContext, *, shape, out_sharding
):
  del out_sharding
  total_elements = math.prod(shape)
  if total_elements > np.iinfo(jnp.int32).max:
    raise NotImplementedError(f"Iota with >{np.iinfo(jnp.int32).max} items.")

  def _lower_fun(shape):
    iota_data = jnp.zeros(shape, dtype=jnp.int32)
    multiplier = 1
    for dim in range(len(shape)-1, -1, -1):
      counts_lo = lax.broadcasted_iota(
          dtype=jnp.int32, shape=shape, dimension=dim
      )
      iota_data += counts_lo * multiplier
      multiplier *= shape[dim]
    counts_hi = jnp.zeros(shape, dtype=jnp.int32)
    return counts_hi, iota_data

  iota_lowering = lower_fun(_lower_fun)
  return iota_lowering(ctx, shape=shape)


@register_lowering_rule(lax.pad_p)
def _pad_lowering_rule(ctx: LoweringRuleContext, *args, **kwargs):
  operand, padding_value = args
  padding_config = kwargs["padding_config"]

  out_type = ctx.aval_to_ir_type(ctx.avals_in[0])
  if not isinstance(out_type, ir.VectorType):
    raise NotImplementedError("Only vector types are supported.")

  for axis, (low, high, interior) in enumerate(padding_config):
    if low == 0 and high == 0 and interior == 0:
      continue

    def _pad(val, axis=axis):
      assert isinstance(operand.type, ir.VectorType)
      shape = list(operand.type.shape)
      shape[axis] = val
      pad_vec_type = ir.VectorType.get(
          ctx.lowering_context.dynamic_shape_replacement_fn(tuple(shape)),
          operand.type.element_type,
      )

      if isinstance(padding_value, ir.Value):
        pad = vector.broadcast(pad_vec_type, padding_value)
      else:
        elem_type = operand.type.element_type
        scalar_attr = (
            ir.IntegerAttr.get(elem_type, int(padding_value))
            if isinstance(elem_type, ir.IntegerType)
            else ir.FloatAttr.get(elem_type, padding_value))
        pad = arith.constant(
            pad_vec_type,
            ir.DenseElementsAttr.get_splat(pad_vec_type, scalar_attr),
        )
      return pad

    if low > 0:
      operand = tpu.concatenate([_pad(low), operand], dimension=axis)

    if high > 0:
      operand = tpu.concatenate([operand, _pad(high)], dimension=axis)

    if low < 0 or high < 0:
      assert isinstance(operand.type, ir.VectorType)
      shape = list(operand.type.shape)
      starts = [0] * len(shape)
      strides = [1] * len(shape)
      starts[axis] = max(0, -low)
      shape[axis] += min(0, low) + min(0, high)
      sliced_type = ir.VectorType.get(
          ctx.lowering_context.dynamic_shape_replacement_fn(tuple(shape)),
          operand.type.element_type,
      )
      operand = vector.extract_strided_slice(
          sliced_type, operand, starts, shape, strides
      )

    if interior > 0:
      raise NotImplementedError("Not implemented: interior padding")

  return operand


@register_lowering_rule(control_flow.platform_index_p)
def _platform_index_lowering(
    ctx: mlir.LoweringRuleContext,
    *,
    platforms: BranchesPlatforms,
):
  for i, ps in enumerate(platforms):
    # note - slightly odd structure here, as platforms is a seq[seq[str]]
    if ps is None or "mosaic" in ps:
      return ir_constant(i)

  raise NotImplementedError(
      "No mosaic or default platform indexing rule found."
  )


@register_lowering_rule(shape_poly.dim_as_value_p)
def _dim_as_value_lowering(ctx: LoweringRuleContext, *, dim):
  placeholder = ctx.lowering_context.dynamic_shape_replacement_fn((dim,))[0]
  return ir_constant(placeholder, mlir_type=_dtype_to_ir_type(jnp.int32))


@register_lowering_rule(
    tpu_primitives.touch_p, kernel_types=[*tpu_core.CoreType]
)
def _touch_lowering_rule(ctx: LoweringRuleContext, x: Array):
  del ctx, x
  return []


@register_lowering_rule(
    tpu_primitives.trace_value_p, kernel_types=[*tpu_core.CoreType]
)
def _trace_value_lowering_rule(ctx: LoweringRuleContext, value, *, label: str):
  """Lower trace_value to tpu.trace_value."""
  del ctx
  tpu.trace_value(value, label)
  return []


@register_lowering_rule(tpu_primitives.matmul_push_rhs_p)
def _matmul_push_rhs_lowering_rule(
    ctx: LoweringRuleContext,
    rhs: ir.Value,
    *,
    staging_register: int,
    mxu_index: int,
    transpose: bool = False,
):
  del ctx
  tpu.matmul_push_rhs(
      rhs, mxu_index, staging_register=staging_register, transpose=transpose
  )
  return []


@functools.partial(tree_util._register_static, registry=ft.tracing_registry)
@dataclasses.dataclass(frozen=True)
class AccRef:
  # The base address of an accumulator reference is an offset in units of
  # vregs from the start of the MXU's accumulator memory space.
  base_address: int
  shape: tuple[int, ...]
  dtype: jnp.dtype
  mxu_id: int

  def __post_init__(self):
    tpu_core.check_accumulator_ref(self.shape, self.dtype, self.mxu_id)


@register_lowering_rule(tpu_primitives.matmul_acc_lhs_p)
def _matmul_acc_lhs_lowering_rule(
    ctx: LoweringRuleContext,
    acc: AccRef,
    lhs: ir.Value,
    *flat_acc_transforms,
    load_staged_rhs: int | None,
    acc_transforms_tree,
):
  del ctx
  acc_transforms = tree_util.tree_unflatten(acc_transforms_tree, flat_acc_transforms)
  if acc_transforms:
    raise NotImplementedError("Transforms not supported for matmul_acc_lhs.")
  staged_rhs_kwarg: dict[str, Any] = {}
  if load_staged_rhs is not None:
    staged_rhs_kwarg = {"load_staged_rhs": load_staged_rhs}
  tpu.matmul_acc_lhs(acc.base_address, lhs, acc.mxu_id, **staged_rhs_kwarg)
  return []


@register_lowering_rule(tpu_primitives.matmul_pop_p)
def _matmul_pop_lowering_rule(
    ctx: LoweringRuleContext,
    acc: AccRef,
    *flat_acc_transforms,
    acc_transforms_tree,
):
  acc_transforms = tree_util.tree_unflatten(acc_transforms_tree, flat_acc_transforms)
  if acc_transforms:
    raise NotImplementedError("Transforms not supported for matmul_pop.")
  return tpu.matmul_pop(
      ir.VectorType.get(
          ctx.lowering_context.dynamic_shape_replacement_fn(acc.shape),
          _dtype_to_ir_type(acc.dtype)),
      acc.base_address,
      acc.mxu_id,
  )


@register_lowering_rule(tpu_primitives.matmul_lhs_fifo_p)
def _matmul_lhs_fifo_lowering_rule(
    ctx: LoweringRuleContext,
    lhs: ir.Value,
    *,
    mxu_index: int,
    load_staged_rhs: int | None,
):
  del ctx
  tpu.matmul_lhs_fifo(lhs, mxu_index, load_staged_rhs=load_staged_rhs)
  return []


@register_lowering_rule(tpu_primitives.matmul_pop_fifo_p)
def _matmul_pop_fifo_lowering_rule(
    ctx: LoweringRuleContext,
    *,
    mxu_index: int,
    shape: tuple[int, int],
    dtype: DTypeLike,
):
  return tpu.matmul_pop_fifo(
      ir.VectorType.get(
          ctx.lowering_context.dynamic_shape_replacement_fn(shape),
          _dtype_to_ir_type(dtype),
      ),
      mxu_index,
  )
