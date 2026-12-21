# Copyright 2025 The JAX Authors.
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
"""Pallas primitives for SparseCore."""

from collections.abc import Callable, Sequence
import enum
import functools
import inspect
from typing import Any, overload

import jax
from jax import api_util
from jax import lax
from jax._src import core as jax_core
from jax._src import deprecations
from jax._src import dtypes
from jax._src import effects
from jax._src import flattree as ft
from jax._src.api_util import check_no_transformed_refs_args
from jax._src.interpreters import partial_eval as pe
from jax._src.lib.mlir import ir
from jax._src.lib.mlir.dialects import arith
from jax._src.lib.mlir.dialects import scf
from jax._src.lib.mlir.dialects import vector
from jax._src.pallas import core as pallas_core
from jax._src.pallas import primitives as pallas_primitives
from jax._src.pallas.mosaic import core as tpu_core
from jax._src.pallas.mosaic import lowering as tc_lowering
from jax._src.pallas.mosaic import primitives as tpu_primitives
from jax._src.pallas.mosaic import sc_core
from jax._src.pallas.mosaic import sc_lowering
from jax._src.pallas.mosaic import tpu_info
from jax._src.state import indexing
from jax._src.state import primitives as state_primitives
from jax._src.state import types as state_types
from jax.experimental.mosaic.dialects import tpu
import jax.numpy as jnp


_ensure_ir_value = tc_lowering._ensure_mlir_value

TransformedRef = state_types.TransformedRef
Ref = state_types.AbstractRef | TransformedRef


load_p = jax_core.Primitive("load")
load_p.is_effectful = lambda params: True


@load_p.def_effectful_abstract_eval
def _load_abstract_eval(ref, *args, has_mask, tree):
  flat_transforms = args[:-1] if has_mask else args
  tref = state_types.TransformedRef(
      ref, jax.tree.unflatten(tree, flat_transforms))
  if has_mask:
    mask = args[-1]
    if mask.dtype != jnp.bool:
      raise TypeError(f"Mask must be a boolean array, got {mask.dtype}")
    if mask.shape != tref.shape:
      raise ValueError(f"Mask must have shape {tref.shape}, got {mask.shape}")
  return (
      jax_core.ShapedArray(tref.shape, ref.dtype), {state_types.ReadEffect(0)})


@sc_lowering.register_lowering_rule(load_p)
def _load_lowering_rule(
    ctx: sc_lowering.LoweringRuleContext, ref, *args, has_mask, tree
):
  if has_mask:
    *flat_transforms, mask = args
  else:
    flat_transforms, mask = list(args), None
  return sc_lowering._load_lowering_rule(
      ctx, ref, mask, *flat_transforms, tree=tree, expand=True
  )


def load_expanded(ref: Ref, *, mask: jax.Array) -> jax.Array:
  """Performs and expanded masked load from a ref.

  Elements from ``ref`` are placed into positions where ``mask`` is ``True``.
  The elements are taken from ``ref`` sequentially, meaning that the i-th
  ``True`` value in ``mask`` corresponds to accessing ``ref[i]``. The result is
  expanded into the shape of the ``mask``.

  For example, if the mask is ``[True, False, True, True]``, the result is
  ```[ref[0], <?>,  ref[2], ref[3]]``, where ``<?>`` is an undefined value.

  Args:
    ref: The ref to load from.
    mask: A boolean mask specifying which elements to load into.

  Returns:
    The loaded array, with the same shape as the mask. No assumptions can be
    made about the elements at the indices where the mask is ``False``.
  """
  if not isinstance(ref, Ref):
    raise TypeError(f"ref must be an AbstractRef or TransformedRef, got {ref}")
  if not isinstance(ref, TransformedRef):
    ref = ref.at[...]  # pyrefly: ignore[bad-index]
  assert isinstance(ref, TransformedRef)
  flat_transforms, tree = jax.tree.flatten(ref.transforms)
  return load_p.bind(ref.ref, *flat_transforms, mask, has_mask=True, tree=tree)


swap_p = jax_core.Primitive("swap")
swap_p.is_effectful = lambda params: True


@swap_p.def_effectful_abstract_eval
def _swap_abstract_eval(ref, x, *args, has_mask, tree, add, compress):
  del compress  # Only used during lowering.
  flat_transforms = args[:-1] if has_mask else args
  tref = state_types.TransformedRef(
      ref, jax.tree.unflatten(tree, flat_transforms))
  if has_mask:
    mask = args[-1]
    if mask.dtype != jnp.bool:
      raise TypeError(f"Mask must be a boolean array, got {mask.dtype}")
    if mask.shape != tref.shape:
      raise ValueError(f"Mask must have shape {tref.shape}, got {mask.shape}")
  if ref.dtype != x.dtype:
    raise TypeError(
        f"Ref and value must have the same dtype, got {ref.dtype} and {x.dtype}"
    )
  if tref.shape != x.shape:
    raise ValueError(f"Value must have shape {tref.shape}, got {x.shape}")
  effects: set[jax_core.Effect] = {state_types.WriteEffect(0)}
  if add:
    effects.add(state_types.ReadEffect(0))
  return x, effects


@sc_lowering.register_lowering_rule(swap_p)
def _swap_lowering_rule(
    ctx: sc_lowering.LoweringRuleContext,
    ref,
    x,
    *args,
    has_mask,
    tree,
    add,
    compress,
):
  if has_mask:
    *flat_transforms, mask = args
  else:
    flat_transforms, mask = list(args), None
  return sc_lowering._store_lowering_rule(
      ctx,
      ref,
      x,
      mask,
      *flat_transforms,
      tree=tree,
      add=add,
      compress=compress,
  )


def store_compressed(ref: Ref, x: jax.Array, *, mask: jax.Array) -> None:
  """Performs a compressed masked store to a ref.

  Elements from ``x`` where ``mask`` is ``True`` are placed into ``ref``.
  The elements are written to ``ref`` sequentially, meaning the i-th ``True``
  value in ``mask`` corresponds to writing to ``ref[i]``.

  For example, if the mask is ``[True, False, True, True]``, the elements
  ``x[0]``, ``x[2]``, and ``x[3]`` are written to ``ref[0]``, ``ref[1]``, and
  ``ref[2]`` respectively.

  Args:
    ref: The ref to store into.
    x: The array to store. Must have the same shape as ``ref``.
    mask: A boolean mask specifying which elements from ``x`` to store.
  """
  if not isinstance(ref, Ref):
    raise TypeError(f"ref must be an AbstractRef or TransformedRef, got {ref}")
  if not isinstance(ref, TransformedRef):
    ref = ref.at[...]  # pyrefly: ignore[bad-index]
  assert isinstance(ref, TransformedRef)
  flat_transforms, tree = jax.tree.flatten(ref.transforms)
  _ = swap_p.bind(
      ref.ref,
      x,
      *flat_transforms,
      mask,
      has_mask=True,
      tree=tree,
      add=False,
      compress=True,
  )
  return None


def addupdate(ref: Ref, x: jax.Array) -> None:
  """Performs an atomic add to a ref.

  Args:
    ref: The ref to store into.
    x: The array to store. Must have the same shape as ``ref``.
  """
  if not isinstance(ref, Ref):
    raise TypeError(f"ref must be an AbstractRef or TransformedRef, got {ref}")
  if not isinstance(ref, TransformedRef):
    ref = ref.at[...]  # pyrefly: ignore[bad-index]
  assert isinstance(ref, TransformedRef)
  flat_transforms, tree = jax.tree.flatten(ref.transforms)
  _ = swap_p.bind(
      ref.ref,
      x,
      *flat_transforms,
      has_mask=False,
      tree=tree,
      add=True,
      compress=False,
  )
  return None


def addupdate_compressed(ref: Ref, x: jax.Array, *, mask: jax.Array) -> None:
  """Performs a masked atomic add to a ref.

  See ``store_compressed`` for details on how the mask is used.
  """
  if not isinstance(ref, Ref):
    raise TypeError(f"ref must be an AbstractRef or TransformedRef, got {ref}")
  if not isinstance(ref, TransformedRef):
    ref = ref.at[...]  # pyrefly: ignore[bad-index]
  assert isinstance(ref, TransformedRef)
  flat_transforms, tree = jax.tree.flatten(ref.transforms)
  _ = swap_p.bind(
      ref.ref,
      x,
      *flat_transforms,
      mask,
      has_mask=True,
      tree=tree,
      add=True,
      compress=True,
  )
  return None


def _indexed_shape(ref: Ref, indices: Sequence[jax.Array]) -> tuple[int, ...]:
  if len(indices) != ref.ndim:
    raise ValueError(f"The number of indices does not match {ref.ndim=}")
  prev_idx: jax.Array | None = None
  for idx in indices:
    if idx.ndim != 1:
      raise ValueError(
          f"Indices must be a 1-D array, got an index with shape {idx.shape}"
      )
    if prev_idx is not None and idx.size != prev_idx.size:
      raise ValueError(
          f"Indices must have the same size, got {prev_idx.size} and {idx.size}"
      )
    prev_idx = idx
  assert prev_idx is not None
  return (prev_idx.size,)


gather_p = jax_core.Primitive("gather")
gather_p.is_effectful = lambda params: True


@gather_p.def_effectful_abstract_eval
def _gather_abstract_eval(*flat_args, tree):
  ref, transforms, indices, mask = tree.unflatten(flat_args)
  if transforms:
    ref = state_types.TransformedRef(ref, transforms)
  if ref.dtype not in (jnp.int32, jnp.float32):
    raise TypeError(f"ref.dtype={ref.dtype} must be int32 or float32")
  out_aval = jax_core.ShapedArray(_indexed_shape(ref, indices), ref.dtype)
  sc_lowering._check_aval_is_supported("Gather", out_aval)
  if mask is not None:
    if mask.shape != out_aval.shape:
      raise ValueError(
          f"{mask.shape=} does not match the expected shape {out_aval.shape}"
      )
    if mask.dtype != jnp.bool:
      raise TypeError(f"Mask must be a boolean array, got {mask.dtype}")
  return out_aval, {state_types.ReadEffect(0)}


@sc_lowering.register_lowering_rule(gather_p)
def _gather_lowering_rule(
    ctx: sc_lowering.LoweringRuleContext, *flat_args, tree
):
  ref, transforms, indices, mask = tree.unflatten(flat_args)
  ref_aval, *_ = tree.unflatten(ctx.avals_in)
  tref_aval = state_types.transform_type(transforms, ref_aval)
  assert isinstance(tref_aval, state_types.AbstractRef)
  memory_space = tpu_core.memory_space_to_tpu_memory_space(
      tref_aval.memory_space, ctx.lowering_context.kernel_type
  )
  if memory_space is not tpu_core.MemorySpace.VMEM:
    raise ValueError(
        f"Gather only supports loading from VMEM, got {memory_space}"
    )
  if transforms:
    ref_block_shape, *_ = ctx.block_shapes
    ref, _ = tc_lowering._transform_ref(
        ref,
        ref_aval,
        ref_block_shape,
        transforms,
        kernel_type=ctx.lowering_context.kernel_type,
    )
  [out_aval] = ctx.avals_out
  vec_type = ir.VectorType.get(
      out_aval.shape, sc_lowering._dtype_to_ir_type(tref_aval.dtype)
  )
  return tpu.vector_load_idx(vec_type, ref, indices, mask=mask)


def load_gather(
    ref: Ref, indices: Sequence[jax.Array], *, mask: jax.Array | None = None
) -> jax.Array:
  """Gathers an array from a ref.

  Args:
    ref: The ref in ``VMEM`` to gather from.
    indices: A sequence of 1D arrays, one for each dimension of ``ref``. Each
      array specifies an index for that dimension. All arrays must have the same
      size.
    mask: An optional boolean array, which specifies which elements to load. If
      ``None``, all elements are loaded.

  Returns:
    The gathered array.
  """
  ref, transforms = state_primitives.get_ref_and_transforms(
      ref, None, "load_gather"
  )
  flat_args, tree = jax.tree.flatten((ref, transforms, indices, mask))
  return gather_p.bind(*flat_args, tree=tree)


scatter_p = jax_core.Primitive("scatter")
scatter_p.is_effectful = lambda params: True
scatter_p.multiple_results = True


def _validate_scatter_args(
    ref, transforms, indices, x, mask
) -> jax_core.ShapedArray:
  if transforms:
    ref = state_types.TransformedRef(ref, transforms)
  if ref.dtype not in (jnp.int32, jnp.float32):
    raise TypeError(f"ref.dtype={ref.dtype} must be int32 or float32")
  expected_shape = _indexed_shape(ref, indices)
  for idx in indices:
    if idx.dtype not in (jnp.int32, jnp.uint32):
      raise TypeError(
          f"Indices must be int32 or uint32 arrays, got {idx.dtype}"
      )
  if x.shape != expected_shape:
    raise ValueError(
        f"{x.shape=} does not match expected shape {expected_shape}"
    )
  if x.dtype != ref.dtype:
    raise TypeError(f"val.dtype={x.dtype} != ref.dtype={ref.dtype}")
  if mask is not None:
    if mask.shape != expected_shape:
      raise ValueError(
          f"{mask.shape=} does not match expected shape {expected_shape}"
      )
    if mask.dtype != jnp.bool:
      raise TypeError(f"Mask must be a boolean array, got {mask.dtype}")
  return jax_core.ShapedArray(expected_shape, ref.dtype)


@scatter_p.def_effectful_abstract_eval
def _scatter_abstract_eval(*flat_args, tree, add):
  _validate_scatter_args(*jax.tree.unflatten(tree, flat_args))
  effects: set[jax_core.Effect] = {state_types.WriteEffect(0)}
  if add:
    effects.add(state_types.ReadEffect(0))
  return (), effects


def _prepare_scatter_lowering(
    ctx: sc_lowering.LoweringRuleContext,
    flat_args,
    tree,
    op_name: str,
):
  ref, transforms, indices, x, mask = jax.tree.unflatten(tree, flat_args)
  ref_aval, *_ = tree.unflatten(ctx.avals_in)
  tref_aval = state_types.transform_type(transforms, ref_aval)
  assert isinstance(tref_aval, state_types.AbstractRef)
  memory_space = tpu_core.memory_space_to_tpu_memory_space(
      tref_aval.memory_space, ctx.lowering_context.kernel_type
  )
  if memory_space is not tpu_core.MemorySpace.VMEM:
    raise ValueError(
        f"{op_name} only supports VMEM refs, got {memory_space}"
    )
  if transforms:
    ref_block_shape, *_ = ctx.block_shapes
    ref, _ = tc_lowering._transform_ref(
        ref,
        ref_aval,
        ref_block_shape,
        transforms,
        kernel_type=ctx.lowering_context.kernel_type,
    )
  return ref, indices, x, mask


@sc_lowering.register_lowering_rule(scatter_p)
def _scatter_lowering_rule(
    ctx: sc_lowering.LoweringRuleContext, *flat_args, tree, add
):
  ref, indices, x, mask = _prepare_scatter_lowering(
      ctx, flat_args, tree, "Scatter"
  )
  tpu.vector_store_idx(x, ref, indices, mask=mask, add=add)
  return ()


def store_scatter(
    ref: Ref,
    indices: Sequence[jax.Array],
    x: jax.Array,
    *,
    mask: jax.Array | None = None,
) -> None:
  """Scatters an array to a ref.

  Args:
    ref: The ref in ``VMEM`` to scatter to.
    indices: A sequence of 1D arrays, one for each dimension of ``ref``. Each
      array specifies an index for that dimension. All arrays must have the same
      size.
    x: The array to store.
    mask: An optional boolean array, which specifies which elements to store. If
      ``None``, all elements are stored.
  """
  if not indices:
    raise ValueError("Indices must not be empty")
  ref, transforms = state_primitives.get_ref_and_transforms(
      ref, None, "store_scatter"
  )
  flat_args, tree = jax.tree.flatten((ref, transforms, indices, x, mask))
  _ = scatter_p.bind(*flat_args, tree=tree, add=False)
  return None


def addupdate_scatter(
    ref: Ref,
    indices: Sequence[jax.Array],
    x: jax.Array,
    *,
    mask: jax.Array | None = None,
) -> None:
  """Scatters an array to a ref, atomically adding to existing values.

  Args:
    ref: The ref in ``VMEM`` to scatter to.
    indices: A sequence of 1D arrays, one for each dimension of ``ref``. Each
      array specifies an index for that dimension. All arrays must have the same
      size.
    x: The array to add.
    mask: An optional boolean array, which specifies which elements to add. If
      ``None``, all elements are added.
  """
  if not indices:
    raise ValueError("Indices must not be empty")
  ref, transforms = state_primitives.get_ref_and_transforms(
      ref, None, "addupdate_scatter"
  )
  flat_args, tree = jax.tree.flatten((ref, transforms, indices, x, mask))
  _ = scatter_p.bind(*flat_args, tree=tree, add=True)


fetch_and_add_scatter_p = jax_core.Primitive("fetch_and_add_scatter")
fetch_and_add_scatter_p.is_effectful = lambda params: True


@fetch_and_add_scatter_p.def_effectful_abstract_eval
def _fetch_and_add_scatter_abstract_eval(*flat_args, tree):
  out_aval = _validate_scatter_args(*jax.tree.unflatten(tree, flat_args))
  return out_aval, {state_types.ReadEffect(0), state_types.WriteEffect(0)}


@sc_lowering.register_lowering_rule(fetch_and_add_scatter_p)
def _fetch_and_add_scatter_lowering_rule(
    ctx: sc_lowering.LoweringRuleContext, *flat_args, tree
):
  if tpu_info.get_tpu_info().generation < 6:
    raise NotImplementedError(
        "fetch_and_add_scatter is only supported on TPU v6e+"
    )
  ref, indices, x, mask = _prepare_scatter_lowering(
      ctx, flat_args, tree, "Fetch and add scatter"
  )
  if not ctx.lowering_context.needs_layout_passes:
    [out_aval] = ctx.avals_out
    assert isinstance(out_aval, jax_core.ShapedArray)
    sc_lowering._check_aval_is_supported("Fetch and add scatter", out_aval)
  if not hasattr(tpu, "VectorLoadStoreIdxAddOp"):
    raise NotImplementedError(
        "fetch_and_add_scatter requires a jaxlib with"
        " tpu.vector_load_store_idx_add"
    )
  return tpu.vector_load_store_idx_add(x, ref, indices, mask=mask)  # pyrefly: ignore[missing-attribute]


def _is_ref_indexer(idx: Any) -> bool:
  return isinstance(idx, TransformedRef) or (
      isinstance(idx, jax_core.Tracer)
      and isinstance(jax_core.typeof(idx), state_types.AbstractRef)
  )


def fetch_and_add_scatter(
    ref: TransformedRef,
    x: jax.Array,
    *,
    mask: jax.Array | None = None,
) -> jax.Array:
  """Atomically adds ``x`` to an indexed ``ref`` and returns the old values.

  If multiple active elements target the same index, ``ref`` is updated by the
  sum of all active elements targeting that index, and each colliding active
  element receives the intermediate value including updates from earlier active
  elements in element order. Masked-off elements do not read or modify ``ref``
  and their returned values are unspecified. Requires TPU v6e+.

  Args:
    ref: A transformed ``VMEM`` ref indexed by 1D ``int32`` or ``uint32``
      arrays (or scalars broadcast to 1D), one per dimension (e.g.
      ``vmem_ref.at[idx]`` or ``vmem_ref.at[row_idx, col_idx]``). Must have
      ``int32`` or ``float32`` dtype.
    x: The array to add. Must match the indexed shape and ``ref`` dtype.
    mask: An optional boolean array specifying which elements perform the
      update. If ``None``, all elements are active.

  Returns:
    The unmodified values loaded from ``ref`` prior to adding ``x``.
  """
  if not isinstance(ref, TransformedRef):
    raise TypeError(
        f"ref must be a TransformedRef (e.g. ref.at[indices]), got {ref}"
    )
  base_ref, transforms = state_primitives.get_ref_and_transforms(
      ref, None, "fetch_and_add_scatter"
  )
  if not transforms:
    raise ValueError(
        "fetch_and_add_scatter requires an indexed ref, got transforms"
        f" {transforms}"
    )
  *prev_transforms, indexer = transforms
  if not isinstance(indexer, indexing.NDIndexer):
    raise ValueError(
        "fetch_and_add_scatter requires an indexed ref, got transforms"
        f" {transforms}"
    )
  for t in prev_transforms:
    if isinstance(t, indexing.NDIndexer) and (
        t.int_indexer_shape or any(_is_ref_indexer(i) for i in t.indices)
    ):
      raise ValueError(
          "fetch_and_add_scatter does not support chained indirect indexing,"
          f" got {prev_transforms}"
      )
  if any(isinstance(i, indexing.Slice) for i in indexer.indices):
    raise ValueError(
        "fetch_and_add_scatter does not support slice indices, got"
        f" {indexer.indices}"
    )
  if any(_is_ref_indexer(i) for i in indexer.indices):
    raise TypeError(
        "fetch_and_add_scatter does not support Ref indices, got"
        f" {indexer.indices}"
    )
  if len(indexer.int_indexer_shape) != 1:
    raise ValueError(
        "fetch_and_add_scatter requires 1-D array indices, got"
        f" {indexer.int_indexer_shape=}"
    )
  flat_args, tree = jax.tree.flatten(
      (base_ref, tuple(prev_transforms), indexer.indices, x, mask)
  )
  return fetch_and_add_scatter_p.bind(*flat_args, tree=tree)


def bitcast(x: jax.Array, dtype: jax.typing.DTypeLike) -> jax.Array:
  """Bitcasts an array to a different dtype along the minormost dimension.

  Equivalent to ``pltpu.bitcast(x, dtype, dim=-1)``.

  Args:
    x: The array to bitcast.
    dtype: The target dtype.

  Returns:
    The bitcast array.
  """
  # TODO(b/562994815): Delete once all callers use pltpu.bitcast(dim=-1).
  deprecations.warn(
      "jax-pallas-sc-bitcast",
      "plsc.bitcast is deprecated and will be removed in a future release. "
      "Use pltpu.bitcast(x, dtype, dim=-1) instead.",
      stacklevel=2,
  )
  return tpu_primitives.bitcast(x, dtype, dim=-1)


class MemoryEffect(jax_core.Effect):
  pass


effects.control_flow_allowed_effects.add_type(MemoryEffect)
effects.lowerable_effects.add_type(MemoryEffect)
pallas_core.kernel_local_effects.add_type(MemoryEffect)
_memory_effect = MemoryEffect()

barrier_p = jax_core.Primitive("barrier")
barrier_p.multiple_results = True

@barrier_p.def_effectful_abstract_eval
def _barrier_abstract_eval():
  return (), {_memory_effect}


@sc_lowering.register_lowering_rule(barrier_p)
def _barrier_lowering_rule(ctx: sc_lowering.LoweringRuleContext):
  ix = ir.IndexType.get()
  tpu.barrier(arith.constant(ix, ir.IntegerAttr.get(ix, 0)))
  return ()


def subcore_barrier():
  """Blocks until all subcores on the same core reach this instruction.

  The barrier must be used with
  :class:`jax.pallas.tpu_sc.VectorSubcoreMesh`.
  """
  barrier_p.bind()


scan_count_p = jax_core.Primitive("scan_count")
scan_count_p.multiple_results = True


@scan_count_p.def_abstract_eval
def _scan_count_abstract_eval(x, mask):
  if x.dtype not in (jnp.uint32, jnp.int32, jnp.float32):
    raise NotImplementedError(
        f"x.dtype={x.dtype} must be uint32, int32 or float32")
  if not jnp.issubdtype(mask.dtype, jnp.bool):
    raise TypeError(f"mask.dtype={mask.dtype} is not a boolean dtype")
  if x.shape != mask.shape:
    raise ValueError(f"x.shape={x.shape} != mask.shape={mask.shape}")
  return jax_core.ShapedArray(x.shape, jnp.int32), mask


@sc_lowering.register_lowering_rule(scan_count_p)
def _scan_count_lowering_rule(ctx: sc_lowering.LoweringRuleContext, x, mask):
  del ctx  # Unused.
  # Reverse, because the MLIR op returns the mask first.
  return tpu.scan_count(mask, x)[::-1]


def scan_count(
    x: jax.Array, mask: jax.Array | None = None
) -> tuple[jax.Array, jax.Array]:
  """Computes the running duplicate occurrence count of the array.

  Args:
    x: An array of integers or floats.
    mask: An optional array of booleans, which specifies which elements ``x``
      are eligible for counting. If ``None``, all elements are eligible.

  Returns:
    A tuple of two arrays:

      * the running duplicate occurrence count of ``x``;
      * the mask indicating the last occurrence of each duplicate that was
        counted.
  """
  return scan_count_p.bind(x, lax.full(x.shape, True) if mask is None else mask)


masked_cummax_p = jax_core.Primitive("masked_cummax")
masked_cummax_p.multiple_results = False

masked_cummin_p = jax_core.Primitive("masked_cummin")
masked_cummin_p.multiple_results = False

masked_cumsum_p = jax_core.Primitive("masked_cumsum")
masked_cumsum_p.multiple_results = False


@masked_cummax_p.def_abstract_eval
@masked_cummin_p.def_abstract_eval
@masked_cumsum_p.def_abstract_eval
def _masked_cummax_abstract_eval(x, mask):
  if x.dtype not in (jnp.uint32, jnp.int32, jnp.float32):
    raise NotImplementedError(
        f"x.dtype={x.dtype} must be uint32, int32 or float32")
  if not jnp.issubdtype(mask.dtype, jnp.bool):
    raise TypeError(f"mask.dtype={mask.dtype} is not a boolean dtype")
  if x.shape != mask.shape:
    raise ValueError(f"x.shape={x.shape} != mask.shape={mask.shape}")
  return x


def _masked_cumop_lowering_rule(ctx: sc_lowering.LoweringRuleContext, x, mask,
                                *, reduction_kind: str):
  dtype = ctx.avals_in[0].dtype
  is_float = jnp.issubdtype(dtype, jnp.floating)
  is_signed_int = jnp.issubdtype(dtype, jnp.signedinteger)
  is_unsigned_int = jnp.issubdtype(dtype, jnp.unsignedinteger)
  if not (is_float or is_signed_int or is_unsigned_int):
    raise NotImplementedError(f"Unsupported dtype: {dtype}")

  match reduction_kind:
    case "max":
      tpu_reduction_kind = (
          "maxf" if is_float else "maxsi" if is_signed_int else "maxui"
      )
    case "min":
      tpu_reduction_kind = (
          "minf" if is_float else "minsi" if is_signed_int else "minui"
      )
    case "sum":
      tpu_reduction_kind = "sum"
    case _:
      raise ValueError(f"Unsupported reduction kind: {reduction_kind}")

  sign_bit_vec = None
  # tpu.scan comparisons assume unsigned int predicates, so we compare
  # with the sign bit flipped.
  # TODO(tlongeri): Have Mosaic handle this.
  if tpu_reduction_kind in ("maxsi", "minsi"):
    if jnp.iinfo(dtype).bits != 32:
      raise NotImplementedError(
          "Only 32-bit signed integers are supported for signed reductions."
      )
    i32 = ir.IntegerType.get_signless(32)
    sign_bit_vec = vector.broadcast(
        x.type, arith.constant(i32, ir.IntegerAttr.get(i32, 0x80000000)))
    x = arith.xori(x, sign_bit_vec)
    tpu_reduction_kind = "maxui" if tpu_reduction_kind == "maxsi" else "minui"

  result = tpu.scan(
      x.type,
      x,
      ir.Attribute.parse(f"#tpu.reduction_kind<{tpu_reduction_kind}>"),
      mask=mask,
      dimension=x.type.rank - 1,
  )
  if sign_bit_vec is not None:  # Flip the sign bit back
    return arith.xori(result, sign_bit_vec)
  return result


sc_lowering.register_lowering_rule(masked_cummax_p)(
    functools.partial(_masked_cumop_lowering_rule, reduction_kind="max"))
sc_lowering.register_lowering_rule(masked_cummin_p)(
    functools.partial(_masked_cumop_lowering_rule, reduction_kind="min"))
sc_lowering.register_lowering_rule(masked_cumsum_p)(
    functools.partial(_masked_cumop_lowering_rule, reduction_kind="sum"))


def _reduce_op_lowering_rule(ctx: sc_lowering.LoweringRuleContext, x, axes,
                             *, reduction_kind, out_sharding=None):
  del out_sharding  # Unused.
  if axes != (0,):
    raise NotImplementedError(
        f"reductions require axes to be (0,) on SparseCore, but got {axes}.")
  vec_dim = ctx.avals_in[0].shape[0]
  i1t = ir.IntegerType.get_signless(1)
  c1 = arith.constant(i1t, ir.IntegerAttr.get(i1t, 1))
  x_shp = ctx.avals_in[0].shape
  c1v = vector.broadcast(ir.VectorType.get(x_shp, c1.type), c1)
  return vector.extract(
      _masked_cumop_lowering_rule(ctx, x, c1v, reduction_kind=reduction_kind),
      [], [vec_dim - 1])

sc_lowering.register_lowering_rule(
    lax.reduce_max_p, kernel_types=[tpu_core.CoreType.SC_VECTOR_SUBCORE])(
    functools.partial(_reduce_op_lowering_rule, reduction_kind="max"))
sc_lowering.register_lowering_rule(
    lax.reduce_min_p, kernel_types=[tpu_core.CoreType.SC_VECTOR_SUBCORE])(
    functools.partial(_reduce_op_lowering_rule, reduction_kind="min"))
sc_lowering.register_lowering_rule(
    lax.reduce_sum_p, kernel_types=[tpu_core.CoreType.SC_VECTOR_SUBCORE])(
    functools.partial(_reduce_op_lowering_rule, reduction_kind="sum"))


def cummax(x: jax.Array, *, mask: jax.Array | None = None) -> jax.Array:
  """Returns the cumulative max of the array along its innermost axis.

  Elements from `x` will pass through directly to the result until the first
  valid value is encountered (`mask[i] == True`). If you would like to specify
  a default value for such elements instead, write
  `x = jnp.where(mask, x, default_value)` before or after calling this function.

  Args:
    x: An array of integers or floats.
    mask: An optional array of booleans, which specifies which elements of `x`
      are eligible for the max. If `None`, all elements are eligible.
  """
  if x.ndim != 1:
    raise NotImplementedError(f"cummax: x={x.aval} must be rank 1")
  if mask is None:
    mask = lax.full(x.shape, True)
  return masked_cummax_p.bind(x, mask)


def cummin(x: jax.Array, *, mask: jax.Array | None = None) -> jax.Array:
  """Returns the cumulative min of the array along its innermost axis.

  Elements from `x` will pass through directly to the result until the first
  valid value is encountered (`mask[i] == True`). If you would like to specify
  a default value for such elements instead, write
  `x = jnp.where(mask, x, default_value)` before or after calling this function.

  Args:
    x: An array of integers or floats.
    mask: An optional array of booleans, which specifies which elements of `x`
      are eligible for the min. If `None`, all elements are eligible.
  """
  if x.ndim != 1:
    raise NotImplementedError(f"cummin: x={x.aval} must be rank 1")
  if mask is None:
    mask = lax.full(x.shape, True)
  return masked_cummin_p.bind(x, mask)


@sc_lowering.register_lowering_rule(lax.cumsum_p)
def _cumsum_lowering_rule(ctx: sc_lowering.LoweringRuleContext, x, axis,
                          reverse):
  if axis != 0:
    raise NotImplementedError(f"SC cumsum: axis={axis} must be 0.")
  if len(ctx.avals_in[0].shape) != 1:
    raise NotImplementedError(f"SC cumsum: x={ctx.avals_in[0]} must be rank 1")
  if reverse:
    raise NotImplementedError("SC cumsum: reverse=True is not yet supported")
  i1t = ir.IntegerType.get_signless(1)
  c1 = arith.constant(i1t, ir.IntegerAttr.get(i1t, 1))
  c1v = vector.broadcast(ir.VectorType.get(x.type.shape, c1.type), c1)
  return tpu.scan(
      x.type,
      x,
      ir.Attribute.parse("#tpu.reduction_kind<sum>"),
      mask=c1v,
      dimension=x.type.rank - 1,
  )


def cumsum(x: jax.Array, *, mask: jax.Array | None = None) -> jax.Array:
  """Returns the cumulative sum of the array along its innermost axis.

  This differs from `jnp.cumsum` in that it takes an additional `mask` argument.

  Args:
    x: An array of integers or floats.
    mask: An optional array of booleans, which specifies which elements of `x`
      are eligible for summing. If `None`, all elements are eligible.
  """
  if x.ndim != 1:
    raise NotImplementedError(f"cumsum: x={x.aval} must be rank 1")
  if mask is None:
    mask = lax.full(x.shape, True)
  return masked_cumsum_p.bind(x, mask)


masked_sort_p = jax_core.Primitive("masked_sort")
masked_sort_p.multiple_results = True

@masked_sort_p.def_abstract_eval
def _masked_sort_abstract_eval(keys, values, *maybe_mask, descending):
  del descending  # Unused.
  supported_shape = (sc_core.get_sparse_core_info().num_lanes,)
  if keys.dtype not in (jnp.uint32, jnp.int32, jnp.float32):
    raise NotImplementedError(
        f"sort_key_val: keys dtype {keys.dtype} should be uint32, int32 or"
        " float32")
  if keys.shape != supported_shape:
    raise ValueError(f"keys shape {keys.shape} must be {supported_shape}")
  if jnp.dtype(values.dtype).itemsize != 4:
    raise NotImplementedError(
        f"sort_key_val: values dtype {values.dtype} should be 32 bits")
  if values.shape != supported_shape:
    raise ValueError(f"values shape {values.shape} must be {supported_shape}")
  if maybe_mask:
    [mask] = maybe_mask
    if not jnp.issubdtype(mask.dtype, jnp.bool):
      raise TypeError(f"mask dtype {mask.dtype} is not boolean")
    if mask.shape != supported_shape:
      raise ValueError(f"mask shape {mask.shape} must be {supported_shape}")
  return keys, values, *maybe_mask

@sc_lowering.register_lowering_rule(masked_sort_p)
def _masked_sort_lowering_rule(
    ctx: sc_lowering.LoweringRuleContext, keys, values, *maybe_mask, descending):
  if maybe_mask:
    [mask] = maybe_mask
  else:
    mask_type = ir.VectorType.get(
        [sc_core.get_sparse_core_info().num_lanes],
        ir.IntegerType.get_signless(1))
    mask = arith.constant(mask_type, ir.DenseElementsAttr.get_splat(
        mask_type, ir.BoolAttr.get(True)))
  # tpu.sort comparisons assume unsigned int predicates, so we sort
  # with the sign bit flipped to get correct signed int32 ordering.
  sign_bit_vec = None
  if ctx.avals_in[0].dtype == jnp.dtype(jnp.int32):
    i32 = ir.IntegerType.get_signless(32)
    sign_bit_vec = vector.broadcast(
        keys.type, arith.constant(i32, ir.IntegerAttr.get(i32, 0x80000000)))
    keys = arith.xori(keys, sign_bit_vec)
  out_mask, sorted_keys, sorted_values = tpu.sort(
      mask.type, keys.type, values.type, keys, values, mask=mask,
      descending=descending
  )
  if sign_bit_vec is not None:
    sorted_keys = arith.xori(sorted_keys, sign_bit_vec)
  if maybe_mask:
    return sorted_keys, sorted_values, out_mask
  return sorted_keys, sorted_values


@overload
def sort_key_val(
    keys: jax.Array, values: jax.Array, *, descending: bool = ...
) -> tuple[jax.Array, jax.Array]:
  ...


@overload
def sort_key_val(
    keys: jax.Array,
    values: jax.Array,
    *,
    mask: jax.Array,
    descending: bool = ...,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  ...


def sort_key_val(
    keys: jax.Array,
    values: jax.Array,
    *,
    mask: jax.Array | None = None,
    descending: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array] | tuple[jax.Array, jax.Array]:
  """Sorts keys and values, pushing invalid elements to the last positions.

  Args:
    keys: An array of integers or floats.
    values: An array of values corresponding to the keys.
    mask: An optional array of booleans, which specifies which elements of
      ``keys`` and ``values`` are valid. If ``None``, all elements are valid.
    descending: Whether to sort in descending order.

  Returns:
    A tuple of sorted keys and values, and, if a mask was given, the
    corresponding mask for output keys and values.
  """
  maybe_mask = () if mask is None else (mask,)
  return masked_sort_p.bind(keys, values, *maybe_mask, descending=descending)


parallel_loop_p = jax_core.Primitive("parallel_loop")
parallel_loop_p.is_effectful = lambda params: bool(params["jaxpr"].effects)
parallel_loop_p.multiple_results = True


@parallel_loop_p.def_effectful_abstract_eval
def _parallel_loop_abstract_eval(*args, jaxpr, tree, **params):
  del params  # Unused.
  _, _, _, _, carries = tree.unflatten(args)
  if any(isinstance(c, Ref) for c in carries):
    raise TypeError(f"Carried values may not be refs, but got: {carries}")
  updated_effects = set()
  for eff in jax_core.positional_effects(jaxpr):
    if isinstance(eff, effects.JaxprInputEffect):
      # Offset for the parallel_loop eqn to account for start, stop, and step
      # args passed to parallel_loop_p.bind.
      eff = eff.replace(eff.input + 3)
    updated_effects.add(eff)
  return carries, updated_effects


@sc_lowering.register_lowering_rule(parallel_loop_p)
def _parallel_loop_lowering_rule(
    ctx: sc_lowering.LoweringRuleContext,
    *flat_args,
    tree,
    unroll,
    jaxpr,
):
  lower, upper, step, consts, carry = tree.unflatten(flat_args)
  for_op = scf.ForOp(
      _ensure_ir_value(lower, pallas_core.index_map_grid_aval),
      _ensure_ir_value(upper, pallas_core.index_map_grid_aval),
      _ensure_ir_value(step, pallas_core.index_map_grid_aval),
      carry,
  )
  for_op.attributes["sc.parallel_access"] = ir.UnitAttr.get()
  for_op.attributes["sc.loop_unroll_factor"] = ir.IntegerAttr.get(
      ir.IntegerType.get_signless(64), unroll
  )
  with ir.InsertionPoint(for_op.body):
    _, _, _, consts_block_shapes, *_ = tree.unflatten(ctx.block_shapes)
    lowering_ctx = ctx.lowering_context.replace(
        block_shapes=[*consts_block_shapes, None] + [None] * len(carry),
    )
    carry_out = tc_lowering.jaxpr_subcomp(
        lowering_ctx,
        pe.convert_constvars_jaxpr(jaxpr),
        *consts,
        for_op.induction_variable,
        *for_op.inner_iter_args,
    )
    scf.yield_(carry_out)
  return for_op.results


@overload
def parallel_loop(
    lower: jax.typing.ArrayLike,
    upper: jax.typing.ArrayLike,
    step: jax.typing.ArrayLike = ...,
    *,
    unroll: int = ...,
    carry: None = None,
) -> Callable[[Callable[[jax.Array], None]], None]:
  ...


@overload
def parallel_loop[T](
    lower: jax.typing.ArrayLike,
    upper: jax.typing.ArrayLike,
    step: jax.typing.ArrayLike = ...,
    *,
    unroll: int = ...,
    carry: T,
) -> Callable[[Callable[[jax.Array, T], T]], T]:
  ...


def parallel_loop(lower, upper, step=1, *, unroll=1, carry=None):
  """A parallel loop decorator.

  The decorated function forms the loop body. It is called with the current
  loop index as the argument and optionally, a single additional carry argument.

  The loop iterations must be independent, meaning that operations in one
  iteration cannot depend on the side effects, especially Ref writes, of any
  other iteration. This allows the compiler to execute instructions from
  different iterations concurrently, potentially reordering them for better
  performance.

  Cross-iteration dependencies traceable via carried values are allowed. Refs
  may not be carried.

  Safe usage of carried value::

    @parallel_loop(0, 64, step=8, carry=jnp.int32(1))
    def body(i, j):
      # Writes are independent across iterations.
      x_ref[pl.ds(i, 8)] = j + jnp.arange(8)
      return j + 1

  Any pytree can be carried. The final value is returned by the decorator::

    def body(i, my_tree: MyTree):
      # Writes are independent across iterations.
      x_ref[pl.ds(i, 8)] = my_tree.transform(jnp.arange(8))
      return my_tree.step(i)
    final_value = parallel_loop(0, 64, step=8, carry=MyTree())(body)

  Undefined result::

    @parallel_loop(0, 64, step=4, carry=jnp.int32(1))
    def body(i, j):
      # Because the step size is 4, the array written is of size 8, and loop
      # iterations may be reordered, the values in indices 4-59 of x_ref are
      # unspecified after the loop. (The values in 0-3 and 60-63 are only
      # written by the first and last iterations, so are well-defined.)
      x_ref[pl.ds(i, 8)] = j + jnp.arange(8)
      return j + 1

  Unsafe read of "previous" iteration's write (don't do this)::

    @parallel_loop(0, 64, 8, carry=jnp.int32(1))
    def body(i, j):
      # Unsafe because it depends on the side-effect of "previous" iterations,
      # which may be executed in parallel or reordered.
      mask = x_ref[pl.ds(0, 8)] < j
      x_ref[pl.ds(0, 8)] += jnp.where(mask, j + jnp.arange(8), 0)
      return j + 1

  Args:
    lower: The starting value of the loop index.
    upper: The exclusive upper bound of the loop index.
    step: The increment of the loop index. Default to 1.
    unroll: The unroll factor of the loop.
    carry: Optional carried state of the loop.

  Returns:
    A decorator that executes the given function in a parallel loop.
  """

  def decorator(body):
    flat_carries, carry_tree = jax.tree.flatten(carry)
    def wrapped(idx, *carries):
      if carry is None:
        body(idx)
        return []
      result = body(idx, carry_tree.unflatten(carries))
      result, result_tree = jax.tree.flatten(result)
      if result_tree != carry_tree:
        raise ValueError(
            "parallel_loop: body result should have same structure as carry:"
            f" {result_tree} != {carry_tree}"
        )
      return result

    flat_avals = [
        pallas_core.index_map_grid_aval,
        *(c.aval for c in flat_carries),
    ]
    debug_info = api_util.debug_info("parallel_loop", body, flat_avals, {})
    check_no_transformed_refs_args(lambda: debug_info, flat_carries)
    in_avals_ft = ft.flatten_args(*flat_avals)
    jaxpr, _ = pe.trace_to_jaxpr_nocache(
        wrapped, in_avals_ft, debug_info=debug_info
    )
    carry_tree.unflatten(jaxpr.outvars)  # Verify same structure.
    disallowed_effects = effects.control_flow_allowed_effects.filter_not_in(
        jaxpr.effects
    )
    if disallowed_effects:
      raise NotImplementedError(
          f"Effects not supported in parallel_loop: {disallowed_effects}"
      )
    jaxpr, consts = pe.separate_consts(jaxpr)
    flat_args, tree = jax.tree.flatten(
        (lower, upper, step, consts, flat_carries)
    )
    flat_result = parallel_loop_p.bind(
        *flat_args, tree=tree, unroll=unroll, jaxpr=jaxpr
    )
    if carry is None:
      return None
    return carry_tree.unflatten(flat_result)

  return decorator


class PackFormat(enum.Enum):
  #: [a0, a1], [b0, b1] -> [[a0, a1], [b0, b1]]
  COMPRESSED = "compressed"
  #: [a0, a1], [b0, b1] -> [a0, b0, a1, b1]
  INTERLEAVED = "interleaved"


def _format_to_ir_attribute(format: PackFormat) -> ir.Attribute:
  return ir.Attribute.parse(f"#tpu.pack_format<{format.value}>")


pack_p = jax_core.Primitive("pack")


@pack_p.def_abstract_eval
def _pack_abstract_eval(a, b, *, format, preferred_element_type):
  if a.shape != b.shape:
    raise ValueError(
        f"Packed arrays must have the same shape, got {a.shape} and {b.shape}"
    )
  if a.ndim != 1:
    raise ValueError(f"Packed arrays must be 1-D, got {a.ndim}")
  if a.dtype != b.dtype:
    raise TypeError(
        f"Packed arrays must have the same dtype, got {a.dtype} and {b.dtype}"
    )
  if preferred_element_type is None:
    match a.dtype:
      case jnp.float32:
        packed_dtype = jnp.bfloat16
      case jnp.int32:
        packed_dtype = jnp.int16
      case _:
        # TODO(slebedev): Support more types.
        raise NotImplementedError(
            f"Only packing of float32 and int32 is supported, got {a.dtype}"
        )
  else:
    packed_bw = dtypes.itemsize_bits(a.dtype) // 2
    if dtypes.itemsize_bits(preferred_element_type) != packed_bw:
      raise ValueError(
          f"preferred_element_type= must have bitwidth {packed_bw}, got"
          f" {dtypes.itemsize_bits(preferred_element_type)}"
      )
    packed_dtype = preferred_element_type

  match format:
    case PackFormat.INTERLEAVED:
      packed_shape = (2 * a.size,)
    case PackFormat.COMPRESSED:
      packed_shape = (a.size, 2)
    case _:
      raise TypeError(f"Unexpected format: {format}")
  return jax_core.ShapedArray(packed_shape, packed_dtype)


@sc_lowering.register_lowering_rule(pack_p)
def _pack_lowering_rule(
    ctx: sc_lowering.LoweringRuleContext,
    a,
    b,
    *,
    format,
    preferred_element_type,
):
  del preferred_element_type  # Unused.
  if ctx.lowering_context.needs_layout_passes:
    raise NotImplementedError(
        "plsc.pack is not supported with needs_layout_passes=True. Use"
        " jax.lax.convert_element_type or jax.Array.astype instead."
    )
  [out_aval] = ctx.avals_out
  return tpu.pack_subelements(
      ctx.aval_to_ir_type(out_aval),
      [a, b],
      [0, 1],
      _format_to_ir_attribute(format),
      unsigned_integers=jnp.issubdtype(out_aval.dtype, jnp.unsignedinteger),
  )


def pack(
    a: jax.Array,
    b: jax.Array,
    /,
    *,
    format: PackFormat,
    preferred_element_type: jax.typing.DTypeLike | None = None,
) -> jax.Array:
  """Packs two arrays according to the given format.

  .. warning:: This is a temporary low-level API, which only works with
               ``needs_layout_passes=False``. Use
               :func:`jax.lax.convert_element_type` or
               :meth:`jax.Array.astype` instead. It will be removed once the
               SparseCore compiler is able to do packing/unpacking
               automatically.

  Args:
    a: The first array to pack.
    b: The second array to pack.
    format: The packing format to use.
    preferred_element_type: Optional. The preferred element type of the packed
      array. If specified, must have half the bitwidth of the input array types.

  Returns:
    The packed array.
  """
  if preferred_element_type is not None:
    preferred_element_type = jnp.dtype(preferred_element_type)
  return pack_p.bind(
      a, b, format=format, preferred_element_type=preferred_element_type
  )


unpack_p = jax_core.Primitive("unpack")
unpack_p.multiple_results = True


@unpack_p.def_abstract_eval
def _unpack_abstract_eval(ab, *, format, preferred_element_type):
  match format:
    case PackFormat.INTERLEAVED:
      if ab.ndim != 1 or ab.size % 2 != 0:
        raise ValueError(
            "Interleaved unpack requires a 1-D array with an even size, got"
            f" {ab.shape}"
        )
    case PackFormat.COMPRESSED:
      if ab.ndim != 2 or ab.shape[1] != 2:
        raise ValueError(
            "Compressed unpack requires an array with shape (N, 2), got"
            f" {ab.shape}"
        )
  if preferred_element_type is None:
    match ab.dtype:
      case jnp.bfloat16:
        unpacked_dtype = jnp.float32
      case jnp.int16:
        unpacked_dtype = jnp.int32
      case _:
        # TODO(slebedev): Support more types.
        raise NotImplementedError(
            f"Only unpacking of bloat16 and int16 is supported, got {ab.dtype}"
        )
  else:
    unpacked_bw = dtypes.itemsize_bits(ab.dtype) * 2
    if dtypes.itemsize_bits(preferred_element_type) != unpacked_bw:
      raise ValueError(
          f"preferred_element_type= must have bitwidth {unpacked_bw}, got"
          f" {dtypes.itemsize_bits(preferred_element_type)}"
      )
    unpacked_dtype = preferred_element_type
  return (jax_core.ShapedArray((ab.size // 2,), unpacked_dtype),) * 2


@sc_lowering.register_lowering_rule(unpack_p)
def _unpack_lowering_rule(
    ctx: sc_lowering.LoweringRuleContext, ab, *, format, preferred_element_type
):
  del preferred_element_type  # Unused.
  if ctx.lowering_context.needs_layout_passes:
    raise NotImplementedError(
        "plsc.unpack is not supported with needs_layout_passes=True. Use"
        " jax.lax.convert_element_type or jax.Array.astype instead."
    )
  [in_aval] = ctx.avals_in
  out_aval, _ = ctx.avals_out
  out_type = ctx.aval_to_ir_type(out_aval)
  ir_format = _format_to_ir_attribute(format)
  is_unsigned = jnp.issubdtype(in_aval.dtype, jnp.unsignedinteger)
  return (
      tpu.unpack_subelements(
          out_type, ab, 0, ir_format, unsigned_integers=is_unsigned
      ),
      tpu.unpack_subelements(
          out_type, ab, 1, ir_format, unsigned_integers=is_unsigned
      ),
  )


def unpack(
    ab: jax.Array,
    /,
    *,
    format: PackFormat,
    preferred_element_type: jax.typing.DTypeLike | None = None,
) -> tuple[jax.Array, jax.Array]:
  """Unpacks two arrays according to the given format.

  .. warning:: This is a temporary low-level API, which only works with
               ``needs_layout_passes=False``. Use
               :func:`jax.lax.convert_element_type` or
               :meth:`jax.Array.astype` instead. It will be removed once the
               SparseCore compiler is able to do packing/unpacking
               automatically.

  Args:
    ab: The array to unpack.
    format: The packing format to use.
    preferred_element_type: Optional. The preferred element type of the unpacked
      arrays. If specified, must have double the bitwidth of the input array
      type.

  Returns:
    The unpacked arrays.
  """
  if preferred_element_type is not None:
    preferred_element_type = jnp.dtype(preferred_element_type)
  return unpack_p.bind(
      ab,
      format=format,
      preferred_element_type=preferred_element_type,
  )


def _mask_all_reduce_abstract_eval(x, *, reduce):
  if x.dtype != jnp.bool:
    raise TypeError(f"Mask all-reduce only supports bool arrays, got {x.dtype}")
  if reduce < 1:
    raise ValueError(f"reduce must be >=1, got {reduce}")
  match x.shape:
    case (minor_dim,):
      if minor_dim % reduce != 0:
        raise ValueError(
            f"{reduce=} must divide the dimension size {minor_dim}"
        )
      return jax_core.ShapedArray((minor_dim // reduce,), jnp.int32)
    case _:
      raise ValueError("Mask all-reduce only supports 1D arrays")


def _mask_all_reduce_lowering_rule(
    ctx: sc_lowering.LoweringRuleContext, x, *, reduce, kind: str
):
  [out_aval] = ctx.avals_out
  i32 = ir.IntegerType.get_signless(32)
  out_type = ir.VectorType.get(out_aval.shape, i32)
  kind_attr = ir.Attribute.parse(f"#tpu.reduction_kind<{kind}>")
  # tpu.all_reduce only supports single-vreg 1D masks without layout passes.
  if kind == "find_first_set" and ctx.lowering_context.needs_layout_passes:
    if not ctx.forward_compatible and ctx.lowering_context.backend is not None:
      res = tpu.reduce_index(ir.VectorType.get((1,), i32), x, 0, kind_attr)
    else:
      # Reshape to 2D because Mosaic IR serialization versions < 20 drop the
      # reduced axis, which would yield a 0D vector.
      [x_aval] = ctx.avals_in
      i1 = ir.IntegerType.get_signless(1)
      x_2d = vector.shape_cast(ir.VectorType.get((1, *x_aval.shape), i1), x)
      res = tpu.reduce_index(ir.VectorType.get((1, 1), i32), x_2d, 1, kind_attr)
      res = vector.shape_cast(ir.VectorType.get((1,), i32), res)
    return vector.broadcast(out_type, res)
  return tpu.all_reduce(out_type, x, 0, kind_attr)


all_reduce_population_count_p = jax_core.Primitive(
    "all_reduce_population_count"
)
all_reduce_population_count_p.def_abstract_eval(_mask_all_reduce_abstract_eval)
sc_lowering.register_lowering_rule(all_reduce_population_count_p)(
    functools.partial(_mask_all_reduce_lowering_rule, kind="sum")
)


def all_reduce_population_count(x: jax.Array, *, reduce: int = 1) -> jax.Array:
  """Computes the number of nonzero elements in the array.

  Args:
    x: A 1D array of bools.
    reduce: The factor to reduce the output shape by.

  Returns:
    An array with each element containing the number of true elements in ``x``.
  """
  return all_reduce_population_count_p.bind(x, reduce=reduce)


all_reduce_ffs_p = jax_core.Primitive("all_reduce_ffs")
all_reduce_ffs_p.def_abstract_eval(_mask_all_reduce_abstract_eval)
sc_lowering.register_lowering_rule(all_reduce_ffs_p)(
    functools.partial(_mask_all_reduce_lowering_rule, kind="find_first_set")
)


def all_reduce_ffs(x: jax.Array, *, reduce: int = 1) -> jax.Array:
  """Computes the index of the first true element in the array.

  Args:
    x: A 1D array of bools.
    reduce: The factor to reduce the output shape by.

  Returns:
    An array with each element containing the index of the first true element in
    ``x`` or ``x.size`` if there are no true elements.
  """
  return all_reduce_ffs_p.bind(x, reduce=reduce)


fetch_and_add_p = jax_core.Primitive("sc_fetch_and_add")
fetch_and_add_p.multiple_results = False


@fetch_and_add_p.def_effectful_abstract_eval
def _fetch_and_add_abstract_eval(*args):
  x_ref, value, *indices, subcore_id = args
  if x_ref.dtype != jnp.int32:
    raise NotImplementedError(
        f"Only int32 refs are supported, but got {x_ref.dtype}"
    )
  if x_ref.memory_space != tpu_core.MemorySpace.SMEM:
    raise ValueError(
        f"Only refs in SMEM memory space are supported, but got {x_ref}"
    )
  if value.dtype != x_ref.dtype or value.shape:
    raise ValueError(
        "The value must be a scalar of the same type as the ref"
        f" ({x_ref.dtype}), but got {value}."
    )
  if any(i.dtype != jnp.int32 or i.shape for i in indices):
    raise ValueError(
        f"All indices must be scalars of type int32, but got {indices}."
    )
  if subcore_id.dtype != jnp.int32 or subcore_id.shape:
    raise ValueError(
        f"subcore_id= must be a scalar of type int32, but got {subcore_id}."
    )
  return value, {state_types.ReadEffect(0), state_types.WriteEffect(0)}


@sc_lowering.register_lowering_rule(fetch_and_add_p)
def _fetch_and_add_lowering_rule(ctx: sc_lowering.LoweringRuleContext, *args):
  del ctx  # Unused.
  x_ref, value, *indices, subcore_id = args
  kwargs: dict[str, Any] = {}
  if "core_type" in inspect.signature(tpu.fetch_and_add_sync).parameters:
    kwargs = {"core_type": ir.Attribute.parse("#tpu.core_type<sc_vector_subcore>")}
  return tpu.fetch_and_add_sync(x_ref, indices, value, core_id=subcore_id, **kwargs)


def fetch_and_add(
    x_ref: jax.Ref | state_types.TransformedRef,
    value: jax.typing.ArrayLike,
    *,
    subcore_id: jax.typing.ArrayLike,
) -> jax.Array:
  """Adds value to the ``x_ref`` on another subcore.

  Be careful to ensure subcores are synchronized between initializing the SMEM
  (on the target subcore) and adding to it, potentially using
  ``plsc.subcore_barrier()``.

  Args:
    x_ref: A scalar SMEM ref.
    value: The value to add to ``x_ref`` on ``subcore_id``.
    subcore_id: The ID of the vector subcore to use.

  Returns:
    The value of ``x_ref`` on the specified subcore before adding ``value``.
  """
  if x_ref.size != 1:
    raise ValueError(f"Expected a scalar ref, but got {x_ref.shape=}.")

  x_ref, transforms = pallas_primitives._get_ref_and_transforms(x_ref)
  match transforms:
    case []:
      indices = [jnp.int32(0)] * x_ref.ndim
    case [indexing.NDIndexer(indices=indices) as indexer]:
      if any(isinstance(i, indexing.Slice) for i in indexer.indices):
        raise ValueError(
            "fetch_and_add only supports refs indexed with non-slice indices,"
            f" but got {indices}"
        )
    case _:
      raise ValueError(
          "fetch_and_add requires a scalar ref with a single non-slice"
          f" indexer, but got {transforms}"
      )
  return fetch_and_add_p.bind(x_ref, value, *indices, subcore_id)


def slice_subcore_vmem_from_shared(
    ref: jax.Ref | state_types.TransformedRef,
) -> state_types.TransformedRef:
  """Slices the current vector subcore's local VMEM from a VMEM_SHARED ref."""
  ref, transforms = state_primitives.get_ref_and_transforms(
      ref, None, "slice_subcore_vmem_from_shared"
  )
  tref = state_types.TransformedRef(
      ref, (*transforms, sc_core.SharedMemRefSliceTransform())
  )
  _ = tref.type  # Runs validation.
  return tref
