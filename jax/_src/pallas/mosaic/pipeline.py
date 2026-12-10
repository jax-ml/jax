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

"""Module for emitting custom TPU pipelines within a Pallas call."""

from __future__ import annotations

from collections.abc import Sequence
import contextlib
import dataclasses
import enum
import functools
import inspect
import itertools
import math
import sys
from typing import Any, Literal

import jax
from jax import lax
from jax import tree_util
from jax._src import api_util
from jax._src import config
from jax._src import core as jax_core
from jax._src import deprecations
from jax._src import effects
from jax._src import flattree as ft
from jax._src import source_info_util
from jax._src import state
from jax._src import util as jax_util
from jax._src.interpreters import batching
from jax._src.interpreters import partial_eval as pe
from jax._src.pallas import core as pallas_core
from jax._src.pallas import helpers
from jax._src.pallas import hlo_interpreter
from jax._src.pallas import primitives
from jax._src.pallas import utils
from jax._src.pallas.fuser import fusible_dtype
from jax._src.pallas.mosaic import core as tpu_core
from jax._src.pallas.mosaic import helpers as tpu_helpers
from jax._src.pallas.mosaic import primitives as tpu_primitives
from jax._src.pallas.mosaic import tpu_info
from jax._src.pallas.mosaic.lowering import (
    _transform_ref,
    _uncacheable_primitives,
    jaxpr_subcomp,
    register_lowering_rule,
)
from jax._src.pallas.pallas_call import _batch_block_mapping
from jax._src.state import discharge as state_discharge
from jax._src.state import indexing
from jax._src.state import ReadEffect, WriteEffect
from jax._src.tree_util import tracing_registry
import jax.numpy as jnp
import numpy as np

cdiv = utils.cdiv
align_to = utils.align_to
program_id = primitives.program_id
num_programs = primitives.num_programs
multiple_of = primitives.multiple_of
when = helpers.when
Squeezed = pallas_core.Squeezed
Indirect = pallas_core.Indirect
Element = pallas_core.Element
BoundedSlice = pallas_core.BoundedSlice
Blocked = pallas_core.Blocked
BlockDim = pallas_core.BlockDim
Slice = indexing.Slice
ds = indexing.ds
SMEM = tpu_core.MemorySpace.SMEM
VMEM = tpu_core.MemorySpace.VMEM
HBM = tpu_core.MemorySpace.HBM
ANY = pallas_core.MemorySpace.ANY
GridDimensionSemantics = tpu_core.GridDimensionSemantics
PARALLEL = tpu_core.PARALLEL
ARBITRARY = tpu_core.ARBITRARY
SemaphoreType = tpu_core.SemaphoreType
SemaphoreTuple = jax.Array
Tiling = tpu_info.Tiling

is_transformed_ref = lambda x: isinstance(x, state.TransformedRef)


def _fori_loop(lower, upper, body_fun, init_val):
  if jax_core.is_concrete(lower) and jax_core.is_concrete(upper):
    if (length := int(upper) - int(lower)) <= 0:
      return init_val
    (_, result), _ = lax.scan(
        lambda carry, _: ((carry[0] + 1, body_fun(*carry)), None),
        (np.int32(lower), init_val),
        None,
        length=length,
    )
    return result
  return lax.fori_loop(
      jnp.int32(lower), jnp.int32(upper), body_fun, init_val
  )


def _create_blocked_slice(
    block_index: jax.Array | int,
    block_size: int,
    dim_size: int,
    tiling: int | None,
):
  block_start = block_size * block_index
  if (dim_rem := dim_size % block_size) == 0:
    return ds(block_start, block_size)
  if tiling is None:
    raise ValueError("If tiling is None, block_size must divide dim_size.")
  if block_size % tiling != 0:
    raise ValueError(f"Block size must divide tiling: {block_size=}, {tiling=}")
  num_blocks = cdiv(dim_size, block_size)
  is_last = block_index == num_blocks - 1
  rounded_size = jnp.where(
      is_last,
      jnp.int32(align_to(dim_rem, tiling)),
      jnp.int32(block_size),
  )
  rounded_size = multiple_of(rounded_size, tiling)
  return ds(block_start, rounded_size)


def _create_bounded_slice(slice_start: jax.Array | int,
                          slice_size: jax.Array | int,
                          block_size: int,
                          dim_size: int,
                          tiling: int | None):
  if tiling is not None and block_size % tiling != 0:
    raise ValueError(f"Block size must divide tiling: {block_size=}, {tiling=}")
  # We assume by construction that slice_size <= block_size. We also assume
  # that the slice_start is already aligned to the tiling.

  if tiling is None:
    return ds(slice_start, slice_size)

  # If we are out of bounds, we need to clamp the slice size to the remaining
  # elements in the dimension. In all cases, we must round the size up to the
  # nearest multiple of the tiling.
  is_oob = slice_start + slice_size > dim_size
  remaining = dim_size - slice_start
  rounded_size = jnp.where(is_oob, jnp.int32(remaining), jnp.int32(slice_size))
  rounded_size = align_to(rounded_size, tiling)
  rounded_size = multiple_of(rounded_size, tiling)
  return ds(slice_start, rounded_size)


def _make_block_slice(
    block_index: jax.Array, block_size: BlockDim | int | None, size: int,
    tiling: int | None
) -> Slice | slice | int | jax.Array:
  # Computes a slice given a block index and block size. In the default case,
  # we return slice(block_index * block_size, (block_index + 1) * block_size).
  # However, if the total size of the ref does not divide block size and we are
  # selecting the last block, we need to pick the lowest tiling size multiple
  # that contains the block.
  match block_size:
    case Blocked():
      return _create_blocked_slice(block_index, block_size.block_size, size, tiling)
    case int():
      return _create_blocked_slice(block_index, block_size, size, tiling)
    case Element(block_size):
      return _create_bounded_slice(
          block_index, block_size, block_size, size, tiling
      )
    case BoundedSlice(block_size):
      if not isinstance(block_index, Slice):
        raise ValueError(
            "Must return a ds from the index_map for a BoundedSlice"
            " dimension."
        )
      slice_start = block_index.start
      slice_size = block_index.size
      return _create_bounded_slice(
          slice_start, slice_size, block_size, size, tiling
      )
    case None | Squeezed() | Indirect():
      return block_index
    case _:
      raise ValueError(f"Unsupported block dimension type: {block_size}")


def _or(a, b):
  if a is True or b is True:
    return True
  if a is False:
    return b
  if b is False:
    return a
  return a | b


def _tuples_differ(xs, ys):
  """Dynamic index-tuple comparison calculation."""

  # A Slice (jax.ds/pl.ds) keeps its static fields in the treedef, so compare it
  # field by field rather than letting jax.tree.map descend into it.
  _is_slice = lambda x: isinstance(x, Slice)
  _differ = lambda x, y: x is not y and x != y
  _slices_differ = lambda x, y: functools.reduce(
      _or,
      (_differ(x.start, y.start), _differ(x.size, y.size),
       _differ(x.stride, y.stride)),
      False,
  )
  diffs = jax.tree.map(
      lambda x, y: _slices_differ(x, y) if _is_slice(x) else _differ(x, y),
      xs, ys, is_leaf=_is_slice
  )
  return functools.reduce(_or, jax.tree.leaves(diffs), False)


def _tuple_all_binop(binop, xs, ys):
  """Dynamic reduce_all calculation with a user-provided comparison op."""
  differences = jax.tree.leaves(jax.tree.map(binop, xs, ys))
  return functools.reduce(lambda x, y: x & y, differences, True)

_tuple_lt = functools.partial(_tuple_all_binop, lambda x, y: x < y)

def _spec_has_trivial_windowing(spec, grid, full_shape):
  if spec is None:
    return True
  if spec.block_shape is None:
    return True
  for bs, fs in jax_util.safe_zip(spec.block_shape, full_shape):
    if bs is None:
      return False
    if isinstance(
        bs,
        (BoundedSlice, Indirect, Squeezed, Element),
    ):
      return False
    if pallas_core.get_block_size(bs) != fs:
      return False
  if spec.index_map is None:
    return True
  nontrivial_dims = {
      i for i, d in enumerate(grid) if not isinstance(d, int) or d != 1
  }
  if not nontrivial_dims:
    return True
  static_dummy_grid = tuple(d if isinstance(d, int) else 2 for d in grid)
  with pallas_core.tracing_grid_env(static_dummy_grid, mapped_dims=()):
    jaxpr = jax.make_jaxpr(spec.index_map)(*[jnp.int32(0)] * len(grid))
  # Refs can be mutated while the pipeline is running so we should not assume
  # that they are constant.
  if any(isinstance(v.aval, state.AbstractRef) for v in jaxpr.constvars):
    return False
  nontrivial_invar_ids = {id(jaxpr.invars[i]) for i in nontrivial_dims}
  for v in jaxpr.outvars:
    if id(v) in nontrivial_invar_ids:
      return False
  for eqn in jaxpr.eqns:
    for v in eqn.invars:
      if id(v) in nontrivial_invar_ids:
        return False
  return True


class _BufferTypeMeta(enum.EnumMeta):

  def __getattribute__(cls, name: str):
    if name == "MANUAL":
      deprecations.warn(
          "jax-pallas-buffertype-manual",
          "BufferType.MANUAL is deprecated and will be removed in a future"
          " release.",
          stacklevel=2,
      )
    return super().__getattribute__(name)


class BufferType(enum.Enum, metaclass=_BufferTypeMeta):
  """Buffer type for the arguments to an emitted pipeline."""
  INPUT = 1
  OUTPUT = 2
  INPUT_OUTPUT = 3
  MANUAL = 4

  @property
  def is_input(self):
    return self in [
        BufferType.INPUT,
        BufferType.INPUT_OUTPUT,
    ]

  @property
  def is_output(self):
    return self in [
        BufferType.OUTPUT,
        BufferType.INPUT_OUTPUT,
    ]


def _normalize_buffer_count(
    buffer_count: int | tuple[int, int], buffer_type: BufferType
) -> tuple[int, int]:
  """Normalizes buffer_count into (in_buffer_count, out_buffer_count)."""
  if not buffer_type.is_input and not buffer_type.is_output:
    raise ValueError(f"Cannot infer buffer counts for {buffer_type}.")
  if isinstance(buffer_count, int):
    if buffer_type == BufferType.INPUT_OUTPUT:
      # An int keeps the slot count at buffer_count, so output writeback is
      # synchronous; use an (in, out) pair to buffer outputs as well.
      in_count, out_count = buffer_count, 1
    else:
      in_count = buffer_count if buffer_type.is_input else 0
      out_count = buffer_count if buffer_type.is_output else 0
  elif (
      buffer_type == BufferType.INPUT_OUTPUT
      and isinstance(buffer_count, tuple)
      and len(buffer_count) == 2
      and all(isinstance(c, int) for c in buffer_count)
  ):
    in_count, out_count = buffer_count
  else:
    raise ValueError(
        "buffer_count must be a static int, or a static (in, out) pair of ints"
        f" for input_output buffers; got {buffer_count!r} for {buffer_type}"
    )
  if (buffer_type.is_input and in_count < 1) or (
      buffer_type.is_output and out_count < 1
  ):
    raise ValueError(f"buffer_count must be at least 1, got {buffer_count}")
  return in_count, out_count


def _total_buffer_count(in_count: int, out_count: int, buffer_type: BufferType):
  return in_count + out_count - int(buffer_type == BufferType.INPUT_OUTPUT)


def _get_block_shape(spec: pallas_core.BlockSpec) -> tuple[int, ...]:
  """Get the block shape for a given block spec."""
  if spec.block_shape is None:
    raise ValueError("Block shape must be specified.")
  return tuple(
      pallas_core.get_block_size(bd)
      for bd in spec.block_shape
      if not (bd is None or isinstance(bd, Squeezed))
  )


class BufferedRefBase:
  """Abstract interface for BufferedRefs."""

  @property
  def spec(self) -> pallas_core.BlockSpec:
    raise NotImplementedError()

  @property
  def buffer_type(self) -> BufferType:
    raise NotImplementedError()

  @property
  def in_buffer_count(self) -> int:
    return 0

  @property
  def out_buffer_count(self) -> int:
    return 0

  @property
  def is_buffered(self) -> bool:
    return False

  @property
  def is_input(self):
    return self.buffer_type.is_input

  @property
  def is_output(self):
    return self.buffer_type.is_output

  @property
  def is_input_output(self):
    return self.buffer_type == BufferType.INPUT_OUTPUT

  @property
  def is_manual(self):
    return self.buffer_type == BufferType.MANUAL

  @property
  def is_trivial_windowing(self) -> bool:
    """Whether the reference uses trivial windowing.

    Returns:
      True if the reference uses trivial windowing, False otherwise.
      Trivial windowing means that the BlockSpec just uses the full array,
      meaning there are no real opportunities for pipelining. Instead, we can
      just issue sync copies in/out before/after the pipeline for an
      input/output reference.
    """
    return False

  @property
  def prefetched_count(self) -> int:
    return 0

  @property
  def await_prefetch(self) -> bool:
    return False

  def initialize_slots(self):
    """Initializes slots to 0."""
    raise NotImplementedError()

  def advance_copy_in_slot(self, predicate: bool = True) -> BufferedRefBase:
    """Advance the copy in slot."""
    raise NotImplementedError()

  def advance_wait_in_slot(self, predicate: bool = True) -> BufferedRefBase:
    """Advance the wait in slot."""
    raise NotImplementedError()

  def advance_copy_out_slot(self, predicate: bool = True) -> BufferedRefBase:
    """Advance the copy out slot."""
    raise NotImplementedError()

  def advance_wait_out_slot(self, predicate: bool = True) -> BufferedRefBase:
    """Advance the wait out slot."""
    raise NotImplementedError()

  @property
  def block_shape(self) -> Sequence[BlockDim | int | None] | None:
    return self.spec.block_shape

  @property
  def has_indirect(self) -> bool:
    """Whether any block dimension uses indirect indexing."""
    if self.block_shape is None:
      return False
    return any(isinstance(bd, Indirect) for bd in self.block_shape)

  @property
  def has_allocated_buffer(self) -> bool:
    """Returns True if the reference has an allocated buffer outside loop."""
    raise NotImplementedError()

  @property
  def compute_index(self):
    return self.spec.index_map

  def get_dma_slice(self, src_ty, grid_indices):
    # We need to handle blocks that might go OOB in the src array. An in bounds
    # block looks like this (for array shape (600, 600) and block shape
    # (256, 256)):
    #
    # +--------------+------------------|
    # | Block (0,0)  |                  |
    # | (256, 256)   |                  |
    # +--------------+                  |
    # |    A (600, 600)                 |
    # |                                 |
    # +---------------------------------+
    #
    # For in-bounds blocks, we don't need to do anything special.
    # An out-of-bounds block looks like this:
    #
    # +--------------+------------------|
    # |                                 |
    # |                                 |
    # +                                 |
    # |    A (600, 600)                 |
    # +--------------+                  |
    # | Block (2,0)  |                  |
    # + --------------------------------|
    # | XXXXXXXXXX   |
    # +--------------+
    # where the X's indicate where the block is out of bounds.
    #
    # When we have an out of bounds block like this, we need to truncate it to
    # a tile boundary (tiles are (8, 128) along the two minormost dimensions).
    # In this case, we'll have a block that is indexing the
    # 512:768 elements of A along the first dimension. We need to convert 768
    # into 600 (600 % 8 == 0), so our indexing will look like this:

    # +--------------+------------------|
    # |                                 |
    # |                                 |
    # +                                 |
    # |    A (600, 600)                 |
    # +--------------+                  |
    # | Block (2,0)  |                  |
    # + --------------------------------|
    # where it is now a (88, 256) sized block.
    #
    # Suppose A is now (601, 600), instead of picking a (88, 256)-sized block
    # for the last iteration on that dimension, we will pick the next highest
    # tile multiple, i.e. (96, 256).

    if (src_shape := getattr(src_ty, "shape", None)) is None:
      raise ValueError(f"Type {src_ty} does not have a shape")

    if not src_shape:
      return ()

    tiling = tpu_info.infer_tiling(src_ty, getattr(self, "tiling", None))
    block_indices = self.compute_index(*grid_indices)
    return tuple(
        _make_block_slice(bi, bs, ss, t)
        for bi, bs, ss, t in zip(
            # pyrefly: ignore[bad-argument-type]  # pyrefly#2385
            block_indices, self.block_shape, src_shape, tiling, strict=True
        )
    )

  def _to_window_slice(self, dma_slice):
    return tuple(
        ds(0, s.size)
        for s, bd in zip(dma_slice, self.block_shape)  # pyrefly: ignore[bad-argument-type]
        if not (bd is None or isinstance(bd, Squeezed))
    )

  def bind_existing_ref(self, window_ref, indices):
    """For handling VMEM references, the pipeline aliases the existing ref."""
    del window_ref, indices
    return self

  def unbind_refs(self):
    return self

  def with_spec(self, spec: pallas_core.BlockSpec) -> BufferedRefBase:
    """Returns a new BufferedRefBase with the given block spec."""
    raise NotImplementedError()


def _buffer_memory_space(spec_memory_space):
  if spec_memory_space is None:
    spec_memory_space = VMEM
  # TODO(sharadmv): Don't hard-code TC here, infer from context.
  return tpu_core.memory_space_to_tpu_memory_space(
      spec_memory_space, tpu_core.CoreType.TC
  )


def _window_aliases_source(spec_memory_space, source_memory_space) -> bool:
  buffer_memory_space = _buffer_memory_space(spec_memory_space)
  return (
      buffer_memory_space is HBM or buffer_memory_space is source_memory_space
  )


def _ref_to_value_aval(ref):
  """Return the inner of a ref, or a ShapedArray for TransformedRefs."""
  return (
      jax_core.ShapedArray(shape=ref.shape, dtype=ref.dtype)
      if isinstance(ref, state.TransformedRef)
      else jax.typeof(ref).inner_aval
  )


@tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class BufferedRef(BufferedRefBase):
  """A helper class to automate VMEM double buffering in pallas pipelines.

  Attributes:
    spec: pallas blockspec.
    buffer_type: enum indicating whether this is an input, output, or in/out
      buffered reference.
    window_ref: a multiple-buffer to hold the working and dirty buffers used
      to copy into and out of.  In the case of a BufferedRef targeting a VMEM
      reference, this simply points to the existing ref.
    copy_in_slot: current slot to copy in for the working buffer.
    copy_out_slot: current slot to copy out for the working buffer.
    wait_in_slot: current slot to wait in for the working buffer.
    wait_out_slot: current slot to wait out for the working buffer.
    next_fetch: Holds the next grid indices to fetch for lookahead. This
      is the register state used to track the indices within the pipeline loop.
    sem_recvs: Multiple buffered semaphores for input DMAs.
    sem_sends: Multiple buffered semaphores for output DMAs.
    tiling: The tiling to assume for the buffers.
    is_trivial_windowing: Whether the reference uses trivial windowing.
    has_allocated_buffer: Whether the reference has an allocated buffer
      due to being in a different memory space than the source ref.
  """
  _spec: pallas_core.BlockSpec = jax.tree.static()
  _buffer_type: BufferType = jax.tree.static()
  _in_buffer_count: int = jax.tree.static()
  _out_buffer_count: int = jax.tree.static()
  _grid_rank: int | None = jax.tree.static()
  window_ref: jax.Ref | None
  copy_in_slot: int | jax.Array | None
  wait_in_slot: int | jax.Array | None
  copy_out_slot: int | jax.Array | None
  wait_out_slot: int | jax.Array | None
  next_fetch: Sequence[jax.Array | int] | None
  sem_recvs: SemaphoreTuple | None
  sem_sends: SemaphoreTuple | None
  tiling: Tiling | None = jax.tree.static()
  is_trivial_windowing: bool = jax.tree.static(default=False)
  has_allocated_buffer: bool = jax.tree.static(default=False)
  prefetched_count: int = jax.tree.static(default=0)
  # New style prefetch with folded emit_pipeline await. New is False here.
  await_prefetch: bool = jax.tree.static(default=False)
  output_wait_read_only: bool = jax.tree.static(default=False)

  @property
  def spec(self):
    return self._spec

  @property
  def buffer_type(self):
    return self._buffer_type

  @property
  def in_buffer_count(self) -> int:
    """Number of slots the pipeline prefetches inputs into."""
    return self._in_buffer_count

  @property
  def out_buffer_count(self) -> int:
    """Number of slots the pipeline writes back from."""
    return self._out_buffer_count

  @property
  def is_buffered(self) -> bool:
    """Whether this buffer is multiple-buffered."""
    # A buffer count of non-zero on either input or output means we don't just
    # synchronously load (or slice). We actually pipeline over it, potentially
    # synchronously (buffer_count == 1).
    return self._in_buffer_count > 0 or self._out_buffer_count > 0

  @property
  def use_lookahead(self) -> bool:
    """Whether this buffer allows lookahead for fetching blocks."""
    return self._grid_rank is not None

  @property
  def buffer_count(self) -> int:
    """Returns the number of buffers used for multiple buffering."""
    if not self.is_buffered:
      raise ValueError("buffer count is undefined")
    return _total_buffer_count(
        self._in_buffer_count, self._out_buffer_count, self._buffer_type
    )

  @classmethod
  def create(
      cls,
      spec: pallas_core.BlockSpec,
      dtype_or_type,
      buffer_type,
      buffer_count,
      grid_rank=None,
      use_lookahead=False,
      source_memory_space: tpu_core.MemorySpace | Literal[ANY] = ANY,  # pyrefly: ignore[not-a-type]
      tiling: Tiling | None = None,
      is_trivial_windowing: bool = False,
      prefetched_count: int = 0,
  ) -> BufferedRef:
    """Create a BufferedRef.

    Args:
      spec: pallas blockspec.
      dtype_or_type: dtype or aval for buffers. If an aval, the shape is
        ignored.
      buffer_type: enum indicating whether this is an input, output, or in/out
        buffered reference.
      grid_rank: rank of the pipeline grid.
      use_lookahead: whether to enable pipeline lookahead.
      source_memory_space: The memory space of the backing source Ref.
      tiling: The tiling to assume for the buffers.
      prefetched_count: number of buffers that have been prefetched.

    Returns:
      Initialized BufferedRef
    """

    # (123, 456) is a dummy shape since we never use ty without
    # calling .update(shape=...) first.
    ty = (
        dtype_or_type
        if isinstance(dtype_or_type, jax_core.AbstractValue)
        else jax_core.ShapedArray((123, 456), dtype_or_type)
    )

    buffer_memory_space = _buffer_memory_space(spec.memory_space)
    if buffer_memory_space not in (SMEM, VMEM, HBM):
      raise ValueError(
          f"Unsupported buffer memory space: {buffer_memory_space}"
      )
    in_buffer_count, out_buffer_count = _normalize_buffer_count(
        buffer_count, buffer_type
    )
    if use_lookahead and in_buffer_count < 2:
      raise ValueError(
          "use_lookahead=True requires input buffer_count >= 2, got"
          f" buffer_count={buffer_count!r} for {buffer_type}."
      )
    if _window_aliases_source(spec.memory_space, source_memory_space):
      if buffer_memory_space is HBM:
        if source_memory_space not in (ANY, HBM):
          raise ValueError(
              "You cannot request HBM block spec for a non-HBM source for"
              f"{spec=} and {source_memory_space=}")
      return cls(
          _spec=spec,
          _buffer_type=buffer_type,
          _in_buffer_count=0,
          _out_buffer_count=0,
          _grid_rank=None,
          window_ref=None,  # to be bound to existing ref by the pipeline routine
          copy_in_slot=None,
          wait_in_slot=None,
          copy_out_slot=None,
          wait_out_slot=None,
          next_fetch=None,
          sem_recvs=None,
          sem_sends=None,
          tiling=None,
          is_trivial_windowing=is_trivial_windowing,
          has_allocated_buffer=False,
      )
    else:
      if use_lookahead and grid_rank is None:
        raise ValueError(
            "grid_rank must be specified when use_lookahead is True."
        )

      total_buffer_count = _total_buffer_count(
          in_buffer_count, out_buffer_count, buffer_type
      )
      if is_trivial_windowing:
        buffer_ty = ty
      else:
        block_shape = _get_block_shape(spec)
        if len(block_shape) == 1 and tiling is not Tiling.SPARSE_CORE:
          buffer_ty = ty.update(shape=(total_buffer_count * block_shape[0],))
        else:
          buffer_ty = ty.update(shape=(total_buffer_count, *block_shape))

      window_ref = buffer_memory_space.from_type(buffer_ty)
      if prefetched_count > 0:
        window_ref = None
        if not is_trivial_windowing and prefetched_count > in_buffer_count:
          raise ValueError(
              "prefetched_count must be at most in_buffer_count for"
              f" non-trivial windowing, got prefetched_count={prefetched_count}"
              f" and in_buffer_count={in_buffer_count}"
          )

      return cls(
          _spec=spec,
          _buffer_type=buffer_type,
          _in_buffer_count=in_buffer_count,
          _out_buffer_count=out_buffer_count,
          _grid_rank=grid_rank if use_lookahead else None,
          window_ref=window_ref,
          copy_in_slot=None,
          wait_in_slot=None,
          copy_out_slot=None,
          wait_out_slot=None,
          next_fetch=None,
          sem_recvs=(
              None
              if buffer_type is BufferType.OUTPUT or is_trivial_windowing
              else SemaphoreType.DMA((total_buffer_count,))
          ),
          sem_sends=(
              None
              if buffer_type is BufferType.INPUT or is_trivial_windowing
              else SemaphoreType.DMA((total_buffer_count,))
          ),
          tiling=tiling,
          is_trivial_windowing=is_trivial_windowing,
          has_allocated_buffer=True,
          prefetched_count=prefetched_count,
      )

  @classmethod
  def input(cls, spec, dtype_or_type, buffer_count=2, **kwargs):
    return cls.create(
        spec, dtype_or_type, BufferType.INPUT, buffer_count, **kwargs
    )

  @classmethod
  def output(cls, spec, dtype_or_type, buffer_count=2, **kwargs):
    return cls.create(
        spec, dtype_or_type, BufferType.OUTPUT, buffer_count, **kwargs
    )

  @classmethod
  def input_output(
      cls,
      spec,
      dtype_or_type,
      buffer_count: int | tuple[int, int] = (2, 1),
      **kwargs,
  ):
    """Creates an input_output BufferedRef, which uses in + out - 1 slots."""
    return cls.create(
        spec, dtype_or_type, BufferType.INPUT_OUTPUT, buffer_count, **kwargs
    )

  def with_spec(self, spec: pallas_core.BlockSpec) -> BufferedRef:
    """Returns a new BufferedRef with the given block spec."""
    return dataclasses.replace(self, _spec=spec)

  def with_next_fetch(
      self,
      next_fetch: Sequence[jax.Array | int] | None = None,
  ):
    return dataclasses.replace(self, next_fetch=next_fetch)

  def with_window_ref(self, window_ref: jax.Ref | None):
    return dataclasses.replace(self, window_ref=window_ref)

  def with_slot_index(
      self,
      copy_in_slot: int | jax.Array | None = None,
      copy_out_slot: int | jax.Array | None = None,
      wait_in_slot: int | jax.Array | None = None,
      wait_out_slot: int | jax.Array | None = None,
  ) -> BufferedRef:
    """Returns a new BufferedRef with the given slot index."""
    new_buf = self
    if copy_in_slot is not None:
      new_buf = dataclasses.replace(new_buf, copy_in_slot=copy_in_slot)
    if copy_out_slot is not None:
      new_buf = dataclasses.replace(new_buf, copy_out_slot=copy_out_slot)
    if wait_in_slot is not None:
      new_buf = dataclasses.replace(new_buf, wait_in_slot=wait_in_slot)
    if wait_out_slot is not None:
      new_buf = dataclasses.replace(new_buf, wait_out_slot=wait_out_slot)
    return new_buf

  @property
  def current_ref(self):
    """Returns the current working slice of the double-buffer."""
    if self.window_ref is None:
      if self.prefetched_count > 0:
        raise ValueError(
            "Expected external window buffer to be bound for prefetched input "
            f"(prefetched_count={self.prefetched_count}), but window_ref is None. "
            "Ensure .with_window_ref(...) is called on the BufferedRef in allocations."
        )
      raise ValueError("window_ref is None")
    assert not isinstance(self.window_ref, state.AbstractRef)
    if not self.is_buffered or self.is_trivial_windowing:
      return self.window_ref
    else:
      if self.is_output:
        slot = self.current_copy_out_slot
      else:
        slot = self.current_wait_in_slot
      return self._window_ref_at(slot)

  @property
  def cumulative_copy_in(self):
    """The cumulative number of copy_ins issued on this buffer."""
    assert self.copy_in_slot is not None
    return self.copy_in_slot

  @property
  def current_copy_in_slot(self):
    """Index in multiple buffer corresponding to the current slot."""
    return lax.rem(self.cumulative_copy_in, jnp.uint32(self.buffer_count))

  @property
  def cumulative_copy_out(self):
    """The cumulative number of copy_outs issued on this buffer."""
    assert self.copy_out_slot is not None
    return self.copy_out_slot

  @property
  def current_copy_out_slot(self):
    """Index in multiple buffer corresponding to the current copy slot."""
    return lax.rem(self.cumulative_copy_out, jnp.uint32(self.buffer_count))

  @property
  def cumulative_wait_in(self):
    """The cumulative number of wait_ins issued on this buffer."""
    assert self.wait_in_slot is not None
    return self.wait_in_slot

  @property
  def current_wait_in_slot(self):
    """Index in multiple buffer corresponding to the current wait slot."""
    return lax.rem(self.cumulative_wait_in, jnp.uint32(self.buffer_count))

  @property
  def cumulative_wait_out(self):
    """The cumulative number of wait_outs issued on this buffer."""
    assert self.wait_out_slot is not None
    return self.wait_out_slot

  @property
  def current_wait_out_slot(self):
    """Index in multiple buffer corresponding to the current wait slot."""
    return lax.rem(self.cumulative_wait_out, jnp.uint32(self.buffer_count))

  @property
  def next_fetch_indices(self):
    """Returns the next grid indices to fetch from if using lookahead."""
    if not self.use_lookahead:
      raise ValueError("Can only get fetch indices if using lookahead.")
    assert self.next_fetch is not None
    return self.next_fetch

  def bind_existing_ref(self, window_ref, indices):
    """For handling VMEM references, the pipeline aliases the existing ref."""
    if not self.is_buffered and not self.has_allocated_buffer:
      if self.is_trivial_windowing:
        return dataclasses.replace(self, window_ref=window_ref)
      return dataclasses.replace(
          self, window_ref=window_ref.at[self.compute_slice(indices)]
      )
    return self

  def unbind_refs(self):
    if not self.is_buffered and not self.has_allocated_buffer:
      return dataclasses.replace(self, window_ref=None)
    return self

  def compute_slice(self, grid_indices):
    """Compute the indexers for the window at given grid indices."""
    indices = self.compute_index(*grid_indices)
    assert self.block_shape is not None
    assert len(self.block_shape) == len(indices)
    indexer = []
    for bd, idx in zip(self.block_shape, indices, strict=True):
      match bd:
        case None | Squeezed():
          # Dimension is squeezed out so we don't do anything.
          indexer.append(idx)
        case Element(block_size, padding=padding):
          if padding != (0, 0):
            raise ValueError(f"Element with {padding=} is not supported.")
          indexer.append(ds(idx, block_size))
        case BoundedSlice(block_size):
          indexer.append(ds(idx.start, block_size))
        case Blocked(block_size):
          indexer.append(ds(idx * block_size, block_size))
        case int():
          indexer.append(ds(idx * bd, bd))
        case _:
          raise ValueError(f"Unsupported block dimension type: {type(bd)}")
    return tuple(indexer)

  def initialize_slots(self) -> BufferedRef:
    if self.window_ref is None and self.prefetched_count > 0:
      raise ValueError(
          "Expected external window buffer to be bound for prefetched input "
          f"(prefetched_count={self.prefetched_count}), but window_ref is None. "
          "Ensure .with_window_ref(...) is called on the BufferedRef in allocations."
      )
    return dataclasses.replace(
        self,
        copy_in_slot=jnp.uint32(0) if self.buffer_type.is_input else None,
        wait_in_slot=jnp.uint32(0) if self.buffer_type.is_input else None,
        copy_out_slot=jnp.uint32(0) if self.buffer_type.is_output else None,
        wait_out_slot=jnp.uint32(0) if self.buffer_type.is_output else None,
        next_fetch=(
            tuple(jnp.int32(0) for _ in range(self._grid_rank))
            if self._grid_rank is not None
            else None
        ),
    )

  def _advance_slot(self, reg_slot, slot_kwarg, predicate) -> BufferedRef:
    assert reg_slot is not None
    if isinstance(predicate, bool):
      new_current_slot = reg_slot + 1 if predicate else reg_slot
    else:
      new_current_slot = lax.select(predicate, reg_slot + 1, reg_slot)
    return self.with_slot_index(**{slot_kwarg: new_current_slot})

  def advance_copy_in_slot(
      self, predicate: bool | jax.Array = True
  ) -> BufferedRef:
    """Switch to the next copy slot."""
    if not self.is_buffered or not self.is_input:
      return self
    return self._advance_slot(self.copy_in_slot, "copy_in_slot", predicate)

  def advance_wait_in_slot(
      self, predicate: bool | jax.Array = True
  ) -> BufferedRef:
    """Switch to the next wait slot."""
    if not self.is_buffered or not self.is_input:
      return self
    return self._advance_slot(self.wait_in_slot, "wait_in_slot", predicate)

  def advance_copy_out_slot(
      self, predicate: bool | jax.Array = True
  ) -> BufferedRef:
    """Switch to the next copy slot."""
    if not self.is_buffered or not self.is_output:
      return self
    return self._advance_slot(self.copy_out_slot, "copy_out_slot", predicate)

  def advance_wait_out_slot(
      self, predicate: bool | jax.Array = True
  ) -> BufferedRef:
    """Switch to the next wait slot."""
    if not self.is_buffered or not self.is_output:
      return self
    return self._advance_slot(self.wait_out_slot, "wait_out_slot", predicate)

  def _window_ref_at(self, slot, window_slice=None):
    assert not (
        self.window_ref is None
        or isinstance(self.window_ref, state.AbstractRef)
    )
    # Trivial windows use the single buffer directly without slot indexing.
    if self.is_trivial_windowing:
      return self.window_ref
    if self.window_ref.ndim > 1:
      return self.window_ref.at[(slot, *(window_slice or ()))]

    # 1D ``window_ref`` stores all slots contiguously.
    n = self.window_ref.shape[0] // self.buffer_count
    if window_slice is None:
      return self.window_ref.at[ds(slot * n, n)]
    assert len(window_slice) == 1
    return self.window_ref.at[
        ds(slot * n + window_slice[0].start, window_slice[0].size)
    ]

  def copy_in(self, src_ref, grid_indices):
    """Starts copy of HBM dma slice into the current slot."""
    assert self.is_input
    if not self.is_buffered: return
    assert self.sem_recvs is not None
    slot = self.current_copy_in_slot
    dst_slice = None
    if not self.is_trivial_windowing:
      src_slice = self.get_dma_slice(_ref_to_value_aval(src_ref), grid_indices)
      dst_slice = self._to_window_slice(src_slice)
      src_ref = src_ref.at[src_slice]
    tpu_primitives.make_async_copy(
        src_ref,
        self._window_ref_at(slot, dst_slice),
        self.sem_recvs.at[slot],
    ).start()

  def _copy_out_at(self, slot, dst_ref, grid_indices):
    """Describes the copy of the HBM dma slice out of ``slot``."""
    assert self.sem_sends is not None
    dst_slice = self.get_dma_slice(_ref_to_value_aval(dst_ref), grid_indices)
    src_ref = self._window_ref_at(slot, self._to_window_slice(dst_slice))
    dst_ref, sem = dst_ref.at[dst_slice], self.sem_sends.at[slot]
    if self.output_wait_read_only:  # The semaphore tracks the source read.
      return tpu_primitives.make_async_copy(src_ref, dst_ref, src_sem=sem)
    return tpu_primitives.make_async_copy(src_ref, dst_ref, sem)

  def _wait_out_copy(self, copy):
    if self.output_wait_read_only:
      copy.wait_read()
    else:
      copy.wait()

  def copy_out(self, dst_ref, grid_indices):
    """Starts copy of HBM dma slice from the current slot."""
    assert self.is_output
    if not self.is_buffered: return
    copy = self._copy_out_at(self.current_copy_out_slot, dst_ref, grid_indices)
    copy.start()
    if self.out_buffer_count == 1:  # Single-buffered outputs are synchronous.
      self._wait_out_copy(copy)

  def wait_in(self, src_ref, grid_indices):
    """Waits for input copy to finish."""
    assert self.is_input
    if not self.is_buffered: return
    assert self.sem_recvs is not None
    dst_slice = None
    if not self.is_trivial_windowing:
      src_slice = self.get_dma_slice(_ref_to_value_aval(src_ref), grid_indices)
      dst_slice = self._to_window_slice(src_slice)
      src_ref = src_ref.at[src_slice]
    wait_slot = self.current_wait_in_slot
    tpu_primitives.make_async_copy(
        src_ref,  # nb: doesn't matter
        self._window_ref_at(
            wait_slot, dst_slice
        ),  # only dst shape is important
        self.sem_recvs.at[wait_slot],
    ).wait()

  def wait_out(self, dst_ref, grid_indices):
    """Waits for output copy to finish."""
    assert self.is_output
    if not self.is_buffered: return
    # Single-buffered outputs are synchronously copied.
    if self.out_buffer_count > 1:
      slot = self.current_wait_out_slot
      self._wait_out_copy(self._copy_out_at(slot, dst_ref, grid_indices))

  def wait_out_write(self, dst_ref, grid_indices):
    """Waits until the output copies have been written to ``dst_ref``."""
    if not self.is_buffered or self.is_trivial_windowing: return
    copy = self._copy_out_at(self.current_wait_out_slot, dst_ref, grid_indices)
    copy.wait_write()

  def advance_next_fetch(self, grid):
    if self.next_fetch is None:
      raise ValueError("next_fetch is None")
    return self.with_next_fetch(_next_index(tuple(self.next_fetch), grid))


def fetch_with_lookahead(buffered_ref, src_ref,
                         grid,
                         grid_offsets,
                         predicate: jax.Array | bool = True,
                         max_num_fetches: int | None = None):
  """Fetch future blocks using unbounded lookahead.

  Args:
    buffered_ref: the BufferedRef to fetch for.
    src_ref: the source Ref.
    grid: the grid bounds.
    grid_offsets: the grid offsets (used for megacore).
    predicate: a boolean predicate for whether to perform the fetch.
    max_num_fetches: the maximum number of fetches to perform. If None,
      this will continually fetch until all copy_in slots are full.
  """
  assert buffered_ref.use_lookahead
  add_offset = lambda x: tuple(
      i + j for i, j in zip(x, grid_offsets, strict=True))
  index_inbound = lambda x: _tuple_lt(x, grid)
  increment_indices = lambda x: _next_index(x, grid, allow_overflow=True)
  def as_uint32(x):
    if isinstance(x, bool):
      return jnp.uint32(x)
    else:
      return x.astype(jnp.uint32)

  fetch_limit = buffered_ref.cumulative_wait_in + buffered_ref.in_buffer_count
  if max_num_fetches is not None:
    fetch_once_limit = buffered_ref.cumulative_copy_in + max_num_fetches
    # We would like to write jnp.minimum(fetch_limit, fetch_once_limit)
    # but this does not compile in Mosaic.
    fetch_limit = lax.select(fetch_limit < fetch_once_limit,
                             fetch_limit, fetch_once_limit)

  def _loop_cond(carry):
    _, next_indices, cumulative_copy_in = carry
    # Don't fetch more blocks than we have buffers.
    within_limit = cumulative_copy_in < fetch_limit
    # Don't fetch past the end of the grid.
    in_bounds = index_inbound(next_indices)
    return predicate & within_limit & in_bounds

  def _loop_body(carry):
    current_indices, next_indices, cumulative_copy_in = carry
    cur_indices_offset = add_offset(current_indices)
    next_indices_offset = add_offset(next_indices)
    block_indices = buffered_ref.compute_index(*cur_indices_offset)
    next_block_indices = buffered_ref.compute_index(*next_indices_offset)
    will_change = _tuples_differ(block_indices, next_block_indices)
    pred = will_change
    if buffered_ref.prefetched_count > 0:
      pred &= cumulative_copy_in >= buffered_ref.prefetched_count
    bref = buffered_ref.with_slot_index(copy_in_slot=cumulative_copy_in)
    @when(pred)
    def _start():
      bref.copy_in(src_ref, next_indices_offset)
    next_copy_in = cumulative_copy_in + as_uint32(will_change)
    next_next_indices = increment_indices(next_indices)
    return next_indices, next_next_indices, next_copy_in
  current_indices = buffered_ref.next_fetch_indices
  next_fetch = increment_indices(current_indices)
  final_indices, _, final_copy_in_slot = lax.while_loop(
      _loop_cond, _loop_body,
      (current_indices, next_fetch, buffered_ref.cumulative_copy_in))

  return buffered_ref.with_next_fetch(final_indices).with_slot_index(
      copy_in_slot=final_copy_in_slot
  )


# Helper to tree map over BufferedRefs as leaves.
map_brefs = functools.partial(
    jax.tree.map,
    is_leaf=lambda x: isinstance(x, BufferedRefBase)
)
bref_leaves = functools.partial(
    jax.tree.leaves, is_leaf=lambda x: isinstance(x, BufferedRefBase)
)


def map_inputs(f, *args):
  """Maps over all input BufferedRefs."""
  def fmap(bref, *f_args):
    if bref.is_input:
      return f(bref, *f_args)
    return bref
  return map_brefs(fmap, *args)


def map_outputs(f, *args):
  """Maps over all output BufferedRefs."""
  def fmap(bref, *f_args):
    if bref.is_output:
      return f(bref, *f_args)
    return bref
  return map_brefs(fmap, *args)


def _filter_indices(
    indices: tuple[int | jax.Array, ...], grid: tuple[int | jax.Array, ...]
) -> tuple[int | jax.Array, ...]:
  return tuple(
      jnp.int32(0) if isinstance(g, int) and g == 1 else jnp.int32(i)
      for i, g in zip(indices, grid, strict=True)
  )


def _next_index(
    indices: tuple[int | jax.Array, ...], grid: tuple[int | jax.Array, ...],
    allow_overflow: bool = False,
) -> tuple[int | jax.Array, ...]:
  """Increments the grid indices by one.

  Args:
    indices: the current grid indices.
    grid: the pallas grid.
    allow_overflow: whether to allow the indices to overflow the grid.
      If False (default), indices will wrap around to zero after reaching the
      maximum grid size. If True, the bounds on the first grid position
      will be ignored.

  Returns:
    The next grid indices.
  """
  out = []
  carry: bool | jax.Array = True
  for position, (i, g) in enumerate(
      reversed(list(zip(indices, grid, strict=True)))):
    inc = jax.lax.select(carry, jnp.int32(i + 1), jnp.int32(i))
    if allow_overflow and (position == len(grid) - 1):
      carry = False
    else:
      carry = inc == g
    out.append(jax.lax.select(carry, jnp.int32(0), inc))
  if allow_overflow:
    return tuple(reversed(out))
  else:
    return _filter_indices(tuple(reversed(out)), grid)


def _prev_index(
    indices: tuple[int | jax.Array, ...], grid: tuple[int | jax.Array, ...]
) -> tuple[int | jax.Array, ...]:
  out = []
  borrow: bool | jax.Array = True
  for i, g in reversed(list(zip(indices, grid, strict=True))):
    dec = jax.lax.select(borrow, jnp.int32(i - 1), jnp.int32(i))
    borrow = dec == -1
    out.append(jax.lax.select(borrow, jnp.int32(g - 1), dec))
  return _filter_indices(tuple(reversed(out)), grid)


class Scheduler:
  """Sequences input and output copies and waits for a pipeline."""

  def __init__(
      self,
      step: int | jax.Array,
      indices: tuple[int | jax.Array, ...],
      grid: tuple[int | jax.Array, ...],
      grid_offsets: tuple[int | jax.Array, ...],
      num_stages: int,
      trace_scopes=True,
      _explicit_indices: bool = False,
  ):
    """Initializes scheduler.

    Args:
      step: inner step number.
      indices: current grid indices.
      grid: pallas grid for BufferedRefs.
      grid_offsets: offsets for grid indices (used for megacore).
      num_stages: number of stages in the pipeline.
      trace_scopes: whether to use named_scope to trace blocks in the pipeline.
      _explicit_indices: whether the pipeline uses explicit indices.
    """
    self.step = step
    self.grid = grid
    self.grid_offsets = grid_offsets
    self.num_stages = num_stages
    self.trace_scopes = trace_scopes
    self._explicit_indices = _explicit_indices

    # Total number of linear steps.
    self.num_steps = math.prod(grid)

    # First and last inner step conditionals.
    self.first_step = step == 0
    self.last_step = step == self.num_steps - 1

    self.add_offset = lambda x: tuple(
        jnp.int32(i + j) for i, j in zip(x, grid_offsets, strict=True)
    )

    # Derived grid indices for present, previous, and next steps.
    self.indices = self.add_offset(indices)
    next_indices = _next_index(indices, grid)
    self.next_indices = self.add_offset(next_indices)

    # TODO(justinfu): Don't recompute these on each iteration.
    # fetch_indices/prev_indices store the grid indices indexed by the amount
    # of lookahead/lag, i.e. fetch_indices[2] contains the grid indices 2
    # iterations ahead and prev_indices[2] the ones 2 iterations behind.
    # Entries of prev_indices wrap around the grid, so prev_indices[k] is only
    # meaningful once step >= k.
    self.fetch_indices = [self.indices, self.next_indices]
    self.prev_indices = [self.indices]
    prev_indices = indices
    fetch_indices = next_indices
    for _ in range(self.num_stages - 1):
      prev_indices = _prev_index(prev_indices, grid)
      fetch_indices = _next_index(fetch_indices, grid)
      self.prev_indices.append(self.add_offset(prev_indices))
      self.fetch_indices.append(self.add_offset(fetch_indices))
    self._compute_index_cache = {}

  def _compute_index(self, buffered_ref, *indices):
    _key = lambda x: (True, id(x)) if isinstance(x, jax_core.Tracer) else (False, x)
    key = (id(buffered_ref.spec.index_map), tuple(map(_key, indices)))
    if key in self._compute_index_cache:
      res, _, _ = self._compute_index_cache[key]
      return res
    res = buffered_ref.compute_index(*indices)
    self._compute_index_cache[key] = (res, indices, buffered_ref.spec.index_map)
    return res

  @contextlib.contextmanager
  def _named_scope(self, name):
    if self.trace_scopes:
      with jax.named_scope(name):
        yield
    else:
      yield

  def grid_env(self):
    if self._explicit_indices:
      return contextlib.nullcontext()
    return pallas_core.grid_env(
        list(map(pallas_core.GridAxis, self.indices, self.grid)))  # pyrefly: ignore[bad-argument-type]  # pyrefly#2385

  def out_of_fetch(self, buffered_ref):
    """Returns whether there are no more blocks to fetch."""
    # Currently this is based on the iteration, but if we want to support
    # lookahead this will depend on whether the lookahead reached the end.
    if not buffered_ref.is_buffered:
      return False
    return self.step >= (self.num_steps - buffered_ref.in_buffer_count + 1)

  def has_changed(self, buffered_ref, steps_back=1):
    """Whether the block changed on entering step ``step - steps_back + 1``."""
    assert steps_back >= 1, steps_back
    if not buffered_ref.is_buffered or buffered_ref.is_trivial_windowing:
      return False
    if buffered_ref.has_indirect:
      return True
    indices = self._compute_index(
        buffered_ref, *self.prev_indices[steps_back - 1]
    )
    prev_indices = self._compute_index(
        buffered_ref, *self.prev_indices[steps_back]
    )
    return _tuples_differ(indices, prev_indices)

  def will_change_current(self, buffered_ref):
    if not buffered_ref.is_buffered or buffered_ref.is_trivial_windowing:
      return False
    if buffered_ref.has_indirect:
      return True
    indices = self._compute_index(buffered_ref, *self.indices)
    next_indices = self._compute_index(buffered_ref, *self.next_indices)
    return _tuples_differ(indices, next_indices)

  def will_change_fetch(self, buffered_ref):
    if not buffered_ref.is_buffered or buffered_ref.is_trivial_windowing:
      return False
    if buffered_ref.has_indirect:
      return True
    if buffered_ref.in_buffer_count < 2:
      return self.has_changed(buffered_ref)
    indices = self._compute_index(
        buffered_ref, *self.fetch_indices[buffered_ref.in_buffer_count - 2]
    )
    next_indices = self._compute_index(
        buffered_ref, *self.fetch_indices[buffered_ref.in_buffer_count - 1]
    )
    return _tuples_differ(indices, next_indices)

  def alias_local_refs(self, buffered_ref, ref):
    return buffered_ref.bind_existing_ref(ref, self.indices)

  def unalias_local_refs(self, buffered_ref):
    return buffered_ref.unbind_refs()

  # SCHEDULE ----------------------------------------------------------------

  # Below is the sequence of conditional waits and copies used for inputs,
  # outputs, and in-outs.

  def initialize_step(
      self, buffered_ref, src_ref, step=0, init_limit: int | None = None
  ):

    with self._named_scope(f"ep_initialize_{step}"):

      if not buffered_ref.is_input or not buffered_ref.is_buffered:
        return buffered_ref

      # Trivial windows only prefetch once (step 0 in async_prefetch, never in prologue).
      if buffered_ref.is_trivial_windowing and (
          not buffered_ref.await_prefetch
          or buffered_ref.prefetched_count > 0
          or step > 0
      ):
        return buffered_ref

      if init_limit is None:
        init_limit = max(buffered_ref.in_buffer_count - 1, 0)
      if step >= init_limit:
        return buffered_ref

      in_bounds = step < self.num_steps
      if buffered_ref.use_lookahead:
        if step == 0:
          # We always fetch the first block.
          predicate = self.first_step & in_bounds
          @when(predicate & (step >= buffered_ref.prefetched_count))
          def _start():
            buffered_ref.copy_in(src_ref,
              self.add_offset(buffered_ref.next_fetch_indices))
          buffered_ref = buffered_ref.advance_copy_in_slot(predicate)
        else:
          buffered_ref = fetch_with_lookahead(
              buffered_ref,
              src_ref,
              self.grid,
              self.grid_offsets,
              predicate=self.first_step & in_bounds,
              max_num_fetches=1,
          )
      else:
        if step == 0:
          predicate = self.first_step & in_bounds
          fetch_indices = self.fetch_indices[step]
        else:
          fetch_indices = self.fetch_indices[step]
          prev_grid_indices = self.fetch_indices[step - 1]
          block_indices = self._compute_index(buffered_ref, *fetch_indices)
          prev_block_indices = self._compute_index(
              buffered_ref, *prev_grid_indices
          )
          block_changed = _tuples_differ(block_indices, prev_block_indices)
          predicate = self.first_step & in_bounds & block_changed
        @when(predicate & (step >= buffered_ref.prefetched_count))
        def _start():
          buffered_ref.copy_in(src_ref, fetch_indices)
        buffered_ref = buffered_ref.advance_copy_in_slot(predicate)
    return buffered_ref

  def wait_in(self, buffered_ref, src_ref) -> BufferedRef:
    # Non-async trivial windows are copied synchronously before the loop.
    if buffered_ref.is_trivial_windowing and not buffered_ref.await_prefetch:
      return buffered_ref
    pred = self.has_changed(buffered_ref) | self.first_step
    if not buffered_ref.await_prefetch:
      step = (
          buffered_ref.cumulative_wait_in
          if buffered_ref.use_lookahead
          else self.step
      )
      pred = pred & (step >= buffered_ref.prefetched_count)

    @when(pred)
    @self._named_scope("ep_wait_in")
    def _wait():
      if buffered_ref.is_input:
        buffered_ref.wait_in(src_ref, self.indices)
    return buffered_ref

  def copy_in(self, buffered_ref, src_ref) -> BufferedRef:
    if buffered_ref.is_trivial_windowing:
      return buffered_ref
    pred = (self.will_change_fetch(buffered_ref) &
            jnp.logical_not(self.out_of_fetch(buffered_ref)))

    # Single-buffered refs skip the prologue, so the first copy_in in the
    # loop must always fire to populate the buffer before wait_in.
    if buffered_ref.is_buffered and buffered_ref.in_buffer_count < 2:
      pred = pred | self.first_step
    if not buffered_ref.is_input:
      return buffered_ref

    if buffered_ref.use_lookahead:
      buffered_ref = fetch_with_lookahead(
          buffered_ref, src_ref, self.grid, self.grid_offsets, predicate=True
      )
    else:
      needs_copy_in = True
      if buffered_ref.prefetched_count > 0:
        needs_copy_in = (self.step + buffered_ref.in_buffer_count
                         > buffered_ref.prefetched_count)
      @when(pred & needs_copy_in)
      @self._named_scope("ep_copy_in")
      def _send():
        if buffered_ref.is_input and buffered_ref.is_buffered:
          buffered_ref.copy_in(src_ref,
            self.fetch_indices[buffered_ref.in_buffer_count - 1])
      buffered_ref = buffered_ref.advance_copy_in_slot(
          pred & buffered_ref.is_input)
    return buffered_ref

  def wait_out(self, buffered_ref, dst_ref) -> BufferedRef:
    if (
        buffered_ref.is_trivial_windowing
        or not buffered_ref.is_buffered
        or not buffered_ref.is_output
    ):
      return buffered_ref
    # With one buffer, lag 0 would wait in the same step as copy_out. We floor
    # at 1 so async subclasses get a deferred wait; for base synchronous
    # copies, wait_out safely no-ops.
    # TODO(rdyro): lag by output blocks, not grid steps (like input lookahead).
    lag = max(buffered_ref.out_buffer_count - 1, 1)
    pred = self.has_changed(buffered_ref, lag) & (self.step >= lag)
    @when(pred)
    @self._named_scope("ep_wait_out")
    def _wait():
      if buffered_ref.is_output:
        buffered_ref.wait_out(dst_ref, self.prev_indices[lag])
    return buffered_ref.advance_wait_out_slot(pred & buffered_ref.is_output)

  def copy_out(self, buffered_ref, dst_ref) -> BufferedRef:
    if buffered_ref.is_trivial_windowing:
      return buffered_ref
    pred = self.will_change_current(buffered_ref) | self.last_step

    @when(pred)
    @self._named_scope("ep_copy_out")
    def _copy_out():
      if buffered_ref.is_output:
        buffered_ref.copy_out(dst_ref, self.indices)

    return buffered_ref.advance_copy_out_slot(pred & buffered_ref.is_output)

  def finalize_step(self, buffered_ref, dst_ref, lag=0):
    if (
        buffered_ref.is_trivial_windowing
        or not buffered_ref.is_buffered
        or not buffered_ref.is_output
        or lag >= max(buffered_ref.out_buffer_count - 1, 1)
    ):
      return buffered_ref
    changed = lag == 0 or self.has_changed(buffered_ref, lag)
    pred = self.last_step & (lag < self.num_steps) & changed

    @when(pred)
    @self._named_scope(f"ep_finalize_{lag}")
    def _end():
      if buffered_ref.is_output:
        buffered_ref.wait_out(dst_ref, self.prev_indices[lag])

    return buffered_ref.advance_wait_out_slot(pred & buffered_ref.is_output)

  def advance_slots(self, buffered_ref):
    if buffered_ref.is_input:
      pred = self.will_change_current(buffered_ref) | self.last_step
      buffered_ref = buffered_ref.advance_wait_in_slot(pred)
    # Currently we advance copy_in and output slots after their respective
    # operation.
    return buffered_ref

  # END SCHEDULE --------------------------------------------------------------


# Main pipeline methods


def _filter_specs_and_refs(specs: Any, refs: Any):
  """Replaces unwindowed block specs and their corresponding refs with None."""
  is_no_spec = lambda s: s is None or s is pallas_core.no_block_spec
  filt_specs = jax.tree.map(
      lambda s, r: None if is_no_spec(s) else s, specs, refs, is_leaf=is_no_spec
  )
  filt_refs = jax.tree.map(
      lambda s, r: None if is_no_spec(s) else r, specs, refs, is_leaf=is_no_spec
  )
  return filt_specs, filt_refs


def _block_operands(specs: Any, refs: Any) -> list[Any]:
  """Returns the operand each block spec windows, in flattened spec order.

  An operand is usually a single ref, but can be any pytree of refs that a
  custom `BufferedRef` copies its blocks from, e.g. a table and the indices to
  gather from it.

  Args:
    specs: a pytree of block specs, with `None` for unwindowed refs.
    refs: a pytree of refs, with `specs` as a prefix.
  """
  return tree_util.tree_structure(specs).flatten_up_to(refs)


def _operand_refs(operand: Any) -> list[Any]:
  """Returns the refs of a block operand, keeping `TransformedRef`s whole."""
  return tracing_registry.flatten(operand, is_transformed_ref)[0]


def _window_aval(bref: BufferedRefBase) -> Any | None:
  """Returns the type of the window `bref` gives the body, if it allocates it.

  Otherwise, the window aliases the source ref and has the block's type.
  """
  if not (bref.is_buffered or bref.has_allocated_buffer):
    return None
  ref_type = lambda r: (
      r.type if isinstance(r, state.TransformedRef) else jax_core.typeof(r)
  )
  aval = jax.tree.map(ref_type, bref.initialize_slots().current_ref)
  if len(_operand_refs(aval)) != 1:
    raise ValueError("PyTree window views must have one leaf per source ref.")
  return aval


def _normalize_specs(specs: Any) -> tuple[pallas_core.BlockSpec, ...]:
  if not isinstance(specs, (list, tuple)):
    specs = (specs,)
  if isinstance(specs, list):
    specs = tuple(specs)
  return specs


def _make_pipeline_allocations(
    *refs,
    in_specs=(),
    out_specs=(),
    tiling: Tiling | None = None,
    grid=(),
):
  """Create BufferedRefs for the pipeline.

  This function creates buffered refs for an inner pipeline that can be
  created at the top-level of a pallas call such that they may be reused across
  multiple invocations of the inner pipeline.

  Args:
    in_specs: input pallas block specs
    out_specs: output pallas block specs
    grid: grid to use for the pipeline.

  Returns:
    A list of BufferedRefs, one corresponding to each ref specified in the
    in_specs and out_specs.
  """
  # TODO(levskaya): generalize argument tree handling here and in emit_pipeline.
  num_in_specs = len(in_specs)
  in_specs = _normalize_specs(in_specs)
  out_specs = _normalize_specs(out_specs)
  in_specs, in_refs = _filter_specs_and_refs(in_specs, refs[:num_in_specs])
  out_specs, out_refs = _filter_specs_and_refs(out_specs, refs[num_in_specs:])
  def make_input_bref(in_spec, in_ref):
    in_aval = _ref_to_value_aval(in_ref)
    buffer_count = 2
    use_lookahead = False
    prefetched_count = 0
    if has_buffering := in_spec.pipeline_mode is not None:
      buffer_count = in_spec.pipeline_mode.buffer_count
      use_lookahead = in_spec.pipeline_mode.use_lookahead
      prefetched_count = in_spec.pipeline_mode.prefetched_count
    if use_lookahead and grid is None:
      raise ValueError("Grid must be specified when using lookahead.")
    is_trivial = _spec_has_trivial_windowing(in_spec, grid, in_aval.shape)
    if not has_buffering and is_trivial:
      buffer_count = 1

    sms = (in_ref.memory_space if isinstance(in_ref, state.TransformedRef) else
           jax_core.typeof(in_ref).memory_space)
    return BufferedRef.input(
        in_spec,
        in_aval,
        buffer_count,
        grid_rank=len(grid),
        use_lookahead=use_lookahead,
        source_memory_space=sms,
        tiling=tiling,
        is_trivial_windowing=is_trivial,
        prefetched_count=prefetched_count,
    )
  in_brefs = jax.tree.map(make_input_bref, in_specs, in_refs)
  def make_output_bref(out_spec, out_ref):
    out_aval = _ref_to_value_aval(out_ref)
    buffer_count = 2
    if has_buffering := out_spec.pipeline_mode is not None:
      buffer_count = out_spec.pipeline_mode.buffer_count
      if out_spec.pipeline_mode.use_lookahead:
        raise ValueError("Output buffering does not support lookahead.")
      if out_spec.pipeline_mode.revisit is not None:
        raise NotImplementedError(
            "emit_pipeline does not implement RevisitMode. A block may be"
            " revisited once the previous write back has landed: it is awaited"
            " out_buffer_count - 1 steps after the visit that wrote it, and an"
            " input_output block is re-fetched in_buffer_count - 1 steps before"
            " the revisit, so visits must be in_buffer_count +"
            " out_buffer_count - 1 grid steps apart."
        )
    is_trivial = _spec_has_trivial_windowing(out_spec, grid, out_aval.shape)
    if not has_buffering and is_trivial:
      buffer_count = 1

    sms = (out_ref.memory_space if isinstance(out_ref, state.TransformedRef)
           else jax_core.typeof(out_ref).memory_space)
    return BufferedRef.output(
        out_spec,
        out_aval,
        buffer_count,
        source_memory_space=sms,
        tiling=tiling,
        is_trivial_windowing=is_trivial,
    )
  out_brefs = jax.tree.map(make_output_bref, out_specs, out_refs)
  return (*in_brefs, *out_brefs)

def _resolve_core_info(core_axis: tuple[int | str, ...] | int | str | None):
  if core_axis is None:
    return None, None
  elif isinstance(core_axis, int):
    return num_programs(core_axis), program_id(core_axis)
  else:
    return jax.lax.axis_size(core_axis), jax.lax.axis_index(core_axis)

def _partition_grid(
    grid: tuple[int | jax.Array, ...],
    dimension_semantics: tuple[GridDimensionSemantics, ...] | None,
    num_cores: int | None = None,
    core_id: jax.Array | int | None = None,
) -> tuple[tuple[int | jax.Array, ...], tuple[int | jax.Array, ...]]:
  assert not ((num_cores is None) ^ (core_id is None)), (
      "Either both num_cores and core_id should be provided, or neither.")
  if num_cores is None or core_id is None:
    # We aren't partitioning the grid
    return grid, (0,) * len(grid)
  # Check that num_cores is statically known
  if not isinstance(num_cores, int):
    raise NotImplementedError(
        "Cannot partition grid over dynamic number of cores."
    )
  if num_cores == 1:
    # We aren't partitioning the grid
    return grid, (0,) * len(grid)

  # If dimension_semantics aren't provided, we assume it is all arbitrary.
  if dimension_semantics is None:
    dimension_semantics = (ARBITRARY,) * len(grid)
  if len(dimension_semantics) != len(grid):
    raise ValueError("dimension_semantics must be the same length as grid.")

  parallel_dimensions = {
      i for i, d in enumerate(dimension_semantics) if d == PARALLEL
  }
  # If there are no parallel dimensions, we can't partition the grid
  if not parallel_dimensions:
    # TODO(sharadmv): enable running kernel on just one core
    raise NotImplementedError(
        "Cannot partition over cores without parallel grid dimensions:"
        f" {dimension_semantics=}"
    )

  core_id = jnp.int32(core_id)
  # Try to find a divisible dimension to partition the grid on
  divisible_dimensions = {
      i
      for i in parallel_dimensions
      if isinstance(grid[i], int) and grid[i] % num_cores == 0
  }
  if divisible_dimensions:
    first_divisible_dimension, *_ = (
        i for i in range(len(dimension_semantics)) if i in divisible_dimensions
    )
    partitioned_dim_size = grid[first_divisible_dimension] // num_cores
    partitioned_dim_offset = core_id * partitioned_dim_size
    new_grid = jax_util.tuple_update(
        grid, first_divisible_dimension, partitioned_dim_size
    )
    offsets = jax_util.tuple_update(
        (0,) * len(grid),
        first_divisible_dimension,
        partitioned_dim_offset,
    )
    return new_grid, offsets

  # Separate the remaining dimensions into dynamic and static.
  dynamic_dims = [
      i
      for i in range(len(grid))
      if i in parallel_dimensions and not isinstance(grid[i], int)
  ]
  static_dims = [
      i
      for i in range(len(grid))
      if i in parallel_dimensions and isinstance(grid[i], int)
  ]

  if len(dynamic_dims) > 1:
    raise NotImplementedError(
        f"Cannot partition over multiple dynamic parallel dimensions: {grid=}"
    )

  if dynamic_dims and not static_dims:
    # Exactly one dynamic dimension and no static non-divisible dimensions
    partition_dimension = dynamic_dims[0]
  else:
    # No divisible static dimensions, so we can't evenly partition the grid.
    # Let's pick the largest dimension and try to divide it as evenly as
    # possible.
    # TODO(sharadmv): take the product of many nondivisible dimensions to
    # potentially divide it more evenly
    largest_parallel_dimension = max(grid[i] for i in static_dims)
    partition_dimension, *_ = (
        i for i in static_dims if grid[i] == largest_parallel_dimension
    )

  base_num_iters, rem = divmod(grid[partition_dimension], num_cores)
  # We have some remainder iterations that we need to assign somewhere. We
  # know that rem < num_cores, so we can assign one extra iteration to each
  # core except for the last (num_cores - rem).
  num_iters = jnp.where(
      core_id < rem,
      jnp.int32(base_num_iters + 1),
      jnp.int32(base_num_iters),
  )
  new_grid = jax_util.tuple_update(grid, partition_dimension, num_iters)
  # Ordinarily, we would compute the offset as:
  #   grid_offset = program_id(core_axis) * num_iters
  # However, since we have some cores that don't have an extra iteration, we
  # need to adjust the offset by `rem`.
  grid_offset = jnp.where(
      core_id < rem,
      core_id * num_iters,
      jnp.int32(core_id * base_num_iters + rem),
  )
  offsets = jax_util.tuple_update(
      (0,) * len(grid),
      partition_dimension,
      grid_offset,
  )
  return new_grid, offsets


def sync_copy(src: jax.Ref | BufferedRef, dst: jax.Ref | BufferedRef, indices):
  """Perform a synchronous copy from src to dst."""
  bref: BufferedRef
  hbm_ref: jax.Ref
  if isinstance(src, BufferedRef):
    bref = src
    if isinstance(dst, BufferedRef):
      raise ValueError("Only one of src or dst can be a BufferedRef.")
    hbm_ref = dst
    copy_in = False
  else:
    if not isinstance(dst, BufferedRef):
      raise ValueError("One of src or dst must be a BufferedRef.")
    bref = dst
    hbm_ref = src
    copy_in = True
  window_ref = bref.current_ref
  if not bref.is_trivial_windowing:
    hbm_slice = bref.get_dma_slice(_ref_to_value_aval(hbm_ref), indices)
    bref_slice = bref._to_window_slice(hbm_slice)
    hbm_ref = hbm_ref.at[hbm_slice]
    window_ref = window_ref.at[bref_slice]
  if copy_in:
    tpu_helpers.sync_copy(hbm_ref, window_ref)
  else:
    tpu_helpers.sync_copy(window_ref, hbm_ref)


@tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, eq=False)
class PipelineStep:
  """Positional context for a single pipeline body invocation.

  Attributes:
    index: Multi-dimensional grid indices for the current step, one per
      grid dimension.
    local_index: The linear iteration counter of the pipeline loop. If the
      grid is partitioned along some ``core_axis``, each core has its own
      independent local index over its partition of the grid.
  """
  index: tuple[jax.Array, ...]
  local_index: jax.Array


def _emit_pipeline(
    body,
    *,
    grid: tuple[int | jax.Array, ...],
    in_specs=(),
    out_specs=(),
    tiling: Tiling | None = None,
    dimension_semantics: tuple[GridDimensionSemantics, ...] | None = None,
    trace_scopes: bool = True,
    no_pipelining: bool = False,
    output_wait_read_only: bool = False,
    num_cores: int | None = None,
    core_id: jax.Array | int | None = None,
    _explicit_indices: bool = False,
):
  """Creates a function to emit a manual pallas pipeline.

  This has the same semantics as pallas_call but is meant to be called inside
  pallas_call for nesting grids. This is useful when you need to have separate
  windowing strategies for communication and computation.

  Args:
    body: pallas kernel to set up pipeline for.
    grid: a pallas grid definition.
    in_specs: input pallas block specs
    out_specs: output pallas block specs
    tiling: optional tiling to assume for the refs.
    dimension_semantics: optional tuple of GridDimensionSemantics (e.g. PARALLEL
      or ARBITRARY).
    trace_scopes: optional bool, indicates whether to annotate each region in
      the pipeline using named_scope.
    no_pipelining: If True, turns off pipelining and all copies will be made
      synchronous. This is useful for debugging multiple-buffering related bugs.
    output_wait_read_only: If True, output copies are only awaited for the read
      of their source buffer and their writes are fenced once at the end. This
      is for SparseCore push streams, whose write wait fences all streams.
    num_cores: If set, the number of cores to partition the grid over.
    core_id: If set, the core ID of the current core for partitioning the grid.
    _explicit_indices: If True, the body will receive the iteration indices as
      its first argument. This parameter is meant for internal use only.
  """

  if any(not isinstance(d, (int, jax.Array)) for d in grid):
    grid_types = tuple(type(d) for d in grid)
    raise ValueError(
        f"Grid must consist of Python integers and JAX Arrays: {grid_types}"
    )
  grid, grid_offsets = _partition_grid(grid, dimension_semantics,
                                       num_cores, core_id)

  num_steps = math.prod(grid)
  in_specs = _normalize_specs(in_specs)
  out_specs = _normalize_specs(out_specs)

  def pipeline(
      *refs: Any,
      scratches=None,
      allocations=None,
  ):
    """
    Run the pipeline.

    Args:
      *ref_args: a list of pallas refs (or more generally a list of pytrees of
        pallas refs)
      scratches: scratch buffers for the inner kernel
      allocations: a list of BufferedRefs, one corresponding to each ref
    """
    if scratches is None:
      scratches = ()
    if allocations is None:
      # run with inline scoped allocations
      return primitives.run_scoped(
          lambda allocations: pipeline(
              *refs,
              scratches=scratches,
              allocations=allocations,
          ),
          _make_pipeline_allocations(
              *refs,
              in_specs=in_specs,
              out_specs=out_specs,
              grid=grid,
              tiling=tiling,
          )
      )
    if isinstance(allocations, list):
      allocations = tuple(allocations)

    # When using async prefetch, we only allocate the input buffers, so we need
    # to allocate the output buffers here, if they are missing.
    if len(allocations) == len(in_specs):
      # Re-bind specs so that index maps use lowering invars instead of
      # closed-over tracers from the outer Python scope.
      allocations = map_brefs(
          lambda b, s: b.with_spec(s), allocations, in_specs
      )
      if len(refs) > len(in_specs):
        return primitives.run_scoped(
            lambda out_allocations: pipeline(
                *refs,
                scratches=scratches,
                allocations=(*allocations, *out_allocations),
            ),
            _make_pipeline_allocations(
                *refs[len(in_specs):],
                in_specs=(),
                out_specs=out_specs,
                grid=grid,
                tiling=tiling,
            ),
        )
    elif len(allocations) == len(in_specs) + len(out_specs):
      allocations = map_brefs(
          lambda b, s: b.with_spec(s), allocations, (*in_specs, *out_specs)
      )

    if output_wait_read_only:
      allocations = map_brefs(
          lambda b: dataclasses.replace(b, output_wait_read_only=True),
          allocations)

    alloc_brefs = jax.tree.leaves(
        allocations, is_leaf=lambda x: isinstance(x, BufferedRefBase)
    )
    max_buffer_count = max(
        (2, *(max(b.in_buffer_count, b.out_buffer_count)
              for b in alloc_brefs))
    )

    def make_scheduler(step, indices):
      return Scheduler(
          step,
          indices,
          grid,
          grid_offsets=grid_offsets,
          num_stages=max_buffer_count,
          trace_scopes=trace_scopes,
          _explicit_indices=_explicit_indices,
      )

    def loop_body(step, carry):
      unaliased_brefs, indices = carry
      indices = _filter_indices(indices, grid)
      scheduler = make_scheduler(step, indices)
      with scheduler.grid_env():
        # prepare any local VMEM aliases
        brefs = map_brefs(scheduler.alias_local_refs, unaliased_brefs, refs)
        # loop input handling phase
        brefs = map_brefs(scheduler.copy_in, brefs, refs)
        brefs = map_brefs(scheduler.wait_in, brefs, refs)

        # run the kernel!
        current_refs = map_brefs(lambda x: x.current_ref, brefs)
        with scheduler._named_scope("ep_run_kernel"):
          if _explicit_indices:
            pipeline_step = PipelineStep(
                tuple(jnp.asarray(i, jnp.int32) for i in scheduler.indices),
                scheduler.step,
            )
            body(pipeline_step, *current_refs, *scratches)
          else:
            body(*current_refs, *scratches)

        # loop output handling phase
        brefs = map_brefs(scheduler.copy_out, brefs, refs)
        brefs = map_brefs(scheduler.wait_out, brefs, refs)

        brefs = map_brefs(scheduler.advance_slots, brefs)
        # Unbind window_refs for VMEM-backed buffers. Without this
        # we will be returning TransformedRefs which are not valid
        # JAX types.
        brefs = map_brefs(scheduler.unalias_local_refs, brefs)
      return brefs, _next_index(indices, grid)

    if no_pipelining:
      # Debugging mode where all copies are synchronous.
      initial_indices = (jnp.int32(0),) * len(grid)
      brefs = map_brefs(lambda bref: bref.initialize_slots(), allocations)

      def _loop_body(step, carry):
        brefs, indices = carry
        indices = _filter_indices(indices, grid)
        scheduler = make_scheduler(step, indices)
        with scheduler.grid_env():
          # prepare any local VMEM aliases
          brefs = map_brefs(scheduler.alias_local_refs, brefs, refs)
          # loop input handling phase
          copy_in = lambda bref, ref: sync_copy(ref, bref, scheduler.indices)
          map_inputs(copy_in, brefs, refs)
          # run the kernel!
          current_refs = map_brefs(lambda x: x.current_ref, brefs)
          with scheduler._named_scope("ep_run_kernel"):
            if _explicit_indices:
              pipeline_step = PipelineStep(
                  tuple(jnp.asarray(i, jnp.int32) for i in scheduler.indices),
                  jnp.asarray(scheduler.step, jnp.int32),
              )
              body(pipeline_step, *current_refs, *scratches)
            else:
              body(*current_refs, *scratches)
          # loop output handling phase
          copy_out = lambda bref, ref: sync_copy(bref, ref, scheduler.indices)
          map_outputs(copy_out, brefs, refs)
        brefs = map_brefs(scheduler.unalias_local_refs, brefs)
        return brefs, _next_index(indices, grid)

      with config.mutable_array_checks(False):
        _fori_loop(
            0,
            num_steps,
            _loop_body,
            (brefs, initial_indices),
        )
    else:
      @when(num_steps > 0)
      def _():
        # pipeline prologue
        initial_indices = (jnp.int32(0),) * len(grid)
        scheduler = make_scheduler(0, initial_indices)
        brefs = map_brefs(lambda bref: bref.initialize_slots(), allocations)
        def _sync_copy_in(bref, ref):
          if (
              bref.is_trivial_windowing
              and bref.window_ref is not None
              and bref.prefetched_count < 1
          ):
            sync_copy(ref, bref, initial_indices)

        map_inputs(_sync_copy_in, brefs, refs)
        with scheduler.grid_env():
          # We issue num_stages-1 prefetch copies per buffer.
          # We iterate over steps in the outer loop because we want to
          # queue all iteration 0 prefetches before iteration 1, and so on.
          for step in range(scheduler.num_stages - 1):
            brefs = map_brefs(functools.partial(
                scheduler.initialize_step, step=step),
                brefs, refs)

        # pipeline loop
        with config.mutable_array_checks(False):
          brefs, next_indices = _fori_loop(
              0,
              num_steps,
              loop_body,
              (brefs, initial_indices),
          )

        # pipeline epilogue
        final_indices = _prev_index(next_indices, grid)
        scheduler = make_scheduler(num_steps - 1, final_indices)
        with scheduler.grid_env():
          for lag in range(scheduler.num_stages - 2, -1, -1):
            brefs = map_brefs(functools.partial(
                scheduler.finalize_step, lag=lag),
                brefs, refs)

        def _sync_copy_out(bref, ref):
          if bref.is_trivial_windowing and bref.window_ref is not None:
            sync_copy(bref, ref, initial_indices)

        map_outputs(_sync_copy_out, brefs, refs)

        if output_wait_read_only:  # Only the source reads were awaited so far.
          fence = lambda bref, ref: bref.wait_out_write(ref, final_indices)
          map_outputs(fence, brefs, refs)

  return pipeline


def _resolve_explicit_indices(
    explicit_indices: bool | None, *, warn: bool = True
) -> bool:
  if explicit_indices:
    return True
  # The user's frame is not at a fixed depth: the public wrappers call
  # emit_pipeline themselves.
  frame, stacklevel = sys._getframe(), 1
  while (
      not source_info_util.is_user_filename(frame.f_code.co_filename)
      and (outer := frame.f_back) is not None
  ):
    frame, stacklevel = outer, stacklevel + 1
  if (
      explicit_indices is None
      and config.pallas_tpu_pipeline_explicit_indices.value
  ):
    return not frame.f_code.co_filename.endswith(
        config.pallas_tpu_emit_pipeline_legacy_files
    )
  if warn:
    deprecations.warn(
        "jax-pallas-tpu-emit-pipeline-indices",
        "pltpu.emit_pipeline without _explicit_indices=True is deprecated. "
        "Pass it and use the pltpu.PipelineStep passed as the first body "
        "argument instead of pl.program_id.",
        stacklevel,
    )
  return False


def _with_explicit_indices_hint(body):
  @functools.wraps(body)
  def wrapper(*args):
    try:
      return body(*args)
    except TypeError as e:
      if callable(body):
        try:
          inspect.signature(body).bind(*args)
        except TypeError:
          note = (
              "pltpu.emit_pipeline passes a pltpu.PipelineStep as the first "
              "body argument. Use it instead of pl.program_id"
          )
          if not deprecations.is_accelerated(
              "jax-pallas-tpu-emit-pipeline-indices"
          ):
            note += (
                ", or temporarily enable the old behavior with"
                " _explicit_indices=False"
            )
          e.add_note(note + ".")
      raise

  return wrapper


def emit_pipeline_with_allocations(
    body,
    *,
    grid,
    in_specs=(),
    out_specs=(),
    _explicit_indices: bool | None = None,
):
  """Creates pallas pipeline and top-level allocation preparation functions.

  Args:
    body: pallas kernel to set up pipeline for.
    grid: a pallas grid definition.
    in_specs: input pallas block specs
    out_specs: output pallas block specs
    _explicit_indices: If True, the body receives a `PipelineStep` as its first
      argument instead of querying `program_id` from a grid environment.

  Returns:
    (emit_pipeline, make_allocations) function pair, where
      - emit_pipeline is the pallas pipeline function.
      - make_allocations is a function to create buffered refs for the inner
        pipeline that can be created at the top-level of a pallas call to be
        reused across multiple invocations of the inner pipeline.
  """
  make_allocations = functools.partial(_make_pipeline_allocations,
                    in_specs=in_specs,
                    out_specs=out_specs,
                    grid=grid)
  pipeline = emit_pipeline(
      body,
      grid=grid,
      in_specs=in_specs,
      out_specs=out_specs,
      _explicit_indices=_explicit_indices,
  )
  return pipeline, make_allocations


@tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class EmitPipelinePrimitiveArgs:
  all_index_map_consts: tuple[jax.Array, ...]
  dynamic_grid_spec: tuple[jax.Array, ...]
  core_id: jax.Array | None
  body_consts: tuple[jax.Array, ...]
  refs_flat: tuple[jax.Array | state.TransformedRef | state.AbstractRef, ...]
  allocations: Any | None = None

  @property
  def body_offset(self) -> int:
    """The offset to where the body args (consts and refs) start."""
    return (len(self.all_index_map_consts) + len(self.dynamic_grid_spec)
            + self.has_core_id)

  @property
  def refs_offset(self) -> int:
    """The offset to where the body refs start (past the consts)."""
    return self.body_offset + len(self.body_consts)

  @property
  def has_core_id(self) -> bool:
    return self.core_id is not None

def _zip_grid(dynamic_grid_spec, static_grid_spec):
  dynamic_it = iter(dynamic_grid_spec)
  return tuple(next(dynamic_it) if pallas_core.is_dynamic_dim(d) else d
              for d in static_grid_spec)


def _jaxpr_has_primitive(
    jaxpr: jax_core.Jaxpr, prim: jax_core.Primitive
) -> bool:
  return any(eqn.primitive is prim for eqn in jaxpr.eqns) or any(
      _jaxpr_has_primitive(sub, prim) for sub in jax_core.subjaxprs(jaxpr)
  )


def emit_pipeline(
    body,
    *,
    grid: tuple[int | jax.Array, ...],
    in_specs=(),
    out_specs=(),
    tiling: Tiling | None = None,
    core_axis: tuple[int, ...] | int | None = None,
    core_axis_name: tuple[str, ...] | str | None = None,
    dimension_semantics: tuple[GridDimensionSemantics, ...] | None = None,
    trace_scopes: bool = True,
    no_pipelining: bool = False,
    output_wait_read_only: bool = False,
    _explicit_indices: bool | None = None,
):
  _explicit_indices = _resolve_explicit_indices(_explicit_indices)
  if _explicit_indices:
    body = _with_explicit_indices_hint(body)
  in_specs = _normalize_specs(in_specs)
  out_specs = _normalize_specs(out_specs)

  if any(g <= 0 for g in grid if isinstance(g, int)):
    raise ValueError(
        f"All elements in the grid must be strictly positive, but got {grid=}"
    )

  if core_axis is not None and core_axis_name is not None:
    raise ValueError("Only one of `core_axis` or `core_axis_name` can be set.")
  core_axis_ = core_axis_name if core_axis is None else core_axis
  if dimension_semantics is None:
    dimension_semantics = (ARBITRARY,) * len(grid)

  num_in_specs = len(in_specs)

  def wrapped(*args, scratches=None, allocations=None, **kwargs):
    num_cores, core_id = _resolve_core_info(core_axis_)

    if allocations is not None and not in_specs and not out_specs:
      # Take the specs from the allocations. The pipeline needs input buffers
      # first, but `body` still receives its views in the caller's order.
      is_in = [
          all(b.buffer_type is BufferType.INPUT for b in bref_leaves(a))
          for a in allocations
      ]
      out_allocs, in_allocs = jax_util.partition_list(is_in, allocations)
      out_args, in_args = jax_util.partition_list(is_in, args)
      allocations, args = (*in_allocs, *out_allocs), (*in_args, *out_args)
      n = len(in_allocs)

      def body_(*body_args):
        k = int(_explicit_indices)
        prefix, in_views, out_views, rest = jax_util.split_list(
            body_args, [k, n, len(out_allocs)]
        )
        views = jax_util.merge_lists(is_in, out_views, in_views)
        return body(*prefix, *views, *rest)

      specs = map_brefs(lambda b: b.spec, allocations)
      in_specs_, in_refs = _filter_specs_and_refs(specs[:n], args[:n])
      out_specs_, out_refs = _filter_specs_and_refs(specs[n:], args[n:])
    else:
      body_ = body
      in_specs_, out_specs_ = in_specs, out_specs
      if allocations is not None:
        alloc_specs = map_brefs(lambda b: b.spec, tuple(allocations))
        specs = (*alloc_specs, *(*in_specs, *out_specs)[len(alloc_specs) :])
        in_specs_, out_specs_ = specs[:num_in_specs], specs[num_in_specs:]
      in_specs_, in_refs = _filter_specs_and_refs(
          in_specs_, args[:num_in_specs]
      )
      out_specs_, out_refs = _filter_specs_and_refs(
          out_specs_, args[num_in_specs:]
      )

    if not config.use_emit_pipeline_primitive.value:
      return _emit_pipeline(
          body_,
          grid=grid,
          in_specs=in_specs_,
          out_specs=out_specs_,
          tiling=tiling,
          dimension_semantics=dimension_semantics,
          trace_scopes=trace_scopes,
          no_pipelining=no_pipelining,
          output_wait_read_only=output_wait_read_only,
          _explicit_indices=_explicit_indices,
          num_cores=num_cores,
          core_id=core_id,
      )(
          *in_refs,
          *out_refs,
          scratches=scratches,
          allocations=allocations,
          **kwargs,
      )

    in_specs_flat, _ = tree_util.tree_flatten(in_specs_)
    out_specs_flat, _ = tree_util.tree_flatten(out_specs_)
    in_operands = _block_operands(in_specs_, in_refs)
    out_operands = _block_operands(out_specs_, out_refs)
    operands = (*in_operands, *out_operands)

    flat_alloc_brefs = bref_leaves(allocations)
    window_avals = [_window_aval(bref) for bref in flat_alloc_brefs]

    # Split the grid into static and dynamic parts the latter passed as args.
    avals = []
    for i, operand in enumerate(operands):
      bref = flat_alloc_brefs[i] if i < len(flat_alloc_brefs) else None
      refs = _operand_refs(operand)
      if len(refs) == 1:
        aval = _ref_to_value_aval(refs[0])
      elif bref is not None and window_avals[i] is not None:
        # There is no single array to window, so we only know the window dtype.
        (window_aval,) = _operand_refs(window_avals[i])
        aval = jax_core.ShapedArray((), window_aval.dtype)
      else:
        raise ValueError(
            "emit_pipeline operands with multiple refs must be copied by an"
            f" allocated BufferedRef, but got {len(refs)} refs for block spec"
            f" {(*in_specs_flat, *out_specs_flat)[i]}."
        )
      if (
          bref is not None
          and bref.block_shape is not None
          and len(bref.block_shape) != len(aval.shape)
      ):
        aval = jax_core.ShapedArray((1,) * len(bref.block_shape), aval.dtype)
      avals.append(aval)
    in_avals, out_avals = avals[: len(in_operands)], avals[len(in_operands) :]

    grid_spec = pallas_core.GridSpec(
        grid=grid, in_specs=in_specs_flat, out_specs=out_specs_flat)
    static_grid_spec, dynamic_grid_specs = (
        pallas_core.unzip_dynamic_grid_bounds(grid_spec))
    static_grid = static_grid_spec.grid
    # static_grid_spec is a fresh copy from unzip_dynamic_grid_bounds;
    # GridSpec's custom __init__ is incompatible with dataclasses.replace.
    if (num_cores or 1) > 1:
      if len(dimension_semantics) != len(static_grid):
        raise ValueError("dimension_semantics must be the same length as grid.")
      static_grid_spec.grid = tuple(  # pyrefly: ignore[bad-assignment]
          None if sem == PARALLEL else d
          for d, sem in zip(static_grid, dimension_semantics, strict=True)
      )

    # Mask any enclosing grid_env so index_map tracing falls through to the
    # inner pipeline's axis_frame() with deferred dynamic grid bounds.
    with pallas_core.grid_env(()):
      # TODO(rdyro): Move this method to pallas_core or vendor it here.
      _, grid_mapping = pallas_core.get_grid_mapping(
          static_grid_spec,
          in_avals,
          tree_util.tree_structure(tuple(in_avals)),
          [""] * len(in_avals),
          out_avals,
          tree_util.tree_structure(tuple(out_avals)),
          [""] * len(out_avals),
          allow_captured_consts=True,
      )
    grid_mapping = grid_mapping.replace(grid=static_grid)
    for bm in grid_mapping.block_mappings:
      if _jaxpr_has_primitive(
          bm.index_map_jaxpr.jaxpr, primitives.program_id_p
      ):
        raise ValueError(
            "pl.program_id() is not supported inside emit_pipeline BlockSpec"
            " index_map; use the index_map arguments instead."
        )

    # The body sees the allocated window buffer, or the default block buffer.
    kernel_args = []
    for bm, window_aval in itertools.zip_longest(
        grid_mapping.block_mappings, window_avals
    ):
      if window_aval is None:
        aval = bm.block_aval
        aval = aval.update(memory_space=_buffer_memory_space(aval.memory_space))
      else:
        aval = window_aval
      kernel_args.append(aval)

    # Trace the kernel body to a jaxpr. It gets one window per block spec.
    kernel_args = tree_util.tree_structure((*in_specs_, *out_specs_)).unflatten(
        kernel_args
    )
    flat_kernel_args, _ = tracing_registry.flatten(
        kernel_args, is_transformed_ref)
    # Ensure the get_grid_mapping didn't produce TransformedRefs for tracing.
    assert all(
        not isinstance(x, state.TransformedRef) for x in flat_kernel_args)

    scalar_aval: Any = jax_core.ShapedArray((), jnp.int32)
    ps_aval = PipelineStep(
        index=tuple([scalar_aval] * len(grid)),
        local_index=scalar_aval,
    )
    grid_sizes_aval = tuple([scalar_aval] * len(grid))
    kernel_args = ((ps_aval, grid_sizes_aval), *kernel_args)
    # Scratches are closed over and become `body_consts`.
    scratches = () if scratches is None else scratches

    def _trace_body(ps_and_grid, *b_args):
      ps, grid_sizes = ps_and_grid
      if _explicit_indices:
        return body_(ps, *b_args, *scratches)
      with pallas_core.grid_env([
          pallas_core.GridAxis(idx, d if isinstance(d, int) else size)
          for idx, size, d in zip(
              ps.index, grid_sizes, static_grid_spec.grid, strict=True
          )
      ]):
        return body_(*b_args, *scratches)

    with config._check_vma(False):
      body_fun_dbg = api_util.debug_info(
          "emit_pipeline body", _trace_body, kernel_args, {}
      )
      in_avals_ft = ft.flatten(
          (kernel_args, {}),
          is_leaf=is_transformed_ref,
          registry=tracing_registry,
      )
      # Ensure the get_grid_mapping didn't produce TransformedRefs for tracing.
      assert all(
          not isinstance(x, state.TransformedRef) for x in in_avals_ft.vals)
      body_jaxpr, out_avals_ft = pe.trace_to_jaxpr(
          _trace_body, in_avals_ft, debug_info=body_fun_dbg
      )
      if out_avals_ft.tree.num_leaves != 0:
        raise ValueError("The emit_pipeline body function must return None.")

    all_index_map_consts = tuple(itertools.chain.from_iterable(
        bm.index_map_jaxpr.consts for bm in grid_mapping.block_mappings))

    # `refs_tree` unflattens to one (pytree) operand per block mapping.
    refs_flat, refs_tree = tracing_registry.flatten(operands)
    prim_args = EmitPipelinePrimitiveArgs(
        all_index_map_consts=all_index_map_consts,
        dynamic_grid_spec=dynamic_grid_specs,
        core_id=core_id,
        body_consts=tuple(body_jaxpr.consts),
        refs_flat=tuple(refs_flat),
        allocations=allocations,
    )
    args_flat, args_tree = tracing_registry.flatten(prim_args)
    return emit_pipeline_p.bind(
        *args_flat,
        grid_mapping=grid_mapping,
        body_jaxpr=body_jaxpr,
        tiling=tiling,
        core_axis=core_axis,
        core_axis_name=core_axis_name,
        args_tree=args_tree,
        refs_tree=refs_tree,
        dimension_semantics=dimension_semantics,
        trace_scopes=trace_scopes,
        no_pipelining=no_pipelining,
        output_wait_read_only=output_wait_read_only,
        _explicit_indices=_explicit_indices,
        num_cores=num_cores,
    )

  return wrapped


emit_pipeline_p = jax_core.Primitive("emit_pipeline")
emit_pipeline_p.multiple_results = True

@emit_pipeline_p.def_effectful_abstract_eval
def _emit_pipeline_effectful_abstract_eval(
    *avals, body_jaxpr: jax_core.Jaxpr, args_tree, grid_mapping, refs_tree,
    _explicit_indices, **params
):
  del params
  all_args = args_tree.unflatten(avals)
  # Because we can have TransformedRefs as arguments to the body, but the flat
  # arguments are flattened Refs and transforms, we unflatten the positional
  # indices to be able to identify the indices of the Refs in the n-th operand.
  indices_flat = list(range(all_args.refs_offset,
                            all_args.refs_offset + len(all_args.refs_flat)))
  operands_idx = [_operand_refs(x) for x in refs_tree.unflatten(indices_flat)]
  # Helper to resolve the underlying AbstractRef index in `avals` for any leaf.
  get_ref_idx = lambda x: x.ref if isinstance(x, state.TransformedRef) else x
  flat_alloc_brefs = bref_leaves(all_args.allocations)

  out_effects: set[effects.Effect] = set()
  num_inputs = grid_mapping.num_inputs
  # Attach base ReadEffect / WriteEffect instances for the logical references.
  for i, operand_idx in enumerate(operands_idx):
    bref = flat_alloc_brefs[i] if i < len(flat_alloc_brefs) else None
    for x in operand_idx:
      ref_idx = get_ref_idx(x)
      if isinstance(avals[ref_idx], state.AbstractRef):
        if bref.is_input if bref is not None else i < num_inputs:
          out_effects.add(ReadEffect(ref_idx))
        if bref.is_output if bref is not None else i >= num_inputs:
          out_effects.add(WriteEffect(ref_idx))

  allocations_offset = all_args.refs_offset + len(all_args.refs_flat)
  for ref_idx in range(allocations_offset, len(avals)):
    if isinstance(avals[ref_idx], state.AbstractRef):
      out_effects.add(ReadEffect(ref_idx))
      out_effects.add(WriteEffect(ref_idx))

  # The body gets one window per operand.
  num_ps_leaves = len(body_jaxpr.invars) - len(operands_idx)

  # Propagate effects from `body_jaxpr`, mapping them to the correct indices in
  # `avals`.
  body_input_idx = {v: i for i, v in enumerate(
      (*body_jaxpr.constvars, *body_jaxpr.invars))}
  for e in body_jaxpr.effects:
    if not isinstance(e, effects.JaxprInputEffect):
      out_effects.add(e)
      continue
    input_idx = body_input_idx[e.input]
    if input_idx < len(body_jaxpr.constvars):
      const_offset = all_args.body_offset
      out_effects.add(e.replace(const_offset + input_idx))
    else:
      invar_idx = input_idx - len(body_jaxpr.constvars)
      if invar_idx < num_ps_leaves:
        continue
      ref_invar_idx = invar_idx - num_ps_leaves
      for x in operands_idx[ref_invar_idx]:
        ref_idx = get_ref_idx(x)
        if ref_invar_idx < num_inputs and isinstance(e, WriteEffect):
          # Writes to an input window only reach the source ref if the window
          # aliases it, i.e. no buffer is allocated (see `BufferedRef.create`).
          if ref_invar_idx < len(flat_alloc_brefs):
            bref = flat_alloc_brefs[ref_invar_idx]
            aliased = not (bref.is_buffered or bref.has_allocated_buffer)
          else:
            bm = grid_mapping.block_mappings[ref_invar_idx]
            aliased = _window_aliases_source(
                bm.block_aval.memory_space, avals[ref_idx].memory_space
            )
          if not aliased:
            continue
        out_effects.add(e.replace(ref_idx))
  return (), frozenset(out_effects)

# TODO(rdyro): Either generalize or merge with another primitive. This primitive
# performs an "eval jaxpr" operation, but is currently tailored to calling the
# pipeline body in the emit_pipeline primitive - it resolves TransformedRefs and
# binds the user grid indices to lowering.
# This primitive is specialized to resolve TransformedRefs passed as arguments
# and evaluate the body jaxpr with the resolved Refs because it assumes the body
# was traced "generically" with Refs. However, the emit_pipeline is allowed to
# pass in TransformedRefs as arguments to the body.
pipeline_body_p = jax_core.Primitive("pipeline_body")
pipeline_body_p.multiple_results = True

@pipeline_body_p.def_effectful_abstract_eval
def _pipeline_body_effectful_abstract_eval(
    *avals, jaxpr, in_tree, num_inputs, _explicit_indices=False, **params
):
  del params
  # Because `avals` are grid indices, body constants, and flattened
  # TransformedRefs as arguments, we unflatten a flat index list to be able to
  # identify the index of an n-th Ref from a positional index.
  indices_flat = list(range(len(avals)))
  _, consts_idx, refs_idx = in_tree.unflatten(indices_flat)
  flat_refs_idx, _ = tracing_registry.flatten(refs_idx, is_transformed_ref)
  num_ps_leaves = len(jaxpr.invars) - len(flat_refs_idx)
  flat_consts_idx, _ = tracing_registry.flatten(consts_idx)
  # Helper to resolve the underlying AbstractRef index in `avals` for any leaf.
  get_ref_idx = lambda x: x.ref if isinstance(x, state.TransformedRef) else x

  out_effects: set[effects.Effect] = set()
  # Attach base ReadEffect / WriteEffect instances for the logical references.
  for i, x in enumerate(flat_refs_idx):
    ref_idx = get_ref_idx(x)
    if isinstance(avals[ref_idx], state.AbstractRef):
      out_effects.add(ReadEffect(ref_idx) if i < num_inputs else WriteEffect(ref_idx))
  # Propagate effects from `jaxpr`, mapping them to the correct indices in `avals`.
  jaxpr_input_idx = {v: i for i, v in enumerate(
      (*jaxpr.constvars, *jaxpr.invars))}
  for e in jaxpr.effects:
    if not isinstance(e, effects.JaxprInputEffect):
      out_effects.add(e)
      continue
    input_idx = jaxpr_input_idx[e.input]
    if input_idx < len(jaxpr.constvars):
      out_effects.add(e.replace(flat_consts_idx[input_idx]))
    else:
      invar_idx = input_idx - len(jaxpr.constvars)
      if invar_idx < num_ps_leaves:
        continue
      ref_invar_idx = invar_idx - num_ps_leaves
      ref_idx = get_ref_idx(flat_refs_idx[ref_invar_idx])
      out_effects.add(e.replace(ref_idx))
  return (), frozenset(out_effects)


# TODO(rdyro): Both primitives require both memory pipeline and core grid
# information which the caching doesn't support yet.
_uncacheable_primitives.add(pipeline_body_p)
_uncacheable_primitives.add(emit_pipeline_p)

def _emit_pipeline_physicalize_rule(
    ctx, *args_flat, body_jaxpr: jax_core.Jaxpr, args_tree, grid_mapping, refs_tree,
    **params
):
  del ctx
  all_args: EmitPipelinePrimitiveArgs = args_tree.unflatten(args_flat)
  with config._check_vma(False):
    new_closed = fusible_dtype.physicalize_closed_jaxpr(
        body_jaxpr.with_consts(all_args.body_consts)
    )
  new_args = dataclasses.replace(
      all_args, body_consts=tuple(new_closed.consts)
  )
  new_args_flat, new_args_tree = tracing_registry.flatten(new_args)
  return emit_pipeline_p.bind(*new_args_flat,
                              body_jaxpr=new_closed.jaxpr,
                              grid_mapping=grid_mapping,
                              args_tree=new_args_tree,
                              refs_tree=refs_tree,
                              **params)


fusible_dtype._physicalize_rules[emit_pipeline_p] = (
    _emit_pipeline_physicalize_rule)


@register_lowering_rule(pipeline_body_p, kernel_types=[*tpu_core.CoreType])
def _pipeline_body_lowering_rule(ctx, *args_flat, jaxpr, in_tree, **_):
  # TODO(rdyro): This function is a near duplicate of _jaxpr_call_lowering_rule
  # from sc_lowering.py, we should factor out and unify the two.
  (ps, body_consts, refs) = in_tree.unflatten(args_flat)
  _, _, refs_avals = in_tree.unflatten(ctx.avals_in)
  (_, body_const_shapes, refs_shapes) = in_tree.unflatten(
      ctx.block_shapes)
  ps_flat = tree_util.tree_leaves(ps)
  ps_block_shapes = [()] * len(ps_flat)
  # manually resolve the transformed refs
  if refs:
    resolved_refs, resolved_ref_shapes = zip(
        *(
            _transform_ref(
                ref,
                ref_aval,
                ref_shape,
                kernel_type=ctx.lowering_context.kernel_type,
            )
            for ref, ref_aval, ref_shape in zip(
                refs, refs_avals, refs_shapes, strict=True
            )
        ),
        strict=True,
    )
  else:
    resolved_refs, resolved_ref_shapes = (), ()

  lowering_context = ctx.lowering_context.replace(
      block_shapes=(*body_const_shapes, *ps_block_shapes, *resolved_ref_shapes),
  )
  # Lift the constants out of the jaxpr, disabling checks to avoid a redundant
  # re-checking of jaxpr, like its grid and sharding information.
  with config.enable_checks(False):
    jaxpr = pe.convert_constvars_jaxpr(jaxpr)
  assert len(jaxpr.invars) == len(lowering_context.block_shapes)
  return jaxpr_subcomp(
      lowering_context, jaxpr, *body_consts, *ps_flat, *resolved_refs
  )


def _pipeline_body_is_high(*avals, jaxpr, **_):
  del avals
  return jaxpr.is_high


pipeline_body_p.is_high = _pipeline_body_is_high


def pipeline_body_discharge_rule(
    ctx: state_discharge.DischargeContext,
    *invals,
    jaxpr: jax_core.Jaxpr,
    in_tree,
    num_inputs: int,
    **params,
):
  del params
  ps, body_consts, refs = in_tree.unflatten(invals)
  _, consts_should, refs_should = in_tree.unflatten(ctx.should_discharge)

  ps_flat, _ = tree_util.tree_flatten(ps)
  body_in_args = [*body_consts, *ps_flat]
  body_should_discharge = [
      *consts_should,
      *([False] * len(ps_flat)),
  ]

  for ref, ref_sh in zip(refs, refs_should, strict=True):
    if tpu_primitives._get_ref(ref_sh):
      base, transforms = tpu_primitives._get_ref_and_transforms(ref)
      body_should_discharge.append(True)
      body_in_args.append(state_discharge.transform_array(base, transforms))
    elif isinstance(ref, state.TransformedRef):
      # TransformedRefs cannot be abstractified as undischarged jaxpr invars.
      body_should_discharge.append(True)
      body_in_args.append(ref[...])
    else:
      body_should_discharge.append(False)
      body_in_args.append(ref)

  with config.enable_checks(False):
    open_jaxpr = pe.convert_constvars_jaxpr(jaxpr)
  phys_jaxpr, phys_consts = hlo_interpreter.resolve_physical_types(
      open_jaxpr, ()
  )
  discharged_body_closed = state_discharge.discharge_state(
      phys_jaxpr.with_consts(phys_consts),
      should_discharge=tuple(body_should_discharge),
      strip_memory_space=ctx.strip_memory_space,
  )
  out = jax_core.eval_jaxpr(
      discharged_body_closed.jaxpr,
      discharged_body_closed.consts,
      *body_in_args,
  )

  num_outvars = len(open_jaxpr.outvars)
  ans = out[:num_outvars]
  updated_slices = iter(out[num_outvars:])

  new_bases = [next(updated_slices) for c_sh in consts_should if c_sh]
  for i, (ref, ref_sh) in enumerate(zip(refs, refs_should, strict=True)):
    if tpu_primitives._get_ref(ref_sh):
      base, transforms = tpu_primitives._get_ref_and_transforms(ref)
      _, new_base = state_discharge.transform_swap_array(
          base, transforms, next(updated_slices)
      )
      new_bases.append(new_base)
    elif isinstance(ref, state.TransformedRef):
      updated_val = next(updated_slices)
      if i >= num_inputs:
        ref[...] = updated_val

  new_bases_iter = iter(new_bases)
  new_invals = [
      next(new_bases_iter) if should else None
      for should in ctx.should_discharge
  ]
  return new_invals, ans


state_discharge.register_discharge_rule(pipeline_body_p)(
    pipeline_body_discharge_rule
)


def _rebind_grid_mapping_consts(
    grid_mapping: pallas_core.GridMapping, all_index_map_consts: Sequence[Any]
) -> pallas_core.GridMapping:
  counts = [
      len(bm.index_map_jaxpr.consts) for bm in grid_mapping.block_mappings
  ]
  consts_per_bm = jax_util.split_list_checked(all_index_map_consts, counts)
  return dataclasses.replace(
      grid_mapping,
      block_mappings=tuple(
          bm.replace(index_map_jaxpr=bm.index_map_jaxpr.with_consts(consts))
          for bm, consts in zip(
              grid_mapping.block_mappings, consts_per_bm, strict=True
          )
      ),
  )


def emit_pipeline_to_jaxpr(
    avals_in,
    *,
    grid_mapping,
    grid_names,
    grid_sizes,
    body_jaxpr,
    args_tree,
    refs_tree,
    num_cores,
    dimension_semantics,
    core_axis=None,
    core_axis_name=None,
    _explicit_indices=False,
    **params,
) -> jax_core.Jaxpr:
  del core_axis, core_axis_name

  def wrapped_pipeline_fun(*all_args, grid_mapping=grid_mapping):
    all_args = args_tree.unflatten(all_args)
    grid_mapping = _rebind_grid_mapping_consts(
        grid_mapping, all_args.all_index_map_consts
    )

    operands = refs_tree.unflatten(all_args.refs_flat)
    grid = _zip_grid(all_args.dynamic_grid_spec, grid_mapping.grid)
    local_grid, _ = _partition_grid(
        grid, dimension_semantics, num_cores, all_args.core_id
    )
    local_user_grid = tuple(
        d
        for i, d in enumerate(local_grid)
        if i not in grid_mapping.vmapped_dims
    )
    local_grid_sizes = tuple(jnp.asarray(d, jnp.int32) for d in local_user_grid)

    in_specs = [
        bm.to_block_spec()
        for bm in grid_mapping.block_mappings[:grid_mapping.num_inputs]]
    out_specs = [
        bm.to_block_spec()
        for bm in grid_mapping.block_mappings[grid_mapping.num_inputs:]]

    def new_body(ps: PipelineStep, *args):
      original_indices = tuple(
          idx for i, idx in enumerate(ps.index)
          if i not in grid_mapping.vmapped_dims)
      ps = dataclasses.replace(ps, index=original_indices)
      if any(len(jax.tree.leaves(a)) != 1 for a in args):
        raise ValueError(
            "PyTree window views must have one leaf per source ref."
        )
      args = tuple(jax.tree.leaves(args))
      indices_consts_args = (
          (ps, local_grid_sizes),
          all_args.body_consts,
          args,
      )
      args_flat, args_tree = tracing_registry.flatten(indices_consts_args)
      return pipeline_body_p.bind(
          *args_flat,
          jaxpr=body_jaxpr,
          in_tree=args_tree,
          num_inputs=grid_mapping.num_inputs,
      )

    # re-create the pallas core grid env
    names = (None,) * len(grid_sizes) if grid_names is None else grid_names
    axis_env_ctx = jax_core.extend_axis_env_nd([
        (name, size)
        for name, size in zip(names, grid_sizes, strict=True)
        if name is not None and isinstance(size, int)
    ])
    index_map_grid_env = (
        contextlib.nullcontext()
        if _explicit_indices
        else pallas_core.grid_env([
            pallas_core.GridAxis(
                jnp.int32(0), d  # pyrefly: ignore[bad-argument-type]
            )
            for d in local_grid_sizes
        ])
    )

    # run the actual pipeline function
    allocations = (
        tuple(jax.tree.leaves(all_args.allocations,
                              is_leaf=lambda x: isinstance(x, BufferedRefBase)))
        if all_args.allocations is not None else None
    )
    with axis_env_ctx, index_map_grid_env:
      pipeline_fun = _emit_pipeline(
          new_body, grid=grid, in_specs=in_specs, out_specs=out_specs,
          num_cores=num_cores, core_id=all_args.core_id,
          dimension_semantics=dimension_semantics, _explicit_indices=True,
          **params)
      pipeline_fun(*operands, allocations=allocations)
    return ()

  dbg = api_util.debug_info(
      "emit_pipeline_lowering", wrapped_pipeline_fun, avals_in, {}
  )
  in_avals_ft = ft.flatten_args(*avals_in)
  with config.mutable_array_checks(False):
    closed_jaxpr, _ = pe.trace_to_jaxpr_nocache(
        wrapped_pipeline_fun, in_avals_ft, debug_info=dbg
    )
  return closed_jaxpr


@register_lowering_rule(emit_pipeline_p, kernel_types=[*tpu_core.CoreType])
def _emit_pipeline_lowering_rule(
    ctx, *args_flat, grid_mapping, body_jaxpr, args_tree, refs_tree, num_cores,
    dimension_semantics, core_axis, core_axis_name, _explicit_indices, **params
):
  jaxpr = emit_pipeline_to_jaxpr(
      ctx.avals_in,
      grid_mapping=grid_mapping,
      grid_names=ctx.lowering_context.grid_names,
      grid_sizes=ctx.lowering_context.grid_sizes,
      body_jaxpr=body_jaxpr,
      args_tree=args_tree,
      refs_tree=refs_tree,
      num_cores=num_cores,
      dimension_semantics=dimension_semantics,
      core_axis=core_axis,
      core_axis_name=core_axis_name,
      _explicit_indices=_explicit_indices,
      **params,
  )
  assert not jaxpr.consts and not jaxpr.constvars, (
      f"wrapped_pipeline_fun should not close over JAX constants, but found: "
      f"{jaxpr.consts=} {jaxpr.constvars=}"
  )

  lowering_context = ctx.lowering_context.replace(
      block_shapes=ctx.block_shapes,
  )

  assert len(jaxpr.invars) == len(lowering_context.block_shapes)
  return jaxpr_subcomp(lowering_context, jaxpr, *args_flat)

def _emit_pipeline_is_high(*avals, body_jaxpr, grid_mapping, args_tree, **_):
  # Check that the index_maps jaxpr or consts are not high.
  if any(
      bm.index_map_jaxpr.is_high for bm in grid_mapping.block_mappings
  ) or any(
      any(jax_core.typeof(c).is_high for c in bm.index_map_jaxpr.consts)
      for bm in grid_mapping.block_mappings
  ):
    raise NotImplementedError("Grid mapping with hijax index maps are not"
                              f" currently supported. Got {grid_mapping=}")

  return (body_jaxpr.is_high
          or any(bm.block_aval.inner_aval.is_high
                 for bm in grid_mapping.block_mappings))

emit_pipeline_p.is_high = _emit_pipeline_is_high


def _emit_pipeline_to_lojax(
    *args_flat, body_jaxpr, grid_mapping, args_tree, refs_tree, **params
):
  all_args: EmitPipelinePrimitiveArgs = args_tree.unflatten(args_flat)
  closed_hi_jaxpr = body_jaxpr.with_consts(all_args.body_consts)
  with config._check_vma(False):
    closed_lo_jaxpr = pe.lower_jaxpr2(closed_hi_jaxpr)

  lo_operands = []
  for operand in refs_tree.unflatten(all_args.refs_flat):
    leaves, tree = tracing_registry.flatten(operand)
    lo_leaves = [jax.typeof(x).lower_val(x) for x in leaves]
    if len(_operand_refs(operand)) == 1:
      # A hi ref lowers to several lo refs, each windowed by its own lo block
      # mapping (see `GridMapping.to_lojax`).
      lo_operands.extend(_operand_refs(tree.unflatten(lo_leaves)))
    elif all(len(lo) == 1 for lo in lo_leaves):
      lo_operands.append(tree.unflatten([lo for lo, in lo_leaves]))
    else:
      raise NotImplementedError(
          "emit_pipeline operands with multiple refs cannot contain hi refs."
      )
  lo_flat_refs, new_refs_tree = tracing_registry.flatten(
      tuple(lo_operands), is_transformed_ref
  )
  grid_mapping = _rebind_grid_mapping_consts(
      grid_mapping, all_args.all_index_map_consts
  )
  # Mask enclosing grid_env while re-tracing index_maps with dynamic grid dims.
  with pallas_core.grid_env(()):
    lo_grid_mapping = (
        grid_mapping.replace(
            grid=(pallas_core.dynamic_grid_dim,) * len(grid_mapping.grid)
        )
        .to_lojax()
        .replace(grid=grid_mapping.grid)
    )

  lo_index_map_consts = tuple(
      itertools.chain.from_iterable(
          bm.index_map_jaxpr.consts for bm in lo_grid_mapping.block_mappings
      )
  )
  new_prim_args = dataclasses.replace(
      all_args,
      all_index_map_consts=lo_index_map_consts,
      body_consts=tuple(closed_lo_jaxpr.consts),
      refs_flat=tuple(lo_flat_refs),
  )
  new_args_flat, new_args_tree = tracing_registry.flatten(new_prim_args)
  return emit_pipeline_p.bind(
      *new_args_flat,
      body_jaxpr=closed_lo_jaxpr,
      grid_mapping=lo_grid_mapping,
      args_tree=new_args_tree,
      refs_tree=new_refs_tree,
      **params,
  )

emit_pipeline_p.to_lojax = _emit_pipeline_to_lojax


def _emit_pipeline_batching_rule(
    axis_data, args_flat, dims, *, grid_mapping, dimension_semantics, args_tree,
    **params
):
  dimension_semantics = (PARALLEL,) + dimension_semantics
  all_args: EmitPipelinePrimitiveArgs = args_tree.unflatten(args_flat)

  _, dynamic_dims, _, _, flat_ref_dims, alloc_dims = jax_util.split_list(dims, [
      len(all_args.all_index_map_consts),
      len(all_args.dynamic_grid_spec),
      int(all_args.has_core_id),
      len(all_args.body_consts),
      len(all_args.refs_flat)])

  if any(d is not None for d in alloc_dims):
    raise NotImplementedError(
        "Batching over custom allocations is not supported yet."
    )

  operands = params["refs_tree"].unflatten(all_args.refs_flat)
  if any(len(_operand_refs(operand)) != 1 for operand in operands):
    raise NotImplementedError(
        "Batching emit_pipeline operands with multiple refs is not supported"
        " yet."
    )

  batch_size = axis_data.size

  if any(d is not None for d in dynamic_dims):
    raise NotImplementedError(
      "Batching over dynamic grid values is not supported yet.")

  grid_mapping = _rebind_grid_mapping_consts(
      grid_mapping, all_args.all_index_map_consts
  )
  dynamic_grid_mapping = grid_mapping.replace(
      grid=(pallas_core.dynamic_grid_dim,) * len(grid_mapping.grid)
  )
  # Mask any enclosing grid_env while re-tracing batched index_maps.
  with pallas_core.grid_env(()):
    batched_block_mappings = tuple(
        map(
            functools.partial(
                _batch_block_mapping, dynamic_grid_mapping, batch_size
            ),
            map(_ref_to_value_aval, all_args.refs_flat),
            flat_ref_dims,
            grid_mapping.block_mappings,
        )
    )

  index_map_tree_args, index_map_tree_kwargs = (
      grid_mapping.index_map_tree.unflatten(grid_mapping.index_map_avals))
  assert not index_map_tree_kwargs
  batched_index_map_args = (
      pallas_core.index_map_grid_aval, *index_map_tree_args)
  batched_index_map_avals, batched_index_map_tree = tree_util.tree_flatten(
      (batched_index_map_args, {}))

  axis_size_is_dynamic = not isinstance(batch_size, int)
  new_grid_dim = (pallas_core.dynamic_grid_dim
                  if axis_size_is_dynamic else batch_size)

  batched_grid_mapping = grid_mapping.replace(
      grid=(new_grid_dim, *grid_mapping.grid),
      block_mappings=tuple(batched_block_mappings),
      index_map_avals=tuple(batched_index_map_avals),
      index_map_tree=batched_index_map_tree,
      vmapped_dims=(0,) + tuple(a + 1 for a in grid_mapping.vmapped_dims),
  )

  emit_pipeline_p.bind(
      *args_flat, grid_mapping=batched_grid_mapping, args_tree=args_tree,
      dimension_semantics=dimension_semantics, **params)
  return (), ()

batching.fancy_primitive_batchers[emit_pipeline_p] = (
    _emit_pipeline_batching_rule)


def _emit_pipeline_discharge_rule(
    ctx: state_discharge.DischargeContext,
    *args_flat,
    grid_mapping,
    **params,
):
  closed_jaxpr = emit_pipeline_to_jaxpr(
      ctx.in_avals,
      grid_mapping=grid_mapping,
      grid_names=grid_mapping.grid_names,
      grid_sizes=grid_mapping.grid,
      **params,
  )
  phys_jaxpr, phys_consts = hlo_interpreter.resolve_physical_types(
      closed_jaxpr.jaxpr, closed_jaxpr.consts
  )
  discharged = state_discharge.discharge_state(
      phys_jaxpr.with_consts(phys_consts),
      should_discharge=tuple(ctx.should_discharge),
      strip_memory_space=ctx.strip_memory_space,
  )
  ref_vals = iter(
      jax_core.eval_jaxpr(discharged.jaxpr, discharged.consts, *args_flat)
  )
  new_invals = [
      next(ref_vals) if should else None for should in ctx.should_discharge
  ]
  return new_invals, ()


state_discharge.register_discharge_rule(emit_pipeline_p)(
    _emit_pipeline_discharge_rule
)
