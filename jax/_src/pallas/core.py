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

"""Module for pallas-core functionality."""

from __future__ import annotations

import collections
from collections.abc import Callable, Generator, Hashable, Iterable, Mapping, Sequence, Set
import contextlib
import copy
import dataclasses
import enum
import functools
import itertools
import threading
from typing import Any, ClassVar, Protocol, runtime_checkable

from jax._src import api_util
from jax._src import checkify
from jax._src import config
from jax._src import core as jax_core
from jax._src import dtypes
from jax._src import effects
from jax._src import flattree as ft
from jax._src import hijax
from jax._src import lax
from jax._src import numpy as jnp
from jax._src import pretty_printer as pp
from jax._src import state
from jax._src import tree
from jax._src import tree_util
from jax._src import typing as jax_typing
from jax._src import util
from jax._src.api import jit
from jax._src.export._export import export
from jax._src.interpreters import partial_eval as pe
from jax._src.state import discharge as state_discharge
from jax._src.state import indexing
from jax._src.state import types as state_types
from jax._src.state.types import TransformedRef

try:
  import jax._src.pallas.mosaic.interpret.params as mosaic_tpu_interpret  # pyrefly: ignore[missing-import]
except ImportError:
  mosaic_tpu_interpret = None

try:
  import jax._src.pallas.mosaic_gpu.interpret.params as mosaic_gpu_interpret  # pyrefly: ignore[missing-import]
except ImportError:
  mosaic_gpu_interpret = None

split_list = util.split_list
map, unsafe_map = util.safe_map, map
zip, unsafe_zip = util.safe_zip, zip


class DynamicGridDim:
  def __repr__(self):
    return "DynamicGridDim"
dynamic_grid_dim = DynamicGridDim()


partial = functools.partial
GridElement = int | jax_typing.Array
GridName = Hashable
GridNames = tuple[Hashable, ...] | None
NamedGrid = tuple[tuple[GridName, int], ...]
TupleGrid = tuple[GridElement, ...]
Grid = NamedGrid | TupleGrid
StaticGrid = tuple[int, ...]
GridMappingGrid = tuple[int | DynamicGridDim, ...]
OriginStr = str  # The origin of a block spec, e.g. input[2]["field"]

# Datatype for semaphore values in interpret mode.
# For now, we choose a relatively uncommon datatype (i16) so it is more easily
# identifiable in kernels.
# TODO(justinfu): Handle semaphores with a custom extended dtype.
SEMAPHORE_INTERPRET_DTYPE = jnp.int16
SEMAPHORE_MAX_VALUE = jnp.iinfo(SEMAPHORE_INTERPRET_DTYPE).max

class AbstractSemaphoreTyRules:
  allow_conversion: bool = True

  @staticmethod
  def pallas_interpret_element_aval(_) -> jax_core.ShapedArray:
    return jax_core.ShapedArray((), SEMAPHORE_INTERPRET_DTYPE)

  @staticmethod
  def physical_element_aval(_) -> jax_core.ShapedArray:
    return jax_core.ShapedArray((), jnp.int32)

# TODO(sharadmv): implement dtype rules for AbstractSemaphoreTy
class AbstractSemaphoreTy(dtypes.ExtendedDType):
  name: str
  _rules = AbstractSemaphoreTyRules

  def __repr__(self) -> str:
    return self.name

  def __eq__(self, other):
    return self.__class__ == other.__class__

  def __hash__(self) -> int:
    return hash(self.__class__)

class semaphore_dtype(dtypes.extended):
  """Common dtype for all kinds of semaphore dtypes.

  This is an abstract class that should never be instantiated, but rather
  exists for the sake of ``jnp.issubdtype``.
  """

class semaphore(semaphore_dtype):
  """Regular semaphore dtype.

  Like its superclass, this class should never be instantiated.
  """

class Semaphore(AbstractSemaphoreTy):
  name = "semaphore"
  type = semaphore

class barrier_semaphore(semaphore_dtype):
  """Barrier semaphore dtype.

  Like its superclass, this class should never be instantiated.
  """

class BarrierSemaphore(AbstractSemaphoreTy):
  name = "barrier_semaphore"
  type = barrier_semaphore

@runtime_checkable
class CompilerParams(Protocol):
  """Base class for compiler parameters."""
  # Subclasses must be dataclasses.
  __dataclass_fields__: ClassVar[dict[str, dataclasses.Field[Any]]]


enable_debug_checks = config.jax_pallas_enable_debug_checks


def debug_checks_enabled() -> bool:
  """Returns runtime checks are enabled."""
  return config.jax_pallas_enable_debug_checks.value


enable_poison_buffers = config.jax_pallas_poison_buffers


def poison_buffers_enabled() -> bool:
  """Returns whether Pallas buffer poisoning is enabled."""
  return config.jax_pallas_poison_buffers.value


def debug_check(condition, message):
  """Check the condition if
  :func:`~jax.pallas.enable_debug_checks` is set, otherwise
  do nothing.
  """
  return checkify.debug_check(condition, message)


_backend_lowering_rules = {}


def register_lowering_rule(params_cls, rule, platform: str):
  _backend_lowering_rules[params_cls] = (rule, platform)


def get_lowering_rule(params_cls, expected_platform: str):
  rule_info = _backend_lowering_rules.get(params_cls)
  if rule_info is None:
    return None
  rule, platform = rule_info
  if platform != expected_platform:
    raise ValueError(
        f"Compiler params for platform {platform} cannot be used for"
        f" {expected_platform} lowering."
    )
  return rule


@enum.unique
class RevisitMode(enum.Enum):
  """Specifies whether an output buffer supports revisiting.

  By default, buffers can only be safely revisited at the next iteration
  (immediate revisiting). If revisited at any other iteration, the buffer state
  should be considered undefined.

  If revisiting at any arbitrary iteration is required, use RevisitMode.ANY.
  This will insert additional DMAs as needed to restore the buffer state.

  Input buffers ignore revisit mode: as inputs read data from memory, their
  buffers state is correct regardless of revisit order.
  """

  IMMEDIATE = "immediate"
  ANY = "any"


@dataclasses.dataclass(frozen=True)
class Buffered:
  """Specifies how a block should be buffered for a pipeline.

  Attributes:
    buffer_count: The number of buffers to use for multiple buffering. For
      input_output buffers, an int ``n`` means ``(n, 1)``: ``n``-deep input
      prefetch with synchronous output writeback; pass an
      ``(in_buffer_count, out_buffer_count)`` pair to also buffer outputs
      (allocating ``in + out - 1`` slots). Only emit_pipeline input_output
      BufferedRefs accept a pair.
    use_lookahead: optional bool, indicates whether to use lookahead on the
      buffer. Enabling lookahead allows the pipeline to begin fetching the next
      changed block as soon as a slot is available, no matter how many
      iterations ahead that block is.
    revisit: optional RevisitMode, determines how revisiting the same output
      block at different iterations is handled. RevisitMode.IMMEDIATE is the
      default for outputs. In this mode, the same block can only be revisited in
      subsequent kernel invocations. Once another block is visited, the old one
      should not be visited again. RevisitMode.ANY relaxes this restriction, at
      a cost of addition DMAs. Input blocks ignore this field and can be visited
      at any iteration, as they read the state from memory in any case.
    prefetched_count: optional int, the number of slots in the window buffer
      that have been pre-populated before entering the pipeline. If > 0, the
      pipeline expects the pre-populated buffer to be passed in via allocations
      and will skip internal allocation.
  """
  buffer_count: int | tuple[int, int]
  use_lookahead: bool = False
  revisit: RevisitMode | None = None
  prefetched_count: int = 0

  def __post_init__(self):
    if self.use_lookahead:
      bc = self.buffer_count
      in_count = bc[0] if isinstance(bc, tuple) and len(bc) == 2 else bc
      if isinstance(in_count, int) and in_count < 2:
        raise ValueError(
            "use_lookahead=True requires input buffer_count >= 2, got"
            f" buffer_count={bc!r}."
        )


@dataclasses.dataclass(frozen=True)
class MemoryRef:
  """Like jax.ShapeDtypeStruct but with memory spaces."""
  inner_aval: jax_core.AbstractValue
  # TODO(b/368122763): Unify memory space types across backends
  memory_space: Any

  def get_array_aval(self) -> jax_core.ShapedArray:
    if not isinstance(self.inner_aval, jax_core.ShapedArray):
      raise ValueError(
          f"MemoryRef type must be a ShapedArray, got {type(self.inner_aval)}")
    dtype = self.inner_aval.dtype
    if not isinstance(dtype, (jnp.dtype, dtypes.ExtendedDType)):
      dtype = jnp.dtype(dtype)
    return self.inner_aval.update(dtype=dtype, memory_space=self.memory_space)

  def get_ref_aval(self) -> state.AbstractRef:
    return state.AbstractRef(self.inner_aval, self.memory_space)

  @property
  def dtype(self):
    return self.inner_aval.dtype  # pyrefly: ignore[missing-attribute]

  @property
  def shape(self):
    return self.inner_aval.shape  # pyrefly: ignore[missing-attribute]

  def __lt__(self, other):
    return (self.shape, self.dtype, self.memory_space) < (
        other.shape, other.dtype, other.memory_space)


class MemorySpace(enum.Enum):
  """Logical, device-agnostic memory spaces.

  Each memory space will be translated to a device-specific memory
  type during lowering.
  """
  ANY = "any"  # Unrestricted memory space (usually HBM)
  DEFAULT = "default"  # Default memory space (decided by backend)
  ERROR = "error"  # Memory space for checkify errors.
  INDEX = "index"  # Memory space for scalar prefetch arguments.
  KEY = "key"  # Memory space for PRNG keys.

  @property
  def memory_kind(self) -> str:
    return "device"

  def from_type(self, type: jax_core.AbstractValue) -> MemoryRef:
    return MemoryRef(type, memory_space=self)

  def __call__(self, shape: tuple[int, ...], dtype: jax_typing.DTypeLike):
    # A convenience function for constructing MemoryRef types of ShapedArrays.
    return self.from_type(jax_core.ShapedArray(shape, dtype))

  def __str__(self) -> str:
    return self.value

state_discharge.register_neutral_memory_space(MemorySpace.ANY)

@dataclasses.dataclass(frozen=True)
class CoreMemorySpace:
  """A memory space tied to a Pallas mesh."""

  memory_space: Any
  mesh: Mesh

  def __post_init__(self):
    if not self.memory_space in self.mesh.supported_memory_spaces:
      raise ValueError(
          f"Memory space {self.memory_space} is not supported by mesh"
          f" {self.mesh}"
      )

  def __call__(self, shape: Sequence[int], dtype: jax_typing.DTypeLike):
    return MemoryRef(jax_core.ShapedArray(tuple(shape), dtype), self)

  def __str__(self) -> str:
    return f"{self.memory_space}@{self.mesh.core_type}"

  def __repr__(self) -> str:
    return f"{self.memory_space!r}@{self.mesh.core_type!r}"

  @property
  def name(self) -> Any:
    return f"{self.memory_space}@{self.mesh.core_type.name}"

  @property
  def memory_kind(self) -> str:
    return jax_core.mem_space_to_kind(self.memory_space)


@dataclasses.dataclass(frozen=True)
class PallasGridContext:
  grid: GridMappingGrid
  mapped_dims: tuple[int, ...]

  def size(self, axis: int) -> int | DynamicGridDim:
    valid_grid = tuple(self.grid)
    try:
      size = valid_grid[axis]
    except IndexError as e:
      raise ValueError(
          f"Axis {axis} is out of bounds for grid {self.grid}"
      ) from e
    return size


_grid_context = config.config_ext.Config[PallasGridContext | None](
    "pallas_grid_context",
    None,
    include_in_jit_key=True,
    include_in_trace_context=True,
)

_dynamic_shapes = config.config_ext.Config[bool](
    "pallas_dynamic_shapes_export",
    False,
    include_in_jit_key=True,
    include_in_trace_context=True,
)


@dataclasses.dataclass
class PallasTracingEnv(threading.local):
  grid_env_stack: list[GridEnv] = dataclasses.field(default_factory=list)

_pallas_tracing_env = PallasTracingEnv()


def axis_frame() -> PallasGridContext:
  # This is like jax_core.axis_frame, except there should only ever be one
  # active PallasGridAxisName for a particular main_trace because we cannot
  # nest pallas_calls.
  grid_context = _grid_context.value
  assert grid_context is not None
  return grid_context


@dataclasses.dataclass(frozen=True)
class GridAxis:
  index: jax_typing.Array
  size: int

# Stores the kernel execution position and the size along grid axes.
GridEnv = Sequence[GridAxis]

@contextlib.contextmanager
def grid_env(env: GridEnv) -> Generator[None]:
  _pallas_tracing_env.grid_env_stack.append(env)
  try:
    yield
  finally:
    _pallas_tracing_env.grid_env_stack.pop()


def current_grid_env() -> GridEnv | None:
  if not _pallas_tracing_env.grid_env_stack:
    return None
  return _pallas_tracing_env.grid_env_stack[-1]


@dataclasses.dataclass(frozen=True)
class Element:
  """Indexes a dimension by element index rather than block index.

  ``index_map`` returns the scalar start index ``i``, slicing
  ``[i : i + block_size]``. Optional ``padding=(lo, hi)`` virtually pads the
  dimension before slicing. Pad values read in the kernel are undefined.

  .. code-block:: text

    block_shape=(Element(2), Element(3)), index_map -> (1, 2)
      array (4, 6):          ref (2, 3):
        . . . . . .            a b c
        . . a b c .     ->     d e f
        . . d e f .
        . . . . . .

    block_shape=(Element(2, padding=(1, 2)), 4), index_map -> (0, 0)
      padded (5, 4):         ref (2, 4):
        ? ? ? ?  (lo=1)        ? ? ? ?   (?: undefined)
        -------         ->     a b c d
        a b c d
        . . . .
        -------
        ? ? ? ?  (hi=2)
        ? ? ? ?
  """
  block_size: int
  padding: tuple[int, int] = (0, 0)

  def __str__(self):
    if self.padding == (0, 0):
      return f"Element({self.block_size})"
    return f"Element({self.block_size}, padding={self.padding})"

@dataclasses.dataclass(frozen=True)
class Squeezed:
  """Selects a single element along a dimension and squeezes the axis out.

  ``index_map`` returns a scalar index ``i``, indexing ``[i]`` along this
  dimension rather than slicing ``[i : i + 1]``.

  .. code-block:: text

    block_shape=(Squeezed(), 4), index_map -> (2, 0)
      array (4, 4):          ref (4,):
        . . . .
        . . . .         ->     [a b c d]
        a b c d
        . . . .
  """

squeezed = Squeezed()

@dataclasses.dataclass(frozen=True)
class Blocked:
  """Slices fixed-size blocks of ``block_size`` along a dimension.

  ``index_map`` returns a scalar block index ``b``, slicing
  ``[b * block_size : (b + 1) * block_size]``.

  .. code-block:: text

    block_shape=(Blocked(2), Blocked(3)), index_map -> (1, 0)
      array (4, 6):          ref (2, 3):
        . . . | . . .          a b c
        . . . | . . .   ->     d e f
        ------+------
        a b c | . . .
        d e f | . . .
  """
  block_size: int

  def __str__(self):
    return f"Blocked({self.block_size})"

@dataclasses.dataclass(frozen=True)
class BoundedSlice:
  """Slices a dynamic-length window up to ``block_size`` along a dimension.

  ``index_map`` must return a ``pl.Slice`` / ``pl.ds`` whose ``start`` and
  ``size`` may be dynamic, with ``size <= block_size``. The kernel ``Ref`` has
  static size ``block_size``, with valid elements at ``[:size]`` and undefined
  values past ``size``.

  .. code-block:: text

    block_shape=(BoundedSlice(3), 4), index_map -> (pl.ds(start=1, size=2), 0)
      array (4, 4):          ref (3, 4):
        . . . .                a b c d
        a b c d         ->     e f g h
        e f g h                ? ? ? ?   (?: undefined)
        . . . .
  """
  block_size: int

  def __repr__(self):
    return f"BoundedSlice({self.block_size})"


@dataclasses.dataclass(frozen=True)
class Indirect:
  """Indexes a dimension via gather (for inputs) or scatter (for outputs).

  ``index_map`` returns an ``Array`` or ``Ref`` of indices along this
  dimension, yielding an axis of size ``block_size`` in the kernel ``Ref``.

  .. code-block:: text

    block_shape=(Indirect(2), 4), index_map -> ([3, 0], 0)
      array (4, 4):          ref (2, 4):
        e f g h  (row 0)       a b c d   <- row 3
        . . . .         ->     e f g h   <- row 0
        . . . .
        a b c d  (row 3)
  """
  block_size: int

  def __repr__(self):
    return f"Indirect({self.block_size})"


type BlockDim = Element | Squeezed | Blocked | BoundedSlice | Indirect


def default_index_map(ndim: int) -> Callable:
  return lambda *args: (0,) * ndim


def _canonicalize_block_dim(dim: BlockDim | int | None) -> BlockDim:
  match dim:
    case None:
      return squeezed
    case int():
      return Blocked(dim)
    case Squeezed() | Blocked() | Element() | BoundedSlice() | Indirect():
      return dim
    case _:
      # Handle case where the dim is a symbolic dimension so we assume it is
      # Blocked.
      if jax_core.is_symbolic_dim(dim):
        return Blocked(dim)
      try:
        return Blocked(int(dim))
      except Exception as e:
        raise ValueError(
            f"Unsupported block dimension type: {type(dim)}. Allowed types:"
            " `pl.Squeezed`, `pl.Blocked`, `pl.Element`, `int`, `None`."
        ) from e

def _canonicalize_block_shape(block_shape: Sequence[BlockDim | int | None]
                              ) -> tuple[BlockDim, ...]:
  return tuple(_canonicalize_block_dim(dim) for dim in block_shape)


def _get_block_dim_size(dim: BlockDim) -> int:
  match dim:
    case Squeezed():
      return 1
    case (
        Blocked(block_size)
        | Element(block_size)
        | BoundedSlice(block_size)
        | Indirect(block_size)
    ):
      return block_size
    case _:
      raise ValueError(f"Unsupported block shape type: {type(dim)}")

def get_block_size(dim: BlockDim | int | None) -> int:
  match dim:
    case int():
      return dim
    case Squeezed() | None:
      return 1
    case (
        Blocked(block_size)
        | Element(block_size)
        | BoundedSlice(block_size)
        | Indirect(block_size)
    ):
      return block_size
    case _:
      raise ValueError(f"Unsupported block shape type: {type(dim)}")


def _get_block_shape(block_shape: tuple[BlockDim, ...]) -> tuple[int, ...]:
  return tuple(_get_block_dim_size(dim) for dim in block_shape)

def _get_ref_block_shape(block_shape: tuple[BlockDim, ...]) -> tuple[int, ...]:
  # Special handling for squeezed here (don't include Squeezed dims in the Ref
  # shape).
  return tuple(
      _get_block_dim_size(dim)
      for dim in block_shape
      if not isinstance(dim, Squeezed)
  )


def _get_start_index(i, b: BlockDim):
  match b:
    case Squeezed() | Element():
      return i
    case Blocked(block_size):
      return block_size * i
    case _:
      raise ValueError(f"Unsupported block dim type: {type(b)}")


class _IndexMapFunc:
  """Helper class that checks for index_map equality."""

  def __init__(self, index_map):
    self.index_map = index_map
    functools.update_wrapper(self, self.index_map)

  def __eq__(self, other: object):
    if not isinstance(other, _IndexMapFunc):
      return NotImplemented
    return self.index_map == other.index_map

  def __hash__(self):
    return hash(self.index_map)

  def __call__(self, *args, **kwargs):
    out_indices = self.index_map(*args, **kwargs)
    if isinstance(out_indices, list):
      out_indices = tuple(out_indices)
    if not isinstance(out_indices, tuple):
      out_indices = (out_indices,)
    return out_indices

  def __repr__(self):
    return f"_IndexMapFunc({self.index_map!r})"

  def __str__(self):
    return f"_IndexMapFunc({self.index_map!s})"


@dataclasses.dataclass
class BlockSpec:
  """Specifies how an array should be sliced for each invocation of a kernel.

  The `block_shape` is a sequence of `int | None`s, or `BlockDim` types (e.g.
  `pl.Element`, `pl.Squeezed`, `pl.Blocked`, `pl.BoundedSlice`). Each of these
  types specify the size of the block dimension. `None` is used to specify a
  dimension that is squeezed out of the kernel. The `BlockDim` types allow for
  more fine-grained control over the indexing of the dimension. The `index_map`
  needs to return a tuple of the same length as `block_shape`, which each entry
  depending on the type of `BlockDim`.

  See :ref:`pallas_blockspec` and the individual `BlockDim` type docstrings for
  more details.
  """
  # An internal canonicalized version is in BlockMapping.
  block_shape: Sequence[BlockDim | int | None] | None = None
  index_map: Callable[..., Any] | None = None
  memory_space: Any | None = dataclasses.field(kw_only=True, default=None)
  pipeline_mode: Buffered | None = None

  def __post_init__(self):
    if self.index_map is not None:
      # TODO(sharadmv): Add this once we have a better way to handle
      # index_map equality.
      # self.index_map = _IndexMapFunc(
      #     traceback_util.api_boundary(self.index_map, repro_user_func=True))
      self.index_map = _IndexMapFunc(self.index_map)

  def to_block_mapping(
      self,
      origin: OriginStr,
      array_aval: jax_core.ShapedArray,
      *,
      # Inputs for the index_map
      index_map_avals: Sequence[jax_core.AbstractValue],
      index_map_tree: tree_util.PyTreeDef,
      grid: GridMappingGrid,
      vmapped_dims: tuple[int, ...],
      debug: bool = False,
      allow_captured_consts: bool = False,
  ) -> BlockMapping:
    if self.block_shape is not None:
      if not hasattr(array_aval, "shape"):
        raise ValueError(
            "Array type must have a `shape` attribute, but got"
            f" {type(array_aval)}"
        )
    if self.index_map is None:
      index_map_func = default_index_map(len(array_aval.shape))
      index_map_dbg = api_util.debug_info("pallas_call index_map",
                                          default_index_map, (),{}
                                          )._replace(arg_names=("",) * len(index_map_avals))
      api_util.save_wrapped_fun_debug_info(index_map_func, index_map_dbg)
    else:
      index_map_func = self.index_map
    if self.block_shape is None:
      block_shape = _canonicalize_block_shape(array_aval.shape)
    else:
      block_shape = _canonicalize_block_shape(self.block_shape)
      if len(array_aval.shape) != len(block_shape):
        raise ValueError(
            f"Block shape for {origin} (= {block_shape}) "
            "must have the same number of dimensions as the "
            f"array shape {array_aval.shape}."
        )

    ref_block_shape = _get_ref_block_shape(block_shape)
    if isinstance(array_aval, jax_core.ShapedArray):
      arr_sh = array_aval.sharding
      ref_sharding = arr_sh.update(spec=arr_sh.spec.update(
          partitions=tuple(arr_sh.spec)[:len(ref_block_shape)]))
      block_array_aval = array_aval.update(
          shape=ref_block_shape, memory_space=jax_core.MemorySpace.Device,
          sharding=ref_sharding)
    elif isinstance(array_aval, state_types.AbstractLinVal):
      if not isinstance(array_aval.inner_aval, jax_core.ShapedArray):
        raise NotImplementedError  # TODO(mattjj,sharadmv)
      block_array_aval = array_aval.inner_aval.update(shape=ref_block_shape)
    else:
      block_array_aval = array_aval.update(shape=ref_block_shape)
    memory_space = self.memory_space
    if memory_space is None:
      memory_space = MemorySpace.DEFAULT
    block_aval = state.AbstractRef(block_array_aval, memory_space)

    if (
        not jax_core.is_constant_shape(block_aval.shape)
        and not dynamic_shapes_export_enabled()
    ):
      raise ValueError(
          "shape polymorphism for Pallas does not support "
          "dynamically-shaped blocks. "
          f"Block spec for {origin} has block_shape: {block_aval.shape}. "
          "If this is intentional, use the "
          "core.pallas_export_experimental(dynamic_shapes=True) "
          "context manager to enable dynamic shapes."
      )

    fake_index_map_args, fake_index_map_kwargs = \
        index_map_tree.unflatten([False] * index_map_tree.num_leaves)
    debug_info = api_util.debug_info(
        "pallas_call index_map",
        index_map_func,
        fake_index_map_args,
        fake_index_map_kwargs,
    )
    with tracing_grid_env(grid, vmapped_dims):
      closed_jaxpr, out_avals = pe.trace_to_jaxpr(
          index_map_func,
          ft.FTPyTree(index_map_avals, index_map_tree),
          debug_info)
    unflat_avals = out_avals.unflatten()

    if len(unflat_avals) != len(block_shape):
      raise ValueError(
          f"Index map function {debug_info.func_src_info} for "
          f"{origin} must return "
          f"{len(block_shape)} values to match {block_shape=}. "
          f"Currently returning {len(unflat_avals)} values:"
      )
    # Verify types match
    for i, (idx_aval, bd) in enumerate(zip(unflat_avals, block_shape)):
      match bd:
        case BoundedSlice():
          if not isinstance(idx_aval, indexing.Slice):
            raise ValueError(
                "index_map returned a value of type"
                f" {type(idx_aval)} at position {i} with block dimension"
                f" {bd} when it should be pl.Slice"
            )
        case Blocked() | Element() | Squeezed() | int():
          if (
              not isinstance(idx_aval, jax_core.ShapedArray)
              and not idx_aval.shape
          ):
            raise ValueError(
                "index_map returned a value of type"
                f" {type(idx_aval)} at position {i} with block dimension"
                f" {bd} when it should be a scalar"
            )
    for i, ov in enumerate(out_avals):
      if ov.shape or ov.dtype not in [jnp.int32, jnp.int64]:
        raise ValueError(
            f"Index map function {debug_info.func_src_info} for "
            f"{origin} must return integer scalars. Output[{i}] has type "
            f"{ov}."
        )

    if closed_jaxpr.consts and not allow_captured_consts:
      raise ValueError(
          f"Index map function {debug_info.func_src_info} for "
          f"{origin} must not capture constants: {closed_jaxpr.consts}"
      )

    mapping = BlockMapping(
        block_shape=block_shape,
        block_aval=block_aval,
        index_map_jaxpr=closed_jaxpr,
        index_map_out_tree=out_avals.tree,
        array_aval=array_aval,
        origin=origin,
        pipeline_mode=self.pipeline_mode,
        allow_captured_consts=allow_captured_consts,
        debug=debug,
    )
    mapping.check_invariants()
    return mapping

  replace = dataclasses.replace


class NoBlockSpec:
  def __repr__(self):
    return "NoBlockSpec"
no_block_spec = NoBlockSpec()


# A PyTree of BlockSpec | NoBlockSpec.
# BlockSpecTree = Sequence[BlockSpec | NoBlockSpec, ...] | NoBlockSpec
BlockSpecTree = Any


def undo_transforms(
    aval: jax_core.AbstractValue,
    memory_transforms: Sequence[state_types.Transform],
) -> list[state_types.Transform]:
  """Extract the `Transform`s that reverse the `Transforms`s"""
  if not memory_transforms:
    return []
  transforms: list[state_types.Transform] = []
  avals = [aval]
  for t in memory_transforms[:-1]:
    aval = t.transform_type(aval)
    avals.append(aval)
  for t, a in reversed(list(zip(memory_transforms, avals))):
    transforms.append(t.undo(a))
  return transforms


@tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, slots=True)
class _UnpadRef(state_types.Transform):
  shape: tuple[int, ...] = tree.static()

  def transform_array(self, x: Any) -> Any:
    return lax.slice(x, (0,) * len(self.shape), self.shape)


@tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, slots=True)
class PadTransform(state_types.Transform):
  shape: tuple[int, ...] = tree.static()

  def transform_type(self, x: jax_core.AbstractValue) -> jax_core.AbstractValue:
    match x:
      case state_types.AbstractRef():
        return x.update(inner_aval=self.transform_type(x.inner_aval))
      case jax_core.ShapedArray():
        if len(x.shape) != len(self.shape):
          raise ValueError(
              f"Padded shape rank {len(self.shape)} does not match ref rank"
              f" {len(x.shape)}"
          )
        for orig_d, pad_d in zip(x.shape, self.shape):
          if orig_d > pad_d:
            raise ValueError(
                f"Padded dim {pad_d} cannot be smaller than original dim"
                f" {orig_d}"
            )
        return x.update(shape=self.shape)
      case _:
        raise TypeError(f"Cannot pad {x}")

  def transform_array(self, x: Any) -> Any:
    padding_config = [
        (0, padded_dim - dim, 0) for dim, padded_dim in zip(x.shape, self.shape)
    ]
    return lax.pad(x, jnp.zeros((), x.dtype), padding_config)

  def undo(self, x: Any) -> state_types.Transform:
    return _UnpadRef(tuple(x.shape))

  def pretty_print(self, context: jax_core.JaxprPpContext) -> pp.Doc:
    del context
    return pp.text(f"{{pad({list(self.shape)})}}")


def pad_ref(
    ref: jax_core.Ref | state.AbstractRef | TransformedRef,
    shape: tuple[int, ...],
) -> TransformedRef:
  """Translate memref to a padded memref for out-of-bounds reads."""
  if not isinstance(ref, TransformedRef) and not isinstance(
      jax_core.typeof(ref), state_types.AbstractRef):
    raise TypeError("ref must be a reference")
  return state_types.apply_transform(ref, PadTransform(tuple(shape)))


# A tree of `MemoryRef`s.
_MemoryRefTree = Any


@tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, slots=True)
class ExtractAliasedRef(state_types.Transform):
  """Extracts an aliased member ref from a `RefUnion`."""
  # The index of the group of this aliased ref within the input RefUnion.
  alias_group_idx: int = tree.static()
  idx: int = tree.static()

  def transform_type(self, x):
    match x:
      case AbstractRefUnion():
        return tree.leaves(x.refs)[self.idx]
      case _:
        raise TypeError(f"Unsupported type: {x}")


def flatten_ref_union(
    ref_union: AbstractRefUnion | jax_core.Ref | jax_core.Tracer,
) -> tuple[Any, ...]:
  """Flattens a union of trees of references into a tuple of references.

  This is the moral equivalent of `jax.tree.leaves` for aliased references.
  """
  union_aval = (
      ref_union
      if isinstance(ref_union, AbstractRefUnion)
      else jax_core.typeof(ref_union)
  )
  assert isinstance(union_aval, AbstractRefUnion)
  idx = itertools.count()
  return tuple(
      tree.map(
          lambda _, g=group_idx: TransformedRef(
              ref_union, transforms=(ExtractAliasedRef(g, next(idx)),)
          ),
          ref_group,
      )
      for group_idx, ref_group in enumerate(union_aval.refs)
  )


class AbstractRefUnion(state.AbstractRef):
  refs: tuple[_MemoryRefTree, ...]

  def __init__(
      self,
      refs: Sequence[_MemoryRefTree],
      kind: Any = None,
  ):
    ref_leaves = tree.leaves(refs)
    if not ref_leaves:
      raise ValueError("AbstractRefUnion must contain at least one ref.")
    memory_space = ref_leaves[0].memory_space
    if any(ref.memory_space != memory_space for ref in ref_leaves):
      raise ValueError(
          "All aliased Refs must have the same memory space. "
          f"Got {tuple(ref.memory_space for ref in ref_leaves)}."
      )
    self._manual_axis_type = ref_leaves[0].manual_axis_type
    if kind is not None:
      refs = tree.map(lambda r: r.update(kind=kind), refs)
    self.refs = tuple(refs)
    union_kind = (
        ref_leaves[0].kind
        if kind is None and all(r.kind == ref_leaves[0].kind for r in ref_leaves)
        else kind
    )
    super().__init__(
        jax_core.AbstractValue(),
        memory_space=memory_space,
        kind=union_kind,
    )

  @property
  def manual_axis_type(self):
    return self._manual_axis_type

  def _len(self, tracer, /):
    return len(flatten_ref_union(tracer))

  def _iter(self, tracer):
    return iter(flatten_ref_union(tracer))

  def _getitem(self, tracer, idx):
    if not isinstance(idx, (int, slice)):
      raise ValueError(
          "Ref unions only support integer or slice indexing; unpack the union"
          " first."
      )
    return flatten_ref_union(tracer)[idx]

  def _setitem(self, tracer, idx, value):
    del tracer, idx, value  # Unused.
    raise ValueError("Ref unions can't be assigned to.")

  def update_weak_type(self, weak_type):
    return AbstractRefUnion(
        tree.map(lambda r: r.update_weak_type(weak_type), self.refs),
    )

  def update_manual_axis_type(self, mat):
    return AbstractRefUnion(
        tree.map(lambda r: r.update_manual_axis_type(mat), self.refs),
    )

  def update(self, inner_aval=None, memory_space=None, kind=None):
    if inner_aval is not None and inner_aval != self.inner_aval:
      raise ValueError("Cannot update inner_aval of AbstractRefUnion.")
    refs = (
        self.refs
        if memory_space is None
        else tree.map(
            lambda r: r.update(memory_space=memory_space), self.refs
        )
    )
    return AbstractRefUnion(refs, kind=kind)

  def str_short(self, short_dtypes=False, mesh_axis_types=False) -> str:
    refs_str = tree.map(
        lambda r: r.inner_aval.str_short(
            short_dtypes=short_dtypes, mesh_axis_types=mesh_axis_types
        ),
        self.refs,
    )
    if self.memory_space is not None:
      return f"RefUnion<{self.memory_space}>{refs_str}"
    return f"RefUnion{refs_str}"

  def __eq__(self, other):
    return type(self) is type(other) and tree.flatten(
        self.refs
    ) == tree.flatten(other.refs)

  def __hash__(self):
    ref_leaves, ref_treedef = tree.flatten(self.refs)
    return hash((ref_treedef, tuple(ref_leaves)))


@dataclasses.dataclass(init=False, frozen=True)
class RefUnion:
  """A sequence of trees of refs that are allowed to reuse the same memory.

  One should not make assumptions as to how each ref will map to the underlying
  memory region, since arbitrary padding may be applied in between different
  refs.

  As such, ref unions are only safe to use when the groups of refs that we
  intend to alias have disjoint lifetimes (i.e. one should never attempt to read
  data using a different ref than the one that was used to write the data).
  """
  refs: tuple[_MemoryRefTree, ...]
  memory_space: Any = dataclasses.field(repr=False)

  def __init__(self, *refs: _MemoryRefTree):
    ref_leaves = tree.leaves(refs)
    if not ref_leaves:
      raise ValueError("RefUnion must contain at least one ref.")
    for ref in ref_leaves:
      if not isinstance(ref, MemoryRef):
        raise TypeError(f"RefUnion leaves must be MemoryRefs, got {ref!r}.")
    memory_space = ref_leaves[0].memory_space
    if any(ref.memory_space != memory_space for ref in ref_leaves):
      raise ValueError(
          "All aliased Refs must have the same memory space. "
          f"Got {tuple(ref.memory_space for ref in ref_leaves)}."
      )
    object.__setattr__(self, "refs", refs)
    object.__setattr__(self, "memory_space", memory_space)

  def get_array_aval(self) -> jax_core.AbstractValue:
    raise NotImplementedError("RefUnion does not have an array aval.")

  def get_ref_aval(self) -> AbstractRefUnion:
    return AbstractRefUnion(
        tree.map(lambda ref: ref.get_ref_aval(), self.refs)
    )
  # NOTE: `get_ref_transforms` is only used by Mosaic GPU.
  def get_ref_transforms(
      self,
  ) -> tuple[tuple[state_types.Transform, ...], ...]:
    # Flatten via `tree.leaves` rather than preserving the PyTree structure
    # with `tree.map` because `self.refs` may contain unhashable containers
    # (e.g. `list` or `dict`), whereas `run_scoped_p` params must be hashable.
    return tuple(
        ref.get_ref_transforms() if hasattr(ref, "get_ref_transforms") else ()
        for ref in tree.leaves(self.refs)
    )


@dataclasses.dataclass(frozen=True)
class BlockMapping:
  """An internal canonicalized version of BlockSpec.

  See the `check_invariants` method for precise specification.
  """
  # TODO(apaszke,sharadmv): Replace mapped dims in block_shape with a transform.
  # After all, it's just indexing out singleton dimensions.
  block_shape: tuple[BlockDim, ...]
  block_aval: state.AbstractRef
  index_map_jaxpr: jax_core.Jaxpr
  index_map_out_tree: tree_util.PyTreeDef
  array_aval: jax_core.ShapedArray  # The whole array
  origin: OriginStr
  pipeline_mode: Buffered | None = None
  debug: bool = False
  allow_captured_consts: dataclasses.InitVar[bool] = False

  def __post_init__(self, allow_captured_consts: bool):
    if not allow_captured_consts and self.index_map_jaxpr.consts:
      raise ValueError(f"BlockMapping for {self.origin} has captured constants:"
                       f" {self.index_map_jaxpr.consts}")

  def check_invariants(self) -> None:
    if not config.enable_checks.value: return

    ref_block_shape = _get_ref_block_shape(self.block_shape)
    assert ref_block_shape == self.block_aval.shape, (
        self.block_shape, self.block_aval.shape)
    assert len(self.block_shape) == len(self.array_aval.shape), (
        self.block_shape, self.array_aval
    )
    assert all(ov.shape == () and
               (ov.dtype == jnp.int32 or ov.dtype == jnp.int64)
               for ov in self.index_map_jaxpr.out_avals), (
               self.index_map_jaxpr.out_avals)

  def replace(self, **kwargs):
    allow_captured_consts = len(self.index_map_jaxpr.consts) > 0
    new_self = dataclasses.replace(
        self, **kwargs, allow_captured_consts=allow_captured_consts)
    new_self.check_invariants()
    return new_self

  def compute_start_indices_interpret(self, loop_idx, *args):
    jaxpr = state_discharge.discharge_state(self.index_map_jaxpr, strip_memory_space=True)
    block_indices_and_rest = jax_core.jaxpr_as_fun(jaxpr)(*loop_idx, *args)
    # Since we're passing in `Ref`s potentially, we need to split out their
    # updated values since we only care about the return values.
    block_indices, _ = split_list(block_indices_and_rest,
                                  [len(self.block_shape)])
    return tuple(
        _get_start_index(i, b) for i, b in zip(block_indices, self.block_shape)
    )

  def has_trivial_window(self):
    """If block shape is same as the array shape and index_map returns 0s."""
    for b, s in zip(self.block_shape, self.array_aval.shape):
      if _get_block_dim_size(b) != s:
        return False
    for atom in self.index_map_jaxpr.outvars:
      if not (isinstance(atom, jax_core.Literal) and atom.val == 0):
        return False
    return True

  def to_block_spec(self) -> BlockSpec:
    def index_map(*args):
      flat_args = tree_util.tree_leaves(args)
      flat_out = jax_core.jaxpr_as_fun(self.index_map_jaxpr)(*flat_args)
      return tree_util.tree_unflatten(self.index_map_out_tree, flat_out)
    return BlockSpec(
        self.block_shape,
        index_map,
        memory_space=self.block_aval.memory_space,
        pipeline_mode=self.pipeline_mode,
    )

  def to_lojax(
      self, index_map_avals, index_map_tree, grid, vmapped_dims
  ) -> list[BlockMapping]:
    if not self.block_aval.inner_aval.is_high:
      return [self]
    assert self.array_aval.is_high
    if isinstance(self.block_aval.inner_aval, jax_core.ShapedArray):
      assert isinstance(self.array_aval, jax_core.ShapedArray)
      assert not self.array_aval.sharding.spec.unreduced
      assert self.array_aval.mat.unreduced
      lo_inner_aval, = self.block_aval.inner_aval.lo_ty()
      lo_array_aval, = self.array_aval.lo_ty()
      return [
          self.replace(
              block_aval=self.block_aval.update(inner_aval=lo_inner_aval),
              array_aval=lo_array_aval,
          )
      ]
    lo_array_avals = self.array_aval.lo_ty()
    block_spec = self.to_block_spec()
    if not hasattr(self.block_aval.inner_aval, "lower_block_spec"):
      raise ValueError(
          f"Cannot lower block spec {block_spec} on"
          f" {self.block_aval.inner_aval}."
          " Need to define lower_block_spec method on the type."
      )
    lo_block_specs = self.block_aval.inner_aval.lower_block_spec(block_spec)
    return [
        _convert_block_spec_to_block_mapping(
            bs,
            self.origin,
            lo_array_aval,  # type: ignore
            index_map_avals=index_map_avals,
            index_map_tree=index_map_tree,
            grid=grid,
            vmapped_dims=vmapped_dims,
            allow_captured_consts=True,  # catch earlier if necessary
            debug=self.debug,
        )
        for bs, lo_array_aval in zip(lo_block_specs, lo_array_avals)
    ]

  def __repr__(self):
    if self.debug:
      return (
          f"BlockMapping(block_shape={self.block_shape}, "
          f"block_aval={self.block_aval}, "
          f"index_map_jaxpr={self.index_map_jaxpr}, "
          f"index_map_out_tree={self.index_map_out_tree}, "
          f"array_aval={self.array_aval}, "
          f"origin={self.origin}, "
          f"pipeline_mode={self.pipeline_mode}, "
          f"debug={self.debug})"
      )
    return f"BlockMapping(block_shape={self.block_shape})"

  def __str__(self):
    return self.__repr__()


@contextlib.contextmanager
def tracing_grid_env(grid: GridMappingGrid, mapped_dims: tuple[int, ...]):
  if dynamic_shapes_export_enabled():
    assert all(i is dynamic_grid_dim or jax_core.is_dim(i) for i in grid)
  else:
    assert all(i is dynamic_grid_dim or isinstance(i, int) for i in grid)
  old_grid_context = _grid_context.swap_local(
      PallasGridContext(tuple(grid), tuple(mapped_dims))
  )
  try:
    yield
  finally:
    _grid_context.set_local(old_grid_context)


@contextlib.contextmanager
def pallas_export_experimental(dynamic_shapes: bool):
  old_dynamic_shapes = _dynamic_shapes.swap_local(dynamic_shapes)
  try:
    yield
  finally:
    _dynamic_shapes.set_local(old_dynamic_shapes)


def dynamic_shapes_export_enabled() -> bool:
  return _dynamic_shapes.value


def is_dynamic_dim(d) -> bool:
  return d is None or not jax_core.is_constant_dim(d)


@dataclasses.dataclass(frozen=True)
class GridMapping:
  """An internal canonicalized version of GridSpec.

  Encodes the calling conventions of the pallas_call primitive, the kernel,
  and the index maps.

  The pallas_call is invoked with: ``*dynamic_grid_sizes, *index, *inputs``.
  The ``index`` operands are for the scalar prefetch.

  The kernel function is invoked with:
  ``*index, *inputs, *scratch``.

  The index map functions are invoked with:
  ``*program_ids, *index``.

  See the `check_invariants` method for a more precise specification.
  """
  grid: GridMappingGrid
  grid_names: tuple[Hashable, ...] | None

  # Block mappings for: *inputs, *outputs
  block_mappings: tuple[BlockMapping, ...]
  # The inputs for tracing the index map: the tree and the flat avals
  index_map_tree: tree_util.PyTreeDef
  index_map_avals: tuple[jax_core.AbstractValue, ...]
  # Which dimensions in `grid` are vmapped.
  vmapped_dims: tuple[int, ...]
  scratch_avals: tuple[jax_core.AbstractValue, ...]

  num_index_operands: int
  num_inputs: int
  num_outputs: int
  get_grid_indices: Callable | None = None
  local_grid_env: Callable | None = None
  # Primarily dictates how much debugging information is printed.
  debug: bool = False

  def check_invariants(self) -> None:
    if not config.enable_checks.value: return
    assert (len(self.block_mappings) == self.num_inputs + self.num_outputs), (
        self.num_inputs, self.num_outputs,
        self.block_mappings
    )
    # index_map_avals = int32[] * len(self.grid) + index_operands
    assert len(self.index_map_avals) == len(self.grid) + self.num_index_operands, (
        self.index_map_avals,
        self.grid,
        self.num_index_operands,
    )
    # Check that we can put together the avals and the tree.
    index_map_args, index_map_kwargs = self.index_map_tree.unflatten(
        self.index_map_avals)
    assert not index_map_kwargs
    assert len(index_map_args) >= len(self.grid)
    for i in range(len(self.grid)):
      index_map_arg = index_map_args[i]
      assert index_map_arg.shape == (), f"index_map_arg: {index_map_arg}"
      assert index_map_arg.dtype == jnp.int32, f"index_map_arg: {index_map_arg}"

    assert len(self.vmapped_dims) <= len(self.grid)
    for i in self.vmapped_dims:
      assert 0 <= i < len(self.grid)

    if self.grid_names is not None:
      assert len(self.grid) == len(self.grid_names), (self.grid, self.grid_names)

    for bm in self.block_mappings:
      bm.check_invariants()
      assert tuple(self.index_map_avals) == tuple(
          bm.index_map_jaxpr.in_avals
      ), (
          self.index_map_avals,
          "|",
          bm.index_map_jaxpr.in_avals,
      )

  def replace(self, **kwargs) -> GridMapping:
    new_self = dataclasses.replace(self, **kwargs)
    new_self.check_invariants()
    return new_self

  @property
  def num_dynamic_grid_bounds(self):
    return sum(1 for b in self.grid if is_dynamic_dim(b))

  @property
  def num_scratch_operands(self):
    return len(self.scratch_avals)

  @property
  def static_grid(self) -> StaticGrid:
    if self.num_dynamic_grid_bounds:
      raise ValueError("Expected a grid with fully static bounds")
    return self.grid  # pyrefly: ignore[bad-return]

  @contextlib.contextmanager
  def trace_env(self):
    if self.grid_names is None:
      axis_env_ctx = contextlib.nullcontext()
    else:
      axis_env_ctx = jax_core.extend_axis_env_nd(
          zip(self.grid_names, self.grid)  # pyrefly: ignore[bad-argument-type]
      )
    with tracing_grid_env(self.grid, self.vmapped_dims), axis_env_ctx, config._check_vma(False):
      yield

  @property
  def slice_index_ops(self):
    """Returns a slice object to select the index operands to a kernel.
    This works on a sequence that contains ``*index``, ``*ins``, ``*outs``, ``*scratch``.
    """
    return slice(0, self.num_index_operands)

  @property
  def slice_block_ops(self):
    """Returns a slice to select the block operands to a kernel.

    The block operands are: ``*ins``, ``*outs``, the same for which we
    have `self.block_mappings`.
    This works on a sequence that contains ``*index``, ``*ins``, ``*outs``, ``*scratch``.
    """
    return slice(self.num_index_operands,
                 self.num_index_operands + len(self.block_mappings))

  @property
  def slice_scratch_ops(self):
    """Returns a slice object to select the scratch operands to a kernel.
    This works on a sequence that contains ``*index``, ``*ins``, ``*outs``, ``*scratch``.
    """
    if self.num_scratch_operands:
      return slice(-self.num_scratch_operands, None)
    else:
      return slice(0, 0)

  @property
  def in_shapes(self) -> Iterable[jax_core.ShapeDtypeStruct]:
    """The shapes of ``*index``, ``*inputs``."""
    index_shapes = (
        jax_core.ShapeDtypeStruct.like(ia)
        for ia in self.index_map_avals[len(self.grid) :]
    )
    inputs_shapes = (
        jax_core.ShapeDtypeStruct(bm.array_aval.shape, bm.array_aval.dtype)
        for bm in self.block_mappings[:self.num_inputs])
    return itertools.chain(index_shapes, inputs_shapes)

  @property
  def block_mappings_output(self) -> Iterable[BlockMapping]:
    return itertools.islice(
        self.block_mappings,
        self.num_inputs,
        self.num_inputs + self.num_outputs)

  @property
  def out_shapes(self) -> Iterable[jax_core.ShapeDtypeStruct]:
    return tuple(
        jax_core.ShapeDtypeStruct(bm.array_aval.shape, bm.array_aval.dtype)
        for bm in self.block_mappings_output)

  def to_lojax(self):
    input_block_mappings, output_block_mappings, () = split_list(
        self.block_mappings,
        [self.num_inputs, self.num_inputs + self.num_outputs],
    )
    updated_input_block_mappings = [
        lo_mapping
        for bm in input_block_mappings
        for lo_mapping in bm.to_lojax(
            self.index_map_avals,
            self.index_map_tree,
            self.grid,
            self.vmapped_dims,
        )
    ]
    updated_output_block_mappings = [
        lo_mapping
        for bm in output_block_mappings
        for lo_mapping in bm.to_lojax(
            self.index_map_avals,
            self.index_map_tree,
            self.grid,
            self.vmapped_dims,
        )
    ]
    new_num_inputs = len(updated_input_block_mappings)
    new_num_outputs = len(updated_output_block_mappings)
    updated_scratch_avals = [
        lo_aval
        for aval in self.scratch_avals
        for lo_aval in (aval.lo_ty() if aval.is_high else [aval])
    ]
    updated_block_mappings = updated_input_block_mappings + updated_output_block_mappings
    return self.replace(block_mappings=tuple(updated_block_mappings),
                        num_inputs=new_num_inputs,
                        num_outputs=new_num_outputs,
                        scratch_avals=tuple(updated_scratch_avals))

  def __repr__(self):
    if self.debug:
      return (
          f"GridMapping(grid={self.grid}, grid_names={self.grid_names}, "
          f"block_mappings={self.block_mappings}, "
          f"index_map_tree={self.index_map_tree}, "
          f"index_map_avals={self.index_map_avals}, "
          f"vmapped_dims={self.vmapped_dims}, "
          f"num_index_operands={self.num_index_operands}, "
          f"num_inputs={self.num_inputs}, "
          f"num_outputs={self.num_outputs}, "
          f"num_scratch_operands={self.num_scratch_operands}, "
          f"get_grid_indices={self.get_grid_indices}, "
          f"local_grid_env={self.local_grid_env}, "
          f"debug={self.debug})"
      )
    return (
        f"GridMapping(grid={self.grid}, block_mappings={self.block_mappings})"
    )

  def __str__(self):
    return self.__repr__()


def _is_valid_grid_dim(dim: int | jax_typing.Array) -> bool:
  if isinstance(dim, jax_typing.Array):
    return True
  return jax_core.is_dim(dim)


def _convert_block_spec_to_block_mapping(
    block_spec: BlockSpec,
    origin: OriginStr,
    array_aval: jax_core.ShapedArray,
    *,
    # Inputs for the index_map
    index_map_avals: Sequence[jax_core.AbstractValue],
    index_map_tree: tree_util.PyTreeDef,
    grid: GridMappingGrid,
    vmapped_dims: tuple[int, ...],
    allow_captured_consts: bool,
    debug: bool = False,
) -> BlockMapping:
  if block_spec is no_block_spec:
    block_spec = BlockSpec(memory_space=MemorySpace.ANY)
  return block_spec.to_block_mapping(
      origin,
      array_aval,
      index_map_avals=index_map_avals,
      index_map_tree=index_map_tree,
      grid=grid,
      vmapped_dims=vmapped_dims,
      allow_captured_consts=allow_captured_consts,
      debug=debug,
  )


index_map_grid_aval = jax_core.ShapedArray((), jnp.int32)


class ScratchShape(Protocol):
  def get_array_aval(self) -> jax_core.AbstractValue:
    ...
  def get_ref_aval(self) -> state.AbstractRef:
    ...


type ScratchShapeTree = (
    Sequence[ScratchShape | ScratchShapeTree | None]
    | Mapping[str, ScratchShape | ScratchShapeTree]
)


@dataclasses.dataclass(init=False, kw_only=True)
class GridSpec:
  """Encodes the grid parameters for :func:`jax.pallas.pallas_call`.

  See the documentation for :func:`jax.pallas.pallas_call`,
  and also :ref:`pallas_grids_and_blockspecs` for a more detailed
  description of the parameters.
  """
  # A canonicalized internal version is in GridMapping.
  grid: TupleGrid
  grid_names: tuple[Hashable, ...] | None
  in_specs: BlockSpecTree
  out_specs: BlockSpecTree
  scratch_shapes: ScratchShapeTree = ()

  def __init__(
      self,
      grid: Grid = (),
      in_specs: BlockSpecTree = no_block_spec,
      out_specs: BlockSpecTree = no_block_spec,
      scratch_shapes: ScratchShapeTree = (),
  ):
    # Be more lenient for in/out_specs
    if isinstance(in_specs, list):
      in_specs = tuple(in_specs)
    elif in_specs is not no_block_spec and not isinstance(in_specs, Sequence):
      raise ValueError(f"`in_specs` must be a tuple or a list. Found: {in_specs}")
    if isinstance(out_specs, list):
      out_specs = tuple(out_specs)

    self.in_specs = in_specs
    self.out_specs = out_specs
    self.scratch_shapes = tuple(scratch_shapes)

    grid_names = None
    if isinstance(grid, int):
      grid = (grid,)
    elif grid and isinstance(grid[0], tuple):  # Check if we have a named grid
      grid_names, grid = util.unzip2(grid)

    # TODO(b/353730556): allow NumPy scalars in grids
    if not all(_is_valid_grid_dim(g) for g in grid):  # pyrefly: ignore[bad-argument-type]
      raise ValueError(
          f"Grid must be a tuple of integers or jax.Array, got {grid}"
      )
    self.grid = grid  # pyrefly: ignore[bad-assignment]
    self.grid_names = grid_names

  def _make_scalar_ref_aval(self, aval):
    assert False  # Not needed in GridSpec


def get_grid_mapping(
    grid_spec: GridSpec,
    in_avals: Sequence[jax_core.AbstractValue],
    in_tree: tree_util.PyTreeDef,
    in_origins: Sequence[OriginStr],
    out_avals: Sequence[jax_core.AbstractValue],
    out_tree: tree_util.PyTreeDef,
    out_origins: Sequence[OriginStr],
    allow_captured_consts: bool = False,
    debug: bool = False,
) -> tuple[tuple[jax_core.AbstractValue, ...], GridMapping]:
  if dynamic_shapes_export_enabled():
    dim_check: Any = jax_core.is_dim
  else:
    dim_check: Any = jax_core.is_constant_dim
  assert all(i is None or dim_check(i) for i in grid_spec.grid)
  grid_mapping_grid: GridMappingGrid = tuple(  # pyrefly: ignore[bad-assignment]
      dynamic_grid_dim if (
          d is None or (not jax_core.is_constant_dim(d) and not dynamic_shapes_export_enabled())
      ) else d
      for d in grid_spec.grid
  )
  # The inputs for the index maps
  index_map_avals = (
      index_map_grid_aval.update(sharding=jax_core.get_cur_mesh_sharding()),
  ) * len(grid_spec.grid)
  index_map_tree = tree_util.tree_structure((index_map_avals, {}))

  num_scalar_prefetch: int = getattr(grid_spec, "num_scalar_prefetch", 0)
  if num_scalar_prefetch:
    all_avals = tree_util.tree_unflatten(in_tree, in_avals)
    scalar_avals, unflat_in_avals = split_list(
        all_avals, [num_scalar_prefetch])
    flat_scalar_avals, scalar_tree = tree_util.tree_flatten(scalar_avals)
    num_flat_scalar_prefetch = len(flat_scalar_avals)
    scalar_ref_avals = [
        grid_spec._make_scalar_ref_aval(aval)
        for aval in flat_scalar_avals]
    jaxpr_scalar_ref_avals = tree_util.tree_unflatten(
        scalar_tree, scalar_ref_avals)
    in_avals, in_tree = tree_util.tree_flatten(tuple(unflat_in_avals))
    index_map_tree = tree_util.tree_structure(((*index_map_avals,
                                                *scalar_avals), {}))
    index_map_avals = (*index_map_avals, *scalar_ref_avals)
    del scalar_ref_avals, flat_scalar_avals, scalar_tree
    del scalar_avals, unflat_in_avals, all_avals
  else:
    num_flat_scalar_prefetch = 0
    jaxpr_scalar_ref_avals = ()
  if grid_spec.scratch_shapes:
    flat_scratch_shapes, scratch_tree = tree_util.tree_flatten(
        grid_spec.scratch_shapes)
    flat_scratch_avals = tuple(s.get_ref_aval() for s in flat_scratch_shapes)
    jaxpr_scratch_avals = tree_util.tree_unflatten(
        scratch_tree, flat_scratch_avals)
    if not isinstance(jaxpr_scratch_avals, (tuple, list)):
      jaxpr_scratch_avals = (jaxpr_scratch_avals,)
    del flat_scratch_shapes, scratch_tree
  else:
    flat_scratch_avals = ()
    jaxpr_scratch_avals = ()

  def _with_default_memory_space(bs: BlockSpec):
    if bs is no_block_spec:
      return BlockSpec(memory_space=MemorySpace.ANY)
    elif bs.memory_space is None:
      return bs.replace(memory_space=MemorySpace.DEFAULT)
    else:
      return bs

  if grid_spec.in_specs is not no_block_spec:
    flat_in_specs, in_specs_tree = tree_util.tree_flatten(grid_spec.in_specs)
    if in_specs_tree != in_tree:
      raise ValueError(
          pytreedef_mismatch_err_msg("`in_specs`", in_specs_tree,
                                     "`inputs`", in_tree))
    flat_in_specs = [_with_default_memory_space(bs) for bs in flat_in_specs]
  else:
    flat_in_specs = (
        [BlockSpec(memory_space=MemorySpace.DEFAULT)] * len(in_avals))

  in_block_mappings = map(
      partial(
          _convert_block_spec_to_block_mapping,
          index_map_avals=index_map_avals,
          index_map_tree=index_map_tree,
          grid=grid_mapping_grid,
          vmapped_dims=(),
          allow_captured_consts=allow_captured_consts,
          debug=debug,
      ),
      flat_in_specs,
      in_origins[num_flat_scalar_prefetch:],
      in_avals,
  )

  if grid_spec.out_specs is not no_block_spec:
    flat_out_specs, out_specs_tree = tree_util.tree_flatten(grid_spec.out_specs)
    if out_specs_tree != out_tree:
      raise ValueError(
          pytreedef_mismatch_err_msg("`out_specs`", out_specs_tree,
                                     "`out_shape`", out_tree))
    flat_out_specs = [_with_default_memory_space(bs) for bs in flat_out_specs]
  else:
    flat_out_specs = (
        [BlockSpec(memory_space=MemorySpace.DEFAULT)] * len(out_avals))

  out_block_mappings = map(
      partial(
          _convert_block_spec_to_block_mapping,
          index_map_avals=index_map_avals,
          index_map_tree=index_map_tree,
          grid=grid_mapping_grid,
          vmapped_dims=(),
          allow_captured_consts=allow_captured_consts,
          debug=debug,
      ),
      flat_out_specs,
      out_origins,
      out_avals,
  )
  grid_mapping = GridMapping(
      grid=grid_mapping_grid,
      grid_names=grid_spec.grid_names,
      block_mappings=(*in_block_mappings, *out_block_mappings),
      index_map_avals=index_map_avals,
      index_map_tree=index_map_tree,
      vmapped_dims=(),
      num_index_operands=num_flat_scalar_prefetch,
      num_inputs=len(flat_in_specs),
      num_outputs=len(flat_out_specs),
      scratch_avals=flat_scratch_avals,
      debug=debug,
  )
  grid_mapping.check_invariants()
  in_ref_avals = [bm.block_aval for bm in in_block_mappings]
  jaxpr_in_ref_avals = tree_util.tree_unflatten(in_tree, in_ref_avals)
  jaxpr_in_avals = (*jaxpr_scalar_ref_avals,
                    *jaxpr_in_ref_avals)
  out_ref_avals = [bm.block_aval for bm in out_block_mappings]
  jaxpr_out_avals = tree_util.tree_unflatten(out_tree, out_ref_avals)
  if not isinstance(jaxpr_out_avals, (tuple, list)):
    jaxpr_out_avals = (jaxpr_out_avals,)
  return (*jaxpr_in_avals, *jaxpr_out_avals,
          *jaxpr_scratch_avals), grid_mapping


def unzip_dynamic_grid_bounds(
    grid_spec: GridSpec) -> tuple[GridSpec, tuple[Any, ...]]:
  if dynamic_shapes_export_enabled():
    new_grid: Any = grid_spec.grid
  else:
    new_grid: Any = tuple(d if isinstance(d, int) else None for d in grid_spec.grid)
  dynamic_bounds = tuple(d for d in grid_spec.grid if not isinstance(d, int))
  # We can't use dataclasses.replace, because our fields are incompatible
  # with __init__'s signature.
  static_self = copy.copy(grid_spec)
  static_self.grid = new_grid
  return static_self, dynamic_bounds


def pytreedef_mismatch_err_msg(
    what1: str, tree1: tree_util.PyTreeDef,
    what2: str, tree2: tree_util.PyTreeDef) -> str:
  errs = list(tree_util.equality_errors_pytreedef(tree1, tree2))
  msg = []
  msg.append(
      f"Pytree for {what1} and {what2} do not match. "
      f"There are {len(errs)} mismatches, including:")
  for path, thing1, thing2, explanation in errs:
    where = f"at {tree_util.keystr(path)}, " if path else ""
    msg.append(
        f"    * {where}{what1} is a {thing1} but"
        f" {what2} is a {thing2}, so {explanation}")
  return "\n".join(msg)


@dataclasses.dataclass(frozen=True)
class CostEstimate:
  flops: int
  transcendentals: int
  bytes_accessed: int
  remote_bytes_transferred: int = 0

  def __post_init__(self):
    for k, v in dataclasses.asdict(self).items():
      if not isinstance(v, int):
        raise ValueError(
            "All fields in CostEstimate must be ints. "
            f"{k} is not an int: {type(v)}({v})"
        )

  def to_json(self) -> bytes:
    return (
        f'{{"flops": {self.flops}, "transcendentals": {self.transcendentals},'
        f' "bytes_accessed": {self.bytes_accessed},'
        f' "remote_bytes_transferred": {self.remote_bytes_transferred}}}'
    ).encode("ascii")


def get_memory_space_aval(aval: jax_core.AbstractValue) -> Any:
  """Queries the memory space of an array."""
  if isinstance(aval, jax_core.ShapedArray):
    if aval.memory_space is jax_core.MemorySpace.Host:
      return jax_core.MemorySpace.Host
    if not isinstance(aval.memory_space, jax_core.MemorySpace):
      return aval.memory_space
  if isinstance(aval, state.AbstractRef):
    if aval.memory_space is not None:
      return aval.memory_space
    return get_memory_space_aval(aval.inner_aval)
  return None


def _get_sds(aval: jax_core.AbstractValue):
  if isinstance(aval, state.AbstractRef):
    if aval.memory_space is not None:
      if isinstance(aval.memory_space, jax_core.MemorySpace):
        return MemoryRef(
            jax_core.ShapedArray(aval.shape, aval.dtype),
            memory_space=aval.memory_space,
        )
      return aval.memory_space(aval.shape, aval.dtype)
    return _get_sds(aval.inner_aval)
  elif isinstance(aval, jax_core.ShapedArray):
    if isinstance(aval.memory_space, jax_core.MemorySpace):
      return jax_core.ShapeDtypeStruct(
          aval.shape, aval.dtype, manual_axis_type=aval.mat,
          sharding=aval.sharding)
    # memory_space is a pallas memory space which is callable
    return aval.memory_space(aval.shape, aval.dtype)
  else:
    raise ValueError(f"Unsupported abstract value: {aval}")


def core_map(
    mesh,
    *,
    compiler_params: Any | None = None,
    interpret: bool = False,
    debug: bool = False,
    cost_estimate: CostEstimate | None = None,
    name: str | None = None,
    metadata: dict[str, str] | None = None,
    scratch_shapes: ScratchShapeTree = (),
):
  """Runs a function on a mesh, mapping it over the devices in the mesh.

  The function should be stateful in that it takes in no inputs and returns
  no outputs but can mutate closed-over Refs, for example.

  Args:
    mesh: The mesh to run the function on.
    compiler_params: The compiler parameters to pass to the backend.
    interpret: Whether to run the function in interpret mode.
    debug: Whether or not to out helpful debugging information.
    cost_estimate: The cost estimate of the function.
    name: The (optional) name of the kernel.
    metadata: Optional dictionary of information about the kernel that will be
      serialized as JSON in the HLO. Can be used for debugging and analysis.
    scratch_shapes: The scratch arrays for the kernel. Supports both sequence
      and dict format. The space will be core-local unless the memory space type
      is specified to be shared (e.g., VMEM_SHARED).
  """
  def wrapped(f: Callable):
    from jax._src.pallas import mpmd
    mpmd._mpmd_map(
        [(mesh, f)],
        scratch_types=scratch_shapes,
        compiler_params=compiler_params,
        interpret=interpret,
        debug=debug,
        cost_estimate=cost_estimate,
        name=name or util.fun_name(f),
        metadata=metadata,
    )()
    return None

  return wrapped


# TODO(sharadmv,ivyzheng): remove this once we use axis dicts primarily
class CommsEffect(effects.Effect):
  pass

comms_effect = CommsEffect()
effects.lowerable_effects.add_type(CommsEffect)
effects.control_flow_allowed_effects.add_type(CommsEffect)
effects.remat_allowed_effects.add_type(CommsEffect)
effects.custom_derivatives_allowed_effects.add_type(CommsEffect)

# Attached to pallas_calls that must not be removed even if their outputs are
# unused, so that enclosing calls (e.g. a jit) are not DCE'd either.
class SideEffect(effects.Effect):
  pass

side_effect = SideEffect()
effects.lowerable_effects.add_type(SideEffect)
effects.control_flow_allowed_effects.add_type(SideEffect)
effects.remat_allowed_effects.add_type(SideEffect)
effects.custom_derivatives_allowed_effects.add_type(SideEffect)

kernel_local_effects: effects.EffectTypeSet = effects.EffectTypeSet()
kernel_local_effects.add_type(jax_core.InternalMutableArrayEffect)
kernel_local_effects.add_type(checkify.ErrorEffect)
kernel_local_effects.add_type(CommsEffect)


def get_interpret_effects(interpret: Any) -> Set[effects.Effect]:
  if (mosaic_tpu_interpret is not None
      and isinstance(interpret, mosaic_tpu_interpret.InterpretParams)):
    return mosaic_tpu_interpret.get_interpret_effects()
  if (mosaic_gpu_interpret is not None
      and isinstance(interpret, mosaic_gpu_interpret.InterpretGPUParams)):
    return mosaic_gpu_interpret.get_interpret_effects()
  return effects.no_effects


CoreType = Any  # TODO(rdyro): Unify this among backends.


@runtime_checkable
class Mesh(Protocol):

  @property
  def default_memory_space(self) -> MemorySpace | Any:
    ...

  @property
  def shape(self) -> collections.OrderedDict[object, int]:
    ...

  @property
  def core_type(self) -> CoreType:
    # the CoreType of the Mesh (e.g.,TensorCore, SpearCore-SCS, SpearCore-TEC)
    ...

  def discharges_effect(self, effect: jax_core.Effect) -> bool:
    return kernel_local_effects.contains(effect)

  def check_is_compatible_with(self, other_mesh):
    """Raise if this mesh (e.g., its axes names) cannot be used with other_mesh.

    For example, sparsecore scalar and vector subcore meshes are compatible only
    if they have the same name for the core axis. By definition a mesh is also
    compatible with itself.
    """
    raise ValueError(f"Mesh {self=} is not compatible with {other_mesh=}.")

  @property
  def supported_memory_spaces(self) -> Sequence[Any]:
    """Return the memory spaces supported by the mesh."""

  @contextlib.contextmanager
  def tracing_context(self) -> Generator[None]:
    raise NotImplementedError()
    yield

def lower_as_mlir(
    f,
    *args,
    dynamic_shapes=False,
    device=None,
    static_argnames=(),
    platforms=None,
    **kwargs,
) -> str:
  """Lower the function to MLIR.

  Unlike jax.export, the exported artifact provides no stability guarantees.
  """
  with pallas_export_experimental(dynamic_shapes):
    f = jit(f, device=device, static_argnames=static_argnames)
    if platforms is None:
      platforms = ["tpu"]
    exported = export(f, platforms=platforms)(*args, **kwargs)
    return exported.mlir_module()


_out_shape_to_aval_mapping: dict[
    type[Any], Callable[[Any], jax_core.AbstractValue]
] = {}


def _convert_out_shape_to_aval(out_shape: Any) -> jax_core.AbstractValue:
  match out_shape:
    case jax_core.ShapeDtypeStruct():
      if config._check_vma.value:
        if out_shape.manual_axis_type is None:
          raise ValueError(
              "When `check_vma=True` on `jax.shard_map`, `manual_axis_type` on"
              " `jax.ShapeDtypeStruct` must not be `None`. Please specify how"
              " the output should be varying across mesh axes using the"
              " `manual_axis_type` argument of `jax.ShapeDtypeStruct` or set"
              " `check_vma=False` on `jax.shard_map`.")
        return jax_core.ShapedArray(
            shape=out_shape.shape, dtype=out_shape.dtype,
            sharding=jax_core.get_cur_mesh_sharding(),
            manual_axis_type=out_shape.manual_axis_type)
      return jax_core.ShapedArray(
          shape=out_shape.shape, dtype=out_shape.dtype,
          sharding=jax_core.get_cur_mesh_sharding())
    case jax_core.ShapedArray():
      return out_shape
    case MemoryRef():
      return out_shape.get_array_aval()
    case hijax.HiType():
      return out_shape
    case _:
      if type(out_shape) in _out_shape_to_aval_mapping:
        return _out_shape_to_aval_mapping[type(out_shape)](
            out_shape
        )
      if not (hasattr(out_shape, "shape") and hasattr(out_shape, "dtype")):
        raise ValueError(f"Invalid out_shape type: {type(out_shape)}")
      return jax_core.ShapedArray(shape=out_shape.shape, dtype=out_shape.dtype)
