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

"""Helpers for Pallas Mosaic GPU kernels."""

from collections.abc import Callable, Hashable, Sequence
import dataclasses
import functools
from typing import Any, Protocol, overload

import jax
from jax import lax
from jax import numpy as jnp
from jax._src import dtypes
from jax._src.pallas import helpers as pallas_helpers
from jax._src.pallas import mpmd
from jax._src.pallas import primitives as pallas_primitives
from jax._src.pallas.mosaic_gpu import core as gpu_core
from jax._src.pallas.mosaic_gpu import primitives as gpu_primitives
from jax.experimental.mosaic import gpu as mgpu
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import llvm
import numpy as np

@dataclasses.dataclass(frozen=True, eq=False)
class NDLoopInfo:
  """Container dataclass for loop iteration information.

  Attributes:
    index: The grid indices corresponding to the current loop iteration.
    local_index: The local iteration index.
    num_local_steps: The total number of local iterations to run. None
      if unknown.
  """
  index: tuple[jax.Array, ...]
  local_index: jax.Array | int
  num_local_steps: jax.Array | int | None


@overload
def nd_loop(
    grid: Sequence[int | jax.Array],
    *,
    collective_axes: Sequence[Hashable] | Hashable,
    tiling: Sequence[int] | None = None,
    init_carry: None = None,
) -> Callable[[Callable[[NDLoopInfo], None]], None]:
  ...


@overload
def nd_loop[T](
    grid: Sequence[int | jax.Array],
    *,
    collective_axes: Sequence[Hashable] | Hashable,
    tiling: Sequence[int] | None = None,
    init_carry: T,
) -> Callable[[Callable[[NDLoopInfo, T], T]], T]:
  ...


def nd_loop(grid, *, collective_axes, tiling=None, init_carry=None):
  """A loop over a multi-dimensional grid partitioned along the given axes.

  The body of the loop a single argument ``loop_info`` which is an NDLoopInfo
  object containing index and iteration information. However if a carry is
  specified, the body will expect a second keyword argument `carry` containing
  the loop carry.

  For example, if ``collective_axes`` is ``"x"`` with :func:`lax.axis_size`
  equal to 4 and the grid is (2, 3), the implementation would produce the
  following iteration order

  +-----------+--------+------------+
  | loop step | index  | axis index |
  +===========+========+============+
  |     0     | (0, 0) |     0      |
  +-----------+--------+------------+
  |     1     | (0, 1) |     1      |
  +-----------+--------+------------+
  |     2     | (0, 2) |     2      |
  +-----------+--------+------------+
  |     3     | (1, 0) |     3      |
  +-----------+--------+------------+
  |     4     | (1, 1) |     0      |
  +-----------+--------+------------+
  |     5     | (1, 2) |     1      |
  +-----------+--------+------------+

  which comes from partitioning the flat iteration space into chunks in an
  interleaved fashion wrt the ``"x"`` axis index.

  Note that in the example the total number of loop steps is not divisible
  by the axis size of ``"x"``, and thus for some ``"x"`` axis indices the
  loop will do one iteration less.

  +------------+------------------+
  | axis index | indices          |
  +============+==================+
  |     0      | (0, 0), (1, 1)   |
  +------------+------------------+
  |     1      | (0, 1), (1, 2)   |
  +------------+------------------+
  |     2      | (0, 2)           |
  +------------+------------------+
  |     3      | (1, 0)           |
  +------------+------------------+

  If ``init_carry`` is passed then ``nd_loop()`` will expect the body to
  take and return the carry. If it's ``None`` then no carry argument is
  expected.

  See also:
    - :func:`jax.pallas.loop`: A loop over a single dimension.
  """

  axis_index = lax.axis_index(collective_axes)
  axis_size = lax.axis_size(collective_axes)
  if tiling:
    if len(grid) != len(tiling):
      raise ValueError(f"{tiling=} and {grid=} must have same length.")
    for dim, tile in zip(grid, tiling, strict=True):
      if isinstance(dim, (int, np.integer)) and dim % tile != 0:
        raise ValueError(f"Tiling {tiling} does not divide grid {grid}.")
    tile_grid = tuple(
        dim // tile for dim, tile in zip(grid, tiling, strict=True))
    grid = (*tile_grid, *tiling)

  grid_size = 1
  for dim in grid:
    grid_size = grid_size * dim
  grid_size = jnp.astype(grid_size, axis_index.dtype)

  def decorator(body):
    def wrapper(wave_step, carry):
      nonlocal body
      step = wave_step * axis_size + axis_index
      # The loop below is conceptually ``jnp.unravel_index``, but it uses
      # ``lax`` APIs instead of ``jax.numpy`` to minimize the number of
      # primitives used.
      index = []
      for grid_dim in reversed(grid):
        grid_dim = lax.convert_element_type(grid_dim, step.dtype)
        index.append(lax.rem(step, grid_dim))
        step = lax.div(step, grid_dim)
      index.reverse()

      if tiling:
        # Recompute index as if the grid was not tiled.
        tile_indices, subtile_indices = index[:len(tiling)], index[len(tiling):]
        untiled_index = []
        for sub_idx, tile_idx, tile_dim in zip(
            subtile_indices, tile_indices, tiling, strict=True):
          untiled_index.append(sub_idx + tile_idx * tile_dim)
        index = untiled_index

      loop_info = NDLoopInfo(
          index=tuple(index),
          local_index=wave_step,
          num_local_steps=upper
      )
      if init_carry is None:
        body(loop_info)
      else:
        return body(loop_info, carry=carry)

    upper = lax.div(
        grid_size, jnp.astype(axis_size, axis_index.dtype)
    ) + lax.convert_element_type(
        axis_index < grid_size % axis_size, axis_index.dtype
    )
    return lax.fori_loop(0, upper, wrapper, init_carry)
  return decorator


def format_tcgen05_sparse_metadata(meta, operand_dtype):
  """Formats the sparse metadata for tcgen05.mma into the expected format.

  See
  https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-sparse-matrices-sparsity-selector-kind-f16-m128-256
  for the documentation of the required layouts. The array can be copied into
  SMEM, from where ``plgpu.async_copy_sparse_metadata_to_tmem`` can be used to
  copy it over to TMEM. The formatting of the array depends on the data type of
  the operands to the sparse MMA operation.

  Args:
    meta: Metadata of shape (M, K // 4, 2).
    dtype: Data type of MMA operands.
  """
  if meta.dtype != dtypes.uint2:
    raise ValueError(f"Expected metadata dtype to be uint2, got: {meta.dtype}")
  if meta.ndim != 3:
    raise ValueError(
        "Expected metadata to be 3-dimensional (M, K // 4, 2), but it is"
        f" {meta.ndim}D"
    )
  m, k, _2 = meta.shape
  if _2 != 2:
    raise ValueError(
        "Expected the trailing dimension of the metadata to be 2, got:"
        f" {meta.shape[-1]}"
    )
  k *= 2
  bitsize = dtypes.itemsize_bits(operand_dtype)
  if bitsize == 8:
    meta_tiled = meta.reshape(m // 128, 128, k // 64, 64).transpose(0, 2, 1, 3)
  elif bitsize == 16:
    meta_tiled = meta.reshape(m // 128, 8, 2, 8, k // 64, 4, 2, 8).transpose(0, 4, 1, 6, 3, 5, 2, 7)
  else:
    raise NotImplementedError(
        f"Sparse metadata format not implemented for {operand_dtype=}"
    )
  return meta_tiled.reshape(m // 128, k // 64, 128, 64)


def find_swizzle(minor_dim_bits: int, what: str = ""):
  """Returns the largest swizzle that can be applied to a memory region.

  Swizzling is usually necessary when dealing with 2D data in SMEM, especially
  if the reference is used as an MMA operand. The returned swizzle is usually
  applied as ``plgpu`` transform::

    transforms = (
        plgpu.TilingTransform((8, 8 * swizzle // elem_bits)),
        plgpu.SwizzleTransform(swizzle))
    )

  Args:
    minor_dim_bits: The number of bits in the minor (last) dimension of the
      memory region. Usually computed as ``dim_size * jnp.finfo(dtype).bits``.
    what: A string describing the operand for which the swizzle is being
      computed. Improves the error message if specified.
  """
  for swizzle_bytes in (128, 64, 32, 16):
    if minor_dim_bits % (swizzle_bytes * 8) == 0:
      return swizzle_bytes
  if what:
    what = " for " + what
  raise ValueError(
      f"No valid out swizzle{what}: minor dimension has"
      f" {minor_dim_bits} bits, which is not a multiple of 128 (16 bytes)"
  )


def planar_snake(
    lin_idx: jax.Array,
    shape: tuple[int | jax.Array, int | jax.Array],
    minor_dim: int,
    tile_width: int,
):
  """Converts a linear index into an index into shape, trying to optimize locality.

  The "space filling curve" this function computes splits the minor dimension
  into tiles of length ``tile_width``. Every other tile has its major dimension
  inverted, so that the iteration order "snakes around" when going from one tile
  to another.

  For a shape of (8, 8), ``minor_dim=0`` and ``tile_width=2``, the iteration
  order is::

       0   2   4   6   8  10  12  14
       1   3   5   7   9  11  13  15
      30  28  26  24  22  20  18  16
      31  29  27  25  23  21  19  17
      32  34  36  38  40  42  44  46
      33  35  37  39  41  43  45  47
      62  60  58  56  54  52  50  48
      63  61  59  57  55  53  51  49

  Notice how each pair of rows forms a tile (``minor_dim=0``, ``tile_width=2``)
  and when moving from one tile to another, the indices increase along columns
  in one of them and decrease in the other.
  """
  tile_width_is_power_of_2 = (tile_width & (tile_width - 1)) == 0
  major_size_is_power_of_2 = (
      isinstance(shape[1 - minor_dim], int)
      and shape[1 - minor_dim] & (shape[1 - minor_dim] - 1) == 0
  )
  tile_width = jnp.int32(tile_width)  # pyrefly: ignore[bad-assignment]
  major_size = jnp.int32(shape[1 - minor_dim])
  minor_size = jnp.int32(shape[minor_dim])
  tile_size = tile_width * major_size

  lax_divmod = lambda a, b: (lax.div(a, b), lax.rem(a, b))
  num_full_tiles, last_tile_width = lax_divmod(minor_size, tile_width)
  is_full_tile = lin_idx < num_full_tiles * tile_size

  # If `tile_width` is a power of 2, we branch, as we expect the first branch
  # to be significantly faster. Otherwise, branchless is better.
  if tile_width_is_power_of_2:
    tile_idx, lin_idx_within_tile = lax_divmod(lin_idx, tile_size)
    major, minor_within_tile = lax.cond(
        is_full_tile,
        lambda: lax_divmod(lin_idx_within_tile, tile_width),
        lambda: lax_divmod(lin_idx_within_tile, last_tile_width),
    )
  else:

    def full():
      # We express the calculation differently here so if `major_size` is a
      # power of two, at least one of the divmods will be cheap.
      line_idx, minor = lax_divmod(lin_idx, tile_width)
      tile_idx, major = lax_divmod(line_idx, major_size)
      return tile_idx, major, minor

    def last():
      lin_idx_within_tile = lin_idx - num_full_tiles * tile_size
      return num_full_tiles, *lax_divmod(lin_idx_within_tile, last_tile_width)

    if major_size_is_power_of_2:
      tile_idx, major, minor_within_tile = lax.cond(is_full_tile, full, last)
    else:
      sel = functools.partial(lax.select, is_full_tile)
      tile_idx, major, minor_within_tile = jax.tree.map(sel, full(), last())

  is_even_tile = lax.rem(tile_idx, jnp.int32(2)) == 0
  major = lax.select(is_even_tile, major, major_size - 1 - major)
  minor = tile_idx * tile_width + minor_within_tile
  return (minor, major) if minor_dim == 0 else (major, minor)


class DynamicSchedulingLoop[F, R](Protocol):
  """Protocol for the decorator returned by ``dynamic_scheduling_loop``."""

  def __call__(self, body: F, /) -> R:
    ...

  def get_allocations(self) -> dict[str, Any]:
    ...


@overload
def dynamic_scheduling_loop(
    grid_names: Sequence[Hashable],
    *,
    thread_axis: Hashable | None = None,
    cluster_axes: tuple[str | tuple[str, ...], ...] = (),
    init_carry: None = None,
    allocations: dict[str, Any] | None = None,
) -> DynamicSchedulingLoop[Callable[[NDLoopInfo], None], None]:
  ...


@overload
def dynamic_scheduling_loop[T](
    grid_names: Sequence[Hashable],
    *,
    thread_axis: Hashable | None = None,
    cluster_axes: tuple[str | tuple[str, ...], ...] = (),
    init_carry: T,
    allocations: dict[str, Any] | None = None,
) -> DynamicSchedulingLoop[Callable[[NDLoopInfo, T], T], T]:
  ...


def dynamic_scheduling_loop(
    grid_names,
    thread_axis = None,
    cluster_axes = (),
    init_carry = None,
    allocations = None):
  """A loop over program instances using dynamic work scheduling.

  This loop will iterate through available program instances until all
  work has been scheduled. The kernel should be instantiated with a grid
  equal to the logical amount of work to be done (as opposed to a persistent
  kernel where the grid is set to the number of cores). Each core running
  this loop will continuously query the next available block of work and
  the loop will terminate when the entire grid has been scheduled.

  Example usage::

    @plgpu.dynamic_scheduling_loop(grid_names)
    def body(loop_info):
      work(loop_info.index)  # do work...

  By default, the loop allocates its scheduling state itself, which requires
  all threads to call it together. To run a separate loop in each thread (for
  example, under ``pl.when`` on the thread index), allocate the state once
  beforehand by passing the result of ``get_allocations`` on the returned
  decorator to ``pl.run_scoped`` with ``collective_axes=thread_axis``, and
  pass the provided refs to every loop as ``allocations``::

    loop = functools.partial(
        plgpu.dynamic_scheduling_loop, grid_names, thread_axis="wg"
    )

    @functools.partial(
        pl.run_scoped,
        allocs=loop().get_allocations(),
        collective_axes="wg",
    )
    def _(allocs):
      @pl.when(lax.axis_index("wg") == 0)
      def _():
        @loop(allocations=allocs)
        def body(loop_info):
          ...

      ...  # One loop for every other thread.

  Args:
    grid_names: The names of the axes in the grid.
    thread_axis: The name of the thread axis. This must be passed in if
      the kernel uses multiple threads.
    cluster_axes: The name of **all** cluster axes. This must be passed in if
      the kernel uses a cluster size > 1.
    init_carry: An optional initial carry for the loop. If passed in, the
      body function should expect a ``carry`` keyword argument and return
      the next carry value.
    allocations: The allocations provided by ``pl.run_scoped`` when the result
      of calling ``get_allocations`` on the returned decorator is passed to
      ``pl.run_scoped``. If not passed in, the loop allocates its own state.

  Returns:
    A decorator that runs the loop over the decorated body. Its
    ``get_allocations`` method returns the scoped allocations needed by the
    loop.
  """
  num_slots = 2
  num_threads = 1 if thread_axis is None else lax.axis_size(thread_axis)
  user_carry = init_carry

  def get_allocations():
    if cluster_axes:
      cancel_used_barrier = gpu_core.ClusterBarrier(
          collective_axes=cluster_axes,
          num_arrivals=num_threads,
          num_barriers=num_slots,
      )
    else:
      cancel_used_barrier = gpu_core.Barrier(
          num_arrivals=num_threads,
          num_barriers=num_slots,
      )
    return dict(
        try_cancel_buffer=gpu_core.TryClusterCancelResult(num_slots),
        try_cancel_barrier=gpu_core.Barrier(
            num_arrivals=num_threads,
            num_barriers=num_slots,
        ),
        cancel_used_barrier=cancel_used_barrier,
    )

  def decorator(body):
    def _scoped(try_cancel_buffer, try_cancel_barrier, cancel_used_barrier):
      def try_cancel_cond(carry):
        _, success, _, _ = carry
        return success

      def try_cancel_body(carry):
        grid_idx, _, wave_step, user_carry = carry
        loop_info = NDLoopInfo(
            index=grid_idx, local_index=wave_step, num_local_steps=None
        )
        slot = lax.rem(wave_step, jnp.int32(num_slots))

        @pallas_helpers.when(wave_step >= num_slots)
        def wait_until_slot_available():
          gpu_primitives.barrier_wait(cancel_used_barrier.at[slot])
          inline_ptx(_FENCE_PROXY_ASYNC_GENERIC_ACQUIRE_SHARED_CLUSTER)

        gpu_primitives.try_cluster_cancel(
            try_cancel_buffer.at[slot],
            try_cancel_barrier.at[slot],
            collective_axes=(
                *cluster_axes,
                *(() if thread_axis is None else (thread_axis,)),
            ),
        )

        if user_carry is None:
          body(loop_info)
        else:
          user_carry = body(loop_info, carry=user_carry)

        gpu_primitives.barrier_wait(try_cancel_barrier.at[slot])
        grid_idx, success = gpu_primitives.query_cluster_cancel(
            try_cancel_buffer.at[slot], grid_names=grid_names
        )
        inline_ptx(_FENCE_PROXY_ASYNC_GENERIC_RELEASE_SHARED_CTA)
        if cluster_axes:
          # A `ClusterBarrier` emits only one arrival per warpgroup per target
          # CTA, so sync every thread in the warpgroup after reading
          # `try_cancel_buffer` and running the proxy release fence before
          # releasing the slot.
          _warpgroup_barrier()
        gpu_primitives.barrier_arrive(cancel_used_barrier.at[slot])
        return (grid_idx, success, wave_step + jnp.int32(1), user_carry)

      grid_idx = tuple(map(lax.axis_index, grid_names))
      init_carry = (grid_idx, True, jnp.int32(0), user_carry)
      final_carry = lax.while_loop(try_cancel_cond, try_cancel_body, init_carry)
      _, _, num_steps, final_user_carry = final_carry
      num_barriers_to_reset = lax.min(num_steps, jnp.int32(num_slots))

      @pallas_helpers.loop(jnp.int32(0), num_barriers_to_reset)
      def reset_cancel_barrier(slot):
        gpu_primitives.barrier_wait(cancel_used_barrier.at[slot])

      return None if user_carry is None else final_user_carry

    if allocations is not None:
      return _scoped(**allocations)
    return pallas_primitives.run_scoped(
        _scoped, **get_allocations(), collective_axes=thread_axis
    )

  decorator.get_allocations = get_allocations  # pyrefly: ignore[missing-attribute]
  return decorator


_FENCE_PROXY_ASYNC_GENERIC_ACQUIRE_SHARED_CLUSTER = (
    "fence.proxy.async::generic.acquire.sync_restrict::shared::cluster.cluster;"
)
_FENCE_PROXY_ASYNC_GENERIC_RELEASE_SHARED_CTA = (
    "fence.proxy.async::generic.release.sync_restrict::shared::cta.cluster;"
)


@gpu_primitives.inline_mgpu()
def _warpgroup_barrier(_):
  mgpu.warpgroup_barrier()


def inline_ptx(asm: str):
  """Inserts inline PTX assembly."""

  @gpu_primitives.inline_mgpu()
  def ptx(_):
    void = ir.Type.parse("!llvm.void")
    llvm.inline_asm(void, [], asm, "", has_side_effects=True)

  ptx()


def warp_map(f: Callable[[jax.Array], None], /) -> None:
  """Runs a function with single warp semantics, passing it the warp ID."""
  mesh = gpu_core.WarpMesh(axis_name=object())
  mpmd.mpmd_map([(mesh, lambda: f(lax.axis_index(mesh.axis_name)))])()
