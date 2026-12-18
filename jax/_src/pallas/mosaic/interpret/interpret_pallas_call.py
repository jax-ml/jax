# Copyright 2024 The JAX Authors.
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

from collections.abc import Callable
import contextlib
import dataclasses
import enum
import functools
import itertools
import math
import threading
from typing import Any, Literal

import jax
from jax import lax
from jax._src import callback
from jax._src import config
from jax._src import core as jax_core
from jax._src import frozen_dict
from jax._src import pjit
from jax._src import source_info_util
from jax._src import state
from jax._src import tree_util
from jax._src.interpreters import mlir
from jax._src.pallas import core as pallas_core
from jax._src.pallas import primitives
from jax._src.pallas.mosaic import core as mosaic_core
from jax._src.pallas.mosaic import pipeline as mosaic_pipeline
from jax._src.pallas.mosaic import primitives as mosaic_primitives
from jax._src.pallas.mosaic import tpu_info
from jax._src.pallas.mosaic.interpret import shared_memory as memory
from jax._src.pallas.mosaic.interpret.race_detection_state import RaceDetectionState
from jax._src.pallas.mosaic.interpret.thread_map import thread_map
from jax._src.pallas.mosaic.interpret.thread_map import TOP_LEVEL_TOKEN_VALUE
import jax._src.pallas.mosaic.interpret.utils as interpret_utils
from jax._src.pallas.mosaic.interpret.params import InterpretParams
from jax._src.state import discharge as state_discharge
from jax._src.state import indexing
from jax._src.state import primitives as state_primitives
from jax._src.typing import Array
from jax._src.util import (
    safe_map,
    safe_zip,
    split_list
)
import jax.numpy as jnp
import numpy as np

Token = np.ndarray

map, unsafe_map = safe_map, map
zip, unsafe_zip = safe_zip, zip


def fail(e: Exception, token, device_id: int | None = None):
  del device_id  # A failed thread is only recorded if the core is also known.
  shared_memory = _get_shared_memory()
  shared_memory.set_failed(
      e, top_level=int(token) == TOP_LEVEL_TOKEN_VALUE
  )


def fail_on_exception(func):
  @functools.wraps(func)
  def wrapper(*args, **kwargs):
    shared_memory = _get_shared_memory()

    try:
      # TODO(jburnim): Pass `shared_memory` to `func`, so it does not have to
      # call `_get_shared_memory` again?
      shared_memory.check_failed()
      return func(*args, **kwargs)
    except Exception as e:
      # NOTE: If args is long enough, for the decorated function:
      #   - `token` is always args[0]
      #   - `device_id` is always args[1]
      #   - `local_core_id` is always args[2]
      token = int(args[0])
      device_id = None
      local_core_id = None
      if len(args) > 1:
        try:
          device_id = int(args[1])
        except:
          pass
      if len(args) > 2:
        try:
          local_core_id = int(args[2])
        except:
          pass
      failed_thread = None
      if device_id is not None and local_core_id is not None:
        failed_thread = (device_id, local_core_id)
      shared_memory.set_failed(
          e, failed_thread=failed_thread,
          # NOTE: To avoid having to pass around a separate value to track
          # whether or not this callback is running at the "top level" (vs.
          # inside of a thread_map), we set the token to a specific value for
          # the top-level interpret_pallas_call/_interpret_jaxpr calls vs.
          # those inside thread_map.
          top_level=(token == TOP_LEVEL_TOKEN_VALUE))
      raise

  return wrapper


@contextlib.contextmanager
def force_tpu_interpret_mode(params: InterpretParams = InterpretParams()):
  """Context manager that forces TPU interpret mode under its dynamic context.

  TPU interpret mode is a way run Pallas TPU kernels on CPU, while simulating
  a TPU's shared memory (HBM, VMEM, etc.), communication (remote and local
  DMAs), and synchronization operations (semaphores, barriers, etc.).  This mode
  is intended for debugging and testing.  See :class:`InterpretParams` for
  additional information.

  Args:
    params: an instance of :class:`InterpretParams`.  Any call to
      :func:`jax.pallas.pallas_call` or
      :func:`jax.experimental.pallas.core_map` that is traced under this context
      manager will be run with ``interpret=params``.  When ``params`` is not
      ``None``, this will cause those calls to run with TPU interpret mode.
  """
  prev = config.pallas_tpu_interpret_mode_context_manager.swap_local(params)
  try:
    yield
  finally:
    config.pallas_tpu_interpret_mode_context_manager.set_local(prev)


def set_tpu_interpret_mode(params: InterpretParams = InterpretParams()):
  config.pallas_tpu_interpret_mode_context_manager.set_global(params)


# TODO(jburnim): Do we want to support multiple instances of SharedMemory?
# Maybe for running multiple distinct interpreted computations in parallel?
_shared_memory: memory.SharedMemory | None = None
_shared_memory_init_lock = threading.Lock()
races: RaceDetectionState[memory.SharedMemory.ThreadKey] | None = None
dma_id_counter: interpret_utils.Counter | None = None


def reset_tpu_interpret_mode_state():
  """Resets all global, shared state used by TPU interpret mode.

  TPU interpret mode uses global, shared state for simulating memory buffers
  and semaphores, for race detection, etc., when interpreting a kernel.
  Normally, this shared state is cleaned up after a kernel is interpreted.

  But if an exception is thrown while interpreting a kernel, the shared state
  is not cleaned up, allowing the simulated TPU state to be examined for
  debugging purposes.  In this case, the shared state must be reset before
  any further kernels are interpreted.
  """
  global _shared_memory, races, dma_id_counter
  with _shared_memory_init_lock:
    _shared_memory = None
    races = None
    dma_id_counter = None


def _get_shared_memory() -> memory.SharedMemory:
  assert _shared_memory is not None
  return _shared_memory


def _clear_shared_memory():
  global _shared_memory
  with _shared_memory_init_lock:
    _shared_memory = None


def ordering_barrier(token):
  return token


def _initialize_shared_memory(
    token, device_id, num_devices, num_cores_per_device, *, interpret_params
):
  global _shared_memory, races, dma_id_counter
  del device_id

  num_devices = int(num_devices)
  num_cores_per_device = int(num_cores_per_device)
  num_cores = num_devices * num_cores_per_device

  with _shared_memory_init_lock:
    if _shared_memory is None:
      vector_clock_size = interpret_params.get_vector_clock_size(num_devices)
      races = RaceDetectionState(on_race=interpret_params.on_race)
      dma_id_counter = interpret_utils.Counter(100)
      _shared_memory = memory.SharedMemory(
          num_devices=num_devices,
          num_cores_per_device=num_cores_per_device,
          out_of_bounds_reads=interpret_params.out_of_bounds_reads,
          buffer_bounds=interpret_params.buffer_bounds,
          dma_execution_mode=interpret_params.dma_execution_mode,
          uninitialized_memory=interpret_params.uninitialized_memory,
          detect_races=interpret_params.detect_races,
          vector_clock_size=vector_clock_size,
          barrier=threading.Barrier(
              num_devices, action=_update_clocks_for_global_barrier
          ),
          clean_up_barrier=threading.Barrier(
              num_devices, action=_clear_shared_memory
          ),
          logging_mode=interpret_params.logging_mode,
          exact_dma_clock_slots=interpret_params.exact_dma_clock_slots,
      )
  assert _shared_memory.num_cores == num_cores
  return token


@fail_on_exception
def _update_clocks_for_device_barrier(token, device_id):
  """Synchronizes the vector clocks for the cores on the given device."""
  shared_memory = _get_shared_memory()
  shared_memory.update_clocks_for_device_barrier(int(device_id))
  return token


def _update_clocks_for_global_barrier():
  """Synchronizes all vector clocks."""
  shared_memory = _get_shared_memory()
  cores = [
    (device_id, core_id)
    for device_id in range(shared_memory.num_devices)
    for core_id in range(shared_memory.num_cores_per_device)
  ]
  shared_memory.update_clocks(cores)


@fail_on_exception
def _barrier(token, device_id):
  del device_id
  shared_memory = _get_shared_memory()
  if shared_memory.num_devices > 1:
    try:
      shared_memory.barrier.wait()
    except threading.BrokenBarrierError:
      shared_memory.check_failed()
      raise
  return token


@fail_on_exception
def _clean_up_shared_memory(token, device_id):
  del device_id
  shared_memory = _get_shared_memory()
  # NOTE: We rely on the fact that `clean_up_barrier.wait()` will not raise.
  # Otherwise, we could end up waiting on the barrier once here, and then again
  # in the fail_on_exception wrapper -- so the barrier could complete without
  # all devices having reached it.
  shared_memory.clean_up_barrier.wait()
  return token


@fail_on_exception
def _check_for_revisiting(
    token, device_id, local_core_id, loop_idx, output_blocks
):
  device_id = int(device_id)
  local_core_id = int(local_core_id)
  loop_idx = tuple(int(x) for x in loop_idx)
  try:
    output_blocks = jax.tree.map(int, output_blocks)
  except:
    raise ValueError('Advanced indexers are not supported on TPU')
  output_ranges = [
      interpret_utils.to_range(b) if b is not None else None
      for b in output_blocks
  ]

  shared_memory = _get_shared_memory()
  past_output_ranges = shared_memory.output_ranges[(device_id, local_core_id)]
  if not past_output_ranges:
    past_output_ranges.append((loop_idx, output_ranges))
    return token

  for i in range(len(output_ranges)):
    if output_ranges[i] is None:
      continue
    if past_output_ranges[-1][1][i] == output_ranges[i]:
      continue
    # TODO(jburnim): Do something constant time instead of linear here.
    past_idxs = [
        j
        for j, ors in enumerate(past_output_ranges)
        if ors[1][i] == output_ranges[i]
    ]
    if past_idxs:
      raise RuntimeError(
          f'Revisited block {output_ranges[i]} of output {i} in iteration '
          f'{loop_idx}. The block was previously visited in iterations '
          f'{past_output_ranges[past_idxs[0]][0]} through '
          f'{past_output_ranges[past_idxs[-1]][0]} .'
      )

  past_output_ranges.append((loop_idx, output_ranges))
  return token


@fail_on_exception
def _validate(token, device_id):
  device_id = int(device_id)

  shared_memory = _get_shared_memory()
  semaphores = shared_memory.get_sempahores_with_nonzero_count(device_id)
  if semaphores:
    sem, global_core_id = semaphores[0]
    # TODO(jburnim): Make this raise an error, but in a way that doesn't
    # cause other devices to hang later in `_clean_up_shared_memory`.
    print(
        f'Semaphore {sem.formatted_id} has non-zero count for {device_id}'
        f' (global core {global_core_id}) at kernel exit:'
        f' {sem.count_by_core[global_core_id]}'
    )
  return token


def _get_padded_shape(
    logical_shape: tuple[int, ...], dtype: jnp.dtype
) -> tuple[int, ...]:
  # Do not pad scalars.
  if logical_shape == ():
    return ()

  # TODO(nrink): Replace this assertion with raising an exception early if
  # dtype `float64` is used in TPU interpret mode. (`float64` has itemsize
  # of 8, and an itemsize > 4 will cause infinite looping in `infer_tiling`.)
  assert dtype.itemsize <= 4
  tile_shape = tpu_info.infer_tiling(
      jax.core.ShapedArray(shape=logical_shape, dtype=dtype)
  )

  result = []
  for dim, tile_dim in zip(logical_shape, tile_shape):
    # `tpu_info.infer_tiling` returns a tuple of `None` if its argument has no
    # `dtype` attribute (but we did pass a `dtype` above).
    assert tile_dim is not None
    result.append(((dim + tile_dim - 1) // tile_dim) * tile_dim)
  return tuple(result)


def _get_with_padding(
    x: np.ndarray,
    padded_shape: tuple[int, ...],
    uninitialized_memory: Literal['nan', 'zero'],
) -> np.ndarray:
  uninitialized_value = interpret_utils.get_uninitialized_value(
      x.dtype, uninitialized_memory
  )
  result = np.full(padded_shape, uninitialized_value, x.dtype)
  result[tuple(slice(0, dim) for dim in x.shape)] = x
  return result


def _check_not_barrier_semaphore(sem_ref, op_name: str):
  if sem_ref is None:
    return
  sem_var, _ = mosaic_primitives._get_ref_and_transforms(sem_ref)
  if (
      sem_var is not None
      and isinstance(sem_var.aval, state.AbstractRef)
      and isinstance(sem_var.aval.dtype, pallas_core.BarrierSemaphore)
  ):
    raise ValueError(f'Cannot use a barrier semaphore in `{op_name}`.')


@fail_on_exception
def _allocate_buffer(
    token: Array,
    device_id: Array,
    local_core_id: Array | None,
    memory_space: Array,
    val: Array,
    padded_shape: tuple[int, ...] | None = None,
    source_info: source_info_util.SourceInfo | None = None,
):
  """Allocates a memory buffer on the device with id `device_id` and core with id `local_core_id`.

  Args:
    device_id: Singleton array holding the device id where the buffer will be
      allocated.
    local_core_id: None or singleton array holding the core id where the buffer
      will be allocated. If None, a buffer will be allocated on each cores on
      the device.
    memory_space: Singleton array indicating the memory space to allocate the
      buffer in. If the corresponding memory space is "any" or "hbm", only one
      buffer is allocated for the device (with `local_core_id` asserted to be
      `None`) and it is keyed under local core ID 0.
    val: Array of values to initialize the allocated buffer with.
    padded_shape: If not None, the shape to pad the buffer to.
    source_info: Information about the source code location of the allocation.

  Returns:
    Integer id for the allocated buffer.
  """
  device_id: int = int(device_id)  # pyrefly: ignore[redefinition]
  memory_space_str = TPU_MEMORY_SPACE_NAMES[int(memory_space)]
  value = np.array(val)
  del memory_space, val

  shared_memory = _get_shared_memory()

  logical_shape = value.shape
  if padded_shape is not None:
    value = _get_with_padding(
        value, padded_shape, shared_memory.uninitialized_memory
    )

  assert memory_space_str != 'any'
  if memory_space_str == 'hbm':
    assert local_core_id is None
  if local_core_id is None:
    local_core_id_int = 0
    local_core_ids = tuple(range(shared_memory.num_cores_per_device))
  else:
    local_core_id_int = int(local_core_id)
    local_core_ids = (local_core_id_int,)
  del local_core_id

  local_core_id_to_buffer_id: dict[int, int] = {}
  for lci in local_core_ids:
    buffer_id = shared_memory.get_next_buffer_id((device_id, lci))
    local_core_id_to_buffer_id[lci] = buffer_id
    if memory_space_str == 'hbm':
      # If allocating in HBM (only possible at kernel entry), allocate a single
      # device-wide buffer keyed under core ID 0. Each local core calls
      # `get_next_buffer_id` so buffer IDs stay aligned across cores, while
      # `allocate_buffer` is a no-op once the key exists.
      key = (memory_space_str, buffer_id, device_id, 0)
    else:
      key = (memory_space_str, buffer_id, device_id, lci)
      if len(local_core_id_to_buffer_id) > 0:
        # If we are allocating more than one buffer, we must make additional
        # copies of `val` so that each buffer is a distinct ndarray.
        value = value.copy()

    if lci == 0 or memory_space_str != 'hbm':
      shared_memory.allocate_buffer(
          key,
          ref_count=1,
          value=value,
          logical_shape=logical_shape,
          logging_info=interpret_utils.TPULoggingInfo(
              device_id=device_id,
              local_core_id=lci,
              source_info=source_info,
          ),
      )

  # The buffer ids should always be kept in sync across all cores.
  assert all(
      buffer_id == local_core_id_to_buffer_id[local_core_id_int]
      for buffer_id in local_core_id_to_buffer_id.values()
  )
  # TODO(jburnim): Raise an error if buffer_id is too big for int32.
  return token, np.int32(local_core_id_to_buffer_id[local_core_id_int])


def _call_allocate_buffer(
    token,
    device_id,
    local_core_id,
    memory_space,
    val,
    interpret_params: InterpretParams,
    source_info: source_info_util.SourceInfo | None = None,
):
  """Stages out a call to `_allocate_buffer` for a buffer holding `val`."""
  # The padded shape depends on the TPU that the tracing context targets (see
  # `InterpretParams.buffer_bounds`), which the callback does not see.
  padded_shape = None
  if (
      interpret_params.buffer_bounds == 'padded'
      and memory_space is not mosaic_core.MemorySpace.SMEM
  ):
    padded_shape = _get_padded_shape(val.shape, np.dtype(val.dtype))
  return callback.io_callback(
      functools.partial(
          _allocate_buffer, padded_shape=padded_shape, source_info=source_info
      ),
      (TOKEN_SHAPE_DTYPE, jax.ShapeDtypeStruct((), jnp.int32)),
      token,
      device_id,
      local_core_id,
      TPU_MEMORY_SPACE_IDXS[memory_space],
      val,
  )


def _local_core_id_or_zero_if_hbm(local_core_id: int, memory_space: str) -> int:
  if memory_space in ['any', 'hbm']:
    return 0
  return local_core_id


@fail_on_exception
def _deallocate_buffer(
    token, device_id, local_core_id, memory_space, buffer_id, source_info=None
):
  device_id = int(device_id)
  local_core_id = int(local_core_id)
  memory_space = TPU_MEMORY_SPACE_NAMES[int(memory_space)]
  buffer_id = int(buffer_id)

  assert memory_space not in ('any', 'hbm')

  shared_memory = _get_shared_memory()
  key = (memory_space, buffer_id, device_id, local_core_id)
  shared_memory.deallocate_buffer(
      key,
      logging_info=interpret_utils.TPULoggingInfo(
          device_id=device_id,
          local_core_id=local_core_id,
          source_info=source_info,
      ),
  )
  return token


@fail_on_exception
def _allocate_semaphores(
    token: Array, device_id: Array, local_core_id: Array | None, shape: Array
):
  """Allocates semaphores on the device with id `device_id` and core with id `local_core_id`.

  The number of semaphores allocated is given by the product of the entries in
  `shape`.

  Since for each semaphore id there is really only one global `Semaphore`
  object, 'allocation' of semaphores per device and core here means that the
  internal counter of semaphore ids that is held by `SharedMemory` is
  incremented for each the device and core (or for all cores on the dive if
  argument `local_core_id` is None, see below).

  Args:
    device_id: Singleton array holding the id for the device where the
      semaphores will be allocated.
    local_core_id: None or singleton array holding the id for the core where the
      semaphores will be allocated. If None, semaphores will be allocated on all
      cores on the device.
    shape: Shape of the semaphore array to allocate.

  Returns:
    Array of semaphore ids.
  """
  device_id: int = int(device_id)  # pyrefly: ignore[redefinition]
  shape: tuple[int, ...] = tuple(map(int, shape))  # pyrefly: ignore[redefinition]
  num_semaphores = math.prod(shape)

  shared_memory = _get_shared_memory()

  if local_core_id is None:
    local_core_id_int = 0
    global_core_ids = shared_memory.get_global_core_ids(device_id)
  else:
    local_core_id_int = int(local_core_id)
    global_core_ids = (
        shared_memory.get_global_core_id(device_id, local_core_id_int),
    )
  del local_core_id

  global_core_id_to_semaphore_id = {}
  for gci in global_core_ids:
    semaphore_id = shared_memory.allocate_semaphores(gci, num_semaphores)
    global_core_id_to_semaphore_id[gci] = semaphore_id

  global_core_id = shared_memory.get_global_core_id(
      device_id, local_core_id_int
  )
  # The semaphore ids should always be kept in sync across all cores.
  assert all(
      semaphore_id == global_core_id_to_semaphore_id[global_core_id]
      for semaphore_id in global_core_id_to_semaphore_id.values()
  )

  # TODO(jburnim): Raise an error if any IDs are too big for int32.
  semaphore_id = global_core_id_to_semaphore_id[global_core_id]
  return token, np.arange(
      semaphore_id, semaphore_id + num_semaphores, dtype=np.int32
  ).reshape(shape)


TPU_MEMORY_SPACE_IDXS: dict[
    mosaic_core.MemorySpace
    | pallas_core.MemorySpace
    | jax_core.MemorySpace
    | None,
    int,
] = {v: i for i, v in enumerate(mosaic_core.MemorySpace)}
TPU_MEMORY_SPACE_NAMES = {
    i: v.value for i, v in enumerate(mosaic_core.MemorySpace)
}

# Inject ANY as the last memory space.
any_idx = len(TPU_MEMORY_SPACE_NAMES)
TPU_MEMORY_SPACE_NAMES[any_idx] = pallas_core.MemorySpace.ANY.value
TPU_MEMORY_SPACE_IDXS[pallas_core.MemorySpace.ANY] = any_idx

# Inject HOST as a memory space.
host_idx = len(TPU_MEMORY_SPACE_NAMES)
TPU_MEMORY_SPACE_NAMES[host_idx] = 'host'
TPU_MEMORY_SPACE_IDXS[jax_core.MemorySpace.Host] = host_idx

# Default to VMEM when no memory space is specified.
TPU_MEMORY_SPACE_IDXS[pallas_core.MemorySpace.DEFAULT] = TPU_MEMORY_SPACE_IDXS[
    mosaic_core.MemorySpace.VMEM
]


def get_barrier_semaphore(token, device_id, collective_id):
  del device_id
  collective_id = int(collective_id)
  shared_memory = _get_shared_memory()
  shared_memory.guarantee_semaphore_with_fixed_id(collective_id)
  return token, np.int32(collective_id)


def _to_int(x: int | Array | None) -> int | None:
  """Converts a value to an integer, or returns None if the value is None."""
  if x is None:
    return None
  return int(x)


@fail_on_exception
def get(
    token,
    device_id,
    local_core_id,
    memory_space,
    buffer_id,
    transforms,
    block_indices=None,
    grid_loop_idx=None,
    *,
    src_device_id=None,
    src_local_core_id=None,
    clock=None,
    source_info=None,
    input_name=None,
) -> tuple[Token, np.ndarray]:
  device_id = int(device_id)
  local_core_id = int(local_core_id)
  memory_space = TPU_MEMORY_SPACE_NAMES[int(memory_space)]
  buffer_id = int(buffer_id)
  try:
    transforms = jax.tree.map(int, transforms)
  except:
    raise ValueError('Advanced indexers are not supported on TPU')
  src_device_id = _to_int(src_device_id)
  src_local_core_id = _to_int(src_local_core_id)
  if input_name is not None:
    # NOTE: input_name, block_indices, and grid_loop_idx are set only if this
    # function is being called to read a block from a pallas_call input (at the
    # start of one iteration of the kernel body).
    assert block_indices is not None
    block_indices = tuple(int(x) for x in block_indices)
    assert grid_loop_idx is not None
    grid_loop_idx = tuple(int(x) for x in tuple(grid_loop_idx))

  shared_memory = _get_shared_memory()

  local_core_id_for_buffer = _local_core_id_or_zero_if_hbm(
      local_core_id, memory_space
  )

  key = (memory_space, buffer_id, device_id, local_core_id_for_buffer)
  read_range = interpret_utils.to_range(transforms)
  ret, (shape, dtype), clock_ = shared_memory.get_buffer_content(
      key,
      read_range,
      (device_id, local_core_id),
      logging_info=interpret_utils.TPULoggingInfo(
          device_id=device_id,
          local_core_id=local_core_id,
          source_info=source_info,
      ),
  )
  clock = clock if clock is not None else clock_

  # Compute the shape of the read value, assuming the read is fully in-bounds.
  # TODO(jburnim): We already know this shape in the Jaxpr where we insert a
  # callback to `get`.  Should we just pass the shape to `get`?
  # TODO(jburnim): Move to a helper function?
  full_read_shape: list[int] = []
  assert len(read_range) <= len(shape)
  for dim_size, idx_or_slice in itertools.zip_longest(
      shape, read_range, fillvalue=None
  ):
    assert isinstance(dim_size, int)
    if idx_or_slice is None:
      full_read_shape.append(dim_size)
    elif isinstance(idx_or_slice, int):
      continue
    else:
      dim_size = (idx_or_slice.stop - idx_or_slice.start) // idx_or_slice.step
      assert isinstance(dim_size, int)
      full_read_shape.append(dim_size)

  if (ret is None) or (tuple(full_read_shape) != ret.shape):
    if shared_memory.out_of_bounds_reads == 'raise':
      if source_info is None:
        ctx = contextlib.nullcontext()
      else:
        ctx = source_info_util.user_context(
            traceback=source_info.traceback, name_stack=source_info.name_stack
        )
      with ctx:
        if input_name is None:
          raise IndexError(
              'Out-of-bounds read of'
              f' ({device_id} {local_core_id} {memory_space} {buffer_id}):'
              f' reading [{read_range}] but buffer has shape {shape}.'
          )
        else:
          # Different error message when we are reading a block of an input,
          # to copy it to a buffer before invoking the kernel body.
          raise IndexError(
              f'Out-of-bounds block index {block_indices} for'
              f' input "{input_name}" in iteration {grid_loop_idx}'
              f' on device {device_id} (core {local_core_id}):'
              f' reading [{read_range}] but input has shape {shape}.'
          )
    # out_of_bounds_reads == "uninitialized"
    uninit_array = np.full(
        full_read_shape,
        interpret_utils.get_uninitialized_value(
            dtype, shared_memory.uninitialized_memory
        ),
        dtype=dtype,
    )
    if ret is None:
      ret = uninit_array
    else:
      uninit_array[tuple(slice(s) for s in ret.shape)] = ret
      ret = uninit_array

  if shared_memory.detect_races:
    if src_device_id is None:
      src_device_id = device_id
    if src_local_core_id is None:
      src_local_core_id = local_core_id
    assert races is not None
    assert clock is not None
    races.check_read(
        (src_device_id, src_local_core_id),
        clock,
        (memory_space, buffer_id, device_id, local_core_id_for_buffer),
        read_range,
        source_info=source_info,
    )

  return token, ret


@fail_on_exception
def store(
    token,
    device_id,
    local_core_id,
    memory_space,
    buffer_id,
    transforms,
    val,
    block_indices=None,
    grid_loop_idx=None,
    *,
    src_device_id=None,
    src_local_core_id=None,
    clock=None,
    source_info=None,
    output_name=None,
):
  device_id = int(device_id)
  local_core_id = int(local_core_id)
  memory_space = TPU_MEMORY_SPACE_NAMES[int(memory_space)]
  buffer_id = int(buffer_id)
  try:
    transforms = jax.tree.map(int, transforms)
  except:
    raise ValueError('Advanced indexers are not supported on TPU')
  val = np.array(val)
  src_device_id = _to_int(src_device_id)
  src_local_core_id = _to_int(src_local_core_id)
  if output_name is not None:
    # NOTE: output_name, block_indices, and grid_loop_idx are set only if this
    # function is being called to store a block into a pallas_call output (at
    # the end of one iteration of the kernel body).
    assert block_indices is not None
    block_indices = tuple(int(x) for x in block_indices)
    assert grid_loop_idx is not None
    grid_loop_idx = tuple(int(x) for x in tuple(grid_loop_idx))

  shared_memory = _get_shared_memory()

  local_core_id_for_buffer = _local_core_id_or_zero_if_hbm(
      local_core_id, memory_space
  )

  key = (memory_space, buffer_id, device_id, local_core_id_for_buffer)
  write_range = interpret_utils.to_range(transforms)
  in_bounds, (shape, _), clock_ = shared_memory.store_buffer_content(
      key,
      write_range,
      val,
      (device_id, local_core_id),
      logging_info=interpret_utils.TPULoggingInfo(
          device_id=device_id,
          local_core_id=local_core_id,
          source_info=source_info,
      ),
  )
  clock = clock if clock is not None else clock_

  if not in_bounds:
    if output_name is None:
      raise ValueError(
          'Out-of-bounds write of'
          f' ({device_id} {local_core_id} {memory_space} {buffer_id}):'
          f' writing [{write_range}] but buffer has shape {shape} .'
      )
    else:
      # Different error message when we are copying a kernel buffer to a
      # block of an output (just after a kernel invocation).
      raise IndexError(
          f'Out-of-bounds block index {block_indices} for'
          f' output "{output_name}" in iteration {grid_loop_idx}'
          f' on device {device_id} (core {local_core_id}):'
          f' reading [{write_range}] but output has shape {shape}.'
      )

  if shared_memory.detect_races:
    if src_device_id is None:
      src_device_id = device_id
    if src_local_core_id is None:
      src_local_core_id = local_core_id
    assert races is not None
    assert clock is not None
    races.check_write(
        (src_device_id, src_local_core_id),
        clock,
        (memory_space, buffer_id, device_id, local_core_id_for_buffer),
        write_range,
        source_info=source_info,
    )
  return token


@fail_on_exception
def swap(
    token,
    device_id,
    local_core_id,
    memory_space,
    buffer_id,
    transforms,
    val,
    mask,
    *,
    source_info=None,
):
  device_id = int(device_id)
  local_core_id = int(local_core_id)
  memory_space = TPU_MEMORY_SPACE_NAMES[int(memory_space)]
  buffer_id = int(buffer_id)
  try:
    transforms = jax.tree.map(int, transforms)
  except:
    raise ValueError('Advanced indexers are not supported on TPU')
  val = np.array(val)
  mask = np.array(mask) if mask is not None else None
  if mask is not None:
    assert mask.shape == val.shape

  shared_memory = _get_shared_memory()

  local_core_id_for_buffer = _local_core_id_or_zero_if_hbm(
      local_core_id, memory_space
  )

  key = (memory_space, buffer_id, device_id, local_core_id_for_buffer)
  read_write_range = interpret_utils.to_range(transforms)
  ret, (shape, _), clock = shared_memory.swap_buffer_content(
      key,
      read_write_range,
      val,
      mask,
      (device_id, local_core_id),
      logging_info=interpret_utils.TPULoggingInfo(
          device_id=device_id,
          local_core_id=local_core_id,
          source_info=source_info,
      ),
  )

  if ret is None:
    if mask is None:
      raise ValueError(
          'Out-of-bounds swap of'
          f' ({device_id} {local_core_id} {memory_space} {buffer_id}):'
          f' swapping [{read_write_range}] but buffer has shape'
          f' {shape} .'
      )
    else:
      # TODO(jburnim): Include indices of out-of-bounds locations where mask
      # is True.
      raise ValueError(
          'Out-of-bounds masked swap of'
          f' ({device_id} {local_core_id} {memory_space} {buffer_id}): swapping'
          f' [{read_write_range}] but buffer has shape {shape} . '
      )

  if shared_memory.detect_races:
    assert races is not None
    assert clock is not None
    races.check_write(
        (device_id, local_core_id),
        clock,
        (memory_space, buffer_id, device_id, local_core_id_for_buffer),
        read_write_range,
        source_info=source_info,
    )
  return token, ret


class DmaState(enum.Enum):
  STARTED = 0
  READ = 1
  COMPLETED = 2


@dataclasses.dataclass
class DMA:
  id: int

  src_device_id: int
  src_local_core_id: int
  src_memory_space: int
  src_buffer_id: int
  src_transforms: tuple[Any, ...]
  dst_device_id: int
  dst_local_core_id: int
  dst_memory_space: int
  dst_buffer_id: int
  dst_transforms: tuple[Any, ...]
  src_sem: memory.Semaphore | None
  dst_sem: memory.Semaphore
  virtual_device_id: int
  clock: memory.SharedMemory.VectorClock

  source_info: source_info_util.SourceInfo | None = None

  state: DmaState = DmaState.STARTED
  data: np.ndarray | None = None
  lock: threading.Lock = dataclasses.field(default_factory=threading.Lock)

  @property
  def data_size(self) -> int:
    assert self.data is not None
    return self.data.itemsize * self.data.size

  @property
  def detect_races(self) -> bool:
    return self.dst_sem.detect_races

  @property
  def src_global_core_id(self) -> int:
    return self.dst_sem.get_global_core_id(
        self.src_device_id, self.src_local_core_id
    )

  @property
  def dst_global_core_id(self) -> int:
    return self.dst_sem.get_global_core_id(
        self.dst_device_id, self.dst_local_core_id
    )

  def execute_read(self):
    """Executes the reading part of this DMA.

    Note that the caller must not hold the lock on the shared memory (because
    `get` is called in this method).
    """
    # Must acquire the lock on `self` because:
    #   - `self.state` is inspected and modified in this method.
    #   - `self.data` is assigned in this method.
    with self.lock:
      if self.state != DmaState.STARTED:
        return

      if self.detect_races:
        self.clock.inc(self.virtual_device_id)

      _, self.data = get.__wrapped__(
          None,
          self.src_device_id,
          self.src_local_core_id,
          self.src_memory_space,
          self.src_buffer_id,
          self.src_transforms,
          clock=self.clock.copy() if self.clock is not None else None,
          src_device_id=self.id,
          src_local_core_id=0,
          source_info=self.source_info,
      )
      assert self.data_size > 0

      if self.detect_races:
        self.clock.inc(self.virtual_device_id)

      # Signal the send semaphore.
      if self.src_sem is not None:
        self.src_sem.signal(
            self.data_size, self.src_global_core_id, clock=self.clock,
            logging_info=interpret_utils.TPULoggingInfo(
                device_id=self.src_device_id,
                local_core_id=self.src_local_core_id,
                source_info=self.source_info,
            ),
        )

      self.state = DmaState.READ

  def execute_write(self):
    """Executes the writing part of this DMA.

    Note that the caller must not hold the lock on the shared memory (because
    `store` is called in this method).
    """
    # Must acquire the lock on `self` because:
    #   - `self.state` is inspected and modified in this method.
    #   - `self.data` is assigned in this method.
    with self.lock:
      assert self.state in (DmaState.READ, DmaState.COMPLETED)
      if self.state == DmaState.COMPLETED:
        return
      assert self.data is not None

      if self.detect_races:
        self.clock.inc(self.virtual_device_id)

      store.__wrapped__(
          None,
          self.dst_device_id,
          self.dst_local_core_id,
          self.dst_memory_space,
          self.dst_buffer_id,
          self.dst_transforms,
          self.data,
          clock=self.clock.copy() if self.clock is not None else None,
          src_device_id=self.id,
          src_local_core_id=0,
          source_info=self.source_info,
      )
      assert self.data_size > 0

      if self.detect_races:
        self.clock.inc(self.virtual_device_id)

      self.dst_sem.signal(
          self.data_size, self.dst_global_core_id, clock=self.clock,
          logging_info=interpret_utils.TPULoggingInfo(
              device_id=self.dst_device_id,
              local_core_id=self.dst_local_core_id,
              source_info=self.source_info,
          ),
      )

      self.data = None
      self.state = DmaState.COMPLETED

  def execute_read_and_write(self):
    """Executes this DMA, both the reading and writing parts.

    Note that the caller must not hold the lock on the shared memory.
    """
    self.execute_read()
    self.execute_write()

@fail_on_exception
def dma_start(
    token,
    device_id,
    src_local_core_id,
    src_memory_space,
    src_id,
    src_transforms,
    src_shape,
    dst_memory_space,
    dst_id,
    dst_transforms,
    dst_shape,
    dst_sem_id,
    src_sem_id,
    dst_device_id,
    dst_local_core_id=None,
    source_info=None,
):
  shared_memory = _get_shared_memory()
  device_id = int(device_id)
  src_local_core_id = int(src_local_core_id)
  src_global_core_id = shared_memory.get_global_core_id(
      device_id, src_local_core_id
  )
  src_memory_space, src_id = int(src_memory_space), int(src_id)
  src_transforms = jax.tree.map(int, src_transforms)
  src_shape = tuple(int(d) for d in src_shape)
  dst_memory_space, dst_id = int(dst_memory_space), int(dst_id)
  dst_transforms = jax.tree.map(int, dst_transforms)
  dst_shape = tuple(int(d) for d in dst_shape)
  if any(d < 0 for d in src_shape) or any(d < 0 for d in dst_shape):
    raise ValueError(
        f'DMA shape cannot have negative dimensions: '
        f'src_shape={src_shape}, dst_shape={dst_shape}'
    )
  if src_shape != dst_shape:
    raise ValueError(
        f'DMA source and destination shapes must match: '
        f'src_shape={src_shape}, dst_shape={dst_shape}'
    )
  if 0 in src_shape:
    # Note: on real TPU Mosaic, a 0-byte DMA targeting a REGULAR semaphore
    # (count_dones=True) still increments the semaphore by 1. Interpret mode
    # currently models byte-counting DMA semaphores only.
    return token

  dst_sem_id = int(dst_sem_id)
  src_sem_id = int(src_sem_id) if src_sem_id is not None else None
  if dst_device_id is not None:
    dst_device_id = int(dst_device_id)
  else:
    dst_device_id = device_id
  if dst_local_core_id is not None:
    dst_local_core_id = int(dst_local_core_id)
  else:
    dst_local_core_id = src_local_core_id  # Same core on destination device as on source.
  dst_global_core_id = shared_memory.get_global_core_id(
      dst_device_id, dst_local_core_id
  )

  (src_sem, dst_sem), clock = shared_memory.get_semaphores_and_increment_clock(
      (src_sem_id, dst_sem_id), src_global_core_id
  )
  assert dst_sem is not None

  assert dma_id_counter is not None
  id = dma_id_counter.get_next()

  dma = DMA(
      id,
      device_id,
      src_local_core_id,
      src_memory_space,
      src_id,
      src_transforms,
      dst_device_id,
      dst_local_core_id,
      dst_memory_space,
      dst_id,
      dst_transforms,
      src_sem,
      dst_sem,
      virtual_device_id = shared_memory.get_dma_virtual_device_id(),
      clock=clock,  # pyrefly: ignore[bad-argument-type]
      source_info=source_info,
  )

  if shared_memory.dma_execution_mode == 'on_wait':
    if src_sem_id is None:
      shared_memory.append_semaphore_task(
          dst_sem_id, dst_global_core_id, dma.execute_read_and_write
      )
    else:
      shared_memory.append_semaphore_task(
          src_sem_id, src_global_core_id, dma.execute_read
      )
      shared_memory.append_semaphore_task(
          dst_sem_id,
          dst_global_core_id,
          # This task for the waiting semaphore with ID `dst_sem_id` may be
          # executed before the corresponding DMA task for the sending semaphore
          # that does the DMA read. We therefore have to append a read-and-write
          # task here, instead of just a write task. If the reading for the DMA
          # has already been executed, the DMA's state will indicate this and
          # the read-write-task appended here will do the write only.
          # (Alternatively, we could have the DMA write task wait on the
          # `send_semphore`. This issue with this approach is that we do not
          # know the number of bytes transferred that `send_semaphore` should be
          # waiting for until after the reader task is done.)
          dma.execute_read_and_write,
      )
    return token

  assert shared_memory.dma_execution_mode == 'eager'
  dma.execute_read_and_write()
  return token


@fail_on_exception
def dma_wait(
    token,
    device_id,
    local_core_id,
    sem_id,
    src_shape,
    dst_shape,
    read_dtype_itemsize,
    source_info=None,
):
  shared_memory = _get_shared_memory()

  device_id = int(device_id)
  local_core_id = int(local_core_id)
  sem_id = int(sem_id)
  src_shape = tuple(int(d) for d in src_shape)
  dst_shape = tuple(int(d) for d in dst_shape)
  if any(d < 0 for d in src_shape) or any(d < 0 for d in dst_shape):
    raise ValueError(
        f'DMA shape cannot have negative dimensions: '
        f'src_shape={src_shape}, dst_shape={dst_shape}'
    )
  if src_shape != dst_shape:
    raise ValueError(
        f'DMA source and destination shapes must match: '
        f'src_shape={src_shape}, dst_shape={dst_shape}'
    )
  size = math.prod(src_shape) * int(read_dtype_itemsize)

  global_core_id = shared_memory.get_global_core_id(device_id, local_core_id)

  (sem,), _ = shared_memory.get_semaphores_and_increment_clock(
      [sem_id], global_core_id
  )
  assert sem is not None
  sem.wait(
      size,
      global_core_id,
      has_tasks=True,
      logging_info=interpret_utils.TPULoggingInfo(
          device_id=device_id, local_core_id=local_core_id,
          source_info=source_info,
      ),
  )
  return token


@fail_on_exception
def semaphore_signal(
    token,
    device_id,
    local_core_id,
    sem_id,
    inc,
    target_device_id,
    target_local_core_id,
    source_info=None,
    is_fixed_id=False,
):
  shared_memory = _get_shared_memory()

  device_id = int(device_id)
  local_core_id = int(local_core_id)
  sem_id = int(sem_id)
  inc = int(inc)
  src_global_core_id = shared_memory.get_global_core_id(
      device_id, local_core_id
  )
  if target_device_id is None:
    target_device_id = device_id
  else:
    target_device_id = int(target_device_id)
  if target_local_core_id is None:
    target_local_core_id = 0
  else:
    target_local_core_id = int(target_local_core_id)

  (sem,), clock = shared_memory.get_semaphores_and_increment_clock(
      [sem_id], src_global_core_id, is_fixed_id=is_fixed_id
  )
  assert sem is not None
  sem.signal(
      inc,
      shared_memory.get_global_core_id(target_device_id, target_local_core_id),
      clock,
      logging_info=interpret_utils.TPULoggingInfo(
          device_id=device_id,
          local_core_id=local_core_id,
          source_info=source_info,
      ),
  )
  return token


@fail_on_exception
def semaphore_wait(
    token,
    device_id,
    local_core_id,
    sem_id,
    value,
    source_info=None,
    is_fixed_id=False,
):
  shared_memory = _get_shared_memory()

  device_id = int(device_id)
  local_core_id = int(local_core_id)
  sem_id = int(sem_id)
  value = int(value)
  global_core_id = shared_memory.get_global_core_id(device_id, local_core_id)

  (sem,), _ = shared_memory.get_semaphores_and_increment_clock(
      [sem_id], global_core_id, is_fixed_id=is_fixed_id
  )
  assert sem is not None
  sem.wait(
      value,
      global_core_id,
      logging_info=interpret_utils.TPULoggingInfo(
          device_id=device_id,
          local_core_id=local_core_id,
          source_info=source_info,
      ),
  )
  return token


_SEMAPHORE = mosaic_core.MemorySpace.SEMAPHORE
_HBM = mosaic_core.MemorySpace.HBM
_ANY = pallas_core.MemorySpace.ANY


def _forward_any_to_hbm(memory_space):
  if memory_space is _ANY:
    return _HBM
  return memory_space


_SENTINEL = jnp.inf


def _get_memory_space_and_raise_if_hbm(aval, primitive_name, message=None):
  memory_space = _forward_any_to_hbm(aval.memory_space)
  if memory_space is _HBM:
    if message is None:
      message = (
          f'{primitive_name}: Buffers with a memory space of HBM or ANY cannot'
          ' be referenced directly. Instead, use `pltpu.sync_copy` or'
          ' `pltpu.async_copy`.'
      )
    raise ValueError(message)
  return memory_space


_interpret_impls: dict[jax_core.Primitive, Callable] = {}


def register_tpu_interpret_impl(prim: jax_core.Primitive) -> Callable[..., Any]:
  """Registers an alternate primitive implementation for TPU Interpret Mode.

  User-defined primitives may register a custom Mosaic lowering.  To be able
  to run such a primitive in TPU Interpret Mode, a JAX implementation of the
  primitive must be registered using this function.
  """
  def decorator[T: Callable[..., Any]](impl: T) -> T:
    _interpret_impls[prim] = impl
    return impl

  return decorator


@dataclasses.dataclass(kw_only=True)
class InterpretContext:
  grid_point: tuple[int, ...] | None = None
  grid_mapping: pallas_core.GridMapping
  mesh: pallas_core.Mesh | None
  axis_sizes: dict[str, int]
  axis_indices: dict[jax_core.AxisName, int | Array]
  device_id: Any
  local_core_id: int
  mosaic_params: mosaic_core.CompilerParams
  interpret_params: InterpretParams

  def replace(self, **changes) -> 'InterpretContext':
    return dataclasses.replace(self, **changes)

  @property
  def core_axis_names(self) -> tuple[jax_core.AxisName, ...]:
    if self.mesh is not None:
      return tuple(self.mesh.shape.keys())
    return ()


def _interpret_jaxpr(
    jaxpr,
    *args,
    ctx: InterpretContext,
    token: Array,
):
  sentinel_for_floating_point_values = (
      _SENTINEL if ctx.interpret_params.skip_floating_point_ops else None
  )
  env = interpret_utils.JaxprEnv(
      vars=jaxpr.constvars + jaxpr.invars,
      values=args,
      sentinel_for_floating_point_values=sentinel_for_floating_point_values,
  )

  # TODO(jburnim): Clean up and finish this evaluation loop.  For example:
  #  - Replace the big if-statement with a dictionary of rules.
  #  - Handle other higher-order primitives?
  _interpret = functools.partial(_interpret_jaxpr, ctx=ctx)

  for eqn in jaxpr.eqns:
    with source_info_util.user_context(
         eqn.source_info.traceback, name_stack=eqn.source_info.name_stack):
      prim = eqn.primitive
      # We defer reading the values for `eqn.invars` into each of the branches
      # of the if-elif-else statement below. This is because the else branch may
      # not need to do any reads if `interpret_params.skip_floating_point_ops`
      # is True. If this is the case, we want to avoid materializing the read
      # array into the jaxpr when this function is traced.
      deferred_invals = functools.partial(env.read_many, eqn.invars)

      if (impl := _interpret_impls.get(prim, None)):
        invals = deferred_invals()
        # TODO(jburnim): Set up a proper kernel tracing environment for `impl`.
        impl_jaxpr = jax.make_jaxpr(functools.partial(impl, **eqn.params))(
            *invals)
        token, out = _interpret_jaxpr(
            impl_jaxpr, *impl_jaxpr.consts, *invals, ctx=ctx, token=token
        )
        if not prim.multiple_results:
          out = out[0]

      elif prim is primitives.load_p:
        (ref, transforms, mask, _) = jax.tree.unflatten(
            eqn.params['args_tree'], deferred_invals())
        if mask is not None:
          raise NotImplementedError('masked load_p')
        memory_space = _get_memory_space_and_raise_if_hbm(
            eqn.invars[0].aval, 'load_p'
        )
        ref, ref_transforms = mosaic_primitives._get_ref_and_transforms(ref)
        transforms = (*ref_transforms, *transforms)
        token, out = callback.io_callback(
            functools.partial(get, source_info=eqn.source_info),
            (TOKEN_SHAPE_DTYPE, eqn.outvars[0].aval),
            token,
            ctx.device_id,
            ctx.local_core_id,
            TPU_MEMORY_SPACE_IDXS[memory_space],
            ref,
            transforms,
        )

      elif prim is primitives.swap_p:
        (ref, transforms, val, mask) = jax.tree.unflatten(
            eqn.params['args_tree'], deferred_invals())
        memory_space = _get_memory_space_and_raise_if_hbm(
            eqn.invars[0].aval, 'swap_p'
        )
        ref, ref_transforms = mosaic_primitives._get_ref_and_transforms(ref)
        transforms = (*ref_transforms, *transforms)
        token, out = callback.io_callback(
            functools.partial(swap, source_info=eqn.source_info),
            (TOKEN_SHAPE_DTYPE, eqn.outvars[0].aval),
            token,
            ctx.device_id,
            ctx.local_core_id,
            TPU_MEMORY_SPACE_IDXS[memory_space],
            ref,
            transforms,
            val,
            mask,
        )

      elif prim is primitives.delay_p:
        # TODO(jburnim): Implement this properly?
        out = []

      elif prim is mosaic_primitives.prng_seed_p:
        # TODO(jburnim): Implement this properly?
        out = []

      elif prim is mosaic_primitives.trace_value_p:
        # The value only annotates the xprof trace, which interpret mode does
        # not produce.
        out = []

      elif prim is mosaic_primitives.touch_p:
        # Scheduling barriers have no runtime effect in interpret mode.
        out = []

      elif prim is mosaic_primitives.prng_random_bits_p:
        # TODO(jburnim): Implement this properly?
        out = jnp.zeros(eqn.params['shape'], jnp.int32)

      elif ((prim is lax.axis_index_p) and (ctx.mesh is not None)
            and (eqn.params['axis_name'] in ctx.mesh.shape)):
        # We are interpreting a core_map, and this lax.axis_index call is
        # querying our index along the core axis, so return our core ID.
        out = ctx.local_core_id

      elif ((prim is lax.axis_index_p)
            and (eqn.params['axis_name'] in ctx.axis_indices)):
        # We replace lax.axis_index calls in the kernel body, so that the
        # kernel body jaxpr can be run on other threads (via an io_callback)
        # without having to recreate the axis environment in those threads.
        out = ctx.axis_indices[eqn.params['axis_name']]

      elif ((prim is lax.axis_index_p) and
            (eqn.params['axis_name'] in (ctx.grid_mapping.grid_names or ()))):
        assert ctx.grid_mapping.grid_names is not None
        assert ctx.grid_point is not None
        out = ctx.grid_point[
            ctx.grid_mapping.grid_names.index(eqn.params['axis_name'])]

      elif prim is lax.cond_p:
        def _make_branch(jaxpr):
          return lambda token, *args: _interpret(jaxpr, *args, token=token)
        invals = deferred_invals()
        token, out = lax.switch(
            invals[0],
            [_make_branch(branch_jaxpr)
             for branch_jaxpr in eqn.params['branches']],
            token, *invals[1:])

      elif prim is lax.scan_p:
        consts, init_carry, xs = (
            list(g) for g in
            eqn.params['ft_in'].update(deferred_invals()).unpack())
        def _scan_body(c, a):
          token, c = c
          token, ret = _interpret(
              eqn.params['jaxpr'], *consts, *c, *a, token=token)
          c, b = (list(g) for g in eqn.params['ft_out'].update(ret).unpack())
          return (token, c), b
        (token, carry), out = lax.scan(
            _scan_body, (token, init_carry), xs=xs,
            length=eqn.params.get('length', None))
        out = carry + out

      elif prim is lax.while_p:
        cond_consts, body_consts, init_val = split_list(
            deferred_invals(),
            [eqn.params['cond_nconsts'], eqn.params['body_nconsts']],
        )
        token, first_cond = _interpret(eqn.params['cond_jaxpr'],
                                       *cond_consts, *init_val, token=token)
        def _body(val):
          token, val, _ = val
          token, val = _interpret(
              eqn.params['body_jaxpr'], *body_consts, *val, token=token)
          token, cond = _interpret(
              eqn.params['cond_jaxpr'], *cond_consts, *val, token=token)
          return token, val, cond[0]
        token, out, _ = lax.while_loop(
            lambda args: args[2], _body, (token, init_val, first_cond[0]))

      elif prim is pjit.jit_p:
        invals = deferred_invals()
        token, out = _interpret(eqn.params['jaxpr'],
                                *eqn.params['jaxpr'].consts,
                                *invals, token=token)

      elif prim is primitives.run_scoped_p:
        if eqn.params['collective_axes']:
          raise NotImplementedError(
              'run_scoped_p with collective axes is not supported'
          )
        # Allocate a buffer or semaphore for each element of
        # eqn.params['jaxpr'].invars. It is assumed that each core
        # runs the same sequence of `run_scoped`s.
        allocs = []
        for v in eqn.params['jaxpr'].invars:
          if v.aval.memory_space is _SEMAPHORE:
            if (
                isinstance(v.aval, state.AbstractRef)
                and isinstance(v.aval.dtype, pallas_core.BarrierSemaphore)
            ):
              raise ValueError(
                  'Cannot allocate a barrier semaphore in `run_scoped`;'
                  ' use `pltpu.get_barrier_semaphore()` instead.'
              )
            token, alloc = callback.io_callback(
                _allocate_semaphores,
                (TOKEN_SHAPE_DTYPE,
                 jax.ShapeDtypeStruct(v.aval.shape, jnp.int32)),
                token,
                ctx.device_id,
                ctx.local_core_id,
                v.aval.shape,
            )
            allocs.append(alloc)
          else:
            memory_space = _get_memory_space_and_raise_if_hbm(
                v.aval, 'run_scoped_p', "Cannot allocate HBM in `run_scoped`."
            )
            token, alloc = _call_allocate_buffer(
                token,
                ctx.device_id,
                ctx.local_core_id,
                memory_space,
                interpret_utils.get_uninitialized_array(
                    v.aval.shape,
                    v.aval.dtype,
                    ctx.interpret_params.uninitialized_memory,
                ),
                ctx.interpret_params,
                source_info=eqn.source_info,
            )
            allocs.append(alloc)

        token, out = _interpret(
            eqn.params['jaxpr'], *deferred_invals(), *allocs, token=token
        )

        for a, v in zip(allocs, eqn.params['jaxpr'].invars):
          if v.aval.memory_space is _SEMAPHORE:
            # TODO(jburnim): De-allocate semaphores.
            # callback.io_callback(
            #     _deallocate_semaphores,
            #     None,
            #     device_id,
            #     a)
            pass
          else:
            token = callback.io_callback(
                functools.partial(
                    _deallocate_buffer, source_info=eqn.source_info
                ),
                TOKEN_SHAPE_DTYPE,
                token,
                ctx.device_id,
                ctx.local_core_id,
                TPU_MEMORY_SPACE_IDXS[v.aval.memory_space],
                a,
            )

      elif prim is state_primitives.get_p:
        memory_space = _get_memory_space_and_raise_if_hbm(
            eqn.invars[0].aval, 'get_p'
        )
        invals = deferred_invals()
        ref, ref_transforms = mosaic_primitives._get_ref_and_transforms(
            invals[0]
        )
        transforms = (
            *ref_transforms,
            *jax.tree.unflatten(eqn.params['tree'], invals[1:]),
        )
        token, out = callback.io_callback(
            functools.partial(get, source_info=eqn.source_info),
            (TOKEN_SHAPE_DTYPE, eqn.outvars[0].aval),
            token,
            ctx.device_id,
            ctx.local_core_id,
            TPU_MEMORY_SPACE_IDXS[memory_space],
            ref,
            transforms,
        )

      elif prim is state_primitives.swap_p:
        memory_space = _get_memory_space_and_raise_if_hbm(
            eqn.invars[0].aval, 'swap_p'
        )
        invals = deferred_invals()
        ref, ref_transforms = mosaic_primitives._get_ref_and_transforms(
            invals[0]
        )
        transforms = (
            *ref_transforms,
            *jax.tree.unflatten(eqn.params['tree'], invals[2:]),
        )
        token, out = callback.io_callback(
            functools.partial(swap, source_info=eqn.source_info),
            (TOKEN_SHAPE_DTYPE, eqn.outvars[0].aval),
            token,
            ctx.device_id,
            ctx.local_core_id,
            TPU_MEMORY_SPACE_IDXS[memory_space],
            ref,
            transforms,
            invals[1],
            None,
        )

      elif prim is mosaic_pipeline.emit_pipeline_p:
        invals = deferred_invals()
        avals_in = [v.aval for v in eqn.invars]
        jaxpr = mosaic_pipeline.emit_pipeline_to_jaxpr(
            avals_in,
            grid_names=ctx.grid_mapping.grid_names,
            grid_sizes=ctx.grid_mapping.grid,
            **eqn.params,
        )
        token, _ = _interpret(
            jaxpr.jaxpr, *jaxpr.consts, *invals, token=token
        )
        out = []

      elif prim is mosaic_pipeline.pipeline_body_p:
        invals = deferred_invals()
        all_args = eqn.params['in_tree'].unflatten(invals)
        ps, body_consts, refs = all_args
        ps_flat, _ = tree_util.tree_flatten(ps)
        body_invals = (*body_consts, *ps_flat, *refs)
        token, _ = _interpret(eqn.params['jaxpr'], *body_invals, token=token)
        out = []

      elif prim is mosaic_primitives.dma_start_p:
        src, dst, dst_sem, src_sem, target_device_id = jax.tree.unflatten(
            eqn.params['tree'], deferred_invals()
        )
        src, src_transforms = mosaic_primitives._get_ref_and_transforms(src)
        dst, dst_transforms = mosaic_primitives._get_ref_and_transforms(dst)
        dst_sem, dst_sem_transforms = mosaic_primitives._get_ref_and_transforms(
            dst_sem
        )
        src_sem, src_sem_transforms = mosaic_primitives._get_ref_and_transforms(
            src_sem
        )
        target_device_id, target_core_index = (
            interpret_utils._device_id_to_logical(
                target_device_id,
                eqn.params['device_id_type'],
                ctx.axis_sizes,
                ctx.axis_indices,
                core_axis_names=ctx.core_axis_names,
            )
        )
        orig_src_ref, orig_dst_ref, orig_dst_sem_ref, orig_src_sem_ref, _ = (
            jax.tree.unflatten(eqn.params['tree'], eqn.invars)
        )
        _check_not_barrier_semaphore(orig_dst_sem_ref, 'dma_start')
        _check_not_barrier_semaphore(orig_src_sem_ref, 'dma_start')
        orig_src_var, _ = mosaic_primitives._get_ref_and_transforms(
            orig_src_ref
        )
        orig_dst_var, _ = mosaic_primitives._get_ref_and_transforms(
            orig_dst_ref
        )
        src_ref_aval = state.transform_type(src_transforms, orig_src_var.aval)
        dst_ref_aval = state.transform_type(dst_transforms, orig_dst_var.aval)
        assert isinstance(src_ref_aval, state.AbstractRef)
        assert isinstance(dst_ref_aval, state.AbstractRef)
        src_memory_space = _forward_any_to_hbm(
            getattr(orig_src_var.aval, 'memory_space', None)
        )
        if src_memory_space is None:
          # This is brittle. There are examples where a ref with memory_space
          # set to `None` appears as one of the `constvars` of a `run_scoped`,
          # and the corresponding input to the `run_scoped` is a buffer in VMEM
          # (and not in HBM).
          #
          # Note that pairing the buffer id, i.e. `src`, here with an incorrect
          # memory space will result in a (very visible) `KeyError` for now.
          # (This is because the buffer id alone suffices to uniquely identify
          # the buffer held by the `SharedMemory` object. The memory space can
          # be considered merely additional information (useful for debugging)
          # that is added to the key that the `SharedMemory` object uses
          # internally to look up a buffer.)
          #
          # TODO(nrink): It would be more robust if the buffer id, i.e. `src`,
          # did already encode enough information to identify the correct
          # buffer, without the need to explicitly pass the memory space to the
          # `dma_start` callback below.
          src_memory_space = mosaic_core.MemorySpace.HBM
        dst_memory_space = _forward_any_to_hbm(
            getattr(orig_dst_var.aval, 'memory_space', None)
        )
        if dst_memory_space is None:
          # TODO(nrink): See comment for `src_memory_space` above.
          dst_memory_space = mosaic_core.MemorySpace.HBM
        token = callback.io_callback(
            functools.partial(dma_start, source_info=eqn.source_info),
            TOKEN_SHAPE_DTYPE,
            token,
            ctx.device_id,
            ctx.local_core_id,
            TPU_MEMORY_SPACE_IDXS[src_memory_space],
            src,
            src_transforms,
            tuple(src_ref_aval.shape),
            TPU_MEMORY_SPACE_IDXS[dst_memory_space],
            dst,
            dst_transforms,
            tuple(dst_ref_aval.shape),
            state_discharge.transform_array(dst_sem, dst_sem_transforms),
            state_discharge.transform_array(src_sem, src_sem_transforms),
            target_device_id,
            target_core_index,
        )
        out = []

      elif prim is mosaic_primitives.dma_wait_p:
        src, dst, dst_sem, _, _ = jax.tree.unflatten(
            eqn.params['tree'], deferred_invals()
        )
        _, src_transforms = mosaic_primitives._get_ref_and_transforms(src)
        _, dst_transforms = mosaic_primitives._get_ref_and_transforms(dst)
        dst_sem, dst_sem_transforms = mosaic_primitives._get_ref_and_transforms(
            dst_sem
        )
        orig_src_ref, orig_dst_ref, orig_dst_sem_ref, orig_src_sem_ref, _ = (
            jax.tree.unflatten(eqn.params['tree'], eqn.invars)
        )
        _check_not_barrier_semaphore(orig_dst_sem_ref, 'dma_wait')
        _check_not_barrier_semaphore(orig_src_sem_ref, 'dma_wait')
        orig_src_var, _ = mosaic_primitives._get_ref_and_transforms(
            orig_src_ref
        )
        orig_dst_var, _ = mosaic_primitives._get_ref_and_transforms(
            orig_dst_ref
        )
        src_ref_aval = state.transform_type(src_transforms, orig_src_var.aval)
        dst_ref_aval = state.transform_type(dst_transforms, orig_dst_var.aval)
        assert isinstance(src_ref_aval, state.AbstractRef)
        assert isinstance(dst_ref_aval, state.AbstractRef)
        token = callback.io_callback(
            functools.partial(dma_wait, source_info=eqn.source_info),
            TOKEN_SHAPE_DTYPE,
            token,
            ctx.device_id,
            ctx.local_core_id,
            state_discharge.transform_array(dst_sem, dst_sem_transforms),
            tuple(src_ref_aval.shape),
            tuple(dst_ref_aval.shape),
            src_ref_aval.dtype.itemsize,
        )
        out = []

      elif prim is mosaic_primitives.get_barrier_semaphore_p:
        if ctx.mosaic_params.collective_id is None:
          raise ValueError(
              'collective_id has to be specified when using a custom barrier.'
          )
        token, out = callback.io_callback(
            get_barrier_semaphore,
            (TOKEN_SHAPE_DTYPE, jax.ShapeDtypeStruct((), jnp.int32)),
            token,
            ctx.device_id,
            ctx.mosaic_params.collective_id,
        )

      elif prim is primitives.semaphore_signal_p:
        sem, sem_transforms, inc, target_device_id, core_index = (
            jax.tree.unflatten(eqn.params['args_tree'], deferred_invals()))
        target_device_id, dict_core_index = (
            interpret_utils._device_id_to_logical(
                target_device_id,
                eqn.params['device_id_type'],
                ctx.axis_sizes,
                ctx.axis_indices,
                core_axis_names=ctx.core_axis_names,
            )
        )
        if dict_core_index is not None:
          if core_index is not None:
            raise ValueError(
                'Cannot specify both core_index and a core axis in device_id.'
            )
          core_index = dict_core_index
        is_fixed_id = isinstance(
            eqn.invars[0].aval.dtype, pallas_core.BarrierSemaphore
        )
        token = callback.io_callback(
            functools.partial(
                semaphore_signal,
                source_info=eqn.source_info,
                is_fixed_id=is_fixed_id,
            ),
            TOKEN_SHAPE_DTYPE,
            token,
            ctx.device_id,
            ctx.local_core_id,
            state_discharge.transform_array(sem, sem_transforms),
            inc,
            target_device_id,
            core_index,
        )
        out = []

      elif prim is primitives.semaphore_wait_p:
        sem, sem_transforms, value = (
            jax.tree.unflatten(eqn.params['args_tree'], deferred_invals()))
        if not eqn.params['decrement']:
          raise NotImplementedError('Non-decrementing wait is not supported.')
        is_fixed_id = isinstance(
            eqn.invars[0].aval.dtype, pallas_core.BarrierSemaphore
        )
        token = callback.io_callback(
            functools.partial(
                semaphore_wait,
                source_info=eqn.source_info,
                is_fixed_id=is_fixed_id,
            ),
            TOKEN_SHAPE_DTYPE,
            token,
            ctx.device_id,
            ctx.local_core_id,
            state_discharge.transform_array(sem, sem_transforms),
            value,
        )
        out = []

      else:
        if ctx.interpret_params.skip_floating_point_ops and all(
            interpret_utils.is_float(ovar.aval.dtype) for ovar in eqn.outvars
        ):
          # Skip `prim.bind` since `prim` only produces floating-point values.
          # It is safe to populate `out` with avals since mapping `write` over
          #  `out` below only relies on the shape and dtype (for writing
          # `Placeholder`s).
          out = [ovar.aval for ovar in eqn.outvars]
          if not prim.multiple_results:
            out = out[0]
        else:
          bind_params = eqn.primitive.get_bind_params(eqn.params)
          out = prim.bind(*deferred_invals(), **bind_params)

      out = out if prim.multiple_results else [out]
      env.write_many(eqn.outvars, out)

  return token, env.read_many(jaxpr.outvars)


def _compute_start_indices(block_mapping, loop_idx, *args, ctx, token):
  jaxpr = block_mapping.index_map_jaxpr
  token, block_indices = _interpret_jaxpr(
      jaxpr,
      *jaxpr.consts,
      *loop_idx,
      *args,
      ctx=ctx,
      token=token,
  )
  def _get_start_index(i, b):
    match b:
      case pallas_core.Squeezed():
        return i
      case pallas_core.Element():
        return i
      case pallas_core.Blocked():
        return i * b.block_size
      case _:
        raise ValueError(f"Unsupported block dim type: {type(b)}")
  ret = jnp.array(
      tuple(
          _get_start_index(i, b)
          for i, b in zip(block_indices, block_mapping.block_shape)
      ),
      dtype=jnp.int32,
  )
  return token, block_indices, ret


def _get_parallel_dim_semantics(
    mosaic_params: mosaic_core.CompilerParams, num_dimensions_in_grid: int,
) -> tuple[bool, ...]:
  """Returns a tuple indicating which grid dimensions have parallel semantics.

  Args:
    mosaic_params: The compiler params for the Mosaic TPU backend.
    num_dimensions_in_grid: The number of dimensions in the grid.

  Returns:
    A tuple of booleans where the entry at index `i` is `True` precisely if the
    `i`-th dimension in the grid has parallel semantics.

  Raises:
    ValueError: If the dimensions with parallel semantics do not form a prefix
      of the grid.
  """
  if mosaic_params.dimension_semantics is None:
    return (False,) * num_dimensions_in_grid
  result = tuple(ds in ('parallel', mosaic_core.PARALLEL)
                 for ds in mosaic_params.dimension_semantics)
  for ds0, ds1 in zip(result[:-1], result[1:]):
    if ds1 and not ds0:
      raise ValueError(
          'Dimensions with parallel semantics must form a prefix of the grid.'
      )
  return result


def _get_parallel_subgrid_size(
    parallel_semantics_per_dim: tuple[bool, ...], grid: tuple[int, ...]
) -> int:
  """Returns the size of the subgrid along the parallel dimensions."""
  return math.prod(
      dim_size if parallel_dim else 1
      for dim_size, parallel_dim in zip(grid, parallel_semantics_per_dim)
  )

_GridPointCoordinatesPerDim = tuple[Array, ...]

def _get_randomized_grid_coordinates(
    grid: tuple[int, ...],
    mosaic_params: mosaic_core.CompilerParams,
    random_seed: int | None,
) -> _GridPointCoordinatesPerDim:
  """Returns a tuple of randomized coordinates for each 'parallel' dimension in `grid`.

  For a dimension with 'parallel' semantics at position `d` in the grid, the
  returned tuple contains a random permutation of the sequence `[0,...,
  grid[d] - 1]` at index `d`. For each dimension with 'arbitrary' semantics,
  the resulting tuple contains an empty array. (Inserting an empty array for an
  'arbitrary' dimension at position `d` in the grid, instead of the sequence
  `[0,..., grid[d] - 1]`, allows `grid[d]` to be a dynamic value, i.e. a value
  not known at Jax trace time.)

  Args:
    grid: Tuple of sizes of the dimensions in the grid.
    mosaic_params: The compiler params for the Mosaic TPU backend.
    parallel_semantics_per_dim: A tuple of booleans indicating whether the
      corresponding dimension in the grid has parallel semantics.
    random_seed: The seed to use for randomizing coordinates in parallel
      dimensions.
  """
  parallel_semantics_per_dim = _get_parallel_dim_semantics(
      mosaic_params, len(grid)
  )

  key = jax.random.key(random_seed or 0)
  grid_point_coordinates = []
  for dim_size, parallel_dim in zip(grid, parallel_semantics_per_dim):
    if parallel_dim:
      # The size of a dimension with `parallel` semantics must be known at Jax
      # trace time. This ensures that the arguments to `jnp.arange` and
      # `jax.random.permutation` below are valid.
      dim_size = jax_core.concrete_or_error(None, dim_size)

      coordindates_along_dim = jnp.arange(dim_size, dtype=jnp.int32)
      key, subkey = jax.random.split(key)
      coordindates_along_dim = jax.random.permutation(
          subkey, coordindates_along_dim
      )
      grid_point_coordinates.append(coordindates_along_dim)
    else:
      grid_point_coordinates.append(jnp.array((), dtype=jnp.int32))

  return tuple(grid_point_coordinates)

# TODO(sharadmv, jburnim): add support for memory space constraints
remove_memory_space_p = jax_core.Primitive('remove_memory_space')

@remove_memory_space_p.def_abstract_eval
def _remove_memory_space_abstract_eval(x):
  if (isinstance(x, jax_core.ShapedArray) and
      not isinstance(x.memory_space, jax_core.MemorySpace)):
    if (x.memory_space is None or x.memory_space is pallas_core.MemorySpace.ANY
        or x.memory_space is mosaic_core.MemorySpace.HBM):
      return jax_core.ShapedArray(x.shape, x.dtype)
    raise NotImplementedError(f'Unsupported memory space: {x.memory_space}')
  return x

@remove_memory_space_p.def_impl
def _remove_memory_space_impl(x):
  return x

def _remove_memory_space_lowering(_, x):
  return [x]
mlir.register_lowering(remove_memory_space_p, _remove_memory_space_lowering)


def _get_grid_point(
    loop_indices: tuple[Array, ...],
    grid_point_coordinates: _GridPointCoordinatesPerDim,
) -> Array:
  """Indexes each entry in `grid_point_coordinates` with the corresponding entry in `loop_indices`.

  If an entry in `grid_point_coordinates` is an empty array, the corresponding
  entry in the returned array is the corresponding entry in `loop_indices`.
  Otherwise, the returned array contains the entry in `grid_point_coordinates`
  indexed with the corresponding entry in `loop_indices`.

  Args:
    loop_indices: A tuple of loop indices.
    grid_point_coordinates: A tuple of coordinate arrays for each dimension in
      the grid. Dimensions with 'arbitrary' semantics are represented by empty
      arrays. Dimensions with 'parallel' semantics are represented by arrays of
      randomized coordinates.

  Returns:
    A 1-dimensional array containing the coordinates for the grid point
    corresponding to the specified `loop_indices`.
  """
  grid_point = []
  for li, coords in zip(loop_indices, grid_point_coordinates):
    grid_point.append(li if jnp.size(coords) == 0 else coords[li])
  return jnp.array(grid_point, dtype=np.int32)


TOKEN_SHAPE_DTYPE = jax.ShapeDtypeStruct((), jnp.int32)


def _has_remote_communication(jaxpr: jax_core.Jaxpr) -> bool | None:
  """Returns whether a kernel starts a DMA to, or signals, a device.

  Returns `None` if no known remote communication op is found, but the jaxpr
  contains a custom primitive registered via `register_tpu_interpret_impl`
  whose body is only traced at interpret time.
  """
  # TODO(jburnim): Currently any non-None `device_id` is treated as remote
  # communication. This matches TPU lowering for all kernels interpret mode
  # currently runs: in `pl.kernel` / `mpmd_map` inside `shard_map`,
  # `UnpipelinedLoweringContext` always sets `jax_mesh_context`, so even a
  # core-only `device_id={'core': ...}` fills in self-device indices and lowers
  # with `has_communication=True`.
  #
  # In `pl.pallas_call` (`mesh is None`), however, `MosaicGridMapping` sets
  # `jax_mesh_context = None` when `jaxpr` and its `index_map`s have no
  # non-grid `NamedAxisEffect` and no `CommsEffect`, causing a core-only
  # `device_id` dict to lower with `device_id=None` (`has_communication=False`,
  # no global entry barrier). Today interpret mode rejects grid/core axes in
  # `device_id` for `pl.pallas_call` (`InterpretContext.core_axis_names` only
  # checks `self.mesh`). If interpret mode later supports parallel `grid_names`
  # as core axes in `pl.pallas_call` (or if TPU lowering changes for core-only
  # `device_id` dicts), update this check: matching current `pl.pallas_call`
  # lowering requires mirroring `MosaicGridMapping.has_communication` over
  # `jaxpr.effects` and `grid_mapping.block_mappings[*].index_map_jaxpr` (not
  # just inspecting `device_id` keys, since any unrelated non-grid
  # `NamedAxisEffect` still triggers `has_communication=True` on TPU).
  has_unknown = False
  for eqn in jaxpr.eqns:
    if eqn.primitive in _interpret_impls:
      has_unknown = True
      continue
    if eqn.primitive is mosaic_primitives.dma_start_p:
      *_, device_id = jax.tree.unflatten(eqn.params['tree'], eqn.invars)
    elif eqn.primitive is primitives.semaphore_signal_p:
      _, _, _, device_id, _ = jax.tree.unflatten(
          eqn.params['args_tree'], eqn.invars
      )
    else:
      continue
    if device_id is not None:
      return True
  for subjaxpr in jax_core.subjaxprs(jaxpr):
    sub = _has_remote_communication(subjaxpr)
    if sub is True:
      return True
    if sub is None:
      has_unknown = True
  return None if has_unknown else False


def interpret_pallas_call(
    *args,
    jaxpr: jax_core.Jaxpr,
    debug: bool,
    input_output_aliases: tuple[tuple[int, int], ...],
    grid_mapping: pallas_core.GridMapping,
    mesh: pallas_core.Mesh | None,
    compiler_params: pallas_core.CompilerParams | None,
    cost_estimate: pallas_core.CostEstimate,
    out_avals: tuple[jax_core.AbstractValue, ...],
    interpret_params: InterpretParams,
    metadata: frozen_dict.FrozenDict[str, str] | None,
    name: str | None,
):
  del debug, cost_estimate, out_avals, name
  del metadata  # TODO(sharadmv): Add metadata to HLO.

  if compiler_params is None:
    mosaic_params = mosaic_core.CompilerParams()
  else:
    assert isinstance(compiler_params, mosaic_core.CompilerParams)
    mosaic_params = compiler_params
  del compiler_params

  barrier_tag = mosaic_primitives._extract_single_barrier_semaphore_tag(jaxpr)
  if barrier_tag is not None:
    if (
        mosaic_params.collective_id is not None
        and config.jax_pallas_auto_assign_collective_ids.value != 'override'
    ):
      raise ValueError(
          'Conflicting collective_id specified: CompilerParams has'
          f' {mosaic_params.collective_id!r} but get_barrier_semaphore has'
          f' {barrier_tag!r}. Specify only one.'
      )
    # TODO(jburnim): Map distinct tags to distinct negative collective_ids
    # when we support interpreting multiple kernels together.
    mosaic_params = mosaic_params.replace(collective_id=-1)

  if isinstance(mesh, mosaic_core.TensorCoreMesh):
    # As a convenience for users, if we are interpreting a pl.core_map over a
    # TensorCoreMesh, we automatically set the number of cores per device so
    # that users don't have to specify it in the InterpretParams.
    assert len(mesh.shape) == 1
    interpret_params = dataclasses.replace(
        interpret_params, num_cores_or_threads=mesh.num_cores
    )
    # When we're called from mpmp_map, dimension_semantics may not be set.
    if mesh.num_cores > 1:
      mosaic_params = mosaic_params.replace(dimension_semantics=('parallel',))

  args = [remove_memory_space_p.bind(a) for a in args]
  # args contains: *dynamic_grid_sizes, *index, *inputs.  (No consts?)
  dynamic_grid_args, scalars, input_args = split_list(
      args,
      [grid_mapping.num_dynamic_grid_bounds, grid_mapping.num_index_operands],
  )
  dynamic_grid_args_iter = iter(dynamic_grid_args)
  grid = tuple(
      a if not isinstance(a, pallas_core.DynamicGridDim)
      else next(dynamic_grid_args_iter)
      for a in grid_mapping.grid
  )
  assert next(dynamic_grid_args_iter, None) is None

  axis_sizes = jax_core.get_axis_env().axis_sizes
  num_devices = functools.reduce(
      jnp.multiply, axis_sizes.values(), jnp.int32(1))
  axis_indices : dict[jax_core.AxisName, Array] = {
      k: lax.axis_index(k) for k in axis_sizes.keys()}
  device_id = interpret_utils.device_coords_to_logical_id(
      tuple(axis_indices.values()), axis_sizes, axis_indices
  )

  token = jnp.array(TOP_LEVEL_TOKEN_VALUE, dtype=jnp.int32)

  # We pass our `token` through an ordered IO callback at the start and end of
  # the interpreted kernel, to ensure that execution of this interpreted kernel
  # cannot overlap with the interpretation of any other kernel.
  token = callback.io_callback(
      ordering_barrier, TOKEN_SHAPE_DTYPE, token, ordered=True)

  token = callback.io_callback(
      functools.partial(
          _initialize_shared_memory, interpret_params=interpret_params
      ),
      TOKEN_SHAPE_DTYPE,
      token,
      device_id,
      num_devices,
      interpret_params.num_cores_per_device,
  )

  # Pad input arguments.
  is_squeeze_dim = [
      tuple(isinstance(b, pallas_core.Squeezed) for b in bm.block_shape)
      for bm in grid_mapping.block_mappings
  ]
  block_shapes = [
      pallas_core._get_block_shape(bm.block_shape)
      for bm in grid_mapping.block_mappings
  ]
  num_inputs = grid_mapping.num_inputs
  input_args = [
      interpret_utils.pad_to_block_dimension(
          a, bs, interpret_params.uninitialized_memory)
      for a, bs in zip(input_args, block_shapes[:num_inputs])
  ]

  # Allocate HBM buffers for pallas_call inputs.
  #
  # TODO(jburnim): As an optimization, skip allocating buffers for inputs that
  # are neither aliased nor passed to the kernel in HBM?
  input_buffer_ids = []
  for i, var in enumerate(
      jaxpr.invars[grid_mapping.num_index_operands:][:grid_mapping.num_inputs]):
    assert var.aval.dtype == input_args[i].dtype  # pyrefly: ignore[missing-attribute]
    token, buffer_id = _call_allocate_buffer(
        token,
        device_id,
        None,  # local_core_id
        mosaic_core.MemorySpace.HBM,
        input_args[i],
        interpret_params,
    )
    input_buffer_ids.append(buffer_id)

  # Allocate buffers in HBM for pallas_call outputs.
  oi_alias_map = {v: k - len(scalars) for k, v in input_output_aliases}
  if any(i < 0 for i in oi_alias_map.keys()):
    raise ValueError('Aliasing of scalar prefetch arguments is not currently '
                     'supported in TPU interpret mode.')
  output_buffer_ids = []
  output_buffer_shapes = []
  output_vals = []
  num_outputs = grid_mapping.num_outputs
  output_block_shapes = block_shapes[num_inputs : num_inputs + num_outputs]
  for i, bm in enumerate(grid_mapping.block_mappings_output):
    if i in oi_alias_map:
      # Reuse the HBM buffer for the aliased pallas_call input.
      output_buffer_ids.append(input_buffer_ids[oi_alias_map[i]])
      output_buffer_shapes.append(input_args[oi_alias_map[i]].shape)
      output_vals.append(input_args[oi_alias_map[i]])
    else:
      out_val = interpret_utils.get_uninitialized_array(
          bm.array_aval.shape, bm.array_aval.dtype,
          interpret_params.uninitialized_memory)
      padded_val = interpret_utils.pad_to_block_dimension(
          out_val, output_block_shapes[i], interpret_params.uninitialized_memory
      )
      token, buf_id = _call_allocate_buffer(
          token,
          device_id,
          None,  # local_core_id
          mosaic_core.MemorySpace.HBM,
          padded_val,
          interpret_params,
      )
      output_buffer_ids.append(buf_id)
      output_buffer_shapes.append(padded_val.shape)
      output_vals.append(out_val)

  # Allocate buffers for non-HBM kernel arguments (e.g., scalars, inputs,
  # outputs, scratch).
  scalar_buffer_ids = []
  for var, val in zip(jaxpr.invars[grid_mapping.slice_index_ops], scalars):
    assert var.aval.shape == val.shape
    assert var.aval.dtype == val.dtype
    token, buf_id = _call_allocate_buffer(
        token,
        device_id,
        None,  # local_core_id,
        mosaic_core.MemorySpace.SMEM,
        val,
        interpret_params,
    )
    scalar_buffer_ids.append(buf_id)

  kernel_buffer_ids = scalar_buffer_ids.copy()
  for i, var in enumerate(jaxpr.invars[grid_mapping.num_index_operands:]):
    output_idx = i - grid_mapping.num_inputs
    is_input = i < grid_mapping.num_inputs
    is_output = (output_idx >= 0) and (output_idx < grid_mapping.num_outputs)
    aval = var.aval
    if is_input or is_output:
      memory_space = _forward_any_to_hbm(
          grid_mapping.block_mappings[i].block_aval.memory_space)
    else:
      memory_space = _forward_any_to_hbm(aval.memory_space)  # pyrefly: ignore[missing-attribute]
    if memory_space is _SEMAPHORE:
      if (
          isinstance(aval, state.AbstractRef)
          and isinstance(aval.dtype, pallas_core.BarrierSemaphore)
      ):
        raise ValueError(
            'Cannot allocate a barrier semaphore in `scratch_shapes`;'
            ' use `pltpu.get_barrier_semaphore()` instead.'
        )
      token, sem_id = callback.io_callback(
          _allocate_semaphores,
          (TOKEN_SHAPE_DTYPE, jax.ShapeDtypeStruct(aval.shape, jnp.int32)),  # pyrefly: ignore[missing-attribute]
          token,
          device_id,
          None,  # local_core_id
          aval.shape,  # pyrefly: ignore[missing-attribute]
      )
      kernel_buffer_ids.append(sem_id)
    elif memory_space is _HBM:
      # Use the already-allocated HBM input or output buffer.
      #
      # TODO(jburnim): For kernel args in HBM, check that block shape equals the
      # shape of the corresponding pallas_call input, and that the index_map
      # is trivial.
      assert is_input ^ is_output
      if is_input:
        if not isinstance(var.aval, state.AbstractRef):
          kernel_buffer_ids.append(input_args[i])
        else:
          kernel_buffer_ids.append(input_buffer_ids[i])
      if is_output:
        kernel_buffer_ids.append(output_buffer_ids[output_idx])
    else:
      token, buf_id = _call_allocate_buffer(
          token,
          device_id,
          None,  # local_core_id,
          memory_space,
          interpret_utils.get_uninitialized_array(
              var.aval.shape,  # pyrefly: ignore[missing-attribute]
              var.aval.dtype,  # pyrefly: ignore[missing-attribute]
              interpret_params.uninitialized_memory,
          ),
          interpret_params,
      )
      kernel_buffer_ids.append(buf_id)

  if (
      mosaic_params.collective_id is None
      and not mosaic_params.skip_device_barrier
  ):
    has_remote_comm = _has_remote_communication(jaxpr)
    if has_remote_comm is None and math.prod(axis_sizes.values(), start=1) > 1:
      raise NotImplementedError(
          'Cannot determine whether a primitive registered with'
          ' `register_tpu_interpret_impl` communicates across devices; set'
          ' `collective_id` or `skip_device_barrier=True`.'
      )
    if has_remote_comm:
      # The kernel doesn't specify its own barrier semaphore, so we do a global
      # barrier before running the first iteration of the kernel.
      token = callback.io_callback(_barrier, TOKEN_SHAPE_DTYPE, token, device_id)

  _, input_ids, kernel_output_ids, _  = split_list(
      kernel_buffer_ids,
      [grid_mapping.num_index_operands, num_inputs, grid_mapping.num_outputs])
  input_vars, output_vars = split_list(
      jaxpr.invars[grid_mapping.slice_block_ops], [num_inputs])
  input_var_memory_spaces, output_var_memory_spaces = split_list(
      [_forward_any_to_hbm(bm.block_aval.memory_space)
       for bm in grid_mapping.block_mappings],
      [num_inputs])
  if grid:
    num_iterations = functools.reduce(jnp.multiply, grid)
  else:
    # Base case is always one iteration when grid is ()
    num_iterations = 1

  if isinstance(mesh, mosaic_core.TensorCoreMesh):
    # We are interpreting a pl.core_map over a TensorCoreMesh, so we use a
    # fixed division of the grid between cores, instead of a random division.
    randomized_grid_coordinates = (jnp.array((), dtype=jnp.int32),) * len(grid)
  else:
    randomized_grid_coordinates = _get_randomized_grid_coordinates(
        grid, mosaic_params, interpret_params.random_seed
    )

  parallel_dim_semantics = _get_parallel_dim_semantics(
      mosaic_params, len(grid)
  )
  parallel_subgrid_size = _get_parallel_subgrid_size(
      parallel_dim_semantics, grid
  )
  num_points_in_parallel_subgrid_per_core = (
      parallel_subgrid_size + interpret_params.num_cores_per_device - 1
  ) // interpret_params.num_cores_per_device  # We round up here.
  num_iterations_per_point_in_parallel_subgrid = (
      # This is evenly divisible.
      num_iterations // parallel_subgrid_size
  )
  num_iterations_per_core = (
      num_points_in_parallel_subgrid_per_core
      * num_iterations_per_point_in_parallel_subgrid
  )
  def _get_local_grid_env(grid_point):
    if grid_mapping.local_grid_env is not None:
      return grid_mapping.local_grid_env(grid_point, grid)
    else:
      return tuple(
          pallas_core.GridAxis(idx, b)
          for dim, (idx, b) in enumerate(zip(grid_point, grid))
          if dim not in grid_mapping.vmapped_dims
      )

  def _execute_grid_for_core(core_index, token):
    # NOTE: We assume here that all parallel dimensions appear before all
    # arbitrary dimensions in the grid.  (We will have raised an error earlier
    # if this is not the case.)
    #
    # TODO(jburnim): Are we overusing nested local functions here?
    ctx = InterpretContext(
        grid_mapping=grid_mapping,
        mesh=mesh,
        axis_sizes=axis_sizes,
        axis_indices=axis_indices,  # pyrefly: ignore[bad-argument-type]
        device_id=device_id,
        local_core_id=core_index,
        mosaic_params=mosaic_params,
        interpret_params=interpret_params,
    )

    initial_iteration_idx = core_index * num_iterations_per_core
    loop_bound = jnp.minimum(
        (core_index + 1) * num_iterations_per_core, num_iterations)

    def _body(
        carry: tuple[
            jnp.ndarray,
            tuple[jnp.ndarray, ...],
            jnp.ndarray,
            tuple[jnp.ndarray, ...],
            tuple[jnp.ndarray, ...],
            tuple[jnp.ndarray, ...],
            jnp.ndarray,
        ],
        ctx: InterpretContext,
    ) -> tuple[
        jnp.ndarray,
        tuple[jnp.ndarray, ...],
        jnp.ndarray,
        tuple[jnp.ndarray, ...],
        tuple[jnp.ndarray, ...],
        tuple[jnp.ndarray, ...],
        jnp.ndarray,
    ]:
      """Performs one execution of the kernel body.

      Execution of `jaxpr` is preceded by reading kernel input buffers and
      followed by writing kernel output buffers.

      Args:
        carry: (iteration_idx, loop_idx, grid_point, prev_start_indices,
                cur_start_indices, token).
          - iteration_idx: the iteration index.
          - loop_idx: internal indices for looping over the grid.
          - grid_point: the current positions along all axes of the grid.
          - prev_start_indices: a rank-1 array that contains the start indices
            for the slices of inputs and outputs processed in the previous loop
            iteration.
          - cur_start_indices: a rank-1 array that contains the start indices
            for the slices of inputs and outputs processed in the current loop
            iteration.
          - token: the token we thread through IO callbacks to ensure they are
            executed in order.
        ctx: the InterpretContext.

      Returns:
        The carry for the next iteration.
      """
      (
          iteration_idx,
          loop_idx,
          grid_point,
          prev_start_indices,
          cur_block_indices,
          cur_start_indices,
          token,
      ) = carry
      ctx = ctx.replace(
          grid_point=grid_point, local_core_id=core_index)
      if interpret_params.grid_point_recorder is not None:
        token = callback.io_callback(
            interpret_params.grid_point_recorder,
            TOKEN_SHAPE_DTYPE,
            token,
            grid_point,
            core_index,
        )

      with pallas_core.grid_env(_get_local_grid_env(grid_point)):
        next_loop_idx = interpret_utils.get_next_indices(grid, loop_idx)
        next_grid_point = _get_grid_point(
            next_loop_idx, randomized_grid_coordinates
        )
        next_block_indices = []
        next_start_indices = []
        for bm in grid_mapping.block_mappings:
          token, block_indices, start_indices = _compute_start_indices(
              bm, next_grid_point, *scalar_buffer_ids, ctx=ctx, token=token
          )
          next_block_indices.append(block_indices)
          next_start_indices.append(start_indices)
        if jaxpr.debug_info.arg_names is not None:
          input_names, output_names = split_list(
            jaxpr.debug_info.arg_names[grid_mapping.slice_block_ops], [num_inputs])
        else:
          input_names = ["unknown",] * grid_mapping.num_inputs
          output_names = ["unknown",] * grid_mapping.num_outputs

        # Copy slices of the input to the kernel buffers.
        def _store_slice_to_kernel_input(index, input_var, memory_space, token):
          # Copy from the HBM buffer for the pallas_call input to the kernel
          # input buffer.
          # TODO(jburnim): Just use input_args[j] when the input is not aliased?
          transform = indexing.NDIndexer(
              indices=tuple(
                  indexing.Slice(st, sz) if not iid else st
                  for st, sz, iid in zip(
                      cur_start_indices[index],
                      block_shapes[index],
                      is_squeeze_dim[index],
                  )
              ),
              shape=input_args[index].shape,
              int_indexer_shape=(),
          )
          token, sliced_val = callback.io_callback(
              # TODO(jburnim): Pass source_info from the pallas_call, in case this
              # read is involved in a data race.
              functools.partial(get, input_name=input_names[index]),
              (
                  TOKEN_SHAPE_DTYPE,
                  jax.ShapeDtypeStruct(
                      input_var.aval.shape, input_var.aval.dtype
                  ),
              ),
              token,
              device_id,
              core_index,
              TPU_MEMORY_SPACE_IDXS[mosaic_core.MemorySpace.HBM],
              input_buffer_ids[index],
              (transform,),
              cur_block_indices[index],
              grid_point,
          )
          token = callback.io_callback(
              # TODO(jburnim): Pass source_info from the pallas_call, in case this
              # store is involved in a data race.
              store,
              TOKEN_SHAPE_DTYPE,
              token,
              device_id,
              core_index,
              TPU_MEMORY_SPACE_IDXS[memory_space],
              input_ids[index],
              (),
              sliced_val,
          )
          return token

        for j, var in enumerate(input_vars):
          if not isinstance(var.aval, state.AbstractRef):
            continue
          if input_var_memory_spaces[j] is _HBM:
            if var.aval.shape != block_shapes[j]:
              raise ValueError(
                  f'Kernel input {j} in HBM but does not have trivial'
                  ' BlockSpec.'
              )
            continue
          assert len(cur_start_indices[j].shape) == 1
          assert len(prev_start_indices[j].shape) == 1
          token = jax.lax.cond(
              (iteration_idx == initial_iteration_idx)
              | jax.lax.reduce_or(
                  cur_start_indices[j] != prev_start_indices[j], axes=(0,)
              ),
              functools.partial(
                  _store_slice_to_kernel_input,
                  j,
                  var,
                  input_var_memory_spaces[j],
              ),
              lambda t: t,
              token,
          )

        # Invoke the kernel body.
        token, _ = _interpret_jaxpr(
            jaxpr, *kernel_buffer_ids, ctx=ctx, token=token
        )

        # Copy from the kernel buffers to slices of the output in HBM.
        def _store_to_output_buffer(
            index, output_var, transform, memory_space, token
        ):
          token, kernel_output_val = callback.io_callback(
              # TODO(jburnim): Pass source_info from the pallas_call, in case this
              # get is involved in a data race.
              get,
              (TOKEN_SHAPE_DTYPE, output_var.aval),
              token,
              device_id,
              core_index,
              TPU_MEMORY_SPACE_IDXS[memory_space],
              kernel_output_ids[index],
              (),
          )
          token = callback.io_callback(
              # TODO(jburnim): Pass source_info from the pallas_call, in case this
              # store is involved in a data race.
              functools.partial(store, output_name=output_names[index]),
              TOKEN_SHAPE_DTYPE,
              token,
              device_id,
              core_index,
              TPU_MEMORY_SPACE_IDXS[mosaic_core.MemorySpace.HBM],
              output_buffer_ids[index],
              (transform,),
              kernel_output_val,
              cur_block_indices[num_inputs + index],
              grid_point,
          )
          return token

        output_slices : list[Any] = []
        for j, var in enumerate(output_vars):
          if output_var_memory_spaces[j] is _HBM:
            if var.aval.shape != block_shapes[num_inputs + j]:
              raise ValueError(
                  f'Kernel output {j} in HBM but does not have trivial'
                  ' BlockSpec.'
              )
            output_slices.append(None)
            continue
          assert len(cur_start_indices[num_inputs + j].shape) == 1
          assert len(next_start_indices[num_inputs + j].shape) == 1
          transform = indexing.NDIndexer(
              indices=tuple(
                  indexing.ds(st, sz) if not iid else st
                  for st, sz, iid in zip(
                      cur_start_indices[num_inputs + j],
                      block_shapes[num_inputs + j],
                      is_squeeze_dim[num_inputs + j],
                  )
              ),
              shape=output_vals[j].shape,
              int_indexer_shape=(),
          )
          if j in oi_alias_map:
            # Suppress revisiting check for output buffers that are aliased to
            # input buffers.
            output_slices.append(None)
          else:
            output_slices.append((transform,))
          token = jax.lax.cond(
              (iteration_idx + 1 == loop_bound)
              | jax.lax.reduce_or(
                  cur_start_indices[num_inputs + j]
                  != next_start_indices[num_inputs + j],
                  axes=(0,),
              ),
              functools.partial(
                  _store_to_output_buffer,
                  j,
                  var,
                  transform,
                  output_var_memory_spaces[j],
              ),
              lambda t: t,
              token,
          )
        token = callback.io_callback(
            _check_for_revisiting,
            TOKEN_SHAPE_DTYPE,
            token,
            device_id,
            core_index,
            loop_idx,
            output_slices,
        )

        ret_carry = (
            iteration_idx + 1,
            next_loop_idx,
            next_grid_point,
            cur_start_indices,
            tuple(next_block_indices),
            tuple(next_start_indices),
            token,
        )
        return ret_carry

    initial_loop_idx = interpret_utils.get_indices(grid, initial_iteration_idx)
    initial_grid_point = _get_grid_point(
      initial_loop_idx, randomized_grid_coordinates)
    with pallas_core.grid_env(_get_local_grid_env(initial_grid_point)):
      initial_block_indices = []
      initial_start_indices = []
      for bm in grid_mapping.block_mappings:
        token, block_indices, start_indices = _compute_start_indices(
            bm, initial_grid_point, *scalar_buffer_ids, ctx=ctx, token=token
        )
        initial_block_indices.append(block_indices)
        initial_start_indices.append(start_indices)
      initial_block_indices = tuple(initial_block_indices)
      initial_start_indices = tuple(initial_start_indices)

    final_carry = lax.while_loop(
        lambda carry: carry[0] < loop_bound,
        functools.partial(_body, ctx=ctx),
        (
            initial_iteration_idx,
            initial_loop_idx,
            initial_grid_point,
            initial_start_indices,  # Previous start indices are ignored on the first iteration.
            initial_block_indices,
            initial_start_indices,
            token,
        ),
    )
    return final_carry[-1]

  # TODO(jburnim): Should we only create happens-before here from core 0 to
  # the other cores?
  token = callback.io_callback(
      _update_clocks_for_device_barrier, TOKEN_SHAPE_DTYPE, token, device_id
  )

  if interpret_params.num_cores_per_device == 1:
    token = _execute_grid_for_core(jnp.int32(0), token)
  else:
    token = thread_map(
        _execute_grid_for_core,
        interpret_params.num_cores_per_device,
        token,
        device_id=device_id,
        on_exception=fail)

  # TODO(jburnim): Should we only create happens-before here from the other
  # # cores to core 0?
  token = callback.io_callback(
      _update_clocks_for_device_barrier, TOKEN_SHAPE_DTYPE, token, device_id
  )

  # Read the output from the allocated output buffers.
  ret = []
  for val, output_buffer_id, output_buffer_shape in zip(
      output_vals, output_buffer_ids, output_buffer_shapes
  ):
    token, r = callback.io_callback(
        # TODO(jburnim): Pass source_info from the pallas_call, in case this
        # get is involved in a data race.
        get,
        (TOKEN_SHAPE_DTYPE, val),
        token,
        device_id,
        0,  # local_core_id
        TPU_MEMORY_SPACE_IDXS[mosaic_core.MemorySpace.HBM],
        output_buffer_id,
        (
            indexing.NDIndexer(
                indices=tuple(indexing.ds(0, s) for s in val.shape),
                shape=output_buffer_shape,
                int_indexer_shape=(),
            ),
        ),
    )
    ret.append(r)

  token = callback.io_callback(_validate, TOKEN_SHAPE_DTYPE, token, device_id)

  # For now, when we're done with a pallas_call, we delete the shared memory.
  # We use a barrier to ensure that all devices are done running the kernel.
  #
  # TODO(jburnim): Get rid of this barrier.  And figure out how this should
  # work if we want to invoke successive pallas_calls that use the same
  # shared memory.
  token = callback.io_callback(
      _clean_up_shared_memory, TOKEN_SHAPE_DTYPE, token, device_id)

  callback.io_callback(
      ordering_barrier, TOKEN_SHAPE_DTYPE, token, ordered=True)

  return ret
