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

"""Tests for TPU-specific interpret mode.

To work around https://github.com/jax-ml/jax/issues/25671 , this file
contains only tests that do not use shard_map.
"""

from collections.abc import Callable
import dataclasses
import functools
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import pallas as pl
from jax._src import config
from jax._src import core as jax_core
from jax._src import deprecations
from jax._src import test_util as jtu
from jax._src.pallas import mpmd
from jax._src.pallas.mosaic.interpret import interpret_pallas_call as mosaic_interpret
from jax._src.pallas.mosaic.interpret import race_detection_state
from jax._src.pallas.mosaic.interpret import utils as interpret_utils
import jax.numpy as jnp
from jax.pallas import tpu as pltpu
import numpy as np


jax.config.parse_flags_with_absl()

jax.config.update('jax_threefry_partitionable', True)


class CountStoreCallbacksContext:
  """Wraps the I/O callback `store` into a callback that counts the number of calls to `store`."""

  def __init__(self):
    self._num_stores = 0
    self._saved = mosaic_interpret.store

  def __enter__(self):
    def _store_callback(self, *args, **kwargs):
      self._num_stores += 1
      return self._saved(*args, **kwargs)

    mosaic_interpret.store = functools.partial(_store_callback, self)
    return self

  def __exit__(self, ty, value, traceback):
    del ty, value, traceback
    mosaic_interpret.store = self._saved

  @property
  def num_stores(self):
    return self._num_stores


@dataclasses.dataclass(frozen=True)
class ProcessedGridPoint():
  """Represents a grid point and the ID of the core that has processed it."""
  grid_point: tuple[int, ...]
  core_id: int


class GridPointRecorderContext:
  """Records grid points in the order in which they are procsessed."""

  def __init__(self):
    self._grid_points: list[ProcessedGridPoint] = []

  def __enter__(self):
    return self

  def __exit__(self, ty, value, traceback):
    ...

  def get_recorder(
      self,
  ) -> Callable[[Any, tuple[np.int32, ...], np.int32], Any]:
    def _recorder(token, grid_point, core_id):
      processed_grid_point = ProcessedGridPoint(
          tuple(int(coord) for coord in grid_point), int(core_id)
      )
      self._grid_points.append(processed_grid_point)
      return token

    return _recorder

  @property
  def grid_points(self) -> list[ProcessedGridPoint]:
    return sorted(self._grid_points, key=lambda x: x.core_id)


# TODO(jburnim): Figure out how to safely run different instance of TPU
# interpret mode in parallel, and then remove this decorator.
@jtu.thread_unsafe_test_class()
class InterpretTest(jtu.JaxTestCase):

  def setUp(self):
    super().setUp()

    if not jtu.test_device_matches(['cpu']):
      self.skipTest('CPU-only test')

    self.num_devices = jax.device_count()
    if self.num_devices > 1:
      # Workaround for https://github.com/jax-ml/jax/issues/25671
      self.skipTest(f'requires 1 device, found {self.num_devices}')

  def tearDown(self):
    super().tearDown()
    try:
      # If an exception was thrown by a jitted computation during the test,
      # we observe/consume exception here to avoid propagating it to the
      # next test.
      jax.effects_barrier()
    except:
      pass

  @parameterized.parameters(pltpu.HBM, pl.ANY)
  def test_revisiting_is_an_error(self, memory_space):
    def kernel(x_ref, o1_ref, o2_ref):
      pass

    @jax.jit
    def run():
      return pl.pallas_call(
          kernel,
          out_shape=[
              jax.ShapeDtypeStruct((16, 256), jnp.float32),
              jax.ShapeDtypeStruct((16, 256), jnp.float32),
          ],
          grid=(4, 4),
          in_specs=[pl.BlockSpec(memory_space=memory_space)],
          out_specs=[
              pl.BlockSpec((4, 128), lambda i, j: (i, j // 2)),
              pl.BlockSpec((4, 128), lambda i, j: (j // 2, i % 2)),
          ],
          interpret=pltpu.InterpretParams(),
      )(jnp.zeros((8, 128)))

    with self.assertRaisesRegex(
        Exception, r'Revisited block .* of output 1 in iteration \(2, 0\)'):
      run()[0].block_until_ready()
    pltpu.reset_tpu_interpret_mode_state()

  def test_matmul_example(self):
    def matmul_kernel(x_ref, y_ref, z_ref):
      z_ref[...] = x_ref[...] @ y_ref[...]

    @jax.jit
    def matmul(x: jax.Array, y: jax.Array):
      return pl.pallas_call(
          matmul_kernel,
          out_shape=jax.ShapeDtypeStruct((x.shape[0], y.shape[1]), x.dtype),
          grid=(2, 2),
          in_specs=[
              pl.BlockSpec((x.shape[0] // 2, x.shape[1]), lambda i, j: (i, 0)),
              pl.BlockSpec((y.shape[0], y.shape[1] // 2), lambda i, j: (0, j)),
          ],
          out_specs=pl.BlockSpec(
              (x.shape[0] // 2, y.shape[1] // 2),
              lambda i, j: (i, j),
          ),
          interpret=pltpu.InterpretParams(),
      )(x, y)

    k1, k2 = jax.random.split(jax.random.key(0))
    x = jax.random.normal(k1, (1024, 1024))
    y = jax.random.normal(k2, (1024, 1024))
    z = matmul(x, y)
    np.testing.assert_allclose(z, x @ y, atol=1e-3)

  @parameterized.parameters('raise', 'uninitialized')
  def test_out_of_bounds_block_spec(self, out_of_bounds_reads):
    def kernel(x_ref, o_ref):
      o_ref[...] = x_ref[...]

    @jax.jit(static_argnums=(0, 1))
    def run(input_offset, output_offset):
      return pl.pallas_call(
          kernel,
          out_shape=jax.ShapeDtypeStruct((16, 128), jnp.float32),
          out_specs=pl.BlockSpec((4, 128), lambda i: (i+output_offset, 0)),
          in_specs=[pl.BlockSpec((4, 128), lambda i: (i+input_offset, 0))],
          grid=(4,),
          interpret=pltpu.InterpretParams(
              out_of_bounds_reads=out_of_bounds_reads),
      )(jnp.zeros((16, 128), jnp.float32))

    # Out-of-bounds input block.
    if out_of_bounds_reads == 'uninitialized':
      out = np.array(run(1, 0))
      np.testing.assert_equal(out[:12], 0.0)
      self.assertTrue(np.isnan(out[12:]).all())
    elif out_of_bounds_reads == 'raise':
      with self.assertRaisesRegex(
          Exception, 'Out-of-bounds block index .* for input'):
        run(1, 0)
      pltpu.reset_tpu_interpret_mode_state()

    # Out-of-bounds output block.
    if out_of_bounds_reads == 'raise':
      with self.assertRaisesRegex(
          Exception, 'Out-of-bounds block index .* for output'):
        run(0, 2)
      pltpu.reset_tpu_interpret_mode_state()

  def test_inputs_and_outputs_not_evenly_divisible_by_block_shape(self):
    def kernel(x_ref, y_ref):
      y_ref[...] = x_ref[...] + 1.0

    shape = (7, 768, 640)
    x = jnp.arange(np.prod(shape), dtype=jnp.float32).reshape(shape)

    @jax.jit
    def f(x):
      return pl.pallas_call(
          kernel,
          in_specs=[pl.BlockSpec((2, 512, 256), lambda i, j, k: (i, j, k)),],
          out_specs=pl.BlockSpec((2, 512, 256), lambda i, j, k: (i, j, k)),
          out_shape=jax.ShapeDtypeStruct(shape, jnp.float32),
          grid=(4, 2, 3),
          interpret=pltpu.InterpretParams(),
      )(x)

    y = f(x)
    np.testing.assert_array_equal(y, x + 1.0)

  @parameterized.parameters('raise', 'uninitialized')
  def test_out_of_bounds_read_index(self, out_of_bounds_reads):
    def kernel(s_ref, x_ref, o_ref):
      def read(ref, i):
        return ref[i]
      def body(carry):
        i, accum = carry
        accum += read(x_ref, i)
        return (i + 1, accum)
      start = read(x_ref, s_ref[0])
      stop = read(x_ref, s_ref[1])
      o_ref[0] = jax.lax.while_loop(
        lambda c: c[0] < stop,
        body,
        (start, jnp.int32(0)))[1]

    @jax.jit
    def run(s, x):
      return pl.pallas_call(
          kernel,
          out_shape=jax.ShapeDtypeStruct((1,), jnp.int32),
          out_specs=pl.BlockSpec(memory_space=pltpu.SMEM),
          in_specs=[
              pl.BlockSpec(memory_space=pltpu.SMEM),
              pl.BlockSpec(memory_space=pltpu.SMEM),
          ],
          interpret=pltpu.InterpretParams(
              out_of_bounds_reads=out_of_bounds_reads),
      )(s, x)

    self.assertEqual(run(jnp.array([0, 1], jnp.int32),
                         jnp.array([2, 5, 9, 15, 17], jnp.int32)),
                     9 + 15 + 17)

    if out_of_bounds_reads == 'uninitialized':
      self.assertLess(run(jnp.array([0, 1], jnp.int32),
                          jnp.array([2, 6, 9, 15, 17], jnp.int32)),
                      0)  # sum includes one uninitialized value
    elif out_of_bounds_reads == 'raise':
      with self.assertRaisesRegex(Exception, 'Out-of-bounds read'):
        _ = (
            run(
                jnp.array([0, 1], jnp.int32),
                jnp.array([2, 6, 9, 15, 17], jnp.int32),
            ),
        )
      pltpu.reset_tpu_interpret_mode_state()

  @parameterized.product(
      out_of_bounds_reads=['raise', 'uninitialized'],
      hbm_memory_space=[pltpu.HBM, pl.ANY],
  )
  def test_out_of_bounds_read_range(
      self, out_of_bounds_reads, hbm_memory_space
  ):
    def kernel(x_ref, o_ref, sem):
      pltpu.async_copy(x_ref.at[pl.ds(jnp.int32(4), 8), 1], o_ref, sem).wait()

    @jax.jit
    def run():
      return pl.pallas_call(
          kernel,
          out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
          out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
          in_specs=[pl.BlockSpec(memory_space=hbm_memory_space)],
          scratch_shapes=[pltpu.SemaphoreType.DMA],
          interpret=pltpu.InterpretParams(
              out_of_bounds_reads=out_of_bounds_reads
          ),
      )(jnp.zeros((8, 4, 128), jnp.float32))

    if out_of_bounds_reads == 'raise':
      with self.assertRaisesRegex(Exception, 'Out-of-bounds read'):
        run().block_until_ready()
      pltpu.reset_tpu_interpret_mode_state()
    else:
      out = run().block_until_ready()
      np.testing.assert_equal(np.array(out[:4]), 0.0)
      self.assertTrue(np.isnan(out[4:]).all())

  @parameterized.product(
      buffer_bounds=['logical', 'padded'],
      out_of_bounds_reads=['raise', 'uninitialized'],
      hbm_memory_space=[pltpu.HBM, pl.ANY],
  )
  def test_out_of_bounds_write_index(
      self, buffer_bounds, out_of_bounds_reads, hbm_memory_space
  ):
    def kernel(x_ref, o_ref, s_ref):
      # This write to `s_ref` tries to write to the portion [10, :]. This is
      # logically out-of-bounds, but is in-bounds for a padded allocation of
      # `s_ref` (which has shape (16, 128)).
      pltpu.sync_copy(x_ref.at[0], s_ref.at[10])
      # This read of `s_ref` is logically out-of-bounds, but we do not get here
      # since the attemped (logical) out-of-bounds write above has already
      # raised an exception. For a padded allocation of `s_ref`, this read is
      # in-bounds, and we are expecting that it returns NaNs, and not the zeros
      # that the write above has attempted to put into the padding portion.
      o_ref[0, :] = s_ref[10, :]

    @jax.jit
    def run():
      return pl.pallas_call(
          kernel,
          out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
          out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
          in_specs=[pl.BlockSpec(memory_space=hbm_memory_space)],
          scratch_shapes=[pltpu.VMEM((10, 128), jnp.float32)],
          interpret=pltpu.InterpretParams(
              buffer_bounds=buffer_bounds,
              out_of_bounds_reads=out_of_bounds_reads,
          ),
      )(jnp.zeros((8, 128), jnp.float32))

    if buffer_bounds == 'logical':
      if out_of_bounds_reads == 'raise':
        with self.assertRaisesRegex(Exception, 'Out-of-bounds write'):
          run().block_until_ready()
      elif out_of_bounds_reads == 'uninitialized':
        with self.assertRaisesRegex(Exception, 'Out-of-bounds write'):
          run().block_until_ready()
      pltpu.reset_tpu_interpret_mode_state()
    elif buffer_bounds == 'padded':
      abstract_mesh = jax.sharding.AbstractMesh(
          (), (), abstract_device=jax.sharding.AbstractDevice('TPU v6e', 1, 'tpu')
      )
      with jax.sharding.use_abstract_mesh(abstract_mesh):
        out = np.array(run().block_until_ready())
        self.assertTrue(np.isnan(out).all())

  @parameterized.product(
      buffer_bounds=['logical', 'padded'],
      out_of_bounds_reads=['raise', 'uninitialized'],
      hbm_memory_space=[pltpu.HBM, pl.ANY],
  )
  def test_out_of_bounds_write_range(
      self, buffer_bounds, out_of_bounds_reads, hbm_memory_space
  ):
    def kernel(x_ref, o_ref, s_ref):
      # This write to `s_ref` tries to write to the portion [4:12, :]. Part of
      # this portion is logically out-of-bounds; but this portion is fully
      # in-bounds for a padded allocation of `s_ref` (with shape (16, 128)).
      pltpu.sync_copy(x_ref, s_ref.at[pl.ds(jnp.int32(4), 8)])
      # This read of `s_ref` is logically out-of-bounds. For a padded allocation
      # of `s_ref`, this read is fully in-bounds, and we are expcting that it
      # returns NaNs for the padding part of the allocation, i.e. for the
      # portion [10:, :], and not the zeros that the write above has attempted
      # to put into the padding portion.
      o_ref[...] = s_ref[pl.ds(jnp.int32(4), 8)]

    @jax.jit
    def run():
      return pl.pallas_call(
          kernel,
          out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
          out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
          in_specs=[pl.BlockSpec(memory_space=hbm_memory_space)],
          scratch_shapes=[pltpu.VMEM((10, 128), jnp.float32)],
          interpret=pltpu.InterpretParams(
              out_of_bounds_reads=out_of_bounds_reads,
              buffer_bounds=buffer_bounds,
          ),
      )(jnp.zeros((8, 128), jnp.float32))

    if buffer_bounds == 'logical':
      with self.assertRaisesRegex(Exception, 'Out-of-bounds write'):
        run().block_until_ready()
      pltpu.reset_tpu_interpret_mode_state()
    elif buffer_bounds == 'padded':
      abstract_mesh = jax.sharding.AbstractMesh(
          (), (), abstract_device=jax.sharding.AbstractDevice('TPU v6e', 1, 'tpu')
      )
      with jax.sharding.use_abstract_mesh(abstract_mesh):
        out = np.array(run().block_until_ready())
        np.testing.assert_equal(out[:6], 0.0)
        self.assertTrue(np.isnan(out[6:]).all())

  @parameterized.product(
      buffer_bounds=['logical', 'padded'],
      memory_space=[pltpu.SMEM, pltpu.VMEM],
  )
  def test_smem_scratch_is_never_padded(self, buffer_bounds, memory_space):
    def kernel(x_ref, o_ref, s_ref):
      # This write to `s_ref` tries to write to the portion [10, :]. This is
      # logically out-of-bounds for a scratch buffer with shape (10, 128).
      # For VMEM with buffer_bounds='padded', the buffer is padded to (16, 128)
      # so this write is in-bounds. For SMEM, the buffer is never padded
      # (regardless of buffer_bounds), so this write is always out-of-bounds.
      pltpu.sync_copy(x_ref.at[0], s_ref.at[10])
      o_ref[0, :] = s_ref[10, :]

    @jax.jit
    def run():
      return pl.pallas_call(
          kernel,
          out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
          out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
          in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
          scratch_shapes=[memory_space((10, 128), jnp.float32)],
          interpret=pltpu.InterpretParams(
              buffer_bounds=buffer_bounds,
              out_of_bounds_reads='raise',
          ),
      )(jnp.zeros((8, 128), jnp.float32))

    if memory_space == pltpu.SMEM:
      # SMEM is never padded, so writing at index 10 of a (10, 128) buffer
      # is always out-of-bounds.
      abstract_mesh = jax.sharding.AbstractMesh(
          (), (), abstract_device=jax.sharding.AbstractDevice('TPU v6e', 1, 'tpu')
      )
      with jax.sharding.use_abstract_mesh(abstract_mesh):
        with self.assertRaisesRegex(Exception, 'Out-of-bounds write'):
          run().block_until_ready()
        pltpu.reset_tpu_interpret_mode_state()
    elif memory_space == pltpu.VMEM:
      if buffer_bounds == 'padded':
        # VMEM is padded to (16, 128), so the write at index 10 succeeds.
        abstract_mesh = jax.sharding.AbstractMesh(
            (), (), abstract_device=jax.sharding.AbstractDevice('TPU v6e', 1, 'tpu')
        )
        with jax.sharding.use_abstract_mesh(abstract_mesh):
          out = np.array(run().block_until_ready())
          self.assertTrue(np.isnan(out).all())
      else:
        with self.assertRaisesRegex(Exception, 'Out-of-bounds write'):
          run().block_until_ready()
        pltpu.reset_tpu_interpret_mode_state()

  def test_masked_store(self):
    def kernel(i_ref, j_ref, x_ref, mask_ref, o_ref):
      o_ref[...] = jnp.zeros(o_ref.shape, o_ref.dtype)
      pltpu.store(
          o_ref.at[pl.ds(pl.multiple_of(i_ref[0], 8), 16),
                   pl.ds(pl.multiple_of(j_ref[0], 128), 256)],
          x_ref[...],
          mask=mask_ref[...])

    @jax.jit
    def f(i, j, x, mask):
      return pl.pallas_call(
          kernel,
          out_shape=jax.ShapeDtypeStruct((16, 256), jnp.float32),
          grid_spec=pltpu.PrefetchScalarGridSpec(num_scalar_prefetch=2),
          interpret=pltpu.InterpretParams(),
      )(i, j, x, mask)

    i = jnp.array([8], jnp.int32)
    j = jnp.array([128], jnp.int32)
    x = jnp.ones((16, 256), dtype=jnp.float32)
    mask = np.full((16, 256), False)
    mask[0, 0] = True

    with self.subTest('in_bounds'):
      y = f(i, j, x, jnp.array(mask))
      self.assertArraysEqual(y, jnp.zeros_like(y).at[8, 128].set(1.0))

    with self.subTest('out_of_bounds'):
      mask[:] = True
      with self.assertRaisesRegex(
          Exception, 'Out-of-bounds masked swap'):
        f(i, j, x, jnp.array(mask)).block_until_ready()
      pltpu.reset_tpu_interpret_mode_state()

  def test_masked_store_to_padded_scratch_buffer(self):
    def kernel(i_ref, j_ref, x_ref, mask_ref, o_ref, s_ref):
      s_ref[...] = jnp.zeros(s_ref.shape, s_ref.dtype)
      pltpu.store(
          s_ref.at[pl.ds(pl.multiple_of(i_ref[0], 8), 8),
                   pl.ds(pl.multiple_of(j_ref[0], 128), 128)],
          x_ref[...],
          mask=mask_ref[...])
      o_ref[...] = s_ref[pl.ds(pl.multiple_of(i_ref[0], 8), 8),
                         pl.ds(pl.multiple_of(j_ref[0], 128), 128)]

    @jax.jit
    def f(i, j, x, mask):
      return pl.pallas_call(
          kernel,
          out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
          scratch_shapes=[pltpu.VMEM((10, 150), jnp.float32)],
          interpret=pltpu.InterpretParams(
              buffer_bounds='padded', out_of_bounds_reads='uninitialized'
          ),
      )(i, j, x, mask)

    i = jnp.array([8], jnp.int32)
    j = jnp.array([128], jnp.int32)
    x = jnp.ones((8, 128), dtype=jnp.float32)
    mask = np.full((8, 128), True)

    abstract_mesh = jax.sharding.AbstractMesh(
        (), (), abstract_device=jax.sharding.AbstractDevice('TPU v6e', 1, 'tpu')
    )
    with jax.sharding.use_abstract_mesh(abstract_mesh):
      out = f(i, j, x, jnp.array(mask)).block_until_ready()
      np.testing.assert_array_equal(
          out[:2, :22], jnp.ones((2, 22), dtype=jnp.float32)
      )
      self.assertTrue(np.isnan(out[2:, :]).all())
      self.assertTrue(np.isnan(out[:, 22:]).all())

  def test_padded_buffer_bounds_do_not_depend_on_the_callers_mesh(self):
    # The padding depends on the TPU that the lowering context targets, not on
    # the context that runs the compiled kernel.
    def kernel(i_ref, j_ref, x_ref, o_ref, s_ref):
      # On TPU v6e, the padded shape of the (10, 150) scratch is (16, 256).
      rows = pl.ds(pl.multiple_of(i_ref[0], 8), 8)
      lanes = pl.ds(pl.multiple_of(j_ref[0], 128), 128)
      s_ref[rows, lanes] = x_ref[...]
      o_ref[...] = s_ref[rows, lanes]

    @jax.jit
    def f(i, j, x):
      return pl.pallas_call(
          kernel,
          out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
          scratch_shapes=[pltpu.VMEM((10, 150), jnp.float32)],
          interpret=pltpu.InterpretParams(
              buffer_bounds='padded', out_of_bounds_reads='uninitialized'
          ),
      )(i, j, x)

    i = jnp.array([8], jnp.int32)
    j = jnp.array([128], jnp.int32)
    x = jnp.ones((8, 128), dtype=jnp.float32)
    abstract_mesh = jax.sharding.AbstractMesh(
        (), (), abstract_device=jax.sharding.AbstractDevice('TPU v6e', 1, 'tpu')
    )
    with jax.sharding.use_abstract_mesh(abstract_mesh):
      compiled = f.lower(i, j, x).compile()
    out = compiled(i, j, x)
    np.testing.assert_array_equal(out[:2, :22], 1.0)
    self.assertTrue(np.isnan(out[2:, :]).all())
    self.assertTrue(np.isnan(out[:, 22:]).all())

  def test_scalar_prefetch_example(self):
    def dynamic_slice_kernel(indices, x_ref, o_ref):
      del indices
      o_ref[...] = x_ref[...]

    @jax.jit(static_argnums=(2,))
    def block_dynamic_slice(x, starts, sizes):
      grid_spec = pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=1,
          grid=(1, 1),
          in_specs=[
              pl.BlockSpec(
                  sizes, lambda i, j, block_idx: (block_idx[0], block_idx[1])
              )
          ],
          out_specs=pl.BlockSpec(sizes, lambda *_: (0, 0)),
      )

      kernel = pl.pallas_call(
          dynamic_slice_kernel,
          grid_spec=grid_spec,
          out_shape=jax.ShapeDtypeStruct(shape=sizes, dtype=x.dtype),
          interpret=pltpu.InterpretParams(),
      )
      block_idx = jnp.array([starts[0] // sizes[0], starts[1] // sizes[1]])
      return kernel(block_idx, x)

    shape = (512, 512)
    x = jnp.reshape(jnp.arange(np.prod(shape), dtype=jnp.int32), shape)
    result = block_dynamic_slice(
        x, starts=jnp.array([128, 256]), sizes=(128, 128)
    )
    ref = jax.lax.dynamic_slice(
        x, start_indices=(128, 256), slice_sizes=(128, 128)
    )
    np.testing.assert_allclose(result, ref)

  def test_dynamic_grid_and_aliasing(self):
    def kernel(s1_ref, s2_ref, x_ref, o_ref):
      del s2_ref
      o_ref[...] = x_ref[...] + s1_ref[0].astype(x_ref.dtype)

    iters = jax.random.randint(jax.random.key(0), (), 10, 20, dtype=jnp.int32)

    @jax.jit
    def f(s1, s2, x):
      return pl.pallas_call(
          kernel,
          out_shape=jax.ShapeDtypeStruct.like(x),
          grid_spec=pltpu.PrefetchScalarGridSpec(
              num_scalar_prefetch=2,
              grid=(iters,),
              in_specs=[
                  pl.BlockSpec(x.shape, lambda i, *_: (0, 0)),
              ],
              out_specs=pl.BlockSpec(x.shape, lambda i, *_: (0, 0)),
          ),
          input_output_aliases={2: 0},
          interpret=pltpu.InterpretParams(),
      )(s1, s2, x)

    s1 = jnp.array([1], dtype=jnp.int32)
    s2 = jnp.array([2], dtype=jnp.int32)
    x = jnp.arange(32 * 128.0).reshape((32, 128))
    y = f(s1, s2, x)
    # NOTE: No matter how many times the kernel body is run, the kernel input
    # buffer will only be written once by the pallas_call machinery, just
    # before the first iteration. So the output will be x + 1 , despite the
    # aliasing in HBM.
    np.testing.assert_allclose(y, x + 1.0)

  def test_aliasing(self):
    def kernel(x_ref, o_ref, s_ref):
      @pl.when((pl.program_id(0) == 0) & (pl.program_id(1) == 0))
      def _():
        s_ref[0] = jnp.int32(0)

      s = s_ref[0]
      s_ref[0] = s + 1
      o_ref[:] = x_ref[:] + s.astype(x_ref.dtype)

    x = jnp.zeros((4 * 8, 4 * 128))
    y = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct.like(x),
        grid=(4, 4),
        in_specs=[
            pl.BlockSpec(block_shape=(8, 128), index_map=lambda i, j: (i, j)),
        ],
        out_specs=pl.BlockSpec(
            block_shape=(8, 128), index_map=lambda i, j: (j, i)
        ),
        scratch_shapes=(pltpu.SMEM((1,), jnp.int32),),
        input_output_aliases={0: 0},
        interpret=pltpu.InterpretParams(),
    )(x)

    expected = np.zeros((4, 4))
    t = 0
    for i in range(4):
      for j in range(4):
        expected[j, i] = expected[i, j] + t
        t += 1
    # NOTE: expected is
    #   [[0, 5, 10, 15],
    #    [1, 5, 15, 20],
    #    [2, 6, 10, 25],
    #    [3, 7, 11, 15]]
    np.testing.assert_allclose(y[::8, ::128], expected)

  @parameterized.product(
      dma_execution_mode=['eager', 'on_wait'],
      hbm_memory_space=[pltpu.HBM, pl.ANY],
  )
  def test_race_detection(self, dma_execution_mode, hbm_memory_space):
    def kernel_without_race(x_ref, o_ref, t_ref, sem):
      copy = pltpu.make_async_copy(x_ref, t_ref, sem)
      copy.start()
      copy.wait()
      o_ref[...] = t_ref[...] + 1.0

    def kernel_with_race(x_ref, o_ref, t_ref, sem):
      copy = pltpu.make_async_copy(x_ref, t_ref, sem)
      copy.start()
      # This read of t_ref races with the above DMA's write of t_ref.
      o_ref[...] = t_ref[...] + 1.0
      copy.wait()

    x = jnp.zeros((8, 128), jnp.float32)
    y = pl.pallas_call(
        kernel_without_race,
        out_shape=jax.ShapeDtypeStruct.like(x),
        in_specs=[pl.BlockSpec(memory_space=hbm_memory_space)],
        scratch_shapes=[
            pltpu.VMEM(x.shape, x.dtype),
            pltpu.SemaphoreType.DMA,
        ],
        interpret=pltpu.InterpretParams(
            detect_races=True, dma_execution_mode=dma_execution_mode
        ),
    )(x).block_until_ready()
    np.testing.assert_allclose(y, x + 1.0)

    with self.assertRaisesRegex(jax.errors.JaxRuntimeError, 'RACE DETECTED'):
      pl.pallas_call(
          kernel_with_race,
          out_shape=jax.ShapeDtypeStruct.like(x),
          in_specs=[pl.BlockSpec(memory_space=hbm_memory_space)],
          scratch_shapes=[
              pltpu.VMEM(x.shape, x.dtype),
              pltpu.SemaphoreType.DMA,
          ],
          interpret=pltpu.InterpretParams(
              detect_races=True, dma_execution_mode=dma_execution_mode
          ),
      )(x).block_until_ready()

  def test_skip_floating_point_ops(self):
    def matmul_kernel(x_ref, y_ref, z_ref):
      z_ref[...] = x_ref[...] @ y_ref[...]

    def matmul(x: jax.Array, y: jax.Array):
      return pl.pallas_call(
          matmul_kernel,
          out_shape=jax.ShapeDtypeStruct((x.shape[0], y.shape[1]), x.dtype),
          interpret=pltpu.InterpretParams(
              skip_floating_point_ops=True
          ),
      )(x, y)

    k1, k2 = jax.random.split(jax.random.key(0))
    x = jax.random.normal(k1, (1024, 1024))
    y = jax.random.normal(k2, (1024, 1024))
    z = jax.jit(matmul)(x, y)
    np.testing.assert_array_equal(z, jnp.full_like(z, jnp.inf))

    lowered = jax.jit(matmul).lower(x, y).as_text(dialect='stablehlo')
    self.assertNotIn('dot_general', lowered)

  @parameterized.parameters('jit', 'cond', 'fori_loop')
  def test_skip_floating_point_ops_with_float_literal_in_nested_jaxpr(
      self, nesting
  ):
    # The float literal 1.0 is passed into the nested jaxpr as a Python scalar,
    # which has a dtype but no shape.
    def fn(x):
      return jnp.where(x == 0, 1.0, x)

    def kernel(x_ref, o_ref):
      x = x_ref[...]
      if nesting == 'jit':
        o_ref[...] = jax.jit(fn)(x)
      elif nesting == 'cond':
        o_ref[...] = jax.lax.cond(x[0, 0] > 1.0, fn, lambda x: x, x)
      else:
        o_ref[...] = jax.lax.fori_loop(0, 2, lambda i, x: fn(x), x)

    x = jnp.zeros((8, 128), jnp.float32)
    y = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
        interpret=pltpu.InterpretParams(skip_floating_point_ops=True),
    )(x)
    np.testing.assert_array_equal(y, jnp.full_like(y, jnp.inf))

  def test_trace_value(self):
    def kernel(s_ref, x_ref, o_ref):
      pltpu.trace_value('s', s_ref[0])
      o_ref[...] = x_ref[...] + s_ref[0]

    s = jnp.array([3], jnp.int32)
    x = jnp.arange(8 * 128, dtype=jnp.int32).reshape(8, 128)
    y = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.SMEM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
        ],
        interpret=pltpu.InterpretParams(),
    )(s, x)
    np.testing.assert_array_equal(y, x + 3)

  @parameterized.parameters('nan', 'zero')
  def test_uninitialized_memory(self, uninitialized_memory):
    def kernel(o1_ref, o2_ref, o3_ref, t1_ref, t2_ref):
      o1_ref[...] = t1_ref[...]
      o2_ref[...] = t2_ref[...]

    x, y, z = pl.pallas_call(
        kernel,
        out_shape=[
            jax.ShapeDtypeStruct((8, 128), jnp.bfloat16),
            jax.ShapeDtypeStruct((8, 128), jnp.int16),
            jax.ShapeDtypeStruct((8, 128), jnp.float32),
        ],
        in_specs=[],
        scratch_shapes=[
            pltpu.VMEM((8, 128), jnp.bfloat16),
            pltpu.VMEM((8, 128), jnp.int16),
        ],
        interpret=pltpu.InterpretParams(
            uninitialized_memory=uninitialized_memory
        ),
    )()
    if uninitialized_memory == 'nan':
      self.assertTrue(jnp.isnan(x).all())
      np.testing.assert_equal(np.array(y), 32767)
      self.assertTrue(jnp.isnan(z).all())
    if uninitialized_memory == 'zero':
      np.testing.assert_equal(np.array(x), 0)
      np.testing.assert_equal(np.array(y), 0)
      np.testing.assert_equal(np.array(z), 0)

  def test_correct_number_of_stores(self):
    def kernel(x_ref, s_ref, o_ref):
      s = s_ref[0]
      x_ref[:] += jax.lax.full_like(x_ref, s)
      s_ref[0] = s + 1
      o_ref[:] = x_ref[:]

    def kernel_call(x, s):
      return pl.pallas_call(
          kernel,
          out_shape=jax.ShapeDtypeStruct((16, 256), jnp.float32),
          grid=(2, 2),
          in_specs=[
              pl.BlockSpec((8, 256), lambda i, j: (i, 0)),
              pl.BlockSpec(memory_space=pltpu.SMEM),
          ],
          out_specs=pl.BlockSpec((8, 256), lambda i, j: (i, 0)),
          interpret=pltpu.InterpretParams(),
      )(x, s)

    with CountStoreCallbacksContext() as store_callbacks_counter:
      result = jax.jit(kernel_call)(
          jnp.zeros((16, 256), jnp.float32), jnp.zeros((1,), jnp.int32)
      )
      np.testing.assert_allclose(result[::8, ::256], [[1.0], [5.0]])
      self.assertEqual(store_callbacks_counter.num_stores, 5)

  def test_randomization_of_parallel_dimensions(self):
    def kernel(s_ref, o_ref):
      s = s_ref[0]
      s_ref[0] = s + 1
      o_ref[:] = jax.lax.full_like(o_ref, s)

    def kernel_call_dimensions_parallel_arbitrary(s, grid_point_recorder):
      return pl.pallas_call(
          kernel,
          out_shape=jax.ShapeDtypeStruct((32, 512), jnp.float32),
          grid=(4, 4),
          in_specs=[pl.BlockSpec(memory_space=pltpu.SMEM)],
          out_specs=pl.BlockSpec((8, 128), lambda i, j: (i, j)),
          interpret=pltpu.InterpretParams(
              random_seed=12345, grid_point_recorder=grid_point_recorder
          ),
          compiler_params=pltpu.CompilerParams(
              dimension_semantics=('parallel', 'arbitrary')
          ),
      )(s)

    with GridPointRecorderContext() as grid_point_recorder:
      result = jax.jit(
          kernel_call_dimensions_parallel_arbitrary, static_argnums=1
      )(
          jnp.zeros((1,), jnp.int32),
          grid_point_recorder.get_recorder(),
      )
      np.testing.assert_allclose(
          result[::8, ::128],
          [
              [ 8.0,  9.0, 10.0, 11.0],
              [12.0, 13.0, 14.0, 15.0],
              [ 0.0,  1.0,  2.0,  3.0],
              [ 4.0,  5.0,  6.0,  7.0],
          ],
      )
      self.assertListEqual(
          grid_point_recorder.grid_points,
          [
              ProcessedGridPoint((2, 0), 0),
              ProcessedGridPoint((2, 1), 0),
              ProcessedGridPoint((2, 2), 0),
              ProcessedGridPoint((2, 3), 0),
              ProcessedGridPoint((3, 0), 0),
              ProcessedGridPoint((3, 1), 0),
              ProcessedGridPoint((3, 2), 0),
              ProcessedGridPoint((3, 3), 0),
              ProcessedGridPoint((0, 0), 0),
              ProcessedGridPoint((0, 1), 0),
              ProcessedGridPoint((0, 2), 0),
              ProcessedGridPoint((0, 3), 0),
              ProcessedGridPoint((1, 0), 0),
              ProcessedGridPoint((1, 1), 0),
              ProcessedGridPoint((1, 2), 0),
              ProcessedGridPoint((1, 3), 0),
          ],
      )

  def test_dimensions_arbitrary_parallel_raises(self):
    def kernel_call(s):
      def kernel(s_ref, o_ref):
        s = s_ref[0]
        o_ref[0] = s

      return pl.pallas_call(
          kernel,
          out_shape=jax.ShapeDtypeStruct((32, 512), jnp.float32),
          grid=(4, 4),
          in_specs=[pl.BlockSpec(memory_space=pltpu.SMEM)],
          out_specs=pl.BlockSpec((8, 128), lambda i, j: (i, j)),
          interpret=pltpu.InterpretParams(random_seed=12345),
          compiler_params=pltpu.CompilerParams(
              dimension_semantics=('arbitrary', 'parallel')
          ),
      )(s)

    with self.assertRaises(ValueError):
      jax.jit(kernel_call)(
          jnp.zeros((1,), jnp.int32),
      )

  def test_dynamic_parallel_dimension_raises(self):
    def kernel(o_ref):
      o_ref[0] = 42.0

    @jax.jit
    def kernel_call_dynamic_parallel_dimension():
      dim_size = jax.random.randint(
          jax.random.key(0), (), 10, 20, dtype=jnp.int32
      )
      return pl.pallas_call(
          kernel,
          out_shape=jax.ShapeDtypeStruct((1,), jnp.float32),
          grid=(dim_size,),
          in_specs=[],
          out_specs=pl.BlockSpec((1,), lambda _: (0,)),
          interpret=pltpu.InterpretParams(),
          compiler_params=pltpu.CompilerParams(
              dimension_semantics=('parallel',)
          ),
      )()

    with self.assertRaises(jax.errors.ConcretizationTypeError):
      kernel_call_dynamic_parallel_dimension()

  @parameterized.product(
      num_cores=[1, 2, 4],
      use_context_manager=[False, True],
  )
  def test_kernel(self, num_cores, use_context_manager):
    mesh = pltpu.TensorCoreMesh(axis_name='x', num_cores=num_cores)
    interpret = False if use_context_manager else pltpu.InterpretParams()
    slc_size = 16 // mesh.shape['x']

    @jax.jit
    def f(x):
      @pl.kernel(
          out_type=x,
          mesh=mesh,
          scratch_types=[
              pltpu.VMEM((slc_size, 128), x.dtype),
              pltpu.VMEM((slc_size, 128), x.dtype),
              pltpu.SemaphoreType.DMA,
              pltpu.SemaphoreType.REGULAR,
          ],
          interpret=interpret,
      )
      def kernel(x_ref, y_ref, x_vmem_ref, y_vmem_ref, dma_sem, sem):
        num_cores = jax.lax.axis_size('x')
        slc_size = 16 // num_cores
        # Barrier so we deadlock unless the core_map is actually parallel.
        for i in range(num_cores):
          pl.semaphore_signal(sem, 1, core_index=i)
        pl.semaphore_wait(sem, num_cores)

        core_index = jax.lax.axis_index('x')
        slc = pl.ds(core_index * slc_size, slc_size)
        pltpu.async_copy(
            x_ref.at[slc],
            x_vmem_ref,
            dma_sem,
        ).wait()
        y = x_vmem_ref[...] + jax.lax.axis_index('x') + 1
        y_vmem_ref[...] = y
        pltpu.async_copy(y_vmem_ref, y_ref.at[slc], dma_sem).wait()
      return kernel(x)

    x = jnp.arange(16 * 128, dtype=jnp.int32).reshape((16, 128))
    expected_out = (
        x.reshape((num_cores, -1, 128)) + 1
        + jnp.arange(num_cores, dtype=jnp.int32)[..., None, None]
    ).reshape(x.shape)

    if use_context_manager:
      with pltpu.force_tpu_interpret_mode():
        y = f(x)
    else:
      y = f(x)
    np.testing.assert_array_equal(y, expected_out)

  def test_kernel_exception_no_hang(self):
    @pl.kernel(
        mesh=pltpu.TensorCoreMesh(axis_name='core', num_cores=2),
        out_type=jax.ShapeDtypeStruct((8, 128), jnp.float32),
        scratch_types=[pltpu.VMEM((8, 128), jnp.float32),
                       pltpu.SemaphoreType.REGULAR],
        interpret=pltpu.InterpretParams())
    def kernel(x_ref, o_ref, vmem_ref, sem):
      core_index = jax.lax.axis_index('core')
      jax.debug.print('core_index: {core_index}', core_index=core_index)
      @pl.when(core_index == 1)
      def _():
        t = vmem_ref[100, 0]
        vmem_ref[100, 0] = t
        pl.semaphore_signal(sem, 1, core_index=0)

      @pl.when(core_index == 0)
      def _():
        # This wait will never succeed, as the other core raises before
        # signaling the semaphore.
        pl.semaphore_wait(sem, 1)
        pltpu.sync_copy(x_ref, o_ref)

    x = jnp.ones((8, 128), dtype=jnp.float32)

    # TODO(jburnim): Check for 'vmem_ref[0, 0] = vmem_ref[100, 0]' and
    # 'Out-of-bounds read' in the error message once we can reliably propagate
    # the original exception out of a thread_map.
    with self.assertRaises(jax.errors.JaxRuntimeError):
      kernel(x).block_until_ready()

  def test_kernel_under_disable_jit(self):
    disable_jit_seen = []

    @pl.kernel(
        out_type=jax.ShapeDtypeStruct((8, 128), jnp.float32),
        mesh=pltpu.TensorCoreMesh(axis_name='core', num_cores=1),
        interpret=pltpu.InterpretParams(),
    )
    def kernel(x_ref, o_ref):
      disable_jit_seen.append(config.disable_jit.value)
      pltpu.sync_copy(x_ref, o_ref)

    x = jnp.ones((8, 128), dtype=jnp.float32)
    with jax.disable_jit():
      np.testing.assert_array_equal(kernel(x), x)
    self.assertEqual(set(disable_jit_seen), {False})

  @parameterized.parameters(pltpu.HBM, pl.ANY)
  def test_hbm_allocation_in_run_scoped_raises(self, hbm_memory_space):
    mesh = pltpu.TensorCoreMesh(axis_name='x', num_cores=1)

    @jax.jit
    def f(x):
      @pl.kernel(
          out_type=x,
          mesh=mesh,
          interpret=pltpu.InterpretParams(),
      )
      def kernel(x_ref, y_ref):
        def copy(hbm):
          pltpu.sync_copy(x_ref, hbm)
          pltpu.sync_copy(hbm, y_ref)

        pl.run_scoped(
            copy,
            hbm_memory_space(x_ref.shape, x_ref.dtype),
        )

      return kernel(x)

    with self.assertRaisesRegex(
        ValueError, r'Cannot allocate HBM in `run_scoped`.'
    ):
      f(jnp.arange(8))

  @parameterized.product(
      first_core_to_copy=[0, 1],
      dma_execution_mode=['eager', 'on_wait'],
  )
  def test_megacore_kernel_with_hbm_out_without_race(
      self, first_core_to_copy, dma_execution_mode
  ):
    mesh = pltpu.TensorCoreMesh(axis_name='x', num_cores=2)
    second_core_to_copy = 1 if first_core_to_copy == 0 else 0

    @jax.jit
    def f(x):
      # Thanks to the semaphore `sem` below, this test is race-free: both cores
      # allocate a per-core VMEM buffer in the nested `run_scoped` and access
      # the shared HBM output `y_ref` entirely sequentially.
      @pl.kernel(
          out_type=x,
          mesh=mesh,
          interpret=pltpu.InterpretParams(
              detect_races=True,
              dma_execution_mode=dma_execution_mode,
          ),
      )
      def kernel(x_ref, y_ref):
        def body(sem):
          @pl.when(jax.lax.axis_index('x') == second_core_to_copy)
          def _():
            pl.semaphore_wait(sem, 1)

          def copy(x_vmem_ref):
            pltpu.sync_copy(x_ref, x_vmem_ref)
            pltpu.sync_copy(x_vmem_ref, y_ref)

          pl.run_scoped(
              copy,
              pltpu.VMEM(x_ref.shape, x_ref.dtype),
          )

          @pl.when(jax.lax.axis_index('x') == first_core_to_copy)
          def _():
            pl.semaphore_signal(sem, 1, core_index=second_core_to_copy)

        pl.run_scoped(
            body,
            pltpu.SemaphoreType.REGULAR,
        )

      return kernel(x)

    x = jnp.arange(16 * 128, dtype=jnp.int32).reshape((16, 128))
    y = f(x)
    np.testing.assert_array_equal(y, x)

  def test_grid_names(self):
    def kernel(x, y):
      y[:] = (x[:] + 10.0 * jax.lax.axis_index('foo').astype(x.dtype)
              + jax.lax.axis_index('bar').astype(x.dtype))

    @jax.jit
    def f(x):
      return pl.pallas_call(
          kernel,
          grid=(('foo', 2), ('bar', 4)),
          in_specs=[pl.BlockSpec((8, 128), lambda i, j: (i, j))],
          out_specs=pl.BlockSpec((8, 128), lambda i, j: (i, j)),
          out_shape=jax.ShapeDtypeStruct((2 * 8, 4 * 128), jnp.float32),
          interpret=pltpu.InterpretParams(),
      )(x)

    x = jnp.zeros((2 * 8, 4 * 128), dtype=jnp.float32)
    y = f(x)
    self.assertArraysEqual(
        jnp.array([[0.0, 1.0, 2.0, 3.0],
                   [10.0, 11.0, 12.0, 13.0]], dtype=jnp.float32),
        y[::8, ::128])

  @parameterized.product(
      slow_core=[0, 1],
      dma_execution_mode=['eager', 'on_wait'],
  )
  def test_megacore_kernel_with_hbm_out_with_race(
      self, slow_core, dma_execution_mode
  ):
    mesh = pltpu.TensorCoreMesh(axis_name='x', num_cores=2)

    @jax.jit
    def f(x, y):
      @pl.kernel(
          out_type=(
              x,
              jax.ShapeDtypeStruct((y.shape[0], y.shape[0]), dtype=y.dtype),
          ),
          mesh=mesh,
          interpret=pltpu.InterpretParams(
              detect_races=True,
              dma_execution_mode=dma_execution_mode,
              on_race='warn',
          ),
      )
      def kernel(x_ref, y_ref, z_ref, o_ref):
        """Copies `x_ref` to `z_ref` and computes `y_ref @ y_ref^t` into `o_ref`."""
        # The slow core performs an expensive matrix multiplication, and then
        # copies from `x_ref` to the shared HBM output `z_ref` through a
        # per-core VMEM buffer. The other core (the fast core) proceeds directly
        # to copying from `x_ref` to `z_ref` without synchronizing, causing a
        # write-write race on the shared HBM output `z_ref`.
        def body(x_vmem_ref, vmem_ref_0, vmem_ref_1):
          @pl.when(jax.lax.axis_index('x') == slow_core)
          def _():
            pltpu.sync_copy(y_ref, vmem_ref_0)
            vmem_ref_1[...] = vmem_ref_0[...] @ jnp.transpose(vmem_ref_0[...])
            pltpu.sync_copy(vmem_ref_1, o_ref)

          pltpu.sync_copy(x_ref, x_vmem_ref)
          pltpu.sync_copy(x_vmem_ref, z_ref)

        pl.run_scoped(
            body,
            pltpu.VMEM(x.shape, x.dtype),
            pltpu.VMEM(y.shape, dtype=y.dtype),
            pltpu.VMEM((y.shape[0], y.shape[0]), dtype=y.dtype),
        )

      return kernel(x, y)

    x = jnp.arange(16 * 128, dtype=jnp.int32).reshape((16, 128))
    y = jax.random.randint(
        jax.random.key(0), (1024, 1024), minval=-100, maxval=100
    )
    _, o = f(x, y)
    # We do not assert that the first result of `f` must be equal to `x`. This
    # is because the copying from `x` to the first result of `f` is racy, and
    # we should therefore not expect the first result of `f` to have a
    # well-defined value.
    np.testing.assert_array_equal(o, y @ jnp.transpose(y))
    self.assertTrue(mosaic_interpret.races.races_found)

  def test_two_cores_along_parallel_dimension_with_race(self):
    def kernel(x_ref, o_ref, vmem_ref):
      vmem_ref[...] = x_ref[...]
      o_ref[...] = x_ref[...] + vmem_ref[...]

    x = jnp.ones((8, 128), jnp.float32)
    trace_count = [0]

    @jax.jit
    def f(x):
      trace_count[0] += 1
      return pl.pallas_call(
          kernel,
          grid=(2,),
          out_shape=jax.ShapeDtypeStruct.like(x),
          in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
          scratch_shapes=[
              pltpu.VMEM(x.shape, x.dtype),
          ],
          compiler_params=pltpu.CompilerParams(
              dimension_semantics=('parallel',),
          ),
          interpret=pltpu.InterpretParams(
              num_cores_or_threads=2,
              detect_races=False,
          ),
      )(x)

    y = f(x).block_until_ready()
    np.testing.assert_allclose(y, 2.0 * x)

    with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(
        num_cores_or_threads=1,
        detect_races=True,
    )):
      y = f(x).block_until_ready()
    np.testing.assert_allclose(y, 2.0 * x)
    self.assertEqual(trace_count[0], 2)

    with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(
        num_cores_or_threads=2,
        detect_races=True,
    )):
      with self.assertRaisesRegex(jax.errors.JaxRuntimeError, 'RACE DETECTED'):
        f(x).block_until_ready()
    self.assertEqual(trace_count[0], 3)

  def test_two_cores_along_parallel_dimension_no_race(self):
    def kernel(x_ref, o_ref, vmem_ref):
      vmem_ref[...] = x_ref[...]
      o_ref[...] = x_ref[...] + vmem_ref[...]

    x = jnp.ones((16, 128), jnp.float32)
    y = pl.pallas_call(
        kernel,
        grid=(2,),
        out_shape=jax.ShapeDtypeStruct.like(x),
        out_specs=pl.BlockSpec(
            (8, 128),
            lambda i: (i, 0),
        ),
        in_specs=[
            pl.BlockSpec(
                (8, 128),
                lambda i: (i, 0),
            ),
        ],
        scratch_shapes=[
            pltpu.VMEM((8, 128), x.dtype),
        ],
        interpret=pltpu.InterpretParams(
            num_cores_or_threads=2,
            detect_races=True,
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=('parallel',)
        ),
    )(x).block_until_ready()
    np.testing.assert_allclose(y, 2.0 * x)

  def test_parallel_dimension_and_multiple_cores(self):
    def kernel(s_ref, in_ref, o_ref):
      # NOTE: diff should be 0.
      diff = in_ref[...] - jnp.float32(4 * pl.program_id(0) + pl.program_id(1))

      s = s_ref[0]
      s_ref[0] = s + 1
      o_ref[:] = jax.lax.full_like(o_ref, s) + diff

    def kernel_call(s, num_cores_per_device, grid_point_recorder):
      block_input = jnp.repeat(
          jnp.repeat(
              jnp.arange(16, dtype=jnp.float32).reshape((4, 4)), 128, axis=1),
          8, axis=0)
      return pl.pallas_call(
          kernel,
          out_shape=jax.ShapeDtypeStruct((32, 512), jnp.float32),
          grid=(4, 4),
          in_specs=[
              pl.BlockSpec(memory_space=pltpu.SMEM),
              pl.BlockSpec((8, 128), lambda i, j: (i, j)),
          ],
          out_specs=pl.BlockSpec((8, 128), lambda i, j: (i, j)),
          interpret=pltpu.InterpretParams(
              random_seed=12345,
              num_cores_or_threads=num_cores_per_device,
              grid_point_recorder=grid_point_recorder,
              detect_races=True,
          ),
          compiler_params=pltpu.CompilerParams(
              dimension_semantics=('parallel', 'arbitrary')
          ),
      )(s, block_input)

    with self.subTest('num_cores_per_device=1'):
      with GridPointRecorderContext() as grid_point_recorder:
        result = jax.jit(kernel_call, static_argnums=(1, 2))(
            jnp.zeros((1,), jnp.float32), 1, grid_point_recorder.get_recorder()
        )
        np.testing.assert_allclose(
            result[::8, ::128],
            [
                [8.0, 9.0, 10.0, 11.0],
                [12.0, 13.0, 14.0, 15.0],
                [0.0, 1.0, 2.0, 3.0],
                [4.0, 5.0, 6.0, 7.0],
            ],
        )
        self.assertListEqual(
            grid_point_recorder.grid_points,
            # parallel_subgrid_size = 4
            # num_parallel_points_per_core = (4 + 1 - 1) // 1 = 4
            # num_iterations_per_core = 4 * (16 // 4) = 16
            [
                ProcessedGridPoint((2, 0), 0),
                ProcessedGridPoint((2, 1), 0),
                ProcessedGridPoint((2, 2), 0),
                ProcessedGridPoint((2, 3), 0),
                ProcessedGridPoint((3, 0), 0),
                ProcessedGridPoint((3, 1), 0),
                ProcessedGridPoint((3, 2), 0),
                ProcessedGridPoint((3, 3), 0),
                ProcessedGridPoint((0, 0), 0),
                ProcessedGridPoint((0, 1), 0),
                ProcessedGridPoint((0, 2), 0),
                ProcessedGridPoint((0, 3), 0),
                ProcessedGridPoint((1, 0), 0),
                ProcessedGridPoint((1, 1), 0),
                ProcessedGridPoint((1, 2), 0),
                ProcessedGridPoint((1, 3), 0),
            ],
        )

    with self.subTest('num_cores_per_device=2'):
      with GridPointRecorderContext() as grid_point_recorder:
        result = jax.jit(kernel_call, static_argnums=(1, 2))(
            jnp.zeros((1,), jnp.float32), 2, grid_point_recorder.get_recorder()
        )
        np.testing.assert_allclose(
            result[::8, ::128],
            [
                [0.0, 1.0, 2.0, 3.0],
                [4.0, 5.0, 6.0, 7.0],
                [0.0, 1.0, 2.0, 3.0],
                [4.0, 5.0, 6.0, 7.0],
            ],
        )
        self.assertListEqual(
            grid_point_recorder.grid_points,
            # parallel_subgrid_size = 4
            # num_parallel_points_per_core = (4 + 2 - 1) // 2 = 2
            # num_iterations_per_core = 2 * (16 // 4) = 8
            [
                ProcessedGridPoint((2, 0), 0),
                ProcessedGridPoint((2, 1), 0),
                ProcessedGridPoint((2, 2), 0),
                ProcessedGridPoint((2, 3), 0),
                ProcessedGridPoint((3, 0), 0),
                ProcessedGridPoint((3, 1), 0),
                ProcessedGridPoint((3, 2), 0),
                ProcessedGridPoint((3, 3), 0),
                ProcessedGridPoint((0, 0), 1),
                ProcessedGridPoint((0, 1), 1),
                ProcessedGridPoint((0, 2), 1),
                ProcessedGridPoint((0, 3), 1),
                ProcessedGridPoint((1, 0), 1),
                ProcessedGridPoint((1, 1), 1),
                ProcessedGridPoint((1, 2), 1),
                ProcessedGridPoint((1, 3), 1),
            ],
        )

    with self.subTest('num_cores_per_device=3'):
      with GridPointRecorderContext() as grid_point_recorder:
        result = jax.jit(kernel_call, static_argnums=(1, 2))(
            jnp.zeros((1,), jnp.float32), 3, grid_point_recorder.get_recorder()
        )
        np.testing.assert_allclose(
            result[::8, ::128],
            [
                [0.0, 1.0, 2.0, 3.0],
                [4.0, 5.0, 6.0, 7.0],
                [0.0, 1.0, 2.0, 3.0],
                [4.0, 5.0, 6.0, 7.0],
            ],
        )
        self.assertListEqual(
            grid_point_recorder.grid_points,
            # parallel_subgrid_size = 4
            # num_parallel_points_per_core = (4 + 3 - 1) // 3 = 2
            # num_iterations_per_core = 2 * (16 // 4) = 8
            [
                ProcessedGridPoint((2, 0), 0),
                ProcessedGridPoint((2, 1), 0),
                ProcessedGridPoint((2, 2), 0),
                ProcessedGridPoint((2, 3), 0),
                ProcessedGridPoint((3, 0), 0),
                ProcessedGridPoint((3, 1), 0),
                ProcessedGridPoint((3, 2), 0),
                ProcessedGridPoint((3, 3), 0),
                ProcessedGridPoint((0, 0), 1),
                ProcessedGridPoint((0, 1), 1),
                ProcessedGridPoint((0, 2), 1),
                ProcessedGridPoint((0, 3), 1),
                ProcessedGridPoint((1, 0), 1),
                ProcessedGridPoint((1, 1), 1),
                ProcessedGridPoint((1, 2), 1),
                ProcessedGridPoint((1, 3), 1),
            ],
        )

    with self.subTest('num_cores_per_device=4'):
      with GridPointRecorderContext() as grid_point_recorder:
        result = jax.jit(kernel_call, static_argnums=(1, 2))(
            jnp.zeros((1,), jnp.float32), 4, grid_point_recorder.get_recorder()
        )
        np.testing.assert_allclose(
            result[::8, ::128],
            [
                [0.0, 1.0, 2.0, 3.0],
                [0.0, 1.0, 2.0, 3.0],
                [0.0, 1.0, 2.0, 3.0],
                [0.0, 1.0, 2.0, 3.0],
            ],
        )
        self.assertListEqual(
            grid_point_recorder.grid_points,
            # parallel_subgrid_size = 4
            # num_parallel_points_per_core = (4 + 4 - 1) // 4 = 1
            # num_iterations_per_core = 1 * (16 // 4) = 4
            [
                ProcessedGridPoint((2, 0), 0),
                ProcessedGridPoint((2, 1), 0),
                ProcessedGridPoint((2, 2), 0),
                ProcessedGridPoint((2, 3), 0),
                ProcessedGridPoint((3, 0), 1),
                ProcessedGridPoint((3, 1), 1),
                ProcessedGridPoint((3, 2), 1),
                ProcessedGridPoint((3, 3), 1),
                ProcessedGridPoint((0, 0), 2),
                ProcessedGridPoint((0, 1), 2),
                ProcessedGridPoint((0, 2), 2),
                ProcessedGridPoint((0, 3), 2),
                ProcessedGridPoint((1, 0), 3),
                ProcessedGridPoint((1, 1), 3),
                ProcessedGridPoint((1, 2), 3),
                ProcessedGridPoint((1, 3), 3),
            ],
        )

    with self.subTest('num_cores_per_device=5'):
      with GridPointRecorderContext() as grid_point_recorder:
        result = jax.jit(kernel_call, static_argnums=(1, 2))(
            jnp.zeros((1,), jnp.float32), 5, grid_point_recorder.get_recorder()
        )
        np.testing.assert_allclose(
            result[::8, ::128],
            [
                [0.0, 1.0, 2.0, 3.0],
                [0.0, 1.0, 2.0, 3.0],
                [0.0, 1.0, 2.0, 3.0],
                [0.0, 1.0, 2.0, 3.0],
            ],
        )
        self.assertListEqual(
            grid_point_recorder.grid_points,
            # parallel_subgrid_size = 4
            # num_parallel_points_per_core = (4 + 5 - 1) // 5 = 1
            # num_iterations_per_core = 1 * (16 // 4) = 4
            [
                ProcessedGridPoint((2, 0), 0),
                ProcessedGridPoint((2, 1), 0),
                ProcessedGridPoint((2, 2), 0),
                ProcessedGridPoint((2, 3), 0),
                ProcessedGridPoint((3, 0), 1),
                ProcessedGridPoint((3, 1), 1),
                ProcessedGridPoint((3, 2), 1),
                ProcessedGridPoint((3, 3), 1),
                ProcessedGridPoint((0, 0), 2),
                ProcessedGridPoint((0, 1), 2),
                ProcessedGridPoint((0, 2), 2),
                ProcessedGridPoint((0, 3), 2),
                ProcessedGridPoint((1, 0), 3),
                ProcessedGridPoint((1, 1), 3),
                ProcessedGridPoint((1, 2), 3),
                ProcessedGridPoint((1, 3), 3),
            ],
        )

    with self.subTest('num_cores_per_device=6'):
      with GridPointRecorderContext() as grid_point_recorder:
        result = jax.jit(kernel_call, static_argnums=(1, 2))(
            jnp.zeros((1,), jnp.float32), 6, grid_point_recorder.get_recorder()
        )
        np.testing.assert_allclose(
            result[::8, ::128],
            [
                [0.0, 1.0, 2.0, 3.0],
                [0.0, 1.0, 2.0, 3.0],
                [0.0, 1.0, 2.0, 3.0],
                [0.0, 1.0, 2.0, 3.0],
            ],
        )
        self.assertListEqual(
            grid_point_recorder.grid_points,
            # parallel_subgrid_size = 4
            # num_parallel_points_per_core = (4 + 6 - 1) // 6 = 1
            # num_iterations_per_core = 1 * (16 // 4) = 4
            [
                ProcessedGridPoint((2, 0), 0),
                ProcessedGridPoint((2, 1), 0),
                ProcessedGridPoint((2, 2), 0),
                ProcessedGridPoint((2, 3), 0),
                ProcessedGridPoint((3, 0), 1),
                ProcessedGridPoint((3, 1), 1),
                ProcessedGridPoint((3, 2), 1),
                ProcessedGridPoint((3, 3), 1),
                ProcessedGridPoint((0, 0), 2),
                ProcessedGridPoint((0, 1), 2),
                ProcessedGridPoint((0, 2), 2),
                ProcessedGridPoint((0, 3), 2),
                ProcessedGridPoint((1, 0), 3),
                ProcessedGridPoint((1, 1), 3),
                ProcessedGridPoint((1, 2), 3),
                ProcessedGridPoint((1, 3), 3),
            ],
        )

  @parameterized.parameters(pltpu.HBM, pl.ANY)
  def test_referencing_hbm_raises(self, disallowed_memory_space):
    def jax_load_and_store(in_ref, o_ref):
      o_ref[...] = in_ref[...]

    def pallas_load_and_store(in_ref, o_ref):
      t = pltpu.load(in_ref)
      pltpu.store(o_ref, t)

    def kernel_call(kernel, x, *, in_memory_space, out_memory_space):
      return pl.pallas_call(
          kernel,
          out_shape=jax.ShapeDtypeStruct.like(x),
          grid=(1,),
          in_specs=[pl.BlockSpec(memory_space=in_memory_space)],
          out_specs=pl.BlockSpec(memory_space=out_memory_space),
          interpret=pltpu.InterpretParams(),
      )(x)

    with self.assertRaisesRegex(
        ValueError,
        r'get_p: Buffers with a memory space of HBM or ANY cannot be'
        r' referenced directly. Instead, use `pltpu.sync_copy` or'
        r' `pltpu.async_copy`.',
    ):
      kernel_call(
          jax_load_and_store,
          jnp.zeros((8, 128), jnp.float32),
          in_memory_space=disallowed_memory_space,
          out_memory_space=pltpu.VMEM,
      )
    pltpu.reset_tpu_interpret_mode_state()

    with self.assertRaisesRegex(
        ValueError,
        r'load_p: Buffers with a memory space of HBM or ANY cannot be'
        r' referenced directly. Instead, use `pltpu.sync_copy` or'
        r' `pltpu.async_copy`.',
    ):
      kernel_call(
          pallas_load_and_store,
          jnp.zeros((8, 128), jnp.float32),
          in_memory_space=disallowed_memory_space,
          out_memory_space=pltpu.VMEM,
      )
    pltpu.reset_tpu_interpret_mode_state()

    with self.assertRaisesRegex(
        ValueError,
        r'swap_p: Buffers with a memory space of HBM or ANY cannot be'
        r' referenced directly. Instead, use `pltpu.sync_copy` or'
        r' `pltpu.async_copy`.',
    ):
      kernel_call(
          jax_load_and_store,
          jnp.zeros((8, 128), jnp.float32),
          in_memory_space=pltpu.VMEM,
          out_memory_space=disallowed_memory_space,
      )
    pltpu.reset_tpu_interpret_mode_state()

    with self.assertRaisesRegex(
        ValueError,
        r'swap_p: Buffers with a memory space of HBM or ANY cannot be'
        r' referenced directly. Instead, use `pltpu.sync_copy` or'
        r' `pltpu.async_copy`.',
    ):
      kernel_call(
          pallas_load_and_store,
          jnp.zeros((8, 128), jnp.float32),
          in_memory_space=pltpu.VMEM,
          out_memory_space=disallowed_memory_space,
      )
    pltpu.reset_tpu_interpret_mode_state()

  @parameterized.parameters(
      pl.BlockSpec(memory_space=None),
      pl.no_block_spec,
  )
  def test_run_scoped_with_memory_space_is_none(self, out_block_spec):
    shape = (8, 128)
    dtype = jnp.float32

    def _kernel(o_ref):
      def body(vmem_ref):
        pltpu.sync_copy(vmem_ref, o_ref)

      pl.run_scoped(
          body,
          pltpu.VMEM(shape, dtype),
      )

    y = pl.pallas_call(
        _kernel,
        out_shape=jax.ShapeDtypeStruct(shape, dtype),
        # `None` is interpreted to mean VMEM.
        out_specs=pl.BlockSpec(memory_space=None),
        grid=(1,),
        interpret=pltpu.InterpretParams(
            uninitialized_memory='zero',
        ),
    )()
    # The output buffer is expected to be all zeros since it holds the values of
    # the zero-initialized VMEM buffer that was allocated in `run_scoped`.
    np.testing.assert_array_equal(y, jnp.zeros(shape, dtype=dtype))

  @parameterized.parameters(pltpu.HBM, pl.ANY)
  def test_store_to_half_of_hbm_output_buffer(self, hbm_memory_space):
    x = jnp.arange(16, dtype=jnp.int32)

    def _kernel(x_ref, o_ref):
      pltpu.sync_copy(x_ref.at[:8], o_ref.at[8:])

    def kernel_call(x):
      return pl.pallas_call(
          _kernel,
          out_shape=jax.ShapeDtypeStruct.like(x),
          grid=(1,),
          out_specs=pl.BlockSpec(memory_space=hbm_memory_space),
          in_specs=[pl.BlockSpec(memory_space=hbm_memory_space)],
          input_output_aliases={0: 0},
          interpret=pltpu.InterpretParams(uninitialized_memory='zero'),
      )(x)

    y = kernel_call(x)
    # This test used to fail for `hbm_memory_space=pltpu.HBM` since the
    # interpreter erroneously allocated a fresh buffer for the output, which was
    # zero-initialized (because of the `uninitialized_memory='zero'` argument
    # that is passed to the interpreter), thus effectively ignoring the
    # `input_output_aliases={0: 0}` argument.
    np.testing.assert_array_equal(y[:8], x[:8])
    np.testing.assert_array_equal(y[8:], x[:8])

  def test_pallas_call_compiles_with_has_side_effects_true(self):
    def kernel(x, y):
      y[:] = x[:] + 1.0

    @jax.jit
    def f(x):
      return pl.pallas_call(
        kernel,
        in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
        out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
        interpret=pltpu.InterpretParams(),
        compiler_params=pltpu.CompilerParams(has_side_effects=True),
      )(x)

    x = jnp.zeros((8, 128), dtype=jnp.float32)
    y = f(x)
    self.assertArraysEqual(y, x + 1.0)

  # TODO(nrink): This test is a bit different in style from the others in this
  # file. (Other tests always exercise a Pallas kernel, this test here is a unit
  # test of a utility function.) Consider moving this test to a separate (new)
  # file, e.g. `third_party/py/jax/tests/pallas/tpu_interpret_utils_test.py`.
  @parameterized.named_parameters(
      ('in_bounds_int', (5,), (10,), False),
      ('out_of_bounds_int', (10,), (10,), True),
      ('negative_int', (-1,), (10,), True),
      ('in_bounds_slice_no_step', (slice(0, 10),), (10,), False),
      ('out_of_bounds_slice_no_step', (slice(0, 11),), (10,), True),
      ('in_bounds_slice_with_step', (slice(0, 10, 2),), (10,), False),
      ('out_of_bounds_slice_with_step', (slice(0, 11, 2),), (10,), True),
      ('strided_single_element_in_bounds', (slice(0, 10, 100),), (5,), False),
      ('strided_single_element_out_of_bounds', (slice(5, 10, 100),), (5,), True),
      ('zero_length_slice_in_bounds', (slice(5, 5, 1),), (10,), False),
      ('zero_length_slice_out_of_bounds', (slice(15, 15, 1),), (10,), False),
  )
  def test_is_range_out_of_bounds_for_shape(self, rnge, shape, expected):
    self.assertEqual(
        interpret_utils.is_range_out_of_bounds_for_shape(rnge, shape), expected
    )

  def test_clip_range_to_shape_negative_int(self):
    self.assertIsNone(interpret_utils.clip_range_to_shape((-1,), (10,)))

  def test_clip_range_to_shape_empty_slice(self):
    self.assertEqual(
        interpret_utils.clip_range_to_shape(
            (slice(0, 0, 1), slice(0, 128, 1)), (0, 128)
        ),
        (slice(0, 0, 1), slice(0, 128, 1)),
    )
    self.assertEqual(
        interpret_utils.clip_range_to_shape((slice(8, 8, 1),), (8,)),
        (slice(0, 0, 1),),
    )

  @parameterized.named_parameters(
      ('disjoint_adjacent', slice(0, 2), slice(2, 8), False),
      ('overlapping', slice(0, 3), slice(2, 8), True),
      ('contained', slice(3, 4), slice(2, 8), True),
      ('zero_length_at_start_of_other', slice(2, 2), slice(2, 8), False),
      ('zero_length_inside_other', slice(5, 5), slice(0, 8), False),
      ('other_zero_length', slice(0, 8), slice(5, 5), False),
      ('both_zero_length', slice(3, 3), slice(3, 3), False),
      ('int_inside_slice', 4, slice(2, 8), True),
      ('int_outside_slice', 1, slice(2, 8), False),
      ('int_vs_zero_length', 2, slice(2, 2), False),
      ('full_slice_both', slice(None), slice(None), True),
      ('full_slice_vs_nonempty', slice(None), slice(2, 8), True),
      ('full_slice_vs_zero_length', slice(None), slice(2, 2), False),
      ('full_slice_vs_int', slice(None), 4, True),
  )
  def test_slices_overlap(self, s1, s2, expected):
    self.assertEqual(race_detection_state._slices_overlap(s1, s2), expected)
    self.assertEqual(race_detection_state._slices_overlap(s2, s1), expected)

  def test_ranges_overlap_ignores_zero_length_dma_rows(self):
    # Two DMAs into consecutive rows of one buffer, where the first copies zero
    # rows (a source that sent 0 tokens): these must not be reported as racing.
    empty_write = (2, slice(2, 2, 1), slice(0, 8, 1), slice(0, 384, 1))
    next_write = (2, slice(2, 8, 1), slice(0, 8, 1), slice(0, 384, 1))
    self.assertFalse(
        race_detection_state._ranges_overlap(empty_write, next_write)
    )
    self.assertTrue(
        race_detection_state._ranges_overlap(
            (2, slice(1, 3, 1), slice(0, 8, 1), slice(0, 384, 1)), next_write
        )
    )

  @parameterized.parameters('eager', 'on_wait')
  def test_zero_byte_dma_does_not_leak_task_on_reused_semaphore(
      self, dma_execution_mode
  ):
    # Reproduces a bug where an un-cleared 0-byte DMA task on `sem` referencing
    # a deallocated `run_scoped` buffer gets popped (LIFO) when `real_copy`
    # later waits on `sem`. Also covers boundary empty slices (start == dim)
    # and starting a 0-byte DMA without waiting.
    def kernel(x_ref, o_ref, sem):
      real_copy = pltpu.make_async_copy(x_ref, o_ref, sem)
      real_copy.start()

      def scoped_fn(tmp_ref):
        zero_copy = pltpu.make_async_copy(
            x_ref.at[pl.ds(jnp.int32(8), jnp.int32(0))],
            tmp_ref.at[pl.ds(jnp.int32(8), jnp.int32(0))],
            sem,
        )
        zero_copy.start()
        zero_copy.wait()
        pltpu.make_async_copy(
            x_ref.at[pl.ds(jnp.int32(0), jnp.int32(0))],
            tmp_ref.at[pl.ds(jnp.int32(0), jnp.int32(0))],
            sem,
        ).start()

      pl.run_scoped(scoped_fn, pltpu.VMEM((8, 128), jnp.float32))
      real_copy.wait()

    x = jnp.arange(8 * 128, dtype=jnp.float32).reshape(8, 128)
    y = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
        in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
        scratch_shapes=[pltpu.SemaphoreType.DMA],
        interpret=pltpu.InterpretParams(
            dma_execution_mode=dma_execution_mode, detect_races=True
        ),
    )(x)
    np.testing.assert_array_equal(y, x)

  @parameterized.parameters('logical', 'padded')
  def test_zero_element_base_buffer_dma(self, buffer_bounds):
    def kernel(x_ref, o_ref, sem):
      pltpu.sync_copy(x_ref, o_ref)
      copy = pltpu.make_async_copy(x_ref, o_ref, sem)
      copy.start()
      copy.wait()

    @jax.jit
    def f(x):
      return pl.pallas_call(
          kernel,
          out_shape=jax.ShapeDtypeStruct((0, 128), jnp.float32),
          in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
          out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
          scratch_shapes=[pltpu.SemaphoreType.DMA],
          interpret=pltpu.InterpretParams(
              detect_races=True, buffer_bounds=buffer_bounds
          ),
      )(x)

    x = jnp.zeros((0, 128), dtype=jnp.float32)
    if buffer_bounds == 'padded':
      abstract_mesh = jax.sharding.AbstractMesh(
          (), (), abstract_device=jax.sharding.AbstractDevice('TPU v6e', 1, 'tpu')
      )
      with jax.sharding.use_abstract_mesh(abstract_mesh):
        compiled = f.lower(x).compile()
      y = compiled(x)
    else:
      y = f(x)
    self.assertEqual(y.shape, (0, 128))

  def test_zero_element_base_buffer_oob_dynamic_index_raises(self):
    def kernel(x_ref, o_ref, sem):
      copy = pltpu.make_async_copy(x_ref.at[jnp.int32(0)], o_ref, sem)
      copy.start()
      copy.wait()

    x = jnp.zeros((0, 128), dtype=jnp.float32)
    with self.assertRaisesRegex(Exception, 'Out-of-bounds read'):
      pl.pallas_call(
          kernel,
          out_shape=jax.ShapeDtypeStruct((128,), jnp.float32),
          in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
          out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
          scratch_shapes=[pltpu.SemaphoreType.DMA],
          interpret=pltpu.InterpretParams(detect_races=True),
      )(x).block_until_ready()
    pltpu.reset_tpu_interpret_mode_state()

  @parameterized.parameters(
      ('src_empty', (0, 128), (2, 128), True, 'must match'),
      ('dst_empty', (2, 128), (0, 128), True, 'must match'),
      ('negative_size', (-2, 128), (-2, 128), True, 'negative dimensions'),
      ('negative_vs_empty', (-2, 128), (0, 128), True, 'negative dimensions'),
      ('two_neg_start', (-2, -4), (-2, -4), True, 'negative dimensions'),
      ('two_neg_wait', (-2, -4), (-2, -4), False, 'negative dimensions'),
  )
  def test_zero_byte_dma_invalid_shape_raises(
      self, _, src_shape, dst_shape, call_start, expected_regex
  ):
    def kernel(x_ref, o_ref, sem):
      copy = pltpu.make_async_copy(
          x_ref.at[
              pl.ds(jnp.int32(2), jnp.int32(src_shape[0])),
              pl.ds(jnp.int32(0), jnp.int32(src_shape[1])),
          ],
          o_ref.at[
              pl.ds(jnp.int32(2), jnp.int32(dst_shape[0])),
              pl.ds(jnp.int32(0), jnp.int32(dst_shape[1])),
          ],
          sem,
      )
      if call_start:
        copy.start()
      copy.wait()

    x = jnp.arange(8 * 128, dtype=jnp.float32).reshape(8, 128)
    with self.assertRaisesRegex(Exception, expected_regex):
      pl.pallas_call(
          kernel,
          out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
          in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
          out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
          scratch_shapes=[pltpu.SemaphoreType.DMA],
          interpret=pltpu.InterpretParams(detect_races=True),
      )(x).block_until_ready()
    pltpu.reset_tpu_interpret_mode_state()

  @parameterized.named_parameters(
      ('interpret_params', pltpu.InterpretParams()),
      ('interpret_true', True),
  )
  def test_emit_pipeline_in_kernel(self, interpret):
    abstract_mesh = jax.sharding.AbstractMesh(
        (), (),
        abstract_device=jax.sharding.AbstractDevice('TPU v6e', 1, 'tpu'),
    )
    with config.use_emit_pipeline_primitive(True):
      with jax.sharding.use_abstract_mesh(abstract_mesh):
        def pipeline_body(step, x_ref, o_ref):
          del step  # Unused.
          o_ref[...] = x_ref[...] + 1.0

        @pl.kernel(
            out_type=jax.ShapeDtypeStruct((4 * 8, 128), jnp.float32),
            mesh=pltpu.TensorCoreMesh(axis_name='core', num_cores=1),
            interpret=interpret,
        )
        def kernel(x_hbm_ref, o_hbm_ref):
          pltpu.emit_pipeline(
              pipeline_body,
              grid=(4,),
              in_specs=pl.BlockSpec((8, 128), lambda i: (i, 0)),
              out_specs=pl.BlockSpec((8, 128), lambda i: (i, 0)),
              _explicit_indices=True,
          )(x_hbm_ref, o_hbm_ref)

        x = jnp.arange(4 * 8 * 128, dtype=jnp.float32).reshape(4 * 8, 128)
        out = kernel(x)
        np.testing.assert_array_equal(out, x + 1)

  @parameterized.named_parameters(
      ('interpret_params', pltpu.InterpretParams()),
      ('interpret_true', True),
  )
  def test_emit_pipeline_in_kernel_with_program_id(self, interpret):
    abstract_mesh = jax.sharding.AbstractMesh(
        (), (),
        abstract_device=jax.sharding.AbstractDevice('TPU v6e', 1, 'tpu'),
    )
    with config.use_emit_pipeline_primitive(True):
      with jax.sharding.use_abstract_mesh(abstract_mesh):
        def pipeline_body(step, x_ref, o_ref):
          i = step.index[0]
          o_ref[...] = x_ref[...] + i

        @pl.kernel(
            out_type=jax.ShapeDtypeStruct((4 * 8, 128), jnp.int32),
            mesh=pltpu.TensorCoreMesh(axis_name='core', num_cores=1),
            interpret=interpret,
        )
        def kernel(x_hbm_ref, o_hbm_ref):
          pltpu.emit_pipeline(
              pipeline_body,
              grid=(4,),
              in_specs=pl.BlockSpec((8, 128), lambda i: (i, 0)),
              out_specs=pl.BlockSpec((8, 128), lambda i: (i, 0)),
              _explicit_indices=True,
          )(x_hbm_ref, o_hbm_ref)

        x = jnp.zeros((4 * 8, 128), dtype=jnp.int32)
        out = kernel(x)
        expected = np.zeros((4 * 8, 128), dtype=np.int32)
        for i in range(4):
          expected[i * 8 : (i + 1) * 8, :] = i
        np.testing.assert_array_equal(out, expected)

  @parameterized.named_parameters(
      ('interpret_params', pltpu.InterpretParams()),
      ('interpret_true', True),
  )
  def test_vmap_emit_pipeline(self, interpret):
    abstract_mesh = jax.sharding.AbstractMesh(
        (), (),
        abstract_device=jax.sharding.AbstractDevice('TPU v6e', 1, 'tpu'),
    )
    with config.use_emit_pipeline_primitive(True):
      with jax.sharding.use_abstract_mesh(abstract_mesh):
        def pipeline_body(step, x_ref, o_ref):
          del step  # Unused.
          o_ref[...] = x_ref[...] + 1.0

        @pl.kernel(
            out_type=jax.ShapeDtypeStruct((4 * 8, 128), jnp.float32),
            mesh=pltpu.TensorCoreMesh(axis_name='core', num_cores=1),
            interpret=interpret,
        )
        def kernel(x_hbm_ref, o_hbm_ref):
          pltpu.emit_pipeline(
              pipeline_body,
              grid=(4,),
              in_specs=pl.BlockSpec((8, 128), lambda i: (i, 0)),
              out_specs=pl.BlockSpec((8, 128), lambda i: (i, 0)),
              _explicit_indices=True,
          )(x_hbm_ref, o_hbm_ref)

        x = jnp.arange(1 * 4 * 8 * 128, dtype=jnp.float32).reshape(1, 4 * 8, 128)
        out = jax.vmap(kernel)(x)
        np.testing.assert_array_equal(out, x + 1)

  @parameterized.product(
      use_primitive=[False, True],
      no_pipelining=[False, True],
  )
  def test_emit_pipeline_multicore_no_pipelining(
      self, use_primitive, no_pipelining
  ):
    abstract_mesh = jax.sharding.AbstractMesh(
        (), (),
        abstract_device=jax.sharding.AbstractDevice('TPU v6e', 1, 'tpu'),
    )
    with config.use_emit_pipeline_primitive(use_primitive):
      with jax.sharding.use_abstract_mesh(abstract_mesh):
        def pipeline_body(step, x_ref, o_ref):
          del step  # Unused.
          o_ref[...] = x_ref[...] + 1.0

        @pl.kernel(
            out_type=jax.ShapeDtypeStruct((4 * 8, 128), jnp.float32),
            mesh=pltpu.TensorCoreMesh(axis_name='core', num_cores=2),
            interpret=pltpu.InterpretParams(),
        )
        def kernel(x_hbm_ref, o_hbm_ref):
          pltpu.emit_pipeline(
              pipeline_body,
              grid=(4,),
              in_specs=pl.BlockSpec((8, 128), lambda i: (i, 0)),
              out_specs=pl.BlockSpec((8, 128), lambda i: (i, 0)),
              core_axis_name='core',
              dimension_semantics=(pltpu.PARALLEL,),
              no_pipelining=no_pipelining,
              _explicit_indices=True,
          )(x_hbm_ref, o_hbm_ref)

        x = jnp.arange(4 * 8 * 128, dtype=jnp.float32).reshape(4 * 8, 128)
        out = kernel(x)
        np.testing.assert_array_equal(out, x + 1)

  @parameterized.product(
      use_prim=[False, True],
      mode=['interpret_true', 'interpret_params', 'tpu_lowering'],
  )
  def test_emit_pipeline_explicit_indices_captured_ref_and_outer_program_id(
      self, use_prim, mode
  ):
    abstract_mesh = jax.sharding.AbstractMesh(
        (),
        (),
        abstract_device=jax.sharding.AbstractDevice('TPU v6e', 1, 'tpu'),
    )

    def kernel(x_hbm, o_hbm, scratch_vmem):
      c = pl.program_id(0)
      scratch_vmem[...] = jnp.zeros_like(scratch_vmem)

      def body(step: pltpu.PipelineStep, x_ref, o_ref):
        # TODO(rdyro): hlo_interpreter (interpret=True) lowers run_scoped_p
        # outside grid_env, so outer pl.program_id inside run_scoped is tested
        # under InterpretParams and TPU lowering, while interpret_true exercises
        # pipeline_body_discharge_rule's consts_should write-back on
        # scratch_vmem.
        outer_pid = (
            jnp.float32(0.0)
            if mode == 'interpret_true'
            else pl.program_id(0).astype(jnp.float32)
        )
        scratch_vmem[...] = scratch_vmem[...] + x_ref[...]
        o_ref[...] = (
            scratch_vmem[...]
            + step.index[0].astype(jnp.float32)
            + outer_pid * 100.0
        )

      pltpu.emit_pipeline(
          body,
          grid=(2,),
          in_specs=(pl.BlockSpec((8, 128), lambda i: (i, 0)),),
          out_specs=(pl.BlockSpec((8, 128), lambda i: (i, 0)),),
          _explicit_indices=True,
      )(x_hbm.at[c], o_hbm.at[c])

    x = jnp.ones((2, 16, 128), dtype=jnp.float32)
    interpret = (
        True
        if mode == 'interpret_true'
        else (pltpu.InterpretParams() if mode == 'interpret_params' else False)
    )
    with (
        config.use_emit_pipeline_primitive(use_prim),
        jax.sharding.use_abstract_mesh(abstract_mesh),
    ):
      fn = pl.pallas_call(
          kernel,
          grid=(2,),
          in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
          out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
          out_shape=jax.ShapeDtypeStruct((2, 16, 128), jnp.float32),
          scratch_shapes=[pltpu.VMEM((8, 128), jnp.float32)],
          interpret=interpret,
      )
      if mode == 'tpu_lowering':
        jax.jit(fn).trace(x).lower(lowering_platforms=('tpu',)).compiler_ir()
      else:
        out = fn(x)
        np.testing.assert_allclose(out[0, :8], 1.0)
        np.testing.assert_allclose(out[0, 8:], 3.0)
        if mode != 'interpret_true':
          np.testing.assert_allclose(out[1, :8], 101.0)
          np.testing.assert_allclose(out[1, 8:], 103.0)

  @parameterized.product(
      use_prim=[False, True],
      mode=['interpret_true', 'interpret_params', 'tpu_lowering'],
  )
  @jtu.ignore_warning(category=DeprecationWarning)
  def test_emit_pipeline_dynamic_and_megacore_num_programs(
      self, use_prim, mode
  ):
    if deprecations.is_accelerated('jax-pallas-tpu-emit-pipeline-indices'):
      self.skipTest('Implicit pipeline indices are disallowed.')
    abstract_mesh = jax.sharding.AbstractMesh(
        (),
        (),
        abstract_device=jax.sharding.AbstractDevice('TPU v6e', 1, 'tpu'),
    )
    interpret = (
        True
        if mode == 'interpret_true'
        else (pltpu.InterpretParams() if mode == 'interpret_params' else False)
    )
    with (
        config.use_emit_pipeline_primitive(use_prim),
        jax.sharding.use_abstract_mesh(abstract_mesh),
    ):
      # 1. Dynamic grid num_programs in body
      def dyn_kernel(n_ref, x_hbm, o_hbm):
        def body(x_ref, o_ref):
          nprogs = jnp.asarray(pl.num_programs(0), jnp.float32)
          o_ref[...] = x_ref[...] + nprogs

        pltpu.emit_pipeline(
            body,
            grid=(n_ref[0],),
            in_specs=(pl.BlockSpec((8, 128), lambda i: (i, 0)),),
            out_specs=(pl.BlockSpec((8, 128), lambda i: (i, 0)),),
            _explicit_indices=False,
        )(x_hbm, o_hbm)

      n = jnp.array([2], dtype=jnp.int32)
      x = jnp.ones((16, 128), dtype=jnp.float32)
      dyn_fn = pl.pallas_call(
          dyn_kernel,
          in_specs=[
              pl.BlockSpec(memory_space=pltpu.SMEM),
              pl.BlockSpec(memory_space=pltpu.HBM),
          ],
          out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
          out_shape=jax.ShapeDtypeStruct((16, 128), jnp.float32),
          interpret=interpret,
      )
      if mode == 'tpu_lowering':
        jax.jit(dyn_fn).trace(n, x).lower(
            lowering_platforms=('tpu',)
        ).compiler_ir()
      else:
        np.testing.assert_allclose(dyn_fn(n, x), x + 2.0)

      # 2. Megacore partitioned num_programs in body
      if mode != 'interpret_true':
        mesh = pltpu.TensorCoreMesh(axis_name='core', num_cores=2)

        @pl.kernel(
            out_type=jax.ShapeDtypeStruct((32, 128), jnp.float32),
            mesh=mesh,
            interpret=interpret,
        )
        def mega_kernel(x_hbm, o_hbm):
          def body(x_ref, o_ref):
            nprogs = jnp.asarray(pl.num_programs(0), jnp.float32)
            o_ref[...] = x_ref[...] + nprogs

          pltpu.emit_pipeline(
              body,
              grid=(4,),
              in_specs=(pl.BlockSpec((8, 128), lambda i: (i, 0)),),
              out_specs=(pl.BlockSpec((8, 128), lambda i: (i, 0)),),
              core_axis_name='core',
              dimension_semantics=(pltpu.PARALLEL,),
              _explicit_indices=False,
          )(x_hbm, o_hbm)

        x_mega = jnp.ones((32, 128), dtype=jnp.float32)
        if mode == 'tpu_lowering':
          jax.jit(mega_kernel).trace(x_mega).lower(
              lowering_platforms=('tpu',)
          ).compiler_ir()
        else:
          np.testing.assert_allclose(mega_kernel(x_mega), x_mega + 2.0)

      # 3. Megacore vmap over emit_pipeline: late partitioning partitions the
      # vmap PARALLEL batch axis (size 2 across 2 cores) rather than the inner
      # grid axis (size 3).
      if use_prim and mode != 'interpret_true':
        mesh = pltpu.TensorCoreMesh(axis_name='core', num_cores=2)

        @pl.kernel(
            out_type=jax.ShapeDtypeStruct((2, 24, 128), jnp.float32),
            mesh=mesh,
            interpret=interpret,
        )
        def vmap_mega_kernel(x_hbm, o_hbm):
          core_id = jnp.asarray(jax.lax.axis_index('core'), jnp.float32)

          def body(x_ref, o_ref):
            nprogs = jnp.asarray(pl.num_programs(0), jnp.float32)
            o_ref[...] = x_ref[...] + nprogs + 100.0 * core_id

          jax.vmap(
              pltpu.emit_pipeline(
                  body,
                  grid=(3,),
                  in_specs=(
                      pl.BlockSpec(
                          (8, 128), lambda i: (pl.num_programs(0) - 1 - i, 0)
                      ),
                  ),
                  out_specs=(
                      pl.BlockSpec(
                          (8, 128), lambda i: (pl.num_programs(0) - 1 - i, 0)
                      ),
                  ),
                  core_axis_name='core',
                  dimension_semantics=(pltpu.PARALLEL,),
                  _explicit_indices=False,
              )
          )(x_hbm, o_hbm)

        x_vmap = jnp.arange(2 * 24 * 128, dtype=jnp.float32).reshape(
            (2, 24, 128)
        )
        if mode == 'tpu_lowering':
          jax.jit(vmap_mega_kernel).trace(x_vmap).lower(
              lowering_platforms=('tpu',)
          ).compiler_ir()
        else:
          expected_vmap = (
              x_vmap
              + 3.0
              + 100.0 * jnp.arange(2, dtype=jnp.float32)[:, None, None]
          )
          np.testing.assert_allclose(vmap_mega_kernel(x_vmap), expected_vmap)

      # 4. Calling pl.program_id() inside an emit_pipeline BlockSpec index_map
      # raises a clear ValueError on the primitive path.
      if use_prim:

        def bad_kernel(x_hbm, o_hbm):
          pltpu.emit_pipeline(
              lambda x_ref, o_ref: None,
              grid=(2,),
              in_specs=(
                  pl.BlockSpec((8, 128), lambda i: (pl.program_id(0), 0)),
              ),
              out_specs=(pl.BlockSpec((8, 128), lambda i: (i, 0)),),
              _explicit_indices=False,
          )(x_hbm, o_hbm)

        with self.assertRaisesRegex(
            ValueError,
            r'pl\.program_id\(\) is not supported inside emit_pipeline'
            r' BlockSpec index_map',
        ):
          pl.pallas_call(
              bad_kernel,
              in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
              out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
              out_shape=jax.ShapeDtypeStruct((16, 128), jnp.float32),
              interpret=interpret,
          )(x)

  @parameterized.named_parameters(
      ('interpret_params', pltpu.InterpretParams()),
      ('interpret_true', True),
  )
  def test_emit_pipeline_index_map_concrete_consts(self, interpret):
    # BufferedRef.get_dma_slice calls tpu_info.infer_tiling, which requires a
    # TPU AbstractDevice when running on a CPU test backend.
    abstract_mesh = jax.sharding.AbstractMesh(
        (), (), abstract_device=jax.sharding.AbstractDevice('TPU v6e', 1, 'tpu')
    )
    mesh = pltpu.TensorCoreMesh(axis_name='core', num_cores=1)
    x = jnp.arange(16 * 128, dtype=jnp.float32).reshape(16, 128)

    def run_kernel(lut):
      @pl.kernel(
          out_type=jax.ShapeDtypeStruct((16, 128), jnp.float32),
          mesh=mesh,
          interpret=interpret,
      )
      def kernel(x_hbm, o_hbm):
        pltpu.emit_pipeline(
            lambda _, a, b: b.__setitem__(..., a[...]),
            grid=(2,),
            in_specs=pl.BlockSpec((8, 128), lambda i: (lut[i], 0)),
            out_specs=pl.BlockSpec((8, 128), lambda i: (i, 0)),
            _explicit_indices=True,
        )(x_hbm, o_hbm)

      return kernel(x)

    with (
        config.use_emit_pipeline_primitive(True),
        jax.sharding.use_abstract_mesh(abstract_mesh),
    ):
      lut = jnp.array([1, 0], dtype=jnp.int32)
      if interpret is True:
        out = run_kernel(jax.new_ref(lut))
        np.testing.assert_array_equal(out[:8], x[8:])
        np.testing.assert_array_equal(out[8:], x[:8])

      with self.assertRaisesRegex(
          ValueError, 'captures non-scalar array constants'
      ):
        run_kernel(lut)

  def test_tagged_barrier_semaphore_validation_errors(self):
    def _run(kernel, compiler_params=None):
      return pl.pallas_call(
          kernel,
          out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
          compiler_params=compiler_params,
          interpret=pltpu.InterpretParams(),
      )()

    def multi_tag_kernel(o_ref):
      bar_a = pltpu.get_barrier_semaphore('tag_a')
      bar_b = pltpu.get_barrier_semaphore('tag_b')
      pl.semaphore_signal(bar_a, 1)
      pl.semaphore_wait(bar_a, 1)
      pl.semaphore_signal(bar_b, 1)
      pl.semaphore_wait(bar_b, 1)
      o_ref[...] = jnp.zeros_like(o_ref)

    with self.assertRaisesRegex(ValueError, 'multiple distinct'):
      _run(multi_tag_kernel)

    def tagged_kernel(o_ref):
      bar = pltpu.get_barrier_semaphore('tag_a')
      pl.semaphore_signal(bar, 1)
      pl.semaphore_wait(bar, 1)
      o_ref[...] = jnp.zeros_like(o_ref)

    with self.assertRaisesRegex(ValueError, 'Conflicting collective_id'):
      _run(tagged_kernel, compiler_params=pltpu.CompilerParams(collective_id=0))

    with config.jax_pallas_auto_assign_collective_ids('override'):
      out = _run(
          tagged_kernel,
          compiler_params=pltpu.CompilerParams(collective_id=0),
      )
    np.testing.assert_array_equal(out, jnp.zeros((8, 128), jnp.float32))

    def untagged_kernel(o_ref):
      bar = pltpu.get_barrier_semaphore()
      pl.semaphore_signal(bar, 1)
      pl.semaphore_wait(bar, 1)
      o_ref[...] = jnp.zeros_like(o_ref)

    with self.assertRaisesRegex(ValueError, 'collective_id has to be specified'):
      _run(untagged_kernel)

  def test_force_tpu_interpret_mode_delayed_lookup(self):
    def pallas_call_kernel(x_ref, o_ref):
      o_ref[0] = x_ref[0] + 1.0

    # Construct callables outside force_tpu_interpret_mode so we verify the
    # context manager is consulted at trace/call time, not construction time.
    pallas_call_fn = pl.pallas_call(
        pallas_call_kernel,
        out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
    )

    mesh = pltpu.TensorCoreMesh(axis_name='core', num_cores=1)

    @pl.kernel(
        out_type=jax.ShapeDtypeStruct((8, 128), jnp.float32),
        mesh=mesh,
    )
    def decorated_kernel_fn(x_ref, o_ref):
      pltpu.sync_copy(x_ref.at[0:1], o_ref.at[0:1])

    def partial_copy_kernel(x_ref, o_ref):
      pltpu.sync_copy(x_ref.at[0:1], o_ref.at[0:1])

    direct_kernel_fn = pl.kernel(
        partial_copy_kernel,
        out_type=jax.ShapeDtypeStruct((8, 128), jnp.float32),
        mesh=mesh,
    )
    mpmd_fn = mpmd.mpmd_map(
        [(mesh, partial_copy_kernel)],
        out_types=jax.ShapeDtypeStruct((8, 128), jnp.float32),
    )

    x = jnp.ones((8, 128), jnp.float32)

    with pltpu.force_tpu_interpret_mode(
        pltpu.InterpretParams(uninitialized_memory='zero')
    ):
      y_pallas_zero = jax.jit(pallas_call_fn)(x).block_until_ready()
      y_dec_zero = jax.jit(decorated_kernel_fn)(x).block_until_ready()
      y_dir_zero = jax.jit(direct_kernel_fn)(x).block_until_ready()
      y_mpmd_zero = jax.jit(mpmd_fn)(x).block_until_ready()

    np.testing.assert_allclose(y_pallas_zero[0], x[0] + 1.0)
    np.testing.assert_allclose(y_pallas_zero[1:], 0.0)
    for y_zero in (y_dec_zero, y_dir_zero, y_mpmd_zero):
      np.testing.assert_allclose(y_zero[0], x[0])
      np.testing.assert_allclose(y_zero[1:], 0.0)

    with pltpu.force_tpu_interpret_mode(
        pltpu.InterpretParams(uninitialized_memory='nan')
    ):
      y_pallas_nan = jax.jit(pallas_call_fn)(x).block_until_ready()
      y_dec_nan = jax.jit(decorated_kernel_fn)(x).block_until_ready()
      y_dir_nan = jax.jit(direct_kernel_fn)(x).block_until_ready()
      y_mpmd_nan = jax.jit(mpmd_fn)(x).block_until_ready()

    np.testing.assert_allclose(y_pallas_nan[0], x[0] + 1.0)
    self.assertTrue(np.all(np.isnan(y_pallas_nan[1:])))
    for y_nan in (y_dec_nan, y_dir_nan, y_mpmd_nan):
      np.testing.assert_allclose(y_nan[0], x[0])
      self.assertTrue(np.all(np.isnan(y_nan[1:])))
  @parameterized.product(
      use_prim=[False, True],
      mode=['interpret_true', 'interpret_params', 'tpu_lowering'],
  )
  def test_emit_pipeline_multi_ref_operand(self, use_prim, mode):
    # A custom BufferedRef can copy its block from a pytree of refs, here a
    # table and the SMEM ids of the blocks to gather from it.
    @jax.tree_util.register_dataclass
    @dataclasses.dataclass(frozen=True)
    class GatherBufferedRef(pltpu.BufferedRef):

      def copy_in(self, src_ref, grid_indices):
        table_ref, block_ids_ref = src_ref
        slot = self.current_copy_in_slot
        rows = self.window_ref.shape[1]  # (slots, rows, lanes)
        start = block_ids_ref[grid_indices[0]] * rows
        pltpu.make_async_copy(
            table_ref.at[pl.ds(start, rows)],
            self.window_ref.at[slot],
            self.sem_recvs.at[slot],
        ).start()

      def wait_in(self, src_ref, grid_indices):
        del src_ref, grid_indices
        window_ref = self.window_ref.at[self.current_wait_in_slot]
        pltpu.make_async_copy(
            window_ref, window_ref, self.sem_recvs.at[self.current_wait_in_slot]
        ).wait()

    def body(step, x_ref, o_ref):
      del step  # Unused.
      o_ref[...] = x_ref[...] + 1.0

    def kernel(block_ids_ref, table_hbm, o_hbm):
      spec = pl.BlockSpec((8, 128), lambda i: (i, 0))
      allocs = (
          GatherBufferedRef.input(spec, jnp.float32),
          pltpu.BufferedRef.output(spec, jnp.float32),
      )
      pl.run_scoped(
          lambda a: pltpu.emit_pipeline(
              body,
              grid=(4,),
              in_specs=[spec],
              out_specs=[spec],
              _explicit_indices=True,
          )((table_hbm, block_ids_ref), o_hbm, allocations=a),
          allocs,
      )

    abstract_mesh = jax.sharding.AbstractMesh(
        (),
        (),
        abstract_device=jax.sharding.AbstractDevice('TPU v6e', 1, 'tpu'),
    )
    interpret = (
        True
        if mode == 'interpret_true'
        else (pltpu.InterpretParams() if mode == 'interpret_params' else False)
    )
    block_ids = jnp.array([3, 0, 5, 1], dtype=jnp.int32)
    table = jnp.arange(6 * 8 * 128, dtype=jnp.float32).reshape(6 * 8, 128)
    with (
        config.use_emit_pipeline_primitive(use_prim),
        jax.sharding.use_abstract_mesh(abstract_mesh),
    ):
      fn = pl.pallas_call(
          kernel,
          in_specs=[
              pl.BlockSpec(memory_space=pltpu.SMEM),
              pl.BlockSpec(memory_space=pltpu.HBM),
          ],
          out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
          out_shape=jax.ShapeDtypeStruct((4 * 8, 128), jnp.float32),
          interpret=interpret,
      )
      if mode == 'tpu_lowering':
        jax.jit(fn).trace(block_ids, table).lower(
            lowering_platforms=('tpu',)
        ).compiler_ir()
      else:
        expected = table.reshape(6, 8, 128)[block_ids].reshape(4 * 8, 128)
        np.testing.assert_array_equal(fn(block_ids, table), expected + 1.0)

  @parameterized.parameters((None,), (lambda i: (0, 0),))
  def test_emit_pipeline_multi_ref_operand_without_block_shape(self, index_map):
    # Without a block shape, the block is the whole allocated window.
    def kernel(block_ids_ref, table_ref, o_ref):
      in_spec = pl.BlockSpec(index_map=index_map)
      out_spec = pl.BlockSpec((8, 128), lambda i: (i, 0))
      allocs = (
          pltpu.BufferedRef.input(
              in_spec,
              jax_core.ShapedArray((8, 128), jnp.float32),
              is_trivial_windowing=True,
          ),
          pltpu.BufferedRef.output(out_spec, jnp.float32),
      )
      pl.run_scoped(
          lambda a: pltpu.emit_pipeline(
              lambda *_: None,
              grid=(4,),
              in_specs=[in_spec],
              out_specs=[out_spec],
              _explicit_indices=True,
          )((table_ref, block_ids_ref), o_ref, allocations=a),
          allocs,
      )

    with config.use_emit_pipeline_primitive(True):
      jaxpr = jax.make_jaxpr(kernel)(
          pltpu.SMEM((4,), jnp.int32).get_ref_aval(),
          pltpu.HBM((48, 128), jnp.float32).get_ref_aval(),
          pltpu.HBM((32, 128), jnp.float32).get_ref_aval(),
      )
    (run_scoped_eqn,) = jaxpr.eqns
    (eqn,) = [
        e
        for e in run_scoped_eqn.params['jaxpr'].eqns
        if e.primitive.name == 'emit_pipeline'
    ]
    block_mapping = eqn.params['grid_mapping'].block_mappings[0]
    self.assertEqual(block_mapping.block_aval.shape, (8, 128))
    self.assertLen(block_mapping.index_map_jaxpr.jaxpr.outvars, 2)


if __name__ == '__main__':
  absltest.main(testLoader=jtu.JaxTestLoader())
