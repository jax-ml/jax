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
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax._src import config
from jax._src import core as jax_core
from jax._src import effects
from jax._src import state
from jax._src import test_util as jtu
from jax._src.interpreters import partial_eval as pe
from jax._src.pallas import core as pl_core
from jax._src.pallas.mosaic import core as tpu_core
from jax._src.pallas.mosaic import lowering as mosaic_lowering
from jax._src.pallas.mosaic import primitives as mosaic_primitives
from jax._src.pallas.mosaic.interpret import interpret_pallas_call as mosaic_interpret
from jax._src.pallas.mosaic.interpret import utils as interpret_utils
from jax._src.state import discharge as state_discharge
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.pallas import tpu as public_pltpu
import jax.numpy as jnp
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
          interpret=pltpu.InterpretParams(
              allow_hbm_allocation_in_run_scoped=False
          ),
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
      hbm_memory_space=[pltpu.HBM, pl.ANY],
  )
  def test_allocate_shared_buffer_in_kernel(
      self, first_core_to_copy, dma_execution_mode, hbm_memory_space
  ):
    mesh = pltpu.TensorCoreMesh(axis_name='x', num_cores=2)
    second_core_to_copy = 1 if first_core_to_copy == 0 else 0

    @jax.jit
    def f(x):
      # Thanks to the semaphore `sem` below, this test is race-free, and both
      # cores access the shared HBM buffer entirely sequentially. If the
      # runtime management of buffers were not done carefully, two issues
      # could arise, each resulting in an attempt to access unallocated
      # memory:
      #  1. The first core to reach the `copy` function, inside the nested
      #     `run_scoped`, might find that the shared HBM buffer has not been
      #     allocated yet. This could happen if the other core were
      #     repsonsible for allocating the HBM buffer when entering the nested
      #     `run_scoped`; but that other core has not reached the nested
      #     `run_scoped` yet, and hence has not allocated the HBM buffer yet.
      #  2. The second core to reach the `copy` function might find that the
      #     shared HBM buffer has been deallocated already. This could happen
      #     if the other core (i.e. the first one to reach the `copy`
      #     function) were responsible for deallocating the HBM buffer when
      #     exiting the nested `run_scoped`. If that other core has already
      #     run ahead to the end of the nested `run_scoped`, it will have
      #     deallocated the HBM buffer.
      @pl.kernel(
          out_type=x,
          mesh=mesh,
          interpret=pltpu.InterpretParams(
              detect_races=True, allow_hbm_allocation_in_run_scoped=True,
              dma_execution_mode=dma_execution_mode,
          ),
      )
      def kernel(x_ref, y_ref):
        def body(sem):
          @pl.when(jax.lax.axis_index('x') == second_core_to_copy)
          def _():
            pl.semaphore_wait(sem, 1)

          def copy(x_hbm_ref):
            pltpu.sync_copy(x_ref, x_hbm_ref)
            pltpu.sync_copy(x_hbm_ref, y_ref)

          pl.run_scoped(
              copy,
              hbm_memory_space(x_ref.shape, x_ref.dtype),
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
      hbm_memory_space=[pltpu.HBM, pl.ANY],
  )
  def test_allocate_shared_buffer_in_kernel_with_race(
      self, slow_core, dma_execution_mode, hbm_memory_space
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
              allow_hbm_allocation_in_run_scoped=True,
              dma_execution_mode=dma_execution_mode,
              on_race='warn',
          ),
      )
      def kernel(x_ref, y_ref, z_ref, o_ref):
        """Copies `x_ref` to `z_ref` and computes `y_ref @ y_ref^t` into `o_ref`."""
        # The slow core performs an expensive matrix multiplication, and then
        # copies from `x_ref` to `z_ref`, going through an HBM buffer that is
        # shared between the two cores. The other core, aka. the fast core,
        # proceeds directly to copying from `x_ref` to `z_ref`, going through
        # the same shared HBM buffer. If the shared buffer were, incorrectly,
        # deallocated by the fast core (once it is done copying from `x_ref`
        # to `z_ref`) and then reallocated by the slow core (before it starts
        # copying from `x_ref` to `z_ref`), we would not see any attempts of
        # accessing unallocated memory. However, we would also not detect any
        # races since the cores would operate on separate buffers.
        def body(x_hbm_ref, vmem_ref_0, vmem_ref_1):
          @pl.when(jax.lax.axis_index('x') == slow_core)
          def _():
            pltpu.sync_copy(y_ref, vmem_ref_0)
            vmem_ref_1[...] = vmem_ref_0[...] @ jnp.transpose(vmem_ref_0[...])
            pltpu.sync_copy(vmem_ref_1, o_ref)

          pltpu.sync_copy(x_ref, x_hbm_ref)
          pltpu.sync_copy(x_hbm_ref, z_ref)

        pl.run_scoped(
            body,
            hbm_memory_space(x.shape, x.dtype),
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
    # is because of the copying from `x` to the first result of `f` is racy, and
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
            allow_hbm_allocation_in_run_scoped=True,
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


@jtu.thread_unsafe_test_class()
class WaitDmaBatchTest(jtu.JaxTestCase):

  def setUp(self):
    super().setUp()
    if not jtu.test_device_matches(['cpu']):
      self.skipTest('CPU-only test')

  def _lower_to_mosaic_asm(self, fn, *example_args) -> str:
    captured: list[str] = []
    orig_lower = mosaic_lowering.lower_jaxpr_to_pipelined_module

    def _capture(*args, **kwargs):
      mod = orig_lower(*args, **kwargs)
      self.assertTrue(mod.operation.verify())
      captured.append(mod.operation.get_asm())
      return mod

    with (
        jax.enable_x64(False),
        mock.patch.object(
            mosaic_lowering,
            'lower_jaxpr_to_pipelined_module',
            side_effect=_capture,
        ),
    ):
      jax.export.export(jax.jit(fn), platforms=['tpu'])(*example_args)
    self.assertLen(captured, 1)
    return captured[0]

  def test_public_exports(self):
    self.assertIs(public_pltpu.wait_dma_batch, pltpu.wait_dma_batch)
    self.assertIs(
        public_pltpu.wait_dma_batch, mosaic_primitives.wait_dma_batch
    )

  def test_effect_registrations(self):
    eff_cls = mosaic_primitives.DmaWaitBatchEffect
    self.assertEqual(eff_cls(), mosaic_primitives.dma_wait_batch_effect)
    self.assertEqual(
        hash(eff_cls()), hash(mosaic_primitives.dma_wait_batch_effect)
    )
    self.assertEqual(
        repr(mosaic_primitives.dma_wait_batch_effect), 'DmaWaitBatchEffect()'
    )
    self.assertTrue(effects.control_flow_allowed_effects.contains(eff_cls()))
    self.assertTrue(
        effects.custom_derivatives_allowed_effects.contains(eff_cls())
    )
    self.assertTrue(pl_core.kernel_local_effects.contains(eff_cls()))

    src_aval = state.AbstractRef(
        jax_core.ShapedArray((8, 128), jnp.float32), tpu_core.MemorySpace.HBM
    )
    dst_aval = state.AbstractRef(
        jax_core.ShapedArray((8, 128), jnp.float32), tpu_core.MemorySpace.VMEM
    )
    dma_sem_aval = pltpu.SemaphoreType.DMA(()).get_ref_aval()
    reg_sem_aval = pltpu.SemaphoreType.REGULAR(()).get_ref_aval()
    for fn, avals in (
        (lambda s, d, sem: pltpu.wait_dma_batch(s, d, sem),
         (src_aval, dst_aval, dma_sem_aval)),
        (lambda s, d, sem: pltpu.wait_dma_batch(s, d, sem, amount=2),
         (src_aval, dst_aval, reg_sem_aval)),
    ):
      jaxpr = jax.make_jaxpr(fn)(*avals).jaxpr
      s_var, d_var, sem_var = jaxpr.invars
      self.assertEqual(
          jaxpr.effects,
          {
              state.ReadEffect(s_var),
              state.WriteEffect(d_var),
              state.ReadEffect(sem_var),
              state.WriteEffect(sem_var),
              mosaic_primitives.dma_wait_batch_effect,
          },
      )

  def test_interpret_multi_dma_batch_and_transformed_refs(self):
    def kernel(x_hbm, o_hbm, vmem_buf, dma_sem):
      for r in range(4):
        pltpu.make_async_copy(
            x_hbm.at[pl.ds(r * 2, 2), :],
            vmem_buf.at[pl.ds(r * 2, 2), :],
            dma_sem.at[0],
        ).start()
      pltpu.wait_dma_batch(
          x_hbm.at[pl.ds(0, 8), :],
          vmem_buf.at[pl.ds(0, 8), :],
          dma_sem.at[0],
      )
      pltpu.make_async_copy(vmem_buf, o_hbm, dma_sem.at[1]).start()
      pltpu.wait_dma_batch(vmem_buf, o_hbm, dma_sem.at[1])

    x = jnp.arange(8 * 128, dtype=jnp.float32).reshape(8, 128)
    out = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
        in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
        scratch_shapes=[
            pltpu.VMEM((8, 128), jnp.float32),
            pltpu.SemaphoreType.DMA((2,)),
        ],
        interpret=pltpu.InterpretParams(),
    )(x)
    np.testing.assert_array_equal(out, x)

  def test_interpret_same_ref_bitcast_reshape_and_dynamic_slice(self):
    def kernel(x_hbm, n_rows_ref, o_hbm, vmem_buf, dma_sem):
      n_rows = n_rows_ref[0]
      for r in range(2):
        pltpu.make_async_copy(
            x_hbm.at[pl.ds(r * 4, 4), :],
            vmem_buf.at[pl.ds(r * 4, 4), :],
            dma_sem,
        ).start()
      flat_u32 = vmem_buf.bitcast(jnp.uint32).reshape((-1, 128))
      wait_slice = flat_u32.at[pl.ds(0, n_rows), :]
      pltpu.wait_dma_batch(wait_slice, wait_slice, dma_sem)
      pltpu.make_async_copy(vmem_buf, o_hbm, dma_sem).start()
      pltpu.wait_dma_batch(vmem_buf, o_hbm, dma_sem)

    x = jnp.arange(8 * 128, dtype=jnp.bfloat16).reshape(8, 128)
    # 8 rows of bfloat16 (2 bytes) == 4 rows of uint32 (4 bytes).
    n_rows = jnp.array([4], dtype=jnp.int32)
    out = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((8, 128), jnp.bfloat16),
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.SMEM),
        ],
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
        scratch_shapes=[
            pltpu.VMEM((8, 128), jnp.bfloat16),
            pltpu.SemaphoreType.DMA(()),
        ],
        interpret=pltpu.InterpretParams(),
    )(x, n_rows)
    np.testing.assert_array_equal(out, x)

  def test_interpret_explicit_amount_and_control_flow(self):
    def kernel(x_hbm, count_ref, o_hbm, vmem_buf, reg_sem, dma_sem):
      def _sig_body(_, __):
        pl.semaphore_signal(reg_sem, 1)

      jax.lax.fori_loop(0, count_ref[0], _sig_body, None)
      pltpu.wait_dma_batch(x_hbm, vmem_buf, reg_sem, amount=count_ref[0])
      # Zero-count wait should be a no-op when semaphore is at 0.
      pltpu.wait_dma_batch(x_hbm, vmem_buf, reg_sem, amount=0)

      def _copy_branch():
        pltpu.make_async_copy(x_hbm, vmem_buf, dma_sem).start()
        pltpu.wait_dma_batch(x_hbm, vmem_buf, dma_sem)

      jax.lax.cond(count_ref[0] > 0, _copy_branch, lambda: None)
      pltpu.sync_copy(vmem_buf, o_hbm)

    x = jnp.arange(8 * 128, dtype=jnp.float32).reshape(8, 128)
    count = jnp.array([3], dtype=jnp.int32)
    out = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.SMEM),
        ],
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
        scratch_shapes=[
            pltpu.VMEM((8, 128), jnp.float32),
            pltpu.SemaphoreType.REGULAR(()),
            pltpu.SemaphoreType.DMA(()),
        ],
        interpret=pltpu.InterpretParams(),
    )(x, count)
    np.testing.assert_array_equal(out, x)

  def test_lowering_emits_wait_dma_and_sem_wait_in_order(self):
    def f(x):
      def kernel(x_hbm, o_hbm, vmem_buf, dma_sems, reg_sem):
        for r in range(2):
          pltpu.make_async_copy(
              x_hbm.at[pl.ds(r * 8, 8), :],
              vmem_buf.at[pl.ds(r * 8, 8), :],
              dma_sems.at[0],
          ).start()
        pltpu.wait_dma_batch(
            x_hbm.at[pl.ds(0, 16), :],
            vmem_buf.at[pl.ds(0, 16), :],
            dma_sems.at[0],
        )
        pl.semaphore_signal(reg_sem, 2)
        pltpu.wait_dma_batch(x_hbm, vmem_buf, reg_sem, amount=2)
        pltpu.make_async_copy(vmem_buf, o_hbm, dma_sems.at[1]).start()
        pltpu.wait_dma_batch(vmem_buf, o_hbm, dma_sems.at[1])

      return pl.pallas_call(
          kernel,
          out_shape=jax.ShapeDtypeStruct((16, 128), jnp.float32),
          in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
          out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
          scratch_shapes=[
              pltpu.VMEM((16, 128), jnp.float32),
              pltpu.SemaphoreType.DMA((2,)),
              pltpu.SemaphoreType.REGULAR(()),
          ],
      )(x)

    asm = self._lower_to_mosaic_asm(
        f, jax.ShapeDtypeStruct((16, 128), jnp.float32)
    )
    self.assertNotIn('tpu.wait_dma2', asm)
    self.assertEqual(asm.count('tpu.wait_dma '), 2)
    self.assertEqual(asm.count('tpu.sem_wait '), 1)
    first_wait = asm.index('tpu.wait_dma ')
    sem_wait = asm.index('tpu.sem_wait ')
    second_wait = asm.index('tpu.wait_dma ', first_wait + 1)
    self.assertLess(first_wait, sem_wait)
    self.assertLess(sem_wait, second_wait)
    self.assertIn('wait_target = true', asm)

  def test_lowering_bitcast_reshape_and_barrier_semaphore(self):
    def f(x):
      def kernel(x_hbm, o_hbm, vmem_buf, dma_sem, bar_sem):
        pltpu.make_async_copy(x_hbm, vmem_buf, dma_sem).start()
        flat_u32 = vmem_buf.bitcast(jnp.uint32).reshape((-1, 128))
        wait_slice = flat_u32.at[pl.ds(0, 4), :]
        pltpu.wait_dma_batch(wait_slice, wait_slice, dma_sem)
        pl.semaphore_signal(bar_sem, 1)
        pltpu.wait_dma_batch(x_hbm, vmem_buf, bar_sem, amount=1)
        pltpu.make_async_copy(vmem_buf, o_hbm, dma_sem).start()
        pltpu.wait_dma_batch(vmem_buf, o_hbm, dma_sem)

      return pl.pallas_call(
          kernel,
          out_shape=jax.ShapeDtypeStruct((8, 128), jnp.bfloat16),
          in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
          out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
          scratch_shapes=[
              pltpu.VMEM((8, 128), jnp.bfloat16),
              pltpu.SemaphoreType.DMA(()),
              pltpu.SemaphoreType.BARRIER(()),
          ],
      )(x)

    asm = self._lower_to_mosaic_asm(
        f, jax.ShapeDtypeStruct((8, 128), jnp.bfloat16)
    )
    self.assertNotIn('tpu.wait_dma2', asm)
    self.assertEqual(asm.count('tpu.wait_dma '), 2)
    self.assertEqual(asm.count('tpu.sem_wait '), 1)

  def test_lowering_control_flow_and_dce_preserves_wait_dma_batch(self):
    def f(x):
      def kernel(x_hbm, o_hbm, vmem_buf, dma_sem):
        def _body(_, __):
          pltpu.make_async_copy(x_hbm, vmem_buf, dma_sem).start()
          pltpu.wait_dma_batch(x_hbm, vmem_buf, dma_sem)

        jax.lax.fori_loop(0, 2, _body, None)
        pltpu.make_async_copy(vmem_buf, o_hbm, dma_sem).start()
        pltpu.wait_dma_batch(vmem_buf, o_hbm, dma_sem)

      return pl.pallas_call(
          kernel,
          out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
          in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
          out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
          scratch_shapes=[
              pltpu.VMEM((8, 128), jnp.float32),
              pltpu.SemaphoreType.DMA(()),
          ],
      )(x)

    asm = self._lower_to_mosaic_asm(
        f, jax.ShapeDtypeStruct((8, 128), jnp.float32)
    )
    self.assertNotIn('tpu.wait_dma2', asm)
    self.assertEqual(asm.count('tpu.wait_dma '), 2)

    # Verify DCE preserves dma_wait_batch_p (directly and inside run_scoped).
    src_aval = state.AbstractRef(
        jax_core.ShapedArray((8, 128), jnp.float32), tpu_core.MemorySpace.HBM
    )
    dst_aval = state.AbstractRef(
        jax_core.ShapedArray((8, 128), jnp.float32), tpu_core.MemorySpace.VMEM
    )
    sem_aval = pltpu.SemaphoreType.DMA(()).get_ref_aval()

    def _trace_fn(src_ref, dst_ref, sem_ref):
      pltpu.wait_dma_batch(src_ref, dst_ref, sem_ref)

    closed_jaxpr = jax.make_jaxpr(_trace_fn)(src_aval, dst_aval, sem_aval)
    dce_jaxpr, _ = pe.dce_jaxpr(closed_jaxpr.jaxpr, [])
    self.assertTrue(
        any(
            eqn.primitive is mosaic_primitives.dma_wait_batch_p
            for eqn in dce_jaxpr.eqns
        )
    )

    def _scoped_fn():
      def _inner(buf_ref, dma_sem):
        pltpu.wait_dma_batch(buf_ref, buf_ref, dma_sem)

      pl.run_scoped(
          _inner,
          pltpu.VMEM((8, 128), jnp.float32),
          pltpu.SemaphoreType.DMA(()),
      )

    scoped_jaxpr = jax.make_jaxpr(_scoped_fn)()
    dce_scoped, _ = pe.dce_jaxpr(scoped_jaxpr.jaxpr, [])
    self.assertNotEmpty(dce_scoped.eqns)

  def test_pp_eqn_and_state_discharge(self):
    src_aval = state.AbstractRef(
        jax_core.ShapedArray((4, 8), jnp.float32), tpu_core.MemorySpace.HBM
    )
    dst_aval = state.AbstractRef(
        jax_core.ShapedArray((4, 8), jnp.float32), tpu_core.MemorySpace.VMEM
    )
    dma_sem_aval = pltpu.SemaphoreType.DMA(()).get_ref_aval()
    reg_sem_aval = pltpu.SemaphoreType.REGULAR(()).get_ref_aval()

    dma_jaxpr = jax.make_jaxpr(
        lambda s, d, sem: pltpu.wait_dma_batch(s, d, sem)
    )(src_aval, dst_aval, dma_sem_aval)
    self.assertIn('dma_wait_batch', str(dma_jaxpr))

    amt_jaxpr = jax.make_jaxpr(
        lambda s, d, sem, n: pltpu.wait_dma_batch(s, d, sem, amount=n)
    )(
        src_aval,
        dst_aval,
        reg_sem_aval,
        jax_core.ShapedArray((), jnp.int32),
    )
    self.assertIn('dma_wait_batch', str(amt_jaxpr))

    # Full state discharge on DMA wait decrements sem by dst element count.
    interp_sem_aval = state.AbstractRef(
        jax_core.ShapedArray((), pl_core.SEMAPHORE_INTERPRET_DTYPE),
        tpu_core.MemorySpace.SEMAPHORE,
    )
    dma_interp_jaxpr = jax.make_jaxpr(
        lambda s, d, sem: pltpu.wait_dma_batch(s, d, sem)
    )(src_aval, dst_aval, interp_sem_aval)
    discharged_dma = state_discharge.discharge_state(
        dma_interp_jaxpr.jaxpr, should_discharge=True, strip_memory_space=True
    )
    zeros = jnp.zeros((4, 8), dtype=jnp.float32)
    sem_init = jnp.array(40, dtype=pl_core.SEMAPHORE_INTERPRET_DTYPE)
    _, _, sem_after = jax_core.eval_jaxpr(
        discharged_dma, discharged_dma.consts, zeros, zeros, sem_init
    )
    self.assertEqual(int(sem_after), 8)

    # Full state discharge with explicit amount decrements semaphore by amount.
    amt_interp_jaxpr = jax.make_jaxpr(
        lambda s, d, sem, n: pltpu.wait_dma_batch(s, d, sem, amount=n)
    )(
        src_aval,
        dst_aval,
        interp_sem_aval,
        jax_core.ShapedArray((), jnp.int32),
    )
    discharged_amt = state_discharge.discharge_state(
        amt_interp_jaxpr.jaxpr,
        should_discharge=[True, True, True, False],
        strip_memory_space=True,
    )
    _, _, sem_after_amt = jax_core.eval_jaxpr(
        discharged_amt,
        discharged_amt.consts,
        zeros,
        zeros,
        jnp.array(10, dtype=pl_core.SEMAPHORE_INTERPRET_DTYPE),
        jnp.int32(7),
    )
    self.assertEqual(int(sem_after_amt), 3)

    # Partial discharge with should_discharge=False on semaphore succeeds.
    partial_discharged = state_discharge.discharge_state(
        dma_interp_jaxpr.jaxpr,
        should_discharge=[True, True, False],
        strip_memory_space=True,
    )
    self.assertEmpty(partial_discharged.eqns)

  def test_to_lojax_raises_not_implemented(self):
    with self.assertRaisesRegex(NotImplementedError, 'LoJAX'):
      mosaic_primitives.dma_wait_batch_p.to_lojax(
          tree=None,
          device_id_type=None,
          has_amount=False,
      )

  def test_validation_errors(self):
    src_aval = state.AbstractRef(
        jax_core.ShapedArray((8, 128), jnp.float32), tpu_core.MemorySpace.HBM
    )
    dst_aval = state.AbstractRef(
        jax_core.ShapedArray((8, 128), jnp.float32), tpu_core.MemorySpace.VMEM
    )
    bad_shape_aval = state.AbstractRef(
        jax_core.ShapedArray((4, 128), jnp.float32), tpu_core.MemorySpace.VMEM
    )
    bad_rank_aval = state.AbstractRef(
        jax_core.ShapedArray((1, 8, 128), jnp.float32),
        tpu_core.MemorySpace.VMEM,
    )
    bad_dtype_aval = state.AbstractRef(
        jax_core.ShapedArray((8, 128), jnp.bfloat16), tpu_core.MemorySpace.VMEM
    )
    dma_sem_aval = pltpu.SemaphoreType.DMA(()).get_ref_aval()
    vec_dma_sem_aval = pltpu.SemaphoreType.DMA((2,)).get_ref_aval()
    reg_sem_aval = pltpu.SemaphoreType.REGULAR(()).get_ref_aval()
    bar_sem_aval = pltpu.SemaphoreType.BARRIER(()).get_ref_aval()
    arr_aval = jax_core.ShapedArray((8, 128), jnp.float32)

    # Python int amount works even with x64 enabled, and barrier sem works.
    with jax.enable_x64(True):
      jax.make_jaxpr(
          lambda s, d, sem: pltpu.wait_dma_batch(s, d, sem, amount=2)
      )(src_aval, dst_aval, bar_sem_aval)
      with self.assertRaisesRegex(ValueError, 'must be int32'):
        jax.make_jaxpr(
            lambda s, d, sem, a: pltpu.wait_dma_batch(s, d, sem, amount=a)
        )(src_aval, dst_aval, reg_sem_aval, jax_core.ShapedArray((), jnp.int64))

    with self.assertRaisesRegex(ValueError, 'must be Refs'):
      jax.make_jaxpr(pltpu.wait_dma_batch)(arr_aval, dst_aval, dma_sem_aval)
    with self.assertRaisesRegex(ValueError, 'must be Refs'):
      jax.make_jaxpr(pltpu.wait_dma_batch)(src_aval, arr_aval, dma_sem_aval)
    with self.assertRaisesRegex(ValueError, 'semaphore to be a reference'):
      jax.make_jaxpr(pltpu.wait_dma_batch)(src_aval, dst_aval, arr_aval)
    with self.assertRaisesRegex(ValueError, r'non-\(\)-shaped semaphore'):
      jax.make_jaxpr(pltpu.wait_dma_batch)(src_aval, dst_aval, vec_dma_sem_aval)
    with self.assertRaisesRegex(ValueError, 'shapes must match'):
      jax.make_jaxpr(pltpu.wait_dma_batch)(
          src_aval, bad_shape_aval, dma_sem_aval
      )
    with self.assertRaisesRegex(ValueError, 'shapes must match'):
      jax.make_jaxpr(pltpu.wait_dma_batch)(
          src_aval, bad_rank_aval, dma_sem_aval
      )
    with self.assertRaisesRegex(ValueError, 'shapes must match'):
      jax.make_jaxpr(
          lambda s, d, sem, n: pltpu.wait_dma_batch(
              s.at[pl.ds(0, n), :], d, sem
          )
      )(src_aval, dst_aval, dma_sem_aval, jax_core.ShapedArray((), jnp.int32))
    with self.assertRaisesRegex(ValueError, 'dtypes must match'):
      jax.make_jaxpr(pltpu.wait_dma_batch)(
          src_aval, bad_dtype_aval, dma_sem_aval
      )
    with self.assertRaisesRegex(ValueError, 'requires a DMA semaphore'):
      jax.make_jaxpr(pltpu.wait_dma_batch)(src_aval, dst_aval, reg_sem_aval)
    with self.assertRaisesRegex(ValueError, 'requires a regular or barrier'):
      jax.make_jaxpr(
          lambda s, d, sem: pltpu.wait_dma_batch(s, d, sem, amount=2)
      )(src_aval, dst_aval, dma_sem_aval)
    for bad_amount in (True, 1.5, -1, 2**31):
      with self.assertRaises(ValueError):
        jax.make_jaxpr(
            lambda s, d, sem, a=bad_amount: pltpu.wait_dma_batch(
                s, d, sem, amount=a
            )
        )(src_aval, dst_aval, reg_sem_aval)
    for bad_aval in (
        jax_core.ShapedArray((2,), jnp.int32),
        jax_core.ShapedArray((), jnp.float32),
        jax_core.ShapedArray((), jnp.bool_),
        jax_core.ShapedArray((), jnp.int16),
    ):
      with self.assertRaises(ValueError):
        jax.make_jaxpr(
            lambda s, d, sem, a: pltpu.wait_dma_batch(s, d, sem, amount=a)
        )(src_aval, dst_aval, reg_sem_aval, bad_aval)

    # Direct primitive bind with unsupported src_sem or device_id is rejected.
    with self.assertRaisesRegex(
        ValueError, 'source semaphores or remote device_id'
    ):
      def _bad_bind(s, d, sem, dev):
        flat_args, tree = mosaic_primitives._dma_flatten(s, d, sem, None, dev)
        mosaic_primitives.dma_wait_batch_p.bind(
            *flat_args,
            tree=tree,
            device_id_type=mosaic_primitives.primitives.DeviceIdType.MESH,
            has_amount=False,
        )

      jax.make_jaxpr(_bad_bind)(
          src_aval, dst_aval, dma_sem_aval, jax_core.ShapedArray((), jnp.int32)
      )

  def test_validation_memory_space_ref_amount_and_weak_x64(self):
    src_aval = state.AbstractRef(
        jax_core.ShapedArray((8, 128), jnp.float32), tpu_core.MemorySpace.HBM
    )
    dst_aval = state.AbstractRef(
        jax_core.ShapedArray((8, 128), jnp.float32), tpu_core.MemorySpace.VMEM
    )
    dma_sem_aval = pltpu.SemaphoreType.DMA(()).get_ref_aval()
    reg_sem_aval = pltpu.SemaphoreType.REGULAR(()).get_ref_aval()
    bar_sem_aval = pltpu.SemaphoreType.BARRIER(()).get_ref_aval()
    acc_aval = state.AbstractRef(
        jax_core.ShapedArray((8, 128), jnp.float32),
        tpu_core.AccMemorySpace(mxu_id=0),
    )

    # Scalar int16 data Refs (same dtype as SEMAPHORE_INTERPRET_DTYPE) must be
    # rejected as semaphores when not in SEMAPHORE memory space.
    for ms in (
        tpu_core.MemorySpace.VMEM,
        tpu_core.MemorySpace.SMEM,
        tpu_core.MemorySpace.HBM,
        pl_core.MemorySpace.ANY,
    ):
      i16_data_ref = state.AbstractRef(
          jax_core.ShapedArray((), pl_core.SEMAPHORE_INTERPRET_DTYPE), ms
      )
      with self.assertRaisesRegex(ValueError, 'SEMAPHORE memory space'):
        jax.make_jaxpr(pltpu.wait_dma_batch)(src_aval, dst_aval, i16_data_ref)
      with self.assertRaisesRegex(ValueError, 'SEMAPHORE memory space'):
        jax.make_jaxpr(
            lambda s, d, sem: pltpu.wait_dma_batch(s, d, sem, amount=1)
        )(src_aval, dst_aval, i16_data_ref)

    # Semaphore Refs and accumulator Refs cannot be passed as src_ref/dst_ref.
    for bad_data_ref in (dma_sem_aval, reg_sem_aval, bar_sem_aval):
      other_dma_sem = pltpu.SemaphoreType.DMA(()).get_ref_aval()
      other_reg_sem = pltpu.SemaphoreType.REGULAR(()).get_ref_aval()
      with self.assertRaisesRegex(ValueError, 'cannot be semaphore Refs'):
        jax.make_jaxpr(lambda s, sem: pltpu.wait_dma_batch(s, s, sem))(
            bad_data_ref, other_dma_sem
        )
      with self.assertRaisesRegex(ValueError, 'cannot be semaphore Refs'):
        jax.make_jaxpr(
            lambda s, d, sem: pltpu.wait_dma_batch(s, d, sem, amount=1)
        )(bad_data_ref, dst_aval, other_reg_sem)
      with self.assertRaisesRegex(ValueError, 'cannot be semaphore Refs'):
        jax.make_jaxpr(
            lambda s, d, sem: pltpu.wait_dma_batch(s, d, sem, amount=1)
        )(src_aval, bad_data_ref, other_reg_sem)

    with self.assertRaisesRegex(ValueError, 'cannot be accumulator Refs'):
      jax.make_jaxpr(pltpu.wait_dma_batch)(acc_aval, dst_aval, dma_sem_aval)
    with self.assertRaisesRegex(ValueError, 'cannot be accumulator Refs'):
      jax.make_jaxpr(pltpu.wait_dma_batch)(src_aval, acc_aval, dma_sem_aval)

    # Scalar int32 Ref passed as amount must fail with ValueError (frontend and
    # direct primitive bind).
    i32_ref_aval = state.AbstractRef(
        jax_core.ShapedArray((), jnp.int32), tpu_core.MemorySpace.SMEM
    )
    i32_vec_ref_aval = state.AbstractRef(
        jax_core.ShapedArray((2,), jnp.int32), tpu_core.MemorySpace.SMEM
    )
    with self.assertRaisesRegex(ValueError, 'not a Ref'):
      jax.make_jaxpr(
          lambda s, d, sem, r: pltpu.wait_dma_batch(s, d, sem, amount=r)
      )(src_aval, dst_aval, reg_sem_aval, i32_ref_aval)
    with self.assertRaisesRegex(ValueError, 'not a Ref'):
      jax.make_jaxpr(
          lambda s, d, sem, r: pltpu.wait_dma_batch(s, d, sem, amount=r.at[0])
      )(src_aval, dst_aval, reg_sem_aval, i32_vec_ref_aval)
    with self.assertRaisesRegex(ValueError, 'scalar int32 array'):
      def _bad_ref_amount_bind(s, d, sem, r):
        flat_args, tree = mosaic_primitives._dma_flatten(s, d, sem, None, None)
        mosaic_primitives.dma_wait_batch_p.bind(
            *flat_args,
            r,
            tree=tree,
            device_id_type=mosaic_primitives.primitives.DeviceIdType.MESH,
            has_amount=True,
        )

      jax.make_jaxpr(_bad_ref_amount_bind)(
          src_aval, dst_aval, reg_sem_aval, i32_ref_aval
      )

    # Concrete negative int32 scalars/arrays are rejected; zero is accepted.
    for good_zero in (0, np.int32(0), jnp.int32(0)):
      jax.make_jaxpr(
          lambda s, d, sem, a=good_zero: pltpu.wait_dma_batch(
              s, d, sem, amount=a
          )
      )(src_aval, dst_aval, reg_sem_aval)
    for bad_neg in (
        np.int32(-1),
        np.array(-1, dtype=np.int32),
        jnp.int32(-1),
    ):
      with self.assertRaisesRegex(ValueError, 'non-negative'):
        jax.make_jaxpr(
            lambda s, d, sem, a=bad_neg: pltpu.wait_dma_batch(
                s, d, sem, amount=a
            )
        )(src_aval, dst_aval, reg_sem_aval)

    # Under x64=True, concrete weak-typed integer scalars are canonicalized to
    # int32 (with bounds checks), while explicit/traced int64 are rejected.
    with jax.enable_x64(True):
      for weak_ok in (jnp.asarray(0), jnp.asarray(1)):
        jax.make_jaxpr(
            lambda s, d, sem, a=weak_ok: pltpu.wait_dma_batch(
                s, d, sem, amount=a
            )
        )(src_aval, dst_aval, reg_sem_aval)
      for weak_bad in (jnp.asarray(-1), jnp.asarray(2**31)):
        with self.assertRaisesRegex(ValueError, 'must be in'):
          jax.make_jaxpr(
              lambda s, d, sem, a=weak_bad: pltpu.wait_dma_batch(
                  s, d, sem, amount=a
              )
          )(src_aval, dst_aval, reg_sem_aval)
      for explicit_i64 in (np.int64(1), jnp.int64(1)):
        with self.assertRaisesRegex(ValueError, 'must be int32'):
          jax.make_jaxpr(
              lambda s, d, sem, a=explicit_i64: pltpu.wait_dma_batch(
                  s, d, sem, amount=a
              )
          )(src_aval, dst_aval, reg_sem_aval)
      with self.assertRaisesRegex(ValueError, 'must be int32'):
        jax.make_jaxpr(
            lambda s, d, sem, a: pltpu.wait_dma_batch(s, d, sem, amount=a)
        )(
            src_aval,
            dst_aval,
            reg_sem_aval,
            jax_core.ShapedArray((), jnp.int64, weak_type=True),
        )

    # Static numpy integer dims match Python int dims.
    self.assertTrue(
        mosaic_primitives._shapes_compatible_for_wait_dma(
            (np.int64(8), 128), (8, np.int32(128))
        )
    )
    self.assertFalse(
        mosaic_primitives._shapes_compatible_for_wait_dma(
            (np.int64(4), 128), (8, 128)
        )
    )

  def test_pp_eqn_and_state_discharge_indexed_dynamic_and_multiref(self):
    src_aval = state.AbstractRef(
        jax_core.ShapedArray((8, 16), jnp.bfloat16), tpu_core.MemorySpace.HBM
    )
    dst_aval = state.AbstractRef(
        jax_core.ShapedArray((8, 16), jnp.bfloat16), tpu_core.MemorySpace.VMEM
    )
    sem1d_aval = state.AbstractRef(
        jax_core.ShapedArray((4,), pl_core.SEMAPHORE_INTERPRET_DTYPE),
        tpu_core.MemorySpace.SEMAPHORE,
    )
    sem2d_aval = state.AbstractRef(
        jax_core.ShapedArray((2, 3), pl_core.SEMAPHORE_INTERPRET_DTYPE),
        tpu_core.MemorySpace.SEMAPHORE,
    )
    i32_aval = jax_core.ShapedArray((), jnp.int32)

    # Pretty-printer with TransformedRefs, dynamic indices, and literal amount.
    pp_lit_0 = str(
        jax.make_jaxpr(
            lambda s, d, sems, i: pltpu.wait_dma_batch(
                s, d.bitcast(jnp.uint32).reshape((-1, 16)), sems.at[i], amount=0
            )
        )(src_aval, dst_aval, sem1d_aval, i32_aval)
    )
    self.assertIn('dma_wait_batch', pp_lit_0)
    self.assertIn('0:i32[]', pp_lit_0)

    pp_sel = str(
        jax.make_jaxpr(
            lambda s, d, sems, i: pltpu.wait_dma_batch(
                s, d, pl.select_ref(i, sems.at[0], sems.at[1]), amount=2
            )
        )(src_aval, dst_aval, sem1d_aval, i32_aval)
    )
    self.assertIn('dma_wait_batch', pp_sel)
    self.assertIn('select(', pp_sel)

    # Dynamic 1D indexed semaphore + dynamic pl.ds + bitcast/reshape discharge.
    dyn_jaxpr = jax.make_jaxpr(
        lambda s, d, sems, slot, n: pltpu.wait_dma_batch(
            d.bitcast(jnp.uint32).reshape((-1, 16)).at[pl.ds(0, n), :],
            d.bitcast(jnp.uint32).reshape((-1, 16)).at[pl.ds(0, n), :],
            sems.at[slot],
        )
    )(src_aval, dst_aval, sem1d_aval, i32_aval, i32_aval).jaxpr
    discharged_dyn = state_discharge.discharge_state(
        dyn_jaxpr,
        should_discharge=[True, True, True, False, False],
        strip_memory_space=True,
    )
    zeros = jnp.zeros((8, 16), dtype=jnp.bfloat16)
    sem1d_init = jnp.array(
        [100, 100, 100, 100], dtype=pl_core.SEMAPHORE_INTERPRET_DTYPE
    )
    _, _, sem1d_after = jax_core.eval_jaxpr(
        discharged_dyn,
        discharged_dyn.consts,
        zeros,
        zeros,
        sem1d_init,
        jnp.int32(2),
        jnp.int32(3),
    )
    # 3 * 16 = 48 uint32 elements subtracted only from slot 2.
    np.testing.assert_array_equal(
        sem1d_after, np.array([100, 100, 52, 100], dtype=np.int16)
    )

    # Dynamic 2D indexed semaphore with explicit amount discharge.
    sem2d_jaxpr = jax.make_jaxpr(
        lambda s, d, sems, r, c, amt: pltpu.wait_dma_batch(
            s, d, sems.at[r, c], amount=amt
        )
    )(src_aval, dst_aval, sem2d_aval, i32_aval, i32_aval, i32_aval).jaxpr
    discharged_2d = state_discharge.discharge_state(
        sem2d_jaxpr,
        should_discharge=[True, True, True, False, False, False],
        strip_memory_space=True,
    )
    sem2d_init = jnp.full((2, 3), 20, dtype=pl_core.SEMAPHORE_INTERPRET_DTYPE)
    _, _, sem2d_after = jax_core.eval_jaxpr(
        discharged_2d,
        discharged_2d.consts,
        zeros,
        zeros,
        sem2d_init,
        jnp.int32(1),
        jnp.int32(2),
        jnp.int32(9),
    )
    expected_2d = np.full((2, 3), 20, dtype=np.int16)
    expected_2d[1, 2] = 11
    np.testing.assert_array_equal(sem2d_after, expected_2d)

    # Partial discharge of semaphore ONLY ([False, False, True, False, False])
    # must NOT emit a spurious ref_get / ReadEffect on undischarged dst_ref.
    sem_only_discharged = state_discharge.discharge_state(
        dyn_jaxpr,
        should_discharge=[False, False, True, False, False],
        strip_memory_space=True,
    )
    self.assertEmpty(sem_only_discharged.effects)
    self.assertIsInstance(sem_only_discharged.invars[1].aval, state.AbstractRef)

    # Discharge with multiref dst_ref (dynamic branch slice sizes).
    dst2_aval = state.AbstractRef(
        jax_core.ShapedArray((8, 16), jnp.bfloat16), tpu_core.MemorySpace.VMEM
    )
    sel_dst_jaxpr = jax.make_jaxpr(
        lambda s, d0, d1, sems, sel, n0, n1: pltpu.wait_dma_batch(
            pl.select_ref(
                sel, d0.at[pl.ds(0, n0), :], d1.at[pl.ds(0, n1), :]
            ),
            pl.select_ref(
                sel, d0.at[pl.ds(0, n0), :], d1.at[pl.ds(0, n1), :]
            ),
            sems.at[0],
        )
    )(
        src_aval, dst_aval, dst2_aval, sem1d_aval, i32_aval, i32_aval, i32_aval
    ).jaxpr
    discharged_sel_dst = state_discharge.discharge_state(
        sel_dst_jaxpr,
        should_discharge=[True, True, True, True, False, False, False],
        strip_memory_space=True,
    )
    _, _, _, sem_sel_after = jax_core.eval_jaxpr(
        discharged_sel_dst,
        discharged_sel_dst.consts,
        zeros,
        zeros,
        zeros,
        sem1d_init,
        jnp.int32(1),
        jnp.int32(2),
        jnp.int32(5),
    )
    # Branch 1 selected: 5 * 16 = 80 elements subtracted from slot 0.
    np.testing.assert_array_equal(
        sem_sel_after, np.array([20, 100, 100, 100], dtype=np.int16)
    )

    # Multiref semaphore: should_discharge=False on semaphore succeeds cleanly;
    # should_discharge=True on semaphore raises NotImplementedError.
    sel_sem_jaxpr = jax.make_jaxpr(
        lambda s, d, sems, sel: pltpu.wait_dma_batch(
            s, d, pl.select_ref(sel, sems.at[0], sems.at[1])
        )
    )(src_aval, dst_aval, sem1d_aval, i32_aval).jaxpr
    partial_sel_sem = state_discharge.discharge_state(
        sel_sem_jaxpr,
        should_discharge=[True, True, False, False],
        strip_memory_space=True,
    )
    self.assertEmpty(partial_sel_sem.eqns)
    with self.assertRaisesRegex(NotImplementedError, 'multiref semaphore'):
      state_discharge.discharge_state(
          sel_sem_jaxpr,
          should_discharge=[True, True, True, False],
          strip_memory_space=True,
      )

  @parameterized.parameters('on_wait', 'eager')
  def test_interpret_dynamic_sem_select_ref_and_races(self, dma_mode):
    def kernel(
        x_hbm, meta_ref, o_hbm, vmem0, vmem1, dma_sems, reg_sems2d
    ):
      slot = meta_ref[0]
      n0 = meta_ref[1]
      n1 = meta_ref[2]
      amt = meta_ref[3]

      # Zero-row dynamic slice wait and zero-count wait on fresh unsignaled
      # semaphores must both be safe no-ops even with detect_races=True.
      zero_slice = vmem0.at[pl.ds(0, meta_ref[4]), :]
      pltpu.wait_dma_batch(zero_slice, zero_slice, dma_sems.at[slot])
      pltpu.wait_dma_batch(x_hbm, vmem0, reg_sems2d.at[0, 0], amount=0)

      # Start two 4-row DMAs onto dynamically indexed semaphore slot 1.
      def _scan_body(carry, idx):
        pltpu.make_async_copy(
            x_hbm.at[pl.ds(idx * 4, 4), :],
            vmem1.at[pl.ds(idx * 4, 4), :],
            dma_sems.at[slot],
        ).start()
        return carry, None

      jax.lax.scan(_scan_body, None, jnp.arange(2, dtype=jnp.int32))

      # Wait using multiref dst (dynamic branch sizes) + multiref semaphore.
      sel_dst = pl.select_ref(
          slot, vmem0.at[pl.ds(0, n0), :], vmem1.at[pl.ds(0, n1), :]
      )
      sel_dma_sem = pl.select_ref(slot, dma_sems.at[0], dma_sems.at[1])
      pltpu.wait_dma_batch(sel_dst, sel_dst, sel_dma_sem)

      # Signal and wait on dynamic 2D regular semaphore + select_ref via
      # while_loop and pl.when.
      def _cond(i):
        return i < amt

      def _body(i):
        pl.semaphore_signal(reg_sems2d.at[slot, 1], 1)
        return i + 1

      jax.lax.while_loop(_cond, _body, jnp.int32(0))
      sel_reg_sem = pl.select_ref(
          slot, reg_sems2d.at[0, 1], reg_sems2d.at[1, 1]
      )
      @pl.when(amt > 0)
      def _wait_reg():
        pltpu.wait_dma_batch(x_hbm, vmem1, sel_reg_sem, amount=amt)

      pltpu.make_async_copy(vmem1, o_hbm, dma_sems.at[0]).start()
      pltpu.wait_dma_batch(vmem1, o_hbm, dma_sems.at[0])

    x = jnp.arange(8 * 128, dtype=jnp.float32).reshape(8, 128)
    meta = jnp.array([1, 2, 8, 3, 0], dtype=jnp.int32)
    out = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.SMEM),
        ],
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
        scratch_shapes=[
            pltpu.VMEM((8, 128), jnp.float32),
            pltpu.VMEM((8, 128), jnp.float32),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.REGULAR((2, 2)),
        ],
        interpret=pltpu.InterpretParams(
            dma_execution_mode=dma_mode, detect_races=True
        ),
    )(x, meta)
    np.testing.assert_array_equal(out, x)

  def test_interpret_subbyte_dtypes_and_bitcast_scaling(self):
    # Direct unit checks on _scaled_dma_wait_bytes across subbyte & byte dtypes.
    scale = mosaic_interpret._scaled_dma_wait_bytes
    self.assertEqual(scale(1024, jnp.dtype(jnp.int4), jnp.dtype(jnp.int4)),
                     1024)
    self.assertEqual(scale(128, jnp.dtype(jnp.int4), jnp.dtype(jnp.uint32)),
                     1024)
    self.assertEqual(scale(1024, jnp.dtype(jnp.uint32), jnp.dtype(jnp.int4)),
                     512)
    self.assertEqual(scale(512, jnp.dtype(jnp.int4), jnp.dtype(jnp.int8)),
                     1024)
    self.assertEqual(scale(1024, jnp.dtype(jnp.uint4), jnp.dtype(jnp.uint4)),
                     1024)
    self.assertEqual(
        scale(128, jnp.dtype(jnp.float4_e2m1fn), jnp.dtype(jnp.uint32)), 1024
    )
    self.assertEqual(scale(1024, jnp.dtype(jnp.bool_), jnp.dtype(jnp.bool_)),
                     1024)
    self.assertEqual(scale(512, jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.uint32)),
                     2048)

    # End-to-end interpret: int4 DMA waited via bitcast(uint32), and uint32 DMA
    # waited via bitcast(int4).
    def kernel_i4(x_hbm, o_hbm, vmem_i4, dma_sem):
      pltpu.make_async_copy(x_hbm, vmem_i4, dma_sem).start()
      u32_view = vmem_i4.bitcast(jnp.uint32)
      pltpu.wait_dma_batch(u32_view, u32_view, dma_sem)
      pltpu.make_async_copy(vmem_i4, o_hbm, dma_sem).start()
      pltpu.wait_dma_batch(vmem_i4, o_hbm, dma_sem)

    x_i4 = (jnp.arange(8 * 128, dtype=jnp.int32) % 7).astype(jnp.int4).reshape(
        8, 128
    )
    out_i4 = pl.pallas_call(
        kernel_i4,
        out_shape=jax.ShapeDtypeStruct((8, 128), jnp.int4),
        in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
        scratch_shapes=[
            pltpu.VMEM((8, 128), jnp.int4),
            pltpu.SemaphoreType.DMA(()),
        ],
        interpret=pltpu.InterpretParams(),
    )(x_i4)
    np.testing.assert_array_equal(out_i4, x_i4)

    def kernel_u32_to_i4(x_hbm, o_hbm, vmem_u32, dma_sem):
      pltpu.make_async_copy(x_hbm, vmem_u32, dma_sem).start()
      i4_view = vmem_u32.bitcast(jnp.int4)
      pltpu.wait_dma_batch(i4_view, i4_view, dma_sem)
      pltpu.make_async_copy(vmem_u32, o_hbm, dma_sem).start()
      pltpu.wait_dma_batch(vmem_u32, o_hbm, dma_sem)

    x_u32 = jnp.arange(8 * 128, dtype=jnp.uint32).reshape(8, 128)
    out_u32 = pl.pallas_call(
        kernel_u32_to_i4,
        out_shape=jax.ShapeDtypeStruct((8, 128), jnp.uint32),
        in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
        scratch_shapes=[
            pltpu.VMEM((8, 128), jnp.uint32),
            pltpu.SemaphoreType.DMA(()),
        ],
        interpret=pltpu.InterpretParams(),
    )(x_u32)
    np.testing.assert_array_equal(out_u32, x_u32)

  def test_interpret_negative_runtime_amount_and_size_raise(self):
    def bad_amount_kernel(x_hbm, cnt_ref, o_hbm, vmem_buf, reg_sem):
      pltpu.wait_dma_batch(x_hbm, vmem_buf, reg_sem, amount=cnt_ref[0])
      pltpu.sync_copy(x_hbm, o_hbm)

    x = jnp.zeros((8, 128), dtype=jnp.float32)
    with self.assertRaisesRegex(Exception, 'non-negative'):
      pl.pallas_call(
          bad_amount_kernel,
          out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
          in_specs=[
              pl.BlockSpec(memory_space=pltpu.HBM),
              pl.BlockSpec(memory_space=pltpu.SMEM),
          ],
          out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
          scratch_shapes=[
              pltpu.VMEM((8, 128), jnp.float32),
              pltpu.SemaphoreType.REGULAR(()),
          ],
          interpret=pltpu.InterpretParams(),
      )(x, jnp.array([-1], dtype=jnp.int32))

    def bad_size_kernel(x_hbm, rows_ref, o_hbm, vmem_buf, dma_sem):
      bad_slice = vmem_buf.at[pl.ds(0, rows_ref[0]), :]
      pltpu.wait_dma_batch(bad_slice, bad_slice, dma_sem)
      pltpu.sync_copy(x_hbm, o_hbm)

    with self.assertRaisesRegex(Exception, 'non-negative'):
      pl.pallas_call(
          bad_size_kernel,
          out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
          in_specs=[
              pl.BlockSpec(memory_space=pltpu.HBM),
              pl.BlockSpec(memory_space=pltpu.SMEM),
          ],
          out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
          scratch_shapes=[
              pltpu.VMEM((8, 128), jnp.float32),
              pltpu.SemaphoreType.DMA(()),
          ],
          interpret=pltpu.InterpretParams(),
      )(x, jnp.array([-1], dtype=jnp.int32))

  def test_lowering_dynamic_sem_select_ref_cache_and_errors(self):
    def f(x, meta):
      def kernel(x_hbm, meta_ref, o_hbm, vmem_buf, dma_sems, reg_sems):
        slot = meta_ref[0]
        amt = meta_ref[1]
        pltpu.make_async_copy(x_hbm, vmem_buf, dma_sems.at[slot]).start()
        pltpu.wait_dma_batch(x_hbm, vmem_buf, dma_sems.at[slot])
        # Second identical call exercises lowering cache hit.
        pltpu.wait_dma_batch(x_hbm, vmem_buf, dma_sems.at[slot])
        # Dynamic indexed semaphore with static 0 and dynamic amount.
        pltpu.wait_dma_batch(x_hbm, vmem_buf, reg_sems.at[0], amount=0)
        pltpu.wait_dma_batch(x_hbm, vmem_buf, reg_sems.at[slot], amount=amt)
        # Multiref semaphore via pl.select_ref for both wait_dma and sem_wait.
        sel_dma = pl.select_ref(slot, dma_sems.at[0], dma_sems.at[1])
        sel_reg = pl.select_ref(slot, reg_sems.at[0], reg_sems.at[1])
        pltpu.wait_dma_batch(x_hbm, vmem_buf, sel_dma)
        pltpu.wait_dma_batch(x_hbm, vmem_buf, sel_reg, amount=amt)
        # Nested @jax.jit helper + pl.when.
        @jax.jit
        def _helper(s, d, sem):
          pltpu.wait_dma_batch(s, d, sem)

        @pl.when(amt > 0)
        def _guarded():
          _helper(vmem_buf, o_hbm, dma_sems.at[0])

      return pl.pallas_call(
          kernel,
          out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
          in_specs=[
              pl.BlockSpec(memory_space=pltpu.HBM),
              pl.BlockSpec(memory_space=pltpu.SMEM),
          ],
          out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
          scratch_shapes=[
              pltpu.VMEM((8, 128), jnp.float32),
              pltpu.SemaphoreType.DMA((2,)),
              pltpu.SemaphoreType.REGULAR((2,)),
          ],
      )(x, meta)

    asm = self._lower_to_mosaic_asm(
        f,
        jax.ShapeDtypeStruct((8, 128), jnp.float32),
        jax.ShapeDtypeStruct((2,), jnp.int32),
    )
    self.assertNotIn('tpu.wait_dma2', asm)
    self.assertGreaterEqual(asm.count('tpu.wait_dma '), 4)
    self.assertGreaterEqual(asm.count('tpu.sem_wait '), 4)

    # Cross-core CoreMemorySpace semaphore fails with a clear ValueError.
    sc_mesh = mock.Mock()
    sc_mesh.core_type = tpu_core.CoreType.SC_VECTOR_SUBCORE
    sc_mesh.supported_memory_spaces = {tpu_core.MemorySpace.SEMAPHORE}
    sc_sem_aval = state.AbstractRef(
        jax_core.ShapedArray((), tpu_core.DMASemaphore()),
        pl_core.CoreMemorySpace(tpu_core.MemorySpace.SEMAPHORE, sc_mesh),
    )
    src_aval = state.AbstractRef(
        jax_core.ShapedArray((8, 128), jnp.float32), tpu_core.MemorySpace.HBM
    )
    dst_aval = state.AbstractRef(
        jax_core.ShapedArray((8, 128), jnp.float32), tpu_core.MemorySpace.VMEM
    )
    flat_avals, tree = mosaic_primitives._dma_flatten(
        src_aval, dst_aval, sc_sem_aval, None, None
    )
    fake_ctx = mock.Mock()
    fake_ctx.lowering_context.kernel_type = tpu_core.CoreType.TC
    fake_ctx.avals_in = flat_avals
    fake_ctx.block_shapes = [(8, 128), (8, 128), ()]
    with self.assertRaisesRegex(ValueError, 'attached to the local core'):
      mosaic_lowering._dma_wait_batch_lowering_rule(
          fake_ctx,
          None,
          None,
          None,
          tree=tree,
          device_id_type=mosaic_primitives.primitives.DeviceIdType.MESH,
          has_amount=False,
      )
    fake_ctx_amt = mock.Mock()
    fake_ctx_amt.lowering_context.kernel_type = tpu_core.CoreType.TC
    fake_ctx_amt.avals_in = [*flat_avals, jax_core.ShapedArray((), jnp.int32)]
    fake_ctx_amt.block_shapes = [(8, 128), (8, 128), (), ()]
    with self.assertRaisesRegex(ValueError, 'attached to the local core'):
      mosaic_lowering._dma_wait_batch_lowering_rule(
          fake_ctx_amt,
          None,
          None,
          None,
          None,
          tree=tree,
          device_id_type=mosaic_primitives.primitives.DeviceIdType.MESH,
          has_amount=True,
      )

    # Subbyte int4 bitcast(uint32) lowers cleanly to verified tpu.wait_dma.
    def f_i4(x_i4):
      def kernel(x_hbm, o_hbm, vmem_i4, dma_sem):
        pltpu.make_async_copy(x_hbm, vmem_i4, dma_sem).start()
        u32_view = vmem_i4.bitcast(jnp.uint32)
        pltpu.wait_dma_batch(u32_view, u32_view, dma_sem)
        pltpu.make_async_copy(vmem_i4, o_hbm, dma_sem).start()
        pltpu.wait_dma_batch(vmem_i4, o_hbm, dma_sem)

      return pl.pallas_call(
          kernel,
          out_shape=jax.ShapeDtypeStruct((64, 128), jnp.int4),
          in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
          out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
          scratch_shapes=[
              pltpu.VMEM((64, 128), jnp.int4),
              pltpu.SemaphoreType.DMA(()),
          ],
      )(x_i4)

    asm_i4 = self._lower_to_mosaic_asm(
        f_i4, jax.ShapeDtypeStruct((64, 128), jnp.int4)
    )
    self.assertEqual(asm_i4.count('tpu.wait_dma '), 2)

    # SparseCore lowering has no rule registered (fails cleanly).
    self.assertNotIn(
        mosaic_primitives.dma_wait_batch_p,
        mosaic_lowering.lowering_rules[tpu_core.CoreType.SC_VECTOR_SUBCORE],
    )
    self.assertNotIn(
        mosaic_primitives.dma_wait_batch_p,
        mosaic_lowering.lowering_rules[tpu_core.CoreType.SC_SCALAR_SUBCORE],
    )


if __name__ == '__main__':
  absltest.main(testLoader=jtu.JaxTestLoader())
