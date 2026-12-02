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

"""Test TPU-specific extensions to pallas_call."""
from __future__ import annotations

import dataclasses
import functools
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
import hypothesis as hp
import hypothesis.strategies as hps
import jax
from jax import pallas as pl
from jax._src import config
from jax._src import core as jax_core
from jax._src import deprecations
from jax._src import hijax
from jax._src import hypothesis_test_util as htu
from jax._src import state
from jax._src import test_util as jtu
from jax._src import test_warning_util
from jax._src.interpreters import partial_eval as pe
from jax._src.state import indexing
from jax._src.state import primitives as state_primitives
import jax.numpy as jnp
from jax.pallas import tpu as pltpu
import numpy as np


htu.setup_hypothesis(max_examples=200)


jax.config.parse_flags_with_absl()


@jax.named_scope('compute')
def basic_matmul_kernel(
    step,
    lhs_ref,
    rhs_ref,
    out_ref,
    acc_scratch_ref,
    *,
    k: int,
    num_k: int,
):
  k_index = step.index[2]
  bk = lhs_ref.shape[1]
  @pl.when(k_index == 0)
  def _zero_acc():
    acc_scratch_ref[...] = jnp.zeros(
        acc_scratch_ref.shape, acc_scratch_ref.dtype)

  divisible_k = k % bk == 0
  if divisible_k:
    acc_scratch_ref[...] += jnp.dot(
        lhs_ref[...],
        rhs_ref[...],
        preferred_element_type=acc_scratch_ref.dtype,
    )
  else:
    def _last_block():
      accum_dtype = acc_scratch_ref.dtype
      lhs_mask = (
          k_index * bk + jax.lax.broadcasted_iota(jnp.int32, lhs_ref.shape, 1)
          < k
      )
      rhs_mask = (
          k_index * bk + jax.lax.broadcasted_iota(jnp.int32, rhs_ref.shape, 0)
          < k
      )
      dtype = lhs_ref.dtype
      lhs = lhs_ref[...].astype(accum_dtype)
      lhs = jnp.where(lhs_mask, lhs, 0).astype(dtype)
      rhs = rhs_ref[...].astype(accum_dtype)
      rhs = jnp.where(rhs_mask, rhs, 0).astype(dtype)
      acc_scratch_ref[...] += jnp.dot(
          lhs, rhs, preferred_element_type=acc_scratch_ref.dtype)
    def _not_last_block():
      acc_scratch_ref[...] += jnp.dot(
          lhs_ref[...],
          rhs_ref[...],
          preferred_element_type=acc_scratch_ref.dtype,
      )
    jax.lax.cond(
       k_index == num_k - 1, _last_block, _not_last_block
    )

  @pl.when(k_index == num_k - 1)
  def _reduce_out():
    out_ref[...] = acc_scratch_ref[...].astype(out_ref.dtype)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class GatherBlocksRef(pltpu.BufferedRef):
  """Copies its blocks from a `(table, block_ids)` pair of source refs.

  The block for grid index `i` is `table` block `block_ids[i]`.
  """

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
    slot = self.current_wait_in_slot
    window_ref = self.window_ref.at[slot]
    pltpu.make_async_copy(
        window_ref, window_ref, self.sem_recvs.at[slot]
    ).wait()


@dataclasses.dataclass(frozen=True)
class Pair:
  """A hi value made of two lo values."""

  x0: Any
  x1: Any


@dataclasses.dataclass(frozen=True)
class PairType(hijax.HiType):
  """The type of a `Pair` of two arrays with the same `shape` and `dtype`."""

  shape: tuple[int, ...]
  dtype: jnp.dtype

  def update(self, *, shape=None, dtype=None, **kwargs) -> PairType:
    del kwargs  # Unused.
    return PairType(
        self.shape if shape is None else shape,
        self.dtype if dtype is None else dtype,
    )

  def lo_ty(self) -> list[jax_core.ShapedArray]:
    return [jax_core.ShapedArray(self.shape, self.dtype)] * 2

  def lower_val(self, hi_val: Pair) -> list[Any]:
    return [hi_val.x0, hi_val.x1]

  def raise_val(self, x0: Any, x1: Any) -> Pair:
    return Pair(x0, x1)

  def lower_block_spec(self, block_spec: pl.BlockSpec) -> list[pl.BlockSpec]:
    return [block_spec, block_spec]


class PallasCallPipelineTest(jtu.JaxTestCase):

  def setUp(self):
    if not jtu.is_device_tpu_at_least(5):
      self.skipTest('Only works with TPU v5')

    super().setUp()

  @parameterized.parameters(((0, 2),), ((2, -1),))
  def test_pipeline_empty_grid(self, grid):
    def kernel(o_hbm_ref):
      def body(step, o_ref):
        del step  # Unused.
        o_ref[...] = jnp.zeros((128, 128))

      pltpu.emit_pipeline(
          body,
          grid=grid,
          out_specs=pl.BlockSpec((128, 128), lambda i, j: (i, j)),
          _explicit_indices=True,
      )(o_hbm_ref)

    with self.assertRaisesRegex(
        ValueError, 'All elements in the grid must be strictly positive'
    ):
      pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((256, 256), jnp.float32),
        out_specs=pl.BlockSpec(memory_space=pl.ANY),
      )()

  def test_pipeline_without_inputs(self):
    def kernel(o_hbm_ref):
      def body(step, o_ref):
        del step  # Unused.
        o_ref[...] = jnp.full(o_ref.shape, 42, dtype=o_ref.dtype)

      pltpu.emit_pipeline(
          body,
          grid=(4,),
          out_specs=pl.BlockSpec((8, 128), lambda i: (0, i)),
          _explicit_indices=True,
      )(o_hbm_ref)

    out = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((8, 512), jnp.int32),
        out_specs=pl.BlockSpec(memory_space=pl.ANY),
    )()
    np.testing.assert_allclose(out, jnp.full_like(out, 42))

  def test_hbm_output(self):
    @functools.partial(
        pl.pallas_call,
        out_shape=jax.ShapeDtypeStruct((8, 512), jnp.int32),
        in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
    )
    def kernel(x_hbm_ref, o_hbm_ref):
      @functools.partial(
          pltpu.emit_pipeline,
          grid=(4,),
          in_specs=pl.BlockSpec((8, 128), lambda i: (0, i)),
          out_specs=pl.BlockSpec(
              (8, 512), lambda i: (0, 0), memory_space=pltpu.HBM
          ),
          _explicit_indices=True,
      )
      def pipeline(step, x_ref, o_ref):
        i = step.index[0]
        pltpu.sync_copy(x_ref, o_ref.at[:, pl.ds(i * 128, 128)])

      pipeline(x_hbm_ref, o_hbm_ref)

    x = jnp.arange(8 * 512).reshape(8, 512)
    np.testing.assert_allclose(kernel(x), x)

  def test_hbm_block_spec_requires_hbm_source(self):
    @functools.partial(
        pl.pallas_call, out_shape=jax.ShapeDtypeStruct((8, 512), jnp.int32)
    )
    def kernel(o_ref):
      pltpu.emit_pipeline(
          lambda step, ref: pltpu.touch(ref),
          grid=(4,),
          out_specs=pl.BlockSpec(
              (8, 128), lambda i: (0, i), memory_space=pltpu.HBM
          ),
          _explicit_indices=True,
      )(o_ref)

    with self.assertRaisesRegex(
        ValueError, 'cannot request HBM block spec for a non-HBM source'
    ):
      kernel()

  @parameterized.parameters(False, True)
  def test_emit_pipeline_input_hbm_memory_space(self, no_pipelining):
    def pipeline_body(step, x_ref, y_ref, z_ref, o_ref, scratch_ref):
      del step  # Unused.
      pltpu.sync_copy(y_ref, o_ref)
      pltpu.sync_copy(z_ref, scratch_ref)
      o_ref[...] = o_ref[...] + x_ref[...] + 2 * scratch_ref[...]
      assert y_ref.shape == (8, 128) and y_ref.dtype == jnp.float32

    @pl.kernel(
        out_type=jax.ShapeDtypeStruct((8 * 8, 128), jnp.float32),
        mesh=pltpu.TensorCoreMesh(axis_name='core'),
        scratch_types=[pltpu.VMEM((8, 128), jnp.float32)],
    )
    def kernel(x_hbm_ref, y_hbm_ref, z_hbm_ref, o_hbm_ref, scratch_ref):
      pltpu.emit_pipeline(
          functools.partial(pipeline_body, scratch_ref=scratch_ref),
          grid=(8,),
          in_specs=[
              pl.BlockSpec((8, 128), lambda i: (i, 0)),
              pl.BlockSpec((8, 128), lambda i: (i, 0), memory_space=pltpu.HBM),
              pl.BlockSpec((None, 8, 128), lambda i: (i, 0, 0),
                           memory_space=pltpu.HBM),
          ],
          out_specs=pl.BlockSpec((8, 128), lambda i: (i, 0)),
          no_pipelining=no_pipelining,
          _explicit_indices=True,
      )(x_hbm_ref, y_hbm_ref, z_hbm_ref, o_hbm_ref)

    x = jnp.arange(8 * 8 * 128, dtype=jnp.float32).reshape((8 * 8, 128))
    y = jnp.arange(8 * 8 * 128, dtype=jnp.float32).reshape((8 * 8, 128))
    z = jnp.arange(8 * 8 * 128, dtype=jnp.float32).reshape((8, 8, 128))
    out = kernel(x, y, z)
    np.testing.assert_allclose(out, x + y + 2 * z.reshape((8 * 8, 128)))

  def test_emit_pipeline_filter_no_block_spec(self):
    test_self = self
    def pipeline_body(step, x_ref, y_ref, o_ref):
      del step  # Unused.
      test_self.assertIsNone(y_ref)
      o_ref[...] = x_ref[...] + 1

    @functools.partial(
        pl.pallas_call,
        out_shape=jax.ShapeDtypeStruct((8, 512), jnp.int32),
        in_specs=[pl.BlockSpec(memory_space=pltpu.HBM),
                  pl.BlockSpec(memory_space=pltpu.HBM)],
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
    )
    def kernel(x_hbm_ref, y_hbm_ref, o_hbm_ref):
      pltpu.emit_pipeline(
          pipeline_body,
          grid=(4,),
          in_specs=[pl.BlockSpec((8, 128), lambda i: (0, i)),
                    pl.no_block_spec],
          out_specs=pl.BlockSpec((8, 128), lambda i: (0, i)),
          _explicit_indices=True,
      )(x_hbm_ref, y_hbm_ref, o_hbm_ref)

    x = jnp.arange(8 * 512, dtype=jnp.int32).reshape(8, 512)
    y = jnp.zeros_like(x)
    out = kernel(x, y)
    np.testing.assert_allclose(out, x + 1)

  def test_emit_pipeline_with_allocations_filter_no_block_spec(self):
    test_self = self
    def pipeline_body(step, x_ref, y_ref, o_ref):
      del step  # Unused.
      test_self.assertIsNone(y_ref)
      o_ref[...] = x_ref[...] + 2

    @functools.partial(
        pl.pallas_call,
        out_shape=jax.ShapeDtypeStruct((8, 512), jnp.int32),
        in_specs=[pl.BlockSpec(memory_space=pltpu.HBM),
                  pl.BlockSpec(memory_space=pltpu.HBM)],
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
    )
    def kernel(x_hbm_ref, y_hbm_ref, o_hbm_ref):
      pipeline, make_allocs = pltpu.emit_pipeline_with_allocations(
          pipeline_body,
          grid=(4,),
          in_specs=[pl.BlockSpec((8, 128), lambda i: (0, i)),
                    pl.no_block_spec],
          out_specs=pl.BlockSpec((8, 128), lambda i: (0, i)),
          _explicit_indices=True,
      )
      @functools.partial(
          pl.run_scoped, allocs=make_allocs(x_hbm_ref, y_hbm_ref, o_hbm_ref)
      )
      def _(allocs):
        test_self.assertIsNone(allocs[1])
        return pipeline(x_hbm_ref, y_hbm_ref, o_hbm_ref, allocations=allocs)

    x = jnp.arange(8 * 512, dtype=jnp.int32).reshape(8, 512)
    y = jnp.zeros_like(x)
    out = kernel(x, y)
    np.testing.assert_allclose(out, x + 2)

  def test_emit_pipeline_correct_dma_effects(self):
    def pipeline_body(step, x_ref, y_ref, o_ref, scratch_ref):
      del step  # Unused.
      # make_async_remote_copy with src=x_ref (in_spec) and dst=scratch_ref.
      # Calling wait_send() on this descriptor swaps src and dst when lowering
      # to dma_wait_p. The emit_pipeline primitive checks that write effects
      # haven't been attached to the input buffer.
      @functools.partial(pl.run_scoped, sem=pltpu.SemaphoreType.DMA)
      def _(sem):
        desc = pltpu.make_async_remote_copy(
            x_ref, scratch_ref, send_sem=sem, recv_sem=sem, device_id=0
        )
        desc.wait_send()
      o_ref[...] = x_ref[...] + y_ref[...]

    @pl.kernel(
        out_type=jax.ShapeDtypeStruct((8 * 8, 128), jnp.float32),
        mesh=pltpu.TensorCoreMesh(axis_name='core'),
        scratch_types=[pltpu.VMEM((8, 128), jnp.float32)],
    )
    def kernel(x_hbm_ref, y_hbm_ref, o_hbm_ref, scratch_ref):
      pltpu.emit_pipeline(
          functools.partial(pipeline_body, scratch_ref=scratch_ref),
          grid=(8,),
          in_specs=[
              pl.BlockSpec((8, 128), lambda i: (i, 0)),
              pl.BlockSpec((8, 128), lambda i: (i, 0)),
          ],
          out_specs=pl.BlockSpec((8, 128), lambda i: (i, 0)),
          _explicit_indices=True,
      )(x_hbm_ref, y_hbm_ref, o_hbm_ref)

    x = jnp.zeros((8 * 8, 128), dtype=jnp.float32)
    y = jnp.zeros((8 * 8, 128), dtype=jnp.float32)
    # This will fail if a write effect is incorrectly attached to x_hbm_ref.
    jax.jit(kernel).trace(x, y)

  def test_trivial_windowing_elides_double_buffering(self):
    def pipeline_body(step, x_ref, y_ref, o_ref):
      del step  # Unused.
      o_ref[...] = x_ref[...] + y_ref[...]

    def kernel(x_hbm_ref, y_hbm_ref, o_hbm_ref):
      pltpu.emit_pipeline(
          pipeline_body,
          grid=(4, 1),
          in_specs=[
              pl.BlockSpec((8, 128), lambda i, j: (0, i)),
              pl.BlockSpec((8, 128), lambda i, j: (0, j)),
          ],
          out_specs=pl.BlockSpec((8, 128), lambda i, j: (0, i)),
          _explicit_indices=True,
      )(x_hbm_ref, y_hbm_ref, o_hbm_ref)

    x = jnp.arange(8 * 512, dtype=jnp.float32).reshape(8, 512)
    y = jnp.ones((8, 128), jnp.float32)
    out = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((8, 512), jnp.float32),
        in_specs=[
            pl.BlockSpec(memory_space=pl.ANY),
            pl.BlockSpec(memory_space=pl.ANY),
        ],
        out_specs=pl.BlockSpec(memory_space=pl.ANY),
    )(x, y)
    expected = x + jnp.tile(y, (1, 4))
    np.testing.assert_allclose(out, expected)

  def test_trivial_windowing_matched_vmem(self):
    def pipeline_body(step, x_ref, o_ref):
      del step  # Unused.
      o_ref[...] = x_ref[...]

    def kernel(x_hbm_ref, o_hbm_ref):
      @functools.partial(
          pl.run_scoped,
          x_vmem=pltpu.VMEM((8, 512), jnp.int32),
          o_vmem=pltpu.VMEM((8, 512), jnp.int32),
      )
      def _(x_vmem, o_vmem):
        pltpu.sync_copy(x_hbm_ref, x_vmem)
        pltpu.emit_pipeline(
            pipeline_body,
            grid=(4,),
            in_specs=pl.BlockSpec(
                (8, 512), lambda i: (0, 0), memory_space=pltpu.VMEM
            ),
            out_specs=pl.BlockSpec(
                (8, 512), lambda i: (0, 0), memory_space=pltpu.VMEM
            ),
            _explicit_indices=True,
        )(x_vmem, o_vmem)
        pltpu.sync_copy(o_vmem, o_hbm_ref)

    x = jnp.arange(8 * 512, dtype=jnp.int32).reshape(8, 512)
    out = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((8, 512), jnp.int32),
    )(x)
    np.testing.assert_allclose(out, x)

  def test_trivial_windowing_mismatched_input(self):
    def pipeline_body(step, x_ref, o_ref):
      del step  # Unused.
      o_ref[...] = x_ref[...]

    def kernel(x_hbm_ref, o_hbm_ref):
      @functools.partial(
          pl.run_scoped,
          o_vmem=pltpu.VMEM((3,), jnp.int32),
      )
      def _(o_vmem):
        pltpu.emit_pipeline(
            pipeline_body,
            grid=(1,),
            in_specs=pl.BlockSpec(
                (3,), lambda i: (0,), memory_space=pltpu.VMEM
            ),
            out_specs=pl.BlockSpec(
                (3,), lambda i: (0,), memory_space=pltpu.VMEM
            ),
            _explicit_indices=True,
        )(x_hbm_ref, o_vmem)
        pltpu.sync_copy(o_vmem, o_hbm_ref)

    x = jnp.array([1, 2, 3], dtype=jnp.int32)
    out = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((3,), jnp.int32),
    )(x)
    np.testing.assert_allclose(out, x)

  def test_trivial_windowing_mismatched_output(self):
    def pipeline_body(step, x_ref, o_ref):
      del step  # Unused.
      o_ref[...] = x_ref[...]

    def kernel(x_hbm_ref, o_hbm_ref):
      @functools.partial(
          pl.run_scoped,
          x_vmem=pltpu.VMEM((3,), jnp.int32),
      )
      def _(x_vmem):
        pltpu.sync_copy(x_hbm_ref, x_vmem)
        pltpu.emit_pipeline(
            pipeline_body,
            grid=(1,),
            in_specs=pl.BlockSpec(
                (3,), lambda i: (0,), memory_space=pltpu.VMEM
            ),
            out_specs=pl.BlockSpec(
                (3,), lambda i: (0,), memory_space=pltpu.VMEM
            ),
            _explicit_indices=True,
        )(x_vmem, o_hbm_ref)

    x = jnp.array([1, 2, 3], dtype=jnp.int32)
    out = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((3,), jnp.int32),
    )(x)
    np.testing.assert_allclose(out, x)

  def test_trivial_windowing_with_explicit_buffering(self):
    def pipeline_body(step, x_ref, o_ref):
      del step  # Unused.
      o_ref[...] = x_ref[...]

    def kernel(x_hbm_ref, o_hbm_ref):
      pltpu.emit_pipeline(
          pipeline_body,
          grid=(1,),
          in_specs=pl.BlockSpec(
              (8, 512), lambda i: (0, 0),
              pipeline_mode=pl.Buffered(buffer_count=2)
          ),
          out_specs=pl.BlockSpec((8, 512), lambda i: (0, 0)),
          _explicit_indices=True,
      )(x_hbm_ref, o_hbm_ref)

    x = jnp.arange(8 * 512, dtype=jnp.float32).reshape(8, 512)
    out = pl.pallas_call(
        kernel,
        in_specs=[
            pl.BlockSpec(memory_space=pl.ANY),
        ],
        out_specs=pl.BlockSpec(memory_space=pl.ANY),
        out_shape=jax.ShapeDtypeStruct((8, 512), jnp.float32),
    )(x)
    np.testing.assert_allclose(out, x)

  def test_prng_pallas_vs_pipeline(self):
    def kernel(key_ref, o_ref):
      o_ref[...] = jax.random.uniform(key_ref[...], shape=o_ref.shape)

    def pipeline_kernel(key_hbm, o_hbm):
      pltpu.emit_pipeline(
          lambda step, key_ref, o_ref: kernel(key_ref, o_ref),
          grid=(),
          in_specs=[pl.BlockSpec(memory_space=pltpu.SMEM)],
          out_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
          _explicit_indices=True,
      )(key_hbm, o_hbm)

    out_shape = jax.ShapeDtypeStruct((8, 128), jnp.float32)
    key = jax.random.key(0)
    p_key = pltpu.to_pallas_key(key)

    o_standard = pl.pallas_call(
        kernel,
        out_shape=out_shape,
        in_specs=[pl.BlockSpec(memory_space=pltpu.SMEM)],
        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
    )(p_key)

    o_pipeline = pl.pallas_call(
        pipeline_kernel,
        out_shape=out_shape,
        in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
    )(p_key)

    np.testing.assert_array_equal(o_standard, o_pipeline)

  def test_key_memory_space(self):
    def kernel(key_ref, o_ref):
      o_ref[...] = jax.random.uniform(key_ref[...], shape=o_ref.shape)

    def pipeline_kernel(key_hbm, o_hbm):
      pltpu.emit_pipeline(
          lambda step, key_ref, o_ref: kernel(key_ref, o_ref),
          grid=(),
          in_specs=[pl.BlockSpec(memory_space=pl.MemorySpace.KEY)],
          out_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
          _explicit_indices=True,
      )(key_hbm, o_hbm)

    out_shape = jax.ShapeDtypeStruct((8, 128), jnp.float32)
    key = jax.random.key(0)
    p_key = pltpu.to_pallas_key(key)

    o_standard = pl.pallas_call(
        kernel,
        out_shape=out_shape,
        in_specs=[pl.BlockSpec(memory_space=pltpu.SMEM)],
        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
    )(p_key)

    o_pipeline = pl.pallas_call(
        pipeline_kernel,
        out_shape=out_shape,
        in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
    )(p_key)

    np.testing.assert_array_equal(o_standard, o_pipeline)

  def test_squeezed_block_spec_has_correct_shape(self):
    def body(step, x_ref):
      del step  # Unused.
      self.assertEqual(x_ref.shape, (128, 64))

    x = jnp.zeros((1, 128, 64), jnp.float32)
    spec = pl.BlockSpec(
        (None, 128, 64),
        lambda b: (0, 0, 0),
        memory_space=pltpu.VMEM,
    )

    def run_kernel(x_ref, o_ref):
      pltpu.emit_pipeline(
          body,
          grid=(1,),
          in_specs=(spec,),
          _explicit_indices=True,
      )(x_ref)

    pl.pallas_call(
        run_kernel,
        out_shape=jax.ShapeDtypeStruct((1,), jnp.float32),
    )(x)

  def test_trivial_window_representation_strips_all_none_dimensions(
      self):
    def body(step, x_ref):
      del step  # Unused.
      self.assertEqual(x_ref.shape, (128, 64))

    x = jnp.zeros((1, 1, 128, 64), jnp.float32)
    spec = pl.BlockSpec(
        (None, None, 128, 64),
        lambda b: (0, 0, 0, 0),
        memory_space=pltpu.VMEM,
    )

    def run_kernel(x_ref, _):
      pltpu.emit_pipeline(
          body,
          grid=(1,),
          in_specs=(spec,),
          _explicit_indices=True,
      )(x_ref)

    pl.pallas_call(
        run_kernel,
        out_shape=jax.ShapeDtypeStruct((1,), jnp.float32),
    )(x)

  def test_unbuffered_vmem_output_flushes_to_hbm(self):
    def body(step, o_ref):
      del step  # Unused.
      o_ref[...] = jnp.ones((128, 64), jnp.float32)

    spec = pl.BlockSpec(
        (128, 64),
        lambda b: (0, 0),
        memory_space=pltpu.VMEM,
    )

    def run_kernel(o_ref):
      pltpu.emit_pipeline(
          body,
          grid=(1,),
          out_specs=(spec,),
          _explicit_indices=True,
      )(o_ref)

    out = pl.pallas_call(
        run_kernel,
        out_shape=jax.ShapeDtypeStruct((128, 64), jnp.float32),
    )()
    expected_out = jnp.ones((128, 64), jnp.float32)
    np.testing.assert_allclose(out, expected_out)

  @parameterized.product(no_pipelining=[False, True])
  def test_compute_slice_mixed_block_dims_vmem(self, no_pipelining):

    def body(step, x_ref, o_ref):
      del step  # Unused.
      o_ref[...] = x_ref[...] * 2 + 1

    def kernel(x_hbm_ref, o_hbm_ref, x_vmem_ref, o_vmem_ref):
      pltpu.sync_copy(x_hbm_ref, x_vmem_ref)
      pltpu.emit_pipeline(
          body,
          grid=(2, 2, 2),
          in_specs=pl.BlockSpec(
              (None, pl.Blocked(8), 256),
              lambda i, j, k: (i, j, k),
              memory_space=pltpu.VMEM,
          ),
          out_specs=pl.BlockSpec(
              (pl.Squeezed(), pl.Element(8), 256),
              lambda i, j, k: (i, j * 8, k),
              memory_space=pltpu.VMEM,
          ),
          no_pipelining=no_pipelining,
          _explicit_indices=True,
      )(x_vmem_ref, o_vmem_ref)
      pltpu.sync_copy(o_vmem_ref, o_hbm_ref)

    x = jnp.arange(2 * 16 * 512, dtype=jnp.int32).reshape(2, 16, 512)
    out = pl.pallas_call(
        kernel,
        out_shape=jax.typeof(x),
        in_specs=[pl.BlockSpec(memory_space=pl.ANY)],
        out_specs=pl.BlockSpec(memory_space=pl.ANY),
        scratch_shapes=dict(
            x_vmem_ref=pltpu.VMEM((2, 16, 512), jnp.int32),
            o_vmem_ref=pltpu.VMEM((2, 16, 512), jnp.int32),
        ),
    )(x)

    np.testing.assert_array_equal(out, x * 2 + 1)

  @parameterized.product(no_pipelining=[False, True])
  def test_compute_slice_bounded_slice_vmem(self, no_pipelining):
    test_self = self

    def body(step, x_ref, o_ref):
      del step  # Unused.
      # The BoundedSlice dim of the window ref should be statically sized (but
      # partially populated).
      test_self.assertEqual(x_ref.shape, (6, 8, 256))
      test_self.assertEqual(o_ref.shape, (6, 8, 256))
      o_ref[...] = x_ref[...] + 10

    def kernel(x_hbm_ref, o_hbm_ref, x_vmem_ref, o_vmem_ref):
      pltpu.sync_copy(x_hbm_ref, x_vmem_ref)
      pltpu.emit_pipeline(
          body,
          grid=(3, 2),
          in_specs=pl.BlockSpec(
              (pl.BoundedSlice(6), 8, 256),
              lambda i, j: (
                  pl.ds(i * 2, i + 3),
                  0,
                  j,
              ),
              memory_space=pltpu.VMEM,
          ),
          out_specs=pl.BlockSpec(
              (pl.BoundedSlice(6), 8, 256),
              lambda i, j: (
                  pl.ds(i * 2, i + 3),
                  0,
                  j,
              ),
              memory_space=pltpu.VMEM,
          ),
          no_pipelining=no_pipelining,
          _explicit_indices=True,
      )(x_vmem_ref, o_vmem_ref)
      pltpu.sync_copy(o_vmem_ref, o_hbm_ref)

    x = jnp.arange(16 * 8 * 512, dtype=jnp.int32).reshape(16, 8, 512)
    y = pl.pallas_call(
        kernel,
        out_shape=jax.typeof(x),
        in_specs=[pl.BlockSpec(memory_space=pl.ANY)],
        out_specs=pl.BlockSpec(memory_space=pl.ANY),
        scratch_shapes=dict(
            x_vmem_ref=pltpu.VMEM((16, 8, 512), jnp.int32),
            o_vmem_ref=pltpu.VMEM((16, 8, 512), jnp.int32),
        ),
    )(x)

    x = np.array(x)
    y = np.array(y)
    for i in range(3):
      for j in range(2):
        start = i * 2
        length = i + 3
        np.testing.assert_equal(
            y[start : start + length, :, j * 256 : (j + 1) * 256],
            x[start : start + length, :, j * 256 : (j + 1) * 256] + 10,
        )

  @parameterized.product(
      no_pipelining=[False, True],
      use_compiler_pipeline_emitter=[False, True],
  )
  def test_pipeline_matmul(self, no_pipelining, use_compiler_pipeline_emitter):
    if use_compiler_pipeline_emitter and (
        no_pipelining or not config.use_emit_pipeline_primitive.value
    ):
      self.skipTest('Unsupported with use_compiler_pipeline_emitter')
    k1, k2 = jax.random.split(jax.random.key(0))
    x = jax.random.uniform(k1, (512, 512))
    y = jax.random.uniform(k2, (512, 512))

    def matmul_pipeline(step, x_ref, y_ref, z_ref):
      @pl.when(step.index[2] == 0)
      def _():
        z_ref[...] = jnp.zeros(z_ref.shape, jnp.float32)

      z_ref[...] += x_ref[...] @ y_ref[...]

    def matmul_kernel(x_ref, y_ref, z_ref):
      pltpu.emit_pipeline(
          matmul_pipeline,
          grid=(4, 4, 4),
          in_specs=[
              pl.BlockSpec((128, 128), lambda i, j, k: (i, k)),
              pl.BlockSpec((128, 128), lambda i, j, k: (k, j)),
          ],
          out_specs=pl.BlockSpec((128, 128), lambda i, j, k: (i, j)),
          dimension_semantics=(
              pltpu.PARALLEL,
              pltpu.PARALLEL,
              pltpu.ARBITRARY,
          ),
          no_pipelining=no_pipelining,
          _explicit_indices=True,
      )(x_ref, y_ref, z_ref)

    if use_compiler_pipeline_emitter:
      z = pl.kernel(
          matmul_kernel,
          out_type=jax.ShapeDtypeStruct((512, 512), jnp.float32),
          mesh=pltpu.TensorCoreMesh(axis_name='core', num_cores=1),
          compiler_params=pltpu.CompilerParams(
              use_compiler_pipeline_emitter=True
          ),
      )
    else:
      z = pl.pallas_call(
          matmul_kernel,
          out_shape=jax.ShapeDtypeStruct((512, 512), jnp.float32),
          in_specs=[
              pl.BlockSpec(memory_space=pl.ANY),
              pl.BlockSpec(memory_space=pl.ANY),
          ],
          out_specs=pl.BlockSpec(memory_space=pl.ANY),
      )

    jax.block_until_ready(z(x, y))
    jax.block_until_ready(jnp.dot(x, y))

    out = jax.block_until_ready(z(x, y))
    expected_out = jax.block_until_ready(jnp.dot(x, y))

    np.testing.assert_allclose(out, expected_out, atol=5e-5)

  def test_unaligned_slice_hbm_3d(self):
    M, N = 32, 5  # not aligned with 128.

    def kernel(x_hbm, out_hbm):
      hbm_slice = x_hbm.at[0, :, :]
      pltpu.sync_copy(hbm_slice, out_hbm)

    x = jnp.arange(2 * M * N, dtype=jnp.float32).reshape(2, M, N)
    out = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((M, N), jnp.float32),
        grid=(),
    )(x)

    np.testing.assert_allclose(out, x[0])

  @parameterized.named_parameters(
      ('standard', (4,), 128, 2, False, (2, 128), 'first_buffer'),
      ('lookahead', (4,), 128, 2, True, (2, 128), 'first_buffer'),
      ('trivial_windowing', (1,), 512, 1, False, (512,), 'full'),
  )
  def test_prefetched_input(
      self,
      grid,
      block_size,
      buffer_count,
      use_lookahead,
      vmem_shape,
      vmem_slice_type,
  ):
    def pipeline_body(step, x_ref, o_ref):
      del step  # Unused.
      o_ref[...] = x_ref[...]

    if vmem_slice_type == 'first_buffer':
      vmem_slice_fn = lambda ref: ref.at[0]
    elif vmem_slice_type == 'full':
      vmem_slice_fn = lambda ref: ref
    else:
      raise ValueError(f'Unknown vmem_slice_type: {vmem_slice_type}')

    def prefetch_start(x_hbm_ref, x_vmem_ref, sem):
      pltpu.async_copy(
          x_hbm_ref.at[:block_size],
          vmem_slice_fn(x_vmem_ref),
          sem,
      )

    def prefetch_done(x_hbm_ref, x_vmem_ref, sem, x_vmem_out_ref):
      del x_vmem_out_ref  # alias to x_vmem_ref
      pltpu.make_async_copy(
          x_hbm_ref.at[:block_size],
          vmem_slice_fn(x_vmem_ref),
          sem,
      ).wait()

    def kernel(x_hbm_ref, x_prefetched_vmem, o_hbm_ref):
      pipeline, make_allocs = pltpu.emit_pipeline_with_allocations(
          pipeline_body,
          grid=grid,
          in_specs=[
              pl.BlockSpec(
                  (block_size,),
                  lambda i: (i,),
                  pipeline_mode=pl.Buffered(
                      buffer_count=buffer_count,
                      use_lookahead=use_lookahead,
                      prefetched_count=1,
                  ),
              )
          ],
          out_specs=[pl.BlockSpec((block_size,), lambda i: (i,))],
          _explicit_indices=True,
      )

      @functools.partial(
          pl.run_scoped, allocs=make_allocs(x_hbm_ref, o_hbm_ref)
      )
      def _(allocs):
        x_bref, o_bref = allocs
        allocs = (x_bref.with_window_ref(x_prefetched_vmem), o_bref)
        return pipeline(x_hbm_ref, o_hbm_ref, allocations=allocs)

    x = jnp.arange(512, dtype=jnp.float32)
    @jax.jit
    def run(x):
      prefetched, sem = pl.pallas_call(
          prefetch_start,
          in_specs=[
              pl.BlockSpec(memory_space=pltpu.HBM),
          ],
          out_specs=[
              pl.BlockSpec(memory_space=pltpu.VMEM),
              pl.BlockSpec(memory_space=pltpu.SEMAPHORE),
          ],
          out_shape=(
              pltpu.VMEM(vmem_shape, jnp.float32),
              pltpu.SemaphoreType.DMA,
          ),
      )(x)
      prefetched = pl.pallas_call(
          prefetch_done,
          in_specs=[
              pl.BlockSpec(memory_space=pltpu.HBM),
              pl.BlockSpec(memory_space=pltpu.VMEM),
              pl.BlockSpec(memory_space=pltpu.SEMAPHORE),
          ],
          out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
          out_shape=pltpu.VMEM(vmem_shape, jnp.float32),
          input_output_aliases={1: 0},
      )(x, prefetched, sem)

      out = pl.pallas_call(
          kernel,
          in_specs=[
              pl.BlockSpec(memory_space=pltpu.HBM),
              pl.BlockSpec(memory_space=pltpu.VMEM),
          ],
          out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
          out_shape=jax.ShapeDtypeStruct((512,), jnp.float32),
      )(x, prefetched)
      return out

    out = run(x)
    np.testing.assert_allclose(out, x)

  def test_prefetched_input_unbound_error(self):
    def pipeline_body(step, x_ref, o_ref):
      del step  # Unused.
      o_ref[...] = x_ref[...]

    def kernel(x_hbm_ref, o_hbm_ref):
      pipeline, make_allocs = pltpu.emit_pipeline_with_allocations(
          pipeline_body,
          grid=(4,),
          in_specs=[
              pl.BlockSpec(
                  (128,),
                  lambda i: (i,),
                  pipeline_mode=pl.Buffered(
                      buffer_count=2,
                      prefetched_count=1,
                  ),
              )
          ],
          out_specs=[pl.BlockSpec((128,), lambda i: (i,))],
          _explicit_indices=True,
      )

      @functools.partial(
          pl.run_scoped, allocs=make_allocs(x_hbm_ref, o_hbm_ref)
      )
      def _(allocs):
        # Purposely do not bind window_ref using with_window_ref!
        return pipeline(x_hbm_ref, o_hbm_ref, allocations=allocs)

    x = jnp.arange(512, dtype=jnp.float32)

    @jax.jit
    def run(x):
      return pl.pallas_call(
          kernel,
          in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
          out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
          out_shape=jax.ShapeDtypeStruct((512,), jnp.float32),
      )(x)

    with self.assertRaisesRegex(
        ValueError, 'Expected external window buffer to be bound for prefetched input'
    ):
      run(x)

  @parameterized.product(use_compiler_pipeline_emitter=[False, True])
  @jtu.ignore_warning(category=DeprecationWarning)
  def test_static_num_programs_in_index_map_and_body(
      self, use_compiler_pipeline_emitter
  ):
    if deprecations.is_accelerated('jax-pallas-tpu-emit-pipeline-indices'):
      self.skipTest('Implicit pipeline indices are disallowed.')
    if (
        use_compiler_pipeline_emitter
        and not config.use_emit_pipeline_primitive.value
    ):
      self.skipTest('Requires jax_use_emit_pipeline_primitive')

    def index_map(i):
      n = pl.num_programs(0)
      self.assertIsInstance(n, int)
      return (n - 1 - i,)

    def body(x_ref, o_ref):
      n = pl.num_programs(0)
      self.assertIsInstance(n, int)
      o_ref[...] = x_ref[...] + jnp.float32(n)

    def kernel(x_hbm_ref, o_hbm_ref):
      pltpu.emit_pipeline(
          body,
          grid=(4,),
          in_specs=[pl.BlockSpec((128,), index_map)],
          out_specs=[pl.BlockSpec((128,), lambda i: (i,))],
          _explicit_indices=False,
      )(x_hbm_ref, o_hbm_ref)

    x = jnp.arange(512, dtype=jnp.float32)
    if use_compiler_pipeline_emitter:
      out = pl.kernel(
          kernel,
          out_type=jax.ShapeDtypeStruct((512,), jnp.float32),
          mesh=pltpu.TensorCoreMesh(axis_name='core', num_cores=1),
          compiler_params=pltpu.CompilerParams(
              use_compiler_pipeline_emitter=True
          ),
      )(x)
    else:
      out = pl.pallas_call(
          kernel,
          in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
          out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
          out_shape=jax.ShapeDtypeStruct((512,), jnp.float32),
      )(x)
    expected = x.reshape(4, 128)[::-1].reshape(512) + 4.0
    np.testing.assert_allclose(out, expected)

  @parameterized.product(use_compiler_pipeline_emitter=[False, True])
  def test_pipeline_scratches(self, use_compiler_pipeline_emitter):
    if (
        use_compiler_pipeline_emitter
        and not config.use_emit_pipeline_primitive.value
    ):
      self.skipTest('Requires jax_use_emit_pipeline_primitive')

    def pipeline_body(step, x_ref, o_ref, scratch_ref):
      del step  # Unused.
      scratch_ref[...] = x_ref[...] + 1.0
      o_ref[...] = scratch_ref[...] * 2.0

    def kernel(x_hbm_ref, o_hbm_ref, scratch_ref):
      pltpu.emit_pipeline(
          pipeline_body,
          grid=(4,),
          in_specs=[pl.BlockSpec((128,), lambda i: (i,))],
          out_specs=[pl.BlockSpec((128,), lambda i: (i,))],
          _explicit_indices=True,
      )(x_hbm_ref, o_hbm_ref, scratches=[scratch_ref])

    x = jnp.arange(512, dtype=jnp.float32)
    if use_compiler_pipeline_emitter:
      out = pl.kernel(
          kernel,
          out_type=jax.ShapeDtypeStruct((512,), jnp.float32),
          scratch_types=[pltpu.VMEM((128,), jnp.float32)],
          mesh=pltpu.TensorCoreMesh(axis_name='core', num_cores=1),
          compiler_params=pltpu.CompilerParams(
              use_compiler_pipeline_emitter=True
          ),
      )(x)
    else:
      out = pl.pallas_call(
          kernel,
          in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
          out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
          out_shape=jax.ShapeDtypeStruct((512,), jnp.float32),
          scratch_shapes=[pltpu.VMEM((128,), jnp.float32)],
      )(x)
    np.testing.assert_allclose(out, (x + 1.0) * 2.0)

  @parameterized.product(use_compiler_pipeline_emitter=[False, True])
  def test_pipeline_local_index(self, use_compiler_pipeline_emitter):
    if (
        use_compiler_pipeline_emitter
        and not config.use_emit_pipeline_primitive.value
    ):
      self.skipTest('Requires jax_use_emit_pipeline_primitive')

    def body(step, o_ref):
      o_ref[...] = jnp.broadcast_to(step.local_index, o_ref.shape)

    @pl.kernel(
        out_type=jax.ShapeDtypeStruct((16, 384), jnp.int32),
        mesh=pltpu.TensorCoreMesh(axis_name='core', num_cores=1),
        compiler_params=pltpu.CompilerParams(
            use_compiler_pipeline_emitter=use_compiler_pipeline_emitter
        ),
    )
    def kernel(o_ref):
      pltpu.emit_pipeline(
          body,
          grid=(2, 3),
          out_specs=[pl.BlockSpec((8, 128), lambda i, j: (i, j))],
          _explicit_indices=True,
      )(o_ref)

    expected = np.arange(6).reshape(2, 3).repeat(8, axis=0).repeat(128, axis=1)
    np.testing.assert_array_equal(kernel(), expected)

  @jtu.thread_unsafe_test()
  def test_compiler_pipeline_emitter_lowering(self):
    if not config.use_emit_pipeline_primitive.value:
      self.skipTest('Requires jax_use_emit_pipeline_primitive')

    def body(step, o_ref):
      del step  # Unused.
      o_ref[...] = jnp.zeros_like(o_ref)

    @pl.kernel(
        out_type=jax.ShapeDtypeStruct((16, 384), jnp.float32),
        mesh=pltpu.TensorCoreMesh(axis_name='core', num_cores=1),
        compiler_params=pltpu.CompilerParams(
            use_compiler_pipeline_emitter=True
        ),
        debug=True,
    )
    def kernel(o_ref):
      pltpu.emit_pipeline(
          body,
          grid=(2, 3),
          out_specs=[pl.BlockSpec((8, 128), lambda i, j: (i, j))],
          _explicit_indices=True,
      )(o_ref)

    with jtu.capture_stdout() as get_output:
      kernel()

    module = get_output()
    self.assertIn('iteration_bounds = array<i64: 2, 3>', module)
    self.assertIn('window_bounds = array<i64: 8, 128>', module)
    self.assertNotIn('scf.for', module)

  @parameterized.product(
      ref_memory_space=[pl.ANY, pltpu.HBM],
      has_explicit_out=[True, False],
      use_compiler_pipeline_emitter=[False, True],
  )
  def test_mutated_new_ref_discharged_alias(
      self, ref_memory_space, has_explicit_out, use_compiler_pipeline_emitter
  ):
    if (
        use_compiler_pipeline_emitter
        and not config.use_emit_pipeline_primitive.value
    ):
      self.skipTest('Requires jax_use_emit_pipeline_primitive')
    shape = (16, 128)
    block_shape = (8, 128)
    spec = pl.BlockSpec(
        block_shape, lambda i: (i, 0), memory_space=pltpu.VMEM
    )

    def kernel(dst_ref, src_ref, *rest, scratch_ref):
      def body(step, d_ref, s_ref, *o_refs):
        i = step.index[0]
        scratch_ref[...] = s_ref[...] * 2.0
        pltpu.sync_copy(scratch_ref, d_ref.at[pl.ds(i * 8, 8), :])
        if o_refs:
          o_refs[0][...] = s_ref[...] + 3.0

      pltpu.emit_pipeline(
          body,
          grid=(2,),
          in_specs=[pl.BlockSpec(memory_space=ref_memory_space), spec],
          out_specs=[spec] if has_explicit_out else [],
          _explicit_indices=True,
      )(dst_ref, src_ref, *rest)

    @jax.jit
    def f(dst, src):
      dst_ref = jax.new_ref(dst)
      out = pl.kernel(
          kernel,
          out_type=jax.ShapeDtypeStruct(shape, jnp.float32)
          if has_explicit_out
          else (),
          scratch_types={'scratch_ref': pltpu.VMEM(block_shape, jnp.float32)},
          mesh=pltpu.TensorCoreMesh(axis_name='core', num_cores=1),
          compiler_params=pltpu.CompilerParams(
              use_compiler_pipeline_emitter=use_compiler_pipeline_emitter
          ),
      )(dst_ref, src)
      return jax.freeze(dst_ref), out

    dst = jnp.zeros(shape, jnp.float32)
    src = jnp.arange(16 * 128, dtype=jnp.float32).reshape(shape)
    with config.enable_checks(True):
      updated_dst, out = f(dst, src)
    np.testing.assert_allclose(updated_dst, src * 2.0)
    if has_explicit_out:
      np.testing.assert_allclose(out, src + 3.0)

  @parameterized.product(
      use_compiler_pipeline_emitter=[False, True],
      wait_vmem_as_any=[False, True],
  )
  def test_boundary_vmem_smem_semaphore_refs(
      self, use_compiler_pipeline_emitter, wait_vmem_as_any
  ):
    if (
        use_compiler_pipeline_emitter
        and not config.use_emit_pipeline_primitive.value
    ):
      self.skipTest('Requires jax_use_emit_pipeline_primitive')
    shape = (8, 128)
    any_spec = pl.BlockSpec(memory_space=pl.ANY)
    vmem_spec = pl.BlockSpec(memory_space=pltpu.VMEM)
    smem_spec = pl.BlockSpec(memory_space=pltpu.SMEM)
    sem_spec = pl.BlockSpec(memory_space=pltpu.SEMAPHORE)
    mesh = pltpu.TensorCoreMesh(axis_name='core', num_cores=1)
    compiler_params = pltpu.CompilerParams(
        use_compiler_pipeline_emitter=use_compiler_pipeline_emitter
    )

    def start_body(step, d_ref, s_ref, sc_ref, t_ref, sem_r, smem_out_r):
      del step
      t_ref[...] = s_ref[...] + sc_ref[0]
      smem_out_r[0] = sc_ref[0]
      pltpu.make_async_copy(t_ref, d_ref, sem_r).start()

    def wait_body(step, d_ref, t_ref, sem_r, smem_in_r):
      del step
      pltpu.touch(d_ref)
      pltpu.touch(smem_in_r)
      pltpu.make_async_copy(t_ref, t_ref, sem_r).wait()

    @jax.jit
    def f(dst, src, scale):
      dst_ref = jax.new_ref(dst)
      scale_ref = jax.new_ref(scale, memory_space=pltpu.SMEM)
      tile, sem, smem_out = pl.kernel(
          pltpu.emit_pipeline(
              start_body,
              grid=(1,),
              in_specs=[any_spec, vmem_spec, smem_spec],
              out_specs=[vmem_spec, sem_spec, smem_spec],
              _explicit_indices=True,
          ),
          out_type=(
              pltpu.VMEM(shape, jnp.float32),
              pltpu.SemaphoreType.DMA,
              pltpu.SMEM((1,), jnp.float32),
          ),
          mesh=mesh,
          compiler_params=compiler_params,
      )(dst_ref, src, scale_ref)
      tile_ref = jax.new_ref(tile, memory_space=pltpu.VMEM @ mesh)
      sem_ref = jax.new_ref(sem, memory_space=pltpu.SEMAPHORE)
      smem_in_ref = jax.new_ref(smem_out, memory_space=pltpu.SMEM)
      pl.kernel(
          pltpu.emit_pipeline(
              wait_body,
              grid=(1,),
              in_specs=[
                  any_spec,
                  any_spec if wait_vmem_as_any else vmem_spec,
                  sem_spec,
                  any_spec if wait_vmem_as_any else smem_spec,
              ],
              _explicit_indices=True,
          ),
          mesh=mesh,
          compiler_params=compiler_params,
      )(dst_ref, tile_ref, sem_ref, smem_in_ref)
      return jax.freeze(dst_ref)

    dst = jnp.zeros(shape, jnp.float32)
    src = jnp.arange(8 * 128, dtype=jnp.float32).reshape(shape)
    scale = jnp.array([7.0], dtype=jnp.float32)
    np.testing.assert_allclose(f(dst, src, scale), src + 7.0)

  def test_compiler_pipeline_emitter_validation_errors(self):
    if not config.use_emit_pipeline_primitive.value:
      self.skipTest('Requires jax_use_emit_pipeline_primitive')
    mesh = pltpu.TensorCoreMesh(axis_name='core', num_cores=1)
    compiler_params = pltpu.CompilerParams(use_compiler_pipeline_emitter=True)

    def run_pipeline(
        body,
        *,
        x=None,
        x_memory_space=None,
        grid=(1,),
        in_specs=(),
        out_specs=(),
        out_type=(),
    ):
      @jax.jit
      def f(*xs):
        refs = (
            (jax.new_ref(xs[0], memory_space=x_memory_space),) if xs else ()
        )
        out = pl.kernel(
            pltpu.emit_pipeline(
                body,
                grid=grid,
                in_specs=in_specs,
                out_specs=out_specs,
                _explicit_indices=True,
            ),
            out_type=out_type,
            mesh=mesh,
            compiler_params=compiler_params,
        )(*refs)
        return out, *(jax.freeze(r) for r in refs)

      return f(x) if x is not None else f()

    def copy_body(step, x_r, o_r):
      del step
      o_r[...] = x_r[...]

    arr = jnp.ones((8, 128), jnp.float32)
    # Boundary memory space mismatch and unsupported space (CMEM).
    for ref_ms, spec_ms in ((pltpu.VMEM, pltpu.SMEM), (pltpu.CMEM, pltpu.CMEM)):
      with self.assertRaisesRegex(
          ValueError, 'Unsupported kernel/BlockSpec memory space pair'
      ):
        run_pipeline(
            copy_body,
            x=arr,
            x_memory_space=ref_ms,
            in_specs=[pl.BlockSpec(memory_space=spec_ms)],
            out_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
            out_type=jax.ShapeDtypeStruct((8, 128), jnp.float32),
        )

    # Non-trivial windows on SEMAPHORE and SMEM outputs.
    def sem_body(step, sem_r):
      del step
      pltpu.touch(sem_r)

    def smem_out_body(step, o_r):
      del step
      o_r[0] = 1.0

    for body, ms, out_type in (
        (sem_body, pltpu.SEMAPHORE, pltpu.SemaphoreType.DMA((2,))),
        (smem_out_body, pltpu.SMEM, pltpu.SMEM((2,), jnp.float32)),
    ):
      with self.assertRaisesRegex(
          ValueError, 'Non-trivial or padded windows are not supported'
      ):
        run_pipeline(
            body,
            grid=(2,),
            out_specs=[pl.BlockSpec((1,), lambda i: (i,), memory_space=ms)],
            out_type=out_type,
        )

    def mutate_body(step, x_r):
      del step
      x_r[...] = x_r[...] + 1.0

    def accum_body(step, x_r):
      del step
      state_primitives.ref_addupdate(x_r, (), jnp.ones_like(x_r))

    # Mutated staged input (ANY ref with VMEM BlockSpec).
    def mutate_and_copy_body(step, x_r, o_r):
      del step
      x_r[...] = x_r[...] + 1.0
      o_r[...] = x_r[...]

    with self.assertRaisesRegex(
        ValueError, 'Mutated input Refs with use_compiler_pipeline_emitter'
    ):
      run_pipeline(
          mutate_and_copy_body,
          x=arr,
          in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
          out_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
          out_type=jax.ShapeDtypeStruct((8, 128), jnp.float32),
      )

    # Mutated windowed and padded VMEM refs (also exercises AccumEffect).
    for body, x_in, grid, block_spec in (
        (
            mutate_body,
            jnp.ones((16, 256), jnp.float32),
            (2,),
            pl.BlockSpec(
                (16, 128), lambda i: (0, i), memory_space=pltpu.VMEM
            ),
        ),
        (
            accum_body,
            arr,
            (1,),
            pl.BlockSpec(
                (pl.Element(8, padding=(1, 1)), pl.Element(128)),
                lambda i: (0, 0),
                memory_space=pltpu.VMEM,
            ),
        ),
    ):
      with self.assertRaisesRegex(
          ValueError, 'Non-trivial or padded windows are not supported'
      ):
        run_pipeline(
            body,
            x=x_in,
            x_memory_space=pltpu.VMEM,
            grid=grid,
            in_specs=[block_spec],
        )

  def test_allocations_rebind_closed_over_tracer(self):
    def pipeline_body(step, x_ref, o_ref):
      del step  # Unused.
      o_ref[...] = x_ref[...] + 1.0

    def kernel(offset_smem_ref, x_hbm_ref, o_hbm_ref):
      base = offset_smem_ref[0]
      in_spec = pl.BlockSpec((128,), lambda i: (base + i,))
      out_spec = pl.BlockSpec((128,), lambda i: (i,))
      pipeline, make_allocs = pltpu.emit_pipeline_with_allocations(
          pipeline_body,
          grid=(2,),
          in_specs=[in_spec],
          out_specs=[out_spec],
          _explicit_indices=True,
      )
      pl.run_scoped(
          lambda allocs: pipeline(x_hbm_ref, o_hbm_ref, allocations=allocs),
          make_allocs(x_hbm_ref, o_hbm_ref),
      )

    x = jnp.arange(512, dtype=jnp.float32)
    offset = jnp.array([2], dtype=jnp.int32)
    out = pl.pallas_call(
        kernel,
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.SMEM),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ],
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
        out_shape=jax.ShapeDtypeStruct((256,), jnp.float32),
    )(offset, x)
    np.testing.assert_allclose(out, x[256:] + 1.0)

  def test_input_window_write_effect(self):
    def pipeline_body(step, x_ref, o_ref):
      del step  # Unused.
      x_ref[...] = x_ref[...] + 1.0
      o_ref[...] = x_ref[...] * 2.0

    def kernel(x_hbm_ref, o_hbm_ref):
      pltpu.emit_pipeline(
          pipeline_body,
          grid=(4,),
          in_specs=[pl.BlockSpec((128,), lambda i: (i,))],
          out_specs=[pl.BlockSpec((128,), lambda i: (i,))],
          _explicit_indices=True,
      )(x_hbm_ref, o_hbm_ref)

    x = jnp.arange(512, dtype=jnp.float32)
    out = pl.pallas_call(
        kernel,
        in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
        out_shape=jax.ShapeDtypeStruct((512,), jnp.float32),
    )(x)
    np.testing.assert_allclose(out, (x + 1.0) * 2.0)

  def test_allocations_without_specs_reordered(self):
    # The body receives its window views in the caller's `args` order.
    def pipeline_body(step, o_ref, x_ref):
      del step  # Unused.
      o_ref[...] = x_ref[...] + 3.0

    def kernel(x_hbm_ref, o_hbm_ref):
      spec = pl.BlockSpec((128,), lambda i: (i,))
      allocs = (
          pltpu.BufferedRef.output(spec, jnp.float32),
          pltpu.BufferedRef.input(spec, jnp.float32),
      )
      pl.run_scoped(
          lambda a: pltpu.emit_pipeline(
              pipeline_body,
              grid=(4,),
              _explicit_indices=True,
          )(o_hbm_ref, x_hbm_ref, allocations=a),
          allocs,
      )

    x = jnp.arange(512, dtype=jnp.float32)
    out = pl.pallas_call(
        kernel,
        in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
        out_shape=jax.ShapeDtypeStruct((512,), jnp.float32),
    )(x)
    np.testing.assert_allclose(out, x + 3.0)

  def test_custom_buffered_ref_pytree_window_view(self):
    @jax.tree_util.register_dataclass
    @dataclasses.dataclass(frozen=True)
    class ReshapedView:
      base_ref: Any

      def __getitem__(self, idx):
        del idx
        return self.base_ref[...].reshape((2, 4, 128))

    @jax.tree_util.register_dataclass
    @dataclasses.dataclass(frozen=True)
    class CustomReshapeBufferedRef(pltpu.BufferedRef):

      @property
      def current_ref(self):
        return ReshapedView(super().current_ref)

    def pipeline_body(step, x_view, o_ref):
      del step  # Unused.
      val = x_view[...]
      assert val.shape == (2, 4, 128)
      o_ref[...] = val.reshape((8, 128)) + 5.0

    def kernel(x_hbm_ref, o_hbm_ref):
      dma_spec = pl.BlockSpec((8, 128), lambda i: (i, 0))
      logical_in_spec = pl.BlockSpec((2, 4, 128), lambda i: (i, 0, 0))
      allocs = (
          CustomReshapeBufferedRef.input(dma_spec, jnp.float32),
          pltpu.BufferedRef.output(dma_spec, jnp.float32),
      )
      pl.run_scoped(
          lambda a: pltpu.emit_pipeline(
              pipeline_body,
              grid=(2,),
              in_specs=[logical_in_spec],
              out_specs=[dma_spec],
              _explicit_indices=True,
          )(x_hbm_ref, o_hbm_ref, allocations=a),
          allocs,
      )

    x = jnp.arange(16 * 128, dtype=jnp.float32).reshape((16, 128))
    out = pl.pallas_call(
        kernel,
        in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
        out_shape=jax.ShapeDtypeStruct((16, 128), jnp.float32),
    )(x)
    np.testing.assert_allclose(out, x + 5.0)

  @parameterized.parameters(False, True)
  def test_custom_buffered_ref_multi_ref_operand(self, with_specs):
    # `GatherBlocksRef` copies its blocks from a `(table, block_ids)` operand.
    def pipeline_body(step, x_ref, o_ref):
      del step  # Unused.
      o_ref[...] = x_ref[...] + 1.0

    def kernel(block_ids_ref, table_hbm_ref, o_hbm_ref):
      spec = pl.BlockSpec((8, 128), lambda i: (i, 0))
      specs = dict(in_specs=[spec], out_specs=[spec]) if with_specs else {}
      allocs = (
          GatherBlocksRef.input(spec, jnp.float32),
          pltpu.BufferedRef.output(spec, jnp.float32),
      )
      pl.run_scoped(
          lambda a: pltpu.emit_pipeline(
              pipeline_body, grid=(4,), _explicit_indices=True, **specs
          )((table_hbm_ref, block_ids_ref), o_hbm_ref, allocations=a),
          allocs,
      )

    block_ids = jnp.array([3, 0, 5, 1], dtype=jnp.int32)
    table = jnp.arange(6 * 8 * 128, dtype=jnp.float32).reshape((6 * 8, 128))
    out = pl.pallas_call(
        kernel,
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.SMEM),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ],
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
        out_shape=jax.ShapeDtypeStruct((4 * 8, 128), jnp.float32),
    )(block_ids, table)
    expected = table.reshape((6, 8, 128))[block_ids].reshape((4 * 8, 128))
    np.testing.assert_array_equal(out, expected + 1.0)


# TODO(slebedev): Remove once implicit pipeline indices are removed.
class EmitPipelineImplicitIndicesDeprecationTest(jtu.JaxTestCase):

  def setUp(self):
    if not jtu.is_device_tpu_at_least(4):
      self.skipTest('Only works with TPU v4+')
    super().setUp()

  def test_warn_once_at_caller(self):
    mesh = pltpu.TensorCoreMesh(axis_name='core', num_cores=1)
    for emit_fn in (
        pltpu.emit_pipeline,
        functools.partial(pltpu.emit_pipeline, _explicit_indices=False),
        pltpu.emit_pipeline_with_allocations,
        functools.partial(pltpu.emit_pipeline_with_async_prefetch, mesh=mesh),
    ):
      with config.pallas_tpu_pipeline_explicit_indices(False):
        if deprecations.is_accelerated('jax-pallas-tpu-emit-pipeline-indices'):
          with self.assertRaisesRegex(ValueError, 'deprecated'):
            emit_fn(lambda x_ref, o_ref: None, grid=(2,))
        else:
          with test_warning_util.record_warnings() as caught:
            emit_fn(lambda x_ref, o_ref: None, grid=(2,))
          self.assertEqual(
              [w.filename for w in caught if w.category is DeprecationWarning],
              [__file__],
          )

  def test_explicit_indices_flag(self):
    def make_kernel(explicit_indices=None):
      @pl.kernel(
          out_type=jax.ShapeDtypeStruct((16, 128), jnp.float32),
          mesh=pltpu.TensorCoreMesh(axis_name='core', num_cores=1),
      )
      def kernel(x_hbm, o_hbm):
        spec = pl.BlockSpec((8, 128), lambda i: (i, 0))
        pltpu.emit_pipeline(
            lambda x_vmem, o_vmem: None,
            grid=(2,),
            in_specs=(spec,),
            out_specs=(spec,),
            _explicit_indices=explicit_indices,
        )(x_hbm, o_hbm)

      return kernel

    x = jnp.zeros((16, 128), jnp.float32)
    with config.pallas_tpu_pipeline_explicit_indices(True):
      with self.assertRaises(TypeError) as cm:
        make_kernel()(x)
      notes = ''.join(cm.exception.__notes__)
      self.assertIn('PipelineStep', notes)
      if deprecations.is_accelerated('jax-pallas-tpu-emit-pipeline-indices'):
        self.assertNotIn('_explicit_indices=False', notes)
      else:
        self.assertIn('_explicit_indices=False', notes)

      with self.assertDeprecationWarnsOrRaises(
          'jax-pallas-tpu-emit-pipeline-indices', 'deprecated'
      ):
        make_kernel(explicit_indices=False)(x)


@jtu.with_config(jax_pallas_poison_buffers=True)
class PallasCallPipelinePoisonTest(jtu.JaxTestCase):

  def setUp(self):
    if not jtu.is_device_tpu():
      self.skipTest('Only works on TPU')
    super().setUp()

  @parameterized.product(
      dtype=[jnp.float32, jnp.int32, jnp.int8, jnp.float8_e4m3fn],
      no_pipelining=[False, True])
  def test_poison_buffers(self, dtype, no_pipelining):
    def pipeline_body(step, x_ref, o_ref):
      del step  # Unused.
      o_ref[:4, :] = x_ref[:4, :]

    @pl.kernel(
        out_type=jax.ShapeDtypeStruct((8, 128), dtype),
        mesh=pltpu.TensorCoreMesh(axis_name='core'),
    )
    def kernel(x_hbm_ref, o_hbm_ref):
      pltpu.emit_pipeline(
          pipeline_body,
          grid=(1,),
          in_specs=pl.BlockSpec((8, 128), lambda i: (0, 0)),
          out_specs=pl.BlockSpec((8, 128), lambda i: (0, 0)),
          no_pipelining=no_pipelining,
          _explicit_indices=True,
      )(x_hbm_ref, o_hbm_ref)

    x = jnp.ones((8, 128), dtype=dtype)
    out = kernel(x)

    # First half should be 1s (copied from x)
    np.testing.assert_allclose(
        out[:4, :].astype(jnp.float32), x[:4, :].astype(jnp.float32)
    )

    # Second half should be poisoned
    if jnp.issubdtype(dtype, jnp.floating):
      self.assertTrue(np.isnan(out[4:, :].astype(jnp.float32)).all())
    else:
      expected_poison = jnp.iinfo(dtype).min
      np.testing.assert_array_equal(
          out[4:, :].astype(jnp.int32), expected_poison
      )


class PallasCallMultipleBufferedPipelineTest(jtu.JaxTestCase):

  def setUp(self):
    if not jtu.is_device_tpu_at_least(4):
      self.skipTest('Only works with TPU v4+')
    super().setUp()

  @parameterized.product(
      in_buffer_count=[2, 4],
      out_buffer_count=[2, 3, 4],
  )
  def test_copy(self, in_buffer_count, out_buffer_count):
    x = jnp.reshape(jnp.arange(512 * 512), (512, 512))
    def copy_kernel(x_hbm_ref, o_hbm_ref):
      def inner_kernel(step, x_ref, o_ref):
        del step  # Unused.
        o_ref[...] = x_ref[...]
      pltpu.emit_pipeline(
          inner_kernel,
          grid=(4, 4),
          in_specs=[
              pl.BlockSpec((128, 128), lambda i, j: (i, j),
                pipeline_mode=pl.Buffered(buffer_count=in_buffer_count)),
          ],
          out_specs=pl.BlockSpec((128, 128), lambda i, j: (i, j),
            pipeline_mode=pl.Buffered(buffer_count=out_buffer_count)),
          _explicit_indices=True,
      )(x_hbm_ref, o_hbm_ref)
    fn = pl.pallas_call(
        copy_kernel,
        out_shape=jax.ShapeDtypeStruct.like(x),
        in_specs=[
            pl.BlockSpec(memory_space=pl.ANY),
        ],
        out_specs=pl.BlockSpec(memory_space=pl.ANY),
    )
    result = fn(x)
    np.testing.assert_allclose(result, x)

  def test_mixed_output_buffer_counts(self):
    x = jnp.reshape(jnp.arange(512 * 512, dtype=jnp.float32), (512, 512))

    @pl.kernel(
        out_type=(jax.ShapeDtypeStruct.like(x), jax.ShapeDtypeStruct.like(x)),
        mesh=pltpu.TensorCoreMesh(axis_name='core'),
    )
    def copy_kernel(x_hbm_ref, o1_hbm_ref, o2_hbm_ref):
      def inner_kernel(step, x_ref, o1_ref, o2_ref):
        del step  # Unused.
        o1_ref[...] = x_ref[...] + 1.0
        o2_ref[...] = x_ref[...] + 2.0
      pltpu.emit_pipeline(
          inner_kernel,
          grid=(4, 4),
          core_axis_name='core',
          dimension_semantics=(pltpu.PARALLEL, pltpu.PARALLEL),
          in_specs=[
              pl.BlockSpec((128, 128), lambda i, j: (i, j),
                pipeline_mode=pl.Buffered(buffer_count=2)),
          ],
          out_specs=[
              pl.BlockSpec((128, 128), lambda i, j: (i, j),
                pipeline_mode=pl.Buffered(buffer_count=2)),
              pl.BlockSpec((128, 128), lambda i, j: (i, j),
                pipeline_mode=pl.Buffered(buffer_count=4)),
          ],
          _explicit_indices=True,
      )(x_hbm_ref, o1_hbm_ref, o2_hbm_ref)

    res1, res2 = copy_kernel(x)
    np.testing.assert_allclose(res1, x + 1.0)
    np.testing.assert_allclose(res2, x + 2.0)

  def test_buffer_counts_come_from_the_allocations(self):
    # The pipeline must take its lookahead depth from the allocations: the
    # block specs are absent here, so deriving it from them would under-size
    # the scheduler's grid index lookahead.
    x = jnp.reshape(jnp.arange(512 * 512, dtype=jnp.float32), (512, 512))
    spec = pl.BlockSpec((128, 128), lambda i, j: (i, j))
    allocs = [
        pltpu.BufferedRef.input(spec, jnp.float32, buffer_count=4),
        pltpu.BufferedRef.output(spec, jnp.float32, buffer_count=4),
    ]

    @pl.kernel(
        out_type=jax.ShapeDtypeStruct.like(x),
        mesh=pltpu.TensorCoreMesh(axis_name='core'),
        scratch_types=allocs,
    )
    def add_kernel(x_hbm_ref, o_hbm_ref, x_bref, o_bref):
      def inner_kernel(step, x_ref, o_ref):
        del step  # Unused.
        o_ref[...] = x_ref[...] + 1.0

      pltpu.emit_pipeline(
          inner_kernel,
          grid=(4, 4),
          core_axis_name='core',
          dimension_semantics=(pltpu.PARALLEL, pltpu.PARALLEL),
          _explicit_indices=True,
      )(x_hbm_ref, o_hbm_ref, allocations=[x_bref, o_bref])

    np.testing.assert_allclose(add_kernel(x), x + 1.0)

  def test_output_copies_are_always_awaited(self):
    # A single output buffer means the base BufferedRef writes back
    # synchronously, but subclasses may still issue an async copy, so the
    # pipeline must always give them the chance to wait on it.
    copies, waits = [], []

    @jax.tree_util.register_dataclass
    @dataclasses.dataclass(frozen=True)
    class CountingRef(pltpu.BufferedRef):

      def copy_out(self, dst_ref, grid_indices):
        copies.append(grid_indices)
        super().copy_out(dst_ref, grid_indices)

      def wait_out(self, dst_ref, grid_indices):
        waits.append(grid_indices)
        super().wait_out(dst_ref, grid_indices)

    x = jnp.reshape(jnp.arange(512 * 512, dtype=jnp.float32), (512, 512))
    spec = pl.BlockSpec((128, 128), lambda i, j, k: (i, j))
    allocs = [
        pltpu.BufferedRef.input(spec, jnp.float32),
        # buffer_count=2 is (in=2, out=1), i.e. a synchronous writeback.
        CountingRef.input_output(spec, jnp.float32, buffer_count=2),
    ]

    @pl.kernel(
        out_type=jax.ShapeDtypeStruct.like(x),
        mesh=pltpu.TensorCoreMesh(axis_name='core'),
        scratch_types=allocs,
    )
    def add_kernel(x_hbm_ref, o_hbm_ref, x_bref, o_bref):
      # Each block spans 2 grid steps, so it is incremented twice.
      def inner_kernel(step, x_ref, o_ref):
        @pl.when(step.index[2] == 0)
        def _():
          o_ref[...] = x_ref[...]
        o_ref[...] += 1.0

      pltpu.emit_pipeline(
          inner_kernel,
          grid=(4, 4, 2),
          core_axis_name='core',
          dimension_semantics=(pltpu.PARALLEL, pltpu.PARALLEL, pltpu.ARBITRARY),
          _explicit_indices=True,
      )(x_hbm_ref, o_hbm_ref, allocations=[x_bref, o_bref])

    np.testing.assert_allclose(add_kernel(x), x + 2.0)
    # The loop body issues one copy_out and awaits the copy issued one step
    # earlier; the epilogue awaits the copy issued on the last step. The
    # indices are loop carries, so only their structure is known at trace time.
    self.assertLen(copies, 1)
    self.assertLen(waits, 2)
    for grid_indices in copies + waits:
      self.assertLen(grid_indices, 3)

  @parameterized.product(
      x_buffer_count=[2, 4],
      y_buffer_count=[2, 4],
      out_buffer_count=[2, 4],
  )
  def test_matmul(self, x_buffer_count, y_buffer_count, out_buffer_count):
    block_shape = (128, 128)
    x = jax.random.uniform(jax.random.key(0), (512, 512))
    y = jax.random.uniform(jax.random.key(1), (512, 512))
    def matmul_kernel(x_hbm_ref, y_hbm_ref, o_hbm_ref):
      def pipeline_step(step, x_ref, y_ref, o_ref):
        @pl.when(step.index[2] == 0)
        def _():
          o_ref[...] = jnp.zeros(o_ref.shape, jnp.float32)
        o_ref[...] += x_ref[...] @ y_ref[...]
      pltpu.emit_pipeline(
          pipeline_step,
          grid=(
              512 // block_shape[0],
              512 // block_shape[0],
              512 // block_shape[0],
          ),
          in_specs=[
              pl.BlockSpec(
                  block_shape,
                  lambda i, j, k: (i, k),
                  pipeline_mode=pl.Buffered(buffer_count=x_buffer_count),
              ),
              pl.BlockSpec(
                  block_shape,
                  lambda i, j, k: (k, j),
                  pipeline_mode=pl.Buffered(buffer_count=y_buffer_count),
              ),
          ],
          out_specs=pl.BlockSpec(
              block_shape,
              lambda i, j, k: (i, j),
              pipeline_mode=pl.Buffered(buffer_count=out_buffer_count),
          ),
          _explicit_indices=True,
      )(x_hbm_ref, y_hbm_ref, o_hbm_ref)
    fn = pl.pallas_call(
        matmul_kernel,
        out_shape=jax.ShapeDtypeStruct.like(x),
        in_specs=[
            pl.BlockSpec(memory_space=pl.ANY),
            pl.BlockSpec(memory_space=pl.ANY),
        ],
        out_specs=pl.BlockSpec(memory_space=pl.ANY),
    )
    result = fn(x, y)
    np.testing.assert_allclose(result, x @ y, atol=5e-5)

  @parameterized.product(
      x_buffer_count=[2, 4],
      y_buffer_count=[2, 4],
      out_buffer_count=[2, 4],
  )
  def test_matmul_megacore(self, x_buffer_count, y_buffer_count,
                           out_buffer_count):
    block_shape = (128, 128)
    x = jax.random.uniform(jax.random.key(0), (512, 512))
    y = jax.random.uniform(jax.random.key(1), (512, 512))
    def matmul_kernel(x_hbm_ref, y_hbm_ref, o_hbm_ref):
      def pipeline_step(step, x_ref, y_ref, o_ref):
        @pl.when(step.index[2] == 0)
        def _():
          o_ref[...] = jnp.zeros(o_ref.shape, jnp.float32)
        o_ref[...] += x_ref[...] @ y_ref[...]
      pltpu.emit_pipeline(
          pipeline_step,
          core_axis_name='core',
          grid=(
              512 // block_shape[0],
              512 // block_shape[0],
              512 // block_shape[0],
          ),
          dimension_semantics=(pltpu.PARALLEL, pltpu.PARALLEL, pltpu.ARBITRARY),
          in_specs=[
              pl.BlockSpec(
                  block_shape,
                  lambda i, j, k: (i, k),
                  pipeline_mode=pl.Buffered(buffer_count=x_buffer_count),
              ),
              pl.BlockSpec(
                  block_shape,
                  lambda i, j, k: (k, j),
                  pipeline_mode=pl.Buffered(buffer_count=y_buffer_count),
              ),
          ],
          out_specs=pl.BlockSpec(
              block_shape,
              lambda i, j, k: (i, j),
              pipeline_mode=pl.Buffered(buffer_count=out_buffer_count),
          ),
          _explicit_indices=True,
      )(x_hbm_ref, y_hbm_ref, o_hbm_ref)

    @jax.jit
    def fn(x, y):
      x_ref = jax.new_ref(x)
      y_ref = jax.new_ref(y)
      o_ref = jax.empty_ref(jax.ShapeDtypeStruct(x.shape, jnp.float32))
      mesh = pltpu.TensorCoreMesh(axis_name='core')
      pl.kernel(
          lambda: matmul_kernel(x_ref, y_ref, o_ref),
          mesh=mesh,
      )()

      return jax.freeze(o_ref)

    result = fn(x, y)
    np.testing.assert_allclose(result, x @ y, atol=5e-5)

  @parameterized.product(
      in_buffer_count=[2, 4],
      out_buffer_count=[2],
      in_block_indices=[
          [2, 2, 2, 2, 2, 2, 2, 2, 2, 2],
          [0, 0, 2, 3, 3, 3, 1, 7, 6, 6],
          [3, 3, 3, 3, 3, 3, 3, 7, 6, 6],
          [0, 1, 2, 3, 4, 5, 0, 1, 2, 3],
      ],
      use_lookahead=[True, False],
  )
  def test_block_gather(self, in_block_indices, in_buffer_count,
                        out_buffer_count, use_lookahead):
    # Excercises pipeline with repeated input block indices.
    block_size = 128
    x = jnp.reshape(jnp.arange(1024 * 128), (1024, 128))

    def copy_kernel(x_hbm_ref, blk_indices_ref, o_hbm_ref):
      def x_index_map(i):
        return (blk_indices_ref[i], 0)
      def inner_kernel(step, x_ref, o_ref):
        del step  # Unused.
        o_ref[...] = x_ref[...]
      pltpu.emit_pipeline(
          inner_kernel,
          grid=(len(in_block_indices),),
          in_specs=[
              pl.BlockSpec(
                  (128, 128),
                  index_map=x_index_map,
                  pipeline_mode=pl.Buffered(buffer_count=in_buffer_count,
                                            use_lookahead=use_lookahead),
              ),
          ],
          out_specs=pl.BlockSpec(
              (128, 128),
              lambda i: (i, 0),
              pipeline_mode=pl.Buffered(buffer_count=out_buffer_count),
          ),
          _explicit_indices=True,
      )(x_hbm_ref, o_hbm_ref)
    fn = pl.pallas_call(
        copy_kernel,
        out_shape=jax.ShapeDtypeStruct((len(in_block_indices) * 128, 128), jnp.int32),
        in_specs=[
            pl.BlockSpec(memory_space=pl.ANY),
            pl.BlockSpec(memory_space=pltpu.SMEM),
        ],
        out_specs=pl.BlockSpec(memory_space=pl.ANY),
    )
    result = fn(x, jnp.array(in_block_indices))

    expected = []
    for blk_idx in in_block_indices:
      expected.append(x[blk_idx * block_size:(blk_idx + 1) * block_size, :])
    expected = jnp.concatenate(expected, axis=0)
    np.testing.assert_allclose(result, expected)

  @parameterized.product(
      in_buffer_count=[2, 4],
      out_buffer_count=[2, 4],
      out_block_indices=[
        [0, 0, 2, 2, 2, 5, 3, 3],
        [5, 5, 5, 5, 5, 5, 5, 5],
      ],
  )
  def test_block_scatter(self, out_block_indices, in_buffer_count,
                         out_buffer_count):
    # Excercises pipeline with repeated output block indices.
    block_size = 128
    x = jnp.reshape(jnp.arange(1024 * 128), (1024, 128))

    def copy_kernel(x_hbm_ref, blk_indices_ref, o_hbm_ref):
      # zero-out o_hbm_ref
      @functools.partial(pl.run_scoped,
                         o_vmem=pltpu.VMEM((1024, 128), jnp.int32))
      def _(o_vmem):
        o_vmem[...] = jnp.zeros(o_vmem.shape, jnp.int32)
        pltpu.sync_copy(o_vmem, o_hbm_ref)

      def o_index_map(i):
        return (blk_indices_ref[i], 0)
      def inner_kernel(step, x_ref, o_ref):
        del step  # Unused.
        o_ref[...] = x_ref[...]
      pltpu.emit_pipeline(
          inner_kernel,
          grid=(8,),
          in_specs=[
              pl.BlockSpec((128, 128), index_map=lambda i: (i, 0),
                pipeline_mode=pl.Buffered(buffer_count=in_buffer_count)),
          ],
          out_specs=pl.BlockSpec((128, 128), o_index_map,
            pipeline_mode=pl.Buffered(buffer_count=out_buffer_count)),
          _explicit_indices=True,
      )(x_hbm_ref, o_hbm_ref)
    fn = pl.pallas_call(
        copy_kernel,
        out_shape=jax.ShapeDtypeStruct((1024, 128), jnp.int32),
        in_specs=[
            pl.BlockSpec(memory_space=pl.ANY),
            pl.BlockSpec(memory_space=pltpu.SMEM),
        ],
        out_specs=pl.BlockSpec(memory_space=pl.ANY),
    )
    result = fn(x, jnp.array(out_block_indices))

    expected = [jnp.zeros((128, 128), jnp.int32)] * 8
    for i, blk_idx in enumerate(out_block_indices):
      expected[blk_idx] = x[i * block_size:(i + 1) * block_size, :]
    expected = jnp.concatenate(expected, axis=0)
    np.testing.assert_allclose(result, expected)

  # An int n means (n, 1), so 1/2 cover the synchronous writeback and the
  # pairs cover asynchronous writeback with symmetric and skewed depths.
  @parameterized.product(
      buffer_count=[1, 2, (2, 2), (2, 4), (4, 2), (1, 2)],
  )
  def test_matmul_with_input_output(self, buffer_count):
    M, N, K = 512, 512, 512
    blk_m, blk_n, blk_k = 128, 128, 128
    nm, nn, nk = M // blk_m, N // blk_n, K // blk_k
    inner_allocs = [
        pltpu.BufferedRef.input(
            pl.BlockSpec((blk_m, blk_k), lambda n, m, k: (m, k)), jnp.float32),
        pltpu.BufferedRef.input(
            pl.BlockSpec((blk_k, blk_n), lambda n, m, k: (k, n)), jnp.float32),
        pltpu.BufferedRef.input_output(
            pl.BlockSpec((blk_m, blk_n), lambda n, m, k: (m, n)), jnp.float32,
            buffer_count=buffer_count),
        ]

    def matmul_kernel(x_hbm, y_hbm, o_hbm, x_bref, y_bref, o_bref):
      def inner_kernel(step, x_ref, y_ref, o_ref):
        @pl.when(step.index[2] == 0)
        def _():
          o_ref[...] = jnp.zeros_like(o_ref)
        o_ref[...] += x_ref[...] @ y_ref[...]

      pltpu.emit_pipeline(
          inner_kernel,
          grid=(nm, nn, nk),
          _explicit_indices=True,
      )(
        x_hbm, y_hbm, o_hbm,
        allocations=[x_bref, y_bref, o_bref]
      )

    x = jax.random.uniform(jax.random.key(0), (M, K), jnp.float32)
    y = jax.random.uniform(jax.random.key(1), (K, N), jnp.float32)
    fn = pl.pallas_call(
        matmul_kernel,
        out_shape=jax.ShapeDtypeStruct((M, N), jnp.float32),
        in_specs=[
            pl.BlockSpec(memory_space=pl.ANY),
            pl.BlockSpec(memory_space=pl.ANY),
        ],
        out_specs=pl.BlockSpec(memory_space=pl.ANY),
        scratch_shapes=inner_allocs,
    )
    result = fn(x, y)
    np.testing.assert_allclose(result, x @ y, atol=5e-5)

  @parameterized.product(
      buffer_count=[1, 2, 3, (2, 2), (2, 3), (3, 2)],
  )
  def test_input_output_new_block_every_step(self, buffer_count):
    # Every grid step starts a new block, unlike the other input_output tests
    # which keep a block for several steps.
    x = jnp.reshape(jnp.arange(512 * 512, dtype=jnp.float32), (512, 512))
    spec = pl.BlockSpec((128, 128), lambda r, i, j: (i, j))
    allocs = [
        pltpu.BufferedRef.input(spec, jnp.float32),
        pltpu.BufferedRef.input_output(
            spec, jnp.float32, buffer_count=buffer_count),
    ]

    @pl.kernel(
        out_type=jax.ShapeDtypeStruct.like(x),
        mesh=pltpu.TensorCoreMesh(axis_name='core'),
        scratch_types=allocs,
    )
    def add_kernel(x_hbm_ref, o_hbm_ref, x_bref, o_bref):
      # Each block is visited twice, so it is copied in, out and back in.
      def inner_kernel(step, x_ref, o_ref):
        @pl.when(step.index[0] == 0)
        def _():
          o_ref[...] = x_ref[...]
        o_ref[...] += 1.0

      pltpu.emit_pipeline(
          inner_kernel,
          grid=(2, 4, 4),
          core_axis_name='core',
          dimension_semantics=(pltpu.ARBITRARY, pltpu.PARALLEL, pltpu.PARALLEL),
          _explicit_indices=True,
      )(x_hbm_ref, o_hbm_ref, allocations=[x_bref, o_bref])

    np.testing.assert_allclose(add_kernel(x), x + 2.0)

  @parameterized.product(buffer_count=[0, (0, 2), (2, 0)])
  def test_input_output_buffer_count_must_be_positive(self, buffer_count):
    spec = pl.BlockSpec((128, 128), lambda i, j: (i, j))
    with self.assertRaisesRegex(ValueError, 'must be at least 1'):
      pltpu.BufferedRef.input_output(
          spec, jnp.float32, buffer_count=buffer_count)

  @parameterized.product(buffer_count=[(2, 3, 4), (2.0, 2)])
  def test_input_output_buffer_count_must_be_an_int_pair(self, buffer_count):
    spec = pl.BlockSpec((128, 128), lambda i, j: (i, j))
    with self.assertRaisesRegex(ValueError, 'must be a static int'):
      pltpu.BufferedRef.input_output(
          spec, jnp.float32, buffer_count=buffer_count)

  def test_buffer_count_must_be_static(self):
    spec = pl.BlockSpec((128, 128), lambda i, j: (i, j))
    with self.assertRaisesRegex(ValueError, 'must be a static int'):
      pltpu.BufferedRef.input_output(
          spec, jnp.float32, buffer_count=jnp.int32(2))

  def test_input_buffer_count_cannot_be_a_pair(self):
    spec = pl.BlockSpec((128, 128), lambda i, j: (i, j))
    with self.assertRaisesRegex(ValueError, 'must be a static int'):
      pltpu.BufferedRef.input(spec, jnp.float32, buffer_count=(2, 2))

  @parameterized.parameters(None, pltpu.HBM)
  def test_lookahead_requires_multiple_input_buffers(self, mem_space):
    msg = 'use_lookahead=True requires input buffer_count >= 2'
    spec = pl.BlockSpec((128, 128), lambda i, j: (i, j), memory_space=mem_space)
    for count in (1, (1, 2)):
      with self.assertRaisesRegex(ValueError, msg):
        pl.Buffered(buffer_count=count, use_lookahead=True)
    for make_ref, count in (
        (pltpu.BufferedRef.input, 1),
        (pltpu.BufferedRef.input_output, 1),
        (pltpu.BufferedRef.input_output, (1, 2)),
        (pltpu.BufferedRef.output, 2),
    ):
      with self.assertRaisesRegex(ValueError, msg):
        make_ref(spec, jnp.float32, count, grid_rank=2, use_lookahead=True)

  def test_lookahead_disallowed_with_indirect(self):
    spec = pl.BlockSpec((pl.Indirect(8), 128), lambda i: (i, 0))
    with self.assertRaisesRegex(
        ValueError, 'use_lookahead=True is not supported with Indirect'
    ):
      pltpu.BufferedRef.input(
          spec, jnp.float32, buffer_count=2, grid_rank=1, use_lookahead=True
      )

  @parameterized.product(use_compiler_pipeline_emitter=[False, True])
  def test_single_buffered_output(self, use_compiler_pipeline_emitter):
    if (
        use_compiler_pipeline_emitter
        and not config.use_emit_pipeline_primitive.value
    ):
      self.skipTest('Requires jax_use_emit_pipeline_primitive')

    def body(step, o_ref):
      @pl.when(step.index[1] == 0)
      def _():
        o_ref[...] = jnp.zeros_like(o_ref)
      o_ref[...] += 1.0

    spec = pl.BlockSpec(
        (1, 8, 128),
        lambda b, _: (b, 0, 0),
        memory_space=pltpu.VMEM,
        pipeline_mode=pl.Buffered(buffer_count=1),
    )

    mesh = (
        pltpu.TensorCoreMesh(axis_name='core', num_cores=1)
        if use_compiler_pipeline_emitter
        else pltpu.TensorCoreMesh(axis_name='core')
    )

    @pl.kernel(
        out_type=jax.ShapeDtypeStruct((2, 8, 128), jnp.float32),
        mesh=mesh,
        compiler_params=pltpu.CompilerParams(
            use_compiler_pipeline_emitter=use_compiler_pipeline_emitter
        ),
    )
    def run_kernel(o_ref):
      pltpu.emit_pipeline(
          body,
          grid=(2, 3),
          out_specs=(spec,),
          _explicit_indices=True,
      )(o_ref)

    out = run_kernel()
    expected_out = jnp.full((2, 8, 128), 3, jnp.float32)
    np.testing.assert_allclose(out, expected_out)


class PallasCallCollectivePipelineTest(jtu.JaxTestCase):

  def setUp(self):
    if jax.device_count() < 2:
      self.skipTest('Only >=2 devices are supported.')
    if jtu.is_device_tpu(7, variant='x') and jax.device_count() < 4:
      # v7x consists of pairs of chips that share the same ICI connection,
      # so we need at least 4 chips to test collectives.
      self.skipTest('Only >=4 devices are supported on TPU v7x.')
    if not jtu.is_device_tpu_at_least(5):
      self.skipTest('Only works with TPU v5')

    super().setUp()


class PallasCallMegacoreTest(jtu.JaxTestCase):

  def setUp(self):
    if not jtu.is_device_tpu_at_least(4):
      self.skipTest('Only works with TPU v4')

    super().setUp()

  def test_can_partition_nondivisible_grid_with_dynamic_dimensions(
      self):

    def mul_pipeline(step, x_ref, y_ref):
      del step  # Unused.
      y_ref[...] = x_ref[...] * 2

    def mul_kernel(i, x_ref, y_ref):
      pltpu.emit_pipeline(
          mul_pipeline,
          grid=(i, 5),
          in_specs=[
              pl.BlockSpec((128, 128), lambda i, j: (i, j)),
          ],
          out_specs=pl.BlockSpec((128, 128), lambda i, j: (i, j)),
          core_axis_name='core',
          dimension_semantics=(pltpu.PARALLEL, pltpu.PARALLEL),
          _explicit_indices=True,
      )(x_ref, y_ref)

    @jax.jit
    def func(x, i):
      x_ref = jax.new_ref(x)
      y_ref = jax.empty_ref(jax.ShapeDtypeStruct.like(x))
      mesh = pltpu.TensorCoreMesh(axis_name='core')

      pl.kernel(
          lambda: mul_kernel(i, x_ref, y_ref),
          mesh=mesh,
      )()

      return jax.freeze(y_ref)

    x = jax.random.uniform(jax.random.key(0), (640, 640))
    np.testing.assert_allclose(func(x, 5), x * 2)

  @parameterized.parameters(
      # 1D scenarios
      dict(
          grid_vals=(8,),
          dimension_semantics=(pltpu.PARALLEL,),
          dynamic_grid_index=None,
      ),
      dict(
          grid_vals=(5,),
          dimension_semantics=(pltpu.PARALLEL,),
          dynamic_grid_index=None,
      ),
      dict(
          grid_vals=(8,),
          dimension_semantics=(pltpu.PARALLEL,),
          dynamic_grid_index=0,
      ),
      dict(
          grid_vals=(5,),
          dimension_semantics=(pltpu.PARALLEL,),
          dynamic_grid_index=0,
      ),
      # 2D scenarios (1 Parallel, 1 Arbitrary)
      dict(
          grid_vals=(8, 3),
          dimension_semantics=(pltpu.PARALLEL, pltpu.ARBITRARY),
          dynamic_grid_index=None,
      ),
      dict(
          grid_vals=(5, 3),
          dimension_semantics=(pltpu.PARALLEL, pltpu.ARBITRARY),
          dynamic_grid_index=None,
      ),
      dict(
          grid_vals=(8, 3),
          dimension_semantics=(pltpu.PARALLEL, pltpu.ARBITRARY),
          dynamic_grid_index=0,
      ),
      dict(
          grid_vals=(5, 3),
          dimension_semantics=(pltpu.PARALLEL, pltpu.ARBITRARY),
          dynamic_grid_index=0,
      ),
      dict(
          grid_vals=(2, 7),
          dimension_semantics=(pltpu.ARBITRARY, pltpu.PARALLEL),
          dynamic_grid_index=1,
      ),
      # 2D Two Parallel (Static)
      dict(
          grid_vals=(8, 8),
          dimension_semantics=(pltpu.PARALLEL, pltpu.PARALLEL),
          dynamic_grid_index=None,
      ),
      dict(
          grid_vals=(5, 7),
          dimension_semantics=(pltpu.PARALLEL, pltpu.PARALLEL),
          dynamic_grid_index=None,
      ),
      dict(
          grid_vals=(1, 1),
          dimension_semantics=(pltpu.PARALLEL, pltpu.PARALLEL),
          dynamic_grid_index=None,
      ),
  )
  def test_can_partition_grid(
      self, grid_vals, dimension_semantics, dynamic_grid_index=None
  ):

    def mul_kernel(grid, o_vmem_ref):
      def mul_pipeline(step):
        del step  # Unused.
        o_vmem_ref[...] += 1
      pltpu.emit_pipeline(
          mul_pipeline,
          grid=grid,
          out_specs=[],
          core_axis_name='core',
          dimension_semantics=dimension_semantics,
          _explicit_indices=True,
      )()

    num_cores = pltpu.get_tpu_info().num_cores

    @jax.jit
    def func(*args):
      o_ref = jax.empty_ref(
          jax.ShapeDtypeStruct((num_cores, 8, 128), jnp.int32)
      )
      mesh = pltpu.TensorCoreMesh(axis_name='core')

      def run(o_vmem_ref):
        o_vmem_ref[...] = jnp.zeros_like(o_vmem_ref)
        if dynamic_grid_index is None:
          grid = grid_vals
        else:
          grid = list(grid_vals)
          grid[dynamic_grid_index] = args[0]
          grid = tuple(grid)
        mul_kernel(grid, o_vmem_ref)
        pltpu.sync_copy(o_vmem_ref, o_ref.at[jax.lax.axis_index('core')])

      pl.kernel(
          lambda o_vmem_ref: run(o_vmem_ref),
          mesh=mesh,
          scratch_types=[pltpu.VMEM((8, 128), jnp.int32)],
      )()
      return jax.freeze(o_ref)

    if dynamic_grid_index is not None:
      out = func(jnp.array(grid_vals[dynamic_grid_index], jnp.int32))
    else:
      out = func()

    # Calculate expected logic (matches _partition_grid)
    parallel_dims = [
        i for i, d in enumerate(dimension_semantics) if d == pltpu.PARALLEL
    ]
    div_dims = [
        i
        for i in parallel_dims
        if isinstance(grid_vals[i], int) and grid_vals[i] % num_cores == 0
    ]

    if div_dims:
      partition_dim = min(div_dims)
    else:
      static_parallel_dims = [
          i
          for i in parallel_dims
          if isinstance(grid_vals[i], int) and grid_vals[i] > 1
      ]
      if not static_parallel_dims:
        partition_dim = parallel_dims[0]  # Must be dynamic (if mixed)
      else:
        max_val = max(grid_vals[i] for i in static_parallel_dims)
        partition_dim = min(
            i for i in static_parallel_dims if grid_vals[i] == max_val
        )

    dim_size = grid_vals[partition_dim]
    other_dims_prod = int(
        np.prod([v for i, v in enumerate(grid_vals) if i != partition_dim])
    )

    q, r = divmod(dim_size, num_cores)
    expected = np.empty((num_cores, 8, 128), jnp.int32)
    for c in range(num_cores):
      count = q + (1 if c < r else 0)
      expected[c] = count * other_dims_prod

    np.testing.assert_allclose(out, expected)

  @parameterized.product(no_pipelining=[False, True])
  def test_megacore_mul(self, no_pipelining):
    x = jax.random.uniform(jax.random.key(0), (512, 512))

    def matmul_pipeline(step, x_ref, y_ref):
      del step  # Unused.
      y_ref[...] = x_ref[...] * 2

    def matmul_kernel(x_ref, y_ref):
      pltpu.emit_pipeline(
          matmul_pipeline,
          grid=(4, 4),
          in_specs=[
              pl.BlockSpec((128, 128), lambda i, j: (i, j)),
          ],
          out_specs=pl.BlockSpec((128, 128), lambda i, j: (i, j)),
          core_axis_name='core',
          dimension_semantics=(pltpu.ARBITRARY, pltpu.PARALLEL),
          no_pipelining=no_pipelining,
          _explicit_indices=True,
      )(x_ref, y_ref)

    @jax.jit
    def func(x):
      x_ref = jax.new_ref(x)
      y_ref = jax.empty_ref(jax.ShapeDtypeStruct.like(x))
      mesh = pltpu.TensorCoreMesh(axis_name='core')

      pl.kernel(
          lambda: matmul_kernel(x_ref, y_ref),
          mesh=mesh,
      )()

      return jax.freeze(y_ref)

    np.testing.assert_allclose(func(x), x * 2)

  @parameterized.parameters(
      (1024, 1024, 1024, 256, 512, 256),
      (768, 1024, 1024, 256, 512, 256),
      (1024, 1024, 768, 256, 512, 256),
      (768, 1024, 768, 256, 512, 256),
  )
  def test_megacore_matmul(self, m, k, n, bm, bk, bn):
    k1, k2 = jax.random.split(jax.random.key(42))
    x = jax.random.uniform(k1, (m, k))
    y = jax.random.uniform(k2, (k, n))

    def matmul_pipeline(ps, x_ref, y_ref, z_ref):
      @pl.when(ps.index[2] == 0)
      def _():
        z_ref[...] = jnp.zeros_like(z_ref)
      z_ref[...] += x_ref[...] @ y_ref[...]

    def matmul_kernel(x_ref, y_ref, z_ref, *, bm, bk, bn):
      m, k = x_ref.shape
      _, n = y_ref.shape
      assert k % bk == 0
      pltpu.emit_pipeline(
          matmul_pipeline,
          grid=(pl.cdiv(m, bm), pl.cdiv(n, bn), pl.cdiv(k, bk)),
          in_specs=[
              pl.BlockSpec((bm, bk), lambda i, j, k: (i, k)),
              pl.BlockSpec((bk, bn), lambda i, j, k: (k, j)),
          ],
          out_specs=pl.BlockSpec((bm, bn), lambda i, j, k: (i, j)),
          core_axis_name='core',
          dimension_semantics=(pltpu.PARALLEL, pltpu.PARALLEL, pltpu.ARBITRARY),
          _explicit_indices=True,
      )(x_ref, y_ref, z_ref)

    @jax.jit
    def func(x, y):
      x_ref = jax.new_ref(x)
      y_ref = jax.new_ref(y)
      o_ref = jax.empty_ref(jax.ShapeDtypeStruct((m, n), jnp.float32))
      mesh = pltpu.TensorCoreMesh(axis_name='core')

      pl.kernel(
          lambda: matmul_kernel(x_ref, y_ref, o_ref, bm=bm, bk=bk, bn=bn),
          mesh=mesh,
      )()

      return jax.freeze(o_ref)

    np.testing.assert_allclose(func(x, y), x @ y, atol=7e-5)

  @jtu.ignore_warning(category=DeprecationWarning)
  def test_pipeline_axis_queries(self):
    if deprecations.is_accelerated('jax-pallas-tpu-emit-pipeline-indices'):
      self.skipTest('Implicit pipeline indices are disallowed.')

    mesh = pltpu.TensorCoreMesh(axis_name='core')
    num_cores = mesh.shape['core']
    grid_size = 8

    def kernel(o_ref):
      def pipeline_body(o_smem_ref):
        pid = pl.program_id(0)
        nprogs = pl.num_programs(0)
        asize = jax.lax.axis_size('core')
        aindex = jax.lax.axis_index('core')
        o_smem_ref[0], o_smem_ref[1] = pid, nprogs
        o_smem_ref[2], o_smem_ref[3] = asize, aindex

      pltpu.emit_pipeline(
          pipeline_body,
          grid=(grid_size,),
          out_specs=pl.BlockSpec(
              (None, 128), lambda i: (i, 0), memory_space=pltpu.SMEM),
          core_axis_name='core',
          dimension_semantics=(pltpu.PARALLEL,),
          _explicit_indices=False,
      )(o_ref)

    @jax.jit
    def func():
      o_ref = jax.empty_ref(jax.ShapeDtypeStruct((grid_size, 128), jnp.int32))
      pl.kernel(
          lambda: kernel(o_ref),
          mesh=mesh,
      )()
      return jax.freeze(o_ref)

    out = func()
    out_np = np.array(out)
    expected_nprogs = grid_size // num_cores
    for i in range(grid_size):
      pid, nprogs = int(out_np[i, 0]), int(out_np[i, 1])
      asize, aindex = int(out_np[i, 2]), int(out_np[i, 3])
      self.assertEqual(pid, i)
      self.assertEqual(nprogs, expected_nprogs)
      self.assertEqual(asize, num_cores)
      self.assertEqual(aindex, i // (grid_size // num_cores))

@jax.jit(static_argnames=['bm', 'bk', 'bn'])
def matmul(x: jax.Array, y: jax.Array, *, bm: int, bk: int, bn: int):

  m, k = x.shape
  _, n = y.shape

  def kernel(x_hbm_ref, y_hbm_ref, o_hbm_ref):

    grid = (pl.cdiv(m, bm), pl.cdiv(n, bn), pl.cdiv(k, bk))

    def run(acc_scratch_ref):
      pltpu.emit_pipeline(
          functools.partial(
              basic_matmul_kernel,
              acc_scratch_ref=acc_scratch_ref,
              k=k,
              num_k=grid[2],
          ),
          in_specs=[
              pl.BlockSpec((bm, bk), lambda i, j, k: (i, k)),
              pl.BlockSpec((bk, bn), lambda i, j, k: (k, j)),
          ],
          out_specs=pl.BlockSpec((bm, bn), lambda i, j, k: (i, j)),
          grid=grid,
          core_axis=0,
          dimension_semantics=(
              pltpu.PARALLEL,
              pltpu.PARALLEL,
              pltpu.ARBITRARY,
          ),
          _explicit_indices=True,
      )(x_hbm_ref, y_hbm_ref, o_hbm_ref)

    accum_dtype = (
        jnp.float32 if jnp.issubdtype(x.dtype, jnp.floating) else jnp.int32
    )
    pl.run_scoped(run, pltpu.VMEM((bm, bn), accum_dtype))

  num_cores = jax.devices()[0].num_cores
  return pl.pallas_call(
      kernel,
      out_shape=jax.ShapeDtypeStruct((m, n), x.dtype),
      in_specs=[
          pl.BlockSpec(memory_space=pl.ANY),
          pl.BlockSpec(memory_space=pl.ANY),
      ],
      out_specs=pl.BlockSpec(memory_space=pl.ANY),
      grid=(num_cores,),
  )(x, y)

@hps.composite
def _dim_and_block_size(
    draw: hps.DrawFn, block_sizes: list[int]
) -> tuple[int, int]:
  block_size = draw(hps.sampled_from(block_sizes))
  dim = draw(hps.integers(block_size, 1024))
  return dim, block_size


@jtu.thread_unsafe_test_class(condition=not htu.hypothesis_is_thread_safe())
class PaddedPipelineEmitterTest(htu.HypothesisShardedTestCase):

  def setUp(self):
    super().setUp()
    if not jtu.is_device_tpu_at_least(4):
      self.skipTest('Only TPU v4+ allowed.')

  @parameterized.named_parameters(
      ('float32', 'float32'), ('bfloat16', 'bfloat16'), ('int8', 'int8')
  )
  @hp.given(
      _dim_and_block_size([32, 128, 256, 512]),
      _dim_and_block_size([128, 256, 512]),
      _dim_and_block_size([128, 256, 512]),
      hps.integers(0, 4),
  )
  @hp.settings(max_examples=10, deadline=None)
  def test_padded_matmul(self, dtype, m_bm, k_bk, n_bn, seed):
    if dtype == 'int8' and not jtu.is_device_tpu_at_least(5):
      self.skipTest('Only TPU v5+ allowed for int8.')

    m, bm = m_bm
    k, bk = k_bk
    n, bn = n_bn
    k1, k2 = jax.random.split(jax.random.key(seed))
    x = jax.random.normal(k1, (m, k), jnp.float32).astype(dtype)
    y = jax.random.normal(k2, (k, n), jnp.float32).astype(dtype)

    out = matmul(x, y, bm=bm, bk=bk, bn=bn)
    expected = x @ y
    atol, rtol = 1e-4, 1e-4
    if dtype == 'bfloat16':
      out = out.astype('float32')
      expected = expected.astype('float32')
      atol = rtol = 1e-2
    np.testing.assert_allclose(out, expected, atol=atol, rtol=rtol)


class PallasCallBoundedSliceIndexingTest(jtu.JaxTestCase):

  @parameterized.product(buffer_count=[2, 3, 4])
  def test_block_spec_bounded_slice_ragged(self, buffer_count):
    if not jtu.is_device_tpu():
      self.skipTest('Only works on TPU.')
    if not jtu.is_device_tpu_at_least(4):
      self.skipTest('Only works on TPU v4+')

    n = 20
    bs = 8
    shape = (24, 8, 128)
    block_shape = (pl.BoundedSlice(bs), 8, 128)

    def kernel(step, x_ref, o_ref):
      del step  # Unused.
      o_ref[...] = x_ref[...] + 1

    x = jnp.arange(np.prod(shape), dtype=np.int32).reshape(shape)

    @jax.jit
    def f(x):
      @pl.kernel(
          mesh=pltpu.TensorCoreMesh(axis_name='core'),
          out_type=x,
      )
      def kernel_fn(x_ref, y_ref):
        def index_map(i):
          start = i * bs
          size = jnp.minimum(bs, n - start)
          return (pl.ds(start, size), 0, 0)

        in_block_spec = pl.BlockSpec(
            block_shape,
            index_map,
            pipeline_mode=pl.Buffered(buffer_count=buffer_count),
        )
        out_block_spec = pl.BlockSpec(
            block_shape,
            index_map,
        )
        pltpu.emit_pipeline(
            kernel,
            grid=(3,),
            in_specs=(in_block_spec,),
            out_specs=out_block_spec,
            _explicit_indices=True,
        )(x_ref, y_ref)

      return kernel_fn(x)

    out = f(x)
    np.testing.assert_allclose(out[:n], x[:n] + 1)

  def test_block_spec_bounded_slice_invalid_index(self):
    if not jtu.is_device_tpu():
      self.skipTest('Only works on TPU.')
    shape = (16, 8, 128)

    def kernel(step, x_ref, o_ref):
      del step  # Unused.
      o_ref[...] = x_ref[...]

    @jax.jit
    def f(x):
      @pl.kernel(
          mesh=pltpu.TensorCoreMesh(axis_name='core'),
          out_type=jax.ShapeDtypeStruct((8, 8, 128), jnp.int32),
      )
      def kernel_fn(x_ref, y_ref):
        pltpu.emit_pipeline(
            kernel,
            grid=(1,),
            in_specs=(
                pl.BlockSpec(
                    (pl.BoundedSlice(8), 8, 128),
                    lambda i: (0, 0, 0),  # first index needs to be a pl.ds
                ),
            ),
            out_specs=pl.BlockSpec(
                (8, 8, 128),
                lambda i: (0, 0, 0),
            ),
            _explicit_indices=True,
        )(x_ref, y_ref)

      return kernel_fn(x)

    with self.assertRaisesRegex(
        ValueError,
        'Must return a (pl\\.)?ds from the index_map for a BoundedSlice'
        ' dimension.|when it should be pl.Slice'
    ):
      f.trace(jax.ShapeDtypeStruct(shape, jnp.int32))

  def test_block_spec_bounded_slice_static(self):
    if not jtu.is_device_tpu():
      self.skipTest('Only works on TPU.')
    shape = (16, 8, 128)

    def kernel(step, x_ref, o_ref):
      del step  # Unused.
      o_ref[...] = x_ref[...]

    x = jnp.arange(np.prod(shape), dtype=np.int32).reshape(shape)

    @jax.jit
    def f(x):
      @pl.kernel(
          mesh=pltpu.TensorCoreMesh(axis_name='core'),
          out_type=jax.ShapeDtypeStruct((8, 8, 128), jnp.int32),
      )
      def kernel_fn(x_ref, y_ref):
        pltpu.emit_pipeline(
            kernel,
            grid=(1,),
            in_specs=(
                pl.BlockSpec(
                    (pl.BoundedSlice(8), 8, 128),
                    lambda i: (pl.ds(4, 8), 0, 0),
                ),
            ),
            out_specs=pl.BlockSpec(
                (8, 8, 128),
                lambda i: (0, 0, 0),
            ),
            _explicit_indices=True,
        )(x_ref, y_ref)

      return kernel_fn(x)

    out = f(x)
    np.testing.assert_allclose(out, x[4:12])

  @parameterized.parameters(0, 1, 2)
  def test_block_spec_bounded_slice_dynamic(self, axis: int):
    if not jtu.is_device_tpu():
      self.skipTest('Only works on TPU.')
    if not jtu.is_device_tpu_at_least(4):
      self.skipTest('Only works on TPU v4+')

    if axis == 0:
      shape = (16, 8, 128)
      block_shape = (pl.BoundedSlice(16), 8, 128)
      slices = jnp.array([[0, 3], [3, 8], [8, 11], [11, 16]], dtype=jnp.int32)[
          ::-1
      ]
      offset_alignment = None
    elif axis == 1:
      shape = (2, 64, 128)
      block_shape = (2, pl.BoundedSlice(24), 128)
      slices = jnp.array([[0, 3], [8, 17], [32, 48]], dtype=jnp.int32)[::-1]
      offset_alignment = 8
    elif axis == 2:
      shape = (16, 8, 512)
      block_shape = (16, 8, pl.BoundedSlice(256))
      slices = jnp.array([[0, 254], [256, 456]], dtype=jnp.int32)[::-1]
      offset_alignment = 128
    else:
      raise ValueError(f'Unsupported axis: {axis}')

    def kernel(step, x_ref, o_ref):
      del step  # Unused.
      o_ref[...] = x_ref[...]

    x = jnp.arange(np.prod(shape), dtype=np.int32).reshape(shape)

    @jax.jit
    def f(x, slices):
      @pl.kernel(
          mesh=pltpu.TensorCoreMesh(axis_name='core'),
          out_type=x,
          scratch_types=[pltpu.SMEM(slices.shape, slices.dtype)],
      )
      def kernel_fn(x_ref, slices_ref, y_ref, slices_smem):
        pltpu.sync_copy(slices_ref, slices_smem)

        def index_map(i):
          start = slices_smem[i, 0]
          if offset_alignment is not None and offset_alignment > 1:
            start = pl.multiple_of(start, offset_alignment)
          size = slices_smem[i, 1] - slices_smem[i, 0]
          indices = [0, 0, 0]
          indices[axis] = pl.ds(start, size)
          return tuple(indices)

        block_spec = pl.BlockSpec(
            block_shape,
            index_map,
        )
        pltpu.emit_pipeline(
            kernel,
            grid=(slices.shape[0],),
            in_specs=(block_spec,),
            out_specs=block_spec,
            _explicit_indices=True,
        )(x_ref, y_ref)

      return kernel_fn(x, slices)

    out = f(x, slices)
    for start, end in np.array(slices):
      idx = [slice(None), slice(None), slice(None)]
      idx[axis] = slice(start, end)
      np.testing.assert_allclose(out[tuple(idx)], x[tuple(idx)])


class PipelineHijaxTest(jtu.JaxTestCase):

  def setUp(self):
    super().setUp()
    if not jtu.is_device_tpu_at_least(4):
      self.skipTest('Only works on TPU v4+.')

  @parameterized.product(
      use_primitive=[True, False], captured_const=[False, True]
  )
  def test_emit_pipeline_hijax(self, use_primitive, captured_const):
    self.enter_context(config.use_emit_pipeline_primitive(use_primitive))

    @dataclasses.dataclass(frozen=True)
    class ArrayTuple:
      x0: jax.Array
      x1: jax.Array

      @property
      def shape(self):
        assert self.x0.shape == self.x1.shape
        return self.x0.shape

      @property
      def dtype(self):
        assert self.x0.dtype == self.x1.dtype
        return self.x0.dtype

    @dataclasses.dataclass(frozen=True)
    class ShapedArrayTuple(hijax.HiType):
      shape: tuple[int, ...]
      dtype: jnp.dtype

      def update(self, *, shape=None, dtype=None, **kwargs):
        changes = {}
        if shape is not None: changes['shape'] = shape
        if dtype is not None: changes['dtype'] = dtype
        return dataclasses.replace(self, **changes)

      def lo_ty(self) -> list[hijax.ShapedArray]:
        return [hijax.ShapedArray(self.shape, self.dtype)] * 2

      def lower_val(self, hi_val: ArrayTuple) -> list[jax.Array]:
        return [hi_val.x0, hi_val.x1]

      def raise_val(self, x0, x1) -> ArrayTuple:
        return ArrayTuple(x0, x1)

      def ref_get_abstract_eval(self, ref_aval, *args, tree):
        arr_aval = hijax.ShapedArray(self.shape, self.dtype)
        updated_ref = ref_aval.update(inner_aval=arr_aval)
        out, effects = state_primitives.get_p.abstract_eval(
            updated_ref, *args, tree=tree
        )
        assert isinstance(out, hijax.ShapedArray)
        return ShapedArrayTuple(out.shape, out.dtype), effects

      def ref_get_to_lojax(
          self, ref: state.TransformedRef | jax.Ref, idx: indexing.NDIndexer
      ):
        tup_ref, transforms = ref._refs, ref.transforms
        assert isinstance(transforms, tuple)
        transforms += (idx,)

        flat_transforms, tree = jax.tree.flatten(transforms)
        x0_out = state_primitives.get_p.bind(
            tup_ref.x0, *flat_transforms, tree=tree
        )
        x1_out = state_primitives.get_p.bind(
            tup_ref.x1, *flat_transforms, tree=tree
        )
        return ShapedArrayTuple(x0_out, x1_out).raise_val(x0_out, x1_out)

      def ref_swap_abstract_eval(self, ref_aval, val_aval, *args, tree):
        arr_aval = hijax.ShapedArray(self.shape, self.dtype)
        val_arr_aval = hijax.ShapedArray(val_aval.shape, val_aval.dtype)
        updated_ref = ref_aval.update(inner_aval=arr_aval)
        out_aval, effects = state_primitives.swap_p.abstract_eval(
            updated_ref, val_arr_aval, *args, tree=tree
        )
        assert isinstance(out_aval, hijax.ShapedArray)
        return ShapedArrayTuple(out_aval.shape, out_aval.dtype), effects

      def ref_swap_to_lojax(
          self,
          ref: state.TransformedRef | jax.Ref,
          val: ArrayTuple,
          idx: indexing.NDIndexer,
      ):
        tup_ref, transforms = ref._refs, ref.transforms
        assert isinstance(transforms, tuple)
        transforms += (idx,)

        flat_transforms, tree = jax.tree.flatten(transforms)
        x0_out = state_primitives.swap_p.bind(
            tup_ref.x0, val.x0, *flat_transforms, tree=tree
        )
        x1_out = state_primitives.swap_p.bind(
            tup_ref.x1, val.x1, *flat_transforms, tree=tree
        )
        return self.raise_val(x0_out, x1_out)

      def lower_block_spec(
          self, block_spec: pl.BlockSpec
      ) -> list[pl.BlockSpec]:
        return [block_spec, block_spec]

      def transform_ndindexer(
          self, idx: indexing.NDIndexer
      ) -> ShapedArrayTuple:
        x0_t = idx.transform_type(self.x0)
        x1_t = idx.transform_type(self.x1)
        return ShapedArrayTuple(x0_t, x1_t)

      def dma_start(
          self,
          src_ref: state.TransformedRef,
          dst_ref: state.TransformedRef,
          src_sem: state.TransformedRef,
          dst_sem: state.TransformedRef,
          device_id: jax.Array | int | None,
          device_id_type,
          priority: int,
          add: bool,
      ) -> None:
        del add
        src_aval = jax.typeof(src_ref.ref).inner_aval
        assert isinstance(src_aval, ShapedArrayTuple)
        dst_aval = jax.typeof(dst_ref.ref).inner_aval
        assert isinstance(dst_aval, ShapedArrayTuple)

        src_ref, src_transforms = src_ref.ref._refs, src_ref.transforms
        dst_ref, dst_transforms = dst_ref.ref._refs, dst_ref.transforms

        def _run_dma(
            src_ref,
            dst_ref,
            src_sem,
            dst_sem,
            device_id,
            device_id_type,
            priority,
        ):
          if src_sem is not None:
            desc = pltpu.make_async_remote_copy(
                src_ref,
                dst_ref,
                src_sem,
                dst_sem,
                device_id=device_id,
                device_id_type=device_id_type,
            )
          else:
            assert device_id is None
            desc = pltpu.make_async_copy(src_ref, dst_ref, dst_sem)
          desc.start(priority=priority)

        src_x0_ref, src_x1_ref = src_ref.x0, src_ref.x1
        dst_x0_ref, dst_x1_ref = dst_ref.x0, dst_ref.x1

        _run_dma(
            state.TransformedRef(src_x0_ref, src_transforms),
            state.TransformedRef(dst_x0_ref, dst_transforms),
            src_sem,
            dst_sem,
            device_id,
            device_id_type,
            priority,
        )
        _run_dma(
            state.TransformedRef(src_x1_ref, src_transforms),
            state.TransformedRef(dst_x1_ref, dst_transforms),
            src_sem,
            dst_sem,
            device_id,
            device_id_type,
            priority,
        )

      def dma_wait(
          self, src_ref, dst_ref, src_sem, dst_sem, device_id, device_id_type
      ):
        assert isinstance(jax.typeof(src_ref.ref).inner_aval, ShapedArrayTuple)
        assert isinstance(jax.typeof(dst_ref.ref).inner_aval, ShapedArrayTuple)

        src_ref, src_transforms = src_ref.ref._refs, src_ref.transforms
        dst_ref, dst_transforms = dst_ref.ref._refs, dst_ref.transforms

        def _run_dma(
            src_ref, dst_ref, src_sem, dst_sem, device_id, device_id_type
        ):
          if src_sem is not None:
            desc = pltpu.make_async_remote_copy(
                src_ref,
                dst_ref,
                src_sem,
                dst_sem,
                device_id=device_id,
                device_id_type=device_id_type,
            )
          else:
            assert device_id is None
            desc = pltpu.make_async_copy(src_ref, dst_ref, dst_sem)
          desc.wait()

        src_x0_ref, src_x1_ref = src_ref.x0, src_ref.x1
        dst_x0_ref, dst_x1_ref = dst_ref.x0, dst_ref.x1

        _run_dma(
            state.TransformedRef(src_x0_ref, src_transforms),
            state.TransformedRef(dst_x0_ref, dst_transforms),
            src_sem,
            dst_sem,
            device_id,
            device_id_type,
        )
        _run_dma(
            state.TransformedRef(src_x1_ref, src_transforms),
            state.TransformedRef(dst_x1_ref, dst_transforms),
            src_sem,
            dst_sem,
            device_id,
            device_id_type,
        )

    hijax.register_hitype(
        ArrayTuple, lambda q: ShapedArrayTuple(q.shape, q.dtype)
    )
    indexing.indexer_transform_type_registry.add(ShapedArrayTuple)

    def kernel(offset_smem_ref, x_hbm_ref, o_hbm_ref):
      def body(step, x_ref, o_ref):
        del step  # Unused.
        o_ref[...] = x_ref[...]

      num_steps = 4
      block_shape = (x_hbm_ref.shape[0] // num_steps, x_hbm_ref.shape[1])
      base = offset_smem_ref[0] if captured_const else 0

      pltpu.emit_pipeline(
          body,
          grid=(num_steps,),
          in_specs=(pl.BlockSpec(block_shape, lambda i: (base + i, 0)),),
          out_specs=pl.BlockSpec(block_shape, lambda i: (base + i, 0)),
          _explicit_indices=True,
      )(x_hbm_ref, o_hbm_ref)

    inp = ArrayTuple(
        jnp.arange(32 * 128, dtype=jnp.int32).reshape((32, 128)),
        jnp.arange(32 * 128, dtype=jnp.int32).reshape((32, 128)),
    )
    offset = jnp.array([0], dtype=jnp.int32)

    out_ty = ShapedArrayTuple(
        inp.shape,
        inp.dtype,
    )

    out = pl.pallas_call(
        kernel,
        in_specs=(
            pl.BlockSpec(memory_space=pltpu.SMEM),
            pl.BlockSpec(memory_space=pl.ANY),
        ),
        out_shape=out_ty,
        out_specs=pl.BlockSpec(memory_space=pl.ANY),
    )(offset, inp)

    np.testing.assert_allclose(out.x0, inp.x0)
    np.testing.assert_allclose(out.x1, inp.x1)


class PallasCallPipelineTransformedRefsTest(jtu.JaxTestCase):

  def setUp(self):
    if not jtu.is_device_tpu_at_least(5):
      self.skipTest('Only works with TPU v5')
    super().setUp()

  @parameterized.product(
      dynamic_grid=[True, False],
      use_compiler_pipeline_emitter=[False, True],
  )
  def test_transformed_refs_as_inputs(
      self, dynamic_grid, use_compiler_pipeline_emitter
  ):
    if use_compiler_pipeline_emitter and (
        dynamic_grid or not config.use_emit_pipeline_primitive.value
    ):
      self.skipTest('Unsupported with use_compiler_pipeline_emitter')

    def body(step, x, o):
      del step  # Unused.
      o[...] = x[...]

    mesh = (
        pltpu.TensorCoreMesh(axis_name='core', num_cores=1)
        if use_compiler_pipeline_emitter
        else pltpu.TensorCoreMesh(axis_name='core')
    )

    @jax.jit
    def fn(x):
      out_type = jax.ShapeDtypeStruct(x.shape[1:], x.dtype)

      @pl.kernel(
          out_type=out_type,
          mesh=mesh,
          compiler_params=pltpu.CompilerParams(
              use_compiler_pipeline_emitter=use_compiler_pipeline_emitter
          ),
      )
      def run_kernel(x_ref, o_ref):
        x_ref = x_ref.at[1, ...]
        bs = x_ref.shape[:-1] + (256,)
        idx_map = lambda i: (0,) * (x_ref.ndim - 1) + (i,)
        pltpu.emit_pipeline(
            body, grid=(jnp.array(2),) if dynamic_grid else (2,),
            in_specs=[pl.BlockSpec(bs, idx_map)],
            out_specs=[pl.BlockSpec(bs, idx_map)],
            dimension_semantics=(pltpu.ARBITRARY,),
            _explicit_indices=True,
        )(x_ref, o_ref)
      return run_kernel(x)

    x = jnp.arange(2 * 16 * 512, dtype=jnp.float32).reshape((2, 16, 512))
    if use_compiler_pipeline_emitter:
      with self.assertRaisesRegex(ValueError, 'without slicing, transforms'):
        fn(x)
    else:
      np.testing.assert_allclose(fn(x), x[1, ...])

  @parameterized.product(dynamic_grid=[True, False])
  def test_transformed_refs_as_inputs_nested(self, dynamic_grid):
    def fn(x):
      out_type = jax.ShapeDtypeStruct(x.shape[1:], x.dtype)

      @pl.kernel(out_type=out_type, mesh=pltpu.TensorCoreMesh(axis_name='core'))
      def run_kernel(x_ref, o_ref):
        x_ref = x_ref.at[1, ...]

        def outer_body(outer_step, outer_x, outer_o):
          del outer_step  # Unused.
          def inner_body(step, x, o):
            del step  # Unused.
            o[...] = x[...]

          pltpu.emit_pipeline(
              inner_body, grid=(jnp.array(2),) if dynamic_grid else (2,),
              in_specs=[pl.BlockSpec((16, 128), lambda i: (0, i))],
              out_specs=[pl.BlockSpec((16, 128), lambda i: (0, i))],
              dimension_semantics=(pltpu.PARALLEL,),
              _explicit_indices=True,
          )(outer_x, outer_o)

        pltpu.emit_pipeline(
            outer_body, grid=(jnp.array(2),) if dynamic_grid else (2,),
            in_specs=[pl.BlockSpec((16, 256), lambda i: (0, i))],
            out_specs=[pl.BlockSpec((16, 256), lambda i: (0, i))],
            dimension_semantics=(pltpu.PARALLEL,),
            _explicit_indices=True,
        )(x_ref, o_ref)
      return run_kernel(x)

    x = jnp.arange(2 * 16 * 512, dtype=jnp.float32).reshape((2, 16, 512))
    np.testing.assert_allclose(fn(x), x[1, ...])

  @parameterized.product(dynamic_grid=[True, False])
  def test_transformed_refs_as_inputs_nested_uneven(
      self, dynamic_grid):
    def fn(x):
      out_type = jax.ShapeDtypeStruct((256, 128), x.dtype)

      @pl.kernel(out_type=out_type, mesh=pltpu.TensorCoreMesh(axis_name='core'))
      def run_kernel(x_ref, o_ref):
        def outer_body(outer_step, outer_x, outer_o):
          del outer_step  # Unused.
          outer_o[...] = jnp.zeros(outer_o.shape, outer_o.dtype)
          tx = outer_x.at[0:128, :].at[pl.ds(0, 64), :]
          to = outer_o.at[pl.ds(0, 64), :]

          def inner_body(step, x, o):
            del step  # Unused.
            o[...] = x[...]

          pltpu.emit_pipeline(
              inner_body, grid=(jnp.array(2),) if dynamic_grid else (2,),
              in_specs=[pl.BlockSpec((32, 128), lambda i: (i, 0))],
              out_specs=[pl.BlockSpec((32, 128), lambda i: (i, 0))],
              dimension_semantics=(pltpu.PARALLEL,),
              _explicit_indices=True,
          )(tx, to)

        pltpu.emit_pipeline(
            outer_body, grid=(jnp.array(2),) if dynamic_grid else (2,),
            in_specs=[pl.BlockSpec((256, 128), lambda i: (i, 0))],
            out_specs=[pl.BlockSpec((128, 128), lambda i: (i, 0))],
            dimension_semantics=(pltpu.PARALLEL,),
            _explicit_indices=True,
        )(x_ref, o_ref)
      return run_kernel(x)

    x = jnp.arange(512 * 128, dtype=jnp.float32).reshape((512, 128))
    expected = jnp.zeros((256, 128), dtype=jnp.float32)
    expected = expected.at[0:64, :].set(x[0:64, :])
    expected = expected.at[128:192, :].set(x[256:320, :])
    np.testing.assert_allclose(fn(x), expected)

  @parameterized.product(dynamic_grid=[True, False])
  def test_transformed_refs_as_inputs_nested_bitcast(self, dynamic_grid):
    from jax._src.state import utils as state_utils

    @jax.jit
    def fn(x):
      out_type = jax.ShapeDtypeStruct(x.shape, x.dtype)

      @pl.kernel(out_type=out_type, mesh=pltpu.TensorCoreMesh(axis_name='core'))
      def run_kernel(x_ref, o_ref):
        def outer_body(outer_step, outer_x, outer_o):
          del outer_step  # Unused.
          tx = outer_x.bitcast(jnp.int16)
          to = outer_o.bitcast(jnp.int16)
          def inner_body(step, x, o):
            del step  # Unused.
            o[...] = x[...]
          pltpu.emit_pipeline(
              inner_body, grid=(jnp.array(4),) if dynamic_grid else (4,),
              in_specs=[pl.BlockSpec((64, 128), lambda i: (i, 0))],
              out_specs=[pl.BlockSpec((64, 128), lambda i: (i, 0))],
              dimension_semantics=(pltpu.PARALLEL,),
              _explicit_indices=True,
          )(tx, to)

        pltpu.emit_pipeline(
            outer_body, grid=(jnp.array(2),) if dynamic_grid else (2,),
            in_specs=[pl.BlockSpec((128, 128), lambda i: (i, 0))],
            out_specs=[pl.BlockSpec((128, 128), lambda i: (i, 0))],
            dimension_semantics=(pltpu.PARALLEL,),
            _explicit_indices=True,
        )(x_ref, o_ref)
      return run_kernel(x)

    x = jnp.arange(256 * 128, dtype=jnp.float32).reshape((256, 128))
    x_i16 = state_utils.bitcast(x, jnp.int16)
    expected_i16 = jnp.zeros((512, 128), dtype=jnp.int16)
    expected_i16 = expected_i16.at[0:256, :].set(x_i16[0:256, :])
    expected_i16 = expected_i16.at[256:512, :].set(x_i16[256:512, :])
    np.testing.assert_allclose(
        fn(x), state_utils.bitcast(expected_i16, jnp.float32))

  @parameterized.product(dynamic_grid=[True, False])
  def test_transformed_refs_as_inputs_nested_3level(
      self, dynamic_grid):
    @jax.jit
    def fn(x):
      out_type = jax.ShapeDtypeStruct(x.shape[1:], x.dtype)

      @pl.kernel(out_type=out_type, mesh=pltpu.TensorCoreMesh(axis_name='core'))
      def run_kernel(x_ref, o_ref):
        x_ref = x_ref.at[1, ...]
        def outer_body(outer_step, outer_x, outer_o):
          del outer_step  # Unused.
          def middle_body(middle_step, middle_x, middle_o):
            del middle_step  # Unused.
            def inner_body(step, x, o):
              del step  # Unused.
              o[...] = x[...]

            pltpu.emit_pipeline(
                inner_body, grid=(jnp.array(8),) if dynamic_grid else (8,),
                in_specs=[pl.BlockSpec((16, 512), lambda i: (0, i))],
                out_specs=[pl.BlockSpec((16, 512), lambda i: (0, i))],
                dimension_semantics=(pltpu.PARALLEL,),
                _explicit_indices=True,
            )(middle_x, middle_o)

          pltpu.emit_pipeline(
              middle_body, grid=(jnp.array(8),) if dynamic_grid else (8,),
              in_specs=[pl.BlockSpec((16, 4096), lambda i: (0, i))],
              out_specs=[pl.BlockSpec((16, 4096), lambda i: (0, i))],
              dimension_semantics=(pltpu.PARALLEL,),
              _explicit_indices=True,
          )(outer_x, outer_o)

        pltpu.emit_pipeline(
            outer_body, grid=(jnp.array(8),) if dynamic_grid else (8,),
            in_specs=[pl.BlockSpec((16, 32768), lambda i: (0, i))],
            out_specs=[pl.BlockSpec((16, 32768), lambda i: (0, i))],
            dimension_semantics=(pltpu.PARALLEL,),
            _explicit_indices=True,
        )(x_ref, o_ref)
      return run_kernel(x)

    x = jnp.arange(2 * 16 * 262144, dtype=jnp.float32).reshape((2, 16, 262144))
    np.testing.assert_allclose(fn(x), x[1, ...])

  @parameterized.product(dynamic_grid=[True, False])
  def test_transformed_refs_as_inputs_nested_hbm_passthrough(
      self, dynamic_grid
  ):

    @jax.jit
    def fn(x, y):
      out_type = jax.ShapeDtypeStruct(x.shape[1:], x.dtype)

      @pl.kernel(out_type=out_type, mesh=pltpu.TensorCoreMesh(axis_name='core'))
      def run_kernel(x_ref, y_ref, o_ref):
        x_ref = x_ref.at[1, ...]
        y_scratch = jax.empty_ref(
            jax.ShapeDtypeStruct((16, 512), jnp.float32), pltpu.VMEM)
        def outer_body(outer_step, outer_x, outer_o):
          del outer_step  # Unused.
          pltpu.sync_copy(y_ref, y_scratch)
          def inner_body(step, x, o):
            del step  # Unused.
            o[...] = x[...] + y_scratch[...]
          pltpu.emit_pipeline(
              inner_body, grid=(jnp.array(8),) if dynamic_grid else (8,),
              in_specs=[pl.BlockSpec((16, 512), lambda i: (0, i))],
              out_specs=[pl.BlockSpec((16, 512), lambda i: (0, i))],
              dimension_semantics=(pltpu.PARALLEL,),
              _explicit_indices=True,
          )(outer_x, outer_o)

        pltpu.emit_pipeline(
            outer_body, grid=(jnp.array(8),) if dynamic_grid else (8,),
            in_specs=[pl.BlockSpec((16, 4096), lambda i: (0, i))],
            out_specs=[pl.BlockSpec((16, 4096), lambda i: (0, i))],
            dimension_semantics=(pltpu.PARALLEL,),
            _explicit_indices=True,
        )(x_ref, o_ref)

      return run_kernel(x, y)

    x = jnp.arange(2 * 16 * 32768, dtype=jnp.float32).reshape((2, 16, 32768))
    y = jnp.ones((16, 512), dtype=jnp.float32)
    np.testing.assert_allclose(fn(x, y), x[1, ...] + 1)

  @parameterized.product(dynamic_grid=[True, False])
  def test_transformed_refs_as_inputs_nested_mixed_grids(
      self, dynamic_grid):

    @jax.jit
    def fn(x):
      out_type = jax.ShapeDtypeStruct(x.shape[1:], x.dtype)

      @pl.kernel(out_type=out_type, mesh=pltpu.TensorCoreMesh(axis_name='core'))
      def run_kernel(x_ref, o_ref):
        x_ref = x_ref.at[1, ...]
        def outer_body(outer_step, outer_x, outer_o):
          del outer_step  # Unused.
          def inner_body(step, x, o):
            del step  # Unused.
            o[...] = x[...]

          pltpu.emit_pipeline(
              inner_body, grid=(jnp.array(8),) if dynamic_grid else (8,),
              in_specs=[pl.BlockSpec((32, 512), lambda i: (0, i))],
              out_specs=[pl.BlockSpec((32, 512), lambda i: (0, i))],
              dimension_semantics=(pltpu.PARALLEL,),
              _explicit_indices=True,
          )(outer_x, outer_o)

        pltpu.emit_pipeline(
            outer_body, grid=(jnp.array(8), jnp.array(8)) if dynamic_grid else (8, 8),
            in_specs=[pl.BlockSpec((32, 4096), lambda i, j: (i, j))],
            out_specs=[pl.BlockSpec((32, 4096), lambda i, j: (i, j))],
            dimension_semantics=(pltpu.PARALLEL, pltpu.PARALLEL),
            _explicit_indices=True,
        )(x_ref, o_ref)
      return run_kernel(x)

    x = jnp.arange(2 * 256 * 32768, dtype=jnp.float32).reshape((2, 256, 32768))
    np.testing.assert_allclose(fn(x), x[1, ...])

  @parameterized.product(dynamic_grid=[True, False])
  def test_transformed_refs_as_inputs_nested_sequential(
      self, dynamic_grid):

    @jax.jit
    def fn(x):
      out_type = jax.ShapeDtypeStruct(x.shape[1:], x.dtype)

      @pl.kernel(out_type=out_type, mesh=pltpu.TensorCoreMesh(axis_name='core'))
      def run_kernel(x_ref, o_ref):
        x_ref = x_ref.at[1, ...]

        def outer_body(outer_step, outer_x, outer_o):
          del outer_step  # Unused.
          tmp = jax.empty_ref(
              jax.ShapeDtypeStruct((16, 4096), jnp.float32), pltpu.VMEM)

          def inner_body_1(step, x, o):
            del step  # Unused.
            o[...] = x[...] * 2

          def inner_body_2(step, x, o):
            del step  # Unused.
            o[...] = x[...] + 1

          pltpu.emit_pipeline(
              inner_body_1, grid=(jnp.array(8),) if dynamic_grid else (8,),
              in_specs=[pl.BlockSpec((16, 512), lambda i: (0, i))],
              out_specs=[pl.BlockSpec((16, 512), lambda i: (0, i))],
              dimension_semantics=(pltpu.PARALLEL,),
              _explicit_indices=True,
          )(outer_x, tmp)
          pltpu.emit_pipeline(
              inner_body_2, grid=(jnp.array(8),) if dynamic_grid else (8,),
              in_specs=[pl.BlockSpec((16, 512), lambda i: (0, i))],
              out_specs=[pl.BlockSpec((16, 512), lambda i: (0, i))],
              dimension_semantics=(pltpu.PARALLEL,),
              _explicit_indices=True,
          )(tmp, outer_o)
        pltpu.emit_pipeline(
            outer_body, grid=(jnp.array(8),) if dynamic_grid else (8,),
            in_specs=[pl.BlockSpec((16, 4096), lambda i: (0, i))],
            out_specs=[pl.BlockSpec((16, 4096), lambda i: (0, i))],
            dimension_semantics=(pltpu.PARALLEL,),
            _explicit_indices=True,
        )(x_ref, o_ref)
      return run_kernel(x)

    x = jnp.arange(2 * 16 * 32768, dtype=jnp.float32).reshape((2, 16, 32768))
    np.testing.assert_allclose(fn(x), x[1, ...] * 2 + 1)


class EmitPipelineVmapTest(jtu.JaxTestCase):

  def setUp(self):
    if not jtu.is_device_tpu_at_least(5):
      self.skipTest('Only works with TPU v5')
    super().setUp()

  def _run_basic_test(self, dynamic_grid, use_vmap, index_map_factory,
                      body_factory=None, expected_fn=None):
    if use_vmap and not jax.config.jax_use_emit_pipeline_primitive:
      self.skipTest('vmap requires jax_use_emit_pipeline_primitive enabled.')

    if use_vmap:
      x_shape, block_shape = (4, 16, 256), (16, 128)
    else:
      x_shape, block_shape = (512,), (256,)

    out_type = jax.ShapeDtypeStruct(x_shape, jnp.float32)

    @pl.kernel(out_type=out_type, mesh=pltpu.TensorCoreMesh(axis_name='core'))
    def run_kernel(x_ref, o_ref):
      index_map = index_map_factory(use_vmap)
      if body_factory:
        body = body_factory(block_shape)
      else:
        def body(step, x, o):
          del step  # Unused.
          o[...] = x[...]

      transform = jax.vmap if use_vmap else lambda x: x
      transform(pltpu.emit_pipeline(
          body,
          grid=(jnp.array(2,),) if dynamic_grid else (2,),
          in_specs=[pl.BlockSpec(block_shape, index_map)],
          out_specs=[pl.BlockSpec(block_shape, index_map)],
          _explicit_indices=True,
      ))(x_ref, o_ref)

    x = jnp.arange(np.prod(x_shape), dtype=jnp.float32).reshape(x_shape)
    out = run_kernel(x)
    expected = expected_fn(x) if expected_fn else x
    np.testing.assert_allclose(out, expected)

  @parameterized.product(dynamic_grid=[True, False], use_vmap=[True, False])
  def test_index_map(self, dynamic_grid, use_vmap):
    def index_map_factory(use_vmap):
      const_val = jnp.array(17)
      if use_vmap:
        return lambda i: (0, i + const_val - 17)
      return lambda i: (i + const_val - 17,)
    self._run_basic_test(dynamic_grid, use_vmap, index_map_factory)

  @parameterized.product(dynamic_grid=[True, False], use_vmap=[True, False])
  def test_copy(self, dynamic_grid, use_vmap):
    self._run_basic_test(
        dynamic_grid, use_vmap,
        lambda use_vmap: (lambda i: (0, i)) if use_vmap else (lambda i: (i,))
    )

  @parameterized.product(dynamic_grid=[True, False], use_vmap=[True, False])
  def test_copy_and_index_map_and_body_const(self, dynamic_grid, use_vmap):
    def index_map_factory(use_vmap):
      const_val = jnp.array(17)  # close over the const_val
      if use_vmap:
        return lambda i: (0, i + const_val - 17)
      return lambda i: (i + const_val - 17,)

    def body_factory(block_shape):
      const_2 = jax.empty_ref(
          jax.ShapeDtypeStruct(block_shape, jnp.float32), pltpu.VMEM)
      const_2[...] = 5 * jnp.ones_like(const_2)
      def body(step, x, o):
        del step  # Unused.
        o[...] = x[...] + const_2[...]
      return body

    self._run_basic_test(
        dynamic_grid, use_vmap, index_map_factory,
        body_factory=body_factory, expected_fn=lambda x: x + 5
    )

  @parameterized.product(dynamic_grid=[True, False])
  def test_vmap_with_explicit_indices(self, dynamic_grid):
    if not jax.config.jax_use_emit_pipeline_primitive:
      self.skipTest('vmap requires jax_use_emit_pipeline_primitive == True.')

    grid_size = 4
    out_type = jax.ShapeDtypeStruct((3, 16, 128 * grid_size), jnp.int32)
    mesh = pltpu.TensorCoreMesh(axis_name='core')

    @pl.kernel(out_type=out_type, mesh=mesh)
    def run_kernel(o_ref):
      def body(ps, o_ref):
        o_ref[...] = jnp.broadcast_to(ps.index[1], o_ref.shape)

      grid = (1, jnp.array(grid_size),) if dynamic_grid else (1, grid_size)
      jax.vmap(
          pltpu.emit_pipeline(
              body,
              grid=grid,
              out_specs=[pl.BlockSpec((16, 128,), lambda _, i: (0, i))],
              _explicit_indices=True,
          )
      )(o_ref)

    expected = jnp.repeat(jnp.arange(grid_size), 128)[None, None, :]
    expected = jnp.broadcast_to(expected, (3, 16, grid_size * 128))
    out = run_kernel()
    np.testing.assert_allclose(out, expected)

  @parameterized.product(dynamic_grid=[True, False])
  @jtu.ignore_warning(category=DeprecationWarning)
  def test_num_programs_vmap(self, dynamic_grid):
    if deprecations.is_accelerated('jax-pallas-tpu-emit-pipeline-indices'):
      self.skipTest('Implicit pipeline indices are disallowed.')
    if not jax.config.jax_use_emit_pipeline_primitive:
      self.skipTest('vmap requires jax_use_emit_pipeline_primitive == True.')

    grid_size = 4
    out_type = jax.ShapeDtypeStruct((3, 16, 128 * grid_size), jnp.int32)
    mesh = pltpu.TensorCoreMesh(axis_name='core')

    @pl.kernel(out_type=out_type, mesh=mesh)
    def run_kernel(x_ref, o_ref):
      def body(_, o_ref):
        o_ref[...] = jnp.broadcast_to(pl.num_programs(1), o_ref.shape)

      grid = (1, jnp.array(grid_size),) if dynamic_grid else (1, grid_size)
      jax.vmap(
          pltpu.emit_pipeline(
              body,
              grid=grid,
              in_specs=[pl.BlockSpec((16, 128,), lambda _, i: (0, i))],
              out_specs=[pl.BlockSpec((16, 128,), lambda _, i: (0, i))],
              _explicit_indices=False,
          )
      )(x_ref, o_ref)

    x = jnp.zeros((3, 16, grid_size * 128), dtype=jnp.int32)
    out = run_kernel(x)
    np.testing.assert_allclose(out, jnp.full_like(out, grid_size))

  @parameterized.product(dynamic_grid=[True, False])
  @jtu.ignore_warning(category=DeprecationWarning)
  def test_num_programs_index_map_vmap(self, dynamic_grid):
    if deprecations.is_accelerated('jax-pallas-tpu-emit-pipeline-indices'):
      self.skipTest('Implicit pipeline indices are disallowed.')
    if not jax.config.jax_use_emit_pipeline_primitive:
      self.skipTest('vmap requires jax_use_emit_pipeline_primitive == True.')
    grid_size = 4
    out_type = jax.ShapeDtypeStruct((3, 16, 128 * grid_size), jnp.int32)
    mesh = pltpu.TensorCoreMesh(axis_name='core')

    @pl.kernel(out_type=out_type, mesh=mesh)
    def run_kernel(x_ref, o_ref):
      def body(x_ref, o_ref):
        o_ref[...] = x_ref[...]

      grid = (1, jnp.array(grid_size),) if dynamic_grid else (1, grid_size)
      jax.vmap(
          pltpu.emit_pipeline(
              body,
              grid=grid,
              in_specs=[pl.BlockSpec(
                  (16, 128,), lambda _, i: (0, pl.num_programs(1) - 1 - i))],
              out_specs=[pl.BlockSpec((16, 128,), lambda _, i: (0, i))],
              _explicit_indices=False,
          )
      )(x_ref, o_ref)

    x = jnp.arange(3 * 16 * grid_size * 128, dtype=jnp.int32).reshape(
        (3, 16, grid_size * 128)
    )
    out = jax.jit(run_kernel)(x)

    # We expect the output blocks to be reversed along the last dimension.
    expected_out = np.zeros_like(x)
    for batch in range(3):
      for block_idx in range(grid_size):
        input_block_idx = grid_size - 1 - block_idx
        expected_out[batch, :, block_idx * 128 : (block_idx + 1) * 128] = (
            x[batch, :, input_block_idx * 128 : (input_block_idx + 1) * 128])
    np.testing.assert_allclose(out, expected_out)

  @parameterized.product(dynamic_grid=[True, False])
  @jtu.ignore_warning(category=DeprecationWarning)
  def test_num_programs_index_map_and_body_vmap(self, dynamic_grid):
    if deprecations.is_accelerated('jax-pallas-tpu-emit-pipeline-indices'):
      self.skipTest('Implicit pipeline indices are disallowed.')
    if not jax.config.jax_use_emit_pipeline_primitive:
      self.skipTest('vmap requires jax_use_emit_pipeline_primitive == True.')
    grid_size = 4
    out_type = jax.ShapeDtypeStruct((3, 16, 128 * grid_size), jnp.int32)
    mesh = pltpu.TensorCoreMesh(axis_name='core')

    @pl.kernel(out_type=out_type, mesh=mesh)
    def run_kernel(x_ref, o_ref):
      def body(x_ref, o_ref):
        o_ref[...] = x_ref[...] + pl.num_programs(1)

      grid = (1, jnp.array(grid_size),) if dynamic_grid else (1, grid_size)
      jax.vmap(
          pltpu.emit_pipeline(
              body,
              grid=grid,
              in_specs=[pl.BlockSpec(
                  (16, 128,), lambda _, i: (0, pl.num_programs(1) - 1 - i))],
              out_specs=[pl.BlockSpec(
                  (16, 128,), lambda _, i: (0, pl.num_programs(1) - 1 - i))],
              core_axis_name='core',
              dimension_semantics=(pltpu.ARBITRARY, pltpu.ARBITRARY),
              _explicit_indices=False,
          )
      )(x_ref, o_ref)

    x = jnp.arange(3 * 16 * grid_size * 128, dtype=jnp.int32).reshape(
        (3, 16, grid_size * 128)
    )
    out = jax.jit(run_kernel)(x)
    expected_out = x + grid_size
    np.testing.assert_allclose(out, expected_out)

  @parameterized.product(dynamic_grid=[True, False])
  def test_vmap_megacore_partitions_batch_axis(self, dynamic_grid):
    if not jax.config.jax_use_emit_pipeline_primitive:
      self.skipTest('vmap requires jax_use_emit_pipeline_primitive == True.')
    num_cores = pltpu.get_tpu_info().num_cores
    grid_size = 3
    out_type = jax.ShapeDtypeStruct((num_cores, 16, 128 * grid_size), jnp.int32)
    mesh = pltpu.TensorCoreMesh(axis_name='core')

    @pl.kernel(out_type=out_type, mesh=mesh)
    def run_kernel(x_ref, o_ref):
      core_id = jax.lax.axis_index('core')
      grid = (1, jnp.array(grid_size)) if dynamic_grid else (1, grid_size)

      def body(step, x_ref, o_ref):
        del step  # Unused.
        o_ref[...] = x_ref[...] + grid[1] + 100 * core_id

      jax.vmap(
          pltpu.emit_pipeline(
              body,
              grid=grid,
              in_specs=[
                  pl.BlockSpec(
                      (16, 128), lambda _, i: (0, grid[1] - 1 - i)
                  )
              ],
              out_specs=[
                  pl.BlockSpec(
                      (16, 128), lambda _, i: (0, grid[1] - 1 - i)
                  )
              ],
              core_axis_name='core',
              dimension_semantics=(pltpu.ARBITRARY, pltpu.PARALLEL),
              _explicit_indices=True,
          )
      )(x_ref, o_ref)

    x = jnp.arange(num_cores * 16 * grid_size * 128, dtype=jnp.int32).reshape(
        (num_cores, 16, grid_size * 128)
    )
    out = jax.jit(run_kernel)(x)
    expected_out = (
        x
        + grid_size
        + 100 * jnp.arange(num_cores, dtype=jnp.int32)[:, None, None]
    )
    np.testing.assert_allclose(out, expected_out)

  @parameterized.product(dynamic_grid=[True, False])
  @jtu.ignore_warning(category=DeprecationWarning)
  def test_program_id_vmap(self, dynamic_grid):
    if deprecations.is_accelerated('jax-pallas-tpu-emit-pipeline-indices'):
      self.skipTest('Implicit pipeline indices are disallowed.')
    if not jax.config.jax_use_emit_pipeline_primitive:
      self.skipTest('vmap requires jax_use_emit_pipeline_primitive == True.')

    grid_size = 4
    out_type = jax.ShapeDtypeStruct((3, 16, 128 * grid_size), jnp.int32)
    mesh = pltpu.TensorCoreMesh(axis_name='core')

    @pl.kernel(out_type=out_type, mesh=mesh)
    def run_kernel(x_ref, o_ref):
      def body(_, o_ref):
        o_ref[...] = jnp.broadcast_to(pl.program_id(1), o_ref.shape)

      grid = (1, jnp.array(grid_size),) if dynamic_grid else (1, grid_size)
      jax.vmap(
          pltpu.emit_pipeline(
              body,
              grid=grid,
              in_specs=[pl.BlockSpec((16, 128,), lambda _, i: (0, i))],
              out_specs=[
                  pl.BlockSpec((16, 128,), lambda _, i: (0, i)),
              ],
              _explicit_indices=False,
          )
      )(x_ref, o_ref)

    x = jnp.zeros((3, 16, grid_size * 128), dtype=jnp.int32)
    out = run_kernel(x)
    expected_out = np.zeros_like(x)
    for i in range(grid_size):
      expected_out[:, :, i * 128 : (i + 1) * 128] = i
    np.testing.assert_allclose(out, expected_out)

  @parameterized.product(dynamic_grid=[True, False], use_vmap=[True, False])
  def test_core_index(self, dynamic_grid, use_vmap):
    if use_vmap and not jax.config.jax_use_emit_pipeline_primitive:
      self.skipTest('vmap requires jax_use_emit_pipeline_primitive == True.')

    num_cores = pltpu.get_tpu_info().num_cores
    if use_vmap:
      out_type = jax.ShapeDtypeStruct((4, 16, 128 * num_cores), jnp.float32)
      x_shape = (4, 16, 128 * num_cores)
    else:
      out_type = jax.ShapeDtypeStruct((16, 128 * num_cores), jnp.float32)
      x_shape = (16, 128 * num_cores)

    def body(step, x_ref, o_ref):
      del step  # Unused.
      core_idx = jax.lax.axis_index('core')
      o_ref[...] = x_ref[...] + core_idx.astype(x_ref.dtype)

    @pl.kernel(out_type=out_type, mesh=pltpu.TensorCoreMesh(axis_name='core'))
    def run_kernel(x_ref, o_ref):
      core_idx = jax.lax.axis_index('core')
      scratch_shape = x_shape[:-1] + (128,)
      scratch_src = jax.empty_ref(
          jax.ShapeDtypeStruct(scratch_shape, jnp.float32), pltpu.VMEM
      )
      scratch_dst = jax.empty_ref(
          jax.ShapeDtypeStruct(scratch_shape, jnp.float32), pltpu.VMEM
      )
      pltpu.sync_copy(x_ref.at[..., pl.ds(128 * core_idx, 128)], scratch_src)
      transform = jax.vmap if use_vmap else lambda x: x
      transform(pltpu.emit_pipeline(
          body,
          grid=(jnp.array(1),) if dynamic_grid else (1,),
          in_specs=[pl.BlockSpec((16, 128), lambda i: (0, i))],
          out_specs=[pl.BlockSpec((16, 128), lambda i: (0, i))],
          dimension_semantics=(pltpu.ARBITRARY,),
          _explicit_indices=True,
      ))(scratch_src, scratch_dst)
      pltpu.sync_copy(scratch_dst, o_ref.at[..., pl.ds(128 * core_idx, 128)])

    x = jnp.arange(np.prod(x_shape), dtype=jnp.float32).reshape(x_shape)
    out = jax.jit(run_kernel)(x) if not use_vmap else run_kernel(x)

    expected = jnp.zeros_like(x)
    for c in range(num_cores):
      idx = (slice(None), jax.ds(128 * c, 128))
      if use_vmap:
        idx = (slice(None),) + idx
      expected = expected.at[*idx].set(x[*idx] + c)
    np.testing.assert_allclose(out, expected)

  @parameterized.product(dynamic_grid=[True, False])
  def test_copy_pallas_call(self, dynamic_grid):
    # TODO(rdyro): Add support for this, vmap of pallas_call with emit_pipeline.
    self.skipTest('DMA slicing the 3D batched with a 2D unbatched slice is'
                  ' not implemented.')
    x = jnp.arange(512)[None, :] * jnp.arange(16)[:, None]
    spec = pl.BlockSpec(x.shape, lambda: (0, 0))

    def body(step, x_ref, o_ref):
      del step  # Unused.
      o_ref[...] = x_ref[...]

    def run_kernel(x_ref, o_ref):
      block_shape = x_ref.shape[:-1] + (256,)
      index_map = lambda i: (0,) * (x_ref.ndim - 1) + (i,)
      pltpu.emit_pipeline(
          body,
          grid=(jnp.array(2),) if dynamic_grid else (2,),
          in_specs=[pl.BlockSpec(block_shape, index_map)],
          out_specs=[pl.BlockSpec(block_shape, index_map)],
          dimension_semantics=(pltpu.PARALLEL,),
          _explicit_indices=True,
      )(x_ref, o_ref)

    kernel = pl.pallas_call(
        run_kernel, out_shape=x, in_specs=[spec], out_specs=spec)

    x_ = jnp.broadcast_to(x[None, :], (4, *x.shape))
    out = jax.vmap(kernel)(x_)
    np.testing.assert_allclose(out, x_)

  @parameterized.product(dynamic_grid=[True, False])
  def test_copy_with_allocations(self, dynamic_grid):
    out_type = jax.ShapeDtypeStruct((512,), jnp.float32)

    def body(step, x_ref, o_ref):
      del step  # Unused.
      o_ref[...] = x_ref[...]

    @pl.kernel(out_type=out_type, mesh=pltpu.TensorCoreMesh(axis_name='core'))
    def run_kernel(x_ref, o_ref):
      pipeline_func, make_allocations = pltpu.emit_pipeline_with_allocations(
          body,
          grid=(jnp.array(2,),) if dynamic_grid else (2,),
          in_specs=[pl.BlockSpec((256,), lambda i: (i,))],
          out_specs=[pl.BlockSpec((256,), lambda i: (i,))],
          _explicit_indices=True,
      )
      allocations = make_allocations(x_ref, o_ref)

      @functools.partial(pl.run_scoped, allocs=allocations)
      def _(allocs):
        pipeline_func(x_ref, o_ref, allocations=allocs)

    x = jnp.arange(512, dtype=jnp.float32)
    out = run_kernel(x)
    np.testing.assert_allclose(out, x)


class PallasCallPipelineNonFlatArgsTest(jtu.JaxTestCase):

  def setUp(self):
    if not jtu.is_device_tpu_at_least(5):
      self.skipTest('Only works with TPU v5 or newer.')
    super().setUp()

  @parameterized.product(
      dynamic_grid=[True, False],
      use_vmap=[True, False],
      use_compiler_pipeline_emitter=[False, True],
  )
  def test_non_flat_args(
      self, dynamic_grid, use_vmap, use_compiler_pipeline_emitter
  ):
    if use_vmap and not jax.config.jax_use_emit_pipeline_primitive:
      self.skipTest('Non-primitive emit_pipeline does not support vmap.')
    if use_compiler_pipeline_emitter and (
        dynamic_grid or use_vmap or not jax.config.jax_use_emit_pipeline_primitive
    ):
      self.skipTest('Unsupported with use_compiler_pipeline_emitter.')
    if use_vmap:
      out_type = [(), (jax.ShapeDtypeStruct((4, 512), jnp.float32),
                      jax.ShapeDtypeStruct((4, 512), jnp.float32))]
      x_shape = (4, 512)
    else:
      out_type = [(), (jax.ShapeDtypeStruct((512,), jnp.float32),
                      jax.ShapeDtypeStruct((512,), jnp.float32))]
      x_shape = (512,)

    def body(step, in_refs, out_refs):
      del step  # Unused.
      out_refs[1][0][...] = in_refs[0][0][...] + in_refs[2][0][...]
      out_refs[1][1][...] = in_refs[2][1][...]

    mesh = (
        pltpu.TensorCoreMesh(axis_name='core', num_cores=1)
        if use_compiler_pipeline_emitter
        else pltpu.TensorCoreMesh(axis_name='core')
    )

    @pl.kernel(
        out_type=out_type,
        mesh=mesh,
        compiler_params=pltpu.CompilerParams(
            use_compiler_pipeline_emitter=use_compiler_pipeline_emitter
        ),
    )
    def run_kernel(x_ref, y_ref, z_ref, out_xy_ref, out_z_ref):
      in_specs = ([(pl.BlockSpec((256,), lambda i: (i,)),), (),
                  (pl.BlockSpec((256,), lambda i: (i,)),
                    pl.BlockSpec((256,), lambda i: (i,)))],)
      out_specs = ( [(), (pl.BlockSpec((256,), lambda i: (i,)),
                          pl.BlockSpec((256,), lambda i: (i,)))], )
      transform = jax.vmap if use_vmap else lambda x: x
      transform(pltpu.emit_pipeline(
          body, grid=(jnp.array(2,),) if dynamic_grid else (2,),
          in_specs=in_specs, out_specs=out_specs,
          _explicit_indices=True,
      ))([(x_ref,), (), (y_ref, z_ref)], [out_xy_ref, out_z_ref])

    x = jnp.arange(np.prod(x_shape), dtype=jnp.float32).reshape(x_shape)
    out = run_kernel(x, x * 2, x * 3)
    self.assertLen(out, 2)
    self.assertEqual(out[0], ())
    np.testing.assert_allclose(out[1][0], x + x * 2)
    np.testing.assert_allclose(out[1][1], x * 3)

  @parameterized.product(
      dynamic_grid=[True, False],
      use_vmap=[True, False],
      use_compiler_pipeline_emitter=[False, True],
  )
  def test_non_flat_args_and_scratch(
      self, dynamic_grid, use_vmap, use_compiler_pipeline_emitter
  ):
    if not jax.config.jax_use_emit_pipeline_primitive:
      self.skipTest('Requires jax_use_emit_pipeline_primitive')
    if use_compiler_pipeline_emitter and (dynamic_grid or use_vmap):
      self.skipTest('Unsupported with use_compiler_pipeline_emitter.')

    if use_vmap:
      out_type = [(), (jax.ShapeDtypeStruct((4, 512), jnp.float32),
                       jax.ShapeDtypeStruct((4, 512), jnp.float32))]
      x_shape = (4, 512)
    else:
      out_type = [(), (jax.ShapeDtypeStruct((512,), jnp.float32),
                       jax.ShapeDtypeStruct((512,), jnp.float32))]
      x_shape = (512,)

    def body(step, in_refs, out_refs):
      del step  # Unused.
      scratch1 = jax.empty_ref(
          jax.ShapeDtypeStruct((256,), jnp.float32), memory_space=pltpu.VMEM
      )
      scratch2 = jax.empty_ref(
          jax.ShapeDtypeStruct((256,), jnp.float32), memory_space=pltpu.VMEM
      )
      scratch2_list = [scratch2]
      scratch1[...] = in_refs[0][0][...] + in_refs[2][0][...]
      out_refs[1][0][...] = scratch1[...]
      scratch2_list[0][...] = in_refs[2][1][...]
      out_refs[1][1][...] = scratch2_list[0][...]

    mesh = (
        pltpu.TensorCoreMesh(axis_name='core', num_cores=1)
        if use_compiler_pipeline_emitter
        else pltpu.TensorCoreMesh(axis_name='core')
    )

    @pl.kernel(
        out_type=out_type,
        mesh=mesh,
        compiler_params=pltpu.CompilerParams(
            use_compiler_pipeline_emitter=use_compiler_pipeline_emitter
        ),
    )
    def run_kernel(x_ref, y_ref, z_ref, out_xy_ref, out_z_ref):
      in_specs = ([(pl.BlockSpec((256,), lambda i: (i,)),), (),
                   (pl.BlockSpec((256,), lambda i: (i,)),
                    pl.BlockSpec((256,), lambda i: (i,)))],)
      out_specs = ( [(), (pl.BlockSpec((256,), lambda i: (i,)),
                          pl.BlockSpec((256,), lambda i: (i,)))],)
      transform = jax.vmap if use_vmap else lambda x: x

      transform(pltpu.emit_pipeline(
          body, grid=(jnp.array(2,),) if dynamic_grid else (2,),
          in_specs=in_specs, out_specs=out_specs,
          _explicit_indices=True,
      ))([(x_ref,), (), (y_ref, z_ref)], [out_xy_ref, out_z_ref])

    x = jnp.arange(np.prod(x_shape), dtype=jnp.float32).reshape(x_shape)
    out = run_kernel(x, x * 2, x * 3)
    self.assertLen(out, 2)
    self.assertEqual(out[0], ())
    np.testing.assert_allclose(out[1][0], x + x * 2)
    np.testing.assert_allclose(out[1][1], x * 3)

  @parameterized.product(dynamic_grid=[True, False])
  def test_non_flat_args_nested(self, dynamic_grid):
    out_type = [(), (jax.ShapeDtypeStruct((512,), jnp.float32),
                     jax.ShapeDtypeStruct((512,), jnp.float32))]

    def outer_body(outer_step, outer_in, outer_out):
      del outer_step  # Unused.
      def inner_body(step, in_refs, out_refs):
        del step  # Unused.
        out_refs[1][0][...] = in_refs[0][0][...] + in_refs[2][0][...]
        out_refs[1][1][...] = in_refs[2][1][...]

      pltpu.emit_pipeline(
          inner_body, grid=(jnp.array(2,),) if dynamic_grid else (2,),
          in_specs=([ (pl.BlockSpec((128,), lambda i: (i,)),), (),
                      (pl.BlockSpec((128,), lambda i: (i,)),
                       pl.BlockSpec((128,), lambda i: (i,))) ],),
          out_specs=([ (), (pl.BlockSpec((128,), lambda i: (i,)),
                            pl.BlockSpec((128,), lambda i: (i,))) ],),
          _explicit_indices=True,
      )(outer_in, outer_out)

    @pl.kernel(out_type=out_type, mesh=pltpu.TensorCoreMesh(axis_name='core'))
    def run_kernel(x_ref, y_ref, z_ref, out_xy_ref, out_z_ref):
      in_specs = ([(pl.BlockSpec((256,), lambda i: (i,)),), (),
                   (pl.BlockSpec((256,), lambda i: (i,)),
                    pl.BlockSpec((256,), lambda i: (i,)))],)
      out_specs = ( [(), (pl.BlockSpec((256,), lambda i: (i,)),
                          pl.BlockSpec((256,), lambda i: (i,)))], )

      pltpu.emit_pipeline(
          outer_body, grid=(jnp.array(2,),) if dynamic_grid else (2,),
          in_specs=in_specs, out_specs=out_specs,
          _explicit_indices=True,
      )([(x_ref,), (), (y_ref, z_ref)], [out_xy_ref, out_z_ref])

    x = jnp.arange(512, dtype=jnp.float32)
    out = run_kernel(x, x * 2, x * 3)
    self.assertLen(out, 2)
    self.assertEqual(out[0], ())
    np.testing.assert_allclose(out[1][0], x + x * 2)
    np.testing.assert_allclose(out[1][1], x * 3)

  @parameterized.product(dynamic_grid=[True, False])
  def test_non_flat_args_and_scratch_nested(self, dynamic_grid):

    out_type = [(), (jax.ShapeDtypeStruct((512,), jnp.float32),
                     jax.ShapeDtypeStruct((512,), jnp.float32))]

    def outer_body(outer_step, outer_in, outer_out):
      del outer_step  # Unused.
      outer_scratch1 = jax.empty_ref(
          jax.ShapeDtypeStruct((256,), jnp.float32), memory_space=pltpu.VMEM
      )
      outer_scratch2 = jax.empty_ref(
          jax.ShapeDtypeStruct((256,), jnp.float32), memory_space=pltpu.VMEM
      )
      outer_scratch2_list = [outer_scratch2]
      outer_scratch1[...] = outer_in[0][0][...] + outer_in[2][0][...]
      outer_scratch2_list[0][...] = outer_in[2][1][...]

      def inner_body(step, in_refs, out_refs):
        del step  # Unused.
        inner_scratch = jax.empty_ref(
            jax.ShapeDtypeStruct((128,), jnp.float32), memory_space=pltpu.VMEM
        )
        inner_scratch[...] = in_refs[0][0][...]
        out_refs[1][0][...] = inner_scratch[...]
        out_refs[1][1][...] = in_refs[2][0][...]

      pltpu.emit_pipeline(
          inner_body, grid=(jnp.array(2,),) if dynamic_grid else (2,),
          in_specs=([ (pl.BlockSpec((128,), lambda i: (i,)),), (),
                      (pl.BlockSpec((128,), lambda i: (i,)),) ],),
          out_specs=([ (), (pl.BlockSpec((128,), lambda i: (i,)),
                            pl.BlockSpec((128,), lambda i: (i,))) ],),
          _explicit_indices=True,
      )([(outer_scratch1,), (), (outer_scratch2_list[0],)], outer_out)

    @pl.kernel(out_type=out_type, mesh=pltpu.TensorCoreMesh(axis_name='core'))
    def run_kernel(x_ref, y_ref, z_ref, out_xy_ref, out_z_ref):
      in_specs = ([(pl.BlockSpec((256,), lambda i: (i,)),), (),
                   (pl.BlockSpec((256,), lambda i: (i,)),
                    pl.BlockSpec((256,), lambda i: (i,)))],)
      out_specs = ( [(), (pl.BlockSpec((256,), lambda i: (i,)),
                          pl.BlockSpec((256,), lambda i: (i,)))], )
      pltpu.emit_pipeline(
          outer_body, grid=(jnp.array(2,),) if dynamic_grid else (2,),
          in_specs=in_specs, out_specs=out_specs,
          _explicit_indices=True,
      )([(x_ref,), (), (y_ref, z_ref)], [out_xy_ref, out_z_ref])

    x = jnp.arange(512, dtype=jnp.float32)
    out = run_kernel(x, x * 2, x * 3)
    self.assertLen(out, 2)
    self.assertEqual(out[0], ())
    np.testing.assert_allclose(out[1][0], x + x * 2)
    np.testing.assert_allclose(out[1][1], x * 3)


class PallasCallPipelineEffectsTest(jtu.JaxTestCase):
  def setUp(self):
    self.enter_context(config.use_emit_pipeline_primitive(True))
    super().setUp()

  def test_basic_pipeline_effects(self):
    def body(step, x, y, o):
      del step  # Unused.
      o[...] = x[...] + y[...]

    def kernel(x_ref, y_ref, o_ref):
      pltpu.emit_pipeline(
          body, grid=(2,),
          in_specs=[pl.BlockSpec((256,), lambda i: (i,)), pl.BlockSpec((256,), lambda i: (i,))],
          out_specs=[pl.BlockSpec((256,), lambda i: (i,))],
          _explicit_indices=True,
      )(x_ref, y_ref, o_ref)

    jaxpr = jax.make_jaxpr(kernel)(
        state.shaped_array_ref((512,), jnp.float32),
        state.shaped_array_ref((512,), jnp.float32),
        state.shaped_array_ref((512,), jnp.float32),
    )
    x, y, o = jaxpr.invars
    expected_effects = {state.ReadEffect(x), state.ReadEffect(y),
                        state.WriteEffect(o)}
    self.assertSetEqual(jaxpr.effects, expected_effects)

  def test_no_block_spec_pipeline_effects(self):
    def body(step, x, y, o):
      del step  # Unused.
      o[...] = x[...]

    def kernel(x_ref, y_ref, o_ref):
      pltpu.emit_pipeline(
          body, grid=(2,),
          in_specs=[pl.BlockSpec((256,), lambda i: (i,)), pl.no_block_spec],
          out_specs=[pl.BlockSpec((256,), lambda i: (i,))],
          _explicit_indices=True,
      )(x_ref, y_ref, o_ref)

    jaxpr = jax.make_jaxpr(kernel)(
        state.shaped_array_ref((512,), jnp.float32),
        state.shaped_array_ref((512,), jnp.float32),
        state.shaped_array_ref((512,), jnp.float32),
    )
    x, y, o = jaxpr.invars
    expected_effects = {state.ReadEffect(x), state.WriteEffect(o)}
    self.assertSetEqual(jaxpr.effects, expected_effects)

  def test_dynamic_grid_and_consts_effects(self):
    c = jnp.array(1.5, dtype=jnp.float32)
    def body(step, x, o):
      del step  # Unused.
      o[...] = x[...] * c

    def kernel(d_grid, x_ref, o_ref):
      pltpu.emit_pipeline(
          body, grid=(d_grid,),
          in_specs=[pl.BlockSpec((256,), lambda i: (i,))],
          out_specs=[pl.BlockSpec((256,), lambda i: (i,))],
          _explicit_indices=True,
      )(x_ref, o_ref)

    jaxpr = jax.make_jaxpr(kernel)(
        jax.ShapeDtypeStruct((), jnp.int32),
        state.shaped_array_ref((512,), jnp.float32),
        state.shaped_array_ref((512,), jnp.float32),
    )
    _, x, o = jaxpr.invars
    expected_effects = {state.ReadEffect(x), state.WriteEffect(o)}
    self.assertSetEqual(jaxpr.effects, expected_effects)

  def test_transformed_refs_effects(self):
    def body(step, x, o):
      del step  # Unused.
      o[...] = x[...]

    def kernel(x_ref, o_ref):
      x_slice = x_ref.at[1, ...]
      pltpu.emit_pipeline(
          body, grid=(2,),
          in_specs=[pl.BlockSpec((256,), lambda i: (i,))],
          out_specs=[pl.BlockSpec((256,), lambda i: (i,))],
          _explicit_indices=True,
      )(x_slice, o_ref)

    jaxpr = jax.make_jaxpr(kernel)(
        state.shaped_array_ref((2, 512), jnp.float32),
        state.shaped_array_ref((512,), jnp.float32),
    )
    x, o = jaxpr.invars
    expected_effects = {state.ReadEffect(x), state.WriteEffect(o)}
    self.assertSetEqual(jaxpr.effects, expected_effects)

  @parameterized.product(
      explicit_allocations=[False, True], aliased=[False, True]
  )
  def test_input_window_write_effects(self, explicit_allocations, aliased):
    # A write to an input window reaches the source ref only if the window
    # aliases it (VMEM source), not if it is a private (HBM -> VMEM) buffer.
    def body(step, x, o):
      del step  # Unused.
      x[...] = x[...] + 1.0
      o[...] = x[...]

    pipeline, make_allocations = pltpu.emit_pipeline_with_allocations(
        body,
        grid=(2,),
        in_specs=[pl.BlockSpec((256,), lambda i: (i,))],
        out_specs=[pl.BlockSpec((256,), lambda i: (i,))],
        _explicit_indices=True,
    )

    def kernel(x_ref, o_ref):
      if explicit_allocations:
        pl.run_scoped(
            lambda allocs: pipeline(x_ref, o_ref, allocations=allocs),
            make_allocations(x_ref, o_ref),
        )
      else:
        pipeline(x_ref, o_ref)

    x_memory_space = pltpu.VMEM if aliased else pltpu.HBM
    jaxpr = jax.make_jaxpr(kernel)(
        x_memory_space((512,), jnp.float32).get_ref_aval(),
        pltpu.HBM((512,), jnp.float32).get_ref_aval(),
    )
    x, o = jaxpr.invars
    expected_effects = {state.ReadEffect(x), state.WriteEffect(o)}
    if aliased:
      expected_effects.add(state.WriteEffect(x))
    self.assertSetEqual(jaxpr.effects, expected_effects)

  def test_multi_ref_operand_effects(self):
    # `GatherBlocksRef` copies its blocks from a `(table, block_ids)` operand,
    # so the pipeline reads both refs through the operand's single block spec.
    def body(step, x, o):
      del step  # Unused.
      x[...] = x[...] + 1.0  # Writes its private window, not the table.
      o[...] = x[...]

    def kernel(block_ids_ref, table_ref, o_ref):
      spec = pl.BlockSpec((8, 128), lambda i: (i, 0))
      allocs = (
          GatherBlocksRef.input(spec, jnp.float32),
          pltpu.BufferedRef.output(spec, jnp.float32),
      )
      pl.run_scoped(
          lambda a: pltpu.emit_pipeline(
              body,
              grid=(4,),
              in_specs=[spec],
              out_specs=[spec],
              _explicit_indices=True,
          )((table_ref, block_ids_ref), o_ref, allocations=a),
          allocs,
      )

    jaxpr = jax.make_jaxpr(kernel)(
        pltpu.SMEM((4,), jnp.int32).get_ref_aval(),
        pltpu.HBM((48, 128), jnp.float32).get_ref_aval(),
        pltpu.HBM((32, 128), jnp.float32).get_ref_aval(),
    )
    block_ids, table, o = jaxpr.invars
    self.assertSetEqual(
        jaxpr.effects,
        {
            state.ReadEffect(block_ids),
            state.ReadEffect(table),
            state.WriteEffect(o),
        },
    )
    (run_scoped_eqn,) = jaxpr.eqns
    (eqn,) = [
        e
        for e in run_scoped_eqn.params['jaxpr'].eqns
        if e.primitive.name == 'emit_pipeline'
    ]
    # One block mapping and one body window per block spec.
    self.assertLen(eqn.params['grid_mapping'].block_mappings, 2)
    self.assertEqual(eqn.params['grid_mapping'].num_inputs, 1)
    # The body also gets the `PipelineStep` leaves and the grid size.
    self.assertLen(eqn.params['body_jaxpr'].invars, 3 + 2)

  def test_multi_ref_operand_array_leaf_effects(self):
    # Arrays in a multi-ref operand are not refs, so the pipeline has no
    # effects on them.
    def body(step, x, o):
      del step  # Unused.
      x[...] = x[...] + 1.0
      o[...] = x[...]

    def kernel(block_ids_ref, table_ref, o_ref):
      block_ids = block_ids_ref[...]
      spec = pl.BlockSpec((8, 128), lambda i: (i, 0))
      allocs = (
          GatherBlocksRef.input(spec, jnp.float32),
          pltpu.BufferedRef.output(spec, jnp.float32),
      )
      pl.run_scoped(
          lambda a: pltpu.emit_pipeline(
              body,
              grid=(4,),
              in_specs=[spec],
              out_specs=[spec],
              _explicit_indices=True,
          )((table_ref, block_ids), o_ref, allocations=a),
          allocs,
      )

    jaxpr = jax.make_jaxpr(kernel)(
        pltpu.SMEM((4,), jnp.int32).get_ref_aval(),
        pltpu.HBM((48, 128), jnp.float32).get_ref_aval(),
        pltpu.HBM((32, 128), jnp.float32).get_ref_aval(),
    )
    jax_core.check_jaxpr(jaxpr.jaxpr)
    block_ids_ref, table, o = jaxpr.invars
    self.assertSetEqual(
        jaxpr.effects,
        {
            state.ReadEffect(block_ids_ref),
            state.ReadEffect(table),
            state.WriteEffect(o),
        },
    )

  def test_to_lojax_keeps_lo_operands_whole(self):
    # Lowering a pipeline with a hi operand must not change its lo operands:
    # `TransformedRef`s, multi-ref operands and pytree containers.
    def body(step, x, y, o):
      del step, o  # Unused.
      x[...] = x[...] + y[...]

    def kernel(block_ids_ref, table_ref, y_ref, hi_ref):
      j = block_ids_ref[0]
      spec = pl.BlockSpec((8, 128), lambda i: (i, 0))
      allocs = (
          GatherBlocksRef.input(spec, jnp.float32),
          pltpu.BufferedRef.input(spec, jnp.float32),
      )
      pl.run_scoped(
          lambda a: pltpu.emit_pipeline(
              body,
              grid=(4,),
              in_specs=[spec, spec],
              out_specs=[spec],
              _explicit_indices=True,
          )(
              (table_ref.at[pl.ds(j * 8, 48)], block_ids_ref),
              y_ref.at[j].at[pl.ds(0, 32)],
              (hi_ref,),
              allocations=a,
          ),
          allocs,
      )

    jaxpr = jax.make_jaxpr(kernel)(
        pltpu.SMEM((4,), jnp.int32).get_ref_aval(),
        pltpu.HBM((96, 128), jnp.float32).get_ref_aval(),
        pltpu.HBM((2, 32, 128), jnp.float32).get_ref_aval(),
        pltpu.HBM((32, 128), jnp.float32)
        .get_ref_aval()
        .update(inner_aval=PairType((32, 128), jnp.float32)),
    )
    lo_jaxpr = pe.lower_jaxpr2(jaxpr)
    jax_core.check_jaxpr(lo_jaxpr.jaxpr)
    block_ids_ref, table, y, hi_x0, hi_x1 = lo_jaxpr.jaxpr.invars
    self.assertSetEqual(
        lo_jaxpr.effects,
        {
            state.ReadEffect(block_ids_ref),
            state.ReadEffect(table),
            state.ReadEffect(y),
            state.WriteEffect(hi_x0),
            state.WriteEffect(hi_x1),
        },
    )

    (run_scoped_eqn,) = [
        e for e in lo_jaxpr.eqns if e.primitive.name == 'run_scoped'
    ]
    (eqn,) = [
        e
        for e in run_scoped_eqn.params['jaxpr'].eqns
        if e.primitive.name == 'emit_pipeline'
    ]
    all_args = eqn.params['args_tree'].unflatten(eqn.invars)
    (table_view, ids), y_view, hi_x0_view, hi_x1_view = eqn.params[
        'refs_tree'
    ].unflatten(all_args.refs_flat)
    # One lo operand per lo block mapping, with containers and transforms kept.
    self.assertLen(eqn.params['grid_mapping'].block_mappings, 4)
    self.assertIsInstance(table_view, state.TransformedRef)
    self.assertIsInstance(table_view.ref, jax_core.Var)
    self.assertLen(table_view.transforms, 1)
    self.assertIsInstance(ids, jax_core.Var)
    self.assertIsInstance(y_view, state.TransformedRef)
    self.assertIsInstance(y_view.ref, jax_core.Var)
    self.assertLen(y_view.transforms, 2)
    self.assertIsInstance(hi_x0_view, tuple)
    self.assertLen(hi_x0_view, 1)
    self.assertIsInstance(hi_x1_view, tuple)
    self.assertLen(hi_x1_view, 1)

  def test_to_lojax_multi_ref_operand_with_hi_ref_raises(self):
    def kernel(block_ids_ref, hi_ref, o_ref):
      spec = pl.BlockSpec((8, 128), lambda i: (i, 0))
      allocs = (GatherBlocksRef.input(spec, jnp.float32),)
      pl.run_scoped(
          lambda a: pltpu.emit_pipeline(
              lambda *_: None,
              grid=(4,),
              in_specs=[spec],
              out_specs=[spec],
              _explicit_indices=True,
          )((hi_ref, block_ids_ref), o_ref, allocations=a),
          allocs,
      )

    jaxpr = jax.make_jaxpr(kernel)(
        pltpu.SMEM((4,), jnp.int32).get_ref_aval(),
        pltpu.HBM((48, 128), jnp.float32)
        .get_ref_aval()
        .update(inner_aval=PairType((48, 128), jnp.float32)),
        pltpu.HBM((32, 128), jnp.float32).get_ref_aval(),
    )
    with self.assertRaisesRegex(
        NotImplementedError, 'hi refs as single-ref operands without transforms'
    ):
      pe.lower_jaxpr2(jaxpr)

  def test_multi_ref_operand_requires_allocation(self):
    def kernel(block_ids_ref, table_ref, o_ref):
      spec = pl.BlockSpec((8, 128), lambda i: (i, 0))
      pltpu.emit_pipeline(
          lambda *_: None,
          grid=(4,),
          in_specs=[spec],
          out_specs=[spec],
          _explicit_indices=True,
      )((table_ref, block_ids_ref), o_ref)

    with self.assertRaisesRegex(
        ValueError, 'operands with multiple refs must be copied by an allocated'
    ):
      jax.make_jaxpr(kernel)(
          pltpu.SMEM((4,), jnp.int32).get_ref_aval(),
          pltpu.HBM((48, 128), jnp.float32).get_ref_aval(),
          pltpu.HBM((32, 128), jnp.float32).get_ref_aval(),
      )

  @parameterized.product(num_leaves=[0, 2], aliased=[False, True])
  def test_multi_leaf_pytree_window_view_raises(self, num_leaves, aliased):
    if aliased and not jtu.is_device_tpu():
      self.skipTest('Only works on TPU')
    @jax.tree_util.register_dataclass
    @dataclasses.dataclass(frozen=True)
    class MultiLeafBufferedRef(pltpu.BufferedRef):

      @property
      def current_ref(self):
        return (super().current_ref,) * num_leaves

    x_mem = pltpu.VMEM if aliased else pltpu.HBM

    def kernel(x_ref, o_ref):
      spec = pl.BlockSpec((256,), lambda i: (i,))
      allocs = (
          MultiLeafBufferedRef.input(
              spec, jnp.float32, source_memory_space=x_mem
          ),
          pltpu.BufferedRef.output(spec, jnp.float32),
      )
      pl.run_scoped(
          lambda a: pltpu.emit_pipeline(
              lambda *_: None,
              grid=(2,),
              in_specs=[spec],
              out_specs=[spec],
              _explicit_indices=True,
          )(x_ref, o_ref, allocations=a),
          allocs,
      )

    with self.assertRaisesRegex(
        ValueError, 'PyTree window views must have one leaf per source ref'
    ):
      pl.pallas_call(
          kernel,
          in_specs=[pl.BlockSpec(memory_space=x_mem)],
          out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
          out_shape=jax.ShapeDtypeStruct((512,), jnp.float32),
      )(jnp.zeros((512,), jnp.float32))


# Temporary subclasses for testing the primitive code path for emit_pipeline.
# TODO(rdyro): Remove once the primitive is the default.
class PallasCallPipelinePrimitiveTest(PallasCallPipelineTest):
  def setUp(self):
    super().setUp()
    self.enter_context(config.use_emit_pipeline_primitive(True))


class PallasCallPipelinePoisonPrimitiveTest(PallasCallPipelinePoisonTest):
  def setUp(self):
    super().setUp()
    self.enter_context(config.use_emit_pipeline_primitive(True))


class PallasCallMultipleBufferedPipelinePrimitiveTest(
    PallasCallMultipleBufferedPipelineTest):
  def setUp(self):
    super().setUp()
    self.enter_context(config.use_emit_pipeline_primitive(True))


class PallasCallMegacorePrimitiveTest(PallasCallMegacoreTest):
  def setUp(self):
    super().setUp()
    self.enter_context(config.use_emit_pipeline_primitive(True))


@jtu.thread_unsafe_test_class(condition=not htu.hypothesis_is_thread_safe())
class PaddedPipelineEmitterPrimitiveTest(PaddedPipelineEmitterTest):
  def setUp(self):
    super().setUp()
    self.enter_context(config.use_emit_pipeline_primitive(True))


class PallasCallBoundedSliceIndexingPrimitiveTest(
    PallasCallBoundedSliceIndexingTest):
  def setUp(self):
    super().setUp()
    self.enter_context(config.use_emit_pipeline_primitive(True))


class PipelineHijaxPrimitiveTest(PipelineHijaxTest):
  def setUp(self):
    super().setUp()
    self.enter_context(config.use_emit_pipeline_primitive(True))


class PallasCallPipelineTransformedRefsPrimitiveTest(
    PallasCallPipelineTransformedRefsTest):
  def setUp(self):
    super().setUp()
    self.enter_context(config.use_emit_pipeline_primitive(True))


class PallasCallPipelineNonFlatArgsPrimitiveTest(
    PallasCallPipelineNonFlatArgsTest):
  def setUp(self):
    super().setUp()
    self.enter_context(config.use_emit_pipeline_primitive(True))


class EmitPipelineVmapPrimitiveTest(EmitPipelineVmapTest):
  def setUp(self):
    super().setUp()
    self.enter_context(config.use_emit_pipeline_primitive(True))


class EmitPipelinePrefetchTest(jtu.JaxTestCase):

  def setUp(self):
    if not jtu.is_device_tpu_at_least(5):
      self.skipTest('Only works with TPU v5+')
    super().setUp()

  def test_matmul_prefetch(self):
    M, N, K = 512, 512, 512
    blk_m, blk_n, blk_k = 128, 128, 128
    nm, nn, nk = M // blk_m, N // blk_n, K // blk_k
    mesh = pltpu.TensorCoreMesh(axis_name='core', num_cores=1)

    @jax.jit
    def run(x, y):
      lhs_spec = pl.BlockSpec(
          (blk_m, blk_k),
          lambda m, n, k: (m, k),
          pipeline_mode=pl.Buffered(
              buffer_count=2, prefetched_count=2, use_lookahead=True
          ),
          memory_space=pltpu.VMEM,
      )
      rhs_spec = pl.BlockSpec(
          (blk_k, blk_n),
          lambda m, n, k: (k, n),
          pipeline_mode=pl.Buffered(
              buffer_count=2, prefetched_count=2, use_lookahead=True
          ),
          memory_space=pltpu.VMEM,
      )
      out_spec = pl.BlockSpec(
          (blk_m, blk_n),
          lambda m, n, k: (m, n),
          pipeline_mode=pl.Buffered(buffer_count=2),
          memory_space=pltpu.VMEM,
      )

      def pipeline_body(step, x_ref, y_ref, o_ref):
        @pl.when(step.index[2] == 0)
        def _():
          o_ref[...] = jnp.zeros_like(o_ref)
        o_ref[...] += x_ref[...] @ y_ref[...]

      pipeline, async_prefetch = pltpu.emit_pipeline_with_async_prefetch(
          pipeline_body,
          grid=(nm, nn, nk),
          in_specs=[lhs_spec, rhs_spec],
          out_specs=out_spec,
          mesh=mesh,
          _explicit_indices=True,
      )
      pref = async_prefetch(x, y)

      def matmul_kernel(x_hbm_ref, y_hbm_ref, o_hbm_ref):
        pipeline(x_hbm_ref, y_hbm_ref, o_hbm_ref, allocations=pref)

      run_kernel = pl.kernel(
          matmul_kernel,
          out_type=jax.ShapeDtypeStruct((M, N), jnp.float32),
          mesh=mesh,
      )
      return run_kernel(x, y)

    x = jax.random.uniform(jax.random.key(0), (M, K), jnp.float32)
    y = jax.random.uniform(jax.random.key(1), (K, N), jnp.float32)
    result = run(x, y)
    np.testing.assert_allclose(result, x @ y, atol=5e-5, rtol=5e-5)

  @parameterized.named_parameters(
      ('basic', 2, False, False, False, False),
      ('bfloat16', 2, False, False, False, False, jnp.bfloat16),
      ('lookahead', 2, True, False, False, False),
      ('constant_index', 2, False, True, False, False),
      ('dynamic_grid_and_scalar', 2, False, False, True, False),
      ('multicore', 2, False, False, False, True),
      ('multicore_lookahead', 2, True, False, False, True),
      ('in_kernel', 2, False, False, False, False, jnp.float32, True),
      ('multicore_in_kernel', 2, False, False, False, True, jnp.float32, True),
  )
  def test_1d_copy_prefetch(
      self,
      prefetched_count: int,
      use_lookahead: bool,
      constant_index: bool,
      dynamic: bool,
      multicore: bool,
      dtype: jnp.dtype = jnp.float32,
      in_kernel: bool = False,
  ):
    if multicore:
      num_cores = pltpu.get_tpu_info().num_cores
      if num_cores < 2:
        self.skipTest('Multi-core prefetch test requires at least 2 cores.')
      mesh = pltpu.TensorCoreMesh(axis_name='core', num_cores=num_cores)
      dim_semantics = (pltpu.PARALLEL,)
      core_axis_name = 'core'
      total_chunks = 4 * num_cores
    else:
      num_cores = 1
      mesh = pltpu.TensorCoreMesh(axis_name='core', num_cores=1)
      dim_semantics = None
      core_axis_name = None
      total_chunks = 4

    def run(x, *extra_args):
      if dynamic:
        d_grid, tile_offset = extra_args
        index_map = lambda i: (((i + tile_offset) % total_chunks), 0)
        grid = (d_grid,)
      elif constant_index:
        index_map = lambda i: (0, 0)
        grid = (total_chunks,)
      else:
        index_map = lambda i: (i, 0)
        grid = (total_chunks,)

      in_spec = pl.BlockSpec(
          (8, 128),
          index_map,
          pipeline_mode=pl.Buffered(
              buffer_count=2,
              prefetched_count=prefetched_count,
              use_lookahead=use_lookahead,
          ),
          memory_space=pltpu.VMEM,
      )
      out_spec = pl.BlockSpec(
          (8, 128),
          lambda i: (i, 0),
          pipeline_mode=pl.Buffered(buffer_count=2),
          memory_space=pltpu.VMEM,
      )

      def pipeline_body(step, x_ref, o_ref):
        del step  # Unused.
        o_ref[...] = x_ref[...]

      pipeline, async_prefetch = pltpu.emit_pipeline_with_async_prefetch(
          pipeline_body,
          grid=grid,
          in_specs=[in_spec],
          out_specs=out_spec,
          dimension_semantics=dim_semantics,
          core_axis_name=core_axis_name,
          mesh=None if in_kernel else mesh,
          _explicit_indices=True,
      )
      if in_kernel:
        def copy_kernel(x_hbm_ref, o_hbm_ref):
          pref = async_prefetch(x_hbm_ref)
          pipeline(x_hbm_ref, o_hbm_ref, allocations=pref)
      else:
        pref = async_prefetch(x)

        def copy_kernel(x_hbm_ref, o_hbm_ref):
          pipeline(x_hbm_ref, o_hbm_ref, allocations=pref)

      run_kernel = pl.kernel(
          copy_kernel,
          out_type=jax.ShapeDtypeStruct(
              (8 * total_chunks, 128), dtype
          ),
          mesh=mesh,
      )
      return run_kernel(x)

    run = jax.jit(run)
    x = jnp.arange(8 * total_chunks * 128, dtype=dtype).reshape(
        (8 * total_chunks, 128)
    )
    if dynamic:
      result = run(x, jnp.int32(total_chunks), jnp.int32(1))
      expected = np.roll(np.asarray(x), -1 * 8, axis=0)
    elif constant_index:
      result = run(x)
      expected = np.broadcast_to(
          np.asarray(x[:8, :]), (total_chunks, 8, 128)
      ).reshape((8 * total_chunks, 128))
    else:
      result = run(x)
      expected = x

    np.testing.assert_allclose(result, expected)

  def test_pytree_inputs(self):
    grid = (4,)
    mesh = pltpu.TensorCoreMesh(axis_name='core', num_cores=1)

    @jax.jit
    def run(x, y1, y2):
      in_specs = (
          pl.BlockSpec(
              (8, 128),
              lambda i: (i, 0),
              pipeline_mode=pl.Buffered(buffer_count=2, prefetched_count=1),
              memory_space=pltpu.VMEM,
          ),
          (
              pl.BlockSpec(
                  (8, 128),
                  lambda i: (i, 0),
                  pipeline_mode=pl.Buffered(buffer_count=2, prefetched_count=1),
                  memory_space=pltpu.VMEM,
              ),
              pl.BlockSpec(
                  (8, 128),
                  lambda i: (i, 0),
                  pipeline_mode=pl.Buffered(buffer_count=2, prefetched_count=1),
                  memory_space=pltpu.VMEM,
              ),
          ),
      )
      out_spec = pl.BlockSpec(
          (8, 128),
          lambda i: (i, 0),
          pipeline_mode=pl.Buffered(buffer_count=2),
          memory_space=pltpu.VMEM,
      )

      def pipeline_body(step, x_ref, y_refs, o_ref):
        del step  # Unused.
        y1_ref, y2_ref = y_refs
        o_ref[...] = x_ref[...] + y1_ref[...] + y2_ref[...]

      pipeline, async_prefetch = pltpu.emit_pipeline_with_async_prefetch(
          pipeline_body,
          grid=grid,
          in_specs=in_specs,
          out_specs=out_spec,
          mesh=mesh,
          _explicit_indices=True,
      )
      pref = async_prefetch(x, (y1, y2))

      def add_kernel(x_hbm_ref, y1_hbm_ref, y2_hbm_ref, o_hbm_ref):
        pipeline(
            x_hbm_ref, (y1_hbm_ref, y2_hbm_ref), o_hbm_ref, allocations=pref
        )

      run_kernel = pl.kernel(
          add_kernel,
          out_type=jax.ShapeDtypeStruct((32, 128), jnp.float32),
          mesh=mesh,
      )
      return run_kernel(x, y1, y2)

    x = jnp.arange(32 * 128, dtype=jnp.float32).reshape((32, 128))
    y1 = jnp.ones((32, 128), dtype=jnp.float32)
    y2 = jnp.full((32, 128), 2.0, dtype=jnp.float32)
    result = run(x, y1, y2)
    np.testing.assert_allclose(result, x + y1 + y2)

  def test_no_block_spec_prefetch(self):
    grid = (4,)
    mesh = pltpu.TensorCoreMesh(axis_name='core', num_cores=1)
    test_self = self

    @jax.jit
    def run(x, y):
      in_specs = (
          pl.BlockSpec(
              (8, 128),
              lambda i: (i, 0),
              pipeline_mode=pl.Buffered(buffer_count=2, prefetched_count=1),
              memory_space=pltpu.VMEM,
          ),
          pl.no_block_spec,
      )
      out_spec = pl.BlockSpec(
          (8, 128),
          lambda i: (i, 0),
          pipeline_mode=pl.Buffered(buffer_count=2),
          memory_space=pltpu.VMEM,
      )

      def pipeline_body(step, x_ref, y_ref, o_ref):
        del step  # Unused.
        test_self.assertIsNone(y_ref)
        o_ref[...] = x_ref[...] + 1

      pipeline, async_prefetch = pltpu.emit_pipeline_with_async_prefetch(
          pipeline_body,
          grid=grid,
          in_specs=in_specs,
          out_specs=out_spec,
          mesh=mesh,
          _explicit_indices=True,
      )
      pref = async_prefetch(x, y)
      self.assertIsNone(pref[1])

      def copy_kernel(x_hbm_ref, y_hbm_ref, o_hbm_ref):
        pipeline(x_hbm_ref, y_hbm_ref, o_hbm_ref, allocations=pref)

      run_kernel = pl.kernel(
          copy_kernel,
          out_type=jax.ShapeDtypeStruct((32, 128), jnp.float32),
          mesh=mesh,
      )
      return run_kernel(x, y)

    x = jnp.arange(32 * 128, dtype=jnp.float32).reshape((32, 128))
    y = jnp.zeros_like(x)
    result = run(x, y)
    np.testing.assert_allclose(result, x + 1)

  def test_pytree_with_no_block_spec_prefetch(self):
    grid = (4,)
    mesh = pltpu.TensorCoreMesh(axis_name='core', num_cores=1)
    test_self = self

    @jax.jit
    def run(x, y1, y2):
      in_specs = (
          pl.BlockSpec(
              (8, 128),
              lambda i: (i, 0),
              pipeline_mode=pl.Buffered(buffer_count=2, prefetched_count=1),
              memory_space=pltpu.VMEM,
          ),
          (
              pl.BlockSpec(
                  (8, 128),
                  lambda i: (i, 0),
                  pipeline_mode=pl.Buffered(buffer_count=2, prefetched_count=1),
                  memory_space=pltpu.VMEM,
              ),
              pl.no_block_spec,
          ),
      )
      out_spec = pl.BlockSpec(
          (8, 128),
          lambda i: (i, 0),
          pipeline_mode=pl.Buffered(buffer_count=2),
          memory_space=pltpu.VMEM,
      )

      def pipeline_body(step, x_ref, y_refs, o_ref):
        del step  # Unused.
        y1_ref, y2_ref = y_refs
        test_self.assertIsNone(y2_ref)
        o_ref[...] = x_ref[...] + y1_ref[...] + 1

      pipeline, async_prefetch = pltpu.emit_pipeline_with_async_prefetch(
          pipeline_body,
          grid=grid,
          in_specs=in_specs,
          out_specs=out_spec,
          mesh=mesh,
          _explicit_indices=True,
      )
      pref = async_prefetch(x, (y1, y2))
      self.assertIsNone(pref[1][1])

      def add_kernel(x_hbm_ref, y1_hbm_ref, y2_hbm_ref, o_hbm_ref):
        pipeline(
            x_hbm_ref, (y1_hbm_ref, y2_hbm_ref), o_hbm_ref, allocations=pref
        )

      run_kernel = pl.kernel(
          add_kernel,
          out_type=jax.ShapeDtypeStruct((32, 128), jnp.float32),
          mesh=mesh,
      )
      return run_kernel(x, y1, y2)

    x = jnp.arange(32 * 128, dtype=jnp.float32).reshape((32, 128))
    y1 = jnp.ones((32, 128), dtype=jnp.float32)
    y2 = jnp.zeros_like(x)
    result = run(x, y1, y2)
    np.testing.assert_allclose(result, x + y1 + 1)

  def test_transformed_ref_prefetch(self):
    grid = (4,)
    mesh = pltpu.TensorCoreMesh(axis_name='core', num_cores=1)

    @jax.jit
    def run(x):
      in_spec = pl.BlockSpec(
          (8, 128),
          lambda i: (i, 0),
          pipeline_mode=pl.Buffered(buffer_count=2, prefetched_count=1),
          memory_space=pltpu.VMEM,
      )
      out_spec = pl.BlockSpec(
          (8, 128),
          lambda i: (i, 0),
          pipeline_mode=pl.Buffered(buffer_count=2),
          memory_space=pltpu.VMEM,
      )

      def pipeline_body(step, x_ref, o_ref):
        del step  # Unused.
        o_ref[...] = x_ref[...] + 1

      pipeline, async_prefetch = pltpu.emit_pipeline_with_async_prefetch(
          pipeline_body,
          grid=grid,
          in_specs=[in_spec],
          out_specs=out_spec,
          mesh=mesh,
          _explicit_indices=True,
      )
      x_ref = jax.new_ref(x).at[8:40, :]
      pref = async_prefetch(x_ref)

      def copy_kernel(x_hbm_ref, o_hbm_ref):
        pipeline(x_hbm_ref.at[8:40, :], o_hbm_ref, allocations=pref)

      run_kernel = pl.kernel(
          copy_kernel,
          out_type=jax.ShapeDtypeStruct((32, 128), jnp.float32),
          mesh=mesh,
      )
      return run_kernel(x)

    x = jnp.arange(48 * 128, dtype=jnp.float32).reshape((48, 128))
    result = run(x)
    expected = x[8:40] + 1
    np.testing.assert_allclose(result, expected)

  @parameterized.product(
      windowing=['non_trivial', 'trivial_grid1', 'trivial_const_idx'],
      buf_and_pref=[(1, 0), (1, 1), (2, 0), (2, 1), (2, 2), (3, 0), (3, 1), (3, 2)],
      has_out_specs=[False, True],
  )
  def test_no_out_specs_prefetch(self, windowing, buf_and_pref, has_out_specs):
    buffer_count, prefetched_count = buf_and_pref
    if windowing == 'non_trivial':
      grid, in_block_rows, out_block_rows = (4,), 8, 8
      in_index_map = lambda i: (i, 0)
    elif windowing == 'trivial_grid1':
      grid, in_block_rows, out_block_rows = (1,), 32, 32
      in_index_map = lambda i: (i, 0)
    else:
      grid, in_block_rows, out_block_rows = (4,), 32, 8
      in_index_map = lambda i: (0, 0)

    mesh = pltpu.TensorCoreMesh(axis_name='core', num_cores=1)

    @jax.jit
    def run(x):
      in_spec = pl.BlockSpec(
          (in_block_rows, 128),
          in_index_map,
          pipeline_mode=pl.Buffered(
              buffer_count=buffer_count, prefetched_count=prefetched_count
          ),
          memory_space=pltpu.VMEM,
      )
      out_specs = (
          [
              pl.BlockSpec(
                  (out_block_rows, 128),
                  lambda i: (i, 0),
                  memory_space=pltpu.VMEM,
              )
          ]
          if has_out_specs
          else ()
      )

      o_vmem_ref = jax.empty_ref(
          jax.ShapeDtypeStruct((32, 128), jnp.float32),
          memory_space=pltpu.VMEM @ mesh,
      )

      def get_x_val(step, x_ref):
        if windowing == 'trivial_const_idx':
          return x_ref[pl.ds(step.index[0] * 8, 8), :]
        return x_ref[...]

      if has_out_specs:
        def pipeline_body(step, x_ref, o_ref):
          o_ref[...] = get_x_val(step, x_ref) + 1
      else:
        def pipeline_body(step, x_ref):
          i = step.index[0]
          o_vmem_ref[pl.ds(i * out_block_rows, out_block_rows), :] = (
              get_x_val(step, x_ref) + 1
          )

      pipeline, async_prefetch = pltpu.emit_pipeline_with_async_prefetch(
          pipeline_body,
          grid=grid,
          in_specs=[in_spec],
          out_specs=out_specs,
          mesh=mesh,
          _explicit_indices=True,
      )
      pref = async_prefetch(x)

      if has_out_specs:
        @pl.kernel(
            out_type=jax.ShapeDtypeStruct((32, 128), jnp.float32),
            mesh=mesh,
        )
        def kernel(x_hbm_ref, o_hbm_ref):
          pipeline(x_hbm_ref, o_hbm_ref, allocations=pref)
      else:
        @pl.kernel(
            out_type=jax.ShapeDtypeStruct((32, 128), jnp.float32),
            mesh=mesh,
        )
        def kernel(x_hbm_ref, o_hbm_ref):
          pipeline(x_hbm_ref, allocations=pref)
          pltpu.sync_copy(o_vmem_ref, o_hbm_ref)

      return kernel(x)

    x = jnp.arange(32 * 128, dtype=jnp.float32).reshape((32, 128))
    res = run(x)
    np.testing.assert_allclose(res, x + 1)

  def test_p1a_plain_ref_prefetch(self):
    mesh = pltpu.TensorCoreMesh(axis_name='core', num_cores=1)

    @jax.jit
    def run(x):
      x_ref = jax.new_ref(x)
      in_spec = pl.BlockSpec(
          (8, 128),
          lambda i: (i, 0),
          pipeline_mode=pl.Buffered(buffer_count=2, prefetched_count=1),
          memory_space=pltpu.VMEM,
      )
      out_spec = pl.BlockSpec(
          (8, 128),
          lambda i: (i, 0),
          pipeline_mode=pl.Buffered(buffer_count=2),
          memory_space=pltpu.VMEM,
      )
      pipeline, async_prefetch = pltpu.emit_pipeline_with_async_prefetch(
          lambda step, x_vmem, o_vmem: o_vmem.set(x_vmem[...] + 1),
          grid=(4,),
          in_specs=[in_spec],
          out_specs=out_spec,
          mesh=mesh,
          _explicit_indices=True,
      )
      pref = async_prefetch(x_ref)

      @pl.kernel(
          out_type=jax.ShapeDtypeStruct((32, 128), jnp.float32),
          mesh=mesh,
      )
      def copy_kernel(x_hbm_ref, o_hbm_ref):
        pipeline(x_hbm_ref, o_hbm_ref, allocations=pref)

      return copy_kernel(x_ref)

    x = jnp.arange(32 * 128, dtype=jnp.float32).reshape((32, 128))
    np.testing.assert_allclose(run(x), x + 1)

  @parameterized.product(in_kernel=[False, True])
  def test_p1b_no_pipelining_prefetch(self, in_kernel):
    mesh = pltpu.TensorCoreMesh(axis_name='core', num_cores=1)

    @jax.jit
    def run(x):
      in_spec = pl.BlockSpec(
          (8, 128),
          lambda i: (i, 0),
          pipeline_mode=pl.Buffered(buffer_count=2, prefetched_count=1),
          memory_space=pltpu.VMEM,
      )
      out_spec = pl.BlockSpec(
          (8, 128),
          lambda i: (i, 0),
          pipeline_mode=pl.Buffered(buffer_count=2),
          memory_space=pltpu.VMEM,
      )
      pipeline, async_prefetch = pltpu.emit_pipeline_with_async_prefetch(
          lambda step, x_vmem, o_vmem: o_vmem.set(x_vmem[...] + 1),
          grid=(4,),
          in_specs=[in_spec],
          out_specs=out_spec,
          mesh=None if in_kernel else mesh,
          no_pipelining=True,
          _explicit_indices=True,
      )
      pref = None if in_kernel else async_prefetch(x)

      @pl.kernel(
          out_type=jax.ShapeDtypeStruct((32, 128), jnp.float32),
          mesh=mesh,
      )
      def copy_kernel(x_hbm_ref, o_hbm_ref):
        allocations = async_prefetch(x_hbm_ref) if in_kernel else pref
        pipeline(x_hbm_ref, o_hbm_ref, allocations=allocations)

      return copy_kernel(x)

    x = jnp.arange(32 * 128, dtype=jnp.float32).reshape((32, 128))
    expected = np.arange(32 * 128, dtype=np.float32).reshape((32, 128)) + 1
    np.testing.assert_allclose(run(x), expected)
    np.testing.assert_allclose(x + 1, expected)

  def test_p1c_tiling_sparse_core_oob_prefetch(self):
    mesh = pltpu.TensorCoreMesh(axis_name='core', num_cores=1)

    @jax.jit
    def run(x):
      in_spec = pl.BlockSpec(
          (4, 128),
          lambda i: (i, 0),
          pipeline_mode=pl.Buffered(buffer_count=2, prefetched_count=1),
          memory_space=pltpu.VMEM,
      )
      out_spec = pl.BlockSpec(
          (4, 128),
          lambda i: (i, 0),
          pipeline_mode=pl.Buffered(buffer_count=2),
          memory_space=pltpu.VMEM,
      )
      pipeline, async_prefetch = pltpu.emit_pipeline_with_async_prefetch(
          lambda step, x_vmem, o_vmem: o_vmem.set(x_vmem[...] + 1),
          grid=(2,),
          in_specs=[in_spec],
          out_specs=out_spec,
          mesh=mesh,
          tiling=pltpu.Tiling.SPARSE_CORE,
          _explicit_indices=True,
      )
      pref = async_prefetch(x)

      @pl.kernel(
          out_type=jax.ShapeDtypeStruct((6, 128), jnp.float32),
          mesh=mesh,
      )
      def copy_kernel(x_hbm_ref, o_hbm_ref):
        pipeline(x_hbm_ref, o_hbm_ref, allocations=pref)

      return copy_kernel(x)

    x = jnp.arange(6 * 128, dtype=jnp.float32).reshape((6, 128))
    np.testing.assert_allclose(run(x), x + 1)

  def test_p1d_trivial_windowing_default_block_spec_prefetch(self):
    mesh = pltpu.TensorCoreMesh(axis_name='core', num_cores=1)

    @jax.jit
    def run(x):
      in_spec = pl.BlockSpec(
          memory_space=pltpu.VMEM,
          pipeline_mode=pl.Buffered(buffer_count=1, prefetched_count=1),
      )
      out_spec = pl.BlockSpec(
          (8, 128),
          lambda i: (i, 0),
          pipeline_mode=pl.Buffered(buffer_count=2),
          memory_space=pltpu.VMEM,
      )
      pipeline, async_prefetch = pltpu.emit_pipeline_with_async_prefetch(
          lambda step, x_vmem, o_vmem: o_vmem.set(
              x_vmem[pl.ds(step.index[0] * 8, 8), :] + 1
          ),
          grid=(4,),
          in_specs=[in_spec],
          out_specs=out_spec,
          mesh=mesh,
          _explicit_indices=True,
      )
      pref = async_prefetch(x)

      @pl.kernel(
          out_type=jax.ShapeDtypeStruct((32, 128), jnp.float32),
          mesh=mesh,
      )
      def copy_kernel(x_hbm_ref, o_hbm_ref):
        pipeline(x_hbm_ref, o_hbm_ref, allocations=pref)

      return copy_kernel(x)

    x = jnp.arange(32 * 128, dtype=jnp.float32).reshape((32, 128))
    np.testing.assert_allclose(run(x), x + 1)

  def test_p1e_manual_allocations_lookahead_repeated_index(self):
    def prefetch_start(x_hbm_ref, x_vmem_ref, sem):
      pltpu.async_copy(x_hbm_ref.at[0:128], x_vmem_ref.at[0], sem.at[0])
      pltpu.async_copy(x_hbm_ref.at[128:256], x_vmem_ref.at[1], sem.at[1])

    def prefetch_done(x_hbm_ref, x_vmem_ref, sem, x_vmem_out_ref):
      del x_vmem_out_ref
      pltpu.make_async_copy(x_hbm_ref.at[0:128], x_vmem_ref.at[0], sem.at[0]).wait()
      pltpu.make_async_copy(x_hbm_ref.at[128:256], x_vmem_ref.at[1], sem.at[1]).wait()

    def kernel(x_hbm_ref, x_prefetched_vmem, o_hbm_ref):
      pipeline, make_allocs = pltpu.emit_pipeline_with_allocations(
          lambda step, x_ref, o_ref: o_ref.set(x_ref[...]),
          grid=(4,),
          in_specs=[
              pl.BlockSpec(
                  (128,),
                  lambda i: (i // 2,),
                  pipeline_mode=pl.Buffered(
                      buffer_count=2,
                      use_lookahead=True,
                      prefetched_count=2,
                  ),
              )
          ],
          out_specs=[pl.BlockSpec((128,), lambda i: (i,))],
          _explicit_indices=True,
      )

      @functools.partial(
          pl.run_scoped, allocs=make_allocs(x_hbm_ref, o_hbm_ref)
      )
      def _(allocs):
        x_bref, o_bref = allocs
        allocs = (x_bref.with_window_ref(x_prefetched_vmem), o_bref)
        return pipeline(x_hbm_ref, o_hbm_ref, allocations=allocs)

    @jax.jit
    def run(x):
      prefetched, sem = pl.pallas_call(
          prefetch_start,
          in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
          out_specs=[
              pl.BlockSpec(memory_space=pltpu.VMEM),
              pl.BlockSpec(memory_space=pltpu.SEMAPHORE),
          ],
          out_shape=(
              pltpu.VMEM((2, 128), jnp.float32),
              pltpu.SemaphoreType.DMA((2,)),
          ),
      )(x)
      prefetched = pl.pallas_call(
          prefetch_done,
          in_specs=[
              pl.BlockSpec(memory_space=pltpu.HBM),
              pl.BlockSpec(memory_space=pltpu.VMEM),
              pl.BlockSpec(memory_space=pltpu.SEMAPHORE),
          ],
          out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
          out_shape=pltpu.VMEM((2, 128), jnp.float32),
          input_output_aliases={1: 0},
      )(x, prefetched, sem)
      return pl.pallas_call(
          kernel,
          in_specs=[
              pl.BlockSpec(memory_space=pltpu.HBM),
              pl.BlockSpec(memory_space=pltpu.VMEM),
          ],
          out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
          out_shape=jax.ShapeDtypeStruct((512,), jnp.float32),
      )(x, prefetched)

    x = jnp.arange(512, dtype=jnp.float32)
    expected = jnp.concatenate([x[0:128], x[0:128], x[128:256], x[128:256]])
    np.testing.assert_allclose(run(x), expected)


class EmitPipelinePrefetchPrimitiveTest(EmitPipelinePrefetchTest):

  def setUp(self):
    super().setUp()
    self.enter_context(config.use_emit_pipeline_primitive(True))


if __name__ == '__main__':
  absltest.main(testLoader=htu.HypothesisShardedTestLoader())
