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

import base64
from collections.abc import Callable, Iterator
import contextlib
import dataclasses
import functools
import gc
import itertools
import json
import math
import operator
import re
from typing import Any, NamedTuple
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import api_util
from jax import lax
from jax import pallas as pl
from jax._src import cache_key as jax_cache_key
from jax._src import cloud_tpu_init
from jax._src import compilation_cache
from jax._src import config
from jax._src import core as jax_core
from jax._src import flattree as ft
from jax._src import shard_map
from jax._src import state
from jax._src import test_util as jtu
from jax._src import tpu_custom_call
from jax._src.interpreters import mlir as jax_mlir
from jax._src.interpreters import partial_eval as pe
from jax._src.interpreters import pxla
from jax._src.lib import xla_version
from jax._src.lib.mlir import ir
from jax._src.pallas import pallas_call as pallas_call_lib
from jax._src.pallas import pallas_test_util as ptu
from jax._src.pallas.mosaic import error_handling
from jax._src.pallas.mosaic import lowering as mosaic_lowering
from jax._src.pallas.mosaic import primitives as mosaic_primitives
from jax._src.pallas.mosaic import tpu_info
from jax._src.state import discharge as state_discharge
from jax._src.state import utils as state_utils
import jax.ad_checkpoint
from jax.experimental import mesh_utils
from jax.experimental import mosaic
from jax.experimental.layout import Layout
from jax.experimental.layout import with_layout_constraint
from jax.experimental.mosaic.dialects import tpu
from jax.experimental.pallas.ops.tpu import example_kernel
import jax.numpy as jnp
from jax.pallas import tpu as pltpu
import numpy as np


jax.config.parse_flags_with_absl()

P = jax.sharding.PartitionSpec

partial = functools.partial

_count_pjit_lowerings = jtu.count_events('pallas_mosaic_pjit_lowering')


def only_passes_in_interpret(
    unless_generation: int | None = None, *args, **kwargs
):
  def decorator(f, *args, **kwargs):
    def wrapper(self, *args, **kwargs):
      if self.INTERPRET or (
          unless_generation is not None
          and jtu.is_device_tpu_at_least(unless_generation)
      ):
        f(self, *args, **kwargs)
      else:
        with self.assertRaises(Exception):
          f(self, *args, **kwargs)

    return wrapper

  return decorator


def trace_to_jaxpr(f: Callable, *args: Any):
  return pe.trace_to_jaxpr(
      f,
      ft.flatten_args(*args),
      api_util.debug_info('tpu_pallas_test', f, (0,) * len(args), {}),
  )


class TPUPipelineModeTest(ptu.PallasTPUTest):

  @parameterized.parameters(
      (pl.Buffered(2), pl.Buffered(2)),
      (pl.Buffered(2), pl.Buffered(1)),
      (pl.Buffered(1), pl.Buffered(1)))
  def test_two_input_vadd(self, x_pmode : pl.Buffered, y_pmode : pl.Buffered):
    def body(x_ref, y_ref, o_ref):
      x = x_ref[:]
      y = y_ref[:]
      o_ref[:] = x + y

    size_in_vregs = 128
    data_size = size_in_vregs * 1024
    block_size = 1024

    x = jnp.arange(data_size, dtype=jnp.float32)
    y = jnp.arange(data_size, dtype=jnp.float32)
    in_specs = [
        pl.BlockSpec((block_size,), lambda i: i, pipeline_mode=pmode)
        for pmode in [x_pmode, y_pmode]
    ]
    out_specs = pl.BlockSpec((block_size,), lambda i: i)

    @jax.jit
    def vadd(x, y):
      x = pltpu.with_memory_space_constraint(x, pltpu.HBM)
      y = pltpu.with_memory_space_constraint(y, pltpu.HBM)
      return self.pallas_call(
        body,
        out_shape=jax.ShapeDtypeStruct.like(x),
        in_specs=in_specs,
        out_specs=out_specs,
        grid=data_size // block_size,
    )(x, y)

    compiled = (
        vadd.lower(
            jax.ShapeDtypeStruct.like(x),
            jax.ShapeDtypeStruct.like(y),
        )
        .compile()
        .as_text()
    )
    vmem_usages = [
        int(cfg['size'])
        for raw in re.findall(
            r'"used_scoped_memory_configs"\s*:\s*(\[[^\]]*\])', compiled
        )
        for cfg in json.loads(raw)
        if str(cfg.get('memory_space')) == '1'
    ]
    self.assertNotEmpty(vmem_usages)
    expected_vmem_usage = block_size * 4 * (2 + x_pmode.buffer_count + y_pmode.buffer_count)
    self.assertEqual(vmem_usages[0], expected_vmem_usage)
    z = vadd(x, y)
    np.testing.assert_allclose(z, x + y)


class TPUPipelineModeRevisitTest(ptu.PallasTPUTest):

  def test_block_reduction_with_non_immediate_revisit(self):
    # Accumulator mode enables accumulating into an output even if we don't
    # revisit immediately.
    def body(x_ref, o_ref):
      @pl.when(pl.program_id(0) == 0)
      def _():
        o_ref[...] = jnp.full_like(o_ref, 0, dtype=o_ref.dtype)

      o_ref[:] = o_ref[:] + x_ref[:]

    block_shape = (8, 128)
    x_shape = (3 * block_shape[0], 3 * block_shape[1])
    o_shape = (1 * block_shape[0], 3 * block_shape[1])

    x = jnp.arange(np.prod(x_shape), dtype=jnp.float32).reshape(x_shape)
    in_specs = [pl.BlockSpec(block_shape, lambda i, j: (i, j))]
    out_specs = pl.BlockSpec(
        block_shape,
        lambda i, j: (0, j),
        pipeline_mode=pl.Buffered(1, revisit=pl.RevisitMode.ANY),
    )

    @jax.jit
    def reduction(x):
      return self.pallas_call(
          body,
          out_shape=jax.ShapeDtypeStruct(o_shape, jnp.float32),
          in_specs=in_specs,
          out_specs=out_specs,
          grid=(3, 3),
      )(x)

    z = reduction(x)
    expected = x.reshape(3, block_shape[0], -1).sum(axis=0)
    np.testing.assert_allclose(z, expected)


class PallasCallScalarPrefetchTest(ptu.PallasTPUTest):
  def test_trivial_scalar_prefetch(self):
    def body(_, x_ref, o_ref):
      o_ref[...] = x_ref[...]

    s = jnp.array([4, 3, 2, 5, 3, 5, 2, 7], jnp.int32)
    x = jnp.arange(8 * 8 * 128, dtype=jnp.int32).reshape((8 * 8, 128))

    def _x_transform(i, s_ref):
      return (s_ref[i], 0)

    out = self.pallas_call(
        body,
        out_shape=jax.ShapeDtypeStruct.like(x),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[
                pl.BlockSpec((x.shape[0] // 8, x.shape[1]), _x_transform),
            ],
            out_specs=pl.BlockSpec(
                (x.shape[0] // 8, x.shape[1]), lambda i, _: (i, 0)
            ),
            grid=8,
        ),
    )(s, x)
    np.testing.assert_allclose(out, x.reshape((8, 8, -1))[s].reshape(x.shape))

  @parameterized.parameters(
      (jnp.bfloat16, 0),
      (jnp.bfloat16, 3),
      (jnp.bfloat16, 129),
      (jnp.int16, 2),
      (jnp.int16, 5),
      (jnp.int16, 257),
      (jnp.int8, 311),
      (jnp.int8, 597),
      (jnp.int8, 1025),
  )
  def test_narrow_bitwidth_scalar_prefetch(self, dtype, index):
    def body(s_ref, o_ref):
      o_ref[...] = jnp.broadcast_to(s_ref[index], o_ref.shape)

    s = jnp.arange(16 * 128, dtype=dtype)
    out = self.pallas_call(
        body,
        out_shape=jax.ShapeDtypeStruct((16, 128), dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
        ),
    )(s)
    np.testing.assert_array_equal(out, jnp.broadcast_to(s[index], (16, 128)))

  def test_f32_scalar_prefetch(self):
    def body(s_ref, x_ref, o_ref):
      o_ref[...] = x_ref[...] + jnp.broadcast_to(s_ref[0], x_ref.shape)

    s = jnp.array([5.0], jnp.float32)
    x = jnp.arange(8 * 128, dtype=jnp.float32).reshape((8, 128))

    out = self.pallas_call(
        body,
        out_shape=jax.ShapeDtypeStruct.like(x),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
        ),
    )(s, x)
    np.testing.assert_allclose(out, x + jnp.broadcast_to(s, x.shape))

  def test_trivial_scalar_prefetch_with_windowless_args(self):
    def body(_, x_ref, o_ref):
      o_ref[...] = x_ref[...]

    s = jnp.array([4, 3, 2, 5, 3, 5, 2, 7], jnp.int32)
    x = jnp.arange(8 * 8 * 128, dtype=jnp.int32).reshape((8 * 8, 128))

    out = self.pallas_call(
        body,
        out_shape=jax.ShapeDtypeStruct.like(x),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
        ),
    )(s, x)
    np.testing.assert_array_equal(out, x)

  @jtu.parameterized_filterable(
      kwargs=[
          dict(scratch=scratch, vmap=vmap, dyn_grid=dyn_grid)
          for scratch in [True, False]
          for vmap in [False, True]
          for dyn_grid in [False, True]
      ]
  )
  def test_scalar_prefetch_calling_convention(
      self, *,
      scratch: bool, vmap: bool, dyn_grid: bool):
    # Tests what we process correctly all the various inputs and outputs:
    # dynamic_grid_dims, index, inputs, outputs, scratch.
    to_store = np.arange(128, dtype=np.float32).reshape((1, 128))
    if vmap:
      x_shape = (4, 16, 128)
    else:
      x_shape = (16, 128)
    x = np.arange(math.prod(x_shape), dtype=np.float32).reshape(x_shape)

    def f(x, grid_size, to_store):
      s = jnp.array([1, 0], jnp.int32)  # iteration 0 -> 1, iteration 1 -> 0
      @functools.partial(
          self.pallas_call,
          out_shape=jax.ShapeDtypeStruct((64, 128), x.dtype),
          grid_spec=pltpu.PrefetchScalarGridSpec(
              num_scalar_prefetch=1,  # 1 pytree
              grid=(grid_size,),
              in_specs=[
                  pl.BlockSpec((8, 128), lambda i, s_ref: (s_ref[0][i], 0)),
                  pl.BlockSpec((1, 128), lambda i, s_ref: (0, 0)),
              ],
              out_specs=pl.BlockSpec(
                  (32, 128), lambda i, s_ref: (s_ref[0][i], 0)
              ),
              scratch_shapes=(
                  [pltpu.SemaphoreType.REGULAR((3,))] if scratch else []
              ),
          ),
      )
      def kernel(s_refs, src, to_store, dst, *scratch_refs):
        s_ref, s2, s3 = s_refs
        assert s_ref.shape == (2,)
        assert s2.shape == (3,)
        assert s3 is None
        store_idx = s_ref[pl.program_id(0)]
        dst[pl.dslice(store_idx, 1), :] = to_store[...]
      # Pass a pytree of scalar
      return kernel((s, np.arange(3, dtype=np.int32), None), x, to_store)

    if dyn_grid:
      f = jax.jit(f)
    if vmap:
      res = jax.vmap(lambda x: f(x, 2, to_store))(x)
    else:
      res = f(x, 2, to_store)

    if vmap:
      for i in range(x.shape[0]):
        self.assertAllClose(res[i, 0:1], to_store)
        self.assertAllClose(res[i, 33:34], to_store)
    else:
      self.assertAllClose(res[0:1], to_store)
      self.assertAllClose(res[33:34], to_store)

  def test_with_unhashable_grid_spec(self):
    # Make sure that we don't crash when the GridSpec has non-hashable parts
    @functools.partial(
        self.pallas_call,
        out_shape=[[jax.ShapeDtypeStruct((8, 128), np.int32)]],
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,  # 1 pytree
            grid=(1,),
            in_specs=[[pl.BlockSpec((8, 128),
                                    lambda i, s_ref: (0, 0))]],
            out_specs=[[pl.BlockSpec((8, 128),
                                     lambda i, s_ref: (0, 0))]],
            scratch_shapes=[[pltpu.SemaphoreType.REGULAR((3,))]],
        ),
    )
    def kernel(s_ref, x_ref, o_ref, scratch_ref):
      assert isinstance(s_ref, list)
      assert isinstance(x_ref, list)
      assert isinstance(o_ref, list)
      assert isinstance(scratch_ref, list)
      o_ref[0][...] = x_ref[0][...]

    x_shape = (8, 128)
    s = np.array([0, 1], np.int32)
    x = np.arange(math.prod(x_shape), dtype=np.int32).reshape(x_shape)
    res = kernel([s, s], [x])
    self.assertIsInstance(res, tuple)  # Even though we asked for a list!
    self.assertAllClose(res[0][0], x)

  def test_vmap_scalar_prefetch(self):
    def body(_, x_ref, o_ref):
      o_ref[...] = x_ref[...]

    s = jnp.array([4, 3, 2, 5, 3, 5, 2, 7], jnp.int32)
    x = jnp.arange(2 * 8 * 8 * 128, dtype=jnp.int32).reshape((2, 8 * 8, 128))

    def _x_transform(i, s_ref):
      s = s_ref[i]
      return (s, 0)

    def f(x):
      return self.pallas_call(
          body,
          out_shape=jax.ShapeDtypeStruct.like(x),
          grid_spec=pltpu.PrefetchScalarGridSpec(
              num_scalar_prefetch=1,
              in_specs=[
                  pl.BlockSpec((x.shape[0] // 8, x.shape[1]), _x_transform),
              ],
              out_specs=pl.BlockSpec(
                  (x.shape[0] // 8, x.shape[1]), lambda i, _: (i, 0)
              ),
              grid=8),
      )(s, x)
    np.testing.assert_allclose(
        jax.vmap(f)(x), x.reshape((2, 8, 8, -1))[:, s].reshape(x.shape)
    )

  def test_multiple_scalar_prefetch(self):
    def body(s1_ref, s2_ref, x_ref, o_ref):
      del s1_ref, s2_ref
      o_ref[...] = x_ref[...]

    s1 = jnp.array([4, 3, 2, 5, 3, 5, 2, 7], jnp.int32)
    s2 = jnp.array([7, 6, 5, 4, 3, 2, 1, 0], jnp.int32)
    x = jnp.arange(64 * 128, dtype=jnp.int32).reshape((64, 128))

    def _x_transform(i, s1_ref, _):
      return s1_ref[i], 0

    def _o_transform(i, _, s2_ref):
      return s2_ref[i], 0

    out = self.pallas_call(
        body,
        out_shape=jax.ShapeDtypeStruct((64, 128), jnp.int32),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            in_specs=[
                pl.BlockSpec((8, 128), _x_transform),
            ],
            out_specs=pl.BlockSpec((8, 128), _o_transform),
            grid=8,
        ),
    )(s1, s2, x)
    out_ref = x.reshape((8, 8, -1))[s1][::-1].reshape((64, 128))
    np.testing.assert_allclose(out, out_ref)

  def test_scalar_interpreter(self):
    program = jnp.array([0, 0, 1, 0, 1, 1], jnp.int32)
    x = jnp.arange(8 * 8 * 128.0, dtype=jnp.float32).reshape(8 * 8, 128)

    def body(sprogram_ref, x_ref, o_ref, state_ref):
      x = x_ref[...]

      def add_branch_fn(j):
        state_ref[...] += jnp.float32(j)
        return ()

      def mult_branch_fn(j):
        state_ref[...] *= jnp.float32(j)
        return ()

      def single_inst(i, _):
        _ = jax.lax.switch(
            sprogram_ref[i],
            (
                add_branch_fn,
                mult_branch_fn,
            ),
            i,
        )

      # We can't use for loop state right now, because Pallas functionalizes it,
      # and Mosaic support for returning values form scf.if is incomplete.
      state_ref[...] = x
      lax.fori_loop(0, sprogram_ref.shape[0], single_inst, None, unroll=True)
      o_ref[...] = state_ref[...]

    # Ignore the scratch output.
    out, _ = self.pallas_call(
        body,
        out_shape=[
            jax.ShapeDtypeStruct.like(x),
            jax.ShapeDtypeStruct((8, 128), jnp.float32),
        ],
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[pl.BlockSpec((8, 128), lambda i, *_: (i, 0))],
            out_specs=[
                pl.BlockSpec((8, 128), lambda i, *_: (i, 0)),
                pl.BlockSpec((8, 128), lambda *_: (0, 0)),
            ],
            grid=8,
        ),
    )(program, x)

    expected = x
    for i, p in enumerate(program):
      if p == 0:
        expected += i
      elif p == 1:
        expected *= i

    np.testing.assert_allclose(out, expected)

  def test_scalar_interpreter_dynamic_loop(self):
    loop_end = jnp.array([5], jnp.int32)

    def body(loop_end_ref, out_ref):
      out_ref[...] = jnp.zeros_like(out_ref)

      def loop_body(i, carry):
        del i, carry
        out_ref[...] += 1

      lax.fori_loop(0, loop_end_ref[0], loop_body, None)

    out = self.pallas_call(
        body,
        out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            out_specs=pl.BlockSpec((8, 128), lambda *_: (0, 0)),
            grid=1,
        ),
    )(loop_end)

    expected_out = jnp.ones((8, 128), jnp.float32) * 5
    np.testing.assert_allclose(out, expected_out)

  def test_vmap_scalar_prefetch_1sized(self):
    def body(_, x_ref, o_ref):
      o_ref[...] = x_ref[...]

    s = jnp.array([4, 3, 2, 5, 3, 5, 2, 7], jnp.int32)
    x = jnp.arange(8 * 8 * 128, dtype=jnp.int32).reshape((8 * 8, 128))

    def _x_transform(i, s_ref):
      s = s_ref[i]
      return (s, 0)

    s = s[None]
    x = x[None]

    out = jax.vmap(
        self.pallas_call(
            body,
            out_shape=jax.ShapeDtypeStruct(x.shape[1:], x.dtype),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=1,
                in_specs=[
                    pl.BlockSpec((x.shape[1] // 8, x.shape[2]), _x_transform),
                ],
                out_specs=pl.BlockSpec(
                    (x.shape[1] // 8, x.shape[2]), lambda i, _: (i, 0)
                ),
                grid=8,
            ),
        )
    )(s, x)
    np.testing.assert_allclose(
        out, x.reshape((1, 8, 8, -1))[:, s].reshape(x.shape)
    )

  def test_nontrivial_vmap_scalar_prefetch(self):
    def body(_, x_ref, o_ref):
      o_ref[...] = x_ref[...]

    s = jnp.array([4, 3, 2, 5, 3, 5, 2, 7], jnp.int32)
    x = jnp.arange(2 * 8 * 8 * 128, dtype=jnp.int32).reshape((2, 8 * 8, 128))

    def _x_transform(i, s_ref):
      s = s_ref[i]
      return (s, 0)

    s = jnp.tile(s[None], [2, 1])

    @jax.jit
    @jax.vmap
    def kernel(s, x):
      return self.pallas_call(
          body,
          out_shape=jax.ShapeDtypeStruct.like(x),
          grid_spec=pltpu.PrefetchScalarGridSpec(
              num_scalar_prefetch=1,
              in_specs=[
                  pl.BlockSpec((x.shape[0] // 8, x.shape[1]), _x_transform),
              ],
              out_specs=pl.BlockSpec(
                  (x.shape[0] // 8, x.shape[1]), lambda i, _: (i, 0)
              ),
              grid=8,
          ),
          compiler_params=pltpu.CompilerParams(
              allow_input_fusion=[False, True]
          ),
      )(s, x)

    first = x[0, ...].reshape((1, 8, 8, -1))[:, s[0, ...]].reshape(x.shape[1:])
    second = x[1, ...].reshape((1, 8, 8, -1))[:, s[1, ...]].reshape(x.shape[1:])

    expected = jnp.stack([first, second])
    np.testing.assert_allclose(kernel(s, x), expected)

  def test_input_output_aliasing_with_scalar_prefetch(self):
    x = jnp.ones((32, 1024, 1024))
    expected = x + 1

    def kernel(_, x_ref, y_ref):
      y_ref[...] = x_ref[...] + 1.
    @jax.jit(donate_argnums=(0,))
    def f(x):
      return self.pallas_call(
          kernel,
          out_shape=x,
          grid_spec=pltpu.PrefetchScalarGridSpec(
              num_scalar_prefetch=1,
              in_specs=[
                  pl.BlockSpec((None, 1024, 1024), lambda i, _: (i, 0, 0))
              ],
              out_specs=pl.BlockSpec(
                  (None, 1024, 1024), lambda i, _: (i, 0, 0)
              ),
              grid=(x.shape[0],),
          ),
          input_output_aliases={1: 0},
      )(jnp.array([1, 2, 3]), x)
    o = f(x)
    np.testing.assert_array_equal(o, expected)
    compiled = f.lower(jax.ShapeDtypeStruct.like(x)).compile()
    mem_analysis = compiled.memory_analysis()
    expected_num_bytes = np.prod(x.shape) * x.dtype.itemsize
    self.assertEqual(mem_analysis.alias_size_in_bytes, expected_num_bytes)


class PallasCallScalarPrefetchInterpretTest(PallasCallScalarPrefetchTest):
  INTERPRET: bool = True


class PallasCallDynamicGridTest(ptu.PallasTPUTest):

  def test_can_query_grid_statically_via_num_programs(self):

    def kernel(_):
      num_programs = pl.num_programs(0)
      self.assertIsInstance(num_programs, int)
      self.assertEqual(num_programs, 2)

    self.pallas_call(kernel, out_shape=None, grid=(2,))()

  def test_can_query_grid_statically_via_num_programs_in_block_spec(self):

    def kernel(*_):
      pass

    def x_index_map(_):
      num_programs = pl.num_programs(0)
      self.assertIsInstance(num_programs, int)
      self.assertEqual(num_programs, 2)
      return 0, 0
    self.pallas_call(
        kernel,
        in_specs=[pl.BlockSpec((8, 128), x_index_map)],
        out_shape=None,
        grid=(2,),
    )(jnp.ones((8, 128)))

  def test_dynamic_grid_has_dynamic_size(self):

    def kernel(_):
      num_programs = pl.num_programs(0)
      self.assertIsInstance(num_programs, int, msg=type(num_programs))
      self.assertEqual(num_programs, 2)
      num_programs = pl.num_programs(1)
      self.assertIsInstance(num_programs, jax.Array)

    @jax.jit
    def outer(x):
      self.pallas_call(kernel, out_shape=None, grid=(2, x))()
    outer(2)

  def test_dynamic_grid(self):
    shape = (8, 128)
    result_ty = jax.ShapeDtypeStruct(shape, jnp.float32)

    def kernel(y_ref):
      @pl.when(pl.program_id(0) == 0)
      def _init():
        y_ref[...] = jnp.zeros_like(y_ref)
      y_ref[...] += 1

    @jax.jit
    def dynamic_kernel(steps):
      return self.pallas_call(
          kernel,
          grid=(steps * 2,),
          out_specs=pl.BlockSpec(shape, lambda i: (0, 0)),
          out_shape=result_ty,
      )()
    np.testing.assert_array_equal(
        dynamic_kernel(jnp.int32(4)), np.full(shape, 8.0, np.float32)
    )

  def test_dynamic_grid_overflow(self):
    # If we pad statically the dynamic grid dims to max int32, then the product
    # of this grid size will overflow int64 and can cause failing checks in XLA.
    shape = (8, 128)
    result_ty = jax.ShapeDtypeStruct(shape, jnp.float32)

    def kernel(y_ref):
      @pl.when(sum(pl.program_id(i) for i in range(3)) == 0)
      def _init():
        y_ref[...] = jnp.zeros_like(y_ref)
      y_ref[...] += 1

    @jax.jit
    def dynamic_kernel(steps):
      return self.pallas_call(
          kernel,
          grid=(steps * 2, steps + 1, 3),
          out_specs=pl.BlockSpec(shape, lambda *_: (0, 0)),
          out_shape=result_ty,
      )()
    np.testing.assert_array_equal(
        dynamic_kernel(jnp.int32(4)), np.full(shape, 120.0, np.float32)
    )

  # TODO(apaszke): Add tests for scalar_prefetch too
  def test_dynamic_grid_scalar_input(self):
    shape = (8, 128)
    result_ty = jax.ShapeDtypeStruct(shape, jnp.float32)

    def kernel(scalar_input_ref, output_ref):
      output_ref[...] = jnp.full_like(output_ref, scalar_input_ref[0, 0])

    @jax.jit
    def dynamic_kernel(steps):
      return self.pallas_call(
          kernel,
          out_shape=result_ty,
          in_specs=[pl.BlockSpec(memory_space=pltpu.SMEM)],
          out_specs=pl.BlockSpec(shape, lambda i: (0, 0)),
          grid=(steps * 2,),
      )(jnp.array([[42]], dtype=jnp.int32))

    np.testing.assert_array_equal(
        dynamic_kernel(jnp.int32(4)), np.full(shape, 42.0, np.float32)
    )

  def test_dynamic_grid_scalar_input_with_input_memory_space(self):
    if not jtu.is_device_tpu_at_least(5):
      self.skipTest('Needs a newer TPU')
    shape = (8, 128)
    result_ty = jax.ShapeDtypeStruct(shape, jnp.float32)

    def kernel(scalar_input_ref, output_ref):
      output_ref[...] = jnp.full_like(output_ref, scalar_input_ref[0, 0])

    @jax.jit
    def dynamic_kernel(steps):
      scalar_input = jnp.array([[42]], dtype=jnp.int32)
      scalar_input = pltpu.with_memory_space_constraint(
          scalar_input, pltpu.VMEM
      )
      return self.pallas_call(
          kernel,
          out_shape=result_ty,
          in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
          out_specs=pl.BlockSpec(shape, lambda i: (0, 0)),
          grid=(steps * 2,),
      )(scalar_input)

    np.testing.assert_array_equal(
        dynamic_kernel(jnp.int32(4)), np.full(shape, 42.0, np.float32)
    )

  def test_vmap_trivial_dynamic_grid(self):
    shape = (8, 128)
    result_ty = jax.ShapeDtypeStruct(shape, jnp.float32)

    def kernel(x_ref, y_ref):
      @pl.when(pl.program_id(0) == 0)
      def _init():
        y_ref[...] = x_ref[...]
      y_ref[...] += 1

    @jax.jit
    @jax.vmap
    def dynamic_kernel(steps, x):
      return self.pallas_call(
          kernel,
          grid=(steps * 2,),
          in_specs=[pl.BlockSpec(shape, lambda i: (0, 0))],
          out_specs=pl.BlockSpec(shape, lambda i: (0, 0)),
          out_shape=result_ty,
      )(x)
    x = jnp.arange(8 * 128., dtype=jnp.float32).reshape((1, *shape))
    np.testing.assert_array_equal(
        dynamic_kernel(jnp.array([4], jnp.int32), x), x + 8.0
    )

  def test_vmap_nontrivial_dynamic_grid(self):
    # Dynamic grid doesn't support vmapping over multiple distinct grid values
    # at the moment.
    shape = (8, 128)
    result_ty = jax.ShapeDtypeStruct(shape, jnp.float32)

    def kernel(y_ref):
      @pl.when(pl.program_id(0) == 0)
      def _init():
        y_ref[...] = jnp.zeros_like(y_ref)
      y_ref[...] += 1

    @jax.jit
    @jax.vmap
    def dynamic_kernel(steps):
      return self.pallas_call(
          kernel,
          grid=(steps * 2,),
          out_specs=pl.BlockSpec(shape, lambda i: (0, 0)),
          out_shape=result_ty,
      )()
    out = dynamic_kernel(jnp.array([4, 8], jnp.int32))
    first = jnp.full(shape, fill_value=8.0, dtype=jnp.float32)
    second = jnp.full(shape, fill_value=16.0, dtype=jnp.float32)
    expected_out = jnp.stack([first, second], axis=0)
    np.testing.assert_array_equal(out, expected_out)

  def test_vmap_dynamic_grid(self):
    shape = (8, 128)
    result_ty = jax.ShapeDtypeStruct(shape, jnp.float32)

    def kernel(x_ref, y_ref):
      @pl.when(pl.program_id(0) == 0)
      def _init():
        y_ref[...] = x_ref[...]
      y_ref[...] += jnp.float32(1.)

    @jax.jit
    def dynamic_kernel(x, steps):
      return self.pallas_call(
          kernel,
          grid=(steps * 2,),
          out_specs=pl.BlockSpec(shape, lambda i: (0, 0)),
          out_shape=result_ty,
      )(x)
    x = jnp.arange(4 * 8 * 128., dtype=jnp.float32).reshape((4, *shape))
    np.testing.assert_array_equal(
        jax.jit(jax.vmap(dynamic_kernel, in_axes=(0, None)))(x, jnp.int32(4)),
        x + 8,
    )

  def test_num_programs(self):
    def kernel(y_ref):
      y_ref[0, 0] = pl.num_programs(0)

    @jax.jit
    def dynamic_kernel(steps):
      return self.pallas_call(
          kernel,
          grid=(steps * 2,),
          out_specs=pl.BlockSpec(memory_space=pltpu.SMEM),
          out_shape=jax.ShapeDtypeStruct((1, 1), jnp.int32),
      )()

    self.assertEqual(dynamic_kernel(np.int32(4)), 8)

  @parameterized.parameters(range(1, 4))
  def test_vmap_num_programs(self, num_vmaps):
    result_ty = jax.ShapeDtypeStruct((8, 128), jnp.int32)

    def kernel(y_ref):
      y_ref[...] = jnp.full_like(y_ref, pl.num_programs(0))

    kernel_call = self.pallas_call(
        kernel,
        grid=(8,),
        out_specs=pl.BlockSpec(result_ty.shape, lambda i: (0, 0)),
        out_shape=result_ty,
    )

    out_shape = (*(2 for _ in range(num_vmaps)), *result_ty.shape)
    f = kernel_call
    for _ in range(num_vmaps):
      f = lambda impl=f: jax.vmap(impl, axis_size=2)()
    out = jax.jit(f)()
    np.testing.assert_array_equal(out, np.full(out_shape, 8.0))

  def test_num_programs_block_spec(self):
    def kernel(x_ref, y_ref):
      y_ref[...] = x_ref[...]

    @jax.jit
    def dynamic_kernel(steps, x):
      return self.pallas_call(
          kernel,
          grid=(steps * 2,),
          in_specs=[
              pl.BlockSpec(
                  (8, 128),
                  # Should always evaluate to (1, 0)
                  lambda i: (1 + 8 - pl.num_programs(0), 0),
              )
          ],
          out_specs=pl.BlockSpec((8, 128), lambda i: (0, 0)),
          out_shape=jax.ShapeDtypeStruct((8, 128), jnp.int32),
      )(x)

    x = np.arange(4 * 8 * 128., dtype=np.int32).reshape((4 * 8, 128))
    np.testing.assert_array_equal(dynamic_kernel(np.int32(4), x), x[8:16])


class PallasCallDynamicGridInterpretTest(PallasCallDynamicGridTest):
  INTERPRET = True


class PallasCallDMATest(ptu.PallasTPUTest):

  def setUp(self):
    super().setUp()
    if not jtu.is_device_tpu_at_least(4):
      self.skipTest('DMAs not supported on TPU generations <= 3')

  def test_can_have_unspecified_memory_spaces(self):
    def kernel(x_ref, y_ref):
      # Just test whether things compile
      del x_ref, y_ref

    x = jnp.ones((8, 128), dtype=jnp.float32)
    y = self.pallas_call(
        kernel,
        in_specs=[pl.BlockSpec(memory_space=pl.ANY)],
        out_specs=pl.BlockSpec(memory_space=pl.ANY),
        out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
    )(x)
    jax.block_until_ready(y)

  def test_run_scoped_tracks_effects(self):
    def kernel(x_ref, y_ref):
      def body(temp_ref):
        temp_ref[...] = jnp.ones_like(temp_ref)
        x_ref[...] = 4 * y_ref[...] + temp_ref[...]

      pl.run_scoped(body, pltpu.VMEM((8,), jnp.float32))
      return []

    jaxpr, _ = trace_to_jaxpr(
        kernel,
        state.shaped_array_ref((8,), jnp.float32),
        state.shaped_array_ref((8,), jnp.float32),
    )
    x, y = jaxpr.invars
    expected_effects = {state.ReadEffect(y), state.WriteEffect(x)}
    self.assertSetEqual(jaxpr.effects, expected_effects)

  def test_scoped_allocation(self):
    def kernel(y_ref):
      def body(x_ref):
        x_ref[...] = jnp.ones_like(x_ref)
        y_ref[...] = 4 * x_ref[...]

      pl.run_scoped(body, pltpu.VMEM((8, 128), jnp.float32))

    o = self.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
    )()
    np.testing.assert_allclose(o, 4 * np.ones_like(o))

  def test_with_scoped_allocation(self):
    def kernel(y_ref):

      @pl.with_scoped(
          pltpu.VMEM((8, 128), jnp.float32),
          w_ref=pltpu.VMEM((8, 128), jnp.float32),
      )
      def body(y_ref, x_ref, w_ref, scale=1.0):
        x_ref[...] = jnp.ones_like(x_ref)
        w_ref[...] = jnp.ones_like(w_ref)
        y_ref[...] = scale * x_ref[...] * w_ref[...]

      body(y_ref, scale=4.0)

    o = self.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
    )()
    np.testing.assert_allclose(o, 4 * np.ones_like(o))

  def test_empty_ref_allocation(self):
    def kernel(y_ref):
      x_ref = jax.empty_ref(
          jax.ShapeDtypeStruct(y_ref.shape, y_ref.dtype),
          memory_space=pltpu.VMEM
      )
      x_ref[...] = jnp.ones_like(x_ref)
      y_ref[...] = 4 * x_ref[...]

    o = self.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
    )()
    np.testing.assert_allclose(o, 4 * np.ones_like(o))

  def test_run_scoped_can_return_scalar_value(self):
    def kernel(y_ref):
      def body(x_ref):
        x_ref[0] = 0
        x_ref[0] += 1
        return x_ref[0] + 2

      out = pl.run_scoped(body, pltpu.SMEM((1,), jnp.int32))
      y_ref[0] = out

    o = self.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            out_specs=pl.BlockSpec(memory_space=pltpu.SMEM),
        ),
        out_shape=jax.ShapeDtypeStruct((1,), jnp.int32),
    )()
    np.testing.assert_allclose(o, jnp.array([3], jnp.int32))

  def test_run_scoped_can_return_scalar_values(self):
    def kernel(y_ref):
      def body(x_ref):
        x_ref[0] = 0
        x_ref[0] += 1
        return x_ref[0] + 2, x_ref[0]

      out = pl.run_scoped(body, pltpu.SMEM((1,), jnp.int32))
      y_ref[0], y_ref[1] = out

    o = self.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            out_specs=pl.BlockSpec(memory_space=pltpu.SMEM),
        ),
        out_shape=jax.ShapeDtypeStruct((2,), jnp.int32),
    )()
    np.testing.assert_allclose(o, jnp.array([3, 1], jnp.int32))

  def test_run_scoped_can_return_vector_values(self):
    def kernel(y_ref):
      def body(x_ref):
        x_ref[...] = jnp.ones_like(x_ref)
        return x_ref[...] + 1

      out = pl.run_scoped(body, pltpu.VMEM((16, 128), jnp.int32))
      y_ref[...] = out

    o = self.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
        ),
        out_shape=jax.ShapeDtypeStruct((16, 128), jnp.int32),
    )()
    np.testing.assert_allclose(o, jnp.full((16, 128), 2, dtype=jnp.int32))

  def test_run_scoped_can_return_padded_vector_values(self):
    def kernel(y_ref):
      def body(x_ref):
        x_ref[...] = jnp.ones_like(x_ref)
        return x_ref[...] + 1

      out = pl.run_scoped(body, pltpu.VMEM((17, 128), jnp.int32))
      y_ref[...] = out

    o = self.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
        ),
        out_shape=jax.ShapeDtypeStruct((17, 128), jnp.int32),
    )()
    np.testing.assert_allclose(o, jnp.full((17, 128), 2, dtype=jnp.int32))

  def test_nested_scoped_allocation(self):
    def kernel(y_ref):
      def body(x_ref):
        x_ref[...] = jnp.zeros_like(x_ref)
        def inner_body(z_ref):
          z_ref[...] = jnp.ones_like(z_ref)
          x_ref[...] = z_ref[...]
        pl.run_scoped(inner_body, pltpu.VMEM((8, 128), jnp.float32))
        y_ref[...] = 4 * x_ref[...]
      pl.run_scoped(body, pltpu.VMEM((8, 128), jnp.float32))

    o = self.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
    )()
    np.testing.assert_allclose(o, 4 * np.ones_like(o))

  def test_run_scoped_partial_discharge(self):
    def f(a_ref, b_ref):
      def scope():
        a_ref[...] = jnp.ones(4, jnp.float32)
        b_ref[...] = jnp.ones(4, jnp.float32)
        return []
      pl.run_scoped(scope)
      return []

    aref1 = state.AbstractRef(jax.core.ShapedArray((4,), jnp.dtype('float32')))
    aref2 = state.AbstractRef(jax.core.ShapedArray((4,), jnp.dtype('float32')))
    in_avals = [aref1, aref2]
    jaxpr, _ = trace_to_jaxpr(f, *in_avals)
    discharged_jaxpr = state_discharge.discharge_state(
        jaxpr, should_discharge=[False, True])
    self.assertLen(discharged_jaxpr.invars, 2)
    self.assertLen(discharged_jaxpr.outvars, 1)
    self.assertIsInstance(discharged_jaxpr.invars[0].aval, state.AbstractRef)
    self.assertIsInstance(discharged_jaxpr.invars[1].aval, jax.core.ShapedArray)
    self.assertEqual(discharged_jaxpr.effects,
                     {state.WriteEffect(discharged_jaxpr.invars[0])})

  def test_can_allocate_semaphore(self):
    def kernel(y_ref):
      def body(sem1):
        pass
      pl.run_scoped(body, pltpu.SemaphoreType.DMA)

    jax.block_until_ready(self.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
    )())

  def test_can_allocate_multiple_semaphores(self):
    def kernel(y_ref):
      def body(sem1, sem2):
        pass
      pl.run_scoped(body, pltpu.SemaphoreType.DMA, pltpu.SemaphoreType.REGULAR)

    jax.block_until_ready(self.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
    )())

  def test_can_allocate_semaphore_array(self):
    def kernel(y_ref):
      def body(dma_sems, sems):
        self.assertTupleEqual(dma_sems.shape, (4,))
        self.assertTupleEqual(sems.shape, (3,))
        self.assertTrue(jnp.issubdtype(dma_sems.dtype, pltpu.dma_semaphore))
        self.assertTrue(jnp.issubdtype(sems.dtype, pl.semaphore))
      pl.run_scoped(
          body, pltpu.SemaphoreType.DMA((4,)), pltpu.SemaphoreType.REGULAR((3,))
      )

    jax.block_until_ready(self.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
    )())

  def test_can_allocate_scratch_semaphore_array(self):
    def kernel(y_ref, dma_sems, sems):
      self.assertTupleEqual(dma_sems.shape, (4,))
      self.assertTupleEqual(sems.shape, (3,))
      self.assertTrue(jnp.issubdtype(dma_sems.dtype, pltpu.dma_semaphore))
      self.assertTrue(jnp.issubdtype(sems.dtype, pl.semaphore))

    jax.block_until_ready(
        self.pallas_call(
            kernel,
            out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=0,
                scratch_shapes=[
                    pltpu.SemaphoreType.DMA((4,)),
                    pltpu.SemaphoreType.REGULAR((3,)),
                ],
            ),
        )()
    )

  def test_can_wait_on_semaphore(self):
    def kernel(y_ref):
      def body(sem):
        pl.semaphore_signal(sem)
        pl.semaphore_wait(sem)
      pl.run_scoped(body, pltpu.SemaphoreType.REGULAR)
      def body2(sem):
        pl.semaphore_signal(sem, 2)
        pl.semaphore_wait(sem)
        pl.semaphore_wait(sem)
      pl.run_scoped(body2, pltpu.SemaphoreType.REGULAR)
      def body3(sem):
        pl.semaphore_signal(sem)
        pl.semaphore_signal(sem)
        pl.semaphore_signal(sem)
        pl.semaphore_wait(sem)
        pl.semaphore_wait(sem)
        pl.semaphore_wait(sem)
      pl.run_scoped(body3, pltpu.SemaphoreType.REGULAR)

    # TODO(b/345534352): Add interpret support for semaphore signal/wait.
    jax.block_until_ready(self.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
    )())

  def test_can_wait_on_semaphore_array(self):
    def kernel(y_ref):
      def body(sems):
        pl.semaphore_signal(sems.at[0])
        pl.semaphore_wait(sems.at[0])

        pl.semaphore_signal(sems.at[1], 2)
        pl.semaphore_wait(sems.at[1])
        pl.semaphore_wait(sems.at[1])

        pl.semaphore_signal(sems.at[2])
        pl.semaphore_signal(sems.at[2])
        pl.semaphore_signal(sems.at[2])
        pl.semaphore_wait(sems.at[2])
        pl.semaphore_wait(sems.at[2])
        pl.semaphore_wait(sems.at[2])
      pl.run_scoped(body, pltpu.SemaphoreType.REGULAR((3,)))

    # TODO(b/345534352): Add interpret support for semaphore signal/wait.
    jax.block_until_ready(self.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
    )())

  def test_can_wait_on_semaphore_array_with_dynamic_index(self):
    def kernel(y_ref):
      i = pl.program_id(0)
      def body(sems):
        pl.semaphore_signal(sems.at[i, 0])
        pl.semaphore_wait(sems.at[i, 0])

        pl.semaphore_signal(sems.at[i, 1], 2)
        pl.semaphore_wait(sems.at[i, 1])
        pl.semaphore_wait(sems.at[i, 1])

        pl.semaphore_signal(sems.at[i, 2])
        pl.semaphore_signal(sems.at[i, 2])
        pl.semaphore_signal(sems.at[i, 2])
        pl.semaphore_wait(sems.at[i, 2])
        pl.semaphore_wait(sems.at[i, 2])
        pl.semaphore_wait(sems.at[i, 2])
      pl.run_scoped(body, pltpu.SemaphoreType.REGULAR((4, 3)))

    jax.block_until_ready(
        self.pallas_call(
            kernel,
            in_specs=[],
            out_specs=pl.BlockSpec((8, 128), lambda i: (0, 0)),
            out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
            grid=4,
        )()
    )

  def test_can_read_semaphore(self):
    m, n = 2, 3

    def kernel(y_ref):
      def body(sems):
        for r in range(m):
          for c in range(n):
            v = r * n + c
            pl.semaphore_signal(sems.at[r, c],v)
            y_ref[r, c] = pl.semaphore_read(sems.at[r, c])
            pl.semaphore_wait(sems.at[r, c], v)

      pl.run_scoped(body, pltpu.SemaphoreType.REGULAR((m, n)))

    y = jax.block_until_ready(
        self.pallas_call(
            kernel,
            out_specs=pl.BlockSpec(memory_space=pltpu.SMEM),
            out_shape=jax.ShapeDtypeStruct((m, n), jnp.int32),
        )()
    )
    np.testing.assert_array_equal(
        y, jnp.arange(m * n).astype(jnp.int32).reshape((m, n))
    )

  def test_can_read_dma_semaphore(self):
    def kernel(x_hbm_ref, y_hbm_ref, sem_val_ref, dma_sem):
      sem_val_ref[0, 0] = 123
      pltpu.async_copy(x_hbm_ref, y_hbm_ref, dma_sem).wait()
      sem_val_ref[0, 0] = pl.semaphore_read(dma_sem)

    x = jnp.arange(8 * 128, dtype=jnp.int32).reshape((8, 128))
    y, sem_val = jax.block_until_ready(
        self.pallas_call(
            kernel,
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=0,
                in_specs=[pl.BlockSpec(memory_space=pl.ANY)],
                out_specs=[
                    pl.BlockSpec(memory_space=pl.ANY),
                    pl.BlockSpec(memory_space=pltpu.SMEM),
                ],
                scratch_shapes=[pltpu.SemaphoreType.DMA],
            ),
            out_shape=[
                jax.ShapeDtypeStruct((8, 128), jnp.int32),
                jax.ShapeDtypeStruct((1, 1), jnp.int32),
            ],
        )(x)
    )
    np.testing.assert_array_equal(y, x)
    np.testing.assert_array_equal(sem_val, 0)

  def test_set_dma_priority(self):
    def kernel(x1, x2, y1, y2, scratch1, scratch2, sem1, sem2):
      copy1 = pltpu.async_copy(x1, scratch1, sem1, priority=1)
      copy2 = pltpu.async_copy(x2, scratch2, sem2, priority=0)
      copy1.wait()
      copy2.wait()
      copy1 = pltpu.async_copy(scratch1, y1, sem1, priority=0)
      copy2 = pltpu.async_copy(scratch2, y2, sem2, priority=1)
      copy1.wait()
      copy2.wait()

    shape = (8, 128)
    dtype = jnp.int32
    x1 = jnp.arange(np.prod(shape), dtype=dtype).reshape(shape)
    x2 = x1 + 1
    y1, y2 = self.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            in_specs=[pl.BlockSpec(memory_space=pl.ANY)] * 2,
            scratch_shapes=[pltpu.VMEM(shape, dtype)] * 2
            + [pltpu.SemaphoreType.DMA] * 2,
            out_specs=[pl.BlockSpec(memory_space=pl.ANY)] * 2,
        ),
        out_shape=[jax.ShapeDtypeStruct(shape, dtype)] * 2,
    )(x1, x2)
    np.testing.assert_array_equal(y1, x1)
    np.testing.assert_array_equal(y2, x2)

  def test_hbm_hbm_dma(self):
    def kernel(x_hbm_ref, y_hbm_ref):
      pltpu.sync_copy(x_hbm_ref.at[:8, :], y_hbm_ref.at[:, :128])
    x = jnp.arange(8 * 128.).reshape((8, 128))
    y = self.pallas_call(
        kernel,
        in_specs=[pl.BlockSpec(memory_space=pl.ANY)],
        out_specs=pl.BlockSpec(memory_space=pl.ANY),
        out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
    )(x)
    np.testing.assert_array_equal(y, x)

  def test_hbm_hbm_dma_with_memory_space_annotation_aliased_input(self):
    def kernel(x_hbm_ref, aliased_y_input, y_hbm_ref):
      del aliased_y_input
      pltpu.sync_copy(x_hbm_ref.at[:2], y_hbm_ref.at[pl.ds(1, 2)])
    x = jnp.arange(8 * 128.).reshape(8, 128)
    y_init = -jnp.arange(8 * 128.).reshape(8, 128)

    @jax.jit(donate_argnums=(1,))
    def f(x, y_init):
      y_init = pltpu.with_memory_space_constraint(y_init, pltpu.HBM)
      y_out = self.pallas_call(
          kernel,
          in_specs=[pl.BlockSpec(memory_space=pl.ANY),
                    pl.BlockSpec(memory_space=pltpu.HBM)],
          out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
          out_shape=jax.ShapeDtypeStruct.like(y_init),
          input_output_aliases={1: 0},
      )(x, y_init)
      # Transpose tests jnp op on result of pallas_call, verifying we don't leak
      # ShapedArrayWithMemorySpace.
      y_out = y_out.T
      return y_out
    y_out = f(x, y_init)
    expected = -jnp.arange(8 * 128.).reshape(8, 128)
    expected = expected.at[1:3].set(x[:2])
    np.testing.assert_array_equal(y_out, expected.T)

  def test_host_input_host_to_hbm_dma(self):
    if self.INTERPRET:
      self.skipTest('Interpret mode does not support host memory.')
    if jax.device_count() > 1:
      self.skipTest('Test only works with a single device.')
    def kernel(x_host_ref, y_hbm_ref):
      def body(sem):
        pltpu.async_copy(x_host_ref, y_hbm_ref, sem).wait()

      pl.run_scoped(body, pltpu.SemaphoreType.DMA)

    x = jnp.arange(8 * 128.0).reshape((8, 128))
    # Move input to the host.
    x = jax.device_put(
        x,
        jax.sharding.NamedSharding(
            jax.sharding.Mesh(jax.devices(), 'x'),
            jax.sharding.PartitionSpec(),
            memory_kind='pinned_host',
        ),
    )
    y = self.pallas_call(
        kernel,
        in_specs=[
            pl.BlockSpec(memory_space=pl.HOST),
        ],
        out_specs=pl.BlockSpec(memory_space=pl.ANY),
        out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
    )(x)
    np.testing.assert_array_equal(y, x)

  def test_hbm_to_host_host_output_dma(self):
    if jax.device_count() > 1:
      self.skipTest('Test only works with a single device.')
    def kernel(y_hbm_ref, x_host_ref):
      def body(sem):
        pltpu.async_copy(y_hbm_ref, x_host_ref, sem).wait()

      pl.run_scoped(body, pltpu.SemaphoreType.DMA)

    host_sharding = jax.sharding.NamedSharding(
        jax.sharding.Mesh(jax.devices(), 'x'),
        jax.sharding.PartitionSpec(),
        memory_kind='pinned_host',
    )
    x = jnp.arange(8 * 128.0).reshape((8, 128))

    @jax.jit(out_shardings=host_sharding)
    def f(x):
      return self.pallas_call(
          kernel,
          in_specs=[
              pl.BlockSpec(memory_space=pl.ANY),
          ],
          out_specs=pl.BlockSpec(memory_space=pl.HOST),
          out_shape=pl.MemoryRef(
              jax.core.ShapedArray((8, 128), jnp.float32), pl.HOST
          ),
      )(x)

    y = f(x)
    np.testing.assert_array_equal(y, x)

  def test_cannot_dma_with_nonscalar_semaphore_ref(self):
    def kernel(x_hbm_ref, y_hbm_ref):
      def body(sem):
        pltpu.async_copy(x_hbm_ref.at[pl.ds(8), :], y_hbm_ref.at[:, pl.ds(128)],
                         sem).wait()
      pl.run_scoped(body, pltpu.SemaphoreType.DMA((1,)))

    with self.assertRaisesRegex(ValueError, 'Cannot signal'):
      x = jnp.arange(8 * 128.).reshape((8, 128))
      self.pallas_call(
          kernel,
          in_specs=[
              pl.BlockSpec(memory_space=pl.ANY),
          ],
          out_specs=pl.BlockSpec(memory_space=pl.ANY),
          out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
      )(x)

  def test_dma_with_scalar_semaphore_ref(self):
    def kernel(x_hbm_ref, y_hbm_ref):
      def body(sem):
        pltpu.async_copy(x_hbm_ref.at[pl.ds(8), :], y_hbm_ref.at[:, pl.ds(128)],
                         sem.at[0]).wait()
      pl.run_scoped(body, pltpu.SemaphoreType.DMA((1,)))
    x = jnp.arange(8 * 128.).reshape((8, 128))

    y = self.pallas_call(
        kernel,
        in_specs=[
            pl.BlockSpec(memory_space=pl.ANY),
        ],
        out_specs=pl.BlockSpec(memory_space=pl.ANY),
        out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
    )(x)
    np.testing.assert_array_equal(y, x)

  @parameterized.parameters(((),), ((2,),), ((2, 2),))
  def test_output_dma_semaphore_ref(self, sem_shape):
    idx = (0,) * len(sem_shape)

    def kernel(x_hbm_ref, y_hbm_ref, sem_out):
      pltpu.make_async_copy(
          x_hbm_ref.at[pl.ds(8), :],
          y_hbm_ref.at[:, pl.ds(128)],
          sem_out.at[idx] if sem_shape else sem_out,
      ).start()

    def kernel2(x_hbm_ref, y_hbm_ref, sem_in, y_hbm_out):
      del y_hbm_out
      pltpu.make_async_copy(
          x_hbm_ref.at[pl.ds(8), :],
          y_hbm_ref.at[:, pl.ds(128)],
          sem_in.at[idx] if sem_shape else sem_in,
      ).wait()

    x = jnp.arange(8 * 128.0).reshape((8, 128))

    @jax.jit
    def body(x):
      y, sem_out = self.pallas_call(
          kernel,
          in_specs=[
              pl.BlockSpec(memory_space=pl.ANY),
          ],
          out_specs=[
              pl.BlockSpec(memory_space=pl.ANY),
              pl.BlockSpec(memory_space=pltpu.SEMAPHORE),
          ],
          out_shape=[
              jax.ShapeDtypeStruct((8, 128), jnp.float32),
              pltpu.SemaphoreType.DMA(sem_shape),
          ],
      )(x)

      y = self.pallas_call(
          kernel2,
          in_specs=[
              pl.BlockSpec(memory_space=pl.ANY),
              pl.BlockSpec(memory_space=pl.ANY),
              pl.BlockSpec(memory_space=pltpu.SEMAPHORE),
          ],
          out_specs=pl.BlockSpec(memory_space=pl.ANY),
          out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
          input_output_aliases={1: 0},
      )(x, y, sem_out)
      return y

    np.testing.assert_array_equal(body(x), x)

  def test_hbm_hbm_grid_dma(self):
    # When using the grid, we have to emit Mosaic window_params. Test that they
    # work correctly with ANY memory space operands.
    def kernel(x_hbm_ref, y_hbm_ref):
      i = pl.program_id(0)
      def body(sem):
        pltpu.async_copy(
            x_hbm_ref.at[pl.ds(i, 1)], y_hbm_ref.at[pl.ds(i, 1)], sem
        ).wait()
      pl.run_scoped(body, pltpu.SemaphoreType.DMA)
    x = jnp.arange(2 * 8 * 128.).reshape((2, 8, 128))
    y = self.pallas_call(
        kernel,
        in_specs=[
            pl.BlockSpec(memory_space=pl.ANY),
        ],
        out_specs=pl.BlockSpec(memory_space=pl.ANY),
        out_shape=jax.ShapeDtypeStruct((2, 8, 128), jnp.float32),
        grid=(2,),
    )(x)
    np.testing.assert_allclose(y, x)

  def test_hbm_vmem_dma(self):
    def kernel(x_hbm_ref, y_ref):
      def body(x_ref, sem):
        pltpu.async_copy(x_hbm_ref.at[pl.ds(8), :], x_ref.at[:, pl.ds(128)],
                         sem).wait()
        y_ref[...] = x_ref[...]
      pl.run_scoped(
          body, pltpu.VMEM((8, 128), jnp.float32), pltpu.SemaphoreType.DMA
      )
    x = jnp.arange(8 * 128.).reshape((8, 128))
    y = self.pallas_call(
        kernel,
        in_specs=[
            pl.BlockSpec(memory_space=pl.ANY),
        ],
        out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
    )(x)
    np.testing.assert_allclose(y, x)

  def test_vmem_hbm_dma(self):
    def kernel(x_ref, y_hbm_ref):
      def body(y_ref, sem):
        y_ref[...] = x_ref[...]
        pltpu.async_copy(y_ref, y_hbm_ref, sem).wait()
      pl.run_scoped(
          body, pltpu.VMEM((8, 128), jnp.float32), pltpu.SemaphoreType.DMA
      )
    x = jnp.arange(8 * 128.).reshape((8, 128))
    y = self.pallas_call(
        kernel,
        out_specs=pl.BlockSpec(memory_space=pl.ANY),
        out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
    )(x)
    np.testing.assert_allclose(y, x)

  def test_vmem_hbm_vmem_dma(self):
    def kernel(x_hbm_ref, y_hbm_ref):
      def body(x_ref, y_ref, sem):
        pltpu.async_copy(x_hbm_ref, x_ref, sem).wait()
        y_ref[...] = x_ref[...]
        pltpu.async_copy(y_ref, y_hbm_ref, sem).wait()
      pl.run_scoped(
          body,
          pltpu.VMEM((8, 128), jnp.float32),
          pltpu.VMEM((8, 128), jnp.float32),
          pltpu.SemaphoreType.DMA,
      )
    x = jnp.arange(8 * 128.).reshape((8, 128))
    y = self.pallas_call(
        kernel,
        in_specs=[pl.BlockSpec(memory_space=pl.ANY)],
        out_specs=pl.BlockSpec(memory_space=pl.ANY),
        out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
    )(x)
    np.testing.assert_allclose(y, x)

  def test_dma_with_regular_semaphore(self):
    if not (
        jtu.is_device_tpu(version=5, variant='p')
        or jtu.is_device_tpu_at_least(6)
    ):
      self.skipTest('Regular semaphores in DMAs require TPU v5p or TPU v6+')

    def kernel(x_hbm_ref, y_hbm_ref):
      def body(x_ref, y_ref, sem):
        pltpu.async_copy(x_hbm_ref, x_ref, sem)
        pl.semaphore_wait(sem)
        y_ref[...] = x_ref[...]
        pltpu.async_copy(y_ref, y_hbm_ref, sem)
        pl.semaphore_wait(sem)

      pl.run_scoped(
          body,
          pltpu.VMEM((8, 128), jnp.float32),
          pltpu.VMEM((8, 128), jnp.float32),
          pltpu.SemaphoreType.REGULAR,
      )

    x = jnp.arange(8 * 128.0).reshape((8, 128))
    y = self.pallas_call(
        kernel,
        in_specs=[pl.BlockSpec(memory_space=pl.ANY)],
        out_specs=pl.BlockSpec(memory_space=pl.ANY),
        out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
    )(x)
    np.testing.assert_allclose(y, x)

  def test_dma_wait_with_regular_semaphore_raises(self):
    def kernel(x_hbm_ref, y_hbm_ref):
      def body(x_ref, sem):
        pltpu.async_copy(x_hbm_ref, x_ref, sem).wait()

      pl.run_scoped(
          body,
          pltpu.VMEM((8, 128), jnp.float32),
          pltpu.SemaphoreType.REGULAR,
      )

    with self.assertRaisesRegex(ValueError, 'semaphore_wait'):
      x = jnp.arange(8 * 128.0).reshape((8, 128))
      self.pallas_call(
          kernel,
          in_specs=[pl.BlockSpec(memory_space=pl.ANY)],
          out_specs=pl.BlockSpec(memory_space=pl.ANY),
          out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
      )(x)

  def test_unrolled_dma_with_regular_semaphore_raises(self):
    if not (
        jtu.is_device_tpu(version=5, variant='p')
        or jtu.is_device_tpu_at_least(6)
    ):
      self.skipTest('Regular semaphores in DMAs require TPU v5p or TPU v6+')

    def kernel(x_hbm_ref, y_hbm_ref):
      def body(x_ref, sem):
        pltpu.async_copy(
            x_hbm_ref.at[:2, :2, :2, :2, :2, :],
            x_ref,
            sem,
        )
        pl.semaphore_wait(sem)

      pl.run_scoped(
          body,
          pltpu.VMEM((2, 2, 2, 2, 2, 128), jnp.float32),
          pltpu.SemaphoreType.REGULAR,
      )

    x = jnp.arange(2 * 3 * 3 * 3 * 3 * 128.0, dtype=jnp.float32).reshape(
        (2, 3, 3, 3, 3, 128)
    )
    with self.assertRaisesRegex(
        Exception,
        'Not implemented: Non-DMA semaphores in transfers that require'
        ' unrolling.',
    ):
      self.pallas_call(
          kernel,
          in_specs=[pl.BlockSpec(memory_space=pl.ANY)],
          out_specs=pl.BlockSpec(memory_space=pl.ANY),
          out_shape=jax.ShapeDtypeStruct((2, 3, 3, 3, 3, 128), jnp.float32),
      )(x)

  def test_hbm_smem_dma(self):
    def kernel(x_hbm_ref, y_ref):
      def body(x_ref, sem):
        pltpu.async_copy(x_hbm_ref, x_ref, sem).wait()
        y_ref[...] = x_ref[0, 0] * jnp.ones_like(y_ref)
      pl.run_scoped(
          body, pltpu.SMEM((8, 128), jnp.float32), pltpu.SemaphoreType.DMA
      )
    x = 4 * jnp.ones((8, 128), jnp.float32)
    y = self.pallas_call(
        kernel,
        in_specs=[
            pl.BlockSpec(memory_space=pl.ANY),
        ],
        out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
    )(x)
    np.testing.assert_allclose(y, x)

  def test_smem_hbm_dma(self):
    def kernel(x_ref, y_hbm_ref):
      def body(y_ref, sem):
        y_ref[0, 0] = 0.0
        y_ref[0, 1] = x_ref[4, 4]
        pltpu.async_copy(y_ref, y_hbm_ref, sem).wait()
      pl.run_scoped(
          body, pltpu.SMEM((1, 2), jnp.float32), pltpu.SemaphoreType.DMA
      )
    x = jnp.arange(8 * 128.).reshape((8, 128))
    y = self.pallas_call(
        kernel,
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.SMEM),
        ],
        out_specs=pl.BlockSpec(memory_space=pl.ANY),
        out_shape=jax.ShapeDtypeStruct((1, 2), jnp.float32),
    )(x)
    expected = jnp.zeros_like(x[0:1, 0:2]).at[0, 1].set(x[4, 4])
    np.testing.assert_allclose(y, expected)

  @parameterized.product(
      dtype=(jnp.float32, jnp.bfloat16, jnp.int8),
      slice_rows=(None, 8, 24),
  )
  def test_vmem_vmem_dma(
      self, dtype: jnp.dtype, slice_rows: int | None
  ) -> None:
    shape = (64, 256)
    window = slice(None) if slice_rows is None else slice(0, slice_rows)

    def kernel(x_ref, y_ref, o_ref):
      pltpu.sync_copy(y_ref, o_ref)
      pltpu.sync_copy(x_ref.at[window], o_ref.at[window])

    x = jnp.arange(math.prod(shape)).astype(dtype).reshape(shape)
    y = jnp.zeros_like(x)
    out = self.pallas_call(
        kernel,
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.VMEM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
        ],
        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
        out_shape=jax.ShapeDtypeStruct(shape, dtype),
        input_output_aliases={1: 0},
    )(x, y)
    np.testing.assert_array_equal(out, y.at[window].set(x[window]))

  def test_hbm_vmem_dma_slicing(self):
    def kernel(x_hbm_ref, y_ref):
      def body(sem):
        dma1 = pltpu.async_copy(
            x_hbm_ref.at[pl.ds(0, 8)], y_ref.at[pl.ds(0, 8)], sem
        )
        dma2 = pltpu.async_copy(
            x_hbm_ref.at[pl.ds(8, 8)], y_ref.at[pl.ds(8, 8)], sem
        )
        dma1.wait()
        dma2.wait()
      pl.run_scoped(body, pltpu.SemaphoreType.DMA)
    x = jnp.arange(2 * 8 * 128.).reshape((16, 128))
    y = self.pallas_call(
        kernel,
        in_specs=[
            pl.BlockSpec(memory_space=pl.ANY),
        ],
        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
        out_shape=jax.ShapeDtypeStruct((16, 128), jnp.float32),
    )(x)
    np.testing.assert_allclose(y, x)

  def test_hbm_vmem_dma_indexing(self):
    def kernel(x_hbm_ref, y_ref):
      def body(sem):
        dma1 = pltpu.async_copy(
            x_hbm_ref.at[0], y_ref.at[pl.ds(0, 8)], sem
        )
        dma2 = pltpu.async_copy(
            x_hbm_ref.at[1], y_ref.at[pl.ds(8, 8)], sem
        )
        dma1.wait()
        dma2.wait()
      pl.run_scoped(body, pltpu.SemaphoreType.DMA)
    x = jnp.arange(2 * 8 * 128.).reshape((2, 8, 128))
    y = self.pallas_call(
        kernel,
        in_specs=[
            pl.BlockSpec(memory_space=pl.ANY),
        ],
        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
        out_shape=jax.ShapeDtypeStruct((16, 128), jnp.float32),
    )(x)
    np.testing.assert_allclose(y, x.reshape((16, 128)))

  def test_hbm_vmem_dma_multiple_indexing(self):
    if self.INTERPRET:
      self.skipTest('Multiple indexing not supported in interpret mode.')

    def kernel(x_hbm_ref, y_ref):
      def body(sem):
        for i in range(3):
          dma1 = pltpu.async_copy(
              x_hbm_ref.at[pl.ds(i, 1)].at[0, 0], y_ref.at[i].at[pl.ds(0, 8)],
              sem
          )
          dma2 = pltpu.async_copy(
              x_hbm_ref.at[pl.ds(i, 1)].at[0, 1], y_ref.at[i].at[pl.ds(8, 8)],
              sem
          )
          dma1.wait()
          dma2.wait()
      pl.run_scoped(body, pltpu.SemaphoreType.DMA)
    x = jnp.arange(3 * 2 * 8 * 128.).reshape((3, 2, 8, 128))
    y = self.pallas_call(
        kernel,
        in_specs=[
            pl.BlockSpec(memory_space=pl.ANY),
        ],
        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
        out_shape=jax.ShapeDtypeStruct((3, 16, 128), jnp.float32),
    )(x)
    np.testing.assert_allclose(y, x.reshape((3, 16, 128)))

  def test_cannot_squeeze_lane_sublane(self):
    if self.INTERPRET:
      self.skipTest('Only works on Mosaic TPU.')

    def kernel(x_hbm_ref, y_ref):
      def body(sem):
        dma1 = pltpu.async_copy(
            x_hbm_ref.at[:, :, 0], y_ref.at[pl.ds(0, 8)], sem
        )
        dma2 = pltpu.async_copy(
            x_hbm_ref.at[:, :, 1], y_ref.at[pl.ds(8, 8)], sem
        )
        dma1.wait()
        dma2.wait()
      pl.run_scoped(body, pltpu.SemaphoreType.DMA)
    x = jnp.arange(2 * 8 * 128.).reshape((2, 8, 128))
    with self.assertRaises(Exception):
      _ = self.pallas_call(
          kernel,
          in_specs=[
              pl.BlockSpec(memory_space=pl.ANY),
          ],
          out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
          out_shape=jax.ShapeDtypeStruct((16, 128), jnp.float32),
      )(x)

  def test_hoisted_scratch_space(self):
    def kernel(x_ref, y_ref, scratch_ref):
      i = pl.program_id(0)
      @pl.when(i == 0)
      def _():
        scratch_ref[...] = x_ref[...]
      scratch_ref[...] += jnp.ones_like(scratch_ref)

      @pl.when(i == 2)
      def _():
        y_ref[...] = scratch_ref[...]

    x = jnp.arange(8 * 128.).reshape((8, 128))
    y = self.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            in_specs=[
                pl.BlockSpec((8, 128), lambda i: (0, 0)),
            ],
            scratch_shapes=[pltpu.VMEM((8, 128), jnp.float32)],
            out_specs=pl.BlockSpec((8, 128), lambda i: (0, 0)),
            grid=(3,),
        ),
        out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
    )(x)
    np.testing.assert_array_equal(y, x + 3)

  def test_hoisted_smem_space(self):
    def kernel(y_ref, scratch_ref):
      scratch_ref[0, 0] = pl.program_id(0)
      y_ref[...] = jnp.broadcast_to(scratch_ref[0, 0], y_ref.shape)

    y = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            in_specs=[],
            scratch_shapes=[pltpu.SMEM((1, 1), jnp.int32)],
            out_specs=pl.BlockSpec((None, 8, 128), lambda i: (i, 0, 0)),
            grid=(2,),
        ),
        out_shape=jax.ShapeDtypeStruct((2, 8, 128), jnp.int32),
    )()
    expected = jnp.broadcast_to(jnp.arange(2, dtype=jnp.int32)[..., None, None],
                                (2, 8, 128))
    np.testing.assert_array_equal(y, expected)

  def test_hoisted_semaphore(self):
    def kernel(x_bbm_ref, y_ref, sem, dma_sem):
      pl.semaphore_signal(sem)
      pl.semaphore_wait(sem)
      pltpu.async_copy(x_bbm_ref, y_ref, dma_sem).wait()

    x = jnp.arange(8 * 128.).reshape((8, 128))
    y = self.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            in_specs=[
                pl.BlockSpec(memory_space=pl.ANY),
            ],
            scratch_shapes=[pltpu.SemaphoreType.REGULAR,
                            pltpu.SemaphoreType.DMA],
            out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
        ),
        out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
    )(x)
    np.testing.assert_array_equal(y, x)

  @jtu.thread_unsafe_test()  # Uses a lot of TPU memory.
  def test_large_array_indexing(self):
    n = 6
    dtype = jnp.bfloat16
    # This test sometimes OOMs on smaller chips. We garbage collect
    # to increase the chance there is 6GB memory available.
    gc.collect()
    x = jax.lax.broadcasted_iota(dtype, (n, 1024 * 1024, 512), 0)

    def kernel(index, x, y, sem):
      pltpu.async_copy(x.at[index[0]], y.at[:], sem).wait()

    run = self.pallas_call(kernel,
                         grid_spec=pltpu.PrefetchScalarGridSpec(
                             num_scalar_prefetch=1,
                             in_specs=[
                                 pl.BlockSpec(
                                     memory_space=pl.ANY)],
                             out_specs=pl.BlockSpec(
                                 memory_space=pl.ANY),
                             scratch_shapes=[pltpu.SemaphoreType.DMA],
                             ),
                         out_shape=jax.ShapeDtypeStruct(x.shape[1:], dtype),
                         )

    for i in range(x.shape[0]):
      y = run(jnp.array([i], dtype=jnp.int32), x)
      np.testing.assert_array_equal(y, i)
      del y

  def test_dynamic_dma_on_2nd_minor(self):
    def kernel(array, data, index, size, _, sem):
      pltpu.async_copy(
            data.at[pl.ds(0, size[0])], array.at[pl.ds(index[0], size[0])], sem
        ).wait()

    def run(array, data, index, size):
      return pl.pallas_call(
            kernel,
            out_shape=array,
            in_specs=[
                pl.BlockSpec(memory_space=pl.ANY),
                pl.BlockSpec(memory_space=pltpu.VMEM),
                pl.BlockSpec(memory_space=pltpu.SMEM),
                pl.BlockSpec(memory_space=pltpu.SMEM),
            ],
            scratch_shapes=[
                pltpu.SemaphoreType.DMA,
            ],
            out_specs=pl.BlockSpec(memory_space=pl.ANY),
            input_output_aliases={0: 0},
        )(array, data, index, size)

    array = jnp.zeros((1024, 128), jnp.int32)
    data = jnp.ones((8, 128), jnp.int32)
    index = jnp.array([3], jnp.int32)
    size = jnp.array([5], jnp.int32)

    expected = array.at[index[0] : index[0] + size[0]].set(
        data[index[0] : index[0] + size[0]]
    )
    result = run(array, data, index, size)
    np.testing.assert_array_equal(result, expected)

  def test_unused_dma_descriptor_error(self):
    x = jnp.arange(8 * 128.0).reshape((8, 128))

    @functools.partial(
        pl.pallas_call,
        out_shape=jax.ShapeDtypeStruct.like(x),
        in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
        scratch_shapes=[pltpu.SemaphoreType.DMA],
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
    )
    def kernel(x_hbm_ref, o_hbm_ref, sem):
      pltpu.make_async_copy(x_hbm_ref, o_hbm_ref, sem)

    with self.assertLogs(level='ERROR') as log:
      kernel(x)
    [message] = log.output
    self.assertIn('AsyncCopyDescriptor was not used', message)

  def test_2d_vmem_column_write(self):
    nrows = 8
    ncols = 4

    @functools.partial(
        pl.pallas_call,
        out_shape=jax.ShapeDtypeStruct((nrows, ncols), jnp.int32),
        in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
        grid=(1,),
    )
    def kernel(in_ref, out_ref):
      scratch = jax.empty_ref(jax.ShapeDtypeStruct((nrows, ncols), jnp.int32), memory_space=pltpu.VMEM)
      for i in range(ncols):
        scratch[:nrows, i] = in_ref[...] + i
      out_ref[...] = scratch[...]

    x = jnp.arange(nrows, dtype=jnp.int32)
    y = kernel(x)
    expected = jnp.arange(nrows)[:, None] + jnp.arange(ncols)[None, :]
    np.testing.assert_array_equal(y, expected)

  @jtu.ignore_warning(
      category=DeprecationWarning, message="jax.pallas.select_ref is deprecated"
  )
  def test_select_ref(self):
    num_refs = 4
    @partial(
        pl.pallas_call,
        in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)] * num_refs,
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
        out_shape=jax.ShapeDtypeStruct((8 * num_refs, 128), jnp.int32),
    )
    def kernel(*hbm_refs):
      *x_hbm_refs, y_hbm_ref = hbm_refs
      def body(sem):
        @pl.loop(0, num_refs)
        def _(i):
          pltpu.async_copy(pl.select_ref(i, *x_hbm_refs),
                           y_hbm_ref.at[pl.ds(8 * i, 8)],
                           pl.select_ref(i, sem.at[0], sem.at[1])).wait()
      pl.run_scoped(body, pltpu.SemaphoreType.DMA(2))

    x = jnp.arange(8 * num_refs * 128).reshape((8 * num_refs, 128))
    xs = jnp.split(x, num_refs)
    y = kernel(*xs)
    np.testing.assert_array_equal(y, x)

  @jtu.ignore_warning(
      category=DeprecationWarning, message="jax.pallas.select_ref is deprecated"
  )
  def test_select_ref_smem_index(self):
    @partial(
        pl.pallas_call,
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.SMEM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ],
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
        out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
    )
    def kernel(idx_ref, x0_hbm_ref, x1_hbm_ref, y_hbm_ref):
      def body(sem):
        x_hbm_ref = pl.select_ref(idx_ref[...], x0_hbm_ref.at[0:8], x1_hbm_ref)
        pltpu.async_copy(x_hbm_ref, y_hbm_ref, sem).wait()
      pl.run_scoped(body, pltpu.SemaphoreType.DMA)

    x0 = jnp.arange(8 * 128).reshape((8, 128)).astype(jnp.float32)
    x1 = jnp.zeros((8, 128)).astype(jnp.float32)
    idx = jnp.array(0, jnp.int32)
    y = kernel(idx, x0, x1)
    np.testing.assert_allclose(y, [x0, x1][idx][0:8])

  @jtu.ignore_warning(
      category=DeprecationWarning, message="jax.pallas.select_ref is deprecated"
  )
  def test_select_ref_nested(self):
    num_refs = 4
    @partial(
        pl.pallas_call,
        in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)] * num_refs,
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
        out_shape=jax.ShapeDtypeStruct((8 * num_refs, 256), jnp.int32),
    )
    def kernel(*hbm_refs):
      *x_hbm_refs, y_hbm_ref = hbm_refs
      def body(sem):
        @pl.loop(0, num_refs)
        def _(i):
          nested_refs = (
              pl.select_ref(0, r.at[:, :128], r.at[:, 128:])
              for r in x_hbm_refs
          )
          pltpu.async_copy(pl.select_ref(i, *nested_refs).reshape(8, 128),
                           y_hbm_ref.at[pl.ds(8 * i, 8), :128],
                           sem.at[0]).wait()
      pl.run_scoped(body, pltpu.SemaphoreType.DMA(2))

    x = jnp.arange(8 * num_refs * 256).reshape((8 * num_refs, 256))
    xs = jnp.split(x, num_refs)
    y = kernel(*xs)
    np.testing.assert_array_equal(y[:, :128], x[:, :128])

  @parameterized.named_parameters(
      ("at", lambda r: r.at[8:]),
      ("reshape", lambda r: r.reshape(2, 8, 128).at[1]),
      ("bitcast", lambda r: r.bitcast(jnp.int16).at[16:].bitcast(jnp.int32)),
      ("pad_ref", lambda r: pl.pad_ref(r.at[8:], (8, 128)), pltpu.VMEM, 100),
      ("annotate", lambda r: pltpu.annotate(r.at[8:], no_hazard=True),
       pltpu.VMEM),
      ("memory_space_cast", lambda r: r.at[8:].memory_space_cast(pltpu.HBM)))
  @jtu.ignore_warning(
      category=DeprecationWarning, message="jax.pallas.select_ref is deprecated"
  )
  def test_select_ref_transformed(
      self, transform, mem_space=pltpu.HBM, cols=128):
    @partial(
        pl.pallas_call,
        in_specs=[pl.BlockSpec(memory_space=pltpu.SMEM)]
        + [pl.BlockSpec(memory_space=mem_space)] * 2,
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
        out_shape=jax.ShapeDtypeStruct((8, 128), jnp.int32),
        scratch_shapes=[pltpu.SemaphoreType.DMA])
    def kernel(idx_ref, x0_ref, x1_ref, y_ref, sem):
      ref = pl.select_ref(idx_ref[...], x0_ref, x1_ref)
      pltpu.async_copy(transform(ref), y_ref, sem).wait()

    x0, x1 = jnp.split(jnp.arange(2 * 16 * cols).reshape((32, cols)), 2)
    jaxpr_str = str(jax.make_jaxpr(kernel)(jnp.int32(0), x0, x1))
    self.assertRegex(jaxpr_str, r"\{select\([a-z]+\)\}")
    for idx, x in enumerate((x0, x1)):
      out = kernel(jnp.int32(idx), x0, x1)
      np.testing.assert_array_equal(out[:, :cols], x[8:])

  @jtu.ignore_warning(
      category=DeprecationWarning, message="jax.pallas.select_ref is deprecated"
  )
  def test_select_ref_nested_imbalanced(self):
    @partial(
        pl.pallas_call,
        in_specs=[pl.BlockSpec(memory_space=pltpu.SMEM)] * 2
        + [pl.BlockSpec(memory_space=pltpu.HBM)] * 3,
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
        out_shape=jax.ShapeDtypeStruct((8, 128), jnp.int32),
        scratch_shapes=[pltpu.SemaphoreType.DMA])
    def kernel(i_ref, j_ref, a_ref, b_ref, c_ref, out_ref, sem):
      inner = pl.select_ref(j_ref[...], a_ref, b_ref)
      src = pl.select_ref(i_ref[...], inner, c_ref).at[8:]
      pltpu.async_copy(src, out_ref, sem).wait()

    a, b, c = jnp.split(jnp.arange(3 * 16 * 128).reshape((48, 128)), 3)
    for (i, j), expected in [((0, 0), a), ((0, 1), b), ((1, 0), c)]:
      out = kernel(jnp.int32(i), jnp.int32(j), a, b, c)
      np.testing.assert_array_equal(out, expected[8:])

  @jtu.ignore_warning(
      category=DeprecationWarning, message="jax.pallas.select_ref is deprecated"
  )
  def test_select_ref_dst(self):
    num_refs = 4

    @jax.jit
    def fn(x):
      y_refs = [
          jax.new_ref(jnp.zeros((8, 128), jnp.int32)) for _ in range(num_refs)
      ]

      @pl.kernel(
          mesh=pltpu.TensorCoreMesh(axis_name='core', num_cores=1),
          scratch_types=(pltpu.SemaphoreType.DMA(2),),
      )
      def kernel(x_hbm_ref, *y_and_sem_refs):
        *y_hbm_refs, sem = y_and_sem_refs

        @pl.loop(0, num_refs)
        def _(i):
          pltpu.async_copy(
              x_hbm_ref.at[pl.ds(8 * i, 8)],
              pl.select_ref(i, *(r.at[pl.ds(0, 8)] for r in y_hbm_refs)),
              pl.select_ref(i % 2, sem.at[0], sem.at[1]),
          ).wait()

      kernel(x, *y_refs)
      return [jax.freeze(y_ref) for y_ref in y_refs]

    x = jnp.arange(8 * num_refs * 128, dtype=jnp.int32).reshape(
        (8 * num_refs, 128)
    )
    ys = fn(x)
    for i, y in enumerate(ys):
      np.testing.assert_array_equal(y, x[8 * i : 8 * (i + 1)])

  def test_single_element_input_output_dma(self):
    # Reproducer from https://github.com/jax-ml/jax/issues/39505.
    shape = (1, 1)

    @jax.jit
    def fn(x):
      o_hbm = jax.empty_ref(jax.typeof(x))
      kernel = pl.kernel(
          pltpu.sync_copy,
          mesh=pltpu.TensorCoreMesh(axis_name='core', num_cores=1),
      )
      kernel(x, o_hbm)
      return jax.freeze(o_hbm)

    # Loop a few times to make sure we don't get a spurious match due to the
    # HBM having the right value by chance.
    for i in range(10):
      x = jnp.full(shape, i, dtype=jnp.int32)
      np.testing.assert_array_equal(fn(x), x)

  def test_dma_stride_2gib(self):
    def kernel(x_ref, o_ref):
      pltpu.sync_copy(x_ref.at[:, pl.ds(0, 1)], o_ref)

    f = self.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((2, 1, 8, 128), jnp.bfloat16),
        in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
    )
    expected = jnp.arange(2 * 8 * 128, dtype=jnp.bfloat16).reshape(2, 1, 8, 128)
    x = jax.jit(
        lambda e: jnp.zeros((2, 2**20, 8, 128), dtype=jnp.bfloat16)
        .at[:, :1]
        .set(e)
    )(expected)
    np.testing.assert_array_equal(f(x), expected)

  @parameterized.named_parameters(
      dict(
          testcase_name='contiguous_32b',
          shape=(8, 128),
          src_slc=(slice(0, 1), slice(0, 8)),
          dst_slc=(slice(1, 2), slice(0, 8)),
      ),
      dict(
          testcase_name='strided_1d_32b',
          shape=(8, 128),
          src_slc=(slice(0, 4), slice(0, 8)),
          dst_slc=(slice(4, 8), slice(0, 8)),
      ),
      dict(
          testcase_name='strided_1d_96b',
          shape=(8, 128),
          src_slc=(slice(0, 4), slice(0, 24)),
          dst_slc=(slice(4, 8), slice(0, 24)),
      ),
      dict(
          testcase_name='strided_2d_64b',
          shape=(4, 8, 128),
          src_slc=(slice(0, 2), slice(0, 4), slice(0, 16)),
          dst_slc=(slice(2, 4), slice(4, 8), slice(0, 16)),
      ),
      dict(
          testcase_name='strided_4d_32b',
          shape=(3, 3, 3, 8, 128),
          src_slc=(
              slice(0, 2),
              slice(0, 2),
              slice(0, 2),
              slice(0, 4),
              slice(0, 8),
          ),
          dst_slc=(
              slice(1, 3),
              slice(1, 3),
              slice(1, 3),
              slice(4, 8),
              slice(0, 8),
          ),
      ),
  )
  def test_sub_512b_dma(self, shape, src_slc, dst_slc):
    if not (
        jtu.is_device_tpu(version=5, variant='p')
        or jtu.is_device_tpu_at_least(6)
    ):
      self.skipTest('Sub-512B DMA requires TPU v5p or TPU v6+')

    def kernel(x_hbm, o_hbm, vmem):
      pltpu.sync_copy(x_hbm.at[src_slc], vmem.at[src_slc])
      pltpu.sync_copy(vmem.at[src_slc], vmem.at[dst_slc])
      pltpu.sync_copy(vmem.at[dst_slc], o_hbm.at[dst_slc])

    fn = self.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct(shape, jnp.float32),
        in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
        scratch_shapes=[pltpu.VMEM(shape, jnp.float32)],
        input_output_aliases={0: 0},
    )
    x = np.arange(math.prod(shape), dtype=np.float32).reshape(shape)
    expected = x.copy()
    expected[dst_slc] = x[src_slc]
    np.testing.assert_array_equal(fn(x), expected)


class PallasCallDMAInterpretTest(PallasCallDMATest):
  INTERPRET = True

  def test_interpret_local_dma(self):
    # We run this test in interpret mode to test semaphore counting.
    # On a physical device the values update asynchronously so we cannot
    # deterministically check the values.
    def test_kernel(x_ref,
                o_ref,
                sem_out_ref,
                copy_sem,
                ):
      o_ref[...] = jnp.zeros_like(o_ref[...])
      input_to_output_copy = pltpu.make_async_copy(
          src_ref=x_ref.at[0:8],
          dst_ref=o_ref.at[0:8],
          sem=copy_sem.at[0],
      )
      input_to_output_copy.start()
      sem_out_ref[0, :] = jnp.ones_like(
          sem_out_ref[0, :]) * pl.semaphore_read(copy_sem.at[0])
      input_to_output_copy.wait()
      sem_out_ref[1, :] = jnp.ones_like(
          sem_out_ref[0, :]) * pl.semaphore_read(copy_sem.at[0])

    out_shape = (jax.ShapeDtypeStruct((16, 128), jnp.int32),
                 jax.ShapeDtypeStruct((2, 1), jnp.int32))
    grid_spec = pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            in_specs=[
                pl.BlockSpec(memory_space=pl.ANY),
            ],
            scratch_shapes=(
                [pltpu.SemaphoreType.DMA(2,)]
            )
        )

    kernel = pl.pallas_call(
        test_kernel,
        out_shape=out_shape,
        grid_spec=grid_spec,
        interpret=True,
    )
    x = jax.random.randint(
        jax.random.key(0), shape=(16, 128), minval=0, maxval=128)

    result, semaphores = kernel(x)
    np.testing.assert_array_equal(result[0:8], x[0:8])
    np.testing.assert_array_equal(result[8:], jnp.zeros_like(result[8:]))

    # Make sure semaphores have the correct value before and after DMA wait.
    result_sem_pre_wait = semaphores[0, 0]
    np.testing.assert_array_equal(result_sem_pre_wait, result[0:8].size)
    result_sem_post_wait = semaphores[1, 0]
    np.testing.assert_array_equal(result_sem_post_wait, 0)

  def test_interpreter_semaphore_counting(self):
    # We run this test in interpret mode because the kernel exits with
    # non-zero values. In normal Pallas this would crash the kernel.
    def test_kernel(o_ref,
                    sem_ref,
                ):
      o_ref[...] = jnp.zeros_like(o_ref)
      pl.semaphore_signal(sem_ref.at[0], 1)
      pl.semaphore_signal(sem_ref.at[1], 2)
      pl.semaphore_signal(sem_ref.at[2], 3)
      pl.semaphore_signal(sem_ref.at[3], 4)
      o_ref[0, 0] = pl.semaphore_read(sem_ref.at[0])
      o_ref[1, 0] = pl.semaphore_read(sem_ref.at[1])
      o_ref[2, 0] = pl.semaphore_read(sem_ref.at[2])
      o_ref[3, 0] = pl.semaphore_read(sem_ref.at[3])
      pl.semaphore_wait(sem_ref.at[0], 4)
      pl.semaphore_wait(sem_ref.at[1], 3)
      pl.semaphore_wait(sem_ref.at[2], 2)
      pl.semaphore_wait(sem_ref.at[3], 1)
      o_ref[4, 0] = pl.semaphore_read(sem_ref.at[0])
      o_ref[5, 0] = pl.semaphore_read(sem_ref.at[1])
      o_ref[6, 0] = pl.semaphore_read(sem_ref.at[2])
      o_ref[7, 0] = pl.semaphore_read(sem_ref.at[3])

    out_shape = jax.ShapeDtypeStruct((8, 1), jnp.int32)
    grid_spec = pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            scratch_shapes=(
                [pltpu.SemaphoreType.REGULAR(4,)]
            )
        )
    results = pl.pallas_call(
        test_kernel,
        out_shape=out_shape,
        grid_spec=grid_spec,
        interpret=True,
    )()
    expected = jnp.array([1, 2, 3, 4, -3, -1, 1, 3]).reshape(out_shape.shape)
    np.testing.assert_array_equal(results, expected)


class PallasCallTest(ptu.PallasTPUTest):

  @jtu.thread_unsafe_test()
  def test_cond_extui(self):
    # NOTE: If the ``cond`` lowering changes, we might need to also update
    # the logic in the canonicalize-memory-space pass.
    if self.INTERPRET:
      self.skipTest('Not supported in interpret mode.')

    @functools.partial(
        self.pallas_call,
        out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
        grid=(1,),
    )
    def kernel(x_ref, y_ref):
      @pl.when(pl.program_id(0) == 0)
      def on_true():
        y_ref[...] = x_ref[...]

    with mock.patch.object(
        mosaic,
        'lower_module_to_custom_call',
        wraps=mosaic.lower_module_to_custom_call,
    ) as mock_lower:
      jax.jit(kernel).lower(jax.ShapeDtypeStruct((8, 128), jnp.float32))

    mock_lower.assert_called_once()
    module = mock_lower.call_args.kwargs['module']
    self.assertRegex(
        str(module),
        r'(?s)%(?P<ext>\d+) = arith\.extui %\d+ : i1 to i32.*'
        r'%(?P<cmp>\d+) = arith\.cmpi ne, %(?P=ext), %c0_i32[^\s]* : i32.*'
        r'scf\.if %(?P=cmp)',
    )

  def test_memory_space_like(self):
    x = jax.ShapeDtypeStruct((2, 3), jnp.float32)
    ref = pltpu.VMEM.like(x)
    self.assertEqual(ref.inner_aval.shape, (2, 3))
    self.assertEqual(ref.inner_aval.dtype, jnp.float32)
    self.assertEqual(ref.memory_space, pltpu.VMEM)

  @parameterized.parameters([
      dict(shape=shape, dty=dty)
      for shape, dty in itertools.product(
          [(4, 2, 9), (1, 1025), (1024, 1024)], [jnp.float32, jnp.int32]
      )
  ])
  def test_double_replicated_reduction(self, shape, dty):
    def body(o_ref):
      x = jnp.full(shape, 2.0, dtype=dty)
      reduction = jnp.sum(x, axis=None)
      bcast = jnp.full((vregs_in_block * 1024,), reduction)
      o_ref[:] = bcast

    vregs_in_block = 2
    total_vregs = 4

    data_size = total_vregs * 1024
    block_size = vregs_in_block * 1024

    @jax.jit
    def reduce():
      return self.pallas_call(
        body,
        out_shape=jax.ShapeDtypeStruct((data_size,), dty),
        in_specs=[],
        out_specs=pl.BlockSpec((block_size,), lambda i: i),
        grid= data_size // block_size,
    )()

    x = jnp.full(shape, 2.0, dtype=dty)
    z = jax.block_until_ready(reduce())
    reduce_value = jnp.sum(jnp.full(shape, x), dtype=dty)
    np.testing.assert_allclose(z, reduce_value)

    @jax.jit
    def reduce_with_shape_invariant_numerics():
      return self.pallas_call(
          body,
          out_shape=jax.ShapeDtypeStruct((data_size,), dty),
          in_specs=[],
          out_specs=pl.BlockSpec((block_size,), lambda i: i),
          grid=data_size // block_size,
          compiler_params=pltpu.CompilerParams(shape_invariant_numerics=True),
      )()

    np.testing.assert_allclose(
        jax.block_until_ready(reduce_with_shape_invariant_numerics()),
        reduce_value,
    )

  def test_scalar_any_input(self):
    if not jtu.is_device_tpu_at_least(4):
      self.skipTest('Needs a newer TPU')
    def kernel(src, dst, sem):
      pltpu.async_copy(src, dst, sem).wait()

    def run(src):
      return pl.pallas_call(
          kernel,
          out_shape=jax.ShapeDtypeStruct(src.shape, jnp.float32),
          in_specs=[pl.BlockSpec(memory_space=pl.ANY)],
          scratch_shapes=[pltpu.SemaphoreType.DMA],
          out_specs=pl.BlockSpec(memory_space=pltpu.SMEM),
      )(src)
    x = jnp.full((1,), 3.1415, dtype=jnp.float32)
    np.testing.assert_array_equal(run(x), x)

  def test_sum_in_smem(self):
    def kernel(x, out):
      a = jnp.array(0, dtype=jnp.int32)
      for i in range(4):
        for j in range(4):
          out[i, j] = a.astype(out.dtype)
          a += x[i, j].astype(jnp.int32)

    x = jnp.ones((4, 4), jnp.int16)
    spec = pl.BlockSpec(memory_space=pltpu.SMEM)
    y = pl.pallas_call(kernel, in_specs=[spec], out_specs=spec, out_shape=x)(x)
    np.testing.assert_array_equal(
        y, jnp.arange(16, dtype=jnp.int32).reshape(4, 4)
    )

  @parameterized.parameters([
      dict(
          m=m,
          replicated=replicated,
          reduced_dims=reduced_dims,
          dty=dty,
          reduce_func=reduce_func,
      )
      for m, replicated, reduced_dims, dty, reduce_func in itertools.product(
          [128, 256],
          [(True, True), (False, True), (True, False)],
          [(0, 1), (0,), (1,)],
          [jnp.float32, jnp.int32],
          [jnp.sum, jnp.max, jnp.min],
      )
  ])
  def test_replicated_broadcast_reduction(
      self, m, replicated, reduced_dims, dty, reduce_func
  ):
    in_shape = (1 if replicated[0] else m, 1 if replicated[1] else m)
    red_shape = [m, m]
    for d in reduced_dims:
      red_shape[d] = 1

    def body(x_ref, o_ref):
      x = x_ref[:]
      dilated_x = jnp.broadcast_to(x, (m, m))
      reduced = reduce_func(dilated_x, axis=reduced_dims).reshape(red_shape)
      o_ref[:] = reduced

    @jax.jit
    def reduce(x):
      return self.pallas_call(
        body,
        out_shape=jax.ShapeDtypeStruct(red_shape, dty),
        in_specs=[pl.BlockSpec(in_shape)],
        out_specs=pl.BlockSpec(red_shape),
        grid=1,
    )(x)

    x = jnp.full(in_shape, 2.0, dtype=dty)
    y = jax.block_until_ready(reduce(x))
    dilated_x = jnp.broadcast_to(x, (m, m))
    expected = reduce_func(dilated_x, axis=reduced_dims).reshape(red_shape)
    np.testing.assert_allclose(y, expected)

    @jax.jit
    def reduce_with_shape_invariant_numerics(x):
      return self.pallas_call(
          body,
          out_shape=jax.ShapeDtypeStruct(red_shape, dty),
          in_specs=[pl.BlockSpec(in_shape)],
          out_specs=pl.BlockSpec(red_shape),
          grid=1,
          compiler_params=pltpu.CompilerParams(shape_invariant_numerics=True),
      )(x)

    np.testing.assert_allclose(
        jax.block_until_ready(reduce_with_shape_invariant_numerics(x)), expected
    )

  @parameterized.named_parameters(
      ('case_a_f32', jnp.float32, (1, 4, 1), (1, 4, 4), (4, 4, 1)),
      ('case_b_f32', jnp.float32, (1, 8, 1), (8, 8, 1), (1, 2, 8, 4)),
      ('case_c_i32', jnp.int32, (1, 4, 1), (64, 4, 4), (256, 4, 1)),
  )
  def test_broadcast_then_reshape(self, dtype, src, mid, dst):
    if src == (1, 8, 1) and not jtu.is_device_tpu_at_least(5):
      self.skipTest('Requires TPU v5+ for sublane gather')

    def kernel(x_ref, o_ref):
      o_ref[...] = jnp.broadcast_to(x_ref[...], mid).reshape(dst)

    x = (jnp.arange(math.prod(src), dtype=dtype) + 1).reshape(src)
    out = self.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct(dst, dtype),
    )(x)
    expected = jnp.broadcast_to(x, mid).reshape(dst)
    np.testing.assert_array_equal(out, expected)

  def test_cost_analysis(self):
    def kernel(x, y):
      y[:] = x[:]
    x = jnp.arange(1024.).reshape(8, 128)
    f = self.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
        cost_estimate=pl.CostEstimate(
            flops=1234, transcendentals=21, bytes_accessed=12345
        ),
    )
    @jax.jit
    def wrapper(x_arg):
      x_hbm = pltpu.with_memory_space_constraint(x_arg, pltpu.HBM)
      return f(x_hbm)
    analysis_result = wrapper.lower(x).compile().cost_analysis()
    self.assertEqual(analysis_result['flops'], 1234)
    self.assertEqual(analysis_result['transcendentals'], 21)
    self.assertEqual(analysis_result['bytes accessed'], 12345)

  def test_cost_analysis_vmap(self):
    def kernel(x, y):
      y[:] = x[:]
    batch_size = 3
    x = jnp.arange(batch_size * 1024.).reshape(batch_size, 8, 128)
    f = self.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
        cost_estimate=pl.CostEstimate(
            flops=1234, transcendentals=21, bytes_accessed=12345
        ),
    )
    f = jax.vmap(f)
    @jax.jit
    def wrapper(x_arg):
      x_hbm = pltpu.with_memory_space_constraint(x_arg, pltpu.HBM)
      return f(x_hbm)
    analysis_result = wrapper.lower(x).compile().cost_analysis()
    self.assertEqual(analysis_result['flops'], batch_size * 1234)
    self.assertEqual(analysis_result['transcendentals'], batch_size * 21)
    self.assertEqual(analysis_result['bytes accessed'], batch_size * 12345)

  def test_cost_analysis_vmap_symbolic_batch_size(self):
    # When exporting a module with a symbolic batch size, the cost analysis
    # should be stripped from the tpu_custom_call because we can't accurately
    # scale it by the dynamic batch size.

    def kernel(x, y):
      y[:] = x[:]

    flops = 1234
    transcendentals = 21
    bytes_accessed = 12345

    f = self.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
        cost_estimate=pl.CostEstimate(
            flops=flops,
            transcendentals=transcendentals,
            bytes_accessed=bytes_accessed,
        ),
    )
    f = jax.vmap(f)

    batch_size = 3
    x = jnp.arange(batch_size * 1024.0).reshape(batch_size, 8, 128)
    exported_module = pl.lower_as_mlir(jax.jit(f), x, dynamic_shapes=True)

    self.assertIn('tpu_custom_call', str(exported_module))
    self.assertIn('cost_estimate', str(exported_module))
    # The exported module string encodes " as \22.
    self.assertIn(f'flops\\22:{batch_size * flops}', str(exported_module))
    self.assertIn(
        f'transcendentals\\22:{batch_size * transcendentals}',
        str(exported_module),
    )
    self.assertIn(
        f'bytes_accessed\\22:{batch_size * bytes_accessed}',
        str(exported_module),
    )

    x_shape = jax.ShapeDtypeStruct(
        jax.export.symbolic_shape('b, 8, 128'), jnp.float32
    )
    exported_module = pl.lower_as_mlir(jax.jit(f), x_shape, dynamic_shapes=True)
    # Assert that the cost analysis is not present in the serialized module.
    self.assertIn('tpu_custom_call', str(exported_module))
    self.assertNotIn('cost_estimate', str(exported_module))
    self.assertNotIn('flops', str(exported_module))
    self.assertNotIn('transcendentals', str(exported_module))
    self.assertNotIn('bytes_accessed', str(exported_module))

  def test_vmem_limit(self):
    shape = (128, 128)

    def kernel(x_ref, y_ref):
      y_ref[...] = x_ref[...]

    x = jnp.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    with self.assertRaises(jax.errors.JaxRuntimeError):
      self.pallas_call(
          kernel,
          out_shape=x,
          compiler_params=pltpu.CompilerParams(vmem_limit_bytes=256),
      )(x)
    self.pallas_call(
        kernel,
        out_shape=x,
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=int(2**18)),
    )(x)

  @parameterized.named_parameters(
      ('bf16_2x1_1x1', jnp.bfloat16, (2, 1), (1, 1)),
      ('bf16_4x2_1x1', jnp.bfloat16, (4, 2), (1, 1)),
      ('bf16_8x4_1x2', jnp.bfloat16, (8, 4), (1, 2)),
      ('bf16_6x2_3x1', jnp.bfloat16, (6, 2), (3, 1)),
      ('f8_e5m2_4x2_1x1', jnp.float8_e5m2, (4, 2), (1, 1)),
      ('f8_e5m2_4x2_2x1', jnp.float8_e5m2, (4, 2), (2, 1)),
      ('f8_e5m2_8x4_1x2', jnp.float8_e5m2, (8, 4), (1, 2)),
  )
  def test_l2m_with_small_second_minor_blocks(
      self, dtype, in_multipliers, block_multipliers
  ):
    if not jtu.is_device_tpu_at_least(4):
      self.skipTest('Large second minor layout requires TPU v4+')

    sublane_count = pltpu.get_tpu_info().num_sublanes
    lane_count = pltpu.get_tpu_info().num_lanes
    m = in_multipliers[0] * sublane_count
    n = in_multipliers[1] * lane_count
    bm = block_multipliers[0] * sublane_count
    bn = block_multipliers[1] * lane_count

    def custom_kernel(x_ref, o_ref):
      o_ref[...] = x_ref[...]

    packing = 4 // jnp.dtype(dtype).itemsize
    tile_size = (sublane_count * packing, lane_count)
    layout = Layout(major_to_minor=(0, 1), tiling=(tile_size, (packing, 1)))

    @jax.jit
    def matmul_then_pallas(a, b):
      c = (a @ b).astype(dtype)
      # Enforce large second minor for kernel inputs.
      c_constrained = with_layout_constraint(c, layout)
      out = self.pallas_call(
          custom_kernel,
          out_shape=c,
          in_specs=[
              pl.BlockSpec(block_shape=(bm, bn), index_map=lambda i, j: (i, j))
          ],
          out_specs=pl.BlockSpec(
              block_shape=(bm, bn), index_map=lambda i, j: (i, j)
          ),
          grid=(m // bm, n // bn),
      )(c_constrained)
      return out, c

    k = 128
    k1, k2 = jax.random.split(jax.random.key(0))
    a = jax.random.normal(k1, (m, k), dtype=jnp.bfloat16)
    b = jax.random.normal(k2, (k, n), dtype=jnp.bfloat16)
    out, expected = matmul_then_pallas(a, b)
    np.testing.assert_array_equal(out, expected)

  @parameterized.product(
      block_rows=[1, 2, 4],
      dtype=[jnp.float32, jnp.bfloat16],
      small_blocks=['input', 'output'],
  )
  def test_blocks_smaller_than_sublane_tiling(
      self, block_rows, dtype, small_blocks
  ):
    if not jtu.is_libtpu_at_least('0.0.54'):
      self.skipTest('Requires libtpu >= 0.0.54')

    # The smallest 2nd minor tiling covers one sublane, or two before TPU v4.
    min_rows = 4 // jnp.dtype(dtype).itemsize
    if not jtu.is_device_tpu_at_least(4):
      min_rows *= 2
    if block_rows < min_rows:
      self.skipTest(f'Blocks need at least {min_rows} rows')

    sublane_count = pltpu.get_tpu_info().num_sublanes
    lane_count = pltpu.get_tpu_info().num_lanes
    # The array is tiled with (sublane_count, lane_count). Its last tile of rows
    # is only partially used, and the last block is padded along the lanes.
    shape = (2, 2 * sublane_count + 4, 3 * lane_count)
    bn = 2 * lane_count
    grid = (shape[0], shape[1] // block_rows, 2)
    # The same array with one row block per index of an extra dimension. Its
    # blocks span the whole 2nd minor dimension, so they are not retiled.
    split_shape = (shape[0], grid[1], block_rows, shape[2])
    small_spec = pl.BlockSpec((1, block_rows, bn), lambda l, i, j: (l, i, j))
    split_spec = pl.BlockSpec(
        (1, 1, block_rows, bn), lambda l, i, j: (l, i, 0, j)
    )

    def kernel(x_ref, o_ref):
      if small_blocks == 'input':
        o_ref[0] = x_ref[...]
      else:
        o_ref[...] = x_ref[0]

    x = (jnp.arange(math.prod(shape)) % 251).astype(dtype).reshape(shape)
    if small_blocks == 'input':
      out = self.pallas_call(
          kernel,
          out_shape=jax.ShapeDtypeStruct(split_shape, dtype),
          in_specs=[small_spec],
          out_specs=split_spec,
          grid=grid,
      )(x)
    else:
      out = self.pallas_call(
          kernel,
          out_shape=jax.ShapeDtypeStruct(shape, dtype),
          in_specs=[split_spec],
          out_specs=small_spec,
          grid=grid,
      )(x.reshape(split_shape))
    np.testing.assert_array_equal(out.reshape(shape), x)

  def test_jitted_kernel_with_program_id(self):
    @jax.jit
    def body(x_ref, o_ref):
      i = pl.program_id(0).astype(x_ref.dtype)
      o_ref[...] = x_ref[...] + i

    x = jnp.arange(2048, dtype=jnp.float32)

    def run(x):
      return self.pallas_call(
          body,
          out_shape=jax.ShapeDtypeStruct.like(x),
          in_specs=[pl.BlockSpec((1024,), lambda i: i)],
          out_specs=pl.BlockSpec((1024,), lambda i: i),
          grid=(2,),
      )(x)

    res = run(x)
    expected = x + jnp.concatenate([
        jnp.zeros(1024, dtype=x.dtype),
        jnp.ones(1024, dtype=x.dtype),
    ])
    np.testing.assert_allclose(res, expected)

  def test_fori_loop_unroll_with_program_id(self):
    @functools.partial(self.pallas_call,
                       out_shape=jax.ShapeDtypeStruct((512,), jnp.int32),
                       grid=(2,),
                       in_specs=(pl.BlockSpec((256,), lambda i: (i,)),),
                       out_specs=pl.BlockSpec((256,), lambda i: (i,)))
    def f(x_ref, y_ref):
      y_ref[...] = x_ref[...]
      def body(i, _):
        pid = pl.program_id(0)
        y_ref[...] += pid + i
      lax.fori_loop(0, 4, body, None, unroll=2)

    x = jnp.zeros((512,), jnp.int32)
    y = f(x)
    np.testing.assert_array_equal(y[:256], np.full((256,), 6, dtype=np.int32))
    np.testing.assert_array_equal(y[256:], np.full((256,), 10, dtype=np.int32))

  @parameterized.parameters([0, True])
  @jtu.thread_unsafe_test()
  def test_fori_loop_unroll_full(self, unroll):
    @functools.partial(
        self.pallas_call,
        out_shape=jax.ShapeDtypeStruct((1,), jnp.int32),
        debug=True,
    )
    def f(x_ref, y_ref):
      y_ref[...] = x_ref[...]
      def body(i, _):
        y_ref[...] += i
      lax.fori_loop(0, 5, body, None, unroll=unroll)

    with (
        mock.patch.object(
            mosaic_lowering,
            'jaxpr_subcomp',
            wraps=mosaic_lowering.jaxpr_subcomp,
        ) as mock_subcomp,
        jtu.capture_stdout() as get_output,
    ):
      y = f(jnp.array([0], jnp.int32))

    self.assertEqual(y[0], 10)
    # 1 call for the kernel body + 1 call for the detached loop body (not 5).
    self.assertEqual(mock_subcomp.call_count, 2)
    self.assertNotIn('scf.for', get_output())

  @jtu.thread_unsafe_test()
  def test_fori_loop_unroll_partial_divides(self):
    @functools.partial(
        self.pallas_call,
        out_shape=jax.ShapeDtypeStruct((1,), jnp.int32),
        debug=True,
    )
    def f(x_ref, y_ref):
      y_ref[...] = x_ref[...]
      def body(i, _):
        y_ref[...] += i
      lax.fori_loop(0, 6, body, None, unroll=2)

    with jtu.capture_stdout() as get_output:
      y = f(jnp.array([0], jnp.int32))

    self.assertEqual(y[0], 15)
    self.assertIn('scf.for', get_output())

  @jtu.thread_unsafe_test()
  def test_fori_loop_unroll_partial_remainder(self):
    @functools.partial(self.pallas_call,
                         out_shape=jax.ShapeDtypeStruct((1,), jnp.int32),
                         debug=True)
    def f(x_ref, y_ref):
      y_ref[...] = x_ref[...]

      def body(i, _):
        y_ref[...] += i

      lax.fori_loop(0, 5, body, None, unroll=2)

    with jtu.capture_stdout() as get_output:
      y = f(jnp.array([0], jnp.int32))

    self.assertEqual(y[0], 10)
    self.assertIn('scf.for', get_output())

  @parameterized.parameters([1, 2, True])
  def test_scan_and_while_fori_loop_index_carry(self, unroll):
    @functools.partial(
        self.pallas_call,
        out_shape=jax.ShapeDtypeStruct((6,), jnp.int32),
        in_specs=(pl.BlockSpec(memory_space=pltpu.SMEM),),
        out_specs=pl.BlockSpec(memory_space=pltpu.SMEM),
    )
    def f(x_ref, y_ref):
      def scan_body(carry, _):
        i, acc = carry
        return (i + 1, acc + i), None

      (static_i, static_acc), _ = lax.scan(
          scan_body, (jnp.int32(5), jnp.int32(0)), None, length=4, unroll=unroll
      )
      (dyn_i, dyn_acc), _ = lax.scan(
          scan_body, (x_ref[0], jnp.int32(0)), None, length=4, unroll=unroll
      )
      while_i, _, while_acc = lax.while_loop(
          lambda s: s[0] < s[1],
          lambda s: (s[0] + 1, s[1], s[2] + s[0]),
          (x_ref[0], x_ref[1], jnp.int32(0)),
      )
      y_ref[0] = static_i
      y_ref[1] = static_acc
      y_ref[2] = dyn_i
      y_ref[3] = dyn_acc
      y_ref[4] = while_i
      y_ref[5] = while_acc

    y = f(jnp.array([7, 3], dtype=jnp.int32))
    np.testing.assert_array_equal(
        y, np.array([9, 26, 11, 34, 7, 0], dtype=np.int32)
    )
    y_active = f(jnp.array([2, 6], dtype=jnp.int32))
    np.testing.assert_array_equal(
        y_active, np.array([9, 26, 6, 14, 6, 14], dtype=np.int32)
    )

  @jtu.thread_unsafe_test()  # Patches ``sys.stdout``.
  def test_arg_name_locs(self):
    @functools.partial(
        self.pallas_call,
        out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
        debug=True,
    )
    def f(x_ref, y_ref, o_ref):
      o_ref[...] = x_ref[...] + y_ref[...]

    with jtu.capture_stdout() as get_output:
      f(jnp.ones((8, 128), jnp.float32), jnp.ones((8, 128), jnp.float32))

    for name in ['%x_ref', '%y_ref', '%o_ref']:
      self.assertIn(name, get_output())

  @parameterized.product(
      op=[
          operator.gt,
          operator.ge,
          operator.lt,
          operator.le,
          operator.eq,
          operator.ne,
      ],
      dtype=[jnp.int4, jnp.uint4],
  )
  def test_int4_cmpi_pallas_kernel(self, op, dtype):
    if not jtu.is_device_tpu_at_least(4):
      self.skipTest('i4 is not supported on TPU generations < 4')

    def kernel(x_ref, y_ref, o_ref):
      # this is to avoid needing `.astype(o_ref.dtype)` for this test
      o_ref[...] = jnp.where(
          op(x_ref[...], y_ref[...]),
          jnp.array(1, dtype=o_ref.dtype),
          jnp.array(0, dtype=o_ref.dtype),
      )

    shape = (128, 2048)
    iinfo = jnp.iinfo(dtype)
    np_dtype = np.int8 if iinfo.min < 0 else np.uint8
    x_np = np.random.randint(
        int(iinfo.min), int(iinfo.max) + 1, size=shape
    ).astype(np_dtype)
    y_np = np.random.randint(
        int(iinfo.min), int(iinfo.max) + 1, size=shape
    ).astype(np_dtype)
    expected = op(x_np, y_np).astype(np_dtype)
    x = jnp.asarray(x_np, dtype=dtype)
    y = jnp.asarray(y_np, dtype=dtype)

    res = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct(shape, dtype),
    )(x, y)
    np.testing.assert_array_equal(res, expected)

  @parameterized.product(
      cmp_op=[
          operator.gt,
          operator.ge,
          operator.lt,
          operator.le,
          operator.eq,
          operator.ne,
      ],
      dtype=[jnp.int4, jnp.uint4, jnp.int8, jnp.uint8, jnp.int16, jnp.uint16],
  )
  def test_int4_mask_ops_pallas_kernel(self, cmp_op, dtype):
    if not jtu.is_device_tpu_at_least(4):
      self.skipTest('i4 is not supported on TPU generations < 4')

    iinfo = jnp.iinfo(dtype)
    cmp_val = 1 if iinfo.min < 0 else 4

    def kernel(x_ref, y_ref, z_ref, o_log_ref, o_un_ref, o_sel_ref):
      m1 = cmp_op(x_ref[...], cmp_val)
      m2 = cmp_op(y_ref[...], cmp_val)
      o_log_ref[...] = (m1 & m2).astype(dtype)
      o_un_ref[...] = (~m1).astype(dtype)
      o_sel_ref[...] = jnp.where(m1, y_ref[...], z_ref[...])

    shape = (128, 2048)
    np_dtype = np.int8 if iinfo.min < 0 else np.uint8
    x_np = np.random.randint(
        int(iinfo.min), int(iinfo.max) + 1, size=shape
    ).astype(np_dtype)
    y_np = np.random.randint(
        int(iinfo.min), int(iinfo.max) + 1, size=shape
    ).astype(np_dtype)
    z_np = np.random.randint(
        int(iinfo.min), int(iinfo.max) + 1, size=shape
    ).astype(np_dtype)
    x = jnp.asarray(x_np, dtype=dtype)
    y = jnp.asarray(y_np, dtype=dtype)
    z = jnp.asarray(z_np, dtype=dtype)

    m1_np, m2_np = cmp_op(x_np, cmp_val), cmp_op(y_np, cmp_val)
    exp_log = (m1_np & m2_np).astype(np_dtype)
    exp_un = (~m1_np).astype(np_dtype)
    exp_sel = np.where(m1_np, y_np, z_np).astype(np_dtype)

    out_struct = jax.ShapeDtypeStruct(shape, dtype)
    res_log, res_un, res_sel = pl.pallas_call(
        kernel, out_shape=(out_struct, out_struct, out_struct)
    )(x, y, z)

    np.testing.assert_array_equal(res_log, exp_log)
    np.testing.assert_array_equal(res_un, exp_un)
    np.testing.assert_array_equal(res_sel, exp_sel)

  @parameterized.parameters(jnp.float32, jnp.bfloat16, jnp.int32)
  def test_load_vmem_before_aliasing_store(self, dtype):
    rows, lanes = 32, 256

    def kernel(i_ref, a_ref, b_ref, v_ref, o_ref, t):
      @pl.when(i_ref[1] == 0)  # always true at run time
      def _():
        for n in range(4):
          t[n] = a_ref[...]

      k = i_ref[0]
      x = t[1]
      t[k] = b_ref[...]
      keep = jnp.broadcast_to(v_ref[0:1, 0:1], x.shape) > 0.0
      o_ref[...] = jnp.where(keep, x, jnp.zeros_like(x))

    fn = self.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((rows, lanes), dtype),
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.SMEM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
        ],
        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
        scratch_shapes=[pltpu.VMEM((4, rows, lanes), dtype)],
    )

    rng = np.random.default_rng(0)
    a = jnp.asarray(rng.integers(1, 50, (rows, lanes)), dtype)
    b = jnp.asarray(rng.integers(50, 100, (rows, lanes)), dtype)
    v = np.ones((8, 128), np.float32)

    for k in (2, 1):
      out = jax.jit(fn)(np.array([k, 0], np.int32), a, b, v)
      np.testing.assert_array_equal(out, a)

  @parameterized.parameters(pltpu.VMEM, pltpu.HBM)
  def test_has_memory_space_and_cast(self, input_memory_space):
    if input_memory_space is pltpu.VMEM and not jtu.is_device_tpu_at_least(5):
      self.skipTest('Requires TPU V5+ for VMEM')

    expected_offset = {pltpu.VMEM: 1.0, pltpu.HBM: 2.0}

    def kernel(x_ref, y_ref):
      def on_vmem():
        x_vmem = x_ref.memory_space_cast(pltpu.VMEM)
        self.assertEqual(x_vmem.memory_space, pltpu.VMEM)
        y_ref[...] = x_vmem[...] + 1.0

      def on_other():
        x_hbm = x_ref.memory_space_cast(pltpu.HBM)
        self.assertEqual(x_hbm.memory_space, pltpu.HBM)
        pltpu.sync_copy(x_hbm, y_ref)
        y_ref[...] += 2.0

      lax.cond(pltpu.has_memory_space(x_ref, pltpu.VMEM), on_vmem, on_other)

    @jax.jit
    def f(x):
      x = pltpu.with_memory_space_constraint(x, memory_space=input_memory_space)
      return self.pallas_call(
          kernel, out_shape=x, in_specs=[pl.BlockSpec(memory_space=pl.ANY)]
      )(x)

    x = jnp.ones((8, 128), dtype=jnp.float32)
    np.testing.assert_array_equal(f(x), x + expected_offset[input_memory_space])

  def test_memory_space_cast_errors(self):
    @functools.partial(
        self.pallas_call,
        out_shape=(),
        in_specs=[pl.BlockSpec(memory_space=pl.ANY)],
    )
    def kernel(x_ref):
      x_ref.memory_space_cast(pltpu.VMEM).memory_space_cast(pltpu.VMEM)

    with self.assertRaisesRegex(
        ValueError, 'Multiple memory_space_casts are not allowed'
    ):
      kernel(jnp.ones((8, 128), dtype=jnp.float32))

  @parameterized.parameters(
      (
          pltpu.VMEM,
          lambda r: r,
          pltpu.VMEM,
          'Ref must have pl.ANY memory space',
      ),
      (
          pl.ANY,
          lambda r: r.memory_space_cast(pltpu.VMEM),
          pltpu.VMEM,
          'Ref must have pl.ANY memory space',
      ),
      (
          pl.ANY,
          lambda r: r,
          pl.ANY,
          r'has_memory_space.*pl\.ANY.* is not supported',
      ),
  )
  def test_has_memory_space_errors(
      self, in_memory_space, transform, target_memory_space, error_regex
  ):
    @functools.partial(
        self.pallas_call,
        out_shape=(),
        in_specs=[pl.BlockSpec(memory_space=in_memory_space)],
    )
    def kernel(x_ref):
      pltpu.has_memory_space(transform(x_ref), target_memory_space)

    with self.assertRaisesRegex(ValueError, error_regex):
      kernel(jnp.ones((8, 128), dtype=jnp.float32))

  def test_axis_index_grid_names_cache_isolation(self):
    def named_kernel(x_ref, y_ref):
      y_ref[...] = x_ref[...] + lax.axis_index('x').astype(x_ref.dtype)

    spec_2d = pl.BlockSpec((8, 128), lambda i, j: (i, j))
    f_xy = self.pallas_call(
        named_kernel,
        out_shape=jax.ShapeDtypeStruct((16, 256), jnp.int32),
        in_specs=[spec_2d],
        out_specs=spec_2d,
        grid=(('x', 2), ('y', 2)),
    )
    f_yx = self.pallas_call(
        named_kernel,
        out_shape=jax.ShapeDtypeStruct((16, 256), jnp.int32),
        in_specs=[spec_2d],
        out_specs=spec_2d,
        grid=(('y', 2), ('x', 2)),
    )

    x = jnp.zeros((16, 256), dtype=jnp.int32)
    out_xy, out_yx = jax.jit(lambda x: (f_xy(x), f_yx(x)))(x)
    expected_xy = np.broadcast_to(
        np.repeat(np.array([[0], [1]], dtype=np.int32), 8, axis=0),
        (16, 256),
    )
    expected_yx = np.broadcast_to(
        np.repeat(np.array([[0, 1]], dtype=np.int32), 128, axis=1),
        (16, 256),
    )
    np.testing.assert_array_equal(out_xy, expected_xy)
    np.testing.assert_array_equal(out_yx, expected_yx)

  def test_cached_jit_helper_with_grid_indices(self):
    @jax.jit
    def add_grid_indices(x):
      return x + pl.program_id(1), 10 * lax.axis_index('x')

    def kernel(x_ref, y_ref):
      a, b = add_grid_indices(x_ref[...])
      c, d = add_grid_indices(a + b)
      y_ref[...] = c + d

    spec = pl.BlockSpec((8, 128), lambda i, j: (i, j))
    x = jnp.arange(16 * 256, dtype=jnp.int32).reshape(16, 256)
    with _count_pjit_lowerings() as count:
      out = self.pallas_call(
          kernel,
          out_shape=jax.ShapeDtypeStruct((16, 256), jnp.int32),
          in_specs=[spec],
          out_specs=spec,
          grid=(('x', 2), ('y', 2)),
      )(x)
    self.assertEqual(count(), 1)
    i_idx = np.arange(16, dtype=np.int32)[:, None] // 8
    j_idx = np.arange(256, dtype=np.int32)[None, :] // 128
    np.testing.assert_array_equal(out, x + 2 * (j_idx + 10 * i_idx))


class PallasPadRefTest(ptu.PallasTPUTest):

  def test_pad_ref_block_arg(self):
    def kernel(x_ref, out_ref):
      padded_x = pl.pad_ref(x_ref, (8, 128))
      padded_out = pl.pad_ref(out_ref, (8, 128))
      padded_out[...] = padded_x[...] + 1

    x = jnp.arange(5 * 100, dtype=jnp.float32).reshape((5, 100))
    out = self.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
    )(x)
    np.testing.assert_array_equal(out, x + 1)

  def test_pad_ref_slice(self):
    def kernel(x_ref, out_ref):
      padded_x = pl.pad_ref(x_ref.at[pl.ds(1, 1)], (1, 16, 128))
      padded_out = pl.pad_ref(out_ref.at[pl.ds(1, 1)], (1, 16, 128))
      padded_out[...] = padded_x[...] + 1

    x = jnp.arange(2 * 10 * 128, dtype=jnp.float32).reshape((2, 10, 128))
    out = self.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
    )(x)
    np.testing.assert_array_equal(out[1], x[1] + 1)

  def test_pad_ref_reshape(self):
    def kernel(x_ref, out_ref):
      padded_x = pl.pad_ref(x_ref.reshape((4, 10, 128)), (4, 16, 128))
      padded_out = pl.pad_ref(out_ref.reshape((4, 10, 128)), (4, 16, 128))
      padded_out[...] = padded_x[...] + 1

    x = jnp.arange(2 * 2 * 10 * 128, dtype=jnp.float32).reshape((2, 2, 10, 128))
    out = self.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
    )(x)
    np.testing.assert_array_equal(out, x + 1)

  def test_pad_ref_bitcast(self):
    def kernel(x_ref, out_ref):
      padded_x = pl.pad_ref(x_ref.bitcast(jnp.bfloat16), (16, 128))
      padded_out = pl.pad_ref(out_ref.bitcast(jnp.bfloat16), (16, 128))
      padded_out[...] = padded_x[...] + jnp.bfloat16(1)

    x = jnp.zeros((5, 128), dtype=jnp.int32)
    out = self.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
    )(x)
    expected = jax.lax.bitcast_convert_type(
        jnp.ones((5, 128, 2), dtype=jnp.bfloat16), jnp.int32
    )
    np.testing.assert_array_equal(out, expected)

  def test_pad_ref_squeeze(self):
    def kernel(x_ref, out_ref):
      padded_x = pl.pad_ref(x_ref.at[1], (16, 128))
      padded_out = pl.pad_ref(out_ref.at[1], (16, 128))
      padded_out[...] = padded_x[...] + 1

    x = jnp.arange(2 * 10 * 128, dtype=jnp.float32).reshape((2, 10, 128))
    out = self.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
    )(x)
    np.testing.assert_array_equal(out[1], x[1] + 1)


@jtu.with_config(jax_pallas_poison_buffers=True)
class PallasCallPoisonTest(ptu.PallasTPUTest):

  def test_poison_buffers(self):
    if self.INTERPRET:
      self.skipTest('Only works on Mosaic TPU.')

    def kernel(out_f32_ref, out_i32_ref, out_i8_ref, out_bool_ref):
      scratch_f32 = jax.empty_ref(
          jax.ShapeDtypeStruct((8, 128), jnp.float32), memory_space=pltpu.VMEM
      )
      scratch_i32 = jax.empty_ref(
          jax.ShapeDtypeStruct((8, 128), jnp.int32), memory_space=pltpu.VMEM
      )
      scratch_i8 = jax.empty_ref(
          jax.ShapeDtypeStruct((8, 128), jnp.int8), memory_space=pltpu.VMEM
      )
      scratch_bool = jax.empty_ref(
          jax.ShapeDtypeStruct((8, 128), jnp.bool_), memory_space=pltpu.VMEM
      )

      out_f32_ref[...] = scratch_f32[...]
      out_i32_ref[...] = scratch_i32[...]
      out_i8_ref[...] = scratch_i8[...]
      out_bool_ref[...] = scratch_bool[...]

    y_f32, y_i32, y_i8, y_bool = self.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((8, 128), jnp.float32),
            jax.ShapeDtypeStruct((8, 128), jnp.int32),
            jax.ShapeDtypeStruct((8, 128), jnp.int8),
            jax.ShapeDtypeStruct((8, 128), jnp.bool_),
        ),
        out_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)] * 4,
    )()

    self.assertTrue(np.all(np.isnan(y_f32)))
    self.assertTrue(np.all(y_i32 == -(1 << 31)))
    self.assertTrue(np.all(y_i8 == -128))
    self.assertTrue(np.all(y_bool == True))

  def test_poison_buffers_smem(self):
    out_shape = (
        jax.ShapeDtypeStruct((), jnp.float32),
        jax.ShapeDtypeStruct((2, 3), jnp.float32),
        jax.ShapeDtypeStruct((2,), jnp.int32),
        jax.ShapeDtypeStruct((2,), jnp.int8),
        jax.ShapeDtypeStruct((2,), jnp.bool_),
    )

    def kernel(*out_refs):
      for s, out_ref in zip(out_shape, out_refs):
        ref = jax.empty_ref(s, memory_space=pltpu.SMEM)
        for idx in np.ndindex(s.shape):
          out_ref[idx] = ref[idx]

    y_scalar, y_f32, y_i32, y_i8, y_bool = self.pallas_call(
        kernel,
        out_shape=out_shape,
        out_specs=[pl.BlockSpec(memory_space=pltpu.SMEM)] * len(out_shape),
    )()

    self.assertTrue(np.isnan(y_scalar))
    self.assertTrue(np.all(np.isnan(y_f32)))
    self.assertTrue(np.all(y_i32 == -(1 << 31)))
    self.assertTrue(np.all(y_i8 == -128))
    self.assertTrue(np.all(y_bool))

  @parameterized.parameters([
      pl.Buffered(1),
      pl.Buffered(2),
  ])
  def test_vmem_oom_error_message_basics(self, pmode: pl.Buffered):

    if jtu.is_device_tpu(version=5, variant='e') or jtu.is_device_tpu(
        version=6, variant='e'
    ):
      block_shape = (4096 // pmode.buffer_count, 8192)
    elif jtu.is_device_tpu(version=7, variant='x'):
      block_shape = (2048 // pmode.buffer_count, 8192)
    elif jtu.is_device_tpu(version=5, variant='p'):
      block_shape = (1024, 8192)
    else:
      self.skipTest('Unsupported TPU variant')
    grid = (2, 2)
    shape = (grid[0] * block_shape[0], grid[1] * block_shape[1])

    def kernel(x_ref, o_ref):
      o_ref[...] = x_ref[...]

    x = jnp.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    out_shape = jax.ShapeDtypeStruct(shape, x.dtype)

    def index_map(i, j):
      return (i * block_shape[0], j * block_shape[1])

    spec = pl.BlockSpec(
        block_shape=block_shape, index_map=index_map, pipeline_mode=pmode
    )

    with self.assertRaises(jax.errors.JaxRuntimeError) as cm:
      self.pallas_call(
          kernel,
          out_shape=out_shape,
          grid=grid,
          in_specs=[spec],
          out_specs=spec,
      )(x)

    error_message = str(cm.exception)
    self.assertIn(
        'input window allocation for operator input 0',
        error_message,
    )
    self.assertIn(
        'output window allocation for operator output 0',
        error_message,
    )
    self.assertIn(
        f'The window shape is f32[{block_shape[0]},{block_shape[1]}], while the'
        f' full shape is f32[{shape[0]},{shape[1]}].',
        error_message,
    )
    self.assertIn(
        'This allocation is single buffered.'
        if pmode.buffer_count == 1
        else 'This allocation has 2 buffering levels',
        error_message,
    )

  def test_vmem_oom_error_message_dynamic_grid_scalar_prefetch_and_vmem_scratch(
      self,
  ):
    if jax.device_count() > 1:
      self.skipTest('Test only works with a single device.')

    def body(s_ref, x_hbm_ref, o_hbm_ref, vmem_scratch_ref):
      del s_ref, vmem_scratch_ref
      o_hbm_ref[...] = x_hbm_ref[...]

    s = jnp.array([5.0], jnp.float32)
    if jtu.is_device_tpu(version=5, variant='e') or jtu.is_device_tpu(
        version=6, variant='e'
    ):
      x_shape = (4096, 8192)
    elif jtu.is_device_tpu(version=5, variant='p'):
      x_shape = (1024, 8192)
    else:
      x_shape = (512, 8192)
    scratch_shape = (x_shape[0] // 4, 8192)
    x = jnp.arange(x_shape[0] * x_shape[1], dtype=jnp.float32).reshape(x_shape)
    out_shape = jax.ShapeDtypeStruct(x_shape, jnp.float32)

    @jax.jit
    def run(num_grid, s, x):
      return pl.pallas_call(
          body,
          out_shape=out_shape,
          # use dynamic grid, scalar prefetch, and scratch input.
          grid_spec=pltpu.PrefetchScalarGridSpec(
              num_scalar_prefetch=1,
              grid=(num_grid,),
              in_specs=[pl.BlockSpec()],
              out_specs=pl.BlockSpec(),
              scratch_shapes=[pltpu.VMEM(scratch_shape, jnp.float32)],
          ),
      )(s, x)

    with self.assertRaises(jax.errors.JaxRuntimeError) as cm:
      run(4, s, x)

    error_message = str(cm.exception)
    self.assertIn(
        'input window allocation for operator input 1',
        error_message,
    )
    self.assertIn(
        'output window allocation for operator output 0',
        error_message,
    )

  def test_automatic_single_buffering(self,):
    if self.INTERPRET:
      self.skipTest('OOM tests need us to compile the kernels')

    def body(*_):
      pass  # We only want to compile the kernel.

    window_mib = 10
    if jtu.is_device_tpu_at_least(6):
      window_mib = 20
    x = jax.ShapeDtypeStruct((100 * 1024 * 1024,), jnp.int8)
    x_small = jax.ShapeDtypeStruct((window_mib * 1024 * 1024,), jnp.int8)
    # Should recognize that the block specs only load a single window.
    self.pallas_call(body, grid=(4,), out_shape=x_small).lower().compile()
    # Should recognize that the block specs only load a single window, as it
    # only depends on the 1-sized grid dim
    self.pallas_call(
        body, grid=(4, 1), out_shape=x,
        out_specs=pl.BlockSpec((window_mib * 1024 * 1024,), lambda i, j: (j,))
    ).lower().compile()
    self.pallas_call(
        body, grid=(1, 4), out_shape=x,
        out_specs=pl.BlockSpec((window_mib * 1024 * 1024,), lambda i, j: (i,))
    ).lower().compile()
    # Should OOM, as now we are extracting different windows
    with self.assertRaisesRegex(
        jax.errors.JaxRuntimeError, '(Ran out of memory)|(exceed memory)'
    ):
      self.pallas_call(
          body, grid=(4, 1), out_shape=x,
          out_specs=pl.BlockSpec((window_mib * 1024 * 1024,), lambda i, j: (j + i,))
      ).lower().compile()
    # Explicitly setting single-buffering should fix it, though.
    self.pallas_call(
        body, grid=(4, 1), out_shape=x,
        out_specs=pl.BlockSpec((window_mib * 1024 * 1024,),lambda i, j: (j + i,),
                               pipeline_mode=pl.Buffered(1))
    ).lower().compile()
    # Add unused scalar prefetch args to make sure we don't incorrectly consider
    # them to be unused grid indices.
    scalar = jnp.array([0], jnp.int32)
    with self.assertRaisesRegex(
        jax.errors.JaxRuntimeError, '(Ran out of memory)|(exceed memory)'
    ):
      self.pallas_call(
          body,
          out_shape=x,
          grid_spec=pltpu.PrefetchScalarGridSpec(
              num_scalar_prefetch=2,
              grid=(4, 1),
              out_specs=pl.BlockSpec(
                  (window_mib * 1024 * 1024,),
                  lambda i, j, *_: (j + i,),
              ),
          ),
      ).lower(scalar, scalar).compile()

  def test_allow_input_fusion(self):
    shape = (3, 128, 128)

    def kernel(x_ref, y_ref):
      y_ref[...] = x_ref[...]

    def f(x, y):
      z = jax.numpy.add(x, y)
      return self.pallas_call(
          kernel,
          grid=(3,),
          in_specs=[pl.BlockSpec((1, 128, 128), lambda i: (i, 0, 0))],
          out_specs=pl.BlockSpec((1, 128, 128), lambda i: (i, 0, 0)),
          out_shape=x,
          compiler_params=pltpu.CompilerParams(allow_input_fusion=[True]),
      )(z)

    x = jnp.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    y = jnp.arange(np.prod(shape), dtype=np.float32).reshape(shape)

    out = f(x, y)
    expected = x + y
    np.testing.assert_array_equal(out, expected)
    compiled = jax.jit(f).lower(x, y).compile().as_text()
    assert re.search(r'fusion.*kind=kCustom.*fused_computation', compiled)

  def test_set_internal_scratch_size(self):
    shape = (128, 128)

    def kernel(x_ref, y_ref):
      y_ref[...] = x_ref[...]

    x = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    requested_bytes = 128 * 4
    with self.assertRaisesRegex(
        Exception,
        f'Requested internal scratch size {requested_bytes} needs to be at'
        ' least',
    ):
      self.pallas_call(
          kernel,
          out_shape=jax.ShapeDtypeStruct(shape, jnp.float32),
          compiler_params=pltpu.CompilerParams(
              internal_scratch_in_bytes=requested_bytes,
          ),
      )(x)

  @parameterized.product(
    dtype=[jnp.bfloat16, jnp.float32],
    reps=[(2,), (1, 2), (2, 1), (2, 2)],
  )
  def test_tile(self, dtype, reps):
    def test_kernel(x_ref, o_ref):
      x = x_ref[...]
      o_ref[...] = jnp.tile(x, reps)

    x = jnp.arange(2048, dtype=dtype).reshape((8, 256))
    @jax.jit
    def test(x: jax.Array) -> jax.Array:
      out_shape = jnp.tile(x, reps).shape
      return pl.pallas_call(
          test_kernel,
          out_shape=jax.ShapeDtypeStruct(out_shape, x.dtype),
      )(x)

    y = test(x)
    np.testing.assert_array_equal(y, jnp.tile(x, reps))

  def test_mixed_precision_dot(self):
    if not jtu.is_device_tpu_at_least(5):
      self.skipTest('float8_e4m3b11fnuz not supported on TPU generations <= 4')
    if jtu.is_device_tpu(7, 'x'):
      self.skipTest('float8_e4m3b11fnuz not supported on TPU v7x')

    def kernel(x_ref, w_ref, o_ref):
      o_ref[:] = jax.lax.dot_general(
          x_ref[:],
          w_ref[:],
          dimension_numbers=(((1,), (0,)), ((), ())),
          preferred_element_type=jnp.float32,
      )

    x = jnp.ones((64, 128), dtype=jnp.bfloat16)
    w = jnp.full((128, 128), jnp.nan, jnp.float8_e4m3b11fnuz)

    run = pl.pallas_call(kernel, jax.ShapeDtypeStruct((64, 128), jnp.float32))
    run = jax.named_call(run, name='run')
    run = jax.jit(run)

    expected = jax.lax.dot_general(
        x,
        w,
        dimension_numbers=(((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    )
    jax_nans = jnp.isnan(expected).sum()
    mosaic_nans = jnp.isnan(run(x, w)).sum()
    self.assertEqual(jax_nans, mosaic_nans)

  @parameterized.product(
      in_dtype=[
          jnp.int8,
          jnp.int16,
          jnp.int32,
          jnp.float8_e5m2,
          jnp.float8_e4m3fn,
          jnp.float8_e4m3b11fnuz,
          jnp.bfloat16,
          jnp.float32,
      ],
      out_dtype=[
          jnp.int8,
          jnp.int16,
          jnp.int32,
          jnp.float32,
      ],
  )
  def test_scalar_casting(self, in_dtype, out_dtype):
    def kernel(x_ref, o_ref):
      o_ref[0] = x_ref[0].astype(out_dtype)

    x = jnp.asarray([7], dtype=in_dtype)
    if jnp.issubdtype(in_dtype, jnp.signedinteger):
      x *= -1

    y = pl.pallas_call(
        kernel,
        in_specs=[pl.BlockSpec(memory_space=pltpu.SMEM)],
        out_specs=pl.BlockSpec(memory_space=pltpu.SMEM),
        out_shape=jax.ShapeDtypeStruct(x.shape, out_dtype),
    )(x)
    self.assertEqual(y, x.astype(out_dtype))

  @parameterized.product(in_dtype=[jnp.int4, jnp.int8, jnp.int16, jnp.int32])
  def test_scalar_load_upcast(self, in_dtype):
    if in_dtype == jnp.int4 and not jtu.is_device_tpu_at_least(4):
      self.skipTest('Triggers an XLA bug')  # TODO(b/413602952)
    def kernel(x_ref, o_ref):
      o_ref[0, 0] = x_ref[0, 0].astype(o_ref.dtype)
    x = jnp.asarray([[-1]], dtype=in_dtype)
    y = pl.pallas_call(
        kernel,
        in_specs=[pl.BlockSpec(memory_space=pltpu.SMEM)],
        out_specs=pl.BlockSpec(memory_space=pltpu.SMEM),
        out_shape=jax.ShapeDtypeStruct((1, 1), jnp.int32),
    )(x)
    self.assertEqual(y, x.astype(jnp.int32))

  @parameterized.product(in_dtype=[jnp.int4, jnp.int8, jnp.int16, jnp.int32])
  def test_scalar_indirect_load(self, in_dtype):
    def kernel(x_ref, o_ref):
      o_ref[0, 0] = x_ref[0, x_ref[0, 0].astype(jnp.int32)].astype(o_ref.dtype)
    if in_dtype == jnp.int4 and not jtu.is_device_tpu_at_least(4):
      self.skipTest('Triggers an XLA bug')  # TODO(b/413602952)
    x = jnp.asarray([[3, 0, 0, 1]], dtype=in_dtype)
    y = pl.pallas_call(
        kernel,
        in_specs=[pl.BlockSpec(memory_space=pltpu.SMEM)],
        out_specs=pl.BlockSpec(memory_space=pltpu.SMEM),
        out_shape=jax.ShapeDtypeStruct((1, 1), jnp.int32),
    )(x)
    self.assertEqual(y, x[0, x[0, 0]].astype(jnp.int32)[None, None])

  def test_masked_store(self):
    shape = (16, 256)
    mask_shape = (10, 130)
    mask_start = (4, 5)
    dtype = jnp.float32
    def body(scalar_ref, x_ref, o_ref):
      o_ref[...] = jnp.full(shape, -1, dtype=dtype)
      b0, b1 = scalar_ref[0], scalar_ref[1]
      e0, e1 = b0 + mask_shape[0], b1 + mask_shape[1]
      iota0 = lax.broadcasted_iota(jnp.int32, shape, 0)
      iota1 = lax.broadcasted_iota(jnp.int32, shape, 1)
      mask0 = jnp.logical_and(b0 <= iota0, iota0 < e0)
      mask1 = jnp.logical_and(b1 <= iota1, iota1 < e1)
      pltpu.store(o_ref, x_ref[...], mask=jnp.logical_and(mask0, mask1))

    s = jnp.array(mask_start, jnp.int32)
    x = jnp.arange(np.prod(shape), dtype=dtype).reshape(shape)
    out = pl.pallas_call(
        body,
        out_shape=jax.ShapeDtypeStruct(shape, dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=1,
        ),
    )(s, x)
    slices = tuple(slice(b, b + l) for b, l in zip(mask_start, mask_shape))
    expected = jnp.full(shape, -1, dtype=dtype)
    expected = expected.at[slices].set(x[slices])
    np.testing.assert_array_equal(out, expected)

  def test_custom_vjp(self):

    @jax.custom_vjp
    def f(x):
      return jnp.tanh(x)
    def f_fwd(x):
      return jnp.tanh(x) * 2, ()
    def f_bwd(_, g):
      return (g * 2,)

    f.defvjp(f_fwd, f_bwd)

    def kernel(x_ref, dy_ref, y_ref, y_p_ref, dx_ref):
      x = x_ref[...]
      y_ref[...] = f(x)
      y_p, f_vjp = jax.vjp(f, x)
      y_p_ref[...] = y_p
      dx_ref[...] = f_vjp(dy_ref[...])[0]

    x = jax.random.normal(jax.random.key(0), (8, 128), dtype=jnp.float32)
    dy = jax.random.normal(jax.random.key(1), (8, 128), dtype=jnp.float32)
    y, y_p, dx = pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((8, 128), jnp.float32),
            jax.ShapeDtypeStruct((8, 128), jnp.float32),
            jax.ShapeDtypeStruct((8, 128), jnp.float32),
        ),
    )(x, dy)
    np.testing.assert_array_equal(y, f(x))
    np.testing.assert_array_equal(y_p, f(x) * 2)
    np.testing.assert_array_equal(dx, dy * 2)

  def test_custom_jvp_symbolic_zeros(self):
    @jax.custom_jvp
    def f(x):
      return jnp.tanh(x)

    def f_jvp(primals, tangents):
      (x,), (dx,) = primals, tangents
      return jnp.tanh(x), dx * 2

    f.defjvp(f_jvp, symbolic_zeros=True)

    def kernel(x_ref, dx_ref, y_ref, dy_ref, c_ref):
      @jax.custom_vjp
      def g(v):
        return v + x_ref[...]

      g.defvjp(lambda v: (g(v), None), lambda _, ct: (ct,))

      y_ref[...] = f(x_ref[...])
      _, dy_ref[...] = jax.jvp(f, (x_ref[...],), (dx_ref[...],))
      c_ref[...] = g(dx_ref[...])

    x = jax.random.normal(jax.random.key(0), (8, 128), dtype=jnp.float32)
    dx = jax.random.normal(jax.random.key(1), (8, 128), dtype=jnp.float32)
    y, dy, c = pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((8, 128), jnp.float32),
            jax.ShapeDtypeStruct((8, 128), jnp.float32),
            jax.ShapeDtypeStruct((8, 128), jnp.float32),
        ),
    )(x, dx)
    np.testing.assert_array_equal(y, f(x))
    np.testing.assert_array_equal(dy, dx * 2)
    np.testing.assert_array_equal(c, dx + x)

  @parameterized.parameters([
      jnp.int4,
      jnp.int8,
      jnp.int16,
      jnp.int32,
      jnp.uint4,
      jnp.uint8,
      jnp.uint16,
      jnp.uint32,
  ])
  def test_scalar_integer_addition(self, dtype):
    def kernel(x_ref, y_ref):
      y_ref[0] = x_ref[0] + x_ref[0]

    x = jnp.asarray([3], dtype=dtype)

    if dtype in [jnp.int32, jnp.uint32]:
      y = pl.pallas_call(
          kernel,
          in_specs=[pl.BlockSpec(memory_space=pltpu.SMEM)],
          out_specs=pl.BlockSpec(memory_space=pltpu.SMEM),
          out_shape=jax.ShapeDtypeStruct(x.shape, dtype),
      )(x)
      np.testing.assert_array_equal(y, x + x)
    else:
      with self.assertRaisesRegex(
          error_handling.MosaicError,
          r'Not implemented: Only i32 (addition|arith.addi) is supported',
      ):
        _ = pl.pallas_call(
            kernel,
            in_specs=[pl.BlockSpec(memory_space=pltpu.SMEM)],
            out_specs=pl.BlockSpec(memory_space=pltpu.SMEM),
            out_shape=jax.ShapeDtypeStruct(x.shape, dtype),
        )(x)

  @parameterized.parameters([
      jnp.int4,
      jnp.int8,
      jnp.int16,
      jnp.int32,
      jnp.uint4,
      jnp.uint8,
      jnp.uint16,
      jnp.uint32,
  ])
  def test_vector_integer_addition(self, dtype):
    def kernel(x_ref, y_ref):
      y_ref[...] = x_ref[...] + x_ref[...]

    x = jnp.full((128, 16), 7, dtype=dtype)

    if dtype in [jnp.int32, jnp.uint32, jnp.int16, jnp.uint16]:
      y = pl.pallas_call(
          kernel,
          in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
          out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
          out_shape=jax.ShapeDtypeStruct(x.shape, dtype),
      )(x)
      np.testing.assert_array_equal(y, x + x)
    else:
      with self.assertRaisesRegex(
          error_handling.MosaicError,
          'Not implemented: Only vector<i16> and vector<i32>'
      ):
        _ = pl.pallas_call(
            kernel,
            in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
            out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
            out_shape=jax.ShapeDtypeStruct(x.shape, dtype),
        )(x)

  @parameterized.parameters([
      jnp.int32,
      jnp.uint32,
      jnp.float32,
  ])
  def test_max_operation(self, dtype):
    def kernel(x_ref, y_ref):
      y_ref[0] = jnp.maximum(x_ref[0], x_ref[1])

    x = jnp.asarray([242, 87], dtype=dtype)

    y = pl.pallas_call(
        kernel,
        in_specs=[pl.BlockSpec(memory_space=pltpu.SMEM)],
        out_specs=pl.BlockSpec(memory_space=pltpu.SMEM),
        out_shape=jax.ShapeDtypeStruct(x.shape, dtype),
    )(x)
    np.testing.assert_array_equal(y[0], jnp.maximum(x[0], x[1]))

  @parameterized.parameters([
      jnp.int32,
      jnp.uint32,
      jnp.float32,
  ])
  def test_min_operation(self, dtype):
    def kernel(x_ref, y_ref):
      y_ref[0] = jnp.minimum(x_ref[0], x_ref[1])

    x = jnp.asarray([242, 87], dtype=dtype)

    y = pl.pallas_call(
        kernel,
        in_specs=[pl.BlockSpec(memory_space=pltpu.SMEM)],
        out_specs=pl.BlockSpec(memory_space=pltpu.SMEM),
        out_shape=jax.ShapeDtypeStruct(x.shape, dtype),
    )(x)
    np.testing.assert_array_equal(y[0], jnp.minimum(x[0], x[1]))

  @parameterized.parameters([
      jnp.int32,
      jnp.uint32,
      jnp.int16,
      jnp.uint16,
      jnp.int8,
      jnp.uint8,
      jnp.int4,
      jnp.uint4,
      jnp.float32,
      jnp.bfloat16,
  ])
  def test_bool_select_operation(self, dtype):
    def kernel(condlist, choicelist, out_ref):
      out_ref[...] = jnp.where(condlist[...], choicelist[...], 0)

    if dtype in [jnp.int4, jnp.uint4] and not jtu.is_device_tpu_at_least(4):
      self.skipTest('i4 is not supported on TPU generations <= 3')

    shape = (8, 128)
    condlist = jax.random.bernoulli(jax.random.key(0), 0.5, shape)
    choicelist = jnp.arange(shape[0]*shape[1], dtype=dtype).reshape(shape)

    z = self.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((shape[0],shape[1]), dtype=dtype),
    )(condlist, choicelist)
    np.testing.assert_array_equal(z, jnp.where(condlist, choicelist, 0))

  @parameterized.parameters([
      ((128, 128),),
      ((3, 4, 256),),
      ((8, 5, 8, 10),),
  ])
  def test_bool_transpose_last_two_dims(self, input_shape):

    rank = len(input_shape)
    transpose_axes = tuple(range(rank - 2)) + (rank - 1, rank - 2)
    output_shape = input_shape[:-2] + (input_shape[-1], input_shape[-2])

    def transpose_kernel(x_ref, y_ref):
      x = x_ref[...]
      y = jnp.transpose(x, transpose_axes)
      y_ref[...] = y

    x = jax.random.bernoulli(key=jax.random.key(42), p=0.5, shape=input_shape)
    pallas_output = self.pallas_call(
        transpose_kernel,
        out_shape=jax.ShapeDtypeStruct(output_shape, jnp.bool_),
    )(x)
    expected_output = jnp.transpose(x, transpose_axes)
    np.testing.assert_array_equal(pallas_output, expected_output)

  def test_shard_map_check_vma(self):
    shape = (128, 128)

    def kernel(x_ref, y_ref):
      x = x_ref[...]
      # Check that vma is removed before entering the kernel.
      assert x.mat.varying == frozenset()
      y_ref[...] = x_ref[...]

    num_devices = jax.local_device_count()
    devices = mesh_utils.create_device_mesh((num_devices,))
    mesh = jax.make_mesh(
        axis_sizes=[num_devices], axis_names=['x'], devices=devices
    )
    with jax.set_mesh(mesh):
      x = jnp.zeros(shape, dtype=np.float32, out_sharding=P('x'))

      @jax.jit
      @shard_map.shard_map(mesh=mesh, out_specs=P('x'))
      def inner(x):
        return self.pallas_call(
            kernel,
            out_shape=jax.typeof(x),
            in_specs=(pl.BlockSpec(),),
            out_specs=pl.BlockSpec(),
        )(x)

      y = inner(x)
      assert jax.typeof(y) == jax.typeof(x)
      np.testing.assert_array_equal(x, y)


class PallasScalarIOpsTest(ptu.PallasTPUTest):

  @staticmethod
  def parameterized_integer_types(func):
    _DEFAULT_INT_TYPES = [
        jnp.int4,
        jnp.int8,
        jnp.int16,
        jnp.int32,
        jnp.uint4,
        jnp.uint8,
        jnp.uint16,
        jnp.uint32,
    ]

    @parameterized.parameters(_DEFAULT_INT_TYPES)
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
      return func(*args, **kwargs)

    return wrapper

  def _integer_ops_canonicalization_helper(self, kernel, result, dtype):
    """For integer scalar ops, only i1 and i32 are supported."""
    x = jnp.arange(3, dtype=dtype)

    if dtype in [jnp.int32, jnp.uint32]:
      y = pl.pallas_call(
          kernel,
          in_specs=[pl.BlockSpec(memory_space=pltpu.SMEM)],
          out_specs=pl.BlockSpec(memory_space=pltpu.SMEM),
          out_shape=jax.ShapeDtypeStruct((1,), dtype),
      )(x)
      np.testing.assert_array_equal(y, jnp.asarray([result], dtype=dtype))
    else:
      with self.assertRaisesRegex(
          error_handling.MosaicError,
          r'Not implemented: (Only i1 and i32 scalars are supported'
          r'|Only i32 arith\..* is supported'
          r'|Unsupported type( .*)? for arith\..*)',
      ):
        _ = pl.pallas_call(
            kernel,
            in_specs=[pl.BlockSpec(memory_space=pltpu.SMEM)],
            out_specs=pl.BlockSpec(memory_space=pltpu.SMEM),
            out_shape=jax.ShapeDtypeStruct(x.shape, dtype),
        )(x)

  @parameterized_integer_types
  def test_andi_op_canonicalization(self, dtype):
    def kernel(x_ref, y_ref):
      y_ref[0] = x_ref[1] & x_ref[2]

    self._integer_ops_canonicalization_helper(kernel, 1 & 2, dtype)

  @parameterized_integer_types
  def test_divi_op_canonicalization(self, dtype):
    # both divsi and divui
    def kernel(x_ref, y_ref):
      y_ref[0] = x_ref[1] // x_ref[2]

    self._integer_ops_canonicalization_helper(kernel, 0, dtype)

  @parameterized_integer_types
  def test_max_op_canonicalization(self, dtype):
    def kernel(x_ref, y_ref):
      y_ref[0] = jnp.maximum(x_ref[1], x_ref[2])

    self._integer_ops_canonicalization_helper(kernel, max(1, 2), dtype)

  @parameterized_integer_types
  def test_min_op_canonicalization(self, dtype):
    def kernel(x_ref, y_ref):
      y_ref[0] = jnp.minimum(x_ref[1], x_ref[2])

    self._integer_ops_canonicalization_helper(kernel, min(1, 2), dtype)

  @parameterized_integer_types
  def test_muli_op_canonicalization(self, dtype):
    def kernel(x_ref, y_ref):
      y_ref[0] = x_ref[1] * x_ref[2]

    self._integer_ops_canonicalization_helper(kernel, 1 * 2, dtype)

  @parameterized_integer_types
  def test_ori_op_canonicalization(self, dtype):
    def kernel(x_ref, y_ref):
      y_ref[0] = x_ref[1] | x_ref[2]

    self._integer_ops_canonicalization_helper(kernel, 1 | 2, dtype)

  @parameterized_integer_types
  def test_shli_op_canonicalization(self, dtype):
    def kernel(x_ref, y_ref):
      y_ref[0] = x_ref[1] << x_ref[2]

    self._integer_ops_canonicalization_helper(kernel, 1 << 2, dtype)

  @parameterized_integer_types
  def test_shri_op_canonicalization(self, dtype):
    # Includes both shrsi and shrui
    def kernel(x_ref, y_ref):
      y_ref[0] = x_ref[1] >> x_ref[2]

    self._integer_ops_canonicalization_helper(kernel, 1 >> 2, dtype)

  @parameterized_integer_types
  def test_subi_op_canonicalization(self, dtype):
    def kernel(x_ref, y_ref):
      y_ref[0] = x_ref[2] - x_ref[1]

    self._integer_ops_canonicalization_helper(kernel, 2 - 1, dtype)

  @parameterized_integer_types
  def test_xori_op_canonicalization(self, dtype):
    def kernel(x_ref, y_ref):
      y_ref[0] = x_ref[1] ^ x_ref[2]

    self._integer_ops_canonicalization_helper(kernel, 1 ^ 2, dtype)


class PallasCallUnsignedIntegerTest(ptu.PallasTPUTest):

  def test_pow_unsigned_exponent(self):

    def kernel(x_ref, exp_ref, y_ref):
      y_ref[...] = lax.pow_p.bind(x_ref[...], exp_ref[...])

    x = jnp.full((8, 128), 2.0, dtype=jnp.float32)
    exp = jnp.full((8, 128), np.uint32(0xFFFFFFFF), dtype=jnp.uint32)
    y = self.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct(x.shape, jnp.float32),
    )(x, exp)
    np.testing.assert_array_equal(y, jnp.inf)


class PallasUXTest(ptu.PallasTPUTest):

  def test_mlir_location(self):
    # Make sure that MLIR locations are correctly propagated to primitives.
    args = (jax.ShapeDtypeStruct((8, 128), jnp.float32),)
    f = example_kernel.double
    as_tpu_kernel = mosaic.as_tpu_kernel
    def capture_as_tpu_kernel(module, *args, **kwargs):
      asm = module.operation.get_asm(enable_debug_info=True)
      self.assertIn('example_kernel.py":25', asm)
      return as_tpu_kernel(module, *args, **kwargs)
    mosaic.as_tpu_kernel = capture_as_tpu_kernel
    try:
      jax.jit(f).lower(*args)
    finally:
      mosaic.as_tpu_kernel = as_tpu_kernel


class PallasMegacoreTest(ptu.PallasTPUTest):

  def test_megacore_splitting(self):
    # We want to make sure a 3-sized dimension is split across megacore
    # correctly, and if we combine the (3, 3) dimensions together it is still
    # correct.

    def matmul_kernel(x_ref, y_ref, z_ref):
      @pl.when(pl.program_id(2) == 0)
      def _():
        z_ref[...] = jnp.zeros_like(z_ref)
      z_ref[...] += x_ref[...] @ y_ref[...]

    k1, k2 = jax.random.split(jax.random.key(0))
    x = jax.random.uniform(k1, (3, 3, 512, 512))
    y = jax.random.uniform(k2, (3, 3, 512, 512))

    z = jax.vmap(
        jax.vmap(
            pl.pallas_call(
                matmul_kernel,
                out_shape=jax.ShapeDtypeStruct((512, 512), jnp.float32),
                grid=(4, 4, 4),
                in_specs=[
                    pl.BlockSpec((128, 128), lambda i, j, k: (i, k)),
                    pl.BlockSpec((128, 128), lambda i, j, k: (k, j)),
                ],
                out_specs=pl.BlockSpec((128, 128), lambda i, j, k: (i, j)),
            )
        )
    )(x, y)
    np.testing.assert_allclose(
        z, jax.vmap(jax.vmap(jnp.dot))(x, y), rtol=1e-6
    )


class PallasCallVmapTest(ptu.PallasTPUTest):

  def test_scratch_input_vmap(self):
    """Test that vmapp-ing a kernel with scratch inputs works correctly."""

    # Scratch inputs are only available for PallasTPU. This is why this test
    # does not live with the other vmap tests in:
    # jax/tests/pallas/pallas_test.py
    def add_one_with_scratch(x_ref, o_ref, scratch_ref):
      scratch_ref[...] = jnp.ones_like(scratch_ref[...])
      o_ref[...] = x_ref[...] + scratch_ref[...]

    tile_size = 128
    tile_shape = (tile_size, tile_size)
    array_shape = (2 * tile_size, 2 * tile_size)
    vmapped_add_one_with_scratch = jax.vmap(
        pl.pallas_call(
            add_one_with_scratch,
            out_shape=jax.ShapeDtypeStruct(array_shape, jnp.int32),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=0,
                in_specs=[pl.BlockSpec(tile_shape, lambda i, j: (i, j))],
                out_specs=pl.BlockSpec(tile_shape, lambda i, j: (i, j)),
                scratch_shapes=[pltpu.VMEM(tile_shape, dtype=jnp.int32)],
                grid=(2, 2),
            ),
        )
    )

    x = jnp.broadcast_to(jnp.arange(array_shape[0]), (10, *array_shape))

    out = vmapped_add_one_with_scratch(x)
    out_ref = x + 1

    np.testing.assert_array_equal(out, out_ref, strict=True)


class PallasCallDynamicDMATest(ptu.PallasTPUTest):

  def setUp(self):
    super().setUp()
    if not jtu.is_device_tpu_at_least(4):
      self.skipTest('DMAs not supported on TPU generations <= 3')

  def test_simple_tile_aligned_dynamic_size_dma(self):

    def kernel(size_smem_ref, x_hbm_ref, _, o_hbm_ref, sem):
      size = size_smem_ref[0]
      pltpu.async_copy(
          x_hbm_ref.at[pl.ds(0, size)],
          o_hbm_ref.at[pl.ds(0, size)], sem).wait()

    x = jnp.tile(jnp.arange(8, dtype=jnp.int32)[:, None, None], [1, 8, 128])
    o = jnp.zeros((8, 8, 128), dtype=jnp.int32)
    size = jnp.array([4], dtype=jnp.int32)

    out = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=0,
          in_specs=[pl.BlockSpec(memory_space=pltpu.SMEM),
                    pl.BlockSpec(memory_space=pl.ANY),
                    pl.BlockSpec(memory_space=pl.ANY)],
          out_specs=pl.BlockSpec(memory_space=pl.ANY),
          scratch_shapes=[pltpu.SemaphoreType.DMA]
        ),
        out_shape=o,
        input_output_aliases={2: 0},
    )(size, x, o)
    expected = o.at[:4].set(x.at[:4].get())
    np.testing.assert_array_equal(out, expected)

  def test_simple_dynamic_size_dma(self):
    self.skipTest("doesn't work yet.")
    def kernel(size_smem_ref, x_hbm_ref, _, o_hbm_ref, sem):
      size = size_smem_ref[0]
      pltpu.async_copy(
          x_hbm_ref.at[pl.ds(0, size)],
          o_hbm_ref.at[pl.ds(0, size)], sem).wait()

    x = jnp.arange(8, dtype=jnp.int32)
    o = jnp.zeros(8, dtype=jnp.int32)
    size = jnp.array([4], dtype=jnp.int32)

    out = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=0,
          in_specs=[pl.BlockSpec(memory_space=pltpu.SMEM),
                    pl.BlockSpec(memory_space=pl.ANY),
                    pl.BlockSpec(memory_space=pl.ANY)],
          out_specs=pl.BlockSpec(memory_space=pl.ANY),
          scratch_shapes=[pltpu.SemaphoreType.DMA]
        ),
        out_shape=o,
        input_output_aliases={2: 0},
    )(size, x, o)
    expected = o.at[:4].set(x.at[:4].get())
    np.testing.assert_array_equal(out, expected)


class PallasCallRefTransformTest(ptu.PallasTPUTest):

  @parameterized.product(slice_first=[True, False])
  def test_dma_bitcasted_ref(self, slice_first):
    if not jtu.is_device_tpu_at_least(4):
      self.skipTest('DMAs not supported on TPU generations <= 3')

    def kernel(x_hbm_ref, y_hbm_ref):
      def body(sem):
        ref = (
            x_hbm_ref.at[:8, :, :128].bitcast(jnp.int16)
            if slice_first
            else x_hbm_ref.bitcast(jnp.int16).at[:8, :, :128]
        )
        pltpu.async_copy(ref, y_hbm_ref.at[...], sem).wait()

      pl.run_scoped(body, pltpu.SemaphoreType.DMA)

    x = jnp.arange(4 * 8 * 128, dtype=jnp.int32).reshape((16, 1, 256))
    y = self.pallas_call(
        kernel,
        in_specs=[
            pl.BlockSpec(memory_space=pl.ANY),
        ],
        out_specs=pl.BlockSpec(memory_space=pl.ANY),
        out_shape=jax.ShapeDtypeStruct((8, 2, 128), jnp.int16),
    )(x)
    expected = (
        state_utils.bitcast(x[:8, :, :128], jnp.int16)
        if slice_first
        else state_utils.bitcast(x, jnp.int16)[:8, :, :128]
    )
    np.testing.assert_array_equal(y, expected)

  @parameterized.product(
      slice_first=[True, False], use_primitive_io_op=[False, True]
  )
  def test_load_bitcasted_ref(
      self, slice_first: bool, use_primitive_io_op: bool
  ):
    def kernel(x_ref, y_ref):
      ref = (
          x_ref.at[:8, :128].bitcast(jnp.int16)
          if slice_first
          else x_ref.bitcast(jnp.int16).at[:16, :128]
      )
      if use_primitive_io_op:
        pltpu.store(y_ref, pltpu.load(ref))
      else:
        y_ref[...] = ref[...]

    x = jnp.arange(4 * 8 * 128, dtype=jnp.int32).reshape((16, 256))
    y = self.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((16, 128), jnp.int16),
    )(x)
    expected = (
        state_utils.bitcast(x[:8, :128], jnp.int16)
        if slice_first
        else state_utils.bitcast(x, jnp.int16)[:16, :128]
    )
    np.testing.assert_array_equal(y, expected)

  @parameterized.product(
      slice_first=[True, False], use_primitive_io_op=[False, True]
  )
  def test_store_bitcasted_ref(
      self, slice_first: bool, use_primitive_io_op: bool
  ):
    def kernel(x_ref, y_ref):
      ref = (
          y_ref.at[:8, :128].bitcast(jnp.bfloat16)
          if slice_first
          else y_ref.bitcast(jnp.bfloat16).at[:16, :128]
      )
      if use_primitive_io_op:
        pltpu.store(ref, pltpu.load(x_ref))
      else:
        ref[...] = x_ref[...]

    x = jnp.arange(16 * 128, dtype=jnp.bfloat16).reshape((16, 128))
    y = self.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((16, 256), jnp.int32),
    )(x)
    expected = state_utils.bitcast(x, jnp.int32)
    np.testing.assert_array_equal(y[:8, :128], expected)

  @parameterized.product(slice_first=[True, False])
  def test_dma_reshaped_ref(self, slice_first):
    if not jtu.is_device_tpu_at_least(4):
      self.skipTest('DMAs not supported on TPU generations <= 3')

    def kernel(x_hbm_ref, y_hbm_ref):
      def body(sem):
        ref = (
            x_hbm_ref.at[:8, :, :].reshape(8, 128)
            if slice_first
            else x_hbm_ref.reshape(16, 128).at[:8, :]
        )
        pltpu.async_copy(ref, y_hbm_ref.reshape(8, 128).at[...], sem).wait()

      pl.run_scoped(body, pltpu.SemaphoreType.DMA)

    x = jnp.arange(16 * 128, dtype=jnp.int32).reshape(16, 1, 128)
    y = self.pallas_call(
        kernel,
        in_specs=[
            pl.BlockSpec(memory_space=pl.ANY),
        ],
        out_specs=pl.BlockSpec(memory_space=pl.ANY),
        out_shape=jax.ShapeDtypeStruct((8, 1, 128), jnp.int32),
    )(x)
    expected = (
        x[:8, :, :128].reshape((8, 128))
        if slice_first
        else x.reshape(16, 128)[:8, :128]
    ).reshape(8, 1, 128)
    np.testing.assert_array_equal(y, expected)

  def test_load_reshaped_ref(self):
    if not jtu.is_device_tpu_at_least(4):
      self.skipTest('No expected (1, 128) tiling')

    def kernel(x_ref, y_ref):
      y_ref[...] = x_ref.reshape(5, 128)[...]

    x = jnp.arange(5 * 128, dtype=jnp.int32).reshape(5, 1, 128)
    y = self.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((5, 128), jnp.int32),
    )(x)
    expected = x.reshape(5, 128)
    np.testing.assert_array_equal(y, expected)

  def test_store_reshaped_ref(self):
    if not jtu.is_device_tpu_at_least(4):
      self.skipTest('No expected (1, 128) tiling')

    def kernel(x_ref, y_ref):
      y_ref.reshape(5, 128)[...] = x_ref[...]

    x = jnp.arange(5 * 128, dtype=jnp.int32).reshape(5, 128)
    y = self.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((5, 1, 128), jnp.int32),
    )(x)
    expected = x.reshape(5, 1, 128)
    np.testing.assert_array_equal(y, expected)

  def test_multiple_ref_transforms(self):

    def kernel(x_ref, y_ref):
      ref = (
          x_ref.at[:16, :256]  # i32(16, 256)
          .bitcast(jnp.int16)  # i16(32, 256)
          .reshape((2, 16, 256))  # i16(2, 16, 256)
          .bitcast(jnp.float16)  # bf16(2, 16, 256)
          .at[1:, :, :]  # bf16(1, 16, 256)
          .reshape((16, 256))  # bf16(16, 256)
          .at[:, :128]  # bf16(16, 128)
          .bitcast(jnp.int32)  # i32(8, 128)
      )
      y_ref[...] = ref[...]

    x = jnp.arange(32 * 256, dtype=jnp.int32).reshape((32, 256))
    y = self.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((8, 128), jnp.int32),
    )(x)
    np.testing.assert_array_equal(y, x[8:16, :128])

  def test_column_sliced_ref_unaligned_sublane_slice(self):
    x = jnp.arange(16 * 256, dtype=jnp.float32).reshape((16, 256))

    def load_kernel(x_ref, o_ref):
      o_ref[...] = x_ref.at[:, 128:256].at[4:12][...]

    got_load = self.pallas_call(
        load_kernel,
        out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
    )(x)
    np.testing.assert_array_equal(got_load, x[4:12, 128:256])

    f = -x - 1
    y = 100000 + jnp.arange(8 * 128, dtype=jnp.float32).reshape((8, 128))

    def store_kernel(f_ref, y_ref, o_ref):
      pltpu.sync_copy(f_ref, o_ref)
      o_ref.at[:, 128:256].at[4:12][...] = y_ref[...]

    got_store = self.pallas_call(
        store_kernel,
        out_shape=jax.ShapeDtypeStruct((16, 256), jnp.float32),
    )(f, y)
    expected_store = f.at[4:12, 128:256].set(y)
    np.testing.assert_array_equal(got_store, expected_store)


class PallasCallTraceTest(ptu.PallasTPUTest):

  @jtu.thread_unsafe_test()  # stdout redirection is not thread safe
  def test_trace_start_stop_match(self):
    def kernel(o_ref):
      with jax.named_scope('scope1'):
        o_ref[...] = jnp.zeros_like(o_ref[...])

    with jtu.capture_stdout() as get_output:
      _ = self.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
        debug=True,
      )()
      # TODO(b/348033431): Add an official lowering API to get the MLIR.

    debug_string = get_output()
    num_start = debug_string.count('tpu.trace_start')
    num_stop = debug_string.count('tpu.trace_stop')
    self.assertEqual(num_start, 1)
    self.assertEqual(num_stop, 1)

  @jtu.thread_unsafe_test()  # stdout redirection is not thread safe
  def test_run_scoped(self):
    def kernel(o_ref):
      def scope1():
        with jax.named_scope('scope1'):
          o_ref[...] = jnp.zeros_like(o_ref[...])
      pl.run_scoped(scope1)

      def scope2():
        with jax.named_scope('scope2'):
          o_ref[...] = o_ref[...] + 1
      pl.run_scoped(scope2)

    with jtu.capture_stdout() as get_output:
      _ = self.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
        debug=True,
      )()

    # TODO(b/348033431): Add an official lowering API to get the MLIR.
    debug_string = get_output()
    num_start = debug_string.count('tpu.trace_start')
    num_stop = debug_string.count('tpu.trace_stop')
    self.assertEqual(num_start, 2)
    self.assertEqual(num_stop, 2)

  @jtu.thread_unsafe_test()  # Patches `mosaic.lower_module_to_custom_call`.
  def test_region_bodies_keep_enclosing_scopes(self):
    def kernel(x_ref, o_ref):
      with jax.named_scope('outer'):

        @pl.when(pl.program_id(0) == 0)
        def _():
          @pl.loop(0, 2)
          def _(_):
            with jax.named_scope('inner'):
              o_ref[...] = jnp.exp(x_ref[...])

    asms = []
    lower_module_to_custom_call = mosaic.lower_module_to_custom_call

    def capture_lower_module_to_custom_call(*args, module, **kwargs):
      asms.append(module.operation.get_asm(enable_debug_info=True))
      return lower_module_to_custom_call(*args, module=module, **kwargs)

    with mock.patch.object(
        mosaic, 'lower_module_to_custom_call',
        capture_lower_module_to_custom_call,
    ):
      jax.jit(
          self.pallas_call(
              kernel,
              out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
              grid=(2,),
          )
      ).lower(jax.ShapeDtypeStruct((8, 128), jnp.float32))

    (asm,) = asms
    self.assertIn('"outer/inner/exp"', asm)
    # Enclosing scopes are not opened again inside the region bodies.
    self.assertEqual(asm.count('tpu.trace_start'), 2)


class TPUBooleanTest(ptu.PallasTPUTest):
  """Tests for loading/storing from bool memrefs on TPUs.

  We specifically test bools because they have special handling.
  Bools are stored as integers inside of memrefs, and we typecast to/from
  bools automatically on load.
  """

  INTERPRET: bool = False

  @parameterized.parameters((False,), (True,))
  def test_scalar_bool_load_store(self, value):
    def kernel(x_ref, o_ref):
      o_ref[0, 0] = jnp.logical_not(x_ref[0, 0])
    input = jnp.array([[value]])
    output_shape = jax.ShapeDtypeStruct((1, 1), jnp.bool_)
    result = self.pallas_call(
        kernel,
        in_specs=[pl.BlockSpec(memory_space=pltpu.SMEM)],
        out_specs=pl.BlockSpec(memory_space=pltpu.SMEM),
        out_shape=output_shape,
    )(input)
    np.testing.assert_array_equal(result, jnp.logical_not(input))

  @parameterized.parameters((False,), (True,))
  def test_scalar_bool_run_scoped(self, value):
    def kernel(x_ref, o_ref):
      def inner_scope(scoped_ref):
        scoped_ref[0, 0] = jnp.logical_not(x_ref[0, 0])
        o_ref[0, 0] = scoped_ref[0, 0]
      pl.run_scoped(inner_scope, pltpu.SMEM((1, 1), dtype=jnp.bool_))
    input_arr = jnp.array([[value]])
    output_shape = jax.ShapeDtypeStruct((1, 1), jnp.bool_)
    result = self.pallas_call(
        kernel,
        in_specs=[pl.BlockSpec(memory_space=pltpu.SMEM)],
        out_specs=pl.BlockSpec(memory_space=pltpu.SMEM),
        out_shape=output_shape,
    )(input_arr)
    np.testing.assert_array_equal(result, jnp.logical_not(input_arr))

  def test_vector_bool_load_store(self):
    def kernel(x_ref, o_ref):
      o_ref[...] = x_ref[...]
    input = jax.random.bernoulli(jax.random.key(0), p=0.5, shape=(8, 128))
    output_shape = jax.ShapeDtypeStruct((8, 128), jnp.bool_)
    result = self.pallas_call(
        kernel,
        in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
        out_shape=output_shape,
    )(input)
    np.testing.assert_array_equal(result, input)

  def test_vector_bool_masking_with_indexing(self):
    def kernel(mask_ref, true_ref, false_ref, o_ref):
      o_ref[0, ...] = jnp.where(
          mask_ref[0, ...], true_ref[0, ...], false_ref[0, ...])
    key = jax.random.key(0)
    k1, k2, k3 = jax.random.split(key, 3)
    values_1 = jax.random.normal(k1, (1, 256, 256), jnp.float32)
    values_2 = jax.random.normal(k2, (1, 256, 256), jnp.float32)
    mask = jax.random.bernoulli(k3, p=0.5, shape=(1, 256, 256))
    output_shape = jax.ShapeDtypeStruct((1, 256, 256), jnp.float32)
    result = self.pallas_call(
        kernel,
        in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM),
                  pl.BlockSpec(memory_space=pltpu.VMEM),
                  pl.BlockSpec(memory_space=pltpu.VMEM),
                  ],
        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
        out_shape=output_shape,
    )(mask, values_1, values_2)
    expected = jnp.where(mask, values_1, values_2)
    np.testing.assert_array_equal(result, expected)

  def test_bool_dma(self):
    if self.INTERPRET:
      self.skipTest('Test only applies to non-interpret mode.')
    x = jax.random.normal(jax.random.key(0), (8, 128))
    mask = jax.random.bernoulli(jax.random.key(0), p=0.5, shape=(8, 128))

    @partial(
        pl.kernel,
        mesh=pltpu.TensorCoreMesh(axis_name='core'),
        out_type=jax.typeof(x),
        scratch_types=[pltpu.VMEM(x.shape, x.dtype),
            pltpu.VMEM((8, 128), jnp.bool_), pltpu.SemaphoreType.DMA],
    )
    def kernel(x_ref, mask_ref, o_ref, scratch_x, scratch_mask, sem):
      pltpu.async_copy(x_ref, scratch_x, sem).wait()
      pltpu.async_copy(mask_ref, scratch_mask, sem).wait()
      scratch_x[...] = jnp.where(scratch_mask[...], scratch_x[...], 0.0)
      pltpu.async_copy(scratch_x, o_ref, sem).wait()

    result = jax.jit(kernel)(x, mask)
    np.testing.assert_array_equal(result, jnp.where(mask, x, 0.0))


class TPUBooleanInterpretTest(TPUBooleanTest):
  INTERPRET: bool = True


class PrettyPrintingTest(ptu.PallasTPUTest):

  @parameterized.parameters(
      (
          lambda i: (i, pl.ds(0, 8), pl.ds(0, 128)), 0, False,
          'dma_start(p0) c[d,:,:] -> e[...] f',
      ),
      (
          lambda i: (0, pl.ds(i, 8), pl.ds(0, 128)), 0, False,
          'dma_start(p0) c[0,d:d+8,:] -> e[...] f',
      ),
      (
          lambda i: (i, pl.ds(2, 4), pl.ds(0, 100)), 0, False,
          'dma_start(p0) c[d,2:6,:100] -> e[...] f',
      ),
      (
          lambda i: (i, pl.ds(2, 6), pl.ds(4, 100)), 1, False,
          'dma_start(p1) c[d,2:,4:104] -> e[...] f',
      ),
      (
          lambda i: (i, pl.ds(2, 6), pl.ds(4, 100)), 0, True,
          'dma_start(p0, add) c[d,2:,4:104] -> e[...] f',
      ),
  )
  def test_dma_custom_pretty_print(self, indexer, priority, add, expected):
    def body(x_hbm_ref, i):
      def inner(x_ref, sem):
        pltpu.async_copy(x_hbm_ref.at[indexer(i)], x_ref, sem,
                         priority=priority,
                         add=add).wait()

      pl.run_scoped(
          inner, pltpu.VMEM((8, 128), jnp.float32), pltpu.SemaphoreType.DMA
      )
      return []

    jaxpr, _ = trace_to_jaxpr(
        body,
        state.shaped_array_ref((2, 8, 128), jnp.int32),
        jax.core.ShapedArray((), jnp.int32),
    )
    self.assertIn(expected, jaxpr.pretty_print(use_color=False))

  @parameterized.parameters(
      (
          lambda sem, i: pl.semaphore_signal(sem, device_id={'x': i}),
          r'\{x: \w+\}',
      ),
      (
          lambda sem, i: pl.semaphore_signal(sem, device_id=(i, i + 1)),
          r'\(\w+, \w+\)',
      ),
      (
          lambda sem, i: pl.semaphore_signal(sem, device_id=i),
          r'(?m)semaphore_signal \S+ \S+ \S+$',
      ),
      (
          lambda sem, i: pl.semaphore_signal(sem, device_id={'x': (i, i + 1)}),
          r'\{x: \(\w+, \w+\)\}',
      ),
      (
          lambda sem, i: pl.semaphore_signal(sem, device_id=None),
          r'(?m)semaphore_signal \S+ \S+$',
      ),
  )
  def test_semaphore_signal_pretty_print(self, body_fn, expected_regex):
    def body(sem, i):
      body_fn(sem, i)
      return []

    jaxpr, _ = trace_to_jaxpr(
        body,
        pltpu.SemaphoreType.REGULAR.get_ref_aval(),
        jax.core.ShapedArray((), jnp.int32),
    )
    printed = jaxpr.pretty_print(use_color=False)
    self.assertIn('semaphore_signal', printed)
    self.assertRegex(printed, expected_regex)


class MiscellaneousTest(ptu.PallasTPUTest):
  """Tests for reported bugs. Only pass in interpret mode unless fixed."""

  def test_casting_bool_to_i8(self):
    def greater_than(x: jax.Array, y: jax.Array):
      def kernel(x_ref, y_ref, out_ref):
        cmp = (x_ref[...] > y_ref[...]).astype(jnp.int8)
        out_ref[:] = cmp

      in_specs = [
          pl.BlockSpec(memory_space=pltpu.VMEM),
          pl.BlockSpec(memory_space=pltpu.VMEM),
      ]
      out_specs = pl.BlockSpec(memory_space=pltpu.VMEM)

      return self.pallas_call(
          kernel,
          out_shape=jax.ShapeDtypeStruct(x.shape, jnp.int8),
          in_specs=in_specs,
          out_specs=out_specs,
      )(x, y)

    key = jax.random.key(0)
    x_key, y_key = jax.random.split(key)
    x = jax.random.normal(x_key, (128, 16), dtype=jnp.float32)
    y = jax.random.normal(y_key, (128, 16), dtype=jnp.float32)
    out = jax.jit(greater_than)(x, y)

    expected = (x > y).astype(jnp.int8)
    np.testing.assert_array_equal(out, expected)

  def test_float32_stack(self):
    x = np.arange(128, dtype=jnp.float32).reshape(1, 128)
    y = x + 128

    def kernel(x_ref, y_ref, out_ref):
      out_ref[...] = jnp.stack([x_ref[...], y_ref[...]], axis=1)

    out = self.pallas_call(
        kernel, out_shape=jax.ShapeDtypeStruct((1, 2, 128), jnp.float32)
    )(x, y)
    np.testing.assert_array_equal(out, np.stack([x, y], axis=1))

  def test_float32_stack_one_operand(self):
    x = np.arange(128, dtype=jnp.float32).reshape(1, 128)

    def kernel(x_ref, out_ref):
      out_ref[...] = jnp.stack([x_ref[...]], axis=1)

    out = self.pallas_call(
        kernel, out_shape=jax.ShapeDtypeStruct((1, 1, 128), jnp.float32)
    )(x)
    np.testing.assert_array_equal(out, np.stack([x], axis=1))

  def test_scalar_stack(self):
    x = np.array(1.0, dtype=np.float32)
    y = np.array(2.0, dtype=np.float32)

    def kernel(x_ref, y_ref, out_ref):
      out_ref[...] = jnp.stack([x_ref[...], y_ref[...]], axis=0)

    out = self.pallas_call(
        kernel,
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.SMEM),
            pl.BlockSpec(memory_space=pltpu.SMEM),
        ],
        out_shape=jax.ShapeDtypeStruct((2,), jnp.float32),
    )(x, y)
    np.testing.assert_array_equal(out, np.stack([x, y], axis=0))

  def test_float32_unstack(self):
    x = np.arange(2 * 128, dtype=jnp.float32).reshape(2, 128)

    def kernel(x_ref, out1_ref, out2_ref):
      out1, out2 = jnp.unstack(x_ref[...], axis=0)
      out1_ref[...] = out1
      out2_ref[...] = out2

    out1, out2 = self.pallas_call(
        kernel, out_shape=(jax.ShapeDtypeStruct((128,), jnp.float32),
                           jax.ShapeDtypeStruct((128,), jnp.float32))
    )(x)
    np.testing.assert_array_equal(out1, x[0])
    np.testing.assert_array_equal(out2, x[1])

  def test_scalar_unstack(self):
    x = np.array([1.0, 2.0], dtype=np.float32)

    def kernel(x_ref, out1_ref, out2_ref):
      out1, out2 = jnp.unstack(x_ref[...], axis=0)
      out1_ref[...] = out1
      out2_ref[...] = out2

    out1, out2 = self.pallas_call(
        kernel,
        out_specs=(
            pl.BlockSpec(memory_space=pltpu.SMEM),
            pl.BlockSpec(memory_space=pltpu.SMEM),
        ),
        out_shape=(jax.ShapeDtypeStruct((), jnp.float32),
                   jax.ShapeDtypeStruct((), jnp.float32)),
    )(x)
    np.testing.assert_array_equal(out1, x[0])
    np.testing.assert_array_equal(out2, x[1])

  def test_lane_to_chunk_reshape_bf16(self):
    x = np.arange(256 * 1024, dtype=jnp.bfloat16).reshape(1, 256, 1024)

    def kernel(x_ref, out_ref):
      out_ref[...] = jnp.reshape(x_ref[...], (1, 256, 8, 128))

    out = self.pallas_call(
        kernel, out_shape=jax.ShapeDtypeStruct((1, 256, 8, 128), jnp.bfloat16)
    )(x)
    np.testing.assert_array_equal(out, np.reshape(x, (1, 256, 8, 128)))

  def test_lane_to_chunk_broadcast_fp32(self):
    x = np.arange(256 * 128, dtype=jnp.float32).reshape(1, 256, 128)

    def kernel(x_ref, out_ref):
      out_ref[...] = jnp.broadcast_to(
          jnp.expand_dims(x_ref[...], 2), (1, 256, 8, 128)
      )

    out = self.pallas_call(
        kernel, out_shape=jax.ShapeDtypeStruct((1, 256, 8, 128), jnp.float32)
    )(x)
    np.testing.assert_array_equal(
        out, np.broadcast_to(np.expand_dims(x, 2), (1, 256, 8, 128))
    )

  def test_lane_dynamic_slice(self):
    """b/346849973"""
    x = np.arange(128, dtype=jnp.float32)

    def kernel(x_ref, out_ref):
      out_ref[...] = lax.dynamic_slice_in_dim(x_ref[...], 64, 1, 0)

    out = self.pallas_call(
        kernel, out_shape=jax.ShapeDtypeStruct((1,), jnp.float32)
    )(x)
    np.testing.assert_array_equal(out, x[64:65])

  def test_lane_broadcast_bf16(self):
    x = np.arange(256, dtype=jnp.bfloat16).reshape(256, 1)

    def kernel(x_ref, out_ref):
      out_ref[...] = jnp.broadcast_to(x_ref[...], (256, 512))

    out = self.pallas_call(
        kernel, out_shape=jax.ShapeDtypeStruct((256, 512), jnp.bfloat16)
    )(x)
    np.testing.assert_array_equal(out, np.broadcast_to(x, (256, 512)))

  def test_bfloat16_to_uint32_bitcast(self):
    x = np.arange(16 * 2 * 256, dtype=jnp.bfloat16).reshape(16, 2, 256)

    def kernel(x_ref, out_ref):
      out_ref[...] = pltpu.bitcast(x_ref[...], jnp.uint32)

    out = self.pallas_call(
        kernel, out_shape=jax.ShapeDtypeStruct((16, 1, 256), jnp.uint32)
    )(x)
    np.testing.assert_array_equal(out, state_utils.bitcast(x, jnp.uint32))

  @parameterized.product(
      shape=((5, 8, 64), (15, 4, 128), (8, 3, 256), (7, 32, 384)),
      shift=(0, 2, 3, 19),
      dtype=(jnp.float32, jnp.bfloat16, jnp.int8, jnp.int4),
      is_dynamic=(False, True),
  )
  def test_roll_with_major_dim_shift(
      self,
      shape: tuple[int, int, int],
      shift: int,
      dtype: jnp.dtype,
      is_dynamic: bool,
  ):
    if dtype == jnp.int4 and not jtu.is_device_tpu_at_least(4):
      self.skipTest('Requires TPU v4+.')

    x = np.arange(math.prod(shape), dtype=dtype).reshape(shape)

    if is_dynamic:
      def kernel(x_ref, shift_ref, out_ref):
        out_ref[...] = pltpu.roll(x_ref[...], shift=shift_ref[0], axis=0)
      shift_arr = np.array([shift], dtype=np.int32)
      out = self.pallas_call(
          kernel, out_shape=jax.ShapeDtypeStruct(shape, dtype)
      )(x, shift_arr)
    else:
      def kernel(x_ref, out_ref):
        out_ref[...] = pltpu.roll(x_ref[...], shift=shift, axis=0)
      out = self.pallas_call(
          kernel, out_shape=jax.ShapeDtypeStruct(shape, dtype)
      )(x)
    np.testing.assert_array_equal(out, np.roll(x, shift, axis=0))

  @parameterized.product(
      shape=(
          (3, 16),
          (8, 64),
          (8, 128),
          (15, 256),
          (16, 256),
          (20, 200),
          (32, 300),
          (64, 8),
          (64, 256),
          (128, 64),
      ),
      shift=(0, 1, 2, 3, 8, 9, 15, 31, 129),
      dtype=(jnp.float32, jnp.bfloat16, jnp.int8, jnp.int4),
      axis=(0, 1),
      is_dynamic=(False, True),
  )
  def test_roll_with_no_stride(
      self,
      shape: tuple[int, int],
      shift: int,
      dtype: jnp.dtype,
      axis: int,
      is_dynamic: bool,
  ):
    if dtype == jnp.int4 and not jtu.is_device_tpu_at_least(4):
      self.skipTest('Requires TPU v4+.')

    x = np.arange(math.prod(shape), dtype=dtype).reshape(shape)

    if is_dynamic:

      def kernel(x_ref, shift_ref, out_ref):
        out_ref[...] = pltpu.roll(x_ref[...], shift=shift_ref[0], axis=axis)

      shift_arr = np.array([shift], dtype=np.int32)
      out = self.pallas_call(
          kernel, out_shape=jax.ShapeDtypeStruct(shape, dtype)
      )(x, shift_arr)
    else:

      def kernel(x_ref, out_ref):
        out_ref[...] = pltpu.roll(x_ref[...], shift=shift, axis=axis)

      out = self.pallas_call(
          kernel, out_shape=jax.ShapeDtypeStruct(shape, dtype)
      )(x)
    np.testing.assert_array_equal(out, np.roll(x, shift, axis=axis))

  @parameterized.product(
      # minor dim is aligned to 128
      shape=((2, 128), (8, 128), (16, 256), (64, 256)),
      shift=(0, 2, 3, 129),
      dtype=(jnp.float32, jnp.bfloat16, jnp.int8),
      stride=(1, 2),
  )
  def test_roll_static_lane_shift_with_stride_and_aligned_shape(
      self, shape, shift, dtype, stride
  ):
    # if stride is too large, the max shift on a row will exceed the column dim.
    if not jtu.is_device_tpu_at_least(5) or stride * shape[0] >= 128:
      self.skipTest('Requires TPU v5+ and not too large stride.')
    if dtype == jnp.int8 and not jtu.is_device_tpu_at_least(6):
      self.skipTest('8-bit types require TPU v6+.')

    x = np.arange(math.prod(shape), dtype=dtype).reshape(shape)

    def kernel(x_ref, out_ref):
      out_ref[...] = pltpu.roll(
          x_ref[...],
          shift=shift,
          axis=1,
          stride=stride,
          stride_axis=0,
      )

    out = self.pallas_call(
        kernel, out_shape=jax.ShapeDtypeStruct(shape, dtype)
    )(x)
    split_x = np.split(x, x.shape[0], axis=0)
    rolled_splits = [
        np.roll(split_x[i], shift + i * stride, axis=1)
        for i in range(len(split_x))
    ]
    expected = np.concatenate(rolled_splits, axis=0)
    np.testing.assert_array_equal(out, expected)

  @parameterized.product(
      shape=((2, 128, 128), (3, 64, 256), (4, 64, 200), (5, 30, 512)),
      shift=(0, 2, 3, 17, 34, 129),
      dtype=(jnp.float32, jnp.bfloat16, jnp.int8, jnp.int4),
      axis=(1, 2),  # sublane and lane dim
      stride=(1, 2, 129),
      is_dynamic=(False, True),
  )
  def test_roll_with_major_stride(
      self, shape, shift, dtype, axis, stride, is_dynamic
  ):
    if dtype == jnp.int4 and not jtu.is_device_tpu_at_least(4):
      self.skipTest('Requires TPU v4+.')
    bitwidth = jax.dtypes.itemsize_bits(dtype)
    packing = 32 // bitwidth
    if (axis == 1 and shape[1] % (8 * packing) != 0) or (
        axis == 2 and shape[2] % 128 != 0
    ):
      self.skipTest('Requires aligned shape.')

    x = np.arange(math.prod(shape), dtype=dtype).reshape(shape)

    if is_dynamic:

      def kernel(x_ref, shift_ref, out_ref):
        out_ref[...] = pltpu.roll(
            x_ref[...],
            shift=shift_ref[0],
            axis=axis,
            stride=stride,
            stride_axis=0,  # major stride
        )

      shift_arr = np.array([shift], dtype=np.int32)
      out = self.pallas_call(
          kernel,
          out_shape=jax.ShapeDtypeStruct(shape, dtype),
      )(x, shift_arr)
    else:

      def kernel(x_ref, out_ref):
        out_ref[...] = pltpu.roll(
            x_ref[...],
            shift=shift,
            axis=axis,
            stride=stride,
            stride_axis=0,  # major stride
        )

      out = self.pallas_call(
          kernel,
          out_shape=jax.ShapeDtypeStruct(shape, dtype),
      )(x)

    split_x = np.split(x, x.shape[0], axis=0)
    rolled_splits = [
        np.roll(split_x[i], shift + i * stride, axis=axis)
        for i in range(len(split_x))
    ]
    expected = np.concatenate(rolled_splits, axis=0)
    np.testing.assert_array_equal(out, expected)

  @parameterized.parameters(
      dict(shape=(200,), slice_sizes=(64,), starts=(3,)),
      dict(shape=(200,), slice_sizes=(64,), starts=(np.uint32(0xFFFFFFFF),)),
      dict(shape=(15, 128), slice_sizes=(3, 128), starts=(3, 0)),
      dict(shape=(8, 200), slice_sizes=(8, 64), starts=(0, 3)),
      dict(shape=(8, 200), slice_sizes=(8, 1), starts=(0, 199)),
      *(
          dict(
              shape=(4, 12, 200),
              slice_sizes=(2, 4, 64),
              starts=(1, -100, 1000),
              dtype=dtype,
          )
          for dtype in (jnp.float32, jnp.bfloat16, jnp.int8, jnp.int4)
      ),
  )
  def test_dynamic_slice(self, shape, slice_sizes, starts, dtype=jnp.float32):
    if (
        dtype == jnp.int4
        and not self.INTERPRET
        and not jtu.is_device_tpu_at_least(4)
    ):
      self.skipTest('Requires TPU v4+.')
    x = jnp.arange(math.prod(shape), dtype=dtype).reshape(shape)
    starts = jnp.array(starts)

    def kernel(starts_ref, x_ref, out_ref):
      idx = tuple(pl.ds(starts_ref[i], s) for i, s in enumerate(slice_sizes))
      out_ref[...] = x_ref[...][idx]

    out = self.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct(slice_sizes, dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(num_scalar_prefetch=1),
    )(starts, x)
    np.testing.assert_array_equal(
        out, lax.dynamic_slice(x, starts, slice_sizes)
    )

  def _test_strided_load(self, shape, slice_sizes, strides, dtype, starts=None):
    if starts is None:
      starts = (0,) * len(slice_sizes)
    if self.INTERPRET and 0 in strides:
      self.skipTest('Interpret mode does not support stride 0.')
    for start, sz, st, dim in zip(starts, slice_sizes, strides, shape[:-1]):
      max_idx = start + (sz - 1) * st if st > 0 else start
      if max_idx >= dim:
        self.skipTest('Out-of-bounds stride/offset for slice size')

    x = jax.random.randint(jax.random.key(0), shape, -128, 127).astype(dtype)

    def kernel(x_ref, o_ref):
      idx = tuple(
          pl.ds(start, sz, stride=st)
          for start, sz, st in zip(starts, slice_sizes, strides)
      ) + (slice(None),)
      o_ref[...] = x_ref[idx]

    out_shape = (*slice_sizes, shape[-1])
    f = self.pallas_call(
        kernel, out_shape=jax.ShapeDtypeStruct(out_shape, dtype)
    )
    out = jax.jit(f)(x)
    np_indices = tuple(
        start + np.arange(sz) * st
        for start, sz, st in zip(starts, slice_sizes, strides)
    ) + (np.arange(shape[-1]),)
    expected = x[np.ix_(*np_indices)]
    np.testing.assert_array_equal(out, expected)

  @parameterized.product(
      shape=((24, 128), (64, 128)),
      slice_size=(4, 8, 16),
      start=(0, 1, 2, 3),
      stride=(0, 1, 2, 3, 4, 5, 6, 7, 8),
      dtype=(jnp.float32, jnp.bfloat16, jnp.int8),
  )
  def test_strided_load_2d(self, shape, slice_size, start, stride, dtype):
    self._test_strided_load(
        shape,
        slice_sizes=(slice_size,),
        strides=(stride,),
        dtype=dtype,
        starts=(start,),
    )

  @parameterized.product(
      shape=((6, 64, 128),),
      slice_size=(4, 8, 16),
      starts=((0, 0), (1, 2), (2, 3)),
      strides=(
          (0, 0),
          (0, 2),
          (1, 0),
          (1, 2),
          (2, 0),
          (2, 1),
          (2, 3),
          (3, 2),
      ),
      dtype=(jnp.float32, jnp.bfloat16, jnp.int8),
  )
  def test_strided_load_3d(self, shape, slice_size, starts, strides, dtype):
    self._test_strided_load(
        shape,
        slice_sizes=(2, slice_size),
        strides=strides,
        dtype=dtype,
        starts=starts,
    )

  def test_retiling1(self):
    x = np.arange(1024, dtype=jnp.bfloat16).reshape(1024)

    def kernel(x_ref, out_ref):
      out_ref[:, :] = jnp.reshape(x_ref[:].astype(jnp.float32), (8, 128))

    out = self.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
    )(x)

    np.testing.assert_array_equal(out, np.reshape(x, (8, 128)))

  def test_retiling2(self):
    x = np.arange(1 * 8 * 1024, dtype=jnp.bfloat16).reshape(1, 8, 1024)

    def kernel(x_ref, out_ref):
      out_ref[:, :, :] = jnp.reshape(
          x_ref[:, 7, :].astype(jnp.float32), (1, 8, 128)
      )

    out = self.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((1, 8, 128), jnp.float32),
    )(x)

    np.testing.assert_array_equal(out, np.reshape(x[:, 7, :], (1, 8, 128)))

  def test_sublane_adding_shape_cast_f32(self):
    x = np.arange(8 * 128, dtype=jnp.float32).reshape(8, 128)

    def kernel(x_ref, out_ref):
      out_ref[:, 0, :] = x_ref[:, :]

    out = self.pallas_call(
        kernel, out_shape=jax.ShapeDtypeStruct((8, 1, 128), jnp.float32)
    )(x)

    np.testing.assert_array_equal(out, np.reshape(x, (8, 1, 128)))

  def test_sublane_adding_shape_cast_bf16(self):
    x = np.arange(8 * 128, dtype=jnp.bfloat16).reshape(8, 128)

    def kernel(x_ref, out_ref):
      out_ref[:, 0, :] = x_ref[:, :]

    out = self.pallas_call(
        kernel, out_shape=jax.ShapeDtypeStruct((8, 1, 128), jnp.bfloat16)
    )(x)

    np.testing.assert_array_equal(out, np.reshape(x, (8, 1, 128)))

  def test_mixed_strides(self):
    x = np.full((8, 128), 1.0, dtype=jnp.float32)
    y = np.full((8, 2, 128), 2.0, dtype=jnp.bfloat16)

    def kernel(x_ref, y_ref, out_ref):
      out_ref[:, :] = x_ref[:, :] + y_ref[:, 1, :].astype(jnp.float32)

    out = self.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
    )(x, y)

    np.testing.assert_array_equal(
        out, np.full((8, 128), 3.0, dtype=jnp.float32)
    )

  def test_sum(self):
    x = np.zeros((8, 2, 8, 128), dtype=jnp.float32)

    def kernel(x_ref, out_ref):
      out_ref[:, :, :] = jnp.sum(x_ref[:, :, :, :], 2)

    out = self.pallas_call(
        kernel, out_shape=jax.ShapeDtypeStruct((8, 2, 128), jnp.float32)
    )(x)

    np.testing.assert_array_equal(out, np.zeros((8, 2, 128), dtype=jnp.float32))

  def test_transpose(self):
    x = np.zeros((8, 2, 8, 128), dtype=jnp.float32)

    def kernel(x_ref, out_ref):
      out_ref[:, :, :, :] = jnp.transpose(x_ref[:, :, :, :], (0, 2, 1, 3))

    out = self.pallas_call(
        kernel, out_shape=jax.ShapeDtypeStruct((8, 8, 2, 128), jnp.float32)
    )(x)

    np.testing.assert_array_equal(
        out, np.zeros((8, 8, 2, 128), dtype=jnp.float32)
    )

  @parameterized.parameters(
      (3, 1, 2048, jnp.bfloat16),
      (5, 1, 4096, jnp.int8),
  )
  def test_1d_tiling_major_minor_transpose(self, q, m, n, dtype):
    in_shape = (q, n)
    mid_shape = (q, m, n)
    out_shape = (m, q, n)
    x = np.arange(np.prod(in_shape), dtype=dtype).reshape(in_shape)

    def kernel(x_ref, o_ref):
      x = x_ref[...]
      x = jnp.reshape(x, mid_shape)
      o_ref[...] = jnp.transpose(x, axes=(1, 0, 2))

    result = self.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct(out_shape, dtype),
    )(x)
    np.testing.assert_array_equal(
        result, np.transpose(x.reshape(mid_shape), axes=(1, 0, 2))
    )

  # (src_major_dims, m, n) -> (dst_major_dims, n, m), n % m == 0, n <= 128
  @parameterized.product(
      input_output_major_dims=[
          ((), ()),
          ((9,), (9,)),
          ((1, 8), (8,)),
          ((8,), (1, 8)),
          ((4, 4), (2, 2, 4)),
          ((2, 2, 4), (4, 4)),
      ],
      input_minor_dims=[
          (2, 16),
          (9, 63),
          (8, 128),
          (16, 64),
          (17, 51),
          (33, 99),
      ],
      dtype=[
          jnp.float32,
          jnp.int32,
          jnp.bfloat16,
          jnp.int8,
          jnp.float8_e5m2,
          jnp.float8_e4m3fn,
          jnp.float8_e4m3b11fnuz,
      ],
  )
  def test_reshape_small_last_two_dims(
      self, input_output_major_dims, input_minor_dims, dtype
  ):
    input_major_dims, output_major_dims = input_output_major_dims
    output_minor_dims = (input_minor_dims[1], input_minor_dims[0])
    input_shape = input_major_dims + input_minor_dims
    output_shape = output_major_dims + output_minor_dims

    def kernel(x_ref, y_ref):
      y_ref[...] = x_ref[...].reshape(output_shape)

    key = jax.random.key(42)
    x = jax.random.uniform(
        key, shape=input_shape, minval=-10.0, maxval=10.0
    ).astype(dtype)
    out = self.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct(output_shape, dtype),
    )(x)
    np.testing.assert_array_equal(out, x.reshape(output_shape))

  # (m*n) -> (m, n)
  @parameterized.parameters(
      (m, n, dtype)
      for (m, n), dtype in itertools.product(
          [
              (5, 512),
              (9, 256),
              (11, 128),
              (1, 64),
              (200, 1),
          ],
          [jnp.float32, jnp.uint32, jnp.bfloat16, jnp.int8],
      )
  )
  def test_reshape_unfold_minor_dim_to_R2(self, m, n, dtype):
    if (
        n == 1
        and dtype in (jnp.bfloat16, jnp.int8)
        and not jtu.is_device_tpu_at_least(6)
    ):
      self.skipTest(
          'Insert singleton minor-most dimension for packed types is only'
          ' supported on TPU v6+.'
      )

    def kernel(x_ref, y_ref):
      y_ref[...] = x_ref[...].reshape(y_ref.shape)

    x = np.arange(m * n, dtype=dtype)
    out = self.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((m, n), dtype),
    )(x)
    np.testing.assert_array_equal(out, x.reshape([m, n]))

  # (q, m*n) -> (q, m, n)
  @parameterized.parameters(
      (q, m, n, dtype)
      for (q, m, n), dtype in itertools.product(
          [
              # n % 128 == 0
              (32, 16, 512),
              (20, 19, 512),
              (5, 3, 256),
              (9, 15, 256),
              (3, 2, 256),
              (4, 2, 1024),
              (8, 4, 1024),
              # n % 128 != 0
              (32, 16, 500),
              (20, 19, 500),
              (5, 3, 200),
              (9, 15, 200),
              (3, 2, 200),
              (5, 1, 300),
          ],
          [jnp.float32, jnp.uint32, jnp.bfloat16, jnp.int8],
      )
  )
  def test_reshape_unfold_minor_dim_to_R3(self, q, m, n, dtype):
    if n % 128 != 0 and not jtu.is_device_tpu_at_least(5):
      self.skipTest('Operation not supported on this TPU version.')

    def kernel(x_ref, y_ref):
      y_ref[...] = x_ref[...].reshape(y_ref.shape)

    x = np.arange(q * m * n, dtype=dtype).reshape(q, m * n)
    out = self.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((q, m, n), dtype),
    )(x)
    np.testing.assert_array_equal(out, x.reshape([q, m, n]))

  # (q, m, n*k) -> (q, m, n, k)
  @parameterized.parameters(
      (q, m, n, k, dtype)
      for (q, m, n, k), dtype in itertools.product(
          [
              # k % 128 == 0
              (3, 8, 17, 512),
              (1, 8, 9, 256),
              (1, 8, 3, 256),
              (10, 1, 4, 256),
              (1, 2, 2, 256),
              (1, 9, 3, 256),
              (3, 4, 2, 1024),
              (5, 8, 4, 1024),
              # k % 128 != 0
              (3, 8, 17, 500),
              (1, 8, 9, 200),
              (1, 8, 3, 200),
              (10, 1, 4, 200),
              (1, 2, 2, 200),
              (1, 9, 3, 200),
              (4, 7, 1, 300),
          ],
          [jnp.float32, jnp.uint32, jnp.bfloat16, jnp.int8],
      )
  )
  def test_reshape_unfold_minor_dim_to_R4(self, q, m, n, k, dtype):
    if k % 128 != 0 and not jtu.is_device_tpu_at_least(5):
      self.skipTest('Operation not supported on this TPU version.')

    def kernel(x_ref, y_ref):
      y_ref[...] = x_ref[...].reshape(y_ref.shape)

    x = np.arange(q * m * n * k, dtype=dtype).reshape(q, m, n * k)
    out = self.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((q, m, n, k), dtype),
    )(x)
    np.testing.assert_array_equal(out, x.reshape([q, m, n, k]))

  # (q, m * n * k) -> (q, m, n, k)
  @parameterized.parameters(
      (q, m, n, k, dtype)
      for (q, m, n, k), dtype in itertools.product(
          [
              # k % 128 == 0
              (3, 8, 17, 512),
              (1, 8, 9, 256),
              (1, 8, 3, 256),
              (10, 1, 4, 256),
              (1, 2, 2, 256),
              (1, 9, 3, 256),
              # k % 128 != 0
              (3, 8, 17, 500),
              (1, 8, 9, 200),
              (1, 8, 3, 200),
              (10, 1, 4, 200),
              (1, 2, 2, 200),
              (1, 9, 3, 200),
          ],
          [jnp.float32, jnp.uint32, jnp.bfloat16, jnp.int8],
      )
  )
  def test_reshape_unfold_last_dim_to_three_minor_dims(self, q, m, n, k, dtype):
    if k % 128 != 0 and not jtu.is_device_tpu_at_least(5):
      self.skipTest('Operation not supported on this TPU version.')

    def kernel(x_ref, y_ref):
      y_ref[...] = x_ref[...].reshape(y_ref.shape)

    x = np.arange(q * m * n * k, dtype=dtype).reshape(q, m * n * k)
    out = self.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((q, m, n, k), dtype),
    )(x)
    np.testing.assert_array_equal(out, x.reshape([q, m, n, k]))

  # (p, q * m * n * k) -> (p, q, m, n, k)
  @parameterized.parameters(
      (p, q, m, n, k, dtype)
      for (p, q, m, n, k), dtype in itertools.product(
          [
              # k % 128 == 0
              (5, 3, 8, 7, 512),
              (6, 1, 8, 9, 256),
              (16, 1, 8, 3, 256),
              (3, 2, 1, 4, 256),
              (1, 7, 2, 2, 256),
              # k % 128 != 0
              (5, 3, 8, 7, 500),
              (6, 1, 8, 9, 200),
              (16, 1, 8, 3, 200),
              (3, 2, 1, 4, 200),
              (1, 7, 2, 2, 200),
          ],
          [jnp.float32, jnp.uint32, jnp.bfloat16, jnp.int8],
      )
  )
  def test_reshape_unfold_last_dim_to_four_minor_dims(
      self, p, q, m, n, k, dtype
  ):
    if k % 128 != 0 and not jtu.is_device_tpu_at_least(5):
      self.skipTest('Operation not supported on this TPU version.')

    def kernel(x_ref, y_ref):
      y_ref[...] = x_ref[...].reshape(y_ref.shape)

    x = np.arange(p * q * m * n * k, dtype=dtype).reshape(p, q * m * n * k)
    out = self.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((p, q, m, n, k), dtype),
    )(x)
    np.testing.assert_array_equal(out, x.reshape([p, q, m, n, k]))

  @parameterized.product(
      input_output_major_dims=[
          ((1, 8), (8,)),
          ((8,), (1, 8)),
          ((4, 4), (2, 2, 4)),
          ((2, 2, 4), (4, 4)),
          ((2, 3), (6,)),
      ],
      output_minor_dims=[
          (8, 128),
          (4, 256),
          (8, 120),
          (5, 32),
          (5, 7),
          (2, 8, 128),
          (3, 4, 256),
          (1, 8, 120),
          (9, 5, 32),
          (6, 5, 7),
      ],
      dtype=[jnp.float32, jnp.bfloat16, jnp.int8],
  )
  def test_reshape_last_dim_to_two_minor_dims_change_major_dim(
      self, input_output_major_dims, output_minor_dims, dtype
  ):
    if not jtu.is_device_tpu_at_least(5):
      if output_minor_dims[-1] % 128 != 0:
        self.skipTest('Operation not supported on this TPU version.')

    input_major_dims, output_major_dims = input_output_major_dims
    input_minor_dims = (math.prod(output_minor_dims),)
    input_shape = input_major_dims + input_minor_dims
    output_shape = output_major_dims + output_minor_dims

    def kernel(x_ref, y_ref):
      y_ref[...] = x_ref[...].reshape(output_shape)

    x = np.arange(math.prod(input_shape), dtype=dtype).reshape(input_shape)
    out = self.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct(output_shape, dtype),
    )(x)
    np.testing.assert_array_equal(out, x.reshape(output_shape))

  # (m, n) -> (m * n)
  @parameterized.parameters(
      (m, n, dtype)
      for (m, n), dtype in itertools.product(
          [
              (5, 512),
              (9, 256),
              (11, 128),
              (1, 64),
              (200, 1),
          ],
          [jnp.float32, jnp.uint32, jnp.bfloat16, jnp.int8],
      )
  )
  def test_reshape_two_minor_dims_to_R1(self, m, n, dtype):

    if dtype == jnp.int8 and n % 512 != 0:
      if not jtu.is_device_tpu_at_least(5):
        self.skipTest('8-bit mask requires TPU v5+')

    if (
        dtype == jnp.bfloat16
        and n % 256 != 0
    ):
      if not jtu.is_device_tpu_at_least(4):
        self.skipTest('16-bit mask requires TPU v4+')

    if n == 1 and not jtu.is_device_tpu_at_least(5):
      self.skipTest('Sublane gather requires TPU v5+.')

    def kernel(x_ref, y_ref):
      y_ref[...] = x_ref[...].reshape(x_ref.shape[0] * x_ref.shape[1])

    x = np.arange(m * n, dtype=dtype).reshape(m, n)
    out = self.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((m * n,), dtype),
    )(x)
    np.testing.assert_array_equal(out, x.reshape([m * n]))

  # (*src_major, src_minor) <-> (*dst_major, dst_minor), where
  # max(src_minor, dst_minor) <= 128 and one divides the other (row merging and splitting).
  @parameterized.product(
      shapes=[
          # 2D <-> 2D
          ((12, 10), (4, 30)),
          ((8, 16), (2, 64)),
          ((16, 8), (1, 128)),
          ((24, 5), (2, 60)),
          ((768, 32), (256, 96)),
          # 3D <-> 2D
          ((2, 3, 20), (3, 40)),
          ((3, 5, 20), (5, 60)),
          ((2, 6, 20), (3, 80)),
          ((4, 3, 32), (6, 64)),
          ((4, 3, 16), (12, 16)),
          # 2D <-> 3D
          ((18, 15), (2, 3, 45)),
          ((24, 12), (3, 4, 24)),
          ((24, 20), (2, 12, 20)),
          ((16, 25), (2, 2, 100)),
          # 3D <-> 3D
          ((2, 6, 16), (3, 2, 32)),
          ((4, 9, 20), (3, 6, 40)),
          ((2, 12, 10), (4, 2, 30)),
          ((2, 6, 32), (3, 4, 32)),
          # 4D <-> 2D / 2D <-> 4D / 4D <-> 3D
          ((2, 4, 3, 16), (4, 96)),
          ((12, 20), (2, 2, 1, 60)),
          ((2, 3, 8, 15), (6, 2, 60)),
          ((2, 3, 4, 10), (24, 10)),
          ((2, 2, 6, 8), (4, 6, 8)),
          # 1D <-> 2D / 1D <-> 3D
          ((16,), (1, 4, 4)),
          ((32,), (4, 8)),
      ],
      dtype=[
          jnp.float32,
          jnp.bfloat16,
          jnp.int8,
      ],
  )
  def test_reshape_row_merging_splitting_with_small_minor_dim(
      self, shapes, dtype
  ):

    input_shape, output_shape = shapes
    for in_shape, out_shape in [
        (input_shape, output_shape),
        (output_shape, input_shape),
    ]:
      if len(input_shape) == 1 or len(output_shape) == 1:
        if dtype == jnp.int8 and not jtu.is_device_tpu_at_least(5):
          self.skipTest('8-bit subelement masking requires TPU v5+')
        if dtype == jnp.bfloat16 and not jtu.is_device_tpu_at_least(4):
          self.skipTest('16-bit subelement masking requires TPU v4+')

      def kernel(x_ref, y_ref):
        y_ref[...] = x_ref[...].reshape(out_shape)

      key = jax.random.key(42)
      x = jax.random.uniform(
          key, shape=in_shape, minval=-10.0, maxval=10.0
      ).astype(dtype)
      out = self.pallas_call(
          kernel,
          out_shape=jax.ShapeDtypeStruct(out_shape, dtype),
      )(x)
      np.testing.assert_array_equal(out, x.reshape(out_shape))

  # (m, n) -> (m * n, 1) and (m * n) -> (m, n, 1) where n % 128 == 0
  @parameterized.parameters(
      (m, n, dtype, reshape_mode)
      for (m, n), dtype, reshape_mode in itertools.product(
          [
              (5, 512),
              (9, 256),
              (11, 128),
          ],
          [jnp.float32, jnp.bfloat16, jnp.int8],
          ['R2_to_R2', 'R1_to_R3'],
      )
  )
  def test_reshape_with_singleton_minor_dim(self, m, n, dtype, reshape_mode):
    if dtype in (jnp.bfloat16, jnp.int8) and not jtu.is_device_tpu_at_least(6):
      self.skipTest(
          'Insert singleton minor-most dimension for packed types is only'
          ' supported on TPU v6+.'
      )

    if reshape_mode == 'R2_to_R2':
      in_shape = (m, n)
      out_shape = (m * n, 1)
    else:  # reshape_mode == 'R1_to_R3'
      in_shape = (m * n,)
      out_shape = (m, n, 1)

    def kernel(x_ref, y_ref):
      y_ref[...] = x_ref[...].reshape(out_shape)

    x = np.arange(m * n, dtype=dtype).reshape(in_shape)
    out = self.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct(out_shape, dtype),
    )(x)
    np.testing.assert_array_equal(out, x.reshape(out_shape))

  # (q, m, n) -> (q, m * n) where n % 128 == 0
  @parameterized.parameters(
      (q, m, n, dtype)
      for (q, m, n), dtype in itertools.product(
          [
              (32, 16, 512),
              (20, 19, 512),
              (5, 3, 256),
              (9, 15, 256),
              (3, 2, 256),
          ],
          [jnp.float32, jnp.uint32, jnp.bfloat16, jnp.int8],
      )
  )
  def test_reshape_two_minor_dims_to_R2(self, q, m, n, dtype):
    def kernel(x_ref, y_ref):
      y_ref[...] = x_ref[...].reshape(
          x_ref.shape[0], x_ref.shape[1] * x_ref.shape[2]
      )

    x = np.arange(q * m * n, dtype=dtype).reshape(q, m, n)
    out = self.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((q, m * n), dtype),
    )(x)
    np.testing.assert_array_equal(out, x.reshape([q, m * n]))

  # (q, m, n, k) -> (q, m, n * k) where k % 128 == 0
  @parameterized.parameters(
      (q, m, n, k, dtype)
      for (q, m, n, k), dtype in itertools.product(
          [
              (3, 8, 17, 512),
              (1, 8, 9, 256),
              (1, 8, 3, 256),
              (10, 1, 4, 256),
              (1, 2, 2, 256),
              (1, 9, 3, 256),
          ],
          [jnp.float32, jnp.uint32, jnp.bfloat16, jnp.int8],
      )
  )
  def test_reshape_two_minor_dims_to_R3(self, q, m, n, k, dtype):
    def kernel(x_ref, y_ref):
      y_ref[...] = x_ref[...].reshape(
          x_ref.shape[0], x_ref.shape[1], x_ref.shape[2] * x_ref.shape[3]
      )

    x = np.arange(q * m * n * k, dtype=dtype).reshape(q, m, n, k)
    out = self.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((q, m, n * k), dtype),
    )(x)
    np.testing.assert_array_equal(out, x.reshape([q, m, n * k]))

  # (q, m, n) -> (q, m * n) where n % 128 != 0
  @parameterized.parameters(
      (q, m, n, dtype)
      for (q, m, n), dtype in itertools.product(
          [
              (32, 16, 500),
              (20, 19, 500),
              (5, 3, 200),
              (9, 15, 200),
              (3, 2, 200),
              (5, 1, 300),
          ],
          [jnp.float32, jnp.uint32, jnp.bfloat16, jnp.int8],
      )
  )
  def test_reshape_two_minor_dims_to_R2_padded_last_dim(self, q, m, n, dtype):
    def kernel(x_ref, y_ref):
      y_ref[...] = x_ref[...].reshape(
          x_ref.shape[0], x_ref.shape[1] * x_ref.shape[2]
      )

    x = np.arange(q * m * n, dtype=dtype).reshape(q, m, n)
    out = self.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((q, m * n), dtype),
    )(x)
    np.testing.assert_array_equal(out, x.reshape([q, m * n]))

  # (q, m, n, k) -> (q, m, n * k) where k % 128 != 0
  @parameterized.parameters(
      (q, m, n, k, dtype)
      for (q, m, n, k), dtype in itertools.product(
          [
              (3, 8, 17, 500),
              (1, 8, 9, 200),
              (1, 8, 3, 200),
              (10, 1, 4, 200),
              (1, 2, 2, 200),
              (1, 9, 3, 200),
              (4, 7, 1, 300),
          ],
          [jnp.float32, jnp.uint32, jnp.bfloat16, jnp.int8],
      )
  )
  def test_reshape_two_minor_dims_to_R3_padded_last_dim(
      self, q, m, n, k, dtype
  ):
    def kernel(x_ref, y_ref):
      y_ref[...] = x_ref[...].reshape(
          x_ref.shape[0], x_ref.shape[1], x_ref.shape[2] * x_ref.shape[3]
      )

    x = np.arange(q * m * n * k, dtype=dtype).reshape(q, m, n, k)
    out = self.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((q, m, n * k), dtype),
    )(x)
    np.testing.assert_array_equal(out, x.reshape([q, m, n * k]))

  @parameterized.product(
      input_output_major_dims=[
          ((1, 8), (8,)),
          ((8,), (1, 8)),
          ((4, 4), (2, 2, 4)),
          ((2, 2, 4), (4, 4)),
          ((2, 3), (6,)),
      ],
      input_minor_dims=[
          (8, 128),
          (4, 256),
          (8, 120),
          (5, 32),
          (5, 7),
          (2, 8, 128),
          (3, 4, 256),
          (1, 8, 120),
          (9, 5, 32),
          (6, 5, 7),
      ],
      dtype=[jnp.float32, jnp.bfloat16, jnp.int8],
  )
  def test_reshape_two_minor_dims_to_last_dim_change_major_dim(
      self, input_output_major_dims, input_minor_dims, dtype
  ):

    input_major_dims, output_major_dims = input_output_major_dims
    output_minor_dims = (math.prod(input_minor_dims),)
    input_shape = input_major_dims + input_minor_dims
    output_shape = output_major_dims + output_minor_dims

    def kernel(x_ref, y_ref):
      y_ref[...] = x_ref[...].reshape(output_shape)

    x = np.arange(math.prod(input_shape), dtype=dtype).reshape(input_shape)
    out = self.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct(output_shape, dtype),
    )(x)
    np.testing.assert_array_equal(out, x.reshape(output_shape))

  # (q, m, n, k) -> (q, m * n * k)
  @parameterized.parameters(
      (q, m, n, k, dtype)
      for (q, m, n, k), dtype in itertools.product(
          [
              # k % 128 == 0
              (3, 8, 17, 512),
              (1, 8, 9, 256),
              (1, 8, 3, 256),
              (10, 1, 4, 256),
              (1, 2, 2, 256),
              (1, 9, 3, 256),
              # k % 128 != 0
              (3, 8, 17, 500),
              (1, 8, 9, 200),
              (1, 8, 3, 200),
              (10, 1, 4, 200),
              (1, 2, 2, 200),
              (1, 9, 3, 200),
          ],
          [jnp.float32, jnp.uint32, jnp.bfloat16, jnp.int8],
      )
  )
  def test_reshape_fold_three_minor_dims_to_R2(self, q, m, n, k, dtype):
    def kernel(x_ref, y_ref):
      y_ref[...] = x_ref[...].reshape(
          x_ref.shape[0], x_ref.shape[1] * x_ref.shape[2] * x_ref.shape[3]
      )

    x = np.arange(q * m * n * k, dtype=dtype).reshape(q, m, n, k)
    out = self.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((q, m * n * k), dtype),
    )(x)
    np.testing.assert_array_equal(out, x.reshape([q, m * n * k]))

  # (p, q, m, n, k) -> (p, q * m * n * k)
  @parameterized.parameters(
      (p, q, m, n, k, dtype)
      for (p, q, m, n, k), dtype in itertools.product(
          [
              # k % 128 == 0
              (5, 3, 8, 7, 512),
              (6, 1, 8, 9, 256),
              (16, 1, 8, 3, 256),
              (3, 2, 1, 4, 256),
              (1, 7, 2, 2, 256),
              # k % 128 != 0
              (5, 3, 8, 7, 500),
              (6, 1, 8, 9, 200),
              (16, 1, 8, 3, 200),
              (3, 2, 1, 4, 200),
              (1, 7, 2, 2, 200),
          ],
          [jnp.float32, jnp.uint32, jnp.bfloat16, jnp.int8],
      )
  )
  def test_reshape_fold_four_minor_dims_to_R2(self, p, q, m, n, k, dtype):
    def kernel(x_ref, y_ref):
      y_ref[...] = x_ref[...].reshape(
          x_ref.shape[0],
          x_ref.shape[1] * x_ref.shape[2] * x_ref.shape[3] * x_ref.shape[4],
      )

    x = np.arange(p * q * m * n * k, dtype=dtype).reshape(p, q, m, n, k)
    out = self.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((p, q * m * n * k), dtype),
    )(x)
    np.testing.assert_array_equal(out, x.reshape([p, q * m * n * k]))

  # (q, m, n, k) -> (q, m, 1, n * k) where k % 128 == 0
  @parameterized.parameters(
      (q, m, n, k, dtype)
      for (q, m, n, k), dtype in itertools.product(
          [
              (10, 1, 4, 256),
          ],
          [jnp.float32, jnp.uint32, jnp.bfloat16, jnp.int8],
      )
  )
  def test_reshape_two_minor_dims_preserve_rank(self, q, m, n, k, dtype):
    def kernel(x_ref, y_ref):
      y_ref[...] = (
          x_ref[...]
          .reshape(
              x_ref.shape[0], x_ref.shape[1], x_ref.shape[2] * x_ref.shape[3]
          )
          .reshape(
              x_ref.shape[0], 1, x_ref.shape[1], x_ref.shape[2] * x_ref.shape[3]
          )
      )

    x = np.arange(q * m * n * k, dtype=dtype).reshape(q, m, n, k)
    out = self.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((q, m, 1, n * k), dtype),
    )(x)
    np.testing.assert_array_equal(out, x.reshape([q, m, 1, n * k]))

  # (q, m, n, k) -> (q * m, n * k) where k % 128 == 0
  @parameterized.parameters(
      (q, m, n, k, dtype)
      for (q, m, n, k), dtype in itertools.product(
          [
              (3, 9, 17, 512),
              (1, 8, 9, 256),
              (1, 8, 3, 384),
              (10, 1, 4, 256),
              (1, 2, 2, 256),
          ],
          [jnp.float32, jnp.uint32, jnp.bfloat16, jnp.int8],
      )
  )
  def test_reshape_fold_two_leading_dims_and_two_minor_dims_R4_to_R2(
      self, q, m, n, k, dtype
  ):
    def kernel(x_ref, y_ref):
      y_ref[...] = x_ref[...].reshape(
          x_ref.shape[0] * x_ref.shape[1], x_ref.shape[2] * x_ref.shape[3]
      )

    x = np.arange(q * m * n * k, dtype=dtype).reshape(q, m, n, k)
    out = self.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((q * m, n * k), dtype),
    )(x)
    np.testing.assert_array_equal(out, x.reshape([q * m, n * k]))

  # (q * m, n, k) -> (q, m, n * k) where k % 128 == 0
  @parameterized.parameters(
      (q, m, n, k, dtype)
      for (q, m, n, k), dtype in itertools.product(
          [
              (2, 2, 17, 512),
              (3, 2, 3, 256),
              (1, 5, 4, 384),
          ],
          [jnp.float32, jnp.uint32, jnp.bfloat16, jnp.int8],
      )
  )
  def test_reshape_unfold_leading_dim_and_fold_two_minor_dims_R3_to_R3(
      self, q, m, n, k, dtype
  ):
    def kernel(x_ref, y_ref):
      y_ref[...] = x_ref[...].reshape(
          q,
          m,
          x_ref.shape[1] * x_ref.shape[2],
      )

    x = np.arange(q * m * n * k, dtype=dtype).reshape(q * m, n, k)
    out = self.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((q, m, n * k), dtype),
    )(x)
    np.testing.assert_array_equal(out, x.reshape([q, m, n * k]))

  # (q * m, n * k) -> (q, m, n, k) where k % 128 == 0
  @parameterized.parameters(
      (q, m, n, k, dtype)
      for (q, m, n, k), dtype in itertools.product(
          [
              (2, 2, 17, 512),
              (3, 2, 3, 256),
              (1, 5, 4, 384),
          ],
          [jnp.float32, jnp.uint32, jnp.bfloat16, jnp.int8],
      )
  )
  def test_reshape_unfold_leading_and_minor_dims_R2_to_R4(
      self, q, m, n, k, dtype
  ):
    def kernel(x_ref, y_ref):
      y_ref[...] = x_ref[...].reshape(q, m, n, k)

    x = np.arange(q * m * n * k, dtype=dtype).reshape(q * m, n * k)
    out = self.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((q, m, n, k), dtype),
    )(x)
    np.testing.assert_array_equal(out, x.reshape([q, m, n, k]))

  # (q, m, n * k) -> (q * m, n, k) where k % 128 == 0
  @parameterized.parameters(
      (q, m, n, k, dtype)
      for (q, m, n, k), dtype in itertools.product(
          [
              (2, 2, 17, 512),
              (3, 2, 8, 256),
              (1, 5, 4, 384),
          ],
          [jnp.float32, jnp.uint32, jnp.bfloat16, jnp.int8],
      )
  )
  def test_reshape_fold_leading_dims_and_unfold_minor_dim(
      self, q, m, n, k, dtype
  ):
    def kernel(x_ref, y_ref):
      y_ref[...] = x_ref[...].reshape(q * m, n, k)

    x = np.arange(q * m * n * k, dtype=dtype).reshape(q, m, n * k)
    out = self.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((q * m, n, k), dtype),
    )(x)
    np.testing.assert_array_equal(out, x.reshape([q * m, n, k]))

  # (q, m, n, k) -> (q, m * n, k) where k % 128 == 0
  @parameterized.parameters(
      (q, m, n, k, dtype)
      for (q, m, n, k), dtype in itertools.product(
          [
              (2, 2, 17, 512),
              (3, 2, 8, 256),
              (1, 5, 4, 384),
          ],
          [jnp.float32, jnp.uint32, jnp.bfloat16, jnp.int8],
      )
  )
  def test_reshape_fold_middle_dims(self, q, m, n, k, dtype):
    def kernel(x_ref, y_ref):
      y_ref[...] = x_ref[...].reshape(q, m * n, k)

    x = np.arange(q * m * n * k, dtype=dtype).reshape(q, m, n, k)
    out = self.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((q, m * n, k), dtype),
    )(x)
    np.testing.assert_array_equal(out, x.reshape([q, m * n, k]))

  # (q, m * n, k) -> (q, m, n, k) where k % 128 == 0
  @parameterized.parameters(
      (q, m, n, k, dtype)
      for (q, m, n, k), dtype in itertools.product(
          [
              (2, 2, 17, 512),
              (3, 2, 8, 256),
              (9, 5, 4, 384),
          ],
          [jnp.float32, jnp.uint32, jnp.bfloat16, jnp.int8],
      )
  )
  def test_reshape_unfold_middle_dims(self, q, m, n, k, dtype):
    def kernel(x_ref, y_ref):
      y_ref[...] = x_ref[...].reshape(q, m, n, k)

    x = np.arange(q * m * n * k, dtype=dtype).reshape(q, m * n, k)
    out = self.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((q, m, n, k), dtype),
    )(x)
    np.testing.assert_array_equal(out, x.reshape([q, m, n, k]))

  @parameterized.parameters([jnp.int8, jnp.bfloat16, jnp.float32])
  def test_reshape_shift_factor_from_minor_to_major(self, dtype):
    q0, m0, n0 = 1, 3, 7680
    q1, m1, n1 = 3, 10, 768
    def kernel(x_ref, y_ref):
      y_ref[...] = x_ref[...].reshape(q1, m1, n1)

    x = np.arange(q0 * m0 * n0, dtype=dtype).reshape(q0, m0, n0)
    out = self.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((q1, m1, n1), dtype),
    )(x)
    np.testing.assert_array_equal(out, x.reshape([q1, m1, n1]))

  @parameterized.product(
      dtype=[jnp.float32, jnp.bfloat16, jnp.float8_e4m3fn],
  )
  def test_reshape_fold_minormost_dim(self, dtype):
    packing = 32 // (8 * np.dtype(dtype).itemsize)
    in_shape = (8 * packing, 128)
    out_shape = (1, math.prod(in_shape))

    def kernel(x_ref, y_ref):
      x = x_ref[...]
      y_ref[...] = x.reshape(out_shape)

    x = np.random.randn(*in_shape).astype(dtype)
    out = self.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct(out_shape, dtype),
    )(x)
    np.testing.assert_array_equal(out, x.reshape(out_shape))

  def test_dynamic_grid_with_smem_output(self):
    if self.INTERPRET:
      self.skipTest('Fail on interpreter.')

    def body(_, o_ref):
      o_ref[0] = lax.cond(
          pl.program_id(0) == 0, lambda: 1, lambda: o_ref[0] + 1
      )

    def wrapper_dynamic(n):
      return self.pallas_call(
          body,
          out_shape=pltpu.SMEM((1,), dtype=jnp.int32),
              grid=(n,),
              in_specs=[pl.BlockSpec(memory_space=pltpu.SMEM)],
              out_specs=pl.BlockSpec(memory_space=pltpu.SMEM),
      )(n)

    n = jax.random.randint(jax.random.key(0), (1,), 1, 10, dtype=jnp.int32)
    compiled_kernel = jax.jit(wrapper_dynamic).lower(n).compile()
    np.testing.assert_array_equal(compiled_kernel(n), n)

  @parameterized.product(
      dtype=[jnp.int4, jnp.int8, jnp.uint8, jnp.int16, jnp.uint16],
      shift_amount=[-1, 0, 1, 2, 5, 8, 9, 16, 17, 100],
      shape=[(11, 200), (32, 256)],
  )
  def test_packed_shifts(self, dtype, shift_amount, shape):
    if dtype == jnp.int4 and not jtu.is_device_tpu_at_least(4):
      self.skipTest('Requires TPU >= 4')
    if shift_amount < 0 and dtype in (jnp.uint8, jnp.uint16):
      self.skipTest(
          'Negative shift amount for unsigned int types is undefined.'
      )

    def kernel(x_ref, shl_ref, shr_ref):
      x = x_ref[...]
      shl_ref[...] = x << shift_amount
      shr_ref[...] = x >> shift_amount

    rng = np.random.default_rng(1234)
    info = jnp.iinfo(dtype)
    if shift_amount > info.max or shift_amount < info.min:
      self.skipTest('Shift amount out of range for dtype.')
    inp = rng.integers(info.min, info.max + 1, size=shape, dtype=np.int32)
    inp = inp.astype(dtype)

    shl_out, shr_out = self.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct(shape, dtype),
            jax.ShapeDtypeStruct(shape, dtype),
        ),
    )(inp)

    if dtype == jnp.int4:
      shift_amount = min(shift_amount, 4)
      expected_shl = inp.astype(np.int32) << shift_amount
      expected_shr = inp.astype(np.int32) >> shift_amount
      expected_shl = ((expected_shl << 28) >> 28).astype(dtype)
      expected_shr = ((expected_shr << 28) >> 28).astype(dtype)
    else:
      shift_clamped = min(shift_amount, info.bits - 1)
      if jnp.issubdtype(dtype, jnp.signedinteger):
        expected_shr = inp >> shift_clamped
      else:
        expected_shr = np.where(
            shift_amount >= info.bits, np.zeros_like(inp), inp >> shift_clamped
        )
      expected_shl = np.where(
          shift_amount >= info.bits, np.zeros_like(inp), inp << shift_clamped
      )

    np.testing.assert_array_equal(shl_out, expected_shl)
    np.testing.assert_array_equal(shr_out, expected_shr)

  @parameterized.parameters(
      (r // m, m)
      for m in (1, 2, 4, 8, 16)
      for r in (1, 2, 4, 8, 16, 32, 64)
      if r % m == 0
  )
  def test_manual_dma_reshape_tc(self, n, m):
    if not self.INTERPRET and not jtu.is_device_tpu_at_least(4):
      self.skipTest('DMAs not supported on TPU generations <= 3')

    def kernel(x_hbm, y_hbm):
      @functools.partial(
          pl.run_scoped,
          sem=pltpu.SemaphoreType.DMA,
          vmem_buf=pltpu.VMEM((n, m, 256), jnp.float32),
      )
      def body(sem, vmem_buf):
        vmem_reshaped = vmem_buf.reshape(n * m, 256)
        pltpu.async_copy(x_hbm, vmem_reshaped, sem).wait()
        pltpu.async_copy(vmem_reshaped, y_hbm, sem).wait()

    x = np.random.uniform(size=(n * m, 256)).astype(np.float32)
    out = self.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((n * m, 256), jnp.float32),
    )(x)
    np.testing.assert_array_equal(out, x)

  @parameterized.parameters('fori_loop', 'run_scoped')
  def test_aliased_output_write_with_input_read_in_nested_scope(self, scope):
    # Reads the aliased input only inside a nested scope (a loop body or a
    # run_scoped) and writes the aliased output. Regression test for the HLO
    # interpreter, which used to discard the output writes in this case.
    if not self.INTERPRET and not jtu.is_device_tpu_at_least(4):
      self.skipTest('DMAs not supported on TPU generations <= 3')

    def kernel(x_hbm_ref, o_hbm_ref, vmem_ref, sem):
      i = pl.program_id(0)
      if scope == 'fori_loop':
        def body(_, carry):
          pltpu.async_copy(x_hbm_ref.at[i], vmem_ref, sem).wait()
          return carry
        lax.fori_loop(0, 1, body, None)
      else:
        pltpu.sync_copy(x_hbm_ref.at[i], vmem_ref)
      vmem_ref[...] += 1
      pltpu.async_copy(vmem_ref, o_hbm_ref.at[i], sem).wait()

    x = jnp.arange(2 * 8 * 128, dtype=jnp.int32).reshape((2, 8, 128))
    y = self.pallas_call(
        kernel,
        grid=(2,),
        in_specs=[pl.BlockSpec(memory_space=pl.ANY)],
        out_specs=pl.BlockSpec(memory_space=pl.ANY),
        out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
        scratch_shapes=[
            pltpu.VMEM((8, 128), jnp.int32),
            pltpu.SemaphoreType.DMA,
        ],
        input_output_aliases={0: 0},
    )(x)
    np.testing.assert_array_equal(y, x + 1)

  @parameterized.parameters(1, 2, 3, 5, 8)
  def test_switch(self, num_branches):
    def kernel(idx_ref, x_ref, o_ref):
      branches = [lambda x, i=i: x + jnp.float32(i) for i in range(num_branches)]
      o_ref[...] = lax.switch(idx_ref[0], branches, x_ref[...])

    f = jax.jit(
        self.pallas_call(
            kernel,
            in_specs=[
                pl.BlockSpec(memory_space=pltpu.SMEM),
                pl.BlockSpec(memory_space=pltpu.VMEM),
            ],
            out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
            out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
        )
    )
    x = jnp.zeros((8, 128), jnp.float32)
    for index in range(-2, num_branches + 2):
      out = f(jnp.array([index], jnp.int32), x)
      expected = np.clip(index, 0, num_branches - 1)
      np.testing.assert_array_equal(
          out, np.full((8, 128), expected), err_msg=f'{index=}'
      )


class MiscellaneousInterpretTest(MiscellaneousTest):
  INTERPRET: bool = True

  def test_async_copy_slice(self):
    # https://github.com/jax-ml/jax/issues/33260
    def kernel(o):
      @functools.partial(pl.run_scoped,
                         sem=pltpu.SemaphoreType.DMA,
                         x=pltpu.VMEM((1,), jnp.float32))
      def _(sem, x):
        x[...] = jnp.ones_like(x)
        @functools.partial(pl.run_scoped,
                           y=pltpu.VMEM((1, 1,), jnp.float32))
        def _(y):
          pltpu.async_copy(x, y.at[0], sem).wait()
          o[...] = y[0]

    result = pl.pallas_call(kernel, out_shape=jax.ShapeDtypeStruct(
      (1,), jnp.float32), interpret=True)()
    np.testing.assert_array_equal(result, np.ones((1,), dtype=jnp.float32))

  @parameterized.product(explicit_memory_space=[True, False])
  def test_kernel_in_scan(self, explicit_memory_space):
    shape = (8, 128)
    mesh = pltpu.TensorCoreMesh(axis_name='tc', num_cores=1)

    @pl.kernel(
        out_type=pltpu.VMEM(shape, jnp.float32) @ mesh,
        mesh=mesh,
        interpret=True,
    )
    def init(o_ref):
      o_ref[...] = jnp.zeros(shape, jnp.float32)

    @pl.kernel(mesh=mesh, interpret=True)
    def update(x_ref):
      x_ref[...] += 1.0

    @jax.jit
    def run():
      ref = jax.new_ref(
          init(),
          memory_space=pltpu.VMEM @ mesh if explicit_memory_space else None,
      )

      def body(c, _):
        update(ref)
        return c, None

      jax.lax.scan(body, 0, length=4)
      return jax.freeze(ref)

    jaxpr = jax.make_jaxpr(run)()
    self.assertEqual(
        jaxpr.out_avals[0].memory_space, jax._src.core.MemorySpace.Device
    )
    np.testing.assert_array_equal(run(), np.full(shape, 4.0))


class EmitPipelineTest(ptu.PallasTPUTest):

  @parameterized.product(
    tile_major=(1, 2, 4, 8,),
    dtype=[jnp.int32, jnp.int16, jnp.int8]
  )
  def test_emit_pipeline_small_window(self, tile_major, dtype):
    if not jtu.is_device_tpu_at_least(4) and tile_major == 1:
      expected_error = jax.errors.JaxRuntimeError
      expect_ctx = self.assertRaisesRegex(
          expected_error,
          'The contiguous inner slice in the DMA transfer',
      )
    else:
      expect_ctx = contextlib.nullcontext()

    tile_major *= 32 // jnp.iinfo(dtype).bits

    def kernel(x_ref, y_ref, o_ref):
      def body(step, x_vmem, y_vmem, o_vmem):
        del step  # Unused.
        o_vmem[...] = (x_vmem[...].astype(jnp.int32) + y_vmem[...].astype(jnp.int32)).astype(dtype)

      pltpu.emit_pipeline(
          body,
          grid=(128 // tile_major, 2),
          in_specs=(
              pl.BlockSpec((tile_major, 128), lambda i, j: (i, j)),
              pl.BlockSpec((tile_major, 128), lambda i, j: (i, j)),
          ),
          out_specs=pl.BlockSpec((tile_major, 128), lambda i, j: (i, j)),
          _explicit_indices=True,
      )(x_ref, y_ref, o_ref)

    x = jax.random.randint(jax.random.key(1234), (128, 256,), -40, 40, dtype=dtype)
    y = jax.random.randint(jax.random.key(2345), (128, 256,), -40, 40, dtype=dtype)
    with expect_ctx:
      out = self.pallas_call(
          kernel,
          out_shape=jax.ShapeDtypeStruct((128, 256), dtype),
          in_specs=[pl.BlockSpec(memory_space=pl.ANY)] * 2,
          out_specs=pl.BlockSpec(memory_space=pl.ANY),
      )(x, y)
      np.testing.assert_array_equal(out, x + y)

  @parameterized.product(
      use_primitive=[False, True],
      no_pipelining=[False, True],
  )
  def test_emit_pipeline_multicore_no_pipelining(
      self, use_primitive, no_pipelining
  ):
    if not self.INTERPRET and not jtu.is_device_tpu_at_least(4):
      self.skipTest('Only works on TPU v4+')
    with config.use_emit_pipeline_primitive(use_primitive):
      def pipeline_body(step, x_ref, o_ref):
        del step  # Unused.
        o_ref[...] = x_ref[...] + 1.0

      @pl.kernel(
          out_type=jax.ShapeDtypeStruct((4 * 8, 128), jnp.float32),
          mesh=pltpu.TensorCoreMesh(axis_name='core'),
          interpret=self.INTERPRET,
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


class PallasHloNamesTest(ptu.PallasTPUTest):

  def test_custom_call_name(self):
    def kernel(x_ref, o_ref):
      o_ref[...] = x_ref[...]

    x = jnp.zeros((8, 128), dtype=jnp.float32)

    @jax.jit
    def f(x):
      return self.pallas_call(
          kernel, out_shape=jax.typeof(x), name='my_copy_kernel'
      )(x)

    hlo = f.lower(x).compile().as_text()
    self.assertRegex(hlo, r'%my_copy_kernel\.\d+ = .* custom-call')

  def test_parameter_names(self):
    def kernel(x_ref, y_ref, o_ref):
      o_ref[...] = x_ref[...] + y_ref[...]

    x = y = jnp.zeros((8, 128), dtype=jnp.float32)

    @jax.jit
    def f(x, y):
      return self.pallas_call(kernel, out_shape=jax.typeof(x))(x, y)

    hlo = f.lower(x, y).compile().as_text()
    self.assertRegex(hlo, r'%x_ref\.\d+ = .* parameter\(0\)')
    self.assertRegex(hlo, r'%y_ref\.\d+ = .* parameter\(1\)')

  def test_parameter_names_with_grid(self):
    def kernel(x_ref, o_ref):
      o_ref[...] = x_ref[...]

    x = jnp.zeros((16, 128), dtype=jnp.float32)

    @jax.jit
    def f(x):
      return self.pallas_call(
          kernel,
          grid=(2,),
          in_specs=[pl.BlockSpec((8, 128), lambda i: (i, 0))],
          out_specs=pl.BlockSpec((8, 128), lambda i: (i, 0)),
          out_shape=jax.typeof(x),
      )(x)

    hlo = f.lower(x).compile().as_text()
    self.assertRegex(hlo, r'%x_ref\.\d+ = .* parameter\(0\)')

  def test_parameter_names_dynamic_grid(self):
    def kernel(x_ref, o_ref):
      o_ref[...] = x_ref[...]

    x = jnp.zeros((8, 128), dtype=jnp.float32)

    @jax.jit
    def f(x, steps):
      return self.pallas_call(
          kernel,
          grid=(steps,),
          in_specs=[pl.BlockSpec((8, 128), lambda i: (0, 0))],
          out_specs=pl.BlockSpec((8, 128), lambda i: (0, 0)),
          out_shape=jax.typeof(x),
      )(x)

    hlo = f.lower(x, jnp.int32(2)).compile().as_text()
    self.assertRegex(hlo, r'%x_ref\.\d+ = .* parameter\(0\)')
    self.assertRegex(hlo, r'%copy[.\d]* = .* copy')  # Grid bound.

  def test_parameter_names_mixed_static_dynamic_grid(self):
    def kernel(x_ref, y_ref, o_ref):
      o_ref[...] = x_ref[...] + y_ref[...]

    x = y = jnp.zeros((8, 128), dtype=jnp.float32)

    @jax.jit
    def f(x, y, steps):
      return self.pallas_call(
          kernel,
          grid=(steps, 2),
          in_specs=[
              pl.BlockSpec((8, 128), lambda i, j: (0, 0)),
              pl.BlockSpec((8, 128), lambda i, j: (0, 0)),
          ],
          out_specs=pl.BlockSpec((8, 128), lambda i, j: (0, 0)),
          out_shape=jax.typeof(x),
      )(x, y)

    hlo = f.lower(x, y, jnp.int32(3)).compile().as_text()
    self.assertRegex(hlo, r'%x_ref\.\d+ = .* parameter\(0\)')
    self.assertRegex(hlo, r'%y_ref\.\d+ = .* parameter\(1\)')
    self.assertRegex(hlo, r'%copy[.\d]* = .* copy')  # Grid bound.

  def test_parameter_names_computed_operands(self):
    def kernel(x_ref, y_ref, o_ref):
      o_ref[...] = x_ref[...] + y_ref[...]

    x = y = jnp.zeros((8, 128), dtype=jnp.float32)

    @jax.jit
    def f(x, y):
      return self.pallas_call(kernel, out_shape=jax.typeof(x))(x + x, y + y)

    hlo = f.lower(x, y).compile().as_text()
    self.assertRegex(hlo, r'%add[.\d]*\.x_ref[.\d]* = .* add')
    self.assertRegex(hlo, r'%add[.\d]*\.y_ref[.\d]* = .* add')

  def test_parameter_names_shared(self):
    def kernel(x_ref, o_ref):
      o_ref[...] = x_ref[...]

    x = jnp.zeros((8, 128), dtype=jnp.float32)

    @jax.jit
    def f(x):
      computed = x + x
      a = self.pallas_call(kernel, out_shape=jax.typeof(x))(computed)
      b = self.pallas_call(kernel, out_shape=jax.typeof(x))(computed)
      return a + b

    hlo = f.lower(x).compile().as_text()
    # The computed operand should have exactly one .x_ref suffix, instead
    # of a repeated suffix like .x_ref.x_ref.
    self.assertRegex(hlo, r'%add[.\d]*\.x_ref[.\d]* = .* add')

  def test_parameter_names_pytree(self):
    class Foo(NamedTuple):
      bar: dict[str, Any]

    def kernel(foo_ref, o_ref):
      o_ref[...] = foo_ref.bar['y'][...]

    x = jnp.zeros((8, 128), dtype=jnp.float32)

    @jax.jit
    def f(x):
      foo = Foo(bar={'y': x + x})
      a = self.pallas_call(kernel, out_shape=jax.typeof(x))(foo)
      b = self.pallas_call(kernel, out_shape=jax.typeof(x))(foo)
      return a + b

    hlo = f.lower(x).compile().as_text()
    self.assertRegex(
        hlo, r'%add[.\d]*\.foo_ref_bar__y__[.\d]* = .* add'
    )


class MosaicLoweringForLoopTest(jtu.JaxTestCase):

  @jtu.thread_unsafe_test()
  def test_fori_loop_dynamic_unroll_1_skips_remainder_loop(self):
    def kernel(n_ref, x_ref, y_ref):
      y_ref[...] = x_ref[...]

      def body(i, _):
        y_ref[...] += i

      lax.fori_loop(1, n_ref[0] + 2, body, None, unroll=1)

    f = pl.pallas_call(
        kernel,
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.SMEM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
        ],
        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
        out_shape=jax.ShapeDtypeStruct((8, 128), jnp.int32),
        debug=True,
    )
    with jtu.capture_stdout() as get_output:
      pl.lower_as_mlir(
          f,
          jax.ShapeDtypeStruct((1,), jnp.int32),
          jax.ShapeDtypeStruct((8, 128), jnp.int32),
          platforms=['tpu'],
      )

    self.assertEqual(get_output().count('scf.for'), 1)

  def test_kernel_captures_pinned_ref(self):
    # https://github.com/jax-ml/jax/issues/41847
    def f(x):
      ref = jax.new_ref(x, memory_space=pltpu.VMEM, pin=True)

      @pl.kernel(mesh=pltpu.TensorCoreMesh(axis_name='core', num_cores=1))
      def kernel():
        ref[...] += 1

      kernel()
      return jax.freeze(ref)

    x = jax.ShapeDtypeStruct((8, 128), jnp.float32)
    jax.jit(f).trace(x).lower(lowering_platforms=('tpu',))

  def test_fori_loop_literal_bool_carry(self):
    # Returning a literal bool exercises `ir_constant` without an explicit type.
    def kernel(out_ref):
      carry = lax.fori_loop(0, 2, lambda _, __: False, False)
      out_ref[...] = jnp.full(out_ref.shape, carry, out_ref.dtype)

    f = pl.pallas_call(
        kernel, out_shape=jax.ShapeDtypeStruct((8, 128), jnp.int32)
    )
    pl.lower_as_mlir(f, platforms=['tpu'])


class PallasKernelMetadataTest(ptu.PallasTPUTest):

  @parameterized.parameters(
      (dict(foo='bar'),),
      (dict(foo='afjafo'),),
      (dict(problem_info=json.dumps(dict(tiling_info=dict(bm=128, bk=128)))),),
  )
  def test_metadata_is_preserved(self, metadata):

    def kernel(x_ref, y_ref, out_ref):
      out_ref[...] = x_ref[...] + y_ref[...]

    x = jnp.arange(1024, dtype=jnp.float32).reshape((8, 128))
    y = jnp.arange(1024, dtype=jnp.float32).reshape((8, 128))

    @jax.jit
    def f(x, y):
      return self.pallas_call(
          kernel,
          out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
          metadata=metadata,
      )(x, y)

    hlo = f.lower(x, y).compile().as_text()
    self.assertIn(
        json.dumps(metadata, sort_keys=True, indent=0, separators=(',', ':')),
        hlo,
    )


class MosaicLoweringCacheTest(jtu.JaxTestCase):

  def test_pjit_lowering_cache_hit(self):
    @jax.jit
    def helper(x):
      return x + pl.program_id(0), -x

    def kernel(x_ref, y_ref):
      a, b = helper(x_ref[...])
      c, d = helper(a + b)
      y_ref[...] = c + d

    x = jax.ShapeDtypeStruct((8, 128), jnp.int32)
    f1 = pl.pallas_call(kernel, out_shape=x, grid=(2,))
    f2 = pl.pallas_call(kernel, out_shape=x, grid=(2,))
    with _count_pjit_lowerings() as count:
      jax.jit(lambda x: f1(x) + f2(x)).trace(x).lower(
          lowering_platforms=('tpu',)
      )
    self.assertEqual(count(), 1)

  def test_pjit_vmem_empty_ref_cached(self):
    @jax.jit
    def helper(x):
      buf = jax.empty_ref(jax.typeof(x), memory_space=pltpu.VMEM)
      buf[...] = x + 1
      return buf[...]

    def kernel(x_ref, y_ref):
      y_ref[...] = helper(helper(x_ref[...]))

    x = jax.ShapeDtypeStruct((8, 128), jnp.int32)
    f = pl.pallas_call(kernel, out_shape=x, grid=(2,), debug=True)
    with jtu.capture_stdout() as get_output, _count_pjit_lowerings() as count:
      jax.jit(f).trace(x).lower(lowering_platforms=('tpu',))
    self.assertEqual(count(), 1)
    self.assertEqual(get_output().count('memref.alloca'), 2)

  @parameterized.named_parameters(
      ('nested_cacheable_jit', lambda x: jax.jit(lax.neg)(x), 2),
      (
          'nested_uncacheable_jit',
          lambda x: jax.jit(
              lambda y: lax.fori_loop(0, 2, lambda _, s: s + 1, y)
          )(x),
          4,
      ),
      (
          'nested_cacheable_eval_jaxpr',
          lambda x: jax.jit(lambda y: y + pl.program_id(0)).trace(x)(x),
          1,
      ),
      (
          'nested_uncacheable_eval_jaxpr',
          lambda x: jax.jit(
              lambda y: lax.fori_loop(0, 2, lambda _, s: s + 1, y)
          ).trace(x)(x),
          2,
      ),
  )
  def test_pjit_helper_cacheability(self, body_fn, expected_lowerings):
    helper = jax.jit(body_fn)

    def kernel(x_ref, y_ref):
      y_ref[...] = helper(helper(x_ref[...]))

    x = jax.ShapeDtypeStruct((8, 128), jnp.int32)
    f = pl.pallas_call(kernel, out_shape=x, grid=(2,))
    with _count_pjit_lowerings() as count:
      jax.jit(f).trace(x).lower(lowering_platforms=('tpu',))
    self.assertEqual(count(), expected_lowerings)

  def test_pjit_acc_empty_ref_allocates_per_call(self):
    @jax.jit
    def alloc_acc(x):
      acc = jax.empty_ref(jax.typeof(x), memory_space=pltpu.ACC(0))
      pltpu.matmul_acc_lhs(acc, x)
      return pltpu.matmul_pop(acc)

    tpu7x = jax.sharding.AbstractDevice(
        device_kind='TPU7x', num_cores=1, platform='tpu'
    )
    with jax.sharding.use_abstract_mesh(
        jax.sharding.AbstractMesh((), (), abstract_device=tpu7x)
    ):
      info = tpu_info.get_tpu_info()
      x = jax.ShapeDtypeStruct(
          (info.num_accumulators * info.num_sublanes, info.mxu_column_size),
          jnp.float32,
      )

      for fn in (alloc_acc, alloc_acc.trace(x)):

        def single_call_kernel(x_ref, y_ref, fn=fn):
          y_ref[...] = fn(x_ref[...])

        def double_call_kernel(x_ref, y_ref, fn=fn):
          @pl.run_scoped
          def _():
            y_ref[...] = fn(fn(x_ref[...]))

        jax.jit(pl.pallas_call(single_call_kernel, out_shape=x)).trace(x).lower(
            lowering_platforms=('tpu',)
        )
        with self.assertRaisesRegex(ValueError, 'Accumulator space overflow'):
          jax.jit(pl.pallas_call(double_call_kernel, out_shape=x)).trace(
              x
          ).lower(lowering_platforms=('tpu',))


class ExplicitMXUTest(jtu.JaxTestCase):

  def setUp(self):
    super().setUp()
    if not jtu.is_device_tpu_at_least(5):
      self.skipTest('TPU v5e+ required for this test.')

  @parameterized.named_parameters(
      ('f32', jnp.float32, False),
      ('bf16', jnp.bfloat16, False),
      ('f8_e4m3fn', jnp.float8_e4m3fn, False),
      ('f8_e5m2', jnp.float8_e5m2, False),
      ('bf16_transpose', jnp.bfloat16, True),
      ('f32_transpose', jnp.float32, True),
  )
  def test_basic(self, dtype, transpose):
    if not jtu.is_device_tpu_at_least(7):
      expect_ctx = self.assertRaisesRegex(
          ValueError, 'Accumulators are not available on TPU'
      )
    else:
      expect_ctx = contextlib.nullcontext()

    m = 128 + 64
    k = n = 256
    generator = np.random.default_rng(1234)
    x = generator.normal(size=(m, k)).astype(dtype)
    if transpose:
      y = generator.normal(size=(n, k)).astype(dtype)
    else:
      y = generator.normal(size=(k, n)).astype(dtype)

    def matmul_kernel(x_ref, y_ref, o_ref):
      acc = jax.empty_ref(jax.ShapeDtypeStruct((m, n), jnp.float32),
                          memory_space=pltpu.ACC(0))
      pltpu.matmul_push_rhs(
          y_ref[...], mxu_index=0, staging_register=0, transpose=transpose
      )
      pltpu.matmul_acc_lhs(acc, lhs=x_ref[...], load_staged_rhs=0)
      o_ref[...] = pltpu.matmul_pop(acc)
    matmul = pl.pallas_call(
        matmul_kernel, out_shape=jax.ShapeDtypeStruct((m, n), jnp.float32),
    )

    def matmul_ref_kernel(x_ref, y_ref, o_ref):
      rhs = y_ref[...]
      if transpose:
        rhs = rhs.T
      o_ref[...] = jnp.matmul(
          x_ref[...], rhs, preferred_element_type=jnp.float32
      )

    with expect_ctx:
      matmul_ref = pl.pallas_call(
          matmul_ref_kernel,
          out_shape=jax.ShapeDtypeStruct((m, n), jnp.float32),
      )

      out = matmul(x, y).block_until_ready()
      out_ref = matmul_ref(x, y).block_until_ready()
      np.testing.assert_array_equal(out, out_ref)

  def test_traced_acc_helper_no_offset_aliasing(self):
    if not jtu.is_device_tpu_at_least(7):
      self.skipTest('TPU generation too old')

    lhs_spec = jax.ShapeDtypeStruct((32, 256), jnp.bfloat16)
    rhs_spec = jax.ShapeDtypeStruct((256, 256), jnp.bfloat16)
    out_spec = jax.ShapeDtypeStruct((32, 256), jnp.float32)

    def dot(lhs, rhs):
      def body(acc):
        pltpu.matmul_push_rhs(rhs, mxu_index=0, staging_register=0)
        pltpu.matmul_acc_lhs(acc, lhs=lhs, load_staged_rhs=0)
        return pltpu.matmul_pop(acc)

      return pl.run_scoped(body, pltpu.ACC(0)(out_spec.shape, out_spec.dtype))

    traced_dot = jax.jit(dot).trace(lhs_spec, rhs_spec)

    def kernel(lhs_ref, rhs_ref, first_ref, diff_ref):
      lhs, rhs = lhs_ref[...], rhs_ref[...]
      first_ref[...] = traced_dot(lhs, rhs)

      def with_outer(outer_acc):
        pltpu.matmul_push_rhs(rhs, mxu_index=0, staging_register=0)
        pltpu.matmul_acc_lhs(outer_acc, lhs=lhs, load_staged_rhs=0)
        inner = traced_dot(lhs, rhs)
        return pltpu.matmul_pop(outer_acc) - inner

      diff_ref[...] = pl.run_scoped(
          with_outer, pltpu.ACC(0)(out_spec.shape, out_spec.dtype)
      )

    lhs = jnp.ones(lhs_spec.shape, lhs_spec.dtype)
    rhs = jnp.ones(rhs_spec.shape, rhs_spec.dtype)
    first, diff = pl.pallas_call(kernel, out_shape=(out_spec, out_spec))(
        lhs, rhs
    )
    np.testing.assert_array_equal(first, jnp.full(out_spec.shape, 256.0))
    np.testing.assert_array_equal(diff, jnp.zeros(out_spec.shape))

  @parameterized.named_parameters(
      ('f32', jnp.float32, False),
      ('bf16', jnp.bfloat16, False),
      ('f8_e5m2', jnp.float8_e5m2, False),
      ('int8', jnp.int8, False),
      ('int4', jnp.int4, False),
      ('bf16_transpose', jnp.bfloat16, True),
      ('f32_transpose', jnp.float32, True),
      ('int8_transpose', jnp.int8, True),
      ('int4_transpose', jnp.int4, True),
  )
  def test_fifo(self, dtype, transpose):
    if jtu.is_device_tpu_at_least(7):
      if jnp.issubdtype(dtype, jnp.integer):
        self.skipTest('Test not relevant for TPU v7 and above.')
      expect_ctx = self.assertRaisesRegex(
          error_handling.MosaicError,
          'MatmulLhsFifoOp not supported on TPU generations >= 7',
      )
    else:
      expect_ctx = contextlib.nullcontext()

    m, k, n = 256, 512, 512
    w_m, w_n = 128, 256
    m1 = m2 = pltpu.get_tpu_info().mxu_column_size
    sublanes = pltpu.get_tpu_info().num_sublanes
    dtype_bitwidth = jax.dtypes.itemsize_bits(dtype)
    packing = 32 // dtype_bitwidth
    num_rows = sublanes * packing
    if dtype_bitwidth < 8:
      k *= 2
      m1 *= 2
      num_rows //= 2
    k_iters = k // m1
    n_iters = w_n // m2

    generator = np.random.default_rng(1234)
    y_shape = (n, k) if transpose else (k, n)
    if jnp.issubdtype(dtype, jnp.integer):
      x = generator.integers(jnp.iinfo(dtype).max, size=(m, k)).astype(dtype)
      y = generator.integers(jnp.iinfo(dtype).max, size=y_shape).astype(dtype)
      out_type = jnp.int32
    else:
      x = generator.normal(size=(m, k)).astype(dtype)
      y = generator.normal(size=y_shape).astype(dtype)
      out_type = jnp.float32

    def matmul_kernel(x_ref, y_ref, o_ref):
      o_ref[...] = jnp.zeros_like(o_ref[...])
      for i in range(n_iters):
        for j in range(k_iters):
          if transpose:
            rhs = y_ref[i * m2 : (i + 1) * m2, j * m1 : (j + 1) * m1]
          else:
            rhs = y_ref[j * m1 : (j + 1) * m1, i * m2 : (i + 1) * m2]
          pltpu.matmul_push_rhs(
              rhs,
              mxu_index=0,
              staging_register=0,
              transpose=transpose,
          )
          for l in range(w_m // num_rows):
            load_staged_rhs = 0 if l == 0 else None
            pltpu.matmul_lhs_fifo(
                lhs=x_ref[
                    l * num_rows : (l + 1) * num_rows, j * m1 : (j + 1) * m1
                ],
                mxu_index=0,
                load_staged_rhs=load_staged_rhs,
            )
            o_ref[
                l * num_rows : (l + 1) * num_rows, i * m2 : (i + 1) * m2
            ] += pltpu.matmul_pop_fifo(
                shape=(num_rows, m2), dtype=out_type, mxu_index=0
            )

    matmul = pl.pallas_call(
        matmul_kernel,
        grid=(m // w_m, n // w_n),
        in_specs=[
            pl.BlockSpec((w_m, k), lambda i, j: (i, 0)),
            pl.BlockSpec((w_n, k), lambda i, j: (j, 0))
            if transpose
            else pl.BlockSpec((k, w_n), lambda i, j: (0, j)),
        ],
        out_specs=pl.BlockSpec((w_m, w_n), lambda i, j: (i, j)),
        out_shape=jax.ShapeDtypeStruct((m, n), out_type),
    )

    with expect_ctx:
      out = matmul(x, y).block_until_ready()

      rhs = y.astype(out_type)
      if transpose:
        rhs = rhs.T
      out_ref = jnp.matmul(
          x.astype(out_type),
          rhs,
          preferred_element_type=out_type,
      )
      np.testing.assert_allclose(out, out_ref, atol=1e-3, rtol=1e-3)

  def test_fifo_underflow(self):
    if jtu.is_device_tpu_at_least(7):
      self.skipTest('Test not relevant for TPU v7 and above.')

    dtype = jnp.bfloat16
    m, k, n = 256, 512, 512
    w_m, w_k, w_n = 128, k, 256
    m1 = m2 = pltpu.get_tpu_info().mxu_column_size
    m_iters = w_m // 16
    k_iters = w_k // m1
    n_iters = w_n // m2

    generator = np.random.default_rng(1234)
    x = generator.normal(size=(m, k)).astype(dtype)
    y = generator.normal(size=(k, n)).astype(dtype)

    def matmul_kernel(x_ref, y_ref, o_ref):
      o_ref[...] = jnp.zeros_like(o_ref[...])
      for i in range(n_iters):
        for j in range(k_iters):
          pltpu.matmul_push_rhs(
              y_ref[j * m1 : (j + 1) * m1, i * m2 : (i + 1) * m2],
              mxu_index=0,
              staging_register=0,
              transpose=False,
          )
          for l in range(m_iters):
            load_staged_rhs = 0 if l == 0 else None
            pltpu.matmul_lhs_fifo(
                lhs=x_ref[l * 16 : (l + 1) * 16, j * m1 : (j + 1) * m1],
                mxu_index=0,
                load_staged_rhs=load_staged_rhs,
            )
            # Simulate bug where too many entries are popped.
            for _ in range(2):
              o_ref[
                  l * 16 : (l + 1) * 16, i * m2 : (i + 1) * m2
              ] += pltpu.matmul_pop_fifo(
                  shape=(16, m2), dtype=jnp.float32, mxu_index=0
              )

    matmul = pl.pallas_call(
        matmul_kernel,
        grid=(m // w_m, n // w_n),
        in_specs=[
            pl.BlockSpec((w_m, k), lambda i, j: (i, 0)),
            pl.BlockSpec((k, w_n), lambda i, j: (0, j)),
        ],
        out_specs=pl.BlockSpec((w_m, w_n), lambda i, j: (i, j)),
        out_shape=jax.ShapeDtypeStruct((m, n), jnp.float32),
    )

    expect_ctx = self.assertRaisesRegex(
        jax.errors.JaxRuntimeError,
        'Cannot schedule FIFO pop instruction when the FIFO is empty',
    )
    with expect_ctx:
      matmul(x, y).block_until_ready()

  def test_fifo_overflow(self):
    if jtu.is_device_tpu_at_least(7):
      self.skipTest('Test not relevant for TPU v7 and above.')

    dtype = jnp.bfloat16
    m, k, n = 512, 512, 512
    w_m, w_k, w_n = 512, k, 256
    m1 = m2 = pltpu.get_tpu_info().mxu_column_size
    m_iters = w_m // 16
    k_iters = w_k // m1
    n_iters = w_n // m2

    generator = np.random.default_rng(1234)
    x = generator.normal(size=(m, k)).astype(dtype)
    y = generator.normal(size=(k, n)).astype(dtype)

    def matmul_kernel(x_ref, y_ref, o_ref):
      o_ref[...] = jnp.zeros_like(o_ref[...])
      for i in range(n_iters):
        for j in range(k_iters):
          pltpu.matmul_push_rhs(
              y_ref[j * m1 : (j + 1) * m1, i * m2 : (i + 1) * m2],
              mxu_index=0,
              staging_register=0,
              transpose=False,
          )
          # Do all of the pushes before any pops to cause an overflow.
          for l in range(m_iters):
            load_staged_rhs = 0 if l == 0 else None
            pltpu.matmul_lhs_fifo(
                lhs=x_ref[l * 16 : (l + 1) * 16, j * m1 : (j + 1) * m1],
                mxu_index=0,
                load_staged_rhs=load_staged_rhs,
            )
          for l in range(m_iters):
            o_ref[
                l * 16 : (l + 1) * 16, i * m2 : (i + 1) * m2
            ] += pltpu.matmul_pop_fifo(
                shape=(16, m2), dtype=jnp.float32, mxu_index=0
            )

    matmul = pl.pallas_call(
        matmul_kernel,
        grid=(m // w_m, n // w_n),
        in_specs=[
            pl.BlockSpec((w_m, k), lambda i, j: (i, 0)),
            pl.BlockSpec((k, w_n), lambda i, j: (0, j)),
        ],
        out_specs=pl.BlockSpec((w_m, w_n), lambda i, j: (i, j)),
        out_shape=jax.ShapeDtypeStruct((m, n), jnp.float32),
    )

    expect_ctx = self.assertRaisesRegex(
        jax.errors.JaxRuntimeError,
        'Cannot schedule FIFO push instruction when the FIFO is full',
    )
    with expect_ctx:
      matmul(x, y).block_until_ready()

  def test_two_mxus(self):
    if not jtu.is_device_tpu_at_least(7):
      self.skipTest('TPU generation too old')

    dtype = jnp.bfloat16
    m = k = n = 256
    generator = np.random.default_rng(1234)
    x = generator.normal(size=(m, k)).astype(dtype)
    y0 = generator.normal(size=(k, n)).astype(dtype)
    y1 = generator.normal(size=(k, n)).astype(dtype)

    def matmul_kernel(x_ref, y0_ref, y1_ref, o0_ref, o1_ref):
      acc0 = jax.empty_ref(jax.ShapeDtypeStruct((m, n), jnp.float32),
                           memory_space=pltpu.ACC(0))
      acc1 = jax.empty_ref(jax.ShapeDtypeStruct((m, n), jnp.float32),
                           memory_space=pltpu.ACC(1))
      pltpu.matmul_push_rhs(
          y0_ref[...], mxu_index=0, staging_register=0
      )
      pltpu.matmul_push_rhs(
          y1_ref[...], mxu_index=1, staging_register=0
      )
      pltpu.matmul_acc_lhs(acc0, lhs=x_ref[...], load_staged_rhs=0)
      pltpu.matmul_acc_lhs(acc1, lhs=x_ref[...], load_staged_rhs=0)
      o0_ref[...] = pltpu.matmul_pop(acc0)
      o1_ref[...] = pltpu.matmul_pop(acc1)

    matmul = pl.pallas_call(
        matmul_kernel,
        out_shape=(
            jax.ShapeDtypeStruct((m, n), jnp.float32),
            jax.ShapeDtypeStruct((m, n), jnp.float32),
        ),
    )

    out0, out1 = matmul(x, y0, y1)

    out0_ref = jnp.matmul(
        x.astype(jnp.float32),
        y0.astype(jnp.float32),
        preferred_element_type=jnp.float32,
    )
    out1_ref = jnp.matmul(
        x.astype(jnp.float32),
        y1.astype(jnp.float32),
        preferred_element_type=jnp.float32,
    )
    np.testing.assert_allclose(out0, out0_ref, atol=1e-3, rtol=1e-3)
    np.testing.assert_allclose(out1, out1_ref, atol=1e-3, rtol=1e-3)

  def test_matmul_kernel(self):
    if not jtu.is_device_tpu_at_least(7):
      self.skipTest('TPU generation too old')

    dtype = jnp.bfloat16
    m = n = k = 4096
    generator = np.random.default_rng(1234)
    x = generator.normal(size=(m, k)).astype(dtype)
    y = generator.normal(size=(k, n)).astype(dtype)

    def matmul_kernel(x_ref, y_ref, o_ref):
      def _next_index(indices, grid):
        out = []
        carry: bool | jax.Array = True
        for (i, g) in reversed(list(zip(indices, grid, strict=True))):
          inc = jax.lax.select(carry, i + 1, i)
          carry = inc == g
          out.append(jax.lax.select(carry, 0, inc))
        return tuple(
            0 if isinstance(g, int) and g == 1 else i
            for i, g in zip(tuple(reversed(out)), grid, strict=True)
        )

      mem_block_m = 2048
      mem_block_n = 512
      mem_block_k = 4096
      assert m % mem_block_m == 0
      assert n % mem_block_n == 0
      assert k % mem_block_k == 0

      compute_block_m = compute_block_n = compute_block_k = 256
      mxu_count = tpu_info.get_tpu_info().num_mxus

      # TODO(bchetioui): clean up by supporting transforms on accumulators.
      buffers = [
          [jax.empty_ref(
              jax.ShapeDtypeStruct((compute_block_m, compute_block_n), jnp.float32),
              memory_space=pltpu.ACC(mxu_id))
          ] * 2
          for mxu_id in range(mxu_count)
      ]
      def memory_body(step, x_vmem, y_vmem, o_vmem):
        compute_mn_grid = (
            mem_block_m // (mxu_count * compute_block_m),
            mem_block_n // compute_block_n,
        )
        compute_k_steps = mem_block_k // compute_block_k

        def lhs_slice(mi, _, ki):
          mxu_compute_block_m = mxu_count * compute_block_m
          return (
              pl.ds(mi * mxu_compute_block_m, mxu_compute_block_m),
              pl.ds(ki * compute_block_k, compute_block_k),
          )
        def rhs_slice(_, ni, ki):
          return (
              pl.ds(ki * compute_block_k, compute_block_k),
              pl.ds(ni * compute_block_n, compute_block_n),
          )
        def out_slice(mi, ni):
          mxu_compute_block_m = mxu_count * compute_block_m
          return (
              pl.ds(mi * mxu_compute_block_m, mxu_compute_block_m),
              pl.ds(ni * compute_block_n, compute_block_n),
          )

        for mxu in range(mxu_count):
          pltpu.matmul_push_rhs(
              rhs=y_vmem[rhs_slice(0, 0, 0)],
              staging_register=0,
              mxu_index=mxu,
          )
        # Zero the accumulator on the first step.
        accumulate = step.index[2] > 0

        def compute_body(i, mn_indices, push=True):
          pop_mi, pop_ni = mn_indices
          mi, ni = _next_index(mn_indices, compute_mn_grid)

          def body(pop_idx, mul_idx):
            assert pop_idx != mul_idx
            for mxu in range(mxu_count):
              pop_buffer = buffers[mxu][pop_idx]
              mxu_slice = pl.ds(mxu * compute_block_m, compute_block_m)
              o_vmem_slice = o_vmem.at[out_slice(pop_mi, pop_ni)].at[mxu_slice]
              prev_out = jnp.where(accumulate, o_vmem_slice[...], jnp.zeros_like(o_vmem_slice))
              o_vmem_slice[...] = prev_out + pltpu.matmul_pop(pop_buffer).astype(o_vmem.dtype)

            def steady_k(ki, push=True):
              lhs = x_vmem.at[lhs_slice(mi, ni, ki)]
              # We push the next m/n block if this is the last k.
              rhs_indices = _next_index(
                  (mi, ni, ki), (*compute_mn_grid, compute_k_steps)
              )
              rhs = y_vmem.at[rhs_slice(*rhs_indices)]
              for mxu in range(mxu_count):
                mxu_slice = pl.ds(mxu * compute_block_m, compute_block_m)
                mul_buffer = buffers[mxu][mul_idx]
                pltpu.matmul_acc_lhs(
                    mul_buffer, lhs=lhs[mxu_slice], load_staged_rhs=0
                )
                if push:
                  pltpu.matmul_push_rhs(rhs=rhs[...], staging_register=0, mxu_index=mxu)

            assert compute_k_steps >= 3
            steady_k(0, push=True)
            steady_k(1, push=True)
            if not push:
              pl.loop(2, compute_k_steps - 1)(steady_k)
              steady_k(compute_k_steps - 1, push=push)
            else:
              pl.loop(2, compute_k_steps)(steady_k)

          @pl.when(jax.lax.rem(i, 2) == 0)
          def _even():
            body(1, 0)
          @pl.when(jax.lax.rem(i, 2) != 0)
          def _odd():
            body(0, 1)

          return mi, ni

        final_indices = (compute_mn_grid[0] - 1, compute_mn_grid[1] - 1)
        last_indices = jax.lax.fori_loop(0, math.prod(compute_mn_grid) - 1, compute_body, final_indices)
        # TODO(apaszke): Add a way to push the RHS without a matmul.
        compute_body(math.prod(compute_mn_grid) - 1, last_indices, push=False)

        for mxu in range(mxu_count):
          mxu_slice = pl.ds(mxu * compute_block_m, compute_block_m)
          # TODO(apaszke): Accumulate in f32
          o_vmem_slice = o_vmem.at[out_slice(*final_indices)].at[mxu_slice]
          prev_out = jnp.where(accumulate, o_vmem_slice[...], jnp.zeros_like(o_vmem_slice))
          pop_buffer = buffers[mxu][int(math.prod(compute_mn_grid) % 2 == 0)]
          o_vmem_slice[...] = prev_out + pltpu.matmul_pop(pop_buffer).astype(o_vmem.dtype)

      mem_grid = (
          x.shape[0] // mem_block_m,
          y.shape[1] // mem_block_n,
          x.shape[1] // mem_block_k,
      )
      pltpu.emit_pipeline(
          memory_body,
          grid=mem_grid,
          in_specs=(
              pl.BlockSpec((mem_block_m, mem_block_k), lambda i, j, l: (i, l)),
              pl.BlockSpec((mem_block_k, mem_block_n), lambda i, j, l: (l, j)),
          ),
          out_specs=pl.BlockSpec((mem_block_m, mem_block_n), lambda i, j, l: (i, j)),
          _explicit_indices=True,
      )(x_ref, y_ref, o_ref)

    matmul = pl.pallas_call(
        matmul_kernel,
        out_shape=jax.ShapeDtypeStruct((x.shape[0], y.shape[1]), dtype),
        in_specs=[pl.BlockSpec(memory_space=pl.ANY)] * 2,
        out_specs=pl.BlockSpec(memory_space=pl.ANY),
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=60 * 1024 * 1024),
        name='matmul',
    )
    out = matmul(x, y).block_until_ready()
    out_ref = jnp.matmul(x, y).block_until_ready().astype(jnp.float32)
    np.testing.assert_allclose(out, out_ref, atol=1e-2, rtol=1e-2)

  @parameterized.named_parameters(
      ('unsupported_dtype', (8, 256), jnp.bfloat16, 0, r'float32 or int32'),
      ('too_large_mxu_id', (8, 256), jnp.float32, 1000, r'mxu_id must be in'),
      ('negative_mxu_id', (8, 256), jnp.float32, -1, r'mxu_id must be in'),
      ('invalid_minor_dim', (8, 128), jnp.float32, 0, r'minor dimension size'),
      ('invalid_major_dim_multiple', (3, 4, 256), jnp.float32, 0,
       r'product of the major dimensions must be a multiple of 8'),
  )
  def test_create_invalid_acc_raises(self, shape, dtype, mxu_id, msg):
    if not jtu.is_device_tpu_at_least(7):
      self.skipTest('TPU generation too old')
    with self.assertRaisesRegex(ValueError, msg):
      pltpu.ACC(mxu_id)(shape, dtype)

  def test_create_and_pop_empty_ref_acc(self):
    if not jtu.is_device_tpu_at_least(7):
      self.skipTest('TPU generation too old')
    shape = (8, 256)
    def kernel(out):
      acc = jax.empty_ref(jax.ShapeDtypeStruct(shape, jnp.float32),
                          memory_space=pltpu.ACC(0))
      out[...] = pltpu.matmul_pop(acc)
    out = pl.pallas_call(
        kernel, out_shape=jax.ShapeDtypeStruct(shape, jnp.float32)
    )()
    np.testing.assert_array_equal(out, 0)

  def test_loading_from_acc_raises(self):
    if not jtu.is_device_tpu_at_least(7):
      self.skipTest('TPU generation too old')
    shape = (8, 256)
    def kernel(out):
      acc = jax.empty_ref(jax.ShapeDtypeStruct(shape, jnp.float32),
                          memory_space=pltpu.ACC(0))
      out[...] = acc[...]
    with self.assertRaisesRegex(
        ValueError, 'Loading from an accumulator is not supported'
    ):
      pl.pallas_call(
          kernel, out_shape=jax.ShapeDtypeStruct(shape, jnp.float32)
      )()

  def test_storing_to_acc_raises(self):
    if not jtu.is_device_tpu_at_least(7):
      self.skipTest('TPU generation too old')
    shape = (8, 256)
    def kernel(out):
      acc = jax.empty_ref(jax.ShapeDtypeStruct(shape, jnp.float32),
                          memory_space=pltpu.ACC(0))
      acc[...] = jnp.full(shape, 1.0, jnp.float32)
      out[...] = pltpu.matmul_pop(acc)
    with self.assertRaisesRegex(
        ValueError, 'Storing into an accumulator is not supported'
    ):
      pl.pallas_call(
          kernel, out_shape=jax.ShapeDtypeStruct(shape, jnp.float32)
      )()

  def test_create_acc_out_of_bounds_raises(self):
    if not jtu.is_device_tpu_at_least(7):
      self.skipTest('TPU generation too old')
    info = tpu_info.get_tpu_info()
    b, m, n = info.num_accumulators, info.num_sublanes, info.mxu_column_size
    def kernel(out):
      # TODO(bchetioui): clean up to be 3D once reshape transform is supported.
      acc0 = jax.empty_ref(jax.ShapeDtypeStruct((b * m, n), jnp.float32),
                           memory_space=pltpu.ACC(0))
      acc1 = jax.empty_ref(jax.ShapeDtypeStruct((m, n), jnp.float32),
                           memory_space=pltpu.ACC(0))
      out[:b * m] = pltpu.matmul_pop(acc0)
      out[b * m:] = pltpu.matmul_pop(acc1)
    with self.assertRaisesRegex(
        ValueError, 'Accumulator space overflow'
    ):
      pl.pallas_call(
          kernel, out_shape=jax.ShapeDtypeStruct(((b + 1) * m, n), jnp.float32)
      )()

  def test_create_large_acc_on_distinct_mxus_succeeds(self):
    if not jtu.is_device_tpu_at_least(7):
      self.skipTest('TPU generation too old')
    info = tpu_info.get_tpu_info()
    b, m, n = info.num_accumulators, info.num_sublanes, info.mxu_column_size
    def kernel(out):
      acc0 = jax.empty_ref(jax.ShapeDtypeStruct((b * m, n), jnp.float32),
                           memory_space=pltpu.ACC(0))
      acc1 = jax.empty_ref(jax.ShapeDtypeStruct((b * m, n), jnp.float32),
                           memory_space=pltpu.ACC(1))
      out[:b * m] = pltpu.matmul_pop(acc0)
      out[b * m:] = pltpu.matmul_pop(acc1)
    out = pl.pallas_call(
        kernel, out_shape=jax.ShapeDtypeStruct((2 * b * m, n), jnp.float32)
    )()
    np.testing.assert_array_equal(out, 0)

  def test_create_large_acc_on_same_mxu_in_distinct_run_scoped_succeeds(self):
    if not jtu.is_device_tpu_at_least(7):
      self.skipTest('TPU generation too old')
    info = tpu_info.get_tpu_info()
    b, m, n = info.num_accumulators, info.num_sublanes, info.mxu_column_size
    def kernel(out):
      acc_ty = pltpu.ACC(0)((b * m, n), jnp.float32)
      def f(i, acc):
        out[i] = pltpu.matmul_pop(acc) + i
      pl.run_scoped(functools.partial(f, 0), acc_ty)
      pl.run_scoped(functools.partial(f, 1), acc_ty)

    out = pl.pallas_call(
        kernel, out_shape=jax.ShapeDtypeStruct((2, b * m, n), jnp.float32)
    )()
    np.testing.assert_array_equal(out[0], 0)
    np.testing.assert_array_equal(out[1], 1)

  def test_create_acc_out_of_bounds_in_run_scoped_fails(self):
    if not jtu.is_device_tpu_at_least(7):
      self.skipTest('TPU generation too old')
    info = tpu_info.get_tpu_info()
    b, m, n = info.num_accumulators, info.num_sublanes, info.mxu_column_size
    def kernel(out):
      acc_ty = pltpu.ACC(0)((b * m, n), jnp.float32)
      def f(acc0, acc1):
        out[0] = pltpu.matmul_pop(acc0)
        out[1] = pltpu.matmul_pop(acc1)
      pl.run_scoped(f, acc_ty, acc_ty)
    with self.assertRaisesRegex(
        ValueError, 'Accumulator space overflow'
    ):
      pl.pallas_call(
          kernel, out_shape=jax.ShapeDtypeStruct((2, b * m, n), jnp.float32)
      )()

  def test_matmul_acc_lhs_with_incompatible_shapes_raises(self):
    if not jtu.is_device_tpu_at_least(7):
      self.skipTest('TPU generation too old')
    def kernel(out):
      del out
      acc = jax.empty_ref(jax.ShapeDtypeStruct((8, 256), jnp.float32),
                          memory_space=pltpu.ACC(0))
      lhs = jnp.ones((4, 256), jnp.float32)
      pltpu.matmul_acc_lhs(acc, lhs)
    with self.assertRaisesRegex(
        ValueError, 'The shape of the accumulator.*does not match.*lhs'
    ):
      pl.pallas_call(
          kernel, out_shape=jax.ShapeDtypeStruct((8, 256), jnp.float32)
      )()

  def test_acc_in_unrolled_fori_loop(self):
    def kernel(x_ref, o_ref):
      def scoped(acc):
        def body(i, _):
          del i
          pltpu.matmul_acc_lhs(acc, x_ref[...])

        jax.lax.fori_loop(0, 2, body, None, unroll=True)
        o_ref[...] = pltpu.matmul_pop(acc)

      pl.run_scoped(scoped, pltpu.ACC(0)((8, 256), jnp.float32))

    x = jax.ShapeDtypeStruct((8, 256), jnp.float32)
    f = pl.pallas_call(kernel, out_shape=x)
    tpu7x = jax.sharding.AbstractDevice(
        device_kind='TPU7x', num_cores=1, platform='tpu'
    )
    with jax.sharding.use_abstract_mesh(
        jax.sharding.AbstractMesh((), (), abstract_device=tpu7x)
    ):
      jax.jit(f).trace(x).lower(lowering_platforms=('tpu',))


class BarrierSemaphoreTagTest(jtu.JaxTestCase):

  @jtu.thread_unsafe_test()  # monkey-patching jax_core.subjaxprs isn't thread-safe
  def test_extract_tag_scans_each_jaxpr_once(self):
    def f(x):
      pltpu.get_barrier_semaphore('tag')
      return x

    for _ in range(12):  # 2**12 calls of f through 12 distinct jaxprs.
      f = jax.jit(lambda x, f=f: f(f(x)))
    x = jax.ShapeDtypeStruct((8, 128), jnp.float32)
    # Two kernels sharing the 12 inner jit jaxprs.
    jaxpr1 = jax.make_jaxpr(lambda x: f(x) + 1)(x).jaxpr
    jaxpr2 = jax.make_jaxpr(lambda x: f(x) * 2)(x).jaxpr
    extract = mosaic_primitives._extract_single_barrier_semaphore_tag
    jax.clear_caches()
    with mock.patch.object(
        jax_core, 'subjaxprs', wraps=jax_core.subjaxprs
    ) as subjaxprs:
      self.assertEqual(extract(jaxpr1), 'tag')
      self.assertEqual(subjaxprs.call_count, 13)
      self.assertEqual(extract(jaxpr2), 'tag')
      self.assertEqual(subjaxprs.call_count, 14)
      jax.clear_caches()
      self.assertEqual(extract(jaxpr2), 'tag')
      self.assertEqual(subjaxprs.call_count, 27)

  def test_extract_tag_ignores_untagged_barrier_semaphore(self):
    def f(x):
      pltpu.get_barrier_semaphore()
      pltpu.get_barrier_semaphore('tag')
      return x

    x = jax.ShapeDtypeStruct((8, 128), jnp.float32)
    jaxpr = jax.make_jaxpr(f)(x).jaxpr
    self.assertEqual(
        mosaic_primitives._barrier_semaphore_tags(jaxpr), frozenset({'tag'})
    )
    self.assertEqual(
        mosaic_primitives._extract_single_barrier_semaphore_tag(jaxpr), 'tag'
    )


@jtu.with_config(jax_pallas_auto_assign_collective_ids='yes')
class PallasTPUCollectiveIdTest(ptu.PallasTPUTest):

  def test_sequential_collectives_auto_allocated_ids_same_kernel(self):
    if self.INTERPRET:
      self.skipTest('Compilation-only test')

    def kernel(x, y):
      sem = pltpu.get_barrier_semaphore()
      pl.semaphore_signal(sem)
      y[...] = x[...]

    @jax.jit
    def run_sequential_collectives(x):
      out = pl.pallas_call(
          kernel,
          out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
          in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
          out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
      )(x)

      out = pl.pallas_call(
          kernel,
          out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
          in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
          out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
      )(out)
      return out

    x = jnp.zeros((8, 128), jnp.float32)
    lowered = run_sequential_collectives.lower(x)
    mlir_str = str(lowered.compiler_ir())

    matches = re.findall(
        r'(?:\\22|\\\"|\")collective_id(?:\\22|\\\"|\"):\s*(\d+)', mlir_str
    )
    self.assertLen(matches, 2)
    self.assertEqual(int(matches[0]), 0)
    self.assertEqual(int(matches[1]), 0)

  def test_sequential_collectives_auto_allocated_ids_different_kernels(self):
    if self.INTERPRET:
      self.skipTest('Compilation-only test')

    def kernel1(x, y):
      sem = pltpu.get_barrier_semaphore()
      pl.semaphore_signal(sem)
      y[...] = x[...] + 1.0

    def kernel2(x, y):
      sem = pltpu.get_barrier_semaphore()
      pl.semaphore_signal(sem)
      y[...] = x[...] + 2.0

    @jax.jit
    def run_sequential_collectives(x):
      out = pl.pallas_call(
          kernel1,
          out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
          in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
          out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
      )(x)

      out = pl.pallas_call(
          kernel2,
          out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
          in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
          out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
      )(out)
      return out

    lowered = run_sequential_collectives.lower(jnp.zeros((8, 128), jnp.float32))
    mlir_str = str(lowered.compiler_ir())

    matches = re.findall(
        r'(?:\\22|\\\"|\")collective_id(?:\\22|\\\"|\"):\s*(\d+)', mlir_str
    )
    self.assertLen(matches, 2)
    self.assertEqual(int(matches[0]), 0)
    self.assertEqual(int(matches[1]), 1)

  def test_sequential_collectives_auto_allocated_ids_same_tag_different_kernels(
      self,
  ):
    if self.INTERPRET:
      self.skipTest('Compilation-only test')

    mesh = pltpu.TensorCoreMesh(axis_name='tc', num_cores=1)

    def kernel1(x_ref, y_ref):
      sem = pltpu.get_barrier_semaphore('shared_barrier')
      pl.semaphore_signal(sem)
      pltpu.sync_copy(x_ref, y_ref)

    def kernel2(x_ref, y_ref):
      sem = pltpu.get_barrier_semaphore('shared_barrier')
      pl.semaphore_signal(sem)
      pl.delay(10)
      pltpu.sync_copy(x_ref, y_ref)

    @jax.jit
    def run_sequential_collectives(x):
      out1 = pl.kernel(
          kernel1,
          mesh=mesh,
          out_type=pltpu.VMEM(x.shape, x.dtype),
      )(x)
      out2 = pl.kernel(
          kernel2,
          mesh=mesh,
          out_type=pltpu.VMEM(x.shape, x.dtype),
      )(x)
      return out1, out2

    lowered = run_sequential_collectives.lower(
        jnp.zeros((8, 128), jnp.float32)
    )
    mlir_str = str(lowered.compiler_ir())

    matches = re.findall(
        r'(?:\\22|\\\"|\")collective_id(?:\\22|\\\"|\"):\s*(\d+)', mlir_str
    )
    self.assertLen(matches, 2)
    self.assertEqual(matches[0], matches[1])
    self.assertEqual(int(matches[0]), 0)

  def test_sequential_collectives_auto_allocated_ids_different_tags(self):
    if self.INTERPRET:
      self.skipTest('Compilation-only test')

    mesh = pltpu.TensorCoreMesh(axis_name='tc', num_cores=1)

    def kernel1(x_ref, y_ref):
      sem = pltpu.get_barrier_semaphore(('dense_a2a', 'x', 0))
      pl.semaphore_signal(sem)
      pltpu.sync_copy(x_ref, y_ref)

    def kernel2(x_ref, y_ref):
      sem = pltpu.get_barrier_semaphore(('dense_a2a', 'y', 1))
      pl.semaphore_signal(sem)
      pltpu.sync_copy(x_ref, y_ref)

    @jax.jit
    def run_sequential_collectives(x):
      out1 = pl.kernel(
          kernel1,
          mesh=mesh,
          out_type=pltpu.VMEM(x.shape, x.dtype),
      )(x)
      out2 = pl.kernel(
          kernel2,
          mesh=mesh,
          out_type=pltpu.VMEM(x.shape, x.dtype),
      )(x)
      return out1, out2

    lowered = run_sequential_collectives.lower(
        jnp.zeros((8, 128), jnp.float32)
    )
    mlir_str = str(lowered.compiler_ir())

    matches = re.findall(
        r'(?:\\22|\\\"|\")collective_id(?:\\22|\\\"|\"):\s*(\d+)', mlir_str
    )
    self.assertLen(matches, 2)
    self.assertNotEqual(matches[0], matches[1])
    self.assertEqual(int(matches[0]), 0)
    self.assertEqual(int(matches[1]), 1)

  def test_get_barrier_semaphore_clash_raises(self):
    if self.INTERPRET:
      self.skipTest('Compilation-only test')

    mesh = pltpu.TensorCoreMesh(axis_name='tc', num_cores=1)

    def kernel_multiple_tags(x_ref, y_ref):
      sem_a = pltpu.get_barrier_semaphore('tag_a')
      sem_b = pltpu.get_barrier_semaphore('tag_b')
      pl.semaphore_signal(sem_a)
      pl.semaphore_signal(sem_b)
      pltpu.sync_copy(x_ref, y_ref)

    with self.assertRaisesRegex(
        ValueError,
        'Cannot specify multiple distinct barrier semaphore tags within a'
        ' single kernel',
    ):
      pl.kernel(
          kernel_multiple_tags,
          mesh=mesh,
          out_type=pltpu.VMEM((8, 128), jnp.float32),
      )(jnp.zeros((8, 128), jnp.float32))

    def kernel_single_tag(x_ref, y_ref):
      sem = pltpu.get_barrier_semaphore('kernel_tag')
      pl.semaphore_signal(sem)
      pltpu.sync_copy(x_ref, y_ref)

    with self.assertRaisesRegex(
        ValueError,
        'Conflicting collective_id specified',
    ):
      pl.kernel(
          kernel_single_tag,
          mesh=mesh,
          out_type=pltpu.VMEM((8, 128), jnp.float32),
          compiler_params=pltpu.CompilerParams(collective_id=123),
      )(jnp.zeros((8, 128), jnp.float32))

  def test_invalid_collective_id_type_raises(self):
    if self.INTERPRET:
      self.skipTest('Compilation-only test')

    mesh = pltpu.TensorCoreMesh(axis_name='tc', num_cores=1)

    def kernel(x_ref, y_ref):
      sem = pltpu.get_barrier_semaphore()
      pl.semaphore_signal(sem)
      pltpu.sync_copy(x_ref, y_ref)

    with self.assertRaisesRegex(
        ValueError,
        r"collective_id='invalid' could not be resolved to an integer",
    ):
      pl.kernel(
          kernel,
          mesh=mesh,
          out_type=pltpu.VMEM((8, 128), jnp.float32),
          compiler_params=pltpu.CompilerParams(collective_id='invalid'),
      )(jnp.zeros((8, 128), jnp.float32))


@jtu.with_config(jax_pallas_auto_assign_collective_ids='no')
class PallasTPUNoAutoCollectiveIdTest(ptu.PallasTPUTest):

  def test_hashable_tag_works_when_auto_assign_disabled(self):
    if self.INTERPRET:
      self.skipTest('Compilation-only test')

    mesh = pltpu.TensorCoreMesh(axis_name='tc', num_cores=1)

    def kernel(x_ref, y_ref):
      sem = pltpu.get_barrier_semaphore('my_tag')
      pl.semaphore_signal(sem)
      pltpu.sync_copy(x_ref, y_ref)

    @jax.jit
    def run_kernel(x):
      return pl.kernel(
          kernel,
          mesh=mesh,
          out_type=pltpu.VMEM(x.shape, x.dtype),
      )(x)

    lowered = run_kernel.lower(jnp.zeros((8, 128), jnp.float32))
    mlir_str = str(lowered.compiler_ir())
    matches = re.findall(
        r'(?:\\22|\\\"|\")collective_id(?:\\22|\\\"|\"):\s*(\d+)', mlir_str
    )
    self.assertLen(matches, 1)
    self.assertEqual(int(matches[0]), 0)

  def test_unassigned_collective_id_raises_when_auto_assign_disabled(self):
    if self.INTERPRET:
      self.skipTest('Compilation-only test')

    mesh = pltpu.TensorCoreMesh(axis_name='tc', num_cores=1)

    def kernel(x_ref, y_ref):
      sem = pltpu.get_barrier_semaphore()
      pl.semaphore_signal(sem)
      pltpu.sync_copy(x_ref, y_ref)

    @jax.jit
    def run_kernel(x):
      return pl.kernel(
          kernel,
          mesh=mesh,
          out_type=pltpu.VMEM(x.shape, x.dtype),
      )(x)

    with self.assertRaisesRegex(
        ValueError,
        'collective_id has to be specified when using a custom barrier',
    ):
      run_kernel.lower(jnp.zeros((8, 128), jnp.float32))


@jtu.with_config(jax_pallas_auto_assign_collective_ids_limit=50)
class PallasTPUManualAndAutoCollectiveIdTest(ptu.PallasTPUTest):

  def test_auto_skips_manually_assigned_collective_id(self):
    if self.INTERPRET:
      self.skipTest('Compilation-only test')

    mesh = pltpu.TensorCoreMesh(axis_name='tc', num_cores=1)

    def manual_kernel(x_ref, y_ref):
      sem = pltpu.get_barrier_semaphore()
      pl.semaphore_signal(sem)
      pltpu.sync_copy(x_ref, y_ref)

    def auto_kernel(x_ref, y_ref):
      sem = pltpu.get_barrier_semaphore('tag_a')
      pl.semaphore_signal(sem)
      pltpu.sync_copy(x_ref, y_ref)

    @jax.jit
    def run_kernels(x):
      out1 = pl.kernel(
          manual_kernel,
          mesh=mesh,
          out_type=pltpu.VMEM(x.shape, x.dtype),
          compiler_params=pltpu.CompilerParams(collective_id=0),
      )(x)
      out2 = pl.kernel(
          auto_kernel,
          mesh=mesh,
          out_type=pltpu.VMEM(x.shape, x.dtype),
      )(x)
      return out1, out2

    lowered = run_kernels.lower(jnp.zeros((8, 128), jnp.float32))
    mlir_str = str(lowered.compiler_ir())
    matches = re.findall(
        r'(?:\\22|\\\"|\")collective_id(?:\\22|\\\"|\"):\s*(\d+)', mlir_str
    )
    self.assertLen(matches, 2)
    self.assertEqual(int(matches[0]), 0)
    self.assertEqual(int(matches[1]), 1)

  def test_auto_before_manual_skips_pre_scanned_ids(self):
    if self.INTERPRET:
      self.skipTest('Compilation-only test')

    mesh = pltpu.TensorCoreMesh(axis_name='tc', num_cores=1)

    def auto_kernel(x_ref, y_ref):
      sem = pltpu.get_barrier_semaphore('tag_a')
      pl.semaphore_signal(sem)
      pltpu.sync_copy(x_ref, y_ref)

    def manual_kernel(x_ref, y_ref):
      sem = pltpu.get_barrier_semaphore()
      pl.semaphore_signal(sem)
      pltpu.sync_copy(x_ref, y_ref)

    @jax.jit
    def run_kernels(x):
      # Auto-assigned kernel appears first, manual kernel with collective_id=0 appears second.
      out1 = pl.kernel(
          auto_kernel,
          mesh=mesh,
          out_type=pltpu.VMEM(x.shape, x.dtype),
      )(x)
      out2 = pl.kernel(
          manual_kernel,
          mesh=mesh,
          out_type=pltpu.VMEM(x.shape, x.dtype),
          compiler_params=pltpu.CompilerParams(collective_id=0),
      )(x)
      return out1, out2

    lowered = run_kernels.lower(jnp.zeros((8, 128), jnp.float32))
    mlir_str = str(lowered.compiler_ir())
    matches = re.findall(
        r'(?:\\22|\\\"|\")collective_id(?:\\22|\\\"|\"):\s*(\d+)', mlir_str
    )
    self.assertLen(matches, 2)
    # auto_kernel lowered first gets 1 because 0 was pre-scanned from manual_kernel.
    self.assertEqual(int(matches[0]), 1)
    self.assertEqual(int(matches[1]), 0)


@jtu.with_config(jax_pallas_auto_assign_collective_ids='override')
class PallasTPUOverrideCollectiveIdTest(ptu.PallasTPUTest):

  def test_both_collective_id_and_tag_in_override_mode(self):
    if self.INTERPRET:
      self.skipTest('Compilation-only test')

    mesh = pltpu.TensorCoreMesh(axis_name='tc', num_cores=1)

    def kernel1(x_ref, y_ref):
      sem = pltpu.get_barrier_semaphore('shared_tag_override')
      pl.semaphore_signal(sem)
      pltpu.sync_copy(x_ref, y_ref)

    def kernel2(x_ref, y_ref):
      sem = pltpu.get_barrier_semaphore('shared_tag_override')
      pl.semaphore_signal(sem)
      pl.delay(10)
      pltpu.sync_copy(x_ref, y_ref)

    def kernel3(x_ref, y_ref):
      sem = pltpu.get_barrier_semaphore('different_tag_override')
      pl.semaphore_signal(sem)
      pltpu.sync_copy(x_ref, y_ref)

    @jax.jit
    def run_kernels(x):
      out1 = pl.kernel(
          kernel1,
          mesh=mesh,
          out_type=pltpu.VMEM(x.shape, x.dtype),
          compiler_params=pltpu.CompilerParams(collective_id=0),
      )(x)
      out2 = pl.kernel(
          kernel2,
          mesh=mesh,
          out_type=pltpu.VMEM(x.shape, x.dtype),
          compiler_params=pltpu.CompilerParams(collective_id=1),
      )(x)
      out3 = pl.kernel(
          kernel3,
          mesh=mesh,
          out_type=pltpu.VMEM(x.shape, x.dtype),
          compiler_params=pltpu.CompilerParams(collective_id=2),
      )(x)
      return out1, out2, out3

    lowered = run_kernels.lower(jnp.zeros((8, 128), jnp.float32))
    mlir_str = str(lowered.compiler_ir())
    matches = re.findall(
        r'(?:\\22|\\\"|\")collective_id(?:\\22|\\\"|\"):\s*(\d+)', mlir_str
    )
    self.assertLen(matches, 3)
    # kernel1 and kernel2 share the tag despite different bytecode and manual collective_ids.
    self.assertEqual(int(matches[0]), 0)
    self.assertEqual(int(matches[1]), 0)
    # kernel3 has a different tag, so gets 1.
    self.assertEqual(int(matches[2]), 1)


@jtu.with_config(
    jax_pallas_auto_assign_collective_ids='yes',
    jax_pallas_auto_assign_collective_ids_limit=1,
)
class PallasTPUAutoCollectiveIdLimitTest(ptu.PallasTPUTest):

  def test_auto_collective_id_limit_exceeded_raises(self):
    if self.INTERPRET:
      self.skipTest('Compilation-only test')

    mesh = pltpu.TensorCoreMesh(axis_name='tc', num_cores=1)

    def kernel1(x_ref, y_ref):
      sem = pltpu.get_barrier_semaphore('tag_1')
      pl.semaphore_signal(sem)
      pltpu.sync_copy(x_ref, y_ref)

    def kernel2(x_ref, y_ref):
      sem = pltpu.get_barrier_semaphore('tag_2')
      pl.semaphore_signal(sem)
      pltpu.sync_copy(x_ref, y_ref)

    @jax.jit
    def run_kernels(x):
      out1 = pl.kernel(
          kernel1,
          mesh=mesh,
          out_type=pltpu.VMEM(x.shape, x.dtype),
      )(x)
      out2 = pl.kernel(
          kernel2,
          mesh=mesh,
          out_type=pltpu.VMEM(x.shape, x.dtype),
      )(x)
      return out1, out2

    with self.assertRaisesRegex(
        ValueError,
        r'exceeded the limit of 1',
    ):
      run_kernels.lower(jnp.zeros((8, 128), jnp.float32))


class _CacheKeyFoo:

  @staticmethod
  def double(x_ref, out_ref):
    out_ref[...] = jax.lax.fori_loop(
        0, 2, lambda _, acc: acc + x_ref[...], jnp.zeros_like(x_ref[...])
    )


class _CacheKeyBar:

  @staticmethod
  def double(x_ref, out_ref):
    out_ref[...] = jax.lax.fori_loop(
        0, 2, lambda _, acc: acc + x_ref[...], jnp.zeros_like(x_ref[...])
    )


def _get_cache_key(lowered: jax.stages.Lowered) -> str:
  lowering: Any = getattr(lowered, '_lowering')
  device_list = lowering._device_list
  in_shardings = tuple(
      pxla.maybe_concretize_mesh(i, device_list)
      for i in lowering.compile_args['in_shardings']
  )
  out_shardings = tuple(
      pxla.maybe_concretize_mesh(o, device_list)
      for o in lowering.compile_args['out_shardings']
  )
  allow_prop_to_inputs, allow_prop_to_outputs = pxla.get_prop_to_input_output(
      in_shardings=in_shardings,
      out_shardings=out_shardings,
      num_ordered_effects=len(lowering.compile_args['ordered_effects']),
  )
  backend = lowering.compile_args['backend']
  compile_options = pxla.create_compile_options(
      computation=lowering._hlo,
      tuple_args=lowering.compile_args['tuple_args'],
      allow_prop_to_inputs=allow_prop_to_inputs,
      allow_prop_to_outputs=allow_prop_to_outputs,
      backend=backend,
      device_assignment=device_list,
      compiler_options=dict(lowering._compiler_options_kvs),
  )
  return compilation_cache.get_cache_key(
      lowering._hlo, device_list, compile_options, backend
  )


def _fingerprint(compiled: jax.stages.Compiled) -> str:
  executable: Any = compiled.runtime_executable()
  assert executable is not None
  fp: Any = executable.fingerprint
  return fp.hex() if hasattr(fp, 'hex') else str(fp)


class TPUPallasCacheKeyTest(ptu.PallasTPUTest):

  def setUp(self):
    super().setUp()
    if self.INTERPRET:
      self.skipTest('Compilation-only test')

  def test_cache_key_collision_with_fingerprint_matching(self):
    x = jnp.array([1.0], jnp.float32)

    def make_fn(k):
      @jax.jit
      def fn(x: jax.Array) -> jax.Array:
        out_shape = jax.ShapeDtypeStruct.like(x)
        return pl.pallas_call(k, out_shape)(x)

      return fn

    f = make_fn(_CacheKeyFoo.double)
    g = make_fn(_CacheKeyBar.double)

    f_lowered = f.lower(x)
    g_lowered = g.lower(x)

    f_key = _get_cache_key(f_lowered)
    g_key = _get_cache_key(g_lowered)

    f_compiled = f_lowered.compile()
    g_compiled = g_lowered.compile()

    f_fp = _fingerprint(f_compiled)
    g_fp = _fingerprint(g_compiled)

    self.assertEqual(
        f_key, g_key, 'Cache keys should collide under default config'
    )
    self.assertEqual(
        f_fp,
        g_fp,
        'Executable fingerprints should match because functional bytecode is'
        ' identical',
    )
    np.testing.assert_allclose(f(x), g(x))

  @config.compilation_cache_include_metadata_in_key(True)
  def test_cache_key_differs_when_metadata_included(self):
    x = jnp.array([1.0], jnp.float32)

    def make_fn(k):
      @jax.jit
      def fn(x: jax.Array) -> jax.Array:
        out_shape = jax.ShapeDtypeStruct.like(x)
        return pl.pallas_call(k, out_shape)(x)

      return fn

    f = make_fn(_CacheKeyFoo.double)
    g = make_fn(_CacheKeyBar.double)

    f_lowered = f.lower(x)
    g_lowered = g.lower(x)

    f_key = _get_cache_key(f_lowered)
    g_key = _get_cache_key(g_lowered)

    self.assertNotEqual(
        f_key, g_key, 'Cache keys should differ when metadata is included'
    )

  def test_unzip_debug_locations_deduplication(self):
    def kernel(x_ref, y_ref, out_ref):
      out_ref[...] = jax.lax.fori_loop(
          0,
          2,
          lambda _, acc: acc + (x_ref[...] + y_ref[...]),
          jnp.zeros_like(x_ref[...]),
      )

    x = y = jnp.zeros((8, 128), dtype=jnp.float32)
    lowered = jax.jit(
        pl.pallas_call(kernel, out_shape=jax.ShapeDtypeStruct.like(x))
    ).lower(x, y)

    custom_call_op = _find_tpu_custom_call_op(lowered.compiler_ir())
    self.assertIsNotNone(custom_call_op)
    custom_call_config = json.loads(
        ir.StringAttr(custom_call_op.attributes['backend_config']).value
    )['custom_call_config']
    if jtu.is_libtpu_at_least('0.0.56'):
      self.assertNotIn('debug_locations', custom_call_config)
      debug_b64 = _extract_fused_debug_locations(custom_call_op.location)
      self.assertIsNotNone(debug_b64)
      assert debug_b64 is not None
      self.assertTrue(debug_b64.isascii())
      debug_bytes = base64.b64decode(debug_b64, validate=True)
    else:
      self.assertIn('debug_locations', custom_call_config)
      self.assertIsNone(_extract_fused_debug_locations(custom_call_op.location))
      debug_bytes = base64.b64decode(
          custom_call_config['debug_locations'], validate=True
      )
    body_bytes = base64.b64decode(custom_call_config['body'])

    with ir.Context() as ctx:
      tpu.register_dialect(ctx)
      ctx.allow_unregistered_dialects = True
      debug_module = ir.Module.parse(debug_bytes, context=ctx)
      locs_attr = ir.ArrayAttr(debug_module.operation.attributes['tpu.locs'])

      kernel_module = ir.Module.parse(body_bytes, context=ctx)
      loc_count = 0

      def check_unknown(op: ir.Operation) -> ir.WalkResult:
        nonlocal loc_count
        loc_count += 1
        self.assertEqual(str(op.location), 'loc(unknown)')
        for region in op.regions:
          for block in region:
            for arg in block.arguments:
              loc_count += 1
              self.assertEqual(str(arg.location), 'loc(unknown)')
        return ir.WalkResult.ADVANCE

      kernel_module.operation.walk(
          check_unknown, walk_order=ir.WalkOrder.PRE_ORDER
      )

      self.assertLen(locs_attr, loc_count)
      locs_str = str(locs_attr)
      self.assertIn('x_ref', locs_str)
      # Verify that the serialized MLIR bytecode for debug_locations is much
      # smaller than the printed location strings due to DAG sharing.
      self.assertLess(len(debug_bytes), len(locs_str))


class PallasCallRefUnionTest(ptu.PallasTPUTest):

  def setUp(self):
    super().setUp()
    if not hasattr(tpu, 'AllocaUnionOp'):
      self.skipTest('RefUnion requires a newer jaxlib')
    if not jtu.is_libtpu_at_least('0.0.55'):
      self.skipTest('RefUnion requires libtpu >= 0.0.55')

  @parameterized.parameters(
      pltpu.VMEM,
      pltpu.VMEM @ pltpu.TensorCoreMesh(axis_name='tc', num_cores=1),
  )
  def test_vmem(self, vmem):
    def kernel(x_ref, o_ref):
      def scoped(union_ref):
        (a0_ref, a1_ref), (), b_ref = union_ref
        a0_ref[...] = x_ref[:8] + 1.0
        a1_ref[...] = x_ref[8:] + 2.0
        a_sum = a0_ref[...] + a1_ref[...]

        def loop_body(i, _):
          s = pl.ds(i * 8, 8)
          b_ref[s] = (x_ref[s] * 2.0).astype(jnp.bfloat16)

        jax.lax.fori_loop(0, 2, loop_body, None, unroll=True)
        b_val = b_ref[...].astype(jnp.float32)
        o_ref[...] = a_sum + b_val[:8] + b_val[8:]

      f32_ref = vmem((8, 128), jnp.float32)
      bf16_ref = vmem((16, 128), jnp.bfloat16)
      pl.run_scoped(scoped, pl.RefUnion((f32_ref, f32_ref), (), bf16_ref))

    x = jnp.arange(16 * 128, dtype=jnp.float32).reshape(16, 128)
    out = self.pallas_call(
        kernel, out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32)
    )(x)
    b = (x * 2.0).astype(jnp.bfloat16).astype(jnp.float32)
    expected = (x[:8] + 1.0) + (x[8:] + 2.0) + b[:8] + b[8:]
    np.testing.assert_array_equal(out, expected)

  def test_smem(self):
    def kernel(x_ref, o_ref):
      def scoped(union_ref):
        (i0_ref, i1_ref), f_ref = union_ref
        i0_ref[0] = x_ref[0] + 10
        i0_ref[1] = x_ref[1] + 20
        i1_ref[0] = x_ref[0] - x_ref[1]
        total = i0_ref[0] + i0_ref[1] + i1_ref[0]
        f_ref[0] = total.astype(jnp.float32) * 0.5
        o_ref[0] = f_ref[0]

      pl.run_scoped(
          scoped,
          pl.RefUnion(
              (pltpu.SMEM((2,), jnp.int32), pltpu.SMEM((1,), jnp.int32)),
              pltpu.SMEM((1,), jnp.float32),
          ),
      )

    x = jnp.array([3, 5], dtype=jnp.int32)
    out = self.pallas_call(
        kernel,
        in_specs=[pl.BlockSpec(memory_space=pltpu.SMEM)],
        out_specs=pl.BlockSpec(memory_space=pltpu.SMEM),
        out_shape=jax.ShapeDtypeStruct((1,), jnp.float32),
    )(x)
    np.testing.assert_array_equal(out, jnp.array([18.0], dtype=jnp.float32))

  def test_dma(self):
    if not jtu.is_device_tpu_at_least(4):
      self.skipTest('DMAs not supported on TPU generations <= 3')

    def kernel(x_hbm, o_hbm):
      def scoped(union_ref):
        a_ref, b_ref = union_ref
        pltpu.sync_copy(x_hbm.at[:8], a_ref)
        b_ref[8:] = a_ref[...] + 1.0
        pltpu.sync_copy(b_ref.at[8:], o_hbm)

      pl.run_scoped(
          scoped,
          pl.RefUnion(
              pltpu.VMEM((8, 128), jnp.float32),
              pltpu.VMEM((16, 128), jnp.float32),
          ),
      )

    x = jnp.arange(16 * 128, dtype=jnp.float32).reshape(16, 128)
    out = self.pallas_call(
        kernel,
        in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
        out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
    )(x)
    np.testing.assert_array_equal(out, x[:8] + 1.0)

  def test_errors(self):
    out_shape = jax.ShapeDtypeStruct((8, 128), jnp.float32)

    with self.subTest('scratch_shapes'):
      with self.assertRaisesRegex(NotImplementedError, 'scratch_shapes'):
        self.pallas_call(
            lambda o_ref, u_ref: None,
            out_shape=out_shape,
            scratch_shapes=[pl.RefUnion(pltpu.VMEM((8, 128), jnp.float32))],
        )()

    with self.subTest('invalid_memory_space'):
      with self.assertRaisesRegex(ValueError, 'only supports VMEM and SMEM'):
        self.pallas_call(
            lambda o_ref: pl.run_scoped(
                lambda _: o_ref.set(jnp.zeros_like(o_ref)),
                pl.RefUnion(pltpu.HBM((8, 128), jnp.float32)),
            ),
            out_shape=out_shape,
        )()


class MpmdMapDCETest(jtu.JaxTestCase):

  def _add_one(self, v, *, compiler_params=None, interpret=False):
    mesh = pltpu.TensorCoreMesh(axis_name='core', num_cores=1)

    def kernel(x_ref, o_ref):
      o_ref[...] = x_ref[...] + 1.0

    return pl.kernel(
        kernel,
        out_type=jax.ShapeDtypeStruct(v.shape, v.dtype),
        mesh=mesh,
        interpret=interpret,
        compiler_params=compiler_params,
    )(v)

  def _assert_dced_mpmd_count(self, f, arg, expected_count):
    jaxpr = jax.make_jaxpr(f)(arg).jaxpr
    dced, _ = pe.dce_jaxpr(jaxpr, [True] * len(jaxpr.outvars))
    self.assertEqual(
        sum(e.primitive.name == 'mpmd_map' for e in dced.eqns),
        expected_count,
    )

  def test_dce_outputs_and_side_effects(self):
    x = jnp.ones((8, 128), jnp.float32)
    self._assert_dced_mpmd_count(lambda v: (self._add_one(v), v)[1], x, 0)
    self._assert_dced_mpmd_count(self._add_one, x, 1)
    self._assert_dced_mpmd_count(
        lambda v: (self._add_one(v, interpret=pltpu.InterpretParams()), v)[1],
        x,
        1,
    )
    for side_effect, expected in [
        (False, 0),
        (True, 1),
        (pltpu.SideEffectType.PURE, 0),
        (pltpu.SideEffectType.DATAFLOW_SIDE_EFFECTING, 0),
        (pltpu.SideEffectType.SIDE_EFFECTING, 1),
    ]:
      with self.subTest(has_side_effects=side_effect):
        params = pltpu.CompilerParams(has_side_effects=side_effect)
        f = lambda v, p=params: (self._add_one(v, compiler_params=p), v)[1]
        self._assert_dced_mpmd_count(f, x, expected)

  def test_dce_debug_print_kept(self):
    mesh = pltpu.TensorCoreMesh(axis_name='core', num_cores=1)
    x = jnp.ones((8, 128), jnp.float32)

    def f(v):
      def kernel(x_ref):
        pl.debug_print('val={}', x_ref[0, 0])

      pl.kernel(kernel, out_type=(), mesh=mesh)(v)
      return v

    self._assert_dced_mpmd_count(f, x, 1)

  @parameterized.parameters(False, True)
  def test_dce_closed_over_ref(self, read_ref):
    mesh = pltpu.TensorCoreMesh(axis_name='core', num_cores=1)
    x = jnp.ones((8, 128), jnp.float32)

    def f(v):
      r = jax.new_ref(jnp.zeros_like(v))

      def kernel(x_ref, o_ref):
        r[...] = x_ref[...] * 2.0
        o_ref[...] = x_ref[...]

      pl.kernel(
          kernel,
          out_type=jax.ShapeDtypeStruct(v.shape, v.dtype),
          mesh=mesh,
      )(v)
      return r[...] if read_ref else v

    jaxpr = jax.make_jaxpr(f)(x).jaxpr
    (eqn,) = [e for e in jaxpr.eqns if e.primitive.name == 'mpmd_map']
    self.assertTrue(
        any(isinstance(v.aval, jax.ref.AbstractRef) for v in eqn.invars)
    )
    self._assert_dced_mpmd_count(f, x, int(read_ref))

  @parameterized.parameters(False, True)
  def test_dce_explicit_ref(self, read_ref):
    mesh = pltpu.TensorCoreMesh(axis_name='core', num_cores=1)
    x = jnp.ones((8, 128), jnp.float32)

    def f(v):
      r = jax.new_ref(v)

      def kernel(r_ref):
        r_ref[...] = r_ref[...] * 2.0

      pl.kernel(kernel, out_type=(), mesh=mesh)(r)
      return r[...] if read_ref else v

    self._assert_dced_mpmd_count(f, x, int(read_ref))

  def test_dce_read_only_live_ref(self):
    mesh = pltpu.TensorCoreMesh(axis_name='core', num_cores=1)
    x = jnp.ones((8, 128), jnp.float32)

    def f(v):
      r = jax.new_ref(v)

      def kernel(r_ref, o_ref):
        o_ref[...] = r_ref[...] + 1.0

      pl.kernel(
          kernel,
          out_type=jax.ShapeDtypeStruct(v.shape, v.dtype),
          mesh=mesh,
      )(r)
      return r[...]

    self._assert_dced_mpmd_count(f, x, 0)

  @parameterized.named_parameters(
      ('saved_residual', True, 1),
      ('unsaved_residual', False, 2),
  )
  def test_dce_remat_residual(self, save_residual, expected_count):
    if jax.config.jax_remat3 and not jax.config.jax_custom_vjp3:
      self.skipTest(
          'remat3 only rematerializes custom_vjp under jax_custom_vjp3'
      )
    x = jnp.ones((8, 128), jnp.float32)

    @jax.custom_vjp
    def op(v):
      return self._add_one(v)

    def op_fwd(v):
      y = self._add_one(v)
      res = jax.ad_checkpoint.checkpoint_name(y[:1], 'saved_res')
      return y, (v, res)

    def op_bwd(res, g):
      v, saved = res
      return (g * (v + saved),)

    op.defvjp(op_fwd, op_bwd)
    policy = (
        jax.checkpoint_policies.save_only_these_names('saved_res')
        if save_residual
        else jax.checkpoint_policies.nothing_saveable
    )
    loss = lambda v: jnp.sum(jax.remat(op, policy=policy)(v))
    jaxpr = jax.jit(jax.grad(loss)).trace(x).lojax.jaxpr
    mpmd_count = sum(
        e.primitive.name == 'mpmd_map' for e in jtu.iter_eqns(jaxpr)
    )
    self.assertEqual(mpmd_count, expected_count)


def _find_tpu_custom_call_op(module: ir.Module) -> ir.Operation | None:
  found = None

  def _visit(op: ir.Operation) -> ir.WalkResult:
    nonlocal found
    if (
        'call_target_name' in op.attributes
        and ir.StringAttr(op.attributes['call_target_name']).value
        == 'tpu_custom_call'
    ):
      found = op
      return ir.WalkResult.INTERRUPT
    return ir.WalkResult.ADVANCE

  module.operation.walk(_visit)
  return found


def _extract_fused_debug_locations(loc: ir.Location) -> bytes | None:
  with loc.context:
    curr = ir.Location.from_attr(loc.attr)
    for _ in range(4096):
      if isinstance(curr, ir.FusedLoc):
        if curr.metadata is not None:
          try:
            d = ir.DictAttr(curr.metadata)
          except ValueError:
            d = None
          if d is not None and 'xla.debug_locations' in d:
            return ir.StringAttr(d['xla.debug_locations']).value_bytes
        return None
      if isinstance(curr, ir.NameLoc):
        if isinstance(curr.child_loc, ir.FileLineColLoc):
          return None
        curr = curr.child_loc
      elif isinstance(curr, ir.CallSiteLoc):
        curr = curr.callee
      else:
        return None
    return None


_PROTO_WIRE_VARINT = 0
_PROTO_WIRE_I64 = 1
_PROTO_WIRE_LEN = 2
_PROTO_WIRE_I32 = 5


@dataclasses.dataclass(frozen=True)
class _HloOpMetadata:
  op_type: str
  op_name: str
  source_file: str
  source_line: int
  stack_frame_id: int


@dataclasses.dataclass(frozen=True)
class _HloStackFrame:
  file_name: str
  function_name: str
  line: int
  parent_frame_id: int


@dataclasses.dataclass(frozen=True)
class _HloCustomCall:
  custom_call_target: str
  backend_config: bytes
  metadata: _HloOpMetadata


@dataclasses.dataclass(frozen=True)
class _HloModuleSummary:
  custom_calls: tuple[_HloCustomCall, ...]
  stack_frames: tuple[_HloStackFrame, ...]


def _read_proto_varint(data: bytes, pos: int) -> tuple[int, int]:
  value = 0
  shift = 0
  while pos < len(data):
    byte = data[pos]
    pos += 1
    value |= (byte & 0x7F) << shift
    if not (byte & 0x80):
      return value, pos
    shift += 7
    if shift >= 70:
      raise ValueError('Protobuf varint exceeded 10 bytes.')
  raise ValueError('Truncated protobuf varint.')


def _iter_proto_fields(data: bytes) -> Iterator[tuple[int, int, int | bytes]]:
  """Iterates `(field_number, wire_type, value)` over binary protobuf bytes."""
  pos = 0
  end = len(data)
  while pos < end:
    tag, pos = _read_proto_varint(data, pos)
    field_number = tag >> 3
    wire_type = tag & 0x7
    if field_number == 0:
      raise ValueError('Invalid protobuf field number 0.')
    if wire_type == _PROTO_WIRE_VARINT:
      val, pos = _read_proto_varint(data, pos)
      yield field_number, wire_type, val
    elif wire_type == _PROTO_WIRE_I64:
      if pos + 8 > end:
        raise ValueError('Truncated 64-bit protobuf field.')
      yield field_number, wire_type, data[pos : pos + 8]
      pos += 8
    elif wire_type == _PROTO_WIRE_LEN:
      length, pos = _read_proto_varint(data, pos)
      if pos + length > end:
        raise ValueError('Truncated length-delimited protobuf field.')
      yield field_number, wire_type, data[pos : pos + length]
      pos += length
    elif wire_type == _PROTO_WIRE_I32:
      if pos + 4 > end:
        raise ValueError('Truncated 32-bit protobuf field.')
      yield field_number, wire_type, data[pos : pos + 4]
      pos += 4
    else:
      raise ValueError(f'Unsupported protobuf wire type: {wire_type}')


def _decode_hlo_op_metadata(data: bytes) -> _HloOpMetadata:
  """Decodes `xla.OpMetadata` fields from serialized protobuf bytes."""
  op_type = ''
  op_name = ''
  source_file = ''
  source_line = 0
  stack_frame_id = 0
  for field_number, wire_type, value in _iter_proto_fields(data):
    if field_number == 1 and wire_type == _PROTO_WIRE_LEN:
      assert isinstance(value, bytes)
      op_type = value.decode('utf-8')
    elif field_number == 2 and wire_type == _PROTO_WIRE_LEN:
      assert isinstance(value, bytes)
      op_name = value.decode('utf-8')
    elif field_number == 3 and wire_type == _PROTO_WIRE_LEN:
      assert isinstance(value, bytes)
      source_file = value.decode('utf-8')
    elif field_number == 4 and wire_type == _PROTO_WIRE_VARINT:
      assert isinstance(value, int)
      source_line = value
    elif field_number == 15 and wire_type == _PROTO_WIRE_VARINT:
      assert isinstance(value, int)
      stack_frame_id = value
  return _HloOpMetadata(
      op_type=op_type,
      op_name=op_name,
      source_file=source_file,
      source_line=source_line,
      stack_frame_id=stack_frame_id,
  )


def _decode_hlo_stack_frame_index(data: bytes) -> tuple[_HloStackFrame, ...]:
  """Decodes `xla.StackFrameIndexProto` into 1-based indexed stack frames."""
  file_names: list[str] = []
  function_names: list[str] = []
  file_locations: list[tuple[int, int, int]] = []
  raw_frames: list[tuple[int, int]] = []
  for field_number, wire_type, value in _iter_proto_fields(data):
    if wire_type != _PROTO_WIRE_LEN:
      continue
    assert isinstance(value, bytes)
    if field_number == 1:
      file_names.append(value.decode('utf-8'))
    elif field_number == 2:
      function_names.append(value.decode('utf-8'))
    elif field_number == 3:
      file_name_id = 0
      function_name_id = 0
      line = 0
      for sub_field, sub_wire, sub_val in _iter_proto_fields(value):
        if sub_wire != _PROTO_WIRE_VARINT:
          continue
        assert isinstance(sub_val, int)
        if sub_field == 1:
          file_name_id = sub_val
        elif sub_field == 2:
          function_name_id = sub_val
        elif sub_field == 3:
          line = sub_val
      file_locations.append((file_name_id, function_name_id, line))
    elif field_number == 4:
      file_location_id = 0
      parent_frame_id = 0
      for sub_field, sub_wire, sub_val in _iter_proto_fields(value):
        if sub_wire != _PROTO_WIRE_VARINT:
          continue
        assert isinstance(sub_val, int)
        if sub_field == 1:
          file_location_id = sub_val
        elif sub_field == 2:
          parent_frame_id = sub_val
      raw_frames.append((file_location_id, parent_frame_id))

  frames: list[_HloStackFrame] = []
  for file_location_id, parent_frame_id in raw_frames:
    if not (1 <= file_location_id <= len(file_locations)):
      raise ValueError(
          f'Invalid file_location_id={file_location_id} for'
          f' {len(file_locations)} file_locations.'
      )
    file_name_id, function_name_id, line = file_locations[file_location_id - 1]
    if file_name_id == 0:
      file_name = ''
    elif 1 <= file_name_id <= len(file_names):
      file_name = file_names[file_name_id - 1]
    else:
      raise ValueError(
          f'Invalid file_name_id={file_name_id} for {len(file_names)}'
          ' file_names.'
      )
    if function_name_id == 0:
      function_name = ''
    elif 1 <= function_name_id <= len(function_names):
      function_name = function_names[function_name_id - 1]
    else:
      raise ValueError(
          f'Invalid function_name_id={function_name_id} for'
          f' {len(function_names)} function_names.'
      )
    frames.append(
        _HloStackFrame(
            file_name=file_name,
            function_name=function_name,
            line=line,
            parent_frame_id=parent_frame_id,
        )
    )
  return tuple(frames)


def _decode_hlo_custom_call(data: bytes) -> _HloCustomCall | None:
  """Decodes a `custom-call` `xla.HloInstructionProto`, or returns `None`."""
  opcode = ''
  custom_call_target = ''
  backend_config = b''
  metadata_chunks: list[bytes] = []
  for field_number, wire_type, value in _iter_proto_fields(data):
    if wire_type != _PROTO_WIRE_LEN:
      continue
    assert isinstance(value, bytes)
    if field_number == 2:
      opcode = value.decode('utf-8')
    elif field_number == 7:
      metadata_chunks.append(value)
    elif field_number == 28:
      custom_call_target = value.decode('utf-8')
    elif field_number == 43:
      backend_config = value
  if opcode != 'custom-call':
    return None
  return _HloCustomCall(
      custom_call_target=custom_call_target,
      backend_config=backend_config,
      metadata=_decode_hlo_op_metadata(b''.join(metadata_chunks)),
  )


def _parse_hlo_module_proto(data: bytes) -> _HloModuleSummary:
  """Parses `custom-call` instructions and `stack_frame_index` from `HloModuleProto`."""
  custom_calls: list[_HloCustomCall] = []
  stack_frame_chunks: list[bytes] = []
  for field_number, wire_type, value in _iter_proto_fields(data):
    if wire_type != _PROTO_WIRE_LEN:
      continue
    assert isinstance(value, bytes)
    if field_number == 3:
      for comp_field, comp_wire, comp_val in _iter_proto_fields(value):
        if comp_field == 2 and comp_wire == _PROTO_WIRE_LEN:
          assert isinstance(comp_val, bytes)
          custom_call = _decode_hlo_custom_call(comp_val)
          if custom_call is not None:
            custom_calls.append(custom_call)
    elif field_number == 17:
      stack_frame_chunks.append(value)
  stack_frames = (
      _decode_hlo_stack_frame_index(b''.join(stack_frame_chunks))
      if stack_frame_chunks
      else ()
  )
  return _HloModuleSummary(
      custom_calls=tuple(custom_calls),
      stack_frames=stack_frames,
  )


def _resolve_hlo_stack_trace(
    summary: _HloModuleSummary, stack_frame_id: int
) -> list[_HloStackFrame]:
  """Resolves a 1-based `stack_frame_id` chain from innermost to outermost."""
  frames: list[_HloStackFrame] = []
  visited: set[int] = set()
  curr = stack_frame_id
  while curr != 0:
    if curr in visited:
      raise ValueError(
          f'Cycle detected in HloModule stack_frame_index at {curr}'
      )
    if not (1 <= curr <= len(summary.stack_frames)):
      raise ValueError(
          f'Invalid stack_frame_id={curr} for {len(summary.stack_frames)}'
          ' stack_frames.'
      )
    visited.add(curr)
    frame = summary.stack_frames[curr - 1]
    frames.append(frame)
    curr = frame.parent_frame_id
  return frames


def _make_synthetic_pallas_kernel(filename: str) -> Callable[..., None]:
  source = 'def kernel(x_ref, out_ref):\n  out_ref[...] = x_ref[...] + 1.0\n'
  ns: dict[str, Any] = {}
  exec(compile(source, filename, 'exec'), ns)  # pylint: disable=exec-used
  return ns['kernel']


class TPUPallasFusedLocDebugInfoLoweringTest(jtu.JaxTestCase):
  """CPU-runnable tests verifying FusedLoc Mosaic debug location invariants."""

  def _extract_hlo_tpu_custom_call(
      self, lowered: jax.stages.Lowered
  ) -> tuple[_HloCustomCall, _HloModuleSummary]:
    xla_comp = lowered.compiler_ir(dialect='hlo')
    self.assertIsNotNone(xla_comp)
    summary = _parse_hlo_module_proto(xla_comp.as_serialized_hlo_module_proto())
    tpu_calls = [
        cc
        for cc in summary.custom_calls
        if cc.custom_call_target == 'tpu_custom_call'
    ]
    self.assertLen(tpu_calls, 1)
    return tpu_calls[0], summary

  def _decode_mosaic_locs(self, debug_b64: str) -> str:
    debug_bytes = base64.b64decode(debug_b64, validate=True)
    with ir.Context() as ctx:
      tpu.register_dialect(ctx)
      ctx.allow_unregistered_dialects = True
      debug_module = ir.Module.parse(debug_bytes, context=ctx)
      locs_attr = ir.ArrayAttr(debug_module.operation.attributes['tpu.locs'])
      self.assertNotEmpty(locs_attr)
      return str(locs_attr)

  def _assert_fused_loc_hlo_reinjection(
      self,
      lowered: jax.stages.Lowered,
      legacy_lowered: jax.stages.Lowered,
      *,
      expected_kernel_source_path: str,
      expected_op_type: str | None,
      expected_op_name_substrings: tuple[str, ...],
      expected_frame_functions: tuple[str, ...],
      require_callsite_loc: bool,
  ) -> bytes:
    """Verifies StableHLO FusedLoc emission and XLA MLIR-to-HLO re-injection."""
    stablehlo_mod = lowered.compiler_ir(dialect='stablehlo')
    self.assertIsNotNone(stablehlo_mod)
    stablehlo_op = _find_tpu_custom_call_op(stablehlo_mod)
    self.assertIsNotNone(stablehlo_op)
    assert stablehlo_op is not None

    stablehlo_cc_config = json.loads(
        ir.StringAttr(stablehlo_op.attributes['backend_config']).value
    )['custom_call_config']
    self.assertNotIn('debug_locations', stablehlo_cc_config)

    debug_b64 = _extract_fused_debug_locations(stablehlo_op.location)
    self.assertIsNotNone(debug_b64)
    assert debug_b64 is not None
    self.assertTrue(debug_b64.isascii())
    self.assertNotEmpty(debug_b64)

    if require_callsite_loc:
      with stablehlo_op.location.context:
        inner_loc = ir.Location.from_attr(stablehlo_op.location.attr)
        while isinstance(inner_loc, ir.NameLoc) and not isinstance(
            inner_loc.child_loc, ir.FileLineColLoc
        ):
          inner_loc = ir.Location.from_attr(inner_loc.child_loc.attr)
        self.assertIsInstance(inner_loc, ir.CallSiteLoc)
        assert isinstance(inner_loc, ir.CallSiteLoc)
        self.assertEqual(
            _extract_fused_debug_locations(inner_loc.callee), debug_b64
        )

    legacy_stablehlo_op = _find_tpu_custom_call_op(
        legacy_lowered.compiler_ir(dialect='stablehlo')
    )
    self.assertIsNotNone(legacy_stablehlo_op)
    assert legacy_stablehlo_op is not None
    legacy_stablehlo_cc_config = json.loads(
        ir.StringAttr(legacy_stablehlo_op.attributes['backend_config']).value
    )['custom_call_config']
    self.assertIn('debug_locations', legacy_stablehlo_cc_config)
    self.assertIsNone(
        _extract_fused_debug_locations(legacy_stablehlo_op.location)
    )

    hlo_call, summary = self._extract_hlo_tpu_custom_call(lowered)
    legacy_hlo_call, legacy_summary = self._extract_hlo_tpu_custom_call(
        legacy_lowered
    )

    hlo_cc_config = json.loads(hlo_call.backend_config.decode('utf-8'))[
        'custom_call_config'
    ]
    legacy_hlo_cc_config = json.loads(
        legacy_hlo_call.backend_config.decode('utf-8')
    )['custom_call_config']
    self.assertIn('debug_locations', hlo_cc_config)
    self.assertEqual(
        hlo_cc_config['debug_locations'], debug_b64.decode('ascii')
    )

    locs_str = self._decode_mosaic_locs(hlo_cc_config['debug_locations'])
    legacy_locs_str = self._decode_mosaic_locs(
        legacy_hlo_cc_config['debug_locations']
    )
    self.assertEqual(locs_str, legacy_locs_str)
    self.assertIn(expected_kernel_source_path, locs_str)
    self.assertIn('x_ref', locs_str)

    metadata = hlo_call.metadata
    legacy_metadata = legacy_hlo_call.metadata
    self.assertEqual(metadata.op_type, legacy_metadata.op_type)
    if expected_op_type is not None:
      self.assertEqual(metadata.op_type, expected_op_type)
    self.assertNotEmpty(metadata.op_name)
    self.assertEqual(metadata.op_name, legacy_metadata.op_name)
    for expected_substr in expected_op_name_substrings:
      self.assertIn(expected_substr, metadata.op_name)
    self.assertEqual(metadata.source_file, legacy_metadata.source_file)
    self.assertEqual(metadata.source_line, legacy_metadata.source_line)

    has_direct_source_loc = (
        bool(metadata.source_file) and metadata.source_line > 0
    )
    has_stack_frame = metadata.stack_frame_id > 0
    self.assertTrue(
        has_direct_source_loc or has_stack_frame,
        f'Expected source location or stack_frame_id in OpMetadata: {metadata}',
    )
    if has_stack_frame:
      frames = _resolve_hlo_stack_trace(summary, metadata.stack_frame_id)
      legacy_frames = _resolve_hlo_stack_trace(
          legacy_summary, legacy_metadata.stack_frame_id
      )
      self.assertNotEmpty(frames)
      self.assertEqual(
          [(f.file_name, f.function_name, f.line) for f in frames],
          [(f.file_name, f.function_name, f.line) for f in legacy_frames],
      )
      for fn_name in expected_frame_functions:
        matching_frames = [
            frame
            for frame in frames
            if frame.function_name == fn_name
            or frame.function_name.endswith(f'.{fn_name}')
        ]
        self.assertNotEmpty(
            matching_frames,
            f'Expected frame ending with {fn_name!r} in {frames!r}',
        )
        frame = matching_frames[0]
        self.assertIn('tpu_pallas_test.py', frame.file_name)
        self.assertGreater(frame.line, 0)
    else:
      self.assertIn('tpu_pallas_test.py', metadata.source_file)
      self.assertGreater(metadata.source_line, 0)

    return debug_b64

  def test_fused_loc_invariants_across_source_paths_and_export(self):
    if not jtu.is_libtpu_at_least('0.0.56'):
      self.skipTest('FusedLoc debug locations require libtpu >= 0.0.56')

    kernel_a = _make_synthetic_pallas_kernel('dir_a/my_kernel.py')
    kernel_b = _make_synthetic_pallas_kernel('dir_b/my_kernel.py')

    def make_fn(k):
      @jax.jit
      def inner(x):
        return pl.pallas_call(k, out_shape=jax.ShapeDtypeStruct.like(x))(x)

      @jax.jit
      def outer(x):
        return inner(x)

      return outer

    aval = jax.ShapeDtypeStruct((8, 128), jnp.float32)
    with config.export_ignore_forward_compatibility(True):
      exp_a = jax.export.export(make_fn(kernel_a), platforms=['tpu'])(aval)
      exp_b = jax.export.export(make_fn(kernel_b), platforms=['tpu'])(aval)

    # Round-trip through VHLO versioned bytecode serialization.
    rt_a = jax.export.deserialize(exp_a.serialize())
    rt_b = jax.export.deserialize(exp_b.serialize())

    with jax_mlir.make_ir_context():
      mod_a = rt_a.mlir_module(serialized=False)
      mod_b = rt_b.mlir_module(serialized=False)

      op_a = _find_tpu_custom_call_op(mod_a)
      op_b = _find_tpu_custom_call_op(mod_b)
      self.assertIsNotNone(op_a)
      self.assertIsNotNone(op_b)

      # 1. Identical clean `backend_config` without `debug_locations`.
      raw_bc_a = ir.StringAttr(op_a.attributes['backend_config']).value
      raw_bc_b = ir.StringAttr(op_b.attributes['backend_config']).value
      self.assertEqual(raw_bc_a, raw_bc_b)
      self.assertNotIn(
          'debug_locations', json.loads(raw_bc_a)['custom_call_config']
      )

      # 2. Outer NameLoc wrapping is preserved.
      loc_a = ir.Location.from_attr(op_a.location.attr)
      self.assertIsInstance(loc_a, (ir.NameLoc, ir.CallSiteLoc))

      # 3. Distinct base64-encoded ASCII `tpu.locs` bytecodes survive VHLO
      # round-trip with original source paths intact and print unescaped in
      # MLIR text dumps.
      debug_b64_a = _extract_fused_debug_locations(op_a.location)
      debug_b64_b = _extract_fused_debug_locations(op_b.location)
      self.assertIsNotNone(debug_b64_a)
      self.assertIsNotNone(debug_b64_b)
      assert debug_b64_a is not None
      assert debug_b64_b is not None
      self.assertTrue(debug_b64_a.isascii())
      self.assertTrue(debug_b64_b.isascii())
      self.assertNotEqual(debug_b64_a, debug_b64_b)
      debug_b64_a_str = debug_b64_a.decode('ascii')
      self.assertIn(
          debug_b64_a_str,
          mod_a.operation.get_asm(enable_debug_info=True),
      )

      locs_a_str = self._decode_mosaic_locs(debug_b64_a_str)
      locs_b_str = self._decode_mosaic_locs(debug_b64_b.decode('ascii'))
      self.assertIn('dir_a/my_kernel.py', locs_a_str)
      self.assertIn('dir_b/my_kernel.py', locs_b_str)

      # 4. Canonical cache-key IR collides when metadata is stripped and
      # differs when metadata is included.
      canon_a = jax_cache_key._canonicalize_ir(mod_a, False)
      canon_b = jax_cache_key._canonicalize_ir(mod_b, False)
      self.assertEqual(canon_a, canon_b)
      self.assertNotEqual(
          jax_cache_key._serialize_ir(mod_a, False),
          jax_cache_key._serialize_ir(mod_b, False),
      )

  def test_unzip_debug_locations_deduplication_cpu(self):
    if not jtu.is_libtpu_at_least('0.0.56'):
      self.skipTest('FusedLoc debug locations require libtpu >= 0.0.56')

    def kernel(x_ref, y_ref, out_ref):
      out_ref[...] = jax.lax.fori_loop(
          0,
          2,
          lambda _, acc: acc + (x_ref[...] + y_ref[...]),
          jnp.zeros_like(x_ref[...]),
      )

    aval = jax.ShapeDtypeStruct((8, 128), jnp.float32)
    with config.export_ignore_forward_compatibility(True):
      exp = jax.export.export(
          jax.jit(pl.pallas_call(kernel, out_shape=aval)), platforms=['tpu']
      )(aval, aval)

    with jax_mlir.make_ir_context() as ctx:
      mod = exp.mlir_module(serialized=False)
      custom_call_op = _find_tpu_custom_call_op(mod)
      self.assertIsNotNone(custom_call_op)
      custom_call_config = json.loads(
          ir.StringAttr(custom_call_op.attributes['backend_config']).value
      )['custom_call_config']
      self.assertNotIn('debug_locations', custom_call_config)
      debug_b64 = _extract_fused_debug_locations(custom_call_op.location)
      self.assertIsNotNone(debug_b64)
      assert debug_b64 is not None
      self.assertTrue(debug_b64.isascii())
      debug_bytes = base64.b64decode(debug_b64, validate=True)
      body_bytes = base64.b64decode(custom_call_config['body'])

      tpu.register_dialect(ctx)
      ctx.allow_unregistered_dialects = True
      debug_module = ir.Module.parse(debug_bytes, context=ctx)
      locs_attr = ir.ArrayAttr(debug_module.operation.attributes['tpu.locs'])

      kernel_module = ir.Module.parse(body_bytes, context=ctx)
      loc_count = 0

      def check_unknown(op: ir.Operation) -> ir.WalkResult:
        nonlocal loc_count
        loc_count += 1
        self.assertEqual(str(op.location), 'loc(unknown)')
        for region in op.regions:
          for block in region:
            for arg in block.arguments:
              loc_count += 1
              self.assertEqual(str(arg.location), 'loc(unknown)')
        return ir.WalkResult.ADVANCE

      kernel_module.operation.walk(
          check_unknown, walk_order=ir.WalkOrder.PRE_ORDER
      )

      self.assertLen(locs_attr, loc_count)
      locs_str = str(locs_attr)
      self.assertIn('x_ref', locs_str)
      self.assertLess(len(debug_bytes), len(locs_str))

  @jtu.thread_unsafe_test()  # patches module-global `cloud_tpu_init.is_libtpu_at_least`
  def test_attach_debug_locations_edge_cases_and_libtpu_gate(self):
    expected_b64 = base64.b64encode(b'payload')
    with jax_mlir.make_ir_context():
      op_name_loc = ir.Location.name('jit(f)/kernel')
      file_loc = ir.Location.file('src.py', 5, 1)

      # Outer non-frame NameLocs wrap the FusedLoc; inner locations wrap cleanly.
      outer_named = ir.Location.name(
          'pallas_call:',
          childLoc=ir.Location.name('jit(f)/k', childLoc=file_loc),
      )
      attached_named = ir.Location.from_attr(
          tpu_custom_call._attach_debug_locations(outer_named, b'payload').attr
      )
      self.assertIsInstance(attached_named, ir.NameLoc)
      self.assertEqual(
          _extract_fused_debug_locations(attached_named), expected_b64
      )

      # UnknownLoc wraps cleanly.
      attached_unk = tpu_custom_call._attach_debug_locations(
          ir.Location.unknown(), b'payload'
      )
      self.assertEqual(
          _extract_fused_debug_locations(attached_unk), expected_b64
      )

      # Frame NameLoc (`NameLoc(name, FileLineColLoc)`) is wrapped rather than
      # peeled through.
      frame_loc = ir.Location.name('frame_fn', childLoc=file_loc)
      attached_frame = ir.Location.from_attr(
          tpu_custom_call._attach_debug_locations(frame_loc, b'payload').attr
      )
      self.assertIsInstance(attached_frame, ir.FusedLoc)
      self.assertEqual(
          _extract_fused_debug_locations(attached_frame), expected_b64
      )

      # CallSiteLoc wraps cleanly in FusedLoc while preserving the inner
      # CallSiteLoc.
      caller_loc = ir.Location.name('caller_fn', childLoc=file_loc)
      callsite = ir.Location.callsite(op_name_loc, [caller_loc])
      attached_cs = ir.Location.from_attr(
          tpu_custom_call._attach_debug_locations(callsite, b'payload').attr
      )
      self.assertIsInstance(attached_cs, ir.FusedLoc)
      assert isinstance(attached_cs, ir.FusedLoc)
      self.assertIsInstance(
          ir.Location.from_attr(attached_cs.locations[0].attr), ir.CallSiteLoc
      )
      self.assertEqual(
          _extract_fused_debug_locations(attached_cs), expected_b64
      )

    # `cloud_tpu_init.is_libtpu_at_least("0.0.56")` gates `FusedLoc` emission vs
    # legacy `backend_config.debug_locations` outside forward-compat mode.
    def kernel(x_ref, out_ref):
      out_ref[...] = x_ref[...] + 1.0

    aval = jax.ShapeDtypeStruct((8, 128), jnp.float32)
    with (
        config.export_ignore_forward_compatibility(True),
        mock.patch.object(
            cloud_tpu_init, 'is_libtpu_at_least', return_value=False
        ) as mock_is_libtpu,
    ):
      exp_old = jax.export.export(
          jax.jit(pl.pallas_call(kernel, out_shape=aval)), platforms=['tpu']
      )(aval)
      mock_is_libtpu.assert_called_with('0.0.56')
      with jax_mlir.make_ir_context():
        mod_old = exp_old.mlir_module(serialized=False)
        op_old = _find_tpu_custom_call_op(mod_old)
        self.assertIsNotNone(op_old)
        bc_old = json.loads(
            ir.StringAttr(op_old.attributes['backend_config']).value
        )['custom_call_config']
        self.assertIn('debug_locations', bc_old)
        self.assertIsNone(_extract_fused_debug_locations(op_old.location))

    with (
        config.export_ignore_forward_compatibility(True),
        mock.patch.object(
            cloud_tpu_init, 'is_libtpu_at_least', return_value=True
        ) as mock_is_libtpu,
    ):
      exp_new = jax.export.export(
          jax.jit(pl.pallas_call(kernel, out_shape=aval)), platforms=['tpu']
      )(aval)
      mock_is_libtpu.assert_called_with('0.0.56')
      with jax_mlir.make_ir_context():
        mod_new = exp_new.mlir_module(serialized=False)
        op_new = _find_tpu_custom_call_op(mod_new)
        self.assertIsNotNone(op_new)
        bc_new = json.loads(
            ir.StringAttr(op_new.attributes['backend_config']).value
        )['custom_call_config']
        self.assertNotIn('debug_locations', bc_new)
        debug_b64 = _extract_fused_debug_locations(op_new.location)
        self.assertIsNotNone(debug_b64)
        assert debug_b64 is not None
        self.assertTrue(debug_b64.isascii())

  def test_forward_compat_as_tpu_kernel_uses_legacy_backend_config(self):
    with jax_mlir.make_ir_context() as ctx:
      tpu.register_dialect(ctx)
      kernel_mlir = """
      module {
        func.func @main(%arg0: memref<8x128xf32>, %arg1: memref<8x128xf32>)
            attributes {tpu.core_type = #tpu.core_type<tc>} {
          %c0 = arith.constant 0 : index loc("kernel.py":10:1)
          %0 = vector.load %arg0[%c0, %c0] : memref<8x128xf32>, vector<8x128xf32> loc("kernel.py":11:1)
          vector.store %0, %arg1[%c0, %c0] : memref<8x128xf32>, vector<8x128xf32> loc("kernel.py":12:1)
          return loc("kernel.py":13:1)
        } loc("kernel.py":9:1)
      }
      """
      kernel_mod = ir.Module.parse(kernel_mlir, context=ctx)
      out_type = jax.ShapeDtypeStruct((8, 128), jnp.float32)
      fn_latest = tpu_custom_call.as_tpu_kernel(kernel_mod, out_type)
      exp_fwd = jax.export.export(jax.jit(fn_latest), platforms=['tpu'])(
          out_type
      )
      rt_fwd = jax.export.deserialize(exp_fwd.serialize())
      mod_fwd = rt_fwd.mlir_module(serialized=False)
      op_fwd = _find_tpu_custom_call_op(mod_fwd)
      self.assertIsNotNone(op_fwd)
      bc_fwd = json.loads(
          ir.StringAttr(op_fwd.attributes['backend_config']).value
      )['custom_call_config']
      self.assertIn('debug_locations', bc_fwd)
      self.assertIsNone(_extract_fused_debug_locations(op_fwd.location))
      # Legacy fallback in `cache_key._canonicalize_ir` still strips
      # `debug_locations` cleanly.
      canon_fwd = jax_cache_key._canonicalize_ir(mod_fwd, False)
      self.assertNotIn(b'debug_locations', canon_fwd)
      self.assertNotIn(b'kernel.py', canon_fwd)

  @parameterized.named_parameters(
      ('cached_lowering', True),
      ('uncached_op_type_wrapper', False),
  )
  @jtu.thread_unsafe_test()  # patches module-global `cloud_tpu_init.is_libtpu_at_least`
  def test_fused_loc_direct_pallas_call_mlir_to_hlo_reinjection(
      self, cache_lowering: bool
  ):
    if xla_version < 100:
      self.skipTest(
          'FusedLoc MLIR-to-HLO re-injection requires xla_version >= 100'
      )

    kernel_path = 'dir_direct/direct_kernel.py'
    kernel = _make_synthetic_pallas_kernel(kernel_path)

    @jax.jit
    def direct_fn(x):
      return pl.pallas_call(
          kernel,
          out_shape=jax.ShapeDtypeStruct.like(x),
          name='my_direct_kernel',
      )(x)

    aval = jax.ShapeDtypeStruct((8, 128), jnp.float32)
    cache_patch = (
        contextlib.nullcontext()
        if cache_lowering
        else mock.patch.object(
            jax_mlir,
            '_uncacheable_primitives',
            jax_mlir._uncacheable_primitives | {pallas_call_lib.pallas_call_p},
        )
    )
    lowered_by_mode: dict[bool, jax.stages.Lowered] = {}
    with cache_patch:
      for use_fused_loc in (False, True):
        jax.clear_caches()
        with mock.patch.object(
            cloud_tpu_init, 'is_libtpu_at_least', return_value=use_fused_loc
        ) as mock_is_libtpu:
          lowered_by_mode[use_fused_loc] = direct_fn.trace(aval).lower(
              lowering_platforms=('tpu',)
          )
          mock_is_libtpu.assert_called_with('0.0.56')

    self._assert_fused_loc_hlo_reinjection(
        lowered_by_mode[True],
        lowered_by_mode[False],
        expected_kernel_source_path=kernel_path,
        expected_op_type=None if cache_lowering else 'pallas_call',
        expected_op_name_substrings=(
            'jit(direct_fn)',
            'my_direct_kernel',
            'pallas_call',
        ),
        expected_frame_functions=('direct_fn',),
        require_callsite_loc=False,
    )

  @parameterized.named_parameters(
      ('inlined_call', True),
      ('non_inlined', False),
  )
  @jtu.thread_unsafe_test()  # patches module-global `cloud_tpu_init.is_libtpu_at_least`
  def test_fused_loc_nested_jit_mlir_to_hlo_reinjection(self, inline: bool):
    if xla_version < 100:
      self.skipTest(
          'FusedLoc MLIR-to-HLO re-injection requires xla_version >= 100'
      )

    kernel_path = 'dir_nested/nested_kernel.py'
    kernel = _make_synthetic_pallas_kernel(kernel_path)

    @partial(jax.jit, inline=inline)
    def inner_fn(x):
      return pl.pallas_call(
          kernel,
          out_shape=jax.ShapeDtypeStruct.like(x),
          name='my_nested_kernel',
      )(x)

    @jax.jit
    def outer_fn(x):
      return inner_fn(x)

    aval = jax.ShapeDtypeStruct((8, 128), jnp.float32)
    lowered_by_mode: dict[bool, jax.stages.Lowered] = {}
    for use_fused_loc in (False, True):
      jax.clear_caches()
      with mock.patch.object(
          cloud_tpu_init, 'is_libtpu_at_least', return_value=use_fused_loc
      ) as mock_is_libtpu:
        lowered_by_mode[use_fused_loc] = outer_fn.trace(aval).lower(
            lowering_platforms=('tpu',)
        )
        mock_is_libtpu.assert_called_with('0.0.56')

    self._assert_fused_loc_hlo_reinjection(
        lowered_by_mode[True],
        lowered_by_mode[False],
        expected_kernel_source_path=kernel_path,
        expected_op_type=None,
        expected_op_name_substrings=(
            (
                'jit(outer_fn)',
                'jit(inner_fn)',
                'my_nested_kernel',
                'pallas_call',
            )
            if inline
            else ('my_nested_kernel', 'pallas_call')
        ),
        expected_frame_functions=(
            ('inner_fn', 'outer_fn') if inline else ('inner_fn',)
        ),
        require_callsite_loc=inline,
    )

  @jtu.thread_unsafe_test()  # patches module-global `cloud_tpu_init.is_libtpu_at_least`
  def test_fused_loc_export_deserialize_mlir_to_hlo_reinjection(self):
    if xla_version < 100:
      self.skipTest(
          'FusedLoc MLIR-to-HLO re-injection requires xla_version >= 100'
      )

    kernel_path = 'dir_export/exported_kernel.py'
    kernel = _make_synthetic_pallas_kernel(kernel_path)

    @partial(jax.jit, inline=True)
    def exported_inner(x):
      return pl.pallas_call(
          kernel,
          out_shape=jax.ShapeDtypeStruct.like(x),
          name='my_exported_kernel',
      )(x)

    @jax.jit
    def exported_outer(x):
      return exported_inner(x)

    aval = jax.ShapeDtypeStruct((8, 128), jnp.float32)
    fused_deserialized: jax.export.Exported | None = None
    lowered_by_mode: dict[bool, jax.stages.Lowered] = {}
    with config.export_ignore_forward_compatibility(True):
      for use_fused_loc in (False, True):
        jax.clear_caches()
        with mock.patch.object(
            cloud_tpu_init, 'is_libtpu_at_least', return_value=use_fused_loc
        ) as mock_is_libtpu:
          exp = jax.export.export(exported_outer, platforms=['tpu'])(aval)
          mock_is_libtpu.assert_called_with('0.0.56')
          rt = jax.export.deserialize(exp.serialize())
          if use_fused_loc:
            fused_deserialized = rt

          @jax.jit
          def invoke_exported(x):
            return rt.call(x)  # pylint: disable=cell-var-from-loop

          lowered_by_mode[use_fused_loc] = invoke_exported.trace(aval).lower(
              lowering_platforms=('tpu',)
          )

    self.assertIsNotNone(fused_deserialized)
    assert fused_deserialized is not None
    with jax_mlir.make_ir_context():
      rt_mod = fused_deserialized.mlir_module(serialized=False)
      rt_op = _find_tpu_custom_call_op(rt_mod)
      self.assertIsNotNone(rt_op)
      assert rt_op is not None
      rt_cc_config = json.loads(
          ir.StringAttr(rt_op.attributes['backend_config']).value
      )['custom_call_config']
      self.assertNotIn('debug_locations', rt_cc_config)
      rt_debug_b64 = _extract_fused_debug_locations(rt_op.location)
      self.assertIsNotNone(rt_debug_b64)
      assert rt_debug_b64 is not None

    relowered_debug_b64 = self._assert_fused_loc_hlo_reinjection(
        lowered_by_mode[True],
        lowered_by_mode[False],
        expected_kernel_source_path=kernel_path,
        expected_op_type=None,
        expected_op_name_substrings=(
            'jit(exported_outer)',
            'jit(exported_inner)',
            'my_exported_kernel',
            'pallas_call',
        ),
        expected_frame_functions=('exported_inner', 'exported_outer'),
        require_callsite_loc=True,
    )
    self.assertEqual(relowered_debug_b64, rt_debug_b64)


if __name__ == '__main__':
  absltest.main(testLoader=jtu.JaxTestLoader())
