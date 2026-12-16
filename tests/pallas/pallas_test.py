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
from __future__ import annotations

import contextlib
import dataclasses
import functools
import itertools
import math
import os
import re
import sys

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import lax
from jax import pallas as pl
from jax import random
from jax._src import checkify
from jax._src import config
from jax._src import core as jax_core
from jax._src import dtypes
from jax._src import hijax
from jax._src import test_util as jtu
from jax._src.interpreters import partial_eval as pe
from jax._src.lib import xla_version
from jax._src.pallas import pallas_test_util as ptu
import jax.experimental.mosaic.gpu as mgpu
import jax.numpy as jnp
import numpy as np

os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.5"

if sys.platform != "win32":
  from jax.pallas import mosaic_gpu as plmgpu
  from jax.pallas import tpu as pltpu
else:
  pltpu = None
  plmgpu = None


config.parse_flags_with_absl()


def smem_on_tpu():
  if jtu.test_device_matches(["tpu"]):
    return pltpu.SMEM
  else:
    return None


intx = dtypes.default_int_dtype()
floatx = dtypes.default_float_dtype()


@jax.jit(static_argnames=["bm", "bn", "bk", "interpret", "debug"])
def matmul_block_spec(x, y, *, bm, bn, bk, interpret, debug=False):
  m, n, k = x.shape[0], y.shape[1], x.shape[1]
  @functools.partial(
      pl.pallas_call,
      out_shape=jax.ShapeDtypeStruct((m, n), jnp.float32),
      interpret=interpret,
      debug=debug,
      in_specs=[
          pl.BlockSpec((bm, x.shape[1]), lambda i, _: (i, 0)),
          pl.BlockSpec((y.shape[0], bn), lambda _, j: (0, j)),
      ],
      out_specs=pl.BlockSpec((bm, bn), lambda i, j: (i, j)),
      grid=(pl.cdiv(m, bm), pl.cdiv(n, bn)),
  )
  def matmul_kernel(x_ref, y_ref, o_ref):
    acc = jnp.zeros(o_ref.shape, dtype=jnp.float32)
    def body(i, acc):
      x_block = x_ref[:, pl.ds(i * bk, bk)]
      y_block = y_ref[pl.ds(i * bk, bk), :]
      return acc + jnp.dot(
          x_block, y_block, preferred_element_type=jnp.float32
      )
    acc = lax.fori_loop(0, k // bk, body, acc).astype(o_ref.dtype)
    o_ref[:, :] = acc
  return matmul_kernel(x, y)


@absltest.skipThisClass("Base class for Pallas tests")
class PallasTest(ptu.PallasTest):

  def setUp(self):
    if type(self) is PallasTest:
      self.skipTest("Base class for Pallas tests")

    super().setUp()

  def test_add_one(self):
    x = jnp.ones((128,), floatx)

    @functools.partial(
        self.pallas_call,
        out_shape=jax.ShapeDtypeStruct.like(x),
    )
    def add_one(x_ref, o_ref):
      o_ref[...] = x_ref[...] + 1.0

    np.testing.assert_array_equal(add_one(x), x + 1.0)

  def test_add_one_1d(self):
    if jtu.test_device_matches(["tpu"]) and not self.INTERPRET:
      self.skipTest("On TPU the test works only in interpret mode")

    num_steps = 8
    x = jnp.ones((num_steps * 128), floatx)

    @functools.partial(
        self.pallas_call,
        out_shape=jax.ShapeDtypeStruct.like(x),
        in_specs=[pl.BlockSpec((128,), lambda i: (i,))],
        out_specs=pl.BlockSpec((128,), lambda i: (i,)),
        grid=(num_steps,),
    )
    def add_one(x_ref, o_ref):
      o_ref[...] = x_ref[...] + 1.0

    np.testing.assert_array_equal(add_one(x), x + 1.0)

  def test_add_one_2d(self):
    num_steps = 8
    x = jnp.ones((num_steps * 8, 128), floatx)

    @functools.partial(
        self.pallas_call,
        out_shape=jax.ShapeDtypeStruct.like(x),
        in_specs=[pl.BlockSpec((8, 128), lambda i: (i, 0))],
        out_specs=pl.BlockSpec((8, 128), lambda i: (i, 0)),
        grid=(num_steps,),
    )
    def kernel(x_ref, o_ref):
      o_ref[...] = x_ref[...] + 1.0

    np.testing.assert_array_equal(kernel(x), x + 1.0)

  def test_add_first(self):

    @functools.partial(
        self.pallas_call,
        out_shape=jax.ShapeDtypeStruct([128], jnp.float32),
    )
    def kernel(x_ref, y_ref, o_ref):
      o_ref[...] = x_ref[...] + y_ref[0]

    x = jnp.arange(128).astype(jnp.float32)
    y = jnp.flip(x).reshape(1, 128)
    np.testing.assert_array_equal(kernel(x, y), x + y[0])

  def test_add_xy_indexed(self):
    @functools.partial(
        self.pallas_call, out_shape=jax.ShapeDtypeStruct([128], jnp.float32)
    )
    def kernel(x_ref, y_ref, o_ref):
      idx = y_ref[...].sum(dtype=y_ref.dtype)
      o_ref[...] = x_ref[idx]

    x = jnp.arange(4 * 128).reshape(4, 128).astype(jnp.float32)
    y = jnp.zeros(128, dtype=jnp.int32)
    np.testing.assert_array_equal(kernel(x, y), x[jnp.sum(y)])

  def test_bool_array(self):
    x = jnp.ones((8, 128), dtype=jnp.bool)

    @functools.partial(
        self.pallas_call,
        out_shape=jax.ShapeDtypeStruct.like(x),
    )
    def kernel(x_ref, o_ref):
      o_ref[...] = jnp.logical_or(x_ref[...], True)

    self.assertTrue(kernel(x).all())

  def test_no_outputs(self):
    x = jnp.arange(256, dtype=jnp.int32)
    kernel = self.pallas_call(lambda x_ref: None, ())
    self.assertAllClose(kernel(x), ())

  def test_out_shape_is_singleton_tuple(self):
    x = jnp.arange(1024, dtype=jnp.int32).reshape((8, 128))
    kernel = self.pallas_call(lambda x_ref, o1_ref: None, out_shape=(x,))
    result = kernel(x)
    self.assertIsInstance(result, tuple)
    self.assertLen(result, 1)

  def test_out_shape_is_list(self):
    a = jnp.arange(1024, dtype=jnp.int32).reshape((8, 128))
    kernel = self.pallas_call(lambda x_ref, o1_ref: None, out_shape=[a])
    # TODO(necula): we normalize out_shape to a tuple, we shouldn't.
    self.assertIsInstance(kernel(a), tuple)

  def test_out_shape_no_grid(self):
    o_ref_shape = None

    @functools.partial(
        self.pallas_call,
        out_shape=jax.ShapeDtypeStruct((128,), dtype=np.int32),
    )
    def kernel(o_ref):
      nonlocal o_ref_shape
      o_ref_shape = o_ref.shape
      o_ref[...] = jnp.zeros_like(o_ref)

    _ = kernel()
    self.assertEqual(o_ref_shape, (128,))

  def test_out_shape_no_block_spec(self):
    o_ref_shape = None

    @functools.partial(
        self.pallas_call,
        out_shape=jax.ShapeDtypeStruct((128,), dtype=np.int32),
        grid=(1,),
    )
    def kernel(o_ref):
      nonlocal o_ref_shape
      o_ref_shape = o_ref.shape
      o_ref[...] = jnp.full(o_ref.shape, pl.program_id(0))

    pids = kernel()
    self.assertEqual(o_ref_shape, (128,))
    self.assertAllClose(pids, jnp.zeros(o_ref_shape, dtype=np.int32))

  def test_block_spec_no_block_shape_and_no_index_map(self):
    o_ref_shape = None

    @functools.partial(
        self.pallas_call,
        out_shape=jax.ShapeDtypeStruct((128,), dtype=np.int32),
        out_specs=pl.BlockSpec(),
        grid=(1,),
    )
    def kernel(o_ref):
      nonlocal o_ref_shape
      o_ref_shape = o_ref.shape
      o_ref[...] = jnp.full(o_ref.shape, pl.program_id(0))

    pids = kernel()
    self.assertEqual(o_ref_shape, (128,))
    self.assertAllClose(pids, jnp.zeros(o_ref_shape, dtype=np.int32))

  def test_block_spec_no_block_shape(self):
    o_ref_shape = None

    @functools.partial(
        self.pallas_call,
        out_shape=jax.ShapeDtypeStruct((128,), dtype=np.int32),
        out_specs=pl.BlockSpec(None, lambda i: i),
        grid=(1,),
    )
    def kernel(o_ref):
      nonlocal o_ref_shape
      o_ref_shape = o_ref.shape
      o_ref[...] = jnp.full(o_ref.shape, pl.program_id(0))

    pids = kernel()
    self.assertEqual(o_ref_shape, (128,))
    self.assertAllClose(pids, jnp.zeros(o_ref_shape, dtype=np.int32))

  def test_block_spec_no_index_map(self):
    o_ref_shape = None

    @functools.partial(
        self.pallas_call,
        out_shape=jax.ShapeDtypeStruct((128,), dtype=np.int32),
        out_specs=pl.BlockSpec((128,)),
        grid=(1,),
    )
    def kernel(o_ref):
      nonlocal o_ref_shape
      o_ref_shape = o_ref.shape
      o_ref[...] = jnp.full(o_ref.shape, pl.program_id(0))

    pids = kernel()
    self.assertEqual(o_ref_shape, (128,))
    self.assertAllClose(pids, jnp.zeros(o_ref_shape, dtype=np.int32))

  def test_store_reshaped_ref(self):
    shape1, shape2 = (4, 3), (2, 6)

    @functools.partial(
        self.pallas_call,
        out_shape=jax.ShapeDtypeStruct(shape1, jnp.float32),
    )
    def kernel(x_ref, o_ref):
      o_ref.reshape(shape2)[...] = x_ref.reshape(shape2)[...]

    x = jnp.arange(12, dtype=jnp.float32).reshape(shape1)
    y = kernel(x)
    np.testing.assert_array_equal(y, x)


class PallasTPUTest(PallasTest):

  def setUp(self):
    if not jtu.test_device_matches(["tpu"]):
      self.skipTest("Only works on TPU devices")
    if not pltpu:
      self.skipTest("Pallas TPU is not available")
    super().setUp()

  def test_store_reshaped_ref(self):
    if not self.INTERPRET:
      self.skipTest("Requires TPU sublane tiling (tested in tpu_pallas_test.py)")
    super().test_store_reshaped_ref()


class PallasMGPUTest(PallasTest):

  def setUp(self):
    if not jtu.is_cuda_compute_capability_at_least("9.0"):
      self.skipTest("Only works on a GPU with capability >= sm90")
    if not plmgpu:
      self.skipTest("Pallas Mosaic GPU is not available")
    super().setUp()
    self.enter_context(
        mgpu.core.artificial_shared_memory_limit(jtu._SMEM_SIZE_BOUND_FOR_TESTS)
    )

  def pallas_call(self, *args, **kwargs):
    assert "compiler_params" not in kwargs
    if self.INTERPRET:
      raise self.skipTest("Mosaic GPU does not support interpret mode.")
    from jax._src.pallas.mosaic_gpu import pallas_call
    return pallas_call.pallas_call(
        *args, compiler_params=plmgpu.CompilerParams(), **kwargs
    )

  def skip_if_x64(self):
    if floatx == jnp.float64:
      self.skipTest("Mosaic GPU does not support float64.")

  def test_store_reshaped_ref(self):
    self.skipTest(
      "Mosaic GPU layout inference does not support this reshape."
    )
    self.skip_if_x64()
    super().test_store_reshaped_ref()

  def test_add_one(self):
    self.skip_if_x64()
    super().test_add_one()

  def test_add_one_1d(self):
    self.skip_if_x64()
    super().test_add_one_1d()

  def test_add_one_2d(self):
    self.skip_if_x64()
    super().test_add_one_2d()

  def test_bool_array(self):
    self.skipTest("Mosaic GPU does not support bool arrays.")


class PallasInterpretTest(PallasTest):
  INTERPRET = True

  def setUp(self):
    if not jtu.test_device_matches(["cpu"]):
      self.skipTest("Only works on CPU devices")
    super().setUp()


class PallasCallTest(ptu.PallasTPUTest):

  def setUp(self):
    super().setUp()
    self.enter_context(mgpu.core.artificial_shared_memory_limit(jtu._SMEM_SIZE_BOUND_FOR_TESTS))

  @jtu.skip_on_devices("gpu")  # TODO: RET_CHECK failure
  def test_block_spec_with_padding(self):
    if jtu.test_device_matches(["tpu"]) and not self.INTERPRET:
      self.skipTest("On TPU the test works only in interpret mode")
    def f(*, shape, block_shape):
      def kernel(o1_ref):
        assert o1_ref.shape == block_shape
        o1_ref[...] = jnp.full(o1_ref.shape, pl.program_id(0))

      return self.pallas_call(kernel,
                              jax.ShapeDtypeStruct(shape, dtype=np.int32),
                              grid=((shape[0] + block_shape[0] - 1) // block_shape[0],),
                              out_specs=pl.BlockSpec(block_shape, lambda i: i))()
    # No padding
    pids = f(shape=(8,), block_shape=(2,))
    self.assertAllClose(pids,
                        np.array([0, 0, 1, 1, 2, 2, 3, 3], dtype=np.int32))
    # Pad the last block
    pids = f(shape=(8,), block_shape=(3,))
    self.assertAllClose(pids,
                        np.array([0, 0, 0, 1, 1, 1, 2, 2], dtype=np.int32))
    # Works even if the shape is smaller than 1 block
    pids = f(shape=(3,), block_shape=(8,))
    self.assertAllClose(pids,
                        np.array([0, 0, 0], dtype=np.int32))

  @parameterized.parameters("int32", "float32")
  def test_block_spec_padding_is_nan(self, dtype_name):
    if not self.INTERPRET:
      self.skipTest("Only applicable for the interpret mode")

    dtype = np.dtype(dtype_name)
    def copy_kernel(x_ref, o_ref):
      o_ref[...] = x_ref[...]

    res = self.pallas_call(copy_kernel,
                           jax.ShapeDtypeStruct((6,), dtype=dtype),
                           grid=(1,),
                           in_specs=[pl.BlockSpec((6,), lambda i: 0)])(
        np.full((3,), 42, dtype=dtype)
    )
    expected_pad = {"int32": jnp.iinfo(np.int32).min,
                    "float32": np.nan}[dtype_name]
    self.assertAllClose(res,
                        np.array([42, 42, 42, expected_pad, expected_pad, expected_pad],
                                 dtype=dtype))

  def test_block_spec_mapped_dimension(self):
    if jtu.test_device_matches(["tpu"]) and not self.INTERPRET:
      self.skipTest("On TPU the test works only in interpret mode")
    @functools.partial(
        self.pallas_call,
        out_shape=jax.ShapeDtypeStruct((4,), jnp.float32),
        in_specs=[
            pl.BlockSpec((None, 4), lambda _: (0, 0)),
            pl.BlockSpec((None, 4), lambda _: (1, 0)),
        ],
        grid=1,
    )
    def add_vectors(x_ref, y_ref, o_ref):
      o_ref[:] = x_ref[:] + y_ref[:]
    xy = jnp.arange(8., dtype=np.float32).reshape((2, 4))
    out = add_vectors(xy, xy)
    out_ref = xy[0] + xy[1]
    np.testing.assert_allclose(out, out_ref)

  @jtu.parameterized_filterable(
      kwargs=[
          dict(shape=(), block_shape=()),
          dict(shape=(2,), block_shape=(2,)),
          dict(shape=(128,), block_shape=(64,)),
          dict(shape=(128,), block_shape=(128,)),
          dict(shape=(1024,), block_shape=(128,)),
          dict(shape=(2048,), block_shape=(256,)),
          dict(shape=(3072,), block_shape=(384,)),
          dict(shape=(2304,), block_shape=(1152,)),
          dict(shape=(4096,), block_shape=(2048,)),
          dict(shape=(256,), block_shape=(128,), dtype=np.int16),
          dict(shape=(256,), block_shape=(256,), dtype=np.int16),
          dict(shape=(1024,), block_shape=(256,), dtype=np.int16),
          dict(shape=(2048,), block_shape=(512,), dtype=np.int16),
          dict(shape=(3072,), block_shape=(768,), dtype=np.int16),
          dict(shape=(2560,), block_shape=(1280,), dtype=np.int16),
          dict(shape=(512,), block_shape=(256,), dtype=np.int8),
          dict(shape=(512,), block_shape=(512,), dtype=np.int8),
          dict(shape=(1024,), block_shape=(512,), dtype=np.int8),
          dict(shape=(2048,), block_shape=(512,), dtype=np.int8),
          dict(shape=(3072,), block_shape=(1536,), dtype=np.int8),
          dict(shape=(2, 2), block_shape=(2, 2)),
          dict(shape=(3, 3), block_shape=(3, 3)),
          dict(shape=(4, 2), block_shape=(2, 2)),
          dict(shape=(6, 2, 2), block_shape=(2, 2, 2)),
          dict(shape=(6, 2, 2), block_shape=(3, 2, 2)),
          dict(shape=(16, 128), block_shape=(8, 128)),
          dict(shape=(6, 16, 128), block_shape=(2, 8, 128)),
          dict(shape=(6, 16, 128), block_shape=(3, 8, 128)),
          dict(shape=(16, 64), block_shape=(8, 64)),
          dict(shape=(16, 128), block_shape=(4, 128)),
          dict(shape=(16, 128), block_shape=(2, 128)),
          dict(shape=(16, 128), block_shape=(8, 64)),
          # Blocks larger than the number of lands and sublanes.
          dict(shape=(9, 128), block_shape=(9, 64)),
          dict(shape=(9, 128), block_shape=(9, 128)),
          dict(shape=(18, 128), block_shape=(9, 128)),
          dict(shape=(8, 129), block_shape=(8, 129)),
          dict(shape=(9, 129), block_shape=(8, 129)),
          dict(shape=(9, 129), block_shape=(9, 129)),
          # Tiling of small arrays
          dict(shape=(1, 128), block_shape=(4, 128)),
          dict(shape=(2, 128), block_shape=(4, 128)),
          dict(shape=(3, 128), block_shape=(4, 128)),
          dict(shape=(5, 128), block_shape=(8, 128)),
      ]
  )
  def test_block_spec_valid_block_shapes(self, *,
                                         shape, block_shape,
                                         dtype=np.int32):
    if not jtu.is_device_tpu_at_least(4) and (
        (shape == (1024,) and block_shape == (128,) and dtype == np.int32)
        or (shape == (1024,) and block_shape == (256,) and dtype == np.int16)
        or (shape == (1024,) and block_shape == (512,) and dtype == np.int8)
        or (shape == (2048,) and block_shape == (512,) and dtype == np.int8)
    ):
      self.skipTest(
          "TPU v3 or older requires at least 128*packing*2 block size"
      )
    rank = len(shape)
    assert rank == len(block_shape)
    def copy_kernel(x_ref, o_ref):
      o_ref[...] = x_ref[...]

    grid = [(sd + bd - 1) // bd for sd, bd in zip(shape, block_shape)]
    x = np.arange(math.prod(shape), dtype=dtype).reshape(shape)

    test_context = contextlib.nullcontext()
    if jtu.test_device_matches(["tpu"]) and not self.INTERPRET:
      if rank < 1:
        test_context = self.assertRaisesRegex(
            ValueError,
            "TPU lowering currently supports only blocks of rank >= 1")

      if rank == 1:
        block_shape_is_power_of_2 = (block_shape[0] & (block_shape[0] - 1)) == 0

        chunk_size = (
            pltpu.get_tpu_info().num_sublanes * pltpu.get_tpu_info().num_lanes
        )
        feasible_block_shape = (
            block_shape[0] == shape[0]
            or block_shape[0] % chunk_size == 0
            or (
                block_shape_is_power_of_2
                and block_shape[0] >= 128 * 4 // np.dtype(dtype).itemsize
            )
        )
        if not feasible_block_shape:
          test_context = self.assertRaisesRegex(
              ValueError,
              "The Pallas TPU lowering currently requires that rank 1 block"
              " shapes, either",
          )

      if rank > 1:
        bs0, bs1, as0, as1 = (
            block_shape[-1],
            block_shape[-2],
            shape[-1],
            shape[-2],
        )
        # Blocks with 1, 2 or 4 rows are retiled by the pipeline DMAs, if they
        # have at least as many rows as are packed into a sublane.
        retiled = (
            bs1 in (1, 2, 4)
            and bs1 >= 4 // np.dtype(dtype).itemsize
            and jtu.is_libtpu_at_least("0.0.54")
        )
        evenly_divisible = (bs0 == as0 or bs0 % 128 == 0) and (
            bs1 == as1 or bs1 % 8 == 0 or retiled
        )
        if not evenly_divisible:
          test_context = self.assertRaisesRegex(
              ValueError,
              "last two dimensions of your block shape are divisible by 8"
              " and 128",
          )

    elif jtu.test_device_matches(["gpu"]) and not self.INTERPRET:
      block_size = math.prod(block_shape)
      block_size_is_power_2 = 0 == (block_size & (block_size - 1))
      if not block_size_is_power_2:
        test_context = self.assertRaisesRegex(
            Exception,
            "array arguments and results whose size is a power of 2")

    with test_context:
      res = self.pallas_call(
          copy_kernel,
          jax.ShapeDtypeStruct.like(x),
          grid=grid,
          in_specs=[pl.BlockSpec(block_shape, lambda *indices: indices)],
          out_specs=pl.BlockSpec(block_shape, lambda *indices: indices),
      )(x)
      self.assertAllClose(res, x)

  def test_const_args(self):
    # See https://github.com/jax-ml/jax/issues/21557.
    # to_store will be hoisted as a constant. Choose distinct shapes from in/outs.
    to_store = np.arange(128, dtype=np.float32).reshape((1, 128))
    x = np.arange(16 * 128, dtype=np.float32).reshape((16, 128))

    @functools.partial(
        self.pallas_call,
        out_shape=jax.ShapeDtypeStruct((64, 128), x.dtype),
        grid=(2,),
        in_specs=[pl.BlockSpec((8, 128), lambda i: (i, 0))],
        out_specs=pl.BlockSpec((32, 128), lambda i: (i, 0)),
    )
    def kernel(src, dst):
      dst[0:1] = to_store

    with self.assertRaisesRegex(
        ValueError,
        "The kernel function .* captures constants"):
      kernel(x)

  @parameterized.named_parameters(*[
    (f"m_{m}_n_{n}_k_{k}_dtype_{dtype}_bm_{block_size_m}_"
     f"bn_{block_size_n}_bk_{block_size_k}", m, n, k, dtype,
     block_size_m, block_size_n, block_size_k)
      for m in [512, 1024]
      for k in [512]
      for n in [512, 1024]
      for dtype in ["float32", "float16"]
      for block_size_m in [64, 128]
      for block_size_n in [64, 128]
      for block_size_k in [32]
      if block_size_m <= m and block_size_n <= n and block_size_k <= k
    ])
  def test_matmul_block_spec(self, m, n, k, dtype, bm, bn, bk):
    if jtu.test_device_matches(["tpu"]) and not self.INTERPRET:
      self.skipTest("On TPU the test works only in interpret mode")
    k1, k2 = random.split(random.key(0))
    x = random.normal(k1, (m, k), dtype=dtype)
    y = random.normal(k2, (k, n), dtype=dtype)
    out = matmul_block_spec(x, y, bm=bm, bn=bn, bk=bk,
                            interpret=self.INTERPRET)
    expected = jnp.matmul(
        x, y, preferred_element_type=jnp.float32, precision="high"
    ).astype(dtype)
    np.testing.assert_allclose(out, expected, atol=0.05, rtol=0.05)

  def test_unused_ref(self):
    if jtu.test_device_matches(["tpu"]) and not self.INTERPRET:
      self.skipTest("On TPU the test works only in interpret mode")
    m, n = 16, 32
    @functools.partial(
        self.pallas_call,
        out_shape=jax.ShapeDtypeStruct((m, n), jnp.float32),
    )
    def dummy(_, o_ref):
      o_ref[jnp.arange(m)[:, None], jnp.arange(n)[None, :]] = jnp.ones_like(
          o_ref
      )

    key = random.key(0)
    x = random.normal(key, (m, n))
    np.testing.assert_allclose(dummy(x), jnp.ones_like(x), atol=1e-5, rtol=1e-5)

  def test_using_pallas_slice(self):
    if jtu.test_device_matches(["tpu"]) and not self.INTERPRET:
      self.skipTest("On TPU the test works only in interpret mode")
    m, n = 32, 4
    out_shape = jax.ShapeDtypeStruct((4, n), floatx)
    @functools.partial(
        self.pallas_call,
        out_shape=out_shape,
    )
    def slice_kernel(x_ref, y_ref):
      y_ref[:4, :4] = x_ref[:4, :4]
    x = random.normal(random.key(0), (m, n))
    y = slice_kernel(x)
    y_ref = x[:4]
    np.testing.assert_allclose(y, y_ref, atol=1e-2, rtol=1e-2)

  def test_pallas_trace_cache(self):
    if jtu.test_device_matches(["tpu"]) and not self.INTERPRET:
      self.skipTest("On TPU the test works only in interpret mode")
    trace_count = 0
    @functools.partial(
        self.pallas_call, out_shape=jax.ShapeDtypeStruct((), jnp.float32),
    )
    def add_one(x_ref, o_ref):
      nonlocal trace_count
      o_ref[()] = x_ref[()] + 1.
      trace_count += 1

    @jax.jit
    def f(x):
      return add_one(add_one(x))

    x = jnp.array(0., dtype=jnp.float32)
    self.assertEqual(f(x), 2.)
    self.assertEqual(trace_count, 1)

  def test_pallas_call_under_disable_jit(self):
    @functools.partial(
        self.pallas_call, out_shape=jax.ShapeDtypeStruct((8,), jnp.float32),
    )
    def add_one(x_ref, o_ref):
      o_ref[...] = x_ref[...] + 1.

    x = jnp.arange(8, dtype=jnp.float32)

    result = add_one(x)
    np.testing.assert_array_equal(result, x + 1.)

    with jax.disable_jit():
      result = add_one(x)
      np.testing.assert_array_equal(result, x + 1.)

  def test_pallas_call_fori_loop_over_refs_under_disable_jit(self):
    if jtu.test_device_matches(["tpu"]) and not self.INTERPRET:
      self.skipTest("TODO: error on TPU")

    @functools.partial(
        self.pallas_call, out_shape=jax.ShapeDtypeStruct((), jnp.int32),
    )
    def sum_range(n_ref, o_ref):
      o_ref[...] = 0
      def body(i, o_ref):
        o_ref[...] += i
        return o_ref
      lax.fori_loop(0, n_ref[...], body, o_ref)

    n = jnp.array(5, dtype=jnp.int32)

    result = sum_range(n)
    self.assertEqual(result, 10)

    with jax.disable_jit():
      result = sum_range(n)
      self.assertEqual(result, 10)

  @parameterized.parameters(
      ("float32", None),
      ("float32", jax.lax.Precision.DEFAULT),
      ("float32", jax.lax.Precision.HIGH),
      ("float32", jax.lax.Precision.HIGHEST),
      ("float32", jax.lax.DotAlgorithmPreset.DEFAULT),
      ("float32", jax.lax.DotAlgorithmPreset.F16_F16_F32),
      ("float32", jax.lax.DotAlgorithmPreset.BF16_BF16_F32),
      ("float32", jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X3),
      ("float32", jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X6),
      ("float32", jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X9),
      ("float32", jax.lax.DotAlgorithmPreset.TF32_TF32_F32),
      ("float32", jax.lax.DotAlgorithmPreset.TF32_TF32_F32_X3),
      ("float32", jax.lax.DotAlgorithmPreset.F32_F32_F32),
      ("bfloat16", None),
      ("bfloat16", jax.lax.Precision.DEFAULT),
      ("bfloat16", jax.lax.Precision.HIGHEST),
      ("bfloat16", jax.lax.DotAlgorithmPreset.DEFAULT),
      ("bfloat16", jax.lax.DotAlgorithmPreset.BF16_BF16_F32),
  )
  def test_dot_precision(self, dtype, precision):
    if not jtu.test_device_matches(["gpu", "tpu"]):
      self.skipTest("`DotAlgorithmPreset` only supported on GPU and TPU.")
    if (
        jtu.test_device_matches(["tpu"])
        and dtype == "bfloat16"
        and not jtu.is_device_tpu_at_least(4)
    ):
      self.skipTest("bf16 matmul operands require TPU v4 or newer.")
    if (
        jtu.test_device_matches(["tpu"])
        and isinstance(precision, jax.lax.DotAlgorithmPreset)
        and precision
        not in (
            jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X3,
            jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X6,
            jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X9,
        )
    ):
      self.skipTest(f"{precision} is not supported on TPU.")
    # TODO(ivyzheng): Remove once jaxlib and libtpu versions are rolled up.
    if (
        jtu.test_device_matches(["tpu"])
        and precision == jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X9
        and (xla_version < 97 or not jtu.is_libtpu_at_least("0.0.55"))
    ):
      self.skipTest(
          "BF16_BF16_F32_X9 requires xla_version >= 97 and libtpu >= 0.0.55."
      )

    @functools.partial(
        self.pallas_call,
        out_shape=jax.ShapeDtypeStruct((32, 64), jnp.float32),
    )
    def dot_kernel(x_ref, y_ref, o_ref):
      o_ref[()] = jnp.dot(
          x_ref[()],
          y_ref[()],
          precision=precision,
          preferred_element_type=o_ref.dtype,
      )

    key0, key1 = random.split(random.key(0))
    x = random.normal(key0, (32, 16), dtype=dtype)
    y = random.normal(key1, (16, 64), dtype=dtype)
    expected = jnp.dot(
        x,
        y,
        precision=jax.lax.Precision.HIGHEST,
        preferred_element_type=jnp.float32,
    )
    if dtype == "bfloat16" or precision in (
        jax.lax.Precision.HIGHEST,
        jax.lax.DotAlgorithmPreset.F32_F32_F32,
        jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X6,
        jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X9,
    ):
      atol = 5e-6
    elif precision in (
        jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X3,
        jax.lax.DotAlgorithmPreset.TF32_TF32_F32_X3,
    ):
      atol = 5e-4
    else:
      atol = 5e-2
    self.assertAllClose(dot_kernel(x, y), expected, atol=atol, rtol=atol / 10)

  @parameterized.parameters(jnp.int8, jnp.uint8)
  def test_integer_dot(self, dtype):
    if jtu.test_device_matches(["tpu"]) and not jtu.is_device_tpu_at_least(5):
      self.skipTest("`int8` dot is only supported on v5 TPUs and newer.")
    if jnp.issubdtype(dtype, jnp.unsignedinteger):
      self.skipTest("Not currently supported.")

    @functools.partial(
        self.pallas_call,
        out_shape=jax.ShapeDtypeStruct((32, 64), jnp.int32),
    )
    def dot_kernel(x_ref, y_ref, o_ref):
      o_ref[()] = jnp.dot(
          x_ref[()], y_ref[()], preferred_element_type=o_ref.dtype
      )

    key0, key1 = random.split(random.key(0))
    kwargs = dict(minval=jnp.iinfo(dtype).min, maxval=jnp.iinfo(dtype).max + 1,
                  dtype=dtype)
    # TODO(cjfj): Investigate why this fails on GPU with `k == 16`.
    x = random.randint(key0, (32, 128), **kwargs)
    y = random.randint(key1, (128, 64), **kwargs)
    expected = jnp.dot(x, y, preferred_element_type=jnp.int32)
    self.assertAllClose(dot_kernel(x, y), expected, atol=0.0, rtol=0.0)

  def test_dot_with_vector(self):
    if not jtu.test_device_matches(["gpu"]) or self.INTERPRET:
      self.skipTest(
          "jnp.dot is only restricted to 2D on GPU in non-interpret mode."
      )

    @functools.partial(
        self.pallas_call,
        out_shape=jax.ShapeDtypeStruct((32,), jnp.float32),
    )
    def dot_kernel(x_ref, y_ref, o_ref):
      o_ref[()] = jnp.dot(x_ref[()], y_ref[()])

    key0, key1 = random.split(random.key(0))
    x = random.normal(key0, (32, 64), dtype=jnp.float32)
    y = random.normal(key1, (64,), dtype=jnp.float32)
    with self.assertRaisesRegex(Exception, "must be 2D"):
      dot_kernel(x, y)

  @parameterized.parameters(jnp.int4, jnp.uint4)
  def test_subbyte_load(self, dtype):
    if not jtu.test_device_matches(["gpu"]):
      self.skipTest("`[u]int4` loads only supported on GPU.")

    x = jnp.arange(-128, 128, dtype=jnp.int8)

    @functools.partial(self.pallas_call, out_shape=x)
    def copy_kernel(x_ref, o_ref):
      o_ref[()] = x_ref[()].astype(jnp.int8)

    expected = x.astype(dtype).astype(jnp.int8)
    self.assertAllClose(copy_kernel(x.astype(dtype)), expected)

  @parameterized.parameters(jnp.int4, jnp.uint4)
  def test_subbyte_load_non_contiguous(self, dtype):
    if not jtu.test_device_matches(["gpu"]):
      self.skipTest("`[u]int4` loads only supported on GPU.")

    x = jnp.arange(-128, 64, dtype=jnp.int8)
    expected = x.astype(dtype).astype(jnp.int8)[::3]

    @functools.partial(self.pallas_call, out_shape=expected)
    def copy_kernel(x_ref, o_ref):
      o_ref[()] = x_ref[::3].astype(jnp.int8)

    self.assertAllClose(copy_kernel(x.astype(dtype)), expected)

  @parameterized.parameters(True, False)
  def test_float8_e4m3b11fnuz_dot(self, transpose):
    if not jtu.test_device_matches(["tpu"]) or not jtu.is_device_tpu_at_least(5):
      self.skipTest("`float8_e4m3b11fnuz` dot only supported on TPU.")
    if jtu.is_device_tpu(7, "x"):
      self.skipTest("Unsupported type for matmul.")

    dtype = jnp.float8_e4m3b11fnuz
    x = jax.random.normal(jax.random.key(0), (2048, 1024), dtype=jnp.bfloat16)
    y = jax.random.normal(jax.random.key(1), (1024, 1024), dtype=dtype)
    if transpose:
      expected = x @ y.T.astype(jnp.bfloat16)
    else:
      expected = x @ y.astype(jnp.bfloat16)

    @functools.partial(
        self.pallas_call,
        in_specs=(pl.BlockSpec(), pl.BlockSpec()),
        out_shape=expected,
    )
    def dot_kernel(x_ref, y_ref, o_ref):
      o_ref[...] = jnp.einsum(
          "mk,nk->mn" if transpose else "mk,kn->mn",
          x_ref[...],
          y_ref[...],
          preferred_element_type=jnp.float32,
      ).astype(o_ref.dtype)

    self.assertAllClose(dot_kernel(x, y), expected)

  @parameterized.parameters(
      ((32,), 2, 0), ((32, 64), 4, 0), ((32, 16), 8, 1), ((32, 16, 2), 16, 1)
  )
  def test_split(self, shape, num_parts, axis):
    if jtu.test_device_matches(["tpu"]) and shape[axis] == num_parts:
      self.skipTest("TPU doesn't support fully split axis.")

    x = jax.random.normal(jax.random.key(0), shape)
    expected = jnp.split(x, num_parts, axis)

    @functools.partial(self.pallas_call, out_shape=expected)
    def kernel(x_ref, *o_ref):
      x_parts = jnp.split(x_ref[()], num_parts, axis)
      for o_ref, x_part in zip(o_ref, x_parts):
        o_ref[...] = x_part

    self.assertAllClose(kernel(x), expected)


class PallasCallInterpretTest(PallasCallTest):
  INTERPRET = True


class PallasCallDCETest(jtu.JaxTestCase):

  def add_one(self, x, compiler_params=None):
    def kernel(x_ref, o_ref):
      o_ref[...] = x_ref[...] + 1.
    return pl.pallas_call(
        kernel, out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
        interpret=True, compiler_params=compiler_params)(x)

  def num_pallas_calls_after_dce(self, f, *args):
    jaxpr = jax.make_jaxpr(f)(*args).jaxpr
    dced, _ = pe.dce_jaxpr(jaxpr, [True] * len(jaxpr.outvars))
    return sum(e.primitive.name == "pallas_call" for e in dced.eqns)

  def test_dce_unused_outputs(self):
    x = jnp.ones(8)
    self.assertEqual(
        self.num_pallas_calls_after_dce(lambda x: (self.add_one(x), x)[1], x), 0)
    self.assertEqual(self.num_pallas_calls_after_dce(self.add_one, x), 1)

  def test_dce_has_side_effects(self):
    if not pltpu:
      self.skipTest("Pallas TPU is not available")
    x = jnp.ones(8)
    for has_side_effects, expected in [
        (False, 0), (True, 1),
        (pltpu.SideEffectType.PURE, 0),
        (pltpu.SideEffectType.DATAFLOW_SIDE_EFFECTING, 0),
        (pltpu.SideEffectType.SIDE_EFFECTING, 1)]:
      with self.subTest(has_side_effects=has_side_effects):
        params = pltpu.CompilerParams(has_side_effects=has_side_effects)
        f = lambda x: (self.add_one(x, compiler_params=params), x)[1]
        self.assertEqual(self.num_pallas_calls_after_dce(f, x), expected)

  def test_dce_has_side_effects_nested_jit(self):
    if not pltpu:
      self.skipTest("Pallas TPU is not available")
    x = jax.ShapeDtypeStruct((8, 128), jnp.float32)

    def kernel(x_ref, o_ref):
      o_ref[...] = x_ref[...]

    def count_after_dce(f, *args, prim="jit"):
      jaxpr = jax.make_jaxpr(f)(*args).jaxpr
      dced, _ = pe.dce_jaxpr(jaxpr, [True] * len(jaxpr.outvars))
      return sum(e.primitive.name == prim for e in dced.eqns)

    def count_tpu_calls(f, *args):
      return (
          jax.jit(f).trace(*args).lower(lowering_platforms=("tpu",)).as_text()
          .count("tpu_custom_call")
      )

    for has_side_effects, expected in [
        (False, 0), (True, 1),
        (pltpu.SideEffectType.PURE, 0),
        (pltpu.SideEffectType.DATAFLOW_SIDE_EFFECTING, 0),
        (pltpu.SideEffectType.SIDE_EFFECTING, 1)]:
      params = pltpu.CompilerParams(has_side_effects=has_side_effects)
      call = pl.pallas_call(kernel, out_shape=x, compiler_params=params)
      inner_jit = jax.jit(call)
      inner_pl_kernel = jax.jit(
          pl.kernel(
              pltpu.sync_copy,
              out_type=x,
              mesh=pltpu.TensorCoreMesh(axis_name="core", num_cores=1),
              compiler_params=params,
          )
      )
      with self.subTest(has_side_effects=has_side_effects):
        outer_jit = lambda z: (inner_jit(z), z * 2)[1]
        self.assertEqual(count_after_dce(outer_jit, x), expected)
        self.assertEqual(count_tpu_calls(outer_jit, x), expected)

        outer_mpmd = lambda z: (inner_pl_kernel(z), z * 2)[1]
        self.assertEqual(count_after_dce(outer_mpmd, x), expected)
        if jtu.is_device_tpu():
          self.assertEqual(count_tpu_calls(outer_mpmd, x), expected)

        scan_fn = lambda z: (
            lax.scan(lambda c, _: (call(c), None), z, None, length=2), z * 2
        )[1]
        self.assertEqual(count_tpu_calls(scan_fn, x), expected)

        cond_fn = lambda p, z: (lax.cond(p, call, lambda y: y, z), z * 2)[1]
        self.assertEqual(
            count_tpu_calls(cond_fn, jax.ShapeDtypeStruct((), jnp.bool_), x),
            expected,
        )

  def test_dce_has_side_effects_transforms(self):
    if not pltpu:
      self.skipTest("Pallas TPU is not available")
    x = jax.ShapeDtypeStruct((8, 128), jnp.float32)
    bx = jax.ShapeDtypeStruct((4, 8, 128), jnp.float32)

    def kernel(x_ref, o_ref):
      o_ref[...] = x_ref[...]

    params = pltpu.CompilerParams(has_side_effects=True)
    inner = jax.jit(pl.pallas_call(kernel, out_shape=x, compiler_params=params))

    for name, f, args in [
        ("vmap", lambda z: (jax.vmap(inner)(z), z * 2)[1], (bx,)),
        ("jvp", lambda z: jax.jvp(lambda w: (inner(w), w * 2)[1], (z,), (z,)),
         (x,)),
        ("grad", jax.grad(lambda a, b: (inner(b), jnp.sum(a * 2))[1]), (x, x)),
        ("remat", lambda z: (jax.checkpoint(lambda w: (inner(w), w * 2)[1])(z),
                             z * 2)[1], (x,)),
    ]:
      with self.subTest(transform=name):
        text = jax.jit(f).trace(*args).lower(lowering_platforms=("tpu",)).as_text()
        self.assertEqual(text.count("tpu_custom_call"), 1)

  def test_dce_tpu_custom_call_side_effects(self):
    if not pltpu:
      self.skipTest("Pallas TPU is not available")
    from jax._src import tpu_custom_call
    x = jax.ShapeDtypeStruct((8, 128), jnp.float32)
    for tpu_se, expected in [
        (tpu_custom_call.TpuSideEffectType.PURE, 0),
        (tpu_custom_call.TpuSideEffectType.DATAFLOW_SIDE_EFFECTING, 0),
        (tpu_custom_call.TpuSideEffectType.SIDE_EFFECTING, 1),
    ]:
      with self.subTest(tpu_custom_call_se=tpu_se):
        @jax.jit
        def inner_tcc(z):
          return tpu_custom_call.tpu_custom_call_p.bind(
              z, config=None, has_side_effects=tpu_se, kernel_name="test",
              out_avals=(jax_core.ShapedArray(x.shape, x.dtype),),
              input_output_aliases=(), metadata=None,
          )[0]
        jaxpr = jax.make_jaxpr(lambda z: (inner_tcc(z), z)[1])(x).jaxpr
        dced, _ = pe.dce_jaxpr(jaxpr, [True])
        self.assertLen([e for e in dced.eqns if e.primitive.name == "jit"],
                       expected)

  def test_dce_profile_space_nested_jit(self):
    if not plmgpu:
      self.skipTest("Pallas Mosaic GPU is not available")
    x = jax.ShapeDtypeStruct((8, 16), jnp.float32)

    def kernel(x_ref, o_ref):
      o_ref[...] = x_ref[...]

    for profile_space, profile_dir, expected in [
        (0, "", 0), (1, self.create_tempdir().full_path, 1),
    ]:
      params = plmgpu.CompilerParams(
          profile_space=profile_space, profile_dir=profile_dir
      )
      for name, call in [
          ("pallas_call",
           pl.pallas_call(kernel, out_shape=x, compiler_params=params)),
          ("pl.kernel",
           pl.kernel(kernel, out_type=x, mesh=plmgpu.Mesh(),
                     compiler_params=params)),
      ]:
        with self.subTest(profile_space=profile_space, api=name):
          inner = jax.jit(call)
          jaxpr = jax.make_jaxpr(lambda v: (inner(v), v * 2)[1])(x).jaxpr
          dced, _ = pe.dce_jaxpr(jaxpr, [True] * len(jaxpr.outvars))
          self.assertLen(
              [e for e in dced.eqns if e.primitive.name == "jit"], expected
          )

  @parameterized.parameters([False, True])
  def test_dce_closed_over_ref(self, read_ref):
    def f(x):
      r = jax.new_ref(jnp.zeros_like(x))
      def kernel(x_ref, o_ref):
        r[...] = x_ref[...] * 2.
        o_ref[...] = x_ref[...]
      pl.pallas_call(kernel, out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
                     interpret=True)(x)
      return r[...] if read_ref else x
    jaxpr = jax.make_jaxpr(f)(jnp.ones(8)).jaxpr
    eqn, = [e for e in jaxpr.eqns if e.primitive.name == "pallas_call"]
    self.assertIsInstance(eqn.invars[0].aval, jax.ref.AbstractRef)
    dced, _ = pe.dce_jaxpr(jaxpr, [True])
    if read_ref:
      self.assertIn("pallas_call", [e.primitive.name for e in dced.eqns])
    else:
      self.assertEmpty(dced.eqns)


class PallasCallElementIndexingTest(ptu.PallasTPUTest):
  def setUp(self):
    super().setUp()

  def test_block_spec_element(self):
    def show_program_ids(
        *, shape, block_shape, grid,
    ):
      def kernel(o1_ref):
        assert o1_ref.shape == (8, 128)
        o1_ref[...] = jnp.full(o1_ref.shape, pl.program_id(0))

      return self.pallas_call(
          kernel,
          jax.ShapeDtypeStruct(shape, dtype=np.int32),
          grid=grid,
          out_specs=pl.BlockSpec(
              block_shape, lambda i: (8 * i, 0),
          ),
      )()

    # No padding
    pids = show_program_ids(
        shape=(16, 128),
        block_shape=(pl.Element(8), pl.Element(128)),
        grid=(2,),
    )
    expected_pids = np.array([[0] * 128] * 8 + [[1] * 128] * 8, dtype=np.int32)
    self.assertAllClose(pids, expected_pids)

    if jtu.test_device_matches(["gpu"]) and not self.INTERPRET:
      self.skipTest("TODO: padding not implemented on GPU yet")

    # Only high padding
    pids = show_program_ids(
        shape=(14, 128),
        block_shape=(pl.Element(8, (0, 2)), pl.Element(128, (0, 0))),
        grid=(2,),
    )
    expected_pids = np.array([[0] * 128] * 8 + [[1] * 128] * 6, dtype=np.int32)
    self.assertAllClose(pids, expected_pids)

    # Both low and high padding
    self.skipTest("TODO: low padding not supported yet")
    pids = show_program_ids(
        shape=(11, 128),
        block_shape=(pl.Element(8, (3, 2)), pl.Element(128, (0, 0))),
        grid=(2,),
    )
    expected_pids = np.array([[0] * 128] * 5 + [[1] * 128] * 6, dtype=np.int32)
    self.assertAllClose(pids, expected_pids)

  @parameterized.parameters("int32", "float32")
  def test_block_spec_element_padding_is_nan(self, dtype_name):
    if not self.INTERPRET:
      self.skipTest("Only applicable for the interpret mode")

    dtype = np.dtype(dtype_name)

    def copy_kernel(x_ref, o_ref):
      o_ref[...] = x_ref[...]

    res = self.pallas_call(
        copy_kernel,
        jax.ShapeDtypeStruct((6,), dtype=dtype),
        grid=(1,),
        in_specs=[
            pl.BlockSpec(
                (pl.Element(6, (1, 2)),), lambda i: 0,
            )
        ],
    )(np.full((3,), 42, dtype=dtype))
    expected_pad = {"int32": jnp.iinfo(np.int32).min, "float32": np.nan}[
        dtype_name
    ]
    self.assertAllClose(
        res,
        np.array(
            [expected_pad, 42, 42, 42, expected_pad, expected_pad], dtype=dtype
        ),
    )

  def test_element_indexing(self):
    shape = (16 * 8, 128)
    result_ty = jax.ShapeDtypeStruct((15 * 8, 128), jnp.float32)

    def kernel(x_ref, o_ref):
      o_ref[...] = x_ref[pl.ds(0, 8)] + x_ref[pl.ds(8, 8)]

    x = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    y = self.pallas_call(
        kernel,
        grid=(15,),
        in_specs=(
            pl.BlockSpec(
                (pl.Element(2 * 8), pl.Element(128)), lambda i: (i * 8, 0),
            ),
        ),
        out_specs=pl.BlockSpec((8, 128), lambda i: (i, 0)),
        out_shape=result_ty,
    )(x)
    ref = []
    for i in range(15):
      block = x[i * 8 : i * 8 + 2 * 8]
      ref.append(block[0:8] + block[8:16])
    ref = np.concatenate(ref, axis=0)
    np.testing.assert_array_equal(y, ref)

  def test_unblocked_indexing_with_padding(self):
    if jtu.test_device_matches(["gpu"]) and not self.INTERPRET:
      self.skipTest("TODO: padding not implemented on GPU yet")

    shape = (8, 128)
    result_ty = jax.ShapeDtypeStruct((8, 128), jnp.float32)

    def kernel(x_ref, y_ref):
      y_ref[...] = x_ref[pl.ds(0, 8)]

    x = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    y = self.pallas_call(
        kernel,
        grid=(1,),
        in_specs=(
            pl.BlockSpec(
                (pl.Element(2 * 8, (0, 8)), pl.Element(128)),
                lambda i: (0, 0),
            ),
        ),
        out_specs=pl.BlockSpec((8, 128), lambda i: (0, 0)),
        out_shape=result_ty,
    )(x)
    np.testing.assert_array_equal(y, x)


class PallasCallElementIndexingInterpretTest(PallasCallElementIndexingTest):
  INTERPRET = True


class PallasCallBoundedSliceIndexingTest(ptu.PallasTest):

  def setUp(self):
    super().setUp()
    if not jtu.is_device_tpu():
      self.skipTest("Only applicable for TPU")

  def test_block_spec_bounded_slice_static(self):
    shape = (16, 8, 128)
    def kernel(x_ref, o_ref):
      o_ref[...] = x_ref[...]

    x = jnp.arange(np.prod(shape), dtype=np.int32).reshape(shape)
    with self.assertRaisesRegex(NotImplementedError,
                                "Unsupported block dimension type:"):
      _ = self.pallas_call(
          kernel,
          jax.ShapeDtypeStruct((8, 8, 128), dtype=np.int32),
          grid=(1,),
          in_specs=(
              pl.BlockSpec(
                  (pl.BoundedSlice(8), 8, 128), lambda i: (pl.ds(4, 8), 0, 0),
              ),
          ),
          out_specs=pl.BlockSpec(
              (8, 8, 128), lambda i: (0, 0, 0),
          ),
      )(x)


class ApiErrorTest(ptu.PallasTPUTest):

  def setUp(self):
    super().setUp()

  def test_pallas_call_kernel_args_mismatch(self):
    a = np.arange(256, dtype=np.int32)
    f = self.pallas_call(lambda x_ref: None,  # Missing o_ref
                         out_shape=a)
    with self.assertRaisesRegex(
        TypeError,
        "takes 1 positional argument but 2 were given"):
      f(a)

  @parameterized.named_parameters(
      ("array", 0),
      ("empty_tuple", ())
  )
  def test_pallas_call_error_kernel_returns_something(self, returns):
    a = np.arange(256, dtype=np.int32)
    # The kernel should not return anything
    def my_kernel(x_ref, o1_ref, o2_ref):
      return returns
    f = self.pallas_call(my_kernel,
                         out_shape=(a, a))
    with self.assertRaisesRegex(
        ValueError,
        "The kernel function .* my_kernel at .*pallas_test.py:.* should return None"):
      f(a)

  def test_pallas_call_kernel_with_no_signature_returns_something(self):
    a = np.arange(256, dtype=np.int32)
    f = self.pallas_call(lambda *args: 0,  # Returns 0
                         out_shape=a)
    with self.assertRaisesRegex(
        ValueError,
        "The kernel function .* at .*pallas_test.py:.* should return None"):
      f(a)

  def test_pallas_call_in_specs_not_a_sequence(self):
    a = np.arange(256, dtype=np.int32)
    with self.assertRaisesRegex(
        ValueError,
        "`in_specs` must be a tuple or a list"):
      _ = self.pallas_call(lambda x_ref, o1_ref: None,
                           out_shape=a,
                           in_specs=pl.BlockSpec((4,), lambda: 0))

  def test_pallas_call_in_specs_mismatch_inputs(self):
    a = np.arange(256, dtype=np.int32)
    f = self.pallas_call(lambda x_ref, o1_ref: None,
                         out_shape=a,
                         in_specs=[pl.BlockSpec((4,), lambda: 0),
                                   pl.BlockSpec((4,), lambda: 0)])
    with self.assertRaisesRegex(
        ValueError,
        re.compile("Pytree for `in_specs` and `inputs` do not match. "
                   "There are 1 mismatches, including:"
                   ".* at \\[1\\], `in_specs` is a pytree leaf but "
                   "`inputs` is a.*", re.DOTALL)):
      f(a, dict(a=a))

  def test_pallas_call_index_map_wrong_number_of_arguments(self):
    a = np.arange(256, dtype=np.int32)
    f = self.pallas_call(lambda x_ref, o1_ref: None,
                         out_shape=a,
                         in_specs=[pl.BlockSpec((4,), lambda i, j: 0)])
    with self.assertRaisesRegex(
        TypeError,
        "missing 2 required positional arguments: 'i' and 'j'"):
      f(a)

  def test_pallas_call_index_map_wrong_number_of_results(self):
    a = np.arange(256, dtype=np.int32)
    def my_index_map():
      return 0, 0
    f = self.pallas_call(lambda x_ref, o_ref: None,
                         out_shape=a,
                         in_specs=[pl.BlockSpec((4,), my_index_map)])
    with self.assertRaisesRegex(
        ValueError,
        "Index map function my_index_map at .*pallas_test.py.* "
        "for args\\[0\\] must return 1 values to match .*"
        "Currently returning 2 values."):
      f(a)

  def test_pallas_call_index_map_pytree_input_wrong_number_of_results(self):
    a = np.arange(256, dtype=np.int32)
    def my_index_map():
      return 0, 0
    f = self.pallas_call(lambda x_ref, o_ref: None,
                         out_shape=a,
                         in_specs=[dict(one=pl.BlockSpec((4,), my_index_map),
                                        two=pl.BlockSpec((8,), my_index_map))])
    with self.assertRaisesRegex(
        ValueError,
        "Index map function my_index_map at .*pallas_test.py.* "
        "for args\\[0\\]\\['one'\\] must return 1 values to match .*"
        "Currently returning 2 values."):
      f(dict(one=a, two=a))

  def test_pallas_call_index_map_wrong_return_type(self):
    a = np.arange(256, dtype=np.int32)
    def my_index_map(i):
      return 5.
    f = self.pallas_call(lambda x_ref, o_ref: None,
                         out_shape=a,
                         grid=(1,),
                         in_specs=[pl.BlockSpec((4,), my_index_map)])
    with self.assertRaisesRegex(
        ValueError,
        "Index map function my_index_map at .*pallas_test.py.* "
        "for args\\[0\\] must return integer scalars. Output\\[0\\] has "
        "type .*float"):
      f(a)

  def test_pallas_call_index_map_wrong_return_shape(self):
    a = np.arange(256, dtype=np.int32)
    def my_index_map(i):
      return jnp.arange(4, dtype=np.int32)
    f = self.pallas_call(lambda x_ref, o_ref: None,
                         out_shape=a,
                         grid=(1,),
                         in_specs=[pl.BlockSpec((4,), my_index_map)])
    with self.assertRaisesRegex(
        ValueError,
        "Index map function my_index_map at .*pallas_test.py.* "
        "for args\\[0\\] must return integer scalars. Output\\[0\\] has "
        "type .*int32\\[4\\]"):
      f(a)

  def test_pallas_call_index_map_captures_consts(self):
    a = np.arange(256, dtype=np.int32)
    index_map_result = np.array([0], dtype=np.int32)
    f = self.pallas_call(lambda x_ref, o1_ref: None,
                         out_shape=a,
                         grid=(1,),
                         in_specs=[pl.BlockSpec((4,),
                                                lambda i: jnp.array(index_map_result)[i])])
    with self.assertRaisesRegex(
        ValueError,
        "Index map function .* for args\\[0\\] must not capture constants:"):
      f(a)

  def test_pallas_call_out_specs_mismatch_shape(self):
    a = np.arange(256, dtype=np.int32)
    f = self.pallas_call(lambda x_ref, o1_ref: None,
                         out_shape=[a, a],
                         out_specs=[pl.BlockSpec((6,), lambda i: i)])
    with self.assertRaisesRegex(
        ValueError,
        re.compile("Pytree for `out_specs` and `out_shape` do not match. There are 1 mismatches, including:"
         ".* `out_specs` is a tuple of length 1 but `out_shape` is a tuple of length 2.*", re.DOTALL)):
      f(a)

  def test_pallas_call_block_shape_ndim_mismatch(self):
    a = np.arange(256, dtype=np.int32)
    f = self.pallas_call(lambda x_ref, o1_ref: None,
                         out_shape=[a],
                         in_specs=[pl.BlockSpec((1, 1), lambda: (0, 0))])
    with self.assertRaisesRegex(
        ValueError,
        "Block shape for args\\[0\\] .* must have the same number of dimensions as the "
        "array shape"):

      f(a)

    f = self.pallas_call(lambda x_ref, o1_ref: None,
                         out_shape=[a],
                         out_specs=[pl.BlockSpec((1, 1), lambda: 0)])
    with self.assertRaisesRegex(
        ValueError,
        "Block shape for outputs\\[0\\] .* must have the same number of dimensions as the "
        "array shape"):
      f(a)

  def test_pallas_call_input_output_aliases_errors(self):
    x = np.arange(8 * 128, dtype=np.int32).reshape((8, 128))

    with self.assertRaisesRegex(
        ValueError,
        "input_output_aliases contains the mapping '2:0' with input index 2 "
        "outside the range .*"):
      self.pallas_call(lambda x_ref, y_ref, o1_ref: None,
                       out_shape=[x],
                       input_output_aliases={2: 0})(x, x)

    with self.assertRaisesRegex(
        ValueError,
        "input_output_aliases contains the mapping '1:1' with output index 1 "
        "outside the range .*"):
      self.pallas_call(lambda x_ref, y_ref, o1_ref: None,
                       out_shape=[x],
                       input_output_aliases={1: 1})(x, x)

    y = np.concatenate([x, x], axis=0)
    with self.assertRaisesRegex(
        ValueError,
        "input_output_aliases contains the mapping '1:0' referring to "
        "input\\[1\\] with abstract value .*int32\\[16,128\\].* "
        "output\\[0\\] with a different abstract value .*int32\\[8,128\\]"):
      self.pallas_call(lambda x_ref, y_ref, o1_ref: None,
                       out_shape=[x],
                       input_output_aliases={1: 0})(x, y)

    with self.assertRaisesRegex(
        ValueError,
        "input_output_aliases contains the mapping '1:0' referring to "
        "input\\[1\\] with abstract value .*int32\\[8,128\\].* "
        "output\\[0\\] with a different abstract value .*float32\\[8,128\\]"):
      self.pallas_call(lambda x_ref, y_ref, o1_ref: None,
                       out_shape=[jax.ShapeDtypeStruct(x.shape, jnp.float32)],
                       input_output_aliases={1: 0})(x, x)

  def test_pallas_error_for_ref_to_jax(self):
    m, n, k = 8, 16, 32

    @functools.partial(
        self.pallas_call,
        out_shape=jax.ShapeDtypeStruct((m, n), jnp.float32),
    )
    def dot_general_kernel(x_ref, y_ref, o_ref):
      o_ref[...] = jax.lax.dot_general(x_ref, y_ref, (((2), (1)), ((1,), (2,))))

    key1, key2 = random.split(random.key(0))
    x = random.normal(key1, (m, k), dtype=jnp.float32)
    y = random.normal(key2, (k, n), dtype=jnp.float32)
    with self.assertRaisesRegex(
        ValueError,
        r"Attempting to pass a Ref"
        r" Ref<default>{float32\[8,32\]}"
        r" to a primitive: dot_general -- did you forget to unpack \(\[...\]\)"
        r" the ref?",
    ):
      dot_general_kernel(x, y)

  def test_pallas_error_for_writing_ref_to_ref(self):
    @functools.partial(
        self.pallas_call, out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
    )
    def kernel(x_ref, o_ref):
      o_ref[...] = x_ref

    x = jnp.ones((8, 128), dtype=jnp.float32)
    with self.assertRaisesRegex(
        ValueError, "Cannot store a Ref into another Ref",
    ):
      kernel(x)


class ApiErrorInterpretTest(ApiErrorTest):
  INTERPRET = True


class PallasCallInputOutputAliasingTest(ptu.PallasTPUTest):

  def setUp(self):
    super().setUp()

  def test_vector_input_output_aliasing(self):
    # Input needs to be big so it doesn't fit in VMEM
    size = 1024
    if jtu.is_device_cuda() or jtu.is_device_rocm():
      # Reduce the size on GPU to avoid OOM.
      size = 256
    x = jnp.ones((32, size, size))
    expected = x + 1

    def kernel(x_ref, y_ref):
      y_ref[...] = x_ref[...] + 1.
    @jax.jit(donate_argnums=(0,))
    def f(x):
      return self.pallas_call(
          kernel,
          out_shape=x,
          in_specs=[pl.BlockSpec((None, size, size), lambda i: (i, 0, 0))],
          out_specs=pl.BlockSpec((None, size, size), lambda i: (i, 0, 0)),
          grid=(x.shape[0],),
          input_output_aliases={0: 0},
      )(x)
    o = f(x)
    np.testing.assert_array_equal(o, expected)
    compiled = f.lower(jax.ShapeDtypeStruct.like(x)).compile()
    mem_analysis = compiled.memory_analysis()
    expected_num_bytes = np.prod(x.shape) * x.dtype.itemsize
    self.assertEqual(mem_analysis.alias_size_in_bytes, expected_num_bytes)
    self.assertEqual(mem_analysis.temp_size_in_bytes, 0)

  def test_scalar_input_output_aliasing(self):
    x = jnp.array([41.0], dtype=jnp.float32)
    expected = x + 1.0

    def kernel(x_ref, y_ref):
      y_ref[0] = x_ref[0] + 1.0

    shape = jax.ShapeDtypeStruct.like(x)
    scalar_smem_spec = pl.BlockSpec(
        block_shape=(1,), index_map=lambda *_: (0,), memory_space=pltpu.SMEM
    )

    @jax.jit(donate_argnums=(0,))
    def f(x_in):
      return self.pallas_call(
          kernel,
          out_shape=shape,
          in_specs=[scalar_smem_spec],
          out_specs=scalar_smem_spec,
          grid=(1,),
          input_output_aliases={0: 0},
      )(x_in)

    o = f(x)
    np.testing.assert_array_equal(o, expected)
    with self.assertRaisesRegex(RuntimeError, "Array has been deleted"):
      print(x)

  def test_mixed_scalar_vector_input_output_aliasing(self):
    x_scalar = jnp.array([41.0], dtype=jnp.float32)
    x_vector = jnp.arange(1024, dtype=jnp.float32).reshape((8, 128))
    expected_scalar = x_scalar + 1.0
    expected_vector = x_vector + 1.0

    def kernel(scalar_in_ref, vector_in_ref, scalar_out_ref, vector_out_ref):
      scalar_out_ref[0] = scalar_in_ref[0] + 1.0
      vector_out_ref[:] = vector_in_ref[:] + 1.0

    scalar_shape = jax.ShapeDtypeStruct.like(x_scalar)
    vector_shape = jax.ShapeDtypeStruct.like(x_vector)
    scalar_spec = pl.BlockSpec(
        block_shape=(1,), index_map=lambda *_: (0,), memory_space=pltpu.SMEM
    )
    vector_spec = pl.BlockSpec(
        block_shape=x_vector.shape, index_map=lambda *_: (0,) * x_vector.ndim
    )

    @jax.jit(donate_argnums=(0, 1))
    def f(x_scalar_in, x_vector_in):
      return self.pallas_call(
          kernel,
          out_shape=(scalar_shape, vector_shape),
          in_specs=[scalar_spec, vector_spec],
          out_specs=[scalar_spec, vector_spec],
          grid=(1,),
          input_output_aliases={
              0: 0,
              1: 1,
          },
      )(x_scalar_in, x_vector_in)

    o_scalar, o_vector = f(x_scalar, x_vector)
    np.testing.assert_array_equal(o_scalar, expected_scalar)
    np.testing.assert_array_equal(o_vector, expected_vector)
    with self.assertRaisesRegex(RuntimeError, "Array has been deleted"):
      print(x_scalar)
    with self.assertRaisesRegex(RuntimeError, "Array has been deleted"):
      print(x_vector)


class PallasCallInputOutputAliasingInterpretTest(ptu.PallasTest):
  INTERPRET = True


class PallasControlFlowTest(ptu.PallasTPUTest):

  def setUp(self):
    super().setUp()
    if self.INTERPRET:
      self.skipTest("Control flow not supported in interpret mode yet.")

  def test_loop_with_unused_i_no_int(self):
    @functools.partial(
        self.pallas_call,
        out_shape=jax.ShapeDtypeStruct((4,), jnp.int32),
    )
    def f(x_ref, y_ref):
      def body(_, acc):
        return acc + x_ref[...]
      y_ref[...] = lax.fori_loop(
          0, 3, body, jnp.zeros((4,), jnp.int32))

    np.testing.assert_allclose(np.arange(1, 5) * 3,
                                f(jnp.arange(1, 5, dtype=jnp.int32)))

  def test_loop_with_unused_i_with_unused_int(self):
    @functools.partial(
        self.pallas_call,
        out_shape=jax.ShapeDtypeStruct((4,), jnp.int32),
    )
    def f(x_ref, y_ref):
      def body(_, carry):
        i, acc = carry
        return i + 1, acc + x_ref[...]
      y_ref[...] = lax.fori_loop(
          0, 3, body, (0, jnp.zeros((4,), jnp.int32)))[1]

    np.testing.assert_allclose(np.arange(1, 5) * 3,
                                f(jnp.arange(1, 5, dtype=jnp.int32)))

  def test_loop_with_unused_i_with_used_int(self):
    @functools.partial(
        self.pallas_call,
        out_shape=jax.ShapeDtypeStruct((4,), jnp.int32),
    )
    def f(x_ref, y_ref):
      def body(_, carry):
        i, j, acc = carry
        return i + 1, j * 2, acc + x_ref[...] + j * 0
      y_ref[...] = lax.fori_loop(
          0, 3, body, (0, 0, jnp.zeros((4,), jnp.int32)))[2]

    np.testing.assert_allclose(np.arange(1, 5) * 3,
                                f(jnp.arange(1, 5, dtype=jnp.int32)))

  def test_scan_with_extensive_inputs(self):
    @functools.partial(
        self.pallas_call,
        out_shape=jax.ShapeDtypeStruct((4,), jnp.int32),
    )
    def f(y_ref):
      def body(carry, x):
        i, acc = carry
        return (i + 1, acc + x), ()
      y_ref[...] = lax.scan(
          body, (0, jnp.zeros_like(y_ref)), jnp.zeros((4, 4), jnp.int32))[0][1]

    with self.assertRaisesRegex(
        ValueError, r"Scan with 1 extensive argument\(s\) is not supported"
    ):
      f()

  def test_scan_with_extensive_outputs(self):
    @functools.partial(
        self.pallas_call,
        out_shape=jax.ShapeDtypeStruct((4,), jnp.int32),
    )
    def f(y_ref):
      def body(i,_):
        return i + 1,  i
      y_ref[...] = lax.scan(body, 0, jnp.zeros((4,), jnp.int32))[1]

    with self.assertRaisesRegex(
        ValueError, r"Scan with 1 extensive output\(s\) is not supported"
    ):
      f()

  def test_loop_with_float64_carry(self):
    if jtu.test_device_matches(["tpu"]) and not self.INTERPRET:
      self.skipTest("TODO: error on TPU")

    # Test that the jnp.zeros(f64) loop init_val is actually f64, and that
    # fori_loop handles i64 index variables, i.e. error: 'scf.for' op  along
    # control flow edge from Region #0 to Region #0: source type #0
    # 'tensor<4xf64>' should match input type #0 'tensor<4xf32>'
    with config.enable_x64(True):
      @functools.partial(
          self.pallas_call,
          out_shape=jax.ShapeDtypeStruct((4,), jnp.float64),
      )
      def f(x_ref, y_ref):
        def body(i, acc):
          return acc + x_ref[...]
        y_ref[...] = lax.fori_loop(
            0, 3, body, jnp.zeros((4,), jnp.float64))

      np.testing.assert_allclose(np.arange(1, 5.) * 3,
                                 f(jnp.arange(1, 5., dtype=jnp.float64)))

  def test_cond_simple(self):
    if jtu.test_device_matches(["tpu"]) and not self.INTERPRET:
      self.skipTest("TODO: error on TPU")

    arg = jnp.float32(0.)
    @functools.partial(self.pallas_call,
                       out_shape=jax.ShapeDtypeStruct(arg.shape, jnp.float32),
                   )
    def f(branch_ref, x_ref, y_ref):
      y_ref[...] = lax.switch(
          branch_ref[...],
          (lambda x: x**2, lambda x: -x),
          x_ref[...])
    y = f(jnp.int32(0), arg + 3.)
    self.assertEqual(y, 9.)
    y = f(jnp.int32(1), arg + 2.)
    self.assertEqual(y, -2.)

  def test_cond_threebranch(self):
    if jtu.test_device_matches(["tpu"]) and not self.INTERPRET:
      self.skipTest("TODO: error on TPU")

    arg = jnp.float32(0.)
    @functools.partial(
        self.pallas_call,
        out_shape=jax.ShapeDtypeStruct(arg.shape, jnp.float32),
    )
    def f(branch_ref, x_ref, y_ref):
      y_ref[...] = lax.switch(
          branch_ref[...],
          (lambda x: x**2, lambda x: -x, lambda x: -x**2),
          x_ref[...])
    y = f(jnp.int32(0), arg + 3.)
    self.assertEqual(y, 9.)
    y = f(jnp.int32(1), arg + 2.)
    self.assertEqual(y, -2.)
    y = f(jnp.int32(2), arg + 4.)
    self.assertEqual(y, -16.)

  @parameterized.parameters(1, 2, 4, 8)
  def test_cond_vectors(self, block_size):
    if jtu.test_device_matches(["tpu"]) and not self.INTERPRET:
      self.skipTest("TODO: error on TPU")
    arg = jnp.float32([0.] * 8)
    @functools.partial(
        self.pallas_call,
        out_shape=jax.ShapeDtypeStruct(arg.shape, jnp.float32),
        in_specs=[
            pl.BlockSpec((), lambda _: ()),
            pl.BlockSpec((block_size,), lambda i: i),
        ],
        out_specs=pl.BlockSpec((block_size,), lambda i: i),
        grid=pl.cdiv(arg.shape[0], block_size),
    )
    def f(branch_ref, x_ref, y_ref):
      y_ref[...] = lax.switch(
          branch_ref[...],
          (lambda x: x**2, lambda x: -x),
          x_ref[...])
    y = f(jnp.int32(0), arg + 3.)
    np.testing.assert_allclose(y, arg + 9.)
    y = f(jnp.int32(1), arg + 2.)
    np.testing.assert_allclose(y, arg - 2.)

  @parameterized.parameters(1, 2, 4, 8)
  def test_cond_threebranch_vectors(self, block_size):
    if jtu.test_device_matches(["tpu"]) and not self.INTERPRET:
      self.skipTest("TODO: error on TPU")
    arg = jnp.float32([0.] * 8)
    @functools.partial(
        self.pallas_call,
        out_shape=jax.ShapeDtypeStruct(arg.shape, jnp.float32),
        in_specs=[
            pl.BlockSpec((), lambda _: ()),
            pl.BlockSpec((block_size,), lambda i: i),
        ],
        out_specs=pl.BlockSpec((block_size,), lambda i: i),
        grid=pl.cdiv(arg.shape[0], block_size),
    )
    def f(branch_ref, x_ref, y_ref):
      y_ref[...] = lax.switch(
          branch_ref[...],
          (lambda x: x**2, lambda x: -x, lambda x: -x**2),
          x_ref[...])
    y = f(jnp.int32(0), arg + 3.)
    np.testing.assert_allclose(y, arg + 9.)
    y = f(jnp.int32(1), arg + 2.)
    np.testing.assert_allclose(y, arg - 2.)
    y = f(jnp.int32(2), arg + 4.)
    np.testing.assert_allclose(y, arg - 16.)

  @parameterized.parameters(*itertools.product([1, 8], [1, 2, 4]))
  def test_cond_threebranch_matrix_out(self, bx, by):
    if jtu.test_device_matches(["tpu"]) and not self.INTERPRET:
      self.skipTest("TODO: error on TPU")
    x = jnp.arange(64.)[:, None]
    y = jnp.arange(128.0)[None, :]

    @functools.partial(
        self.pallas_call,
        out_shape=jax.ShapeDtypeStruct((x.shape[0], y.shape[1]), floatx),
        in_specs=[
            pl.BlockSpec((), lambda _, __: ()),
            pl.BlockSpec((bx, 1), lambda i, _: (i, 0)),
            pl.BlockSpec((1, by), lambda _, j: (0, j)),
        ],
        out_specs=pl.BlockSpec((bx, by), lambda i, j: (i, j)),
        grid=(pl.cdiv(x.shape[0], bx), pl.cdiv(y.shape[1], by)),
    )
    def f(branch_ref, x_ref, y_ref, o_ref):
      o_ref[...] = lax.switch(
          branch_ref[...],
          (lambda x, y: (x - y)**2,
           lambda x, y: -jnp.abs(x - y),
           lambda x, y: jnp.sqrt(jnp.abs(x - y))),
          x_ref[...],
          y_ref[...])
    np.testing.assert_allclose(f(jnp.int32(0), x, y), (x - y)**2)
    np.testing.assert_allclose(f(jnp.int32(1), x, y), -jnp.abs(x - y))
    np.testing.assert_allclose(f(jnp.int32(2), x, y), jnp.sqrt(jnp.abs(x - y)))

  def test_nested_conds(self):
    def kernel(y_ref):
      def select(pred, x, y, nesting=0):
        def _true():
          if nesting == 0:
            return x + 1
          return select(x == nesting, x, y, nesting=nesting - 1)

        def _false():
          if nesting == 0:
            return y + 1
          return select(y == nesting, x, y, nesting=nesting - 1)

        return jax.lax.cond(pred, _true, _false)

      j = pl.program_id(0)
      j = select(j == 0, j, j, nesting=4)
      y_ref[...] = j * jnp.ones_like(y_ref)

    pl.pallas_call(
        kernel,
        grid=(1,),
        out_specs=pl.BlockSpec((8, 128), lambda i: (0, 0)),
        out_shape=jax.ShapeDtypeStruct((8, 128), jnp.int32),
    )()
    return

  def test_conditional_write(self):
    if jtu.test_device_matches(["tpu"]) and not self.INTERPRET:
      self.skipTest("TODO: error on TPU")

    arg = jnp.arange(8, dtype=jnp.float32)
    @functools.partial(self.pallas_call,
                       out_shape=jax.ShapeDtypeStruct(arg.shape, jnp.float32),
                   )
    def f(branch_ref, x_ref, out_ref):
      out_ref[...] = -x_ref[...]
      def if_true(z):
        out_ref[4] = z
        return ()
      jax.lax.cond(branch_ref[...], if_true, lambda z: (), x_ref[6])
    np.testing.assert_allclose(f(jnp.bool_(True), arg),
                               jnp.float32([0., -1, -2, -3, 6, -5, -6, -7]))
    np.testing.assert_allclose(f(jnp.bool_(False), arg),
                               -arg)

    with self.assertRaisesRegex(ValueError, "Linearization failed"):
      _ = jax.grad(lambda x: jnp.sum(f(jnp.bool_(True), x)**2))(arg)
      # np.testing.assert_allclose(
      #     dx, jnp.float32([0., 2, 4, 6, 0, 10, 12 + 12, 14]))

  def test_scan_cond_vm_explicit_ref_arg(self):
    if jtu.test_device_matches(["tpu"]) and not self.INTERPRET:
      self.skipTest("TODO: error on TPU")

    program = jnp.int32([0, 1, 2, 3, 2])
    params = jnp.arange(len(program) * 3., dtype=jnp.float32)
    params = params.reshape(len(program), 3)
    x = jnp.arange(7., dtype=jnp.float32)
    bx = 4

    @jax.jit
    @functools.partial(
        self.pallas_call,
        out_shape=jax.ShapeDtypeStruct((x.shape[0],), jnp.float32),
        in_specs=[
            pl.BlockSpec(program.shape, lambda _: (0,)),  # program
            pl.BlockSpec(params.shape, lambda _: (0, 0)),  # params
            pl.BlockSpec((bx,), lambda i: (i,)),
        ],  # x
        out_specs=pl.BlockSpec((bx,), lambda i: (i,)),
        grid=pl.cdiv(x.shape[0], bx),
    )
    def f(program_ref, params_ref, x_ref, out_ref):
      x = x_ref[...]

      def body_fn(i, args):
        state, program_ref, params_ref = args
        opcode = program_ref[i]
        state = jax.lax.switch(
            opcode,
            (lambda state, params, i: state + params[i, 0] * 2.**i * x,
             lambda state, params, i: state + params[i, 1] * 2.**i * x,
             lambda state, params, i: state + params[i, 2] * 2.**i * x,
             lambda state, params, i: state + params[i, 1] * 2.**i * x,
             ),
            state, params_ref, i)
        return state, program_ref, params_ref
      out_ref[...] = jax.lax.fori_loop(
          0, len(program), body_fn,
          (jnp.zeros(x.shape, dtype=jnp.float32), program_ref, params_ref))[0]

    expected = (x * params[0, 0] +
                2 * x * params[1, 1] +
                4 * x * params[2, 2] +
                8 * x * params[3, 1] +
                16 * x * params[4, 2])
    np.testing.assert_allclose(f(program, params, x), expected)

    with self.assertRaisesRegex(ValueError, "Linearization failed"):
      jax.value_and_grad(lambda params, x: f(program, params, x).sum())(
          params, x)

  def test_scan_cond_vm_closing_over_ref(self):
    if jtu.test_device_matches(["tpu"]) and not self.INTERPRET:
      self.skipTest("TODO: error on TPU")

    # ** Difference is the closure over params_ref in the switch branches. **
    program = jnp.int32([0, 1, 2, 3, 2, -1])
    params = jnp.arange(len(program) * 3., dtype=jnp.float32)
    params = params.reshape(len(program), 3)
    x = jnp.arange(7., dtype=jnp.float32)
    bx = 4

    @jax.jit
    @functools.partial(
        self.pallas_call,
        out_shape=jax.ShapeDtypeStruct((x.shape[0],), jnp.float32),
        in_specs=[
            pl.BlockSpec(program.shape, lambda _: (0,)),  # program
            pl.BlockSpec(params.shape, lambda _: (0, 0)),  # params
            pl.BlockSpec((bx,), lambda i: (i,)),
        ],  # x
        out_specs=pl.BlockSpec((bx,), lambda i: (i,)),
        grid=pl.cdiv(x.shape[0], bx),
    )
    def f(program_ref, params_ref, x_ref, out_ref):
      x = x_ref[...]

      def body_fn(i, args):
        state, program_ref, params_ref = args
        opcode = program_ref[i] + 1
        state = jax.lax.switch(
            opcode,
            (lambda state, *_: state,
             lambda state, i: state + params_ref[i, 0] * 2.**i * x,
             lambda state, i: state + params_ref[i, 1] * 2.**i * x,
             lambda state, i: state + params_ref[i, 2] * 2.**i * x,
             lambda state, i: state + params_ref[i, 1] * 2.**i * x,
             ),
            state, i)
        return state, program_ref, params_ref
      out_ref[...] = jax.lax.fori_loop(
          0, len(program), body_fn,
          (jnp.zeros(x.shape, dtype=jnp.float32), program_ref, params_ref))[0]

    expected = (x * params[0, 0] +
                2 * x * params[1, 1] +
                4 * x * params[2, 2] +
                8 * x * params[3, 1] +
                16 * x * params[4, 2])
    np.testing.assert_allclose(f(program, params, x), expected)

    with self.assertRaisesRegex(ValueError, "Linearization failed"):
      jax.value_and_grad(lambda params, x: f(program, params, x).sum())(
          params, x)

  @parameterized.product(start=[0, 1, 2], stop=[6, 7, 8], step=[None, 3])
  def test_loop(self, start, stop, step):

    @functools.partial(
        self.pallas_call, out_shape=jax.ShapeDtypeStruct((128,), jnp.int32)
    )
    def f(x_ref, y_ref):
      y_ref[...] = x_ref[...]

      @pl.loop(
          jnp.int32(start),
          jnp.int32(stop),
          **{} if step is None else dict(step=jnp.astype(step, jnp.int32)),
      )
      def _(i):
        y_ref[...] += i

    x = jnp.zeros((128,), jnp.int32)
    np.testing.assert_array_equal(
        f(x), jnp.full_like(x, sum(range(start, stop, step or 1)))
    )

  def test_loop_accumulates(self):
    if jtu.test_device_matches(["tpu"]) and not self.INTERPRET:
      self.skipTest("TODO: error on TPU")

    @functools.partial(
        self.pallas_call, out_shape=jax.ShapeDtypeStruct((), jnp.int32)
    )
    def f(x_ref):
      x_ref[...] = pl.loop(0, 5, init_carry=32)(lambda i, acc: acc + i)

    self.assertEqual(f(), 42)  # 32 + 0 + 1 + 2 + 3 + 4 = 42

  def test_fori_loop_simple(self):
    if jtu.test_device_matches(["tpu"]) and not self.INTERPRET:
      self.skipTest("TODO: error on TPU")

    @functools.partial(self.pallas_call,
                       out_shape=jax.ShapeDtypeStruct((), jnp.int32))
    def f(x_ref, y_ref):
      y_ref[...] = x_ref[...]
      def body(i, _):
        y_ref[...] += 1
      lax.fori_loop(0, 5, body, None)
    y = f(0)
    self.assertEqual(y, 5)

  def test_fori_loop_with_nonzero_lower_bound(self):
    if jtu.test_device_matches(["tpu"]) and not self.INTERPRET:
      self.skipTest("TODO: error on TPU")

    @functools.partial(self.pallas_call,
                       out_shape=jax.ShapeDtypeStruct((), jnp.int32))
    def f(x_ref, y_ref):
      y_ref[...] = x_ref[...]
      def body(i, _):
        y_ref[...] += i
      lax.fori_loop(2, 5, body, None)
    y = f(6)
    self.assertEqual(y, 6 + 2 + 3 + 4)

  def test_fori_loop_accumulates(self):
    if jtu.test_device_matches(["tpu"]) and not self.INTERPRET:
      self.skipTest("TODO: error on TPU")

    @functools.partial(self.pallas_call,
                       out_shape=jax.ShapeDtypeStruct((), jnp.int32))
    def f(x_ref, y_ref):
      def body(i, acc):
        return acc + 1
      acc = lax.fori_loop(0, 5, body, 0)
      y_ref[...] = acc
    y = f(0)
    self.assertEqual(y, 5)

  def test_fori_loop_accumulates_with_index(self):
    if jtu.test_device_matches(["tpu"]) and not self.INTERPRET:
      self.skipTest("TODO: error on TPU")

    @functools.partial(self.pallas_call,
                       out_shape=jax.ShapeDtypeStruct((), jnp.int32))
    def f(x_ref, y_ref):
      def body(i, acc):
        return acc + i
      acc = lax.fori_loop(0, 5, body, 0)
      y_ref[...] = acc
    y = f(0)
    self.assertEqual(y, 10)

  def test_fori_loop_with_writing_to_index(self):
    if jtu.test_device_matches(["tpu"]) and not self.INTERPRET:
      self.skipTest("TODO: error on TPU")

    @functools.partial(self.pallas_call,
                       out_shape=jax.ShapeDtypeStruct((8,), jnp.int32))
    def f(y_ref):
      def body(i, _):
        y_ref[i] = i
      lax.fori_loop(0, y_ref.shape[0], body, None)
    y = f()
    np.testing.assert_allclose(y, jnp.arange(8))

  def test_fori_loop_with_dynamic_indices(self):
    if jtu.test_device_matches(["tpu"]) and not self.INTERPRET:
      self.skipTest("TODO: error on TPU")

    @functools.partial(self.pallas_call,
                       out_shape=jax.ShapeDtypeStruct((), jnp.int32))
    def f(lb_ref, ub_ref, y_ref):
      y_ref[...] = 0
      def body(i, a):
        y_ref[...] += i
        return a
      lax.fori_loop(lb_ref[...], ub_ref[...], body, 1)
    y = f(2, 5)
    np.testing.assert_allclose(y, 2 + 3 + 4)
    y = f(1, 8)
    np.testing.assert_allclose(y, sum(range(1, 8)))

  def test_simple_while(self):
    if jtu.test_device_matches(["tpu"]) and not self.INTERPRET:
      self.skipTest("TODO: error on TPU")

    @functools.partial(self.pallas_call,
                       out_shape=jax.ShapeDtypeStruct((), jnp.int32))
    def f(x_ref, y_ref):
      x = x_ref[...]
      y_ref[...] = 0
      def cond(x):
        return x < 5
      def body(x):
        y_ref[...] += 1
        return x + 1
      lax.while_loop(cond, body, x)
    y = f(0)
    self.assertEqual(y, 5)

  def test_simple_while_with_only_values(self):
    if jtu.test_device_matches(["tpu"]) and not self.INTERPRET:
      self.skipTest("TODO: error on TPU")

    @functools.partial(self.pallas_call,
                       out_shape=jax.ShapeDtypeStruct((), jnp.int32))
    def f(y_ref):
      def cond(acc):
        return acc < 5
      def body(acc):
        acc += 1
        return acc
      acc = lax.while_loop(cond, body, 0)
      y_ref[...] = acc
    y = f()
    self.assertEqual(y, 5)

  def test_while_with_dynamic_condition(self):
    if jtu.test_device_matches(["tpu"]) and not self.INTERPRET:
      self.skipTest("TODO: error on TPU")

    @functools.partial(self.pallas_call,
                       out_shape=jax.ShapeDtypeStruct((), jnp.int32))
    def f(i_ref, y_ref):
      y_ref[...] = 0
      n_iter = i_ref[...]
      def cond(i):
        return i < n_iter
      def body(i):
        y_ref[...] += 1
        return i + 1
      _ = lax.while_loop(cond, body, 0)

    self.assertEqual(f(1), 1)
    self.assertEqual(f(4), 4)
    self.assertEqual(f(100), 100)

  def test_vmap_of_while_with_dynamic_condition(self):
    if jtu.test_device_matches(["tpu"]) and not self.INTERPRET:
      self.skipTest("TODO: error on TPU")

    @functools.partial(self.pallas_call,
                       out_shape=jax.ShapeDtypeStruct((), jnp.int32))
    def f(i_ref, y_ref):
      y_ref[...] = 0
      n_iter = i_ref[...]
      def cond(i):
        return i < n_iter
      def body(i):
        y_ref[...] += 1
        return i + 1
      _ = lax.while_loop(cond, body, 0)

    x = jnp.array([1, 4, 100])
    np.testing.assert_array_equal(jax.vmap(f)(x), x)

  def test_range_while_loop(self):
    """Tests lowering of a while_loop which can reduce to a fori_loop."""

    def kernel(x_ref, r_ref):
      @pl.when(pl.program_id(0) == 0)
      def _():
        r_ref[0, 0] = 0

      def cond(carry):
        i, j = carry
        return i < j

      def body(carry):
        io, j = carry
        i = io - 128
        sl = jax.lax.div(i, 128)
        l = jax.lax.rem(i, 128)
        v = x_ref[0, sl, l]
        r_ref[0, 0] += v
        return io + 1, j

      i = 128
      j = 128 + 1024
      i, j = jax.lax.while_loop(cond, body, (i, j))

    x = jnp.arange(4096)
    x = jnp.reshape(x, [4, 8, 128])

    r = pl.pallas_call(
        kernel,
        grid=(1,),
        out_specs=pl.BlockSpec((1, 1), memory_space=smem_on_tpu()),
        out_shape=jax.ShapeDtypeStruct([1, 1], intx),
        in_specs=[
            pl.BlockSpec(
                (1, 8, 128),
                lambda i: (i, 0, 0),
                memory_space=smem_on_tpu(),
            )
        ],
    )(x)
    expected = jnp.sum(jnp.arange(1024))
    np.testing.assert_array_equal(r, expected)

  def test_fori(self):
    """Tests lowering of a while_loop which can reduce to a fori_loop."""

    def kernel(lb_ref, ub_ref, o_ref):
      o_ref[0, 0] = 0

      def body(i, _):
        o_ref[0, 0] += 1

      jax.lax.fori_loop(lb_ref[0, 0], ub_ref[0, 0], body, None)

    smem = pl.BlockSpec(memory_space=smem_on_tpu())
    r = pl.pallas_call(
        kernel,
        in_specs=(smem, smem),
        out_specs=smem,
        out_shape=jax.ShapeDtypeStruct([1, 1], jnp.int32),
    )(*(jnp.array([[x]]) for x in (2, 6)))
    np.testing.assert_array_equal(r, 4)

  def test_non_range_while_loop(self):
    """Tests lowering of a while_loop which cannot reduce to a fori_loop."""

    def kernel(x_ref, r_ref):
      def cond(state):
        i, s = state
        return jnp.logical_and(i < 1024, s < 1024)

      def body(state):
        i, s = state
        sl = jax.lax.div(i, jnp.astype(128, i.dtype))
        l = jax.lax.rem(i, jnp.astype(128, i.dtype))
        v = x_ref[sl, l]
        return i + 1, s + v

      _, r_ref[0, 0] = jax.lax.while_loop(
          cond, body, (jnp.int32(0), jnp.zeros((), intx)))

    x = jnp.arange(1024)
    x = jnp.reshape(x, [8, 128])

    r = pl.pallas_call(
        kernel,
        grid=(1,),
        out_specs=pl.BlockSpec((1, 1), memory_space=smem_on_tpu()),
        out_shape=jax.ShapeDtypeStruct([1, 1], intx),
        in_specs=[
            pl.BlockSpec(
                (8, 128),
                lambda i: (0, 0),
                memory_space=smem_on_tpu(),
            )
        ],
    )(x)
    np.testing.assert_array_equal(r, [[1035]])

  def test_vector_carry_while_loop(self):
    """Tests lowering of a while_loop which carries a vector quantity."""
    if jtu.test_device_matches(["gpu"]) and not self.INTERPRET:
      self.skipTest("TODO: slice not implemented on GPU")
    def kernel(x_ref, r_ref):

      def cond(v):
        return v[0, 0] < 16

      def body(v):
        return v * 2

      r_ref[:] = jax.lax.while_loop(cond, body, x_ref[:])

    x = jnp.full((8, 128), 3, dtype=jnp.int32)
    fn = pl.pallas_call(
        kernel,
        grid=(1,),
        in_specs=[pl.BlockSpec((8, 128), lambda i: (0, 0))],
        out_specs=pl.BlockSpec((8, 128), lambda i: (0, 0)),
        out_shape=jax.ShapeDtypeStruct((8, 128), jnp.int32),
    )
    r = fn(x)
    reduced = jnp.sum(r)
    # 3 -> 6 -> 12 -> 24
    np.testing.assert_array_equal(reduced, 1024 * 24)

  def test_vector_1d_slice_carry_while_loop(self):
    """Tests lowering of a while_loop which carries a sliced vector quantity."""
    if jtu.test_device_matches(["gpu"]) and not self.INTERPRET:
      self.skipTest("TODO: slice not implemented on GPU")

    def kernel(x_ref, r_ref):

      def cond(v):
        return v[0] < 16

      def body(v):
        return jnp.concatenate([v, v])[1:101] * 2

      r_ref[:] = jax.lax.while_loop(cond, body, x_ref[:])

    x = jnp.full((100,), 3, dtype=jnp.int32)
    fn = pl.pallas_call(
        kernel,
        grid=(1,),
        in_specs=[pl.BlockSpec((100,), lambda i: (0,))],
        out_specs=pl.BlockSpec((100,), lambda i: (0,)),
        out_shape=jax.ShapeDtypeStruct((100,), jnp.int32),
    )
    r = fn(x)
    reduced = jnp.sum(r)
    # 3 -> 6 -> 12 -> 24
    np.testing.assert_array_equal(reduced, 100 * 24)

  @parameterized.named_parameters(
      ('1x128', (1, 128)),
      ('2x128', (2, 128)),
      ('4x128', (4, 128)),
      ('8x128', (8, 128)),
      ('8x256', (8, 256)),
  )
  def test_while_loop_carry_memref(self, shape):
    """Tests a while loop carrying a memref."""

    # TODO(hmckenzie): Investigate further why this occurs.
    if shape == (1, 128):
      self.skipTest('memref<1x128> inexplicably doubles to 2x128.')

    def kernel(out_ref, bound):
      def cond(i):
        return i < bound

      def body(i):
        out_ref[0, i] = 2
        return i + 1

      jax.lax.while_loop(cond, body, 0)

    x = jnp.asarray([1, 1, 1, 1])
    x = jnp.asarray(x)
    x = jnp.pad(x, (0, np.prod(shape) - 4), constant_values=0)
    x = jnp.reshape(x, shape)
    kernel = functools.partial(kernel, bound=x.shape[1])

    fn = pl.pallas_call(
        kernel,
        grid=(1,),
        out_specs=[
            pl.BlockSpec(shape, lambda i: (0, 0), memory_space=smem_on_tpu()),
        ],
        out_shape=[
            jax.ShapeDtypeStruct(shape, jnp.int32),
        ],
    )
    y = fn()[0]
    np.testing.assert_array_equal(y[0, 0], 2)
    np.testing.assert_array_equal(y[0, 1], 2)
    np.testing.assert_array_equal(y[0, 2], 2)
    np.testing.assert_array_equal(y[0, 3], 2)

  def test_nested_while_loop(self):
    """Tests lowering a nested while_loop."""
    if jtu.test_device_matches(["gpu"]) and not self.INTERPRET:
      self.skipTest("TODO: assertion error on GPU")

    def kernel(in_key_ref, out_segment_count, out_size_ref, key_count):
      # Compute the length of contiguous segments of keys.

      def inner_cond(carry):
        i, prev_key = carry
        sl = jax.lax.div(i, 128)
        l = jax.lax.rem(i, 128)
        key = jax.lax.cond(
            i < key_count, lambda i: in_key_ref[sl, l], lambda i: -1, i
        )
        return jnp.logical_and(i < key_count, key == prev_key)

      def inner_body(carry):
        i, key = carry
        return i + 1, key

      def outer_cond(carry):
        i, _ = carry
        return i < key_count

      def outer_body(carry):
        i, next_out_idx = carry
        sl = jax.lax.div(i, 128)
        l = jax.lax.rem(i, 128)
        key = in_key_ref[sl, l]
        end, _ = jax.lax.while_loop(inner_cond, inner_body, (i + 1, key))

        sl = jax.lax.div(next_out_idx, 128)
        l = jax.lax.rem(next_out_idx, 128)
        out_size_ref[sl, l] = end - i
        return end, next_out_idx + 1

      _, count = jax.lax.while_loop(outer_cond, outer_body, (0, 0))
      out_segment_count[0, 0] = count

    keys = [4, 4, 4, 3, 2, 2, 7, 7, 7, 7]
    keys = jnp.asarray(keys)
    real_keys = keys.shape[0]
    key_count = 1024
    keys = jnp.pad(keys, (0, key_count - real_keys), constant_values=32768)
    keys = jnp.reshape(keys, (8, 128))
    kernel_fn = functools.partial(kernel, key_count=key_count)

    fn = pl.pallas_call(
        kernel_fn,
        grid=(1,),
        in_specs=[
            # keys.
            pl.BlockSpec((8, 128), lambda i: (0, 0), memory_space=smem_on_tpu()),
        ],
        out_specs=[
            # Segments found.
            pl.BlockSpec((1, 1), memory_space=smem_on_tpu()),
            # Segment sizes.
            pl.BlockSpec((8, 128), memory_space=smem_on_tpu()),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((1, 1), jnp.int32),
            jax.ShapeDtypeStruct((8, 128), jnp.int32),
        ],
    )
    count, sizes = fn(keys)
    np.testing.assert_equal(count[0, 0], jnp.asarray(5))
    np.testing.assert_equal(sizes[0, 0], jnp.asarray(3))
    np.testing.assert_equal(sizes[0, 1], jnp.asarray(1))
    np.testing.assert_equal(sizes[0, 2], jnp.asarray(2))
    np.testing.assert_equal(sizes[0, 3], jnp.asarray(4))
    np.testing.assert_equal(sizes[0, 4], jnp.asarray(key_count - real_keys))


class PallasControlFlowInterpretTest(PallasControlFlowTest):
  INTERPRET = True

AD_TEST_CASES = [
    ("square", lambda x: x * x),
    ("square_pow", lambda x: x ** 2),
    ("square_fn", jnp.square),
    ("add_one", lambda x: x + 1.),
    ("exp", jnp.exp),
    ("reciprocal", jnp.reciprocal),
    ("one_over_x", lambda x: 1. / x),
    ("recip_exp_sq", lambda x: jnp.reciprocal(jnp.exp(x) ** 2)),
    ("exp_neg_sq", lambda x: jnp.exp(-x) ** 2),
    ("sin", jnp.sin),
    ("tanh", jnp.tanh),
]


class PallasCallAutodifferentiationTest(ptu.PallasTPUTest):

  def setUp(self):
    super().setUp()
    if jtu.test_device_matches(["tpu"]):
      # TODO: most tests fail on TPU in non-interpret mode
      self.skipTest("On TPU the test works only in interpret mode")
    # TODO: improve tolerance setting
    self.tol = 1e-5
    self.grad_tol = jtu.default_gradient_tolerance[np.dtype(jnp.float32)]

  @parameterized.named_parameters(*AD_TEST_CASES)
  def test_jvp(self, impl):
    grad_tol = self.grad_tol
    if jtu.test_device_matches(["tpu"]) and "recip_exp_sq" in self._testMethodName:
      grad_tol = 1e-1

    @functools.partial(
        self.pallas_call, out_shape=jax.ShapeDtypeStruct((), floatx),
    )
    def pallas_impl(x_ref, o_ref):
      x = x_ref[()]
      o_ref[()] = impl(x)

    k1, k2 = random.split(random.key(0))
    x = random.normal(k1)
    t = random.normal(k2)
    out_primal, out_tangent = jax.jvp(pallas_impl, (x,), (t,))
    out_primal_ref, out_tangent_ref = jax.jvp(impl, (x,), (t,))
    np.testing.assert_allclose(out_primal, out_primal_ref, atol=self.tol,
                               rtol=self.tol)
    np.testing.assert_allclose(out_tangent, out_tangent_ref, atol=self.tol,
                               rtol=self.tol)
    jtu.check_grads(pallas_impl, (x,), modes=["fwd"], order=2,
                    atol=grad_tol, rtol=grad_tol)

  @parameterized.named_parameters(*AD_TEST_CASES)
  def test_pallas_around_grad(self, impl):
    @functools.partial(
        self.pallas_call,
        out_shape=jax.ShapeDtypeStruct((), floatx),
        name=self.id().split(".")[-1],
    )
    def pallas_impl(x_ref, o_ref):
      x = x_ref[()]
      o_ref[()] = jax.grad(impl)(x)

    x = random.normal(random.key(0))
    out_grad = pallas_impl(x)
    out_grad_ref = jax.grad(impl)(x)
    np.testing.assert_allclose(out_grad, out_grad_ref, atol=1e-5, rtol=1e-5)

  @parameterized.named_parameters(*AD_TEST_CASES)
  def test_jvp_slice(self, impl):
    grad_tol = self.grad_tol
    if jtu.test_device_matches(["tpu"]) and "tanh" in self._testMethodName:
      grad_tol = 1e-1

    @functools.partial(
        self.pallas_call, out_shape=jax.ShapeDtypeStruct((4,), floatx),
    )
    def pallas_impl(x_ref, o_ref):
      x = x_ref[jnp.arange(2)]
      o_ref[jnp.arange(2)] = jnp.zeros(2)
      o_ref[2 + jnp.arange(2)] = impl(x)

    k1, k2 = random.split(random.key(0))
    x = random.normal(k1, (8,))
    t = random.normal(k2, (8,))
    out_primal, out_tangent = jax.jvp(pallas_impl, (x,), (t,))
    out_primal_ref, out_tangent_ref = jax.jvp(
        lambda x: jnp.concatenate([jnp.zeros(2), impl(x[:2])]), (x,), (t,))
    np.testing.assert_allclose(out_primal, out_primal_ref, atol=self.tol,
                               rtol=self.tol)
    np.testing.assert_allclose(out_tangent, out_tangent_ref, atol=self.tol,
                               rtol=self.tol)
    jtu.check_grads(pallas_impl, (x,), modes=["fwd"], order=2,
                    atol=grad_tol, rtol=grad_tol)

  def test_jvp_symbolic_zero_input_tangents(self):
    # y and n get symbolic zero tangents, and they come before x with different
    # shapes, so x's tangent must be paired with x's block mapping.
    @functools.partial(
        self.pallas_call, out_shape=jax.ShapeDtypeStruct((4, 8), floatx),
    )
    def pallas_impl(y_ref, n_ref, x_ref, o_ref):
      o_ref[...] = jnp.sin(x_ref[...]) * y_ref[...] * n_ref[...].astype(floatx)

    k1, k2, k3 = random.split(random.key(0), 3)
    x = random.normal(k1, (4, 8))
    t = random.normal(k2, (4, 8))
    y = random.normal(k3, (1, 8))
    n = jnp.arange(8, dtype=intx).reshape(1, 8)
    f = lambda x: pallas_impl(y, n, x)
    f_ref = lambda x: jnp.sin(x) * y * n.astype(floatx)
    out_primal, out_tangent = jax.jvp(f, (x,), (t,))
    out_primal_ref, out_tangent_ref = jax.jvp(f_ref, (x,), (t,))
    np.testing.assert_allclose(out_primal, out_primal_ref, atol=self.tol,
                               rtol=self.tol)
    np.testing.assert_allclose(out_tangent, out_tangent_ref, atol=self.tol,
                               rtol=self.tol)
    jtu.check_grads(f, (x,), modes=["fwd"], order=2,
                    atol=self.grad_tol, rtol=self.grad_tol)

  def test_jvp_integer_output(self):
    @functools.partial(
        self.pallas_call,
        out_shape=(jax.ShapeDtypeStruct((8,), intx),
                   jax.ShapeDtypeStruct((8,), floatx)),
    )
    def pallas_impl(x_ref, s_ref, o_ref):
      s_ref[...] = (x_ref[...] > 0).astype(intx)
      o_ref[...] = jnp.sin(x_ref[...])

    k1, k2 = random.split(random.key(0))
    x = random.normal(k1, (8,))
    t = random.normal(k2, (8,))
    (s, out_primal), (s_dot, out_tangent) = jax.jvp(pallas_impl, (x,), (t,))
    np.testing.assert_array_equal(s, (x > 0).astype(intx))
    self.assertEqual(s_dot.dtype, dtypes.float0)
    np.testing.assert_allclose(out_primal, jnp.sin(x), atol=self.tol,
                               rtol=self.tol)
    np.testing.assert_allclose(out_tangent, jnp.cos(x) * t, atol=self.tol,
                               rtol=self.tol)

  def test_custom_jvp_call(self):
    @functools.partial(jax.custom_jvp, nondiff_argnums=(1,))
    def softmax(x, axis=-1):
      unnormalized = jnp.exp(x - jnp.max(x, axis, keepdims=True))
      return unnormalized / jnp.sum(unnormalized, axis, keepdims=True)

    @softmax.defjvp
    def softmax_jvp(axis, primals, tangents):
      (x,), (x_dot,) = primals, tangents
      y = softmax(x, axis)
      return y, y * (x_dot - (y * x_dot).sum(axis, keepdims=True))

    m, n = 16, 32
    x = random.normal(random.key(0), (m, n))

    @functools.partial(self.pallas_call, out_shape=x)
    def softmax_kernel(x_ref, y_ref):
      y_ref[:] = softmax(x_ref[:])

    np.testing.assert_allclose(softmax_kernel(x), jax.nn.softmax(x), atol=1e-7)

  def test_jvp_program_id(self):
    @functools.partial(
        self.pallas_call,
        grid=(4,),
        in_specs=[pl.BlockSpec((8,), lambda i: (i,))],
        out_specs=pl.BlockSpec((8,), lambda i: (i,)),
        out_shape=jax.ShapeDtypeStruct((32,), floatx),
    )
    def pallas_impl(x_ref, o_ref):
      scale = (pl.program_id(0) + 1).astype(floatx)
      o_ref[...] = jnp.sin(x_ref[...]) * scale

    k1, k2 = random.split(random.key(0))
    x = random.normal(k1, (32,))
    t = random.normal(k2, (32,))
    scale = jnp.repeat(jnp.arange(1, 5, dtype=floatx), 8)
    out_primal, out_tangent = jax.jvp(pallas_impl, (x,), (t,))
    np.testing.assert_allclose(out_primal, jnp.sin(x) * scale, atol=self.tol,
                               rtol=self.tol)
    np.testing.assert_allclose(out_tangent, jnp.cos(x) * t * scale,
                               atol=self.tol, rtol=self.tol)
    jtu.check_grads(pallas_impl, (x,), modes=["fwd"], order=2,
                    atol=self.grad_tol, rtol=self.grad_tol)


class PallasCallAutodifferentiationInterpretTest(PallasCallAutodifferentiationTest):
  INTERPRET = True


class PallasOutOfBoundsInterpretTest(ptu.PallasTest):
  INTERPRET = True

  def test_interpret_mode_out_of_bounds_access(self):
    block_size = 32
    dtype = jnp.float32
    # Create input tensors which require a reduction along an axis
    # not divisible by block_size.
    x = jax.random.normal(jax.random.key(0),
                          (block_size, block_size + 1),
                          dtype=dtype)
    y = jax.random.normal(jax.random.key(1),
                          (block_size + 1, block_size),
                          dtype=dtype)
    expected = x @ y

    in_specs = [
        pl.BlockSpec((block_size, block_size), lambda i, j, k: (i, k)),
        pl.BlockSpec((block_size, block_size), lambda i, j, k: (k, j)),
    ]
    out_spec = pl.BlockSpec((block_size, block_size), lambda i, j, k: (i, j))

    def _unmasked_matmul_kernel(x_ref, y_ref, o_ref):
      @pl.when(pl.program_id(2) == 0)
      def _():
        o_ref[...] = jnp.zeros_like(o_ref)

      o_ref[...] += x_ref[...] @ y_ref[...]

    out = self.pallas_call(
        _unmasked_matmul_kernel,
        out_shape=expected,
        grid=(1, 1, 2),
        in_specs=in_specs,
        out_specs=out_spec)(x, y)

    # With a naive matmul implementation, using uninitialized values (NaN) will
    # cause the overall output to be NaN.
    with self.subTest('UnmaskedIsNaN'):
      np.testing.assert_allclose(
          np.isnan(out), jnp.ones_like(out, dtype=jnp.bool_)
      )

    def _masked_matmul_kernel(x_ref, y_ref, o_ref):
      @pl.when(pl.program_id(2) == 0)
      def _():
        o_ref[:, :] = jnp.zeros_like(o_ref)

      # Create a validity mask for OOB values.
      num_valid = x.shape[1] - pl.program_id(2) * block_size
      num_valid = jnp.minimum(num_valid, block_size)
      mask = jnp.tril(jnp.ones_like(x_ref[:, :]))[num_valid - 1][jnp.newaxis, :]
      mask = jnp.repeat(mask, block_size, axis=0)

      # Mask and multiply.
      masked_x = jnp.where(mask, x_ref[:, :], 0.0)
      masked_y = jnp.where(mask.T, y_ref[:, :], 0.0)
      o_ref[:, :] += masked_x @ masked_y

    out = self.pallas_call(
        _masked_matmul_kernel,
        out_shape=expected,
        grid=(1, 1, 2),
        in_specs=in_specs,
        out_specs=out_spec)(x, y)

    # TODO(justinfu): This test has low precision on GPU. Improve precision.
    if jtu.test_device_matches(["gpu"]):
      atol = 1e-2
      rtol = 5e-3
    else:
      atol = 1e-5
      rtol = 1e-7

    # With a masked matmul implementation, uninitialized values will be
    # masked before computation. This should return the correct result.
    with self.subTest('MaskedOutputIsCorrect'):
      np.testing.assert_allclose(out, expected, atol=atol, rtol=rtol)


class PallasCheckifyTest(ptu.PallasTest):
  INTERPRET = False

  def test_basic_runtime_assert(self):
    # TODO(justinfu): Move to non-interpret checkify class.
    if not jtu.test_device_matches(["tpu"]):
      self.skipTest("Runtime check only implemented on TPU.")
    # Run this test manually, since we cannot recover from a halt.
    self.skipTest("Cannot recover from halt.")
    def kernel(x_ref, y_ref):
      y_ref[...] = x_ref[...]
      checkify.check(True, "first check passed")
      checkify.check(False, "second check failed")
    input_ = jnp.arange(4, dtype=jnp.int32)
    out_shape = jax.ShapeDtypeStruct.like(input_)
    with config.jax_pallas_enable_debug_checks(True):
      pallas_call = pl.pallas_call(kernel, out_shape=out_shape)
      pallas_call(input_)  # This should log "second check failed"

  def test_runtime_assert_is_noop_when_not_enabled(self):
    # TODO(justinfu): Move to non-interpret checkify class.
    if not jtu.test_device_matches(["tpu"]):
      self.skipTest("Runtime check only implemented on TPU.")
    def kernel(x_ref, y_ref):
      y_ref[...] = x_ref[...]
      pl.debug_check(False, "failed check")  # This check always fails.
    input_ = jnp.arange(4, dtype=jnp.int32)
    out_shape = jax.ShapeDtypeStruct.like(input_)
    with config.jax_pallas_enable_debug_checks(False):
      pallas_call = pl.pallas_call(kernel, out_shape=out_shape)
      result = pallas_call(input_)
    np.testing.assert_allclose(result, input_)


class PallasCheckifyInterpretTest(PallasCheckifyTest):
  INTERPRET = True


class PallasCallNamedGridTest(ptu.PallasTPUTest):

  def setUp(self):
    super().setUp()

  def test_named_grid(self):

    def kernel(x_ref, y_ref):
      y_ref[...] = x_ref[...]

    x = jnp.arange(2 * 8 * 128, dtype=np.int32).reshape((2, 8, 128))
    y = self.pallas_call(
        kernel,
        out_shape=x,
        in_specs=[
            pl.BlockSpec((None, 8, 128), lambda i: (i, 0, 0)),
        ],
        out_specs=pl.BlockSpec((None, 8, 128), lambda i: (i, 0, 0)),
        grid=(("i", 2),)
    )(x)
    np.testing.assert_array_equal(y, x)

  def test_named_grid_reordered_names(self):

    def kernel(x_ref, y_ref):
      y_ref[...] = x_ref[...]

    x = jnp.arange(4 * 16 * 128, dtype=np.int32).reshape((4, 16, 128))
    y = self.pallas_call(
        kernel,
        out_shape=x,
        in_specs=[
            pl.BlockSpec((None, 8, 128), lambda i, j: (i, j, 0)),
        ],
        out_specs=pl.BlockSpec((None, 8, 128), lambda i, j: (i, j, 0)),
        grid=(("j", 4), ("i", 2))
    )(x)
    np.testing.assert_array_equal(y, x)

  def test_can_query_named_grid_size_in_kernel_via_psum(self):

    def kernel(x_ref, y_ref):
      self.assertEqual(lax.axis_size("i"), 2)
      self.assertEqual(lax.axis_size("j"), 4)
      y_ref[...] = x_ref[...]

    x = jnp.arange(4 * 16 * 128, dtype=np.int32).reshape((4, 16, 128))
    y = self.pallas_call(
        kernel,
        out_shape=x,
        in_specs=[
            pl.BlockSpec((None, 8, 128), lambda i, j: (i, j, 0)),
        ],
        out_specs=pl.BlockSpec((None, 8, 128), lambda i, j: (i, j, 0)),
        grid=(("j", 4), ("i", 2))
    )(x)
    np.testing.assert_array_equal(y, x)

  def test_can_query_named_dynamic_grid_size_in_kernel_via_psum(self):
    # TODO(): Enable dynamic grid size via axis_size primitive.
    self.skipTest("Not supported.")

    def kernel(x_ref, y_ref):
      self.assertEqual(lax.axis_size("i"), 2)
      self.assertEqual(lax.axis_size("j"), 4)
      y_ref[...] = x_ref[...]

    x = jnp.arange(4 * 8 * 128, dtype=np.int32).reshape((4, 8, 128))
    @jax.jit
    def foo(n):
      return self.pallas_call(
          kernel,
          out_shape=x,
          in_specs=[
              pl.BlockSpec((None, 8, 128), lambda i: (i, 0, 0)),
          ],
          out_specs=pl.BlockSpec((None, 8, 128), lambda i: (i, 0, 0)),
          grid=(("i", n),)
      )(x)
    y = foo(4)
    np.testing.assert_array_equal(y, x)

  def test_can_query_named_grid_program_id_in_kernel_via_axis_index(self):
    if self.INTERPRET:
      self.skipTest("Not supported in interpret mode.")
    def kernel(x_ref, y_ref):
      i_index = lax.axis_index("i")
      y_ref[...] = x_ref[...] + i_index

    x = jnp.arange(4 * 8 * 128, dtype=np.int32).reshape((4, 8, 128))
    y = self.pallas_call(
        kernel,
        out_shape=x,
        in_specs=[
            pl.BlockSpec((None, 8, 128), lambda i: (i, 0, 0)),
        ],
        out_specs=pl.BlockSpec((None, 8, 128), lambda i: (i, 0, 0)),
        grid=(("i", 4),),
    )(x)
    np.testing.assert_array_equal(
        y, x + jnp.arange(4, dtype=jnp.int32)[:, None, None]
    )

  def test_vmap_named_grid(self):

    def kernel(x_ref, y_ref):
      y_ref[...] = x_ref[...] * 2

    def f(x):
      return self.pallas_call(
          kernel,
          out_shape=x,
          in_specs=[pl.BlockSpec((1, 128), lambda i: (i, 0))],
          out_specs=pl.BlockSpec((1, 128), lambda i: (i, 0)),
          grid=(("tile", 1),),
      )(x)

    x = jnp.ones((2, 1, 128))
    y = jax.vmap(f)(x)
    np.testing.assert_array_equal(y, x * 2)


class PallasCallNamedGridInterpretTest(PallasCallNamedGridTest):
  INTERPRET = True


@dataclasses.dataclass(frozen=True)
class WeirdTuple:
  x0: jax.Array
  x1: jax.Array


@dataclasses.dataclass(frozen=True)
class WeirdTupleTy(hijax.HiType):
  x0_aval: jax_core.ShapedArray
  x1_aval: jax_core.ShapedArray

  @property
  def shape(self) -> tuple[int, ...]:
    return self.x0_aval.shape

  @property
  def dtype(self) -> jnp.dtype:
    return self.x0_aval.dtype

  def update(self, *, shape: tuple[int, ...] | None = None, **kwargs) -> WeirdTupleTy:
    if shape is None:
      return self
    return dataclasses.replace(
        self, x0_aval=self.x0_aval.update(shape=shape),
        x1_aval=self.x1_aval.update(shape=shape[1:])
    )

  def lo_ty(self) -> list[jax_core.ShapedArray]:
    return [self.x0_aval, self.x1_aval]

  def lower_val(self, hi_val: WeirdTuple) -> list[jax.Array]:
    return [hi_val.x0, hi_val.x1]

  def raise_val(self, x0, x1) -> WeirdTuple:
    return WeirdTuple(x0, x1)

  def lower_block_spec(self, block_spec: pl.BlockSpec):
    x1_block_spec = block_spec.replace(block_shape=block_spec.block_shape[1:],
                                       index_map=lambda *args: (0,))
    return [block_spec, x1_block_spec]

hijax.register_hitype(
    WeirdTuple, lambda t: WeirdTupleTy(jax.typeof(t.x0), jax.typeof(t.x1))
)


@dataclasses.dataclass(frozen=True)
class SlicedArray:
  x: jax.Array  # any shape/dtype
  s: jax.Array  # i32[]

  @property
  def shape(self) -> tuple[int, ...]:
    return self.x.shape[1:]

  @property
  def dtype(self) -> jnp.dtype:
    return self.x.dtype


@dataclasses.dataclass(frozen=True)
class SlicedArrayTy(hijax.HiType):
  pre_sliced_aval: jax_core.ShapedArray

  @property
  def shape(self) -> tuple[int, ...]:
    return self.pre_sliced_aval.shape[1:]

  @property
  def dtype(self) -> jnp.dtype:
    return self.pre_sliced_aval.dtype

  def update(self, *, shape: tuple[int, ...] | None = None, **kwargs) -> SlicedArrayTy:
    if shape is None:
      return self
    return dataclasses.replace(
        self,
        pre_sliced_aval=self.pre_sliced_aval.update(
            shape=(self.pre_sliced_aval.shape[0],) + shape
        ),
    )

  def lo_ty(self) -> list[jax_core.ShapedArray]:
    return [self.pre_sliced_aval, jax_core.ShapedArray((1,), jnp.int32)]

  def lower_val(self, hi_val: SlicedArray) -> list[jax.Array]:
    return [hi_val.x, hi_val.s]

  def raise_val(self, x, s) -> WeirdTuple:
    return SlicedArray(x, s)

  def lower_block_spec(self, block_spec: pl.BlockSpec):
    def index_map(*args):
      idx = block_spec.index_map(*args)
      return 0, *idx
    new_block_shape = (pl.Blocked(self.pre_sliced_aval.shape[0]), *block_spec.block_shape)
    x_block_spec = block_spec.replace(index_map=index_map, block_shape=new_block_shape)
    return [x_block_spec, pl.BlockSpec(memory_space=pltpu.SMEM)]

hijax.register_hitype(
    SlicedArray, lambda t: SlicedArrayTy(jax.typeof(t.x))
)

index_p = jax_core.Primitive('index_p')
index_p.is_high = lambda *_: True
index_p.def_abstract_eval(lambda xt: jax_core.ShapedArray(xt.shape, xt.dtype))


def index_to_lojax(xt: jax.Ref) -> jax.Array:
  assert isinstance(xt, jax.Ref)
  x_ref = xt._refs.x
  s_ref = xt._refs.s
  s = s_ref[0]
  return x_ref[s]
index_p.to_lojax = index_to_lojax


class PallasHiJaxTest(ptu.PallasTPUTest):

  def setUp(self):
    super().setUp()

  def test_pass_weird_tuple_into_pallas_call(self):

    xt = WeirdTuple(x0=jnp.ones((8, 8)), x1=jnp.zeros((8,)))

    def kernel(xt_ref, ot_ref):
      xt = xt_ref[...]
      ot_ref[...] = xt

    ot = self.pallas_call(kernel, out_shape=jax.typeof(xt))(xt)
    self.assertArraysEqual(ot.x0, xt.x0)
    self.assertArraysEqual(ot.x1, xt.x1)

  def test_pass_sliced_array_into_pallas_call(self):

    xs = SlicedArray(
        x=jnp.arange(8 * 16 * 128).reshape(8, 16, 128),
        s=jnp.array([2], jnp.int32),
    )

    def kernel(xs_ref, o_ref):
      x = index_p.bind(xs_ref)
      o_ref[...] = x

    o = self.pallas_call(
        kernel, out_shape=jax.ShapeDtypeStruct(xs.shape, xs.dtype),
        in_specs=[pl.BlockSpec((8, 128), lambda i: (i, 0))],
        out_specs=pl.BlockSpec((8, 128), lambda i: (i, 0)),
        grid=(2,)
    )(xs)
    self.assertArraysEqual(o, xs.x[xs.s[0]])

  def test_pass_hi_type_with_aliasing(self):

    xs = SlicedArray(
        x=jnp.arange(8 * 16 * 128).reshape(8, 16, 128),
        s=jnp.array([2], jnp.int32),
    )

    def kernel(xs_ref, o_ref):
      o_ref[...] = xs_ref[...]

    @jax.jit
    def f(xs):
      return self.pallas_call(
          kernel, out_shape=jax.typeof(xs),
          in_specs=[pl.BlockSpec((8, 128), lambda i: (i, 0))],
          out_specs=pl.BlockSpec((8, 128), lambda i: (i, 0)),
          grid=(2,),
          input_output_aliases={0: 0}
      )(xs)
    os = f(xs)
    self.assertArraysEqual(os.x, xs.x)
    self.assertArraysEqual(os.s, xs.s)

  @jtu.with_explicit_mesh((2,), "x")
  def test_pallas_call_shard_map_unreduced(self, mesh):
    x_np = np.arange(16, dtype=np.float32).reshape(8, 2)
    y_np = np.arange(256, dtype=np.float32).reshape(2, 128)
    x = jax.device_put(x_np, jax.P(None, "x"))
    y = jax.device_put(y_np, jax.P("x", None))
    acc = jnp.einsum("ab,bc->ac", x, y, out_sharding=jax.P(unreduced={"x"}))

    def add_one_kernel(in_ref, out_ref):
      out_ref[...] = in_ref[...] + 1.0

    @jax.jit
    @jax.shard_map(mesh=mesh, out_specs=jax.P(unreduced={"x"}))
    def f(acc):
      return self.pallas_call(
          add_one_kernel,
          out_shape=jax.ShapeDtypeStruct(
              acc.shape, acc.dtype, manual_axis_type=jax.typeof(acc).mat
          ),
          input_output_aliases={0: 0},
      )(acc)

    out = f(acc)
    self.assertEqual(out.sharding.spec, jax.P(None, None, unreduced={"x"}))
    self.assertArraysEqual(jax.reshard(out, jax.P()), x_np @ y_np + 2.0)


class PadRefTest(jtu.JaxTestCase):

  def test_pad_ref_basics(self):
    ref = jax.new_ref(jnp.zeros((2, 6), dtype=jnp.float32))
    padded = pl.pad_ref(ref, (4, 8))
    self.assertIsInstance(padded, jax._src.state.types.TransformedRef)
    self.assertEqual(padded.shape, (4, 8))
    self.assertEqual(padded.dtype, jnp.float32)
    self.assertLen(padded.transforms, 1)
    self.assertIsInstance(
        padded.transforms[0], jax._src.pallas.core.PadTransform
    )
    self.assertEqual(padded.transforms[0].shape, (4, 8))
    self.assertEqual(
        str(padded.transforms[0].pretty_print(jax._src.core.JaxprPpContext())),
        "{pad([4, 8])}",
    )

    sliced_then_padded = pl.pad_ref(padded.at[1, 2:5], (8,))
    self.assertEqual(sliced_then_padded.shape, (8,))
    self.assertLen(sliced_then_padded.transforms, 3)

    with self.assertRaisesRegex(ValueError, "does not match ref rank"):
      _ = pl.pad_ref(ref, (4, 8, 1)).shape
    with self.assertRaisesRegex(
        ValueError, "cannot be smaller than original dim"
    ):
      _ = pl.pad_ref(ref, (1, 8)).shape
    with self.assertRaisesRegex(TypeError, "ref must be a reference"):
      _ = pl.pad_ref(jnp.zeros((2, 6)), (4, 8))

  def test_pad_ref_interpret(self):
    def kernel(x_ref, read_out_ref, write_out_ref):
      padded_x = pl.pad_ref(x_ref, (4, 8))
      read_out_ref[...] = padded_x[0:4, 0:8]
      padded_out = pl.pad_ref(write_out_ref, (4, 8))
      padded_out[0:4, 0:8] = padded_x[0:4, 0:8] + 1.0

    x = jnp.arange(1, 13, dtype=jnp.float32).reshape((2, 6))
    read_out, write_out = pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((4, 8), jnp.float32),
            jax.ShapeDtypeStruct((2, 6), jnp.float32),
        ),
        interpret=True,
    )(x)
    self.assertArraysEqual(read_out[:2, :6], x)
    self.assertArraysEqual(
        read_out[2:, :], jnp.zeros((2, 8), dtype=jnp.float32)
    )
    self.assertArraysEqual(
        read_out[:, 6:], jnp.zeros((4, 2), dtype=jnp.float32)
    )
    self.assertArraysEqual(write_out, x + 1.0)


class PallasDeviceIdTest(jtu.JaxTestCase):

  def test_mixed_str_and_tuple_keys_in_device_id(self):
    from jax._src.pallas import primitives as pallas_primitives
    from jax._src.pallas import utils as pallas_utils
    from jax._src.pallas.mosaic.interpret import utils as interpret_utils

    raw_device_id = {("x", "y"): 3, "core": 1}
    canonical = pallas_primitives.canonicalize_device_id(raw_device_id)
    self.assertEqual(canonical, {("x", "y"): 3, ("core",): 1})
    leaves, treedef = jax.tree.flatten(canonical)
    reconstructed = jax.tree.unflatten(treedef, leaves)

    mesh_info = pallas_utils.MeshInfo(
        mesh_shape=(2, 2), axis_names=("x", "y"), mesh_strides=(2, 1)
    )
    mesh_coords, non_mesh_axes = pallas_primitives._device_id_dict_to_mesh(
        mesh_info,
        reconstructed,
        lambda axis: 0,
    )
    self.assertEqual(mesh_coords, (1, 1))
    self.assertEqual(non_mesh_axes, {"core": 1})

    interpret_coords, interpret_non_mesh = (
        interpret_utils._device_id_dict_to_mesh(
            reconstructed,
            {"x": 2, "y": 2},
            {"x": 0, "y": 0},
        )
    )
    self.assertEqual(interpret_coords, (1, 1))
    self.assertEqual(interpret_non_mesh, {"core": 1})

  def test_core_barrier_x64(self):
    if not pltpu:
      self.skipTest("Pallas TPU is not available")
    if not jtu.test_device_matches(["cpu"]):
      self.skipTest("TPU interpret mode for pl.kernel only runs on CPU")
    with jax.enable_x64(True):
      @pl.kernel(
          mesh=pltpu.TensorCoreMesh(axis_name="core", num_cores=2),
          scratch_types=[pltpu.SemaphoreType.REGULAR],
          interpret=pltpu.InterpretParams(),
      )
      def kernel(sem):
        pltpu.core_barrier(sem, core_axis_name="core")

      kernel()

  def test_core_barrier_multi_axis_grid_lowering(self):
    if not pltpu:
      self.skipTest("Pallas TPU is not available")
    with jax.enable_x64(False):
      def kernel(o_ref, sem):
        pltpu.core_barrier(sem, core_axis_name="core")
        o_ref[...] = jnp.zeros_like(o_ref)

      f = jax.jit(pl.pallas_call(
          kernel,
          out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
          grid_spec=pltpu.PrefetchScalarGridSpec(
              num_scalar_prefetch=0,
              grid=(("core", 2), ("i", 2)),
              scratch_shapes=[pltpu.SemaphoreType.REGULAR],
          ),
          compiler_params=pltpu.CompilerParams(
              dimension_semantics=("parallel", "arbitrary")
          ),
      ))
      abstract_mesh = jax.sharding.AbstractMesh(
          (1,), ("x",), (jax.sharding.AxisType.Explicit,),
          abstract_device=jax.sharding.AbstractDevice("TPU v5p", 2, "tpu"),
      )
      with jax.sharding.use_abstract_mesh(abstract_mesh):
        f.trace().lower()

  def test_interpret_non_core_grid_axis_in_device_id_rejected(self):
    if not pltpu:
      self.skipTest("Pallas TPU is not available")

    def kernel(o_ref, sem):
      pl.semaphore_signal(sem, 1, device_id={"i": jnp.int32(0)})
      pl.semaphore_wait(sem, 1)
      o_ref[...] = jnp.zeros_like(o_ref)

    call = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(("i", 1),),
            scratch_shapes=[pltpu.SemaphoreType.REGULAR],
        ),
        interpret=pltpu.InterpretParams(),
    )
    with self.assertRaises((ValueError, NotImplementedError)):
      call()

  def test_canonicalize_device_id_duplicate_axis_key(self):
    from jax._src.pallas import primitives as pallas_primitives

    with self.assertRaises(ValueError):
      pallas_primitives.canonicalize_device_id({"x": 0, ("x",): 1})

  def test_abstract_ref_union_update_preserves_leaf_kinds(self):
    from jax._src import core
    from jax._src.pallas import core as pallas_core

    sa = core.ShapedArray((4,), jnp.float32)
    a = jax.ref.AbstractRef(sa, kind=core.RefKind(grad=False))
    b = jax.ref.AbstractRef(sa)
    union = pallas_core.AbstractRefUnion(((a,), (b,)))
    self.assertEqual(union.update(), union)
    self.assertEqual(union.update_weak_type(False), union)


if __name__ == "__main__":
  absltest.main(testLoader=jtu.JaxTestLoader())
