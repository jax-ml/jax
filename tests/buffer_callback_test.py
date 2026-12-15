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

from absl.testing import absltest
from absl.testing import parameterized
import numpy as np

import jax
from jax._src import test_util as jtu
from jax._src.lib import jaxlib_extension_version
from jax._src.typing import DLDeviceType
from jax.experimental import buffer_callback
import jax.numpy as jnp

jax.config.parse_flags_with_absl()
jtu.request_cpu_devices(2)


class BufferCallbackTest(jtu.JaxTestCase):

  def setUp(self):
    super().setUp()
    if jtu.test_device_matches(["tpu"]):
      self.skipTest("Not supported on TPU.")

  @parameterized.parameters(jtu.dtypes.all)
  @jtu.run_on_devices("cpu")
  def test_numpy(self, dtype):
    def callback(ctx, out, arg):
      with self.assertRaisesRegex(
          jax.errors.JaxRuntimeError, "XLA FFI GPU context is not available"
      ):
        ctx.stream

      self.assertEqual(ctx.stage, buffer_callback.ExecutionStage.EXECUTE)
      self.assertEqual(ctx.device_ordinal, out.__dlpack_device__()[1])
      self.assertEqual(arg.shape, shape)
      self.assertEqual(arg.dtype, dtype)
      self.assertEqual(out.shape, shape)
      self.assertEqual(out.dtype, dtype)

      self.assertFalse(arg.writeable)
      self.assertTrue(out.writeable)

      x = np.asarray(arg)
      self.assertArraysEqual(x, data)

      y = np.asarray(out)
      self.assertEqual(x.dtype, y.dtype)
      self.assertEqual(x.shape, y.shape)
      y[...] = x

    rng = jtu.rand_default(self.rng())
    shape = (3, 4)
    data = rng(shape, dtype)
    fun = buffer_callback.buffer_callback(
        callback, jax.ShapeDtypeStruct.like(data)
    )
    self.assertArraysEqual(fun(data), data)

  @parameterized.parameters(jtu.dtypes.all)
  @jtu.run_on_devices("cpu")
  def test_dlpack(self, dtype):
    if dtype == jnp.bfloat16:
      self.skipTest("Numpy's DLPack implementation does not support bfloat16")

    def callback(ctx, out, arg):
      del ctx  # unused
      if jaxlib_extension_version >= 532:
        self.assertEqual(arg.__dlpack_device__(), (DLDeviceType.kDLCPU, 0))
        self.assertEqual(out.__dlpack_device__(), (DLDeviceType.kDLCPU, 0))

      x = np.from_dlpack(arg)
      self.assertArraysEqual(x, data)

      y = np.from_dlpack(out)
      self.assertEqual(x.dtype, y.dtype)
      self.assertEqual(x.shape, y.shape)

    rng = jtu.rand_default(self.rng())
    shape = (3, 4)
    data = rng(shape, dtype)
    sharding = jax.sharding.make_single_device_sharding(jax.devices("cpu")[-1])
    x_dev = jax.device_put(data, sharding)
    fun = jax.jit(
        buffer_callback.buffer_callback(
            callback, jax.ShapeDtypeStruct.like(data)
        ),
        out_shardings=sharding,
    )

    # We can't actually test the output because numpy doesn't support writable
    # DLPack tensors.
    jax.block_until_ready(fun(x_dev))

  @parameterized.product(
      dtype=jtu.dtypes.all, command_buffer_compatible=[True, False]
  )
  @jtu.run_on_devices("gpu")
  @jtu.skip_on_devices("oneapi")
  def test_cuda_array_interface(self, dtype, command_buffer_compatible):
    expected_device_type = (
        DLDeviceType.kDLROCM if jtu.is_device_rocm() else DLDeviceType.kDLCUDA
    )

    def callback(ctx, out, arg):
      ctx.stream  # doesn't crash

      self.assertEqual(ctx.stage, buffer_callback.ExecutionStage.EXECUTE)
      self.assertEqual(arg.__dlpack_device__()[0], expected_device_type)
      self.assertEqual(out.__dlpack_device__()[0], expected_device_type)
      self.assertEqual(ctx.device_ordinal, out.__dlpack_device__()[1])
      self.assertEqual(arg.shape, shape)
      self.assertEqual(arg.dtype, dtype)
      self.assertEqual(out.shape, shape)
      self.assertEqual(out.dtype, dtype)

      obj = arg.__cuda_array_interface__
      self.assertEqual(obj["shape"], data.shape)
      self.assertEqual(obj["typestr"], data.dtype.str)

      obj = out.__cuda_array_interface__
      self.assertEqual(obj["shape"], data.shape)
      self.assertEqual(obj["typestr"], data.dtype.str)

    rng = jtu.rand_default(self.rng())
    shape = (3, 4)
    data = rng(shape, dtype)
    fun = buffer_callback.buffer_callback(
        callback, jax.ShapeDtypeStruct.like(data),
        command_buffer_compatible=command_buffer_compatible,
    )

    # TODO: There's an XLA:GPU/CUDA bug that causes a segfault when
    # instantiating an empty CUDA graph. Once that bug is fixed or worked
    # around, add a test that checks that the Python callback is only executed
    # once.
    jax.block_until_ready(fun(data))

  @parameterized.parameters([True, False])
  @jtu.run_on_devices("gpu")
  def test_gpu_dlpack_device(self, command_buffer_compatible):
    if jtu.is_device_rocm():
      expected_device_type = DLDeviceType.kDLROCM
    elif jtu.is_device_oneapi():
      expected_device_type = DLDeviceType.kDLOneAPI
    else:
      expected_device_type = DLDeviceType.kDLCUDA

    def callback(ctx, out, arg):
      expected = (expected_device_type, ctx.device_ordinal)
      self.assertEqual(arg.__dlpack_device__(), expected)
      self.assertEqual(out.__dlpack_device__(), expected)

    data = np.ones((2, 3), dtype=np.float32)
    fun = buffer_callback.buffer_callback(
        callback, jax.ShapeDtypeStruct.like(data),
        command_buffer_compatible=command_buffer_compatible,
    )
    jax.block_until_ready(fun(data))

  def test_callback_exception(self):
    def callback(ctx, out, arg):
      del ctx, out, arg
      raise ValueError("boom from buffer_callback")

    data = np.ones((2,), dtype=np.float32)
    fun = buffer_callback.buffer_callback(
        callback, jax.ShapeDtypeStruct.like(data)
    )
    with self.assertRaisesRegex(
        jax.errors.JaxRuntimeError, "boom from buffer_callback"
    ):
      jax.block_until_ready(fun(data))

  @parameterized.parameters([
      "sequential", "sequential_unrolled", "expand_dims", "broadcast_all"
  ])
  @jtu.run_on_devices("cpu")
  def test_batching(self, vmap_method):
    def callback(ctx, out, *args):
      del ctx  # unused
      x = np.asarray(args[0])
      y = np.asarray(args[1])
      z = np.asarray(out)
      z[...] = x
      z[...] += y

    rng = jtu.rand_default(self.rng())
    shape = (3, 4)
    x = rng(shape, jnp.float32)
    y = rng(shape, jnp.float32)
    fun = buffer_callback.buffer_callback(
        callback,
        jax.ShapeDtypeStruct(x.shape[1:], x.dtype),
        vmap_method=vmap_method,
    )
    self.assertArraysEqual(jax.vmap(fun)(x, y), x + y)

  @jtu.run_on_devices("cpu")
  def test_input_output_aliases(self):
    def callback(ctx, out, arg):
      del ctx  # unused
      x = np.asarray(arg)
      y = np.asarray(out)
      self.assertEqual(x.ctypes.data, y.ctypes.data)

    rng = jtu.rand_default(self.rng())
    shape = (3, 4)
    data = rng(shape, jnp.float32)
    fun = buffer_callback.buffer_callback(
        callback, jax.ShapeDtypeStruct.like(data),
        input_output_aliases={0: 0},
    )
    jax.block_until_ready(fun(data))

  @jtu.run_on_devices("cpu")
  def test_buffer_callback_multi_mesh(self):
    def no_op(*args, **kwargs):
      pass

    @jax.jit
    def f(x, y):
      z = x * y
      output_shape = jax.ShapeDtypeStruct.like(x)
      buffer_call = buffer_callback.buffer_callback(
          no_op, output_shape, command_buffer_compatible=True)
      return buffer_call((z,))

    mesh1 = jtu.create_mesh((1, 1), ('a', 'b'))
    mesh2 = jtu.create_mesh((1, 1), ('x', 'y'))

    x = jax.device_put(
        jnp.ones((32, 32)), jax.NamedSharding(mesh1, jax.P('a', 'b')))
    y = jax.device_put(
        jnp.ones((32, 32)), jax.NamedSharding(mesh2, jax.P('x', 'y')))
    f(x, y)  # doesn't crash

  def test_side_effect(self):
    def callback(*_):
      nonlocal called
      called = True

    called = False
    fun = buffer_callback.buffer_callback(
        callback, jax.ShapeDtypeStruct((), jnp.float32), has_side_effect=True)
    jax.block_until_ready(fun())
    self.assertTrue(called)

  @jtu.run_on_devices("cpu")
  def test_callback_preserves_subnormals(self):
    def callback(ctx, out, arg):
      del ctx  # unused
      a = np.array([1e-38], dtype=np.float32)
      b = np.array([0.1], dtype=np.float32)
      self.assertNotEqual((a * b)[0], 0.0)

      sub = np.nextafter(np.float32(0), np.float32(1))
      c = np.array([sub], dtype=np.float32)
      self.assertNotEqual((c * np.float32(1.0))[0], 0.0)
      np.asarray(out)[...] = np.asarray(arg)

    data = np.array([1.0], dtype=np.float32)
    fun = buffer_callback.buffer_callback(
        callback, jax.ShapeDtypeStruct.like(data)
    )
    jax.block_until_ready(jax.jit(fun)(data))


if __name__ == "__main__":
  absltest.main(testLoader=jtu.JaxTestLoader())
