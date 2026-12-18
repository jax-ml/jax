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

import concurrent.futures
import copy
import pickle

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import numpy as jnp
from jax._src import config
from jax._src import core
from jax._src import test_util as jtu
from jax._src.interpreters import pxla
from jax._src.lib import jaxlib_extension_version
import jax.extend.dtypes as jex_dtypes
import numpy as np

config.parse_flags_with_absl()
jtu.request_cpu_devices(2)


class StringArrayTest(jtu.JaxTestCase):

  def make_test_string_array(self, device=None, strings=("abcd", "efgh")):
    """Makes and returns a simple 2x1 string array on the first CPU device."""
    if device is None:
      cpu_devices = jax.devices("cpu")
      if len(cpu_devices) < 1:
        self.skipTest(
            "Skipping this test because no CPU devices are available."
        )
      device = cpu_devices[0]

    numpy_string_array = np.array(strings, dtype=np.dtypes.StringDType())
    jax_string_array = jax.device_put(numpy_string_array, device=device)
    jax_string_array.block_until_ready()
    return jax_string_array

  @parameterized.named_parameters(
      ("asarray", True),
      ("device_put", False),
  )
  @jtu.run_on_devices("cpu")
  def test_single_device_array(self, asarray):
    cpu_devices = jax.devices("cpu")
    if len(cpu_devices) < 1:
      self.skipTest("Skipping this test because no CPU devices are available.")

    numpy_string_array = np.array(
        ["abcdefghijklmnopqrstuvwxyz", "cba"], dtype=np.dtypes.StringDType()
    )
    if asarray:
      jax_string_array = jnp.asarray(numpy_string_array, device=cpu_devices[0])
    else:
      jax_string_array = jax.device_put(
          numpy_string_array, device=cpu_devices[0]
      )
    jax_string_array.block_until_ready()

    array_read_back = jax.device_get(jax_string_array)
    self.assertEqual(array_read_back.dtype, np.dtypes.StringDType())
    np.testing.assert_array_equal(array_read_back, numpy_string_array)

  @parameterized.named_parameters(
      ("asarray", True),
      ("device_put", False),
  )
  @jtu.run_on_devices("cpu")
  def test_multi_device_array(self, asarray):
    cpu_devices = jax.devices("cpu")
    if len(cpu_devices) < 2:
      self.skipTest(
          f"Skipping this test because only {len(cpu_devices)} host"
          " devices are available. Need at least 2."
      )

    numpy_string_array = np.array(
        [["abcd", "efgh"], ["ijkl", "mnop"]], dtype=np.dtypes.StringDType()
    )
    mesh = jax.sharding.Mesh(np.array(cpu_devices)[:2].reshape((2, 1)), ("x", "y"))
    sharding = jax.sharding.NamedSharding(
        mesh, jax.sharding.PartitionSpec("x", "y")
    )

    if asarray:
      jax_string_array = jnp.asarray(numpy_string_array, device=sharding)
    else:
      jax_string_array = jax.device_put(numpy_string_array, device=sharding)
    jax_string_array.block_until_ready()

    array_read_back = jax.device_get(jax_string_array)
    self.assertEqual(array_read_back.dtype, np.dtypes.StringDType())
    np.testing.assert_array_equal(array_read_back, numpy_string_array)

  @parameterized.named_parameters(
      ("asarray", True),
      ("device_put", False),
  )
  @jtu.run_on_devices("cpu")
  def test_non_contiguous_multi_device_array(self, asarray):
    cpu_devices = jax.devices("cpu")
    if len(cpu_devices) < 2:
      self.skipTest(
          f"Skipping this test because only {len(cpu_devices)} host"
          " devices are available. Need at least 2."
      )

    numpy_string_array = np.array(
        [["abcd", "efgh"], ["ijkl", "mnop"]], dtype=np.dtypes.StringDType()
    )
    # Sharding along columns (non-major axis) results in non-contiguous shards
    # in the global flat row-major buffer.
    mesh = jax.sharding.Mesh(
        np.array(cpu_devices)[:2].reshape((1, 2)), ("x", "y")
    )
    sharding = jax.sharding.NamedSharding(
        mesh, jax.sharding.PartitionSpec("x", "y")
    )

    if asarray:
      jax_string_array = jnp.asarray(numpy_string_array, device=sharding)
    else:
      jax_string_array = jax.device_put(numpy_string_array, device=sharding)
    jax_string_array.block_until_ready()

    array_read_back = jax.device_get(jax_string_array)
    self.assertEqual(array_read_back.dtype, np.dtypes.StringDType())
    np.testing.assert_array_equal(array_read_back, numpy_string_array)

  @jtu.run_on_devices("cpu")
  def test_dtype_conversions(self):
    cpu_devices = jax.devices("cpu")
    if len(cpu_devices) < 1:
      self.skipTest("Skipping this test because no CPU devices are available.")

    # Explicitly specifying the dtype should work with StringDType numpy arrays.
    numpy_string_array = np.array(
        ["abcd", "efgh"], dtype=np.dtypes.StringDType()
    )
    jax_string_array = jnp.asarray(
        numpy_string_array,
        device=cpu_devices[0],
        dtype=np.dtypes.StringDType(),
    )
    jax_string_array.block_until_ready()

    # Cannot make a non-StringDType array from a StringDType numpy array.
    with self.assertRaisesRegex(
        TypeError,
        r"Cannot make an array with dtype bfloat16 from an object with dtype"
        r" StringDType.*",
    ):
      jnp.asarray(
          numpy_string_array,
          device=cpu_devices[0],
          dtype=jnp.bfloat16,
      )

    # Cannot make a StringDType array from a numeric numpy array.
    numpy_int_array = np.arange(2, dtype=np.int32)
    with self.assertRaisesRegex(
        TypeError,
        r"Cannot make an array with dtype StringDType.*from an object with"
        r" dtype int32.",
    ):
      jnp.asarray(
          numpy_int_array,
          device=cpu_devices[0],
          dtype=np.dtypes.StringDType(),
      )

  @parameterized.named_parameters(
      ("asarray", True),
      ("device_put", False),
  )
  @jtu.skip_on_devices("cpu")
  def test_string_array_cannot_be_non_cpu_devices(self, asarray):
    devices = jax.devices()
    if len(devices) < 1:
      self.skipTest("Skipping this test because no devices are available.")

    numpy_string_array = np.array(
        ["abcdefghijklmnopqrstuvwxyz", "cba"], dtype=np.dtypes.StringDType()
    )
    with self.assertRaisesRegex(
        TypeError, "String arrays can only be sharded to CPU devices"
    ):
      if asarray:
        jax_string_array = jnp.asarray(numpy_string_array, device=devices[0])
      else:
        jax_string_array = jax.device_put(numpy_string_array, device=devices[0])
      jax_string_array.block_until_ready()

  def test_jit_fails_with_string_arrays(self):
    f = jax.jit(lambda x: x)
    input_array = self.make_test_string_array()
    self.assertRaisesRegex(
        TypeError,
        r"Argument.*is not a valid JAX type.",
        lambda: f(input_array),
    )

  def test_grad_fails_with_string_arrays(self):
    f = jax.grad(lambda x: x)
    input_array = self.make_test_string_array()
    self.assertRaisesRegex(
        TypeError,
        r"Argument.*is not a valid JAX type.",
        lambda: f(input_array),
    )

  def test_vmap_without_jit_works_with_string_arrays(self):
    f = jax.vmap(lambda x: x)
    input_array = self.make_test_string_array()
    output_array = f(input_array)
    self.assertEqual(output_array.dtype, input_array.dtype)
    np.testing.assert_array_equal(output_array, input_array)

  def test_vmap_with_jit_fails_with_string_arrays(self):
    f = jax.vmap(lambda x: x + jnp.arange(2))
    input_array = self.make_test_string_array()
    self.assertRaisesRegex(
        ValueError,
        r".*StringDType.*is not a valid dtype",
        lambda: f(input_array),
    )

  def test_string_array_copy_to_host_concurrent(self):
    def worker(arr: jax.Array) -> None:
      for _ in range(10):
        arr.copy_to_host_async()
        _ = np.asarray(arr)
        _ = arr._single_device_array_to_np_array_did_copy()

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
      for _ in range(10):
        arr = self.make_test_string_array(
            strings=["abcd" * 2048, "efgh" * 2048]
        )
        futures = [executor.submit(worker, arr) for _ in range(8)]
        for f in futures:
          f.result()


class BytesArrayTest(jtu.JaxTestCase):

  def setUp(self):
    super().setUp()
    if jaxlib_extension_version < 535:
      self.skipTest("Requires jaxlib_extension_version >= 535")
    self.bytes_dtype = jex_dtypes.bytes_dtype
    self.assertIsNotNone(self.bytes_dtype)

  def _make_test_bytes_array(self, items=None):
    cpu_devices = jax.devices("cpu")
    if len(cpu_devices) < 2:
      self.skipTest("Need at least 2 CPU devices.")
    if items is None:
      items = [b"\x00\xff\xfe\x80", b"raw\x00bytes"]
    np_arr = np.array(items, dtype=self.bytes_dtype)
    mesh = jax.sharding.Mesh(np.array(cpu_devices[:2]), ("x",))
    sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("x"))
    return jax.device_put(np_arr, sharding)

  def test_experimental_api_placement(self):
    # bytes_dtype is exposed under jax.extend.dtypes, not public jax.dtypes.
    self.assertFalse(hasattr(jax.dtypes, "bytes_dtype"))
    self.assertFalse(hasattr(jax.dtypes, "_unpickle_bytes_dtype"))
    self.assertEqual(repr(self.bytes_dtype), "BytesDType()")
    self.assertEqual(str(self.bytes_dtype), "BytesDType()")
    self.assertIsInstance(hash(self.bytes_dtype), int)
    self.assertFalse(np.issubdtype(self.bytes_dtype, np.number))
    self.assertFalse(np.issubdtype(self.bytes_dtype, np.floating))
    self.assertFalse(np.issubdtype(self.bytes_dtype, np.integer))

  def test_numpy_bytes_dtype_operations(self):
    raw = [b"", b"\x00", b"\x80\xff\xfe", b"hello\x00world"]
    arr = np.array(raw, dtype=self.bytes_dtype)
    self.assertEqual(arr.dtype, self.bytes_dtype)
    self.assertEqual([arr[i] for i in range(len(raw))], raw)
    self.assertTrue(all(isinstance(arr[i], bytes) for i in range(len(raw))))

    # Equality and inequality ufuncs.
    np.testing.assert_array_equal(arr == arr, [True, True, True, True])
    np.testing.assert_array_equal(arr != arr, [False, False, False, False])
    other = np.array(
        [b"", b"\x01", b"\x80\xff\xfe", b"hello"], dtype=self.bytes_dtype
    )
    np.testing.assert_array_equal(arr == other, [True, False, True, False])
    np.testing.assert_array_equal(arr != other, [False, True, False, True])

    # Common NumPy array constructors and operations.
    zeros = np.zeros((2, 2), dtype=self.bytes_dtype)
    self.assertEqual(zeros[0, 0], b"")
    full = np.full(
        (2,),
        np.array(b"\xff\x00", dtype=self.bytes_dtype),
        dtype=self.bytes_dtype,
    )
    self.assertEqual(full[0], b"\xff\x00")
    self.assertEqual(full[1], b"\xff\x00")
    copied = np.copy(arr)
    np.testing.assert_array_equal(copied, arr)
    concat = np.concatenate([arr[:2], arr[2:]])
    np.testing.assert_array_equal(concat, arr)
    self.assertIn("BytesDType()", repr(arr))

    with self.assertRaises(TypeError):
      arr[0] = "not-bytes"

  def test_pickle_and_deepcopy_dtype_and_arrays(self):
    # Pickling the dtype singleton preserves identity.
    self.assertIs(
        pickle.loads(pickle.dumps(self.bytes_dtype)), self.bytes_dtype
    )

    # Pickling and deepcopying 0-D and N-D arrays must preserve raw bytes
    # (requires NPY_LIST_PICKLE in descr->flags).
    scalar = np.array(b"\x00\xff\xfe\x80", dtype=self.bytes_dtype)
    restored_scalar = pickle.loads(pickle.dumps(scalar))
    self.assertEqual(restored_scalar.dtype, self.bytes_dtype)
    self.assertEqual(restored_scalar.shape, ())
    self.assertEqual(restored_scalar.item(), b"\x00\xff\xfe\x80")

    arr_2d = np.array(
        [[b"", b"\x00\xff"], [b"\x80\xfe", b"abc\x00def"]],
        dtype=self.bytes_dtype,
    )
    for restored in (pickle.loads(pickle.dumps(arr_2d)), copy.deepcopy(arr_2d)):
      self.assertEqual(restored.dtype, self.bytes_dtype)
      self.assertEqual(restored.shape, (2, 2))
      np.testing.assert_array_equal(restored, arr_2d)

  def test_bytes_array_device_put_round_trip(self):
    cpu_devices = jax.devices("cpu")
    if len(cpu_devices) < 2:
      self.skipTest("Need at least 2 CPU devices.")

    # 0-D scalar, 1-D sharded, 2-D replicated, empty, NUL, and non-UTF-8 bytes.
    scalar_np = np.array(b"\x00\xff\xfe\x80", dtype=self.bytes_dtype)
    scalar_jax = jax.device_put(scalar_np, cpu_devices[0])
    self.assertEqual(scalar_jax.dtype, self.bytes_dtype)
    self.assertEqual(scalar_jax.shape, ())
    self.assertEqual(np.asarray(scalar_jax).item(), b"\x00\xff\xfe\x80")

    arr_np = np.array(
        [[b"", b"\x00\x01\xff"], [b"\x80\xfe\xfd", b"raw\x00bytes"]],
        dtype=self.bytes_dtype,
    )
    mesh = jax.sharding.Mesh(np.array(cpu_devices[:2]), ("x",))
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    sharded = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("x"))

    for sharding in (replicated, sharded):
      jax_arr = jax.device_put(arr_np, sharding)
      self.assertEqual(jax_arr.dtype, self.bytes_dtype)
      self.assertEqual(jax_arr.shape, (2, 2))
      out = np.asarray(jax_arr)
      self.assertEqual(out.dtype, self.bytes_dtype)
      self.assertFalse(out.flags.writeable)
      np.testing.assert_array_equal(out, arr_np)

  @parameterized.named_parameters(
      ("asarray", True),
      ("device_put", False),
  )
  @jtu.run_on_devices("cpu")
  def test_non_contiguous_multi_device_array(self, asarray):
    cpu_devices = jax.devices("cpu")
    if len(cpu_devices) < 2:
      self.skipTest("Need at least 2 CPU devices.")

    arr_np = np.array(
        [[b"", b"\x00\x01\xff"], [b"\x80\xfe\xfd", b"raw\x00bytes"]],
        dtype=self.bytes_dtype,
    )
    # Sharding along columns (non-major axis) produces non-contiguous shards
    # in the global flat row-major buffer.
    mesh = jax.sharding.Mesh(
        np.array(cpu_devices)[:2].reshape((1, 2)), ("x", "y")
    )
    sharding = jax.sharding.NamedSharding(
        mesh, jax.sharding.PartitionSpec("x", "y")
    )
    if asarray:
      jax_arr = jnp.asarray(arr_np, device=sharding)
    else:
      jax_arr = jax.device_put(arr_np, device=sharding)
    jax_arr.block_until_ready()

    out = jax.device_get(jax_arr)
    self.assertEqual(out.dtype, self.bytes_dtype)
    np.testing.assert_array_equal(out, arr_np)

  @parameterized.named_parameters(
      ("asarray", True),
      ("device_put", False),
  )
  @jtu.skip_on_devices("cpu")
  def test_bytes_array_cannot_be_non_cpu_devices(self, asarray):
    devices = jax.devices()
    if len(devices) < 1:
      self.skipTest("Skipping this test because no devices are available.")

    arr_np = np.array(
        [b"\x00\xff\xfe\x80", b"raw\x00bytes"], dtype=self.bytes_dtype
    )
    with self.assertRaisesRegex(
        TypeError, "can only be sharded to CPU devices"
    ):
      if asarray:
        jax_arr = jnp.asarray(arr_np, device=devices[0])
      else:
        jax_arr = jax.device_put(arr_np, device=devices[0])
      jax_arr.block_until_ready()

  def test_bytes_array_asarray_type_checks(self):
    cpu_devices = jax.devices("cpu")
    if not cpu_devices:
      self.skipTest("Need at least 1 CPU device.")
    np_bytes = np.array([b"\x00\xff", b"ab"], dtype=self.bytes_dtype)
    jax_bytes = jnp.asarray(
        np_bytes, device=cpu_devices[0], dtype=self.bytes_dtype
    )
    self.assertEqual(jax_bytes.dtype, self.bytes_dtype)
    np.testing.assert_array_equal(np.asarray(jax_bytes), np_bytes)

    with self.assertRaises(TypeError):
      jnp.asarray(
          np_bytes, device=cpu_devices[0], dtype=np.dtypes.StringDType()
      )
    with self.assertRaises(TypeError):
      jnp.asarray(
          np.array(["a", "b"], dtype=np.dtypes.StringDType()),
          device=cpu_devices[0],
          dtype=self.bytes_dtype,
      )
    with self.assertRaises(TypeError):
      jnp.asarray(
          np.arange(2, dtype=np.int32),
          device=cpu_devices[0],
          dtype=self.bytes_dtype,
      )

  def test_jit_and_grad_reject_bytes_arrays(self):
    arr = self._make_test_bytes_array()
    with self.assertRaisesRegex(
        TypeError, r"Argument.*is not a valid JAX type."
    ):
      jax.jit(lambda x: x)(arr)
    with self.assertRaisesRegex(
        TypeError, r"Argument.*is not a valid JAX type."
    ):
      jax.grad(lambda x: x)(arr)

  def test_vmap_without_jit_works_with_bytes_arrays(self):
    f = jax.vmap(lambda x: x)
    input_array = self._make_test_bytes_array()
    output_array = f(input_array)
    self.assertEqual(output_array.dtype, input_array.dtype)
    np.testing.assert_array_equal(output_array, input_array)

  def test_vmap_with_jit_fails_with_bytes_arrays(self):
    f = jax.vmap(lambda x: x + jnp.arange(2))
    input_array = self._make_test_bytes_array()
    self.assertRaisesRegex(
        ValueError,
        r".*BytesDType.*is not a valid dtype",
        lambda: f(input_array),
    )

  def test_bytes_array_concurrent_copy_and_equality(self):
    expected = np.array(
        [b"\x00\xff" * 1024, b"\xfe\x01" * 1024], dtype=self.bytes_dtype
    )

    def worker(arr: jax.Array) -> None:
      for _ in range(10):
        arr.copy_to_host_async()
        out = np.asarray(arr)
        self.assertTrue(bool(np.all(out == expected)))
        self.assertFalse(bool(np.any(out != expected)))

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
      for _ in range(5):
        arr = self._make_test_bytes_array(
            items=[b"\x00\xff" * 1024, b"\xfe\x01" * 1024]
        )
        futures = [executor.submit(worker, arr) for _ in range(8)]
        for f in futures:
          f.result()

  @parameterized.product(
      dtype_kind=("bytes", "string", "int32"),
      asarray=(False, True),
  )
  @jtu.run_on_devices("cpu")
  def test_replicated_put_single_host_buffer_and_validation(
      self, dtype_kind, asarray
  ):
    cpu_devices = jax.devices("cpu")
    if len(cpu_devices) < 2:
      self.skipTest("Need at least 2 CPU devices.")
    devices = cpu_devices[:2]
    mesh = jax.sharding.Mesh(np.array(devices), ("x",))
    sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    if dtype_kind == "bytes":
      base = np.array(
          [[b"\x00\xff", b"a"], [b"\x80\xfe", b"b"]], dtype=self.bytes_dtype
      )
    elif dtype_kind == "string":
      base = np.array(
          [["aa", "bb"], ["cc", "dd"]], dtype=np.dtypes.StringDType()
      )
    else:
      base = np.arange(4, dtype=np.int32).reshape((2, 2))
    arr = base[:, ::2]  # non-contiguous slice

    out = (
        jnp.asarray(arr, device=sharding)
        if asarray
        else jax.device_put(arr, sharding)
    )
    out.block_until_ready()
    self.assertEqual(out.dtype, arr.dtype)
    np.testing.assert_array_equal(jax.device_get(out), arr)

    if dtype_kind == "bytes":
      empty = np.empty((2, 0), dtype=self.bytes_dtype)
      out_empty = (
          jnp.asarray(empty, device=sharding)
          if asarray
          else jax.device_put(empty, sharding)
      )
      np.testing.assert_array_equal(jax.device_get(out_empty), empty)

    if asarray:
      return
    aval = core.shaped_abstractify(arr)
    # Repeated PyArray shards must still go through per-device handling.
    arr_jax = jax.device_put(arr, devices[0])
    out_jax = pxla.batched_device_put(
        aval, sharding, [arr_jax, arr_jax], devices
    )
    np.testing.assert_array_equal(jax.device_get(out_jax), arr)

    # Distinct invalid shards after slot 0 must still fail validation.
    with self.assertRaises(jax.errors.JaxRuntimeError):
      pxla.batched_device_put(aval, sharding, [arr, object()], devices)
    if dtype_kind == "string":
      empty_str = np.empty((0,), dtype=np.dtypes.StringDType())
      with self.assertRaises(jax.errors.JaxRuntimeError):
        pxla.batched_device_put(aval, sharding, [arr, empty_str], devices)

  @jtu.run_on_devices("cpu")
  def test_replicated_put_python_scalar_handles(self):
    cpu_devices = jax.devices("cpu")
    if len(cpu_devices) < 2:
      self.skipTest("Need at least 2 CPU devices.")
    devices = cpu_devices[:2]
    mesh = jax.sharding.Mesh(np.array(devices), ("x",))
    sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    aval = core.ShapedArray((), np.dtype(np.int32), weak_type=True)

    out = pxla.batched_device_put(aval, sharding, [7, 7], devices)
    self.assertEqual(int(jax.device_get(out)), 7)
    with self.assertRaises(jax.errors.JaxRuntimeError):
      pxla.batched_device_put(aval, sharding, [7, 1 << 100], devices)


if __name__ == "__main__":
  absltest.main(testLoader=jtu.JaxTestLoader())
