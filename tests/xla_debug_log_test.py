# Copyright 2026 The JAX Authors.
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

"""Tests for xla_debug_log."""

import functools
import re
import sys

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import sharding
from jax._src import test_util as jtu
from jax._src.xla_debug_log import log as xla_debug_log
import jax.numpy as jnp
import numpy as np

NamedSharding = sharding.NamedSharding
Mesh = sharding.Mesh
PartitionSpec = sharding.PartitionSpec
partial = functools.partial
jax.config.parse_flags_with_absl()


@jtu.thread_unsafe_test_class()  # TPU callbacks and clear_caches() aren't thread-safe.
class XlaDebugLogTest(jtu.JaxTestCase):

  def setUp(self):
    super().setUp()
    if not jtu.test_device_matches(["tpu"]):
      self.skipTest("Requires TPU")
    if not jtu.is_libtpu_at_least(
        "0.0.51"
    ) or not jtu.pjrt_c_api_version_at_least(0, 117):
      self.skipTest("Requires libtpu >= 0.0.51 and PJRT C API >= 0.117")

  def tearDown(self):
    super().tearDown()
    jax.clear_caches()

  def test_callback_invoked(self):
    recorded_literals = []

    def my_callback(replica_id, partition_id, literal):
      recorded_literals.append((replica_id, partition_id, literal))

    @jax.jit
    def demo(x, y):
      sum_val = x + y
      xla_debug_log(log_mode="GUARANTEED")(my_callback, x)
      xla_debug_log(log_mode="GUARANTEED")(my_callback, y)
      xla_debug_log(log_mode="GUARANTEED")(my_callback, sum_val)
      return sum_val

    x = np.array([1, 2, 3], dtype=np.int32)
    y = np.array([4, 5, 6], dtype=np.int32)

    demo(x, y).block_until_ready()

    self.assertLen(recorded_literals, 3)

    found_x = any(np.allclose(lit, x) for _, _, lit in recorded_literals)
    found_y = any(np.allclose(lit, y) for _, _, lit in recorded_literals)
    found_sum = any(np.allclose(lit, x + y) for _, _, lit in recorded_literals)

    self.assertTrue(found_x)
    self.assertTrue(found_y)
    self.assertTrue(found_sum)

  def test_callback_with_sharding(self):
    devices = jax.devices()
    if len(devices) < 2:
      self.skipTest("This test requires at least 2 devices for sharding.")

    recorded_literals = []

    def my_callback(replica_id, partition_id, literal):
      recorded_literals.append((replica_id, partition_id, literal))

    mesh = Mesh(devices, axis_names=("data_axis",))
    sharding_spec = PartitionSpec("data_axis")
    data_sharding = NamedSharding(mesh, sharding_spec)

    @jax.jit
    def demo(x):
      xla_debug_log()(my_callback, x)
      return x * 2

    tensor_shape = (len(devices) * 4,)
    x_data = np.arange(np.prod(tensor_shape), dtype=np.int32).reshape(
        tensor_shape
    )
    x_sharded = jax.device_put(x_data, data_sharding)

    demo(x_sharded).block_until_ready()

    found = False
    for replica_id, partition_id, literal in recorded_literals:
      self.assertEqual(replica_id, 0)
      self.assertEqual(partition_id, 0)
      if literal.shape == x_data.shape and np.allclose(literal, x_data):
        found = True

    self.assertTrue(found, "Did not find expected literal in callbacks.")

  def test_callback_with_partitioned(self):
    devices = jax.devices()
    if len(devices) < 2:
      self.skipTest("This test requires at least 2 devices for sharding.")

    recorded_70 = []
    recorded_71 = []

    mesh = Mesh(devices, axis_names=("data_axis",))
    sharding_spec = PartitionSpec("data_axis")
    data_sharding = NamedSharding(mesh, sharding_spec)

    @jax.jit
    def demo(x):
      xla_debug_log(
          partitioned=True,
          log_mode="GUARANTEED",
      )(lambda r, p, l: recorded_70.append((p, l)), x)
      xla_debug_log(
          partitioned=True,
      )(lambda r, p, l: recorded_71.append((p, l)), x)
      return x * 2

    tensor_shape = (len(devices) * 4,)
    x_data = np.arange(np.prod(tensor_shape), dtype=np.int32).reshape(
        tensor_shape
    )
    x_sharded = jax.device_put(x_data, data_sharding)

    demo(x_sharded).block_until_ready()

    def verify_literals(recorded):
      self.assertEqual(len(recorded), len(devices))
      for part_id, lit in recorded:
        self.assertEqual(lit.shape, (4,))
        start = part_id * 4
        end = start + 4
        np.testing.assert_allclose(lit, x_data[start:end])

    verify_literals(recorded_70)
    verify_literals(recorded_71)

  def test_callback_with_shard_map(self):
    devices = jax.devices()
    if len(devices) < 2:
      self.skipTest("This test requires at least 2 devices for shard_map.")

    recorded_literals = []

    def my_callback(replica_id, partition_id, literal):
      recorded_literals.append((replica_id, partition_id, literal))

    mesh = Mesh(np.array(devices[:2]), axis_names=("x",))

    @jax.jit
    @partial(
        jax.shard_map,
        mesh=mesh,
        in_specs=PartitionSpec("x", None),
        out_specs=PartitionSpec("x", None),
    )
    def demo(x):
      res = x @ x
      xla_debug_log(log_mode="GUARANTEED")(my_callback, res)
      return res

    x_data = np.arange(8, dtype=np.float32).reshape(4, 2)
    expected_shard0 = x_data[0:2, :]
    expected_shard1 = x_data[2:4, :]
    expected_res0 = expected_shard0 @ expected_shard0
    expected_res1 = expected_shard1 @ expected_shard1

    demo(x_data).block_until_ready()

    self.assertLen(recorded_literals, 2)

    found_res0 = any(
        np.allclose(lit, expected_res0) for _, _, lit in recorded_literals
    )
    found_res1 = any(
        np.allclose(lit, expected_res1) for _, _, lit in recorded_literals
    )

    self.assertTrue(found_res0, "Did not find expected result for shard 0.")
    self.assertTrue(found_res1, "Did not find expected result for shard 1.")

  def test_callback_with_2d_shard_map(self):
    devices = jax.devices()
    if len(devices) < 4:
      self.skipTest("This test requires at least 4 devices for 2D shard_map.")

    recorded_literals = []

    def my_callback(replica_id, partition_id, literal):
      recorded_literals.append((replica_id, partition_id, literal))

    mesh = Mesh(np.array(devices[:4]).reshape(2, 2), axis_names=("x", "y"))

    @jax.jit
    @partial(
        jax.shard_map,
        mesh=mesh,
        in_specs=PartitionSpec("x", "y"),
        out_specs=PartitionSpec("x", "y"),
    )
    def demo(x):
      res = x * 2
      xla_debug_log(log_mode="GUARANTEED")(my_callback, res)
      return res

    x_data = np.arange(16, dtype=np.int32).reshape(4, 4)
    demo(x_data).block_until_ready()

    self.assertLen(recorded_literals, 4)
    for _, _, lit in recorded_literals:
      self.assertEqual(lit.shape, (2, 2))

  def test_callback_with_sharding_in_shard_map(self):
    devices = jax.devices()
    if len(devices) < 4:
      self.skipTest(
          "This test requires at least 4 devices for sharding in shard_map."
      )

    recorded_literals = []

    def my_callback(replica_id, partition_id, literal):
      recorded_literals.append((replica_id, partition_id, literal))

    mesh = Mesh(np.array(devices[:4]).reshape(2, 2), axis_names=("x", "y"))

    @jax.jit
    @partial(
        jax.shard_map,
        mesh=mesh,
        in_specs=PartitionSpec("x"),
        out_specs=PartitionSpec("x"),
        axis_names={"x"},
        check_vma=False,
    )
    def demo(x):
      x = jax.lax.with_sharding_constraint(x, PartitionSpec(None, "y"))
      res = x * 2
      xla_debug_log(log_mode="GUARANTEED")(my_callback, res)
      return res

    x_data = np.arange(16, dtype=np.int32).reshape(4, 4).astype(np.float32)
    x_sharding = jax.sharding.NamedSharding(mesh, PartitionSpec("x", None))
    x_data = jax.device_put(x_data, x_sharding)
    demo(x_data).block_until_ready()

    self.assertLen(recorded_literals, 2)
    for _, _, lit in recorded_literals:
      self.assertEqual(lit.shape, (2, 4))

  def test_callback_with_replication(self):
    devices = jax.devices()
    if len(devices) < 4:
      self.skipTest(
          "This test requires at least 4 devices for replication test."
      )

    recorded_x = []
    recorded_y = []

    mesh = Mesh(np.array(devices[:4]).reshape(2, 2), axis_names=("x", "y"))

    @jax.jit
    def demo(x, y):
      xla_debug_log(
          log_mode="GUARANTEED",
      )(lambda r, p, l: recorded_x.append(l), x)
      xla_debug_log(
          log_mode="GUARANTEED",
      )(lambda r, p, l: recorded_y.append(l), y)
      xla_debug_log()(lambda r, p, l: recorded_x.append(l), x)
      xla_debug_log()(lambda r, p, l: recorded_y.append(l), y)
      return x, y

    sharding_x = NamedSharding(mesh, PartitionSpec(None, None))
    sharding_y = NamedSharding(mesh, PartitionSpec(None, "y"))

    x_data = np.arange(256, dtype=np.float32).reshape(16, 16)
    y_data = np.arange(256, dtype=np.float32).reshape(16, 16) + 10.0

    x_placed = jax.device_put(x_data, sharding_x)
    y_placed = jax.device_put(y_data, sharding_y)

    res = demo(x_placed, y_placed)
    res[0].block_until_ready()
    res[1].block_until_ready()

    self.assertTrue(recorded_x)
    self.assertTrue(recorded_y)

    for lit in recorded_x:
      self.assertEqual(lit.shape, (16, 16))
      np.testing.assert_allclose(lit, x_data)
    for lit in recorded_y:
      self.assertEqual(lit.shape, (16, 16))
      np.testing.assert_allclose(lit, y_data)

  @parameterized.named_parameters(
      ("f64", np.float64, [1.1, 2.2, 3.3], [4.4, 5.5, 6.6]),
      ("s64", np.int64, [10, 20, 30], [40, 50, 60]),
      (
          "u64",
          np.uint64,
          [1 << 40, 2 << 40, 3 << 40],
          [4 << 40, 5 << 40, 6 << 40],
      ),
  )
  def test_callback_with_64bit_dtype(self, dtype, x_vals, y_vals):
    recorded_literals = []

    def my_callback(replica_id, partition_id, literal):
      recorded_literals.append((replica_id, partition_id, literal))

    with jax.enable_x64():

      @jax.jit
      def demo(x, y):
        sum_val = x + y
        xla_debug_log(log_mode="GUARANTEED")(my_callback, sum_val)
        return sum_val

      x = np.array(x_vals, dtype=dtype)
      y = np.array(y_vals, dtype=dtype)

      demo(x, y).block_until_ready()

    self.assertTrue(
        any(
            literal.dtype == dtype and np.allclose(literal, x + y)
            for _, _, literal in recorded_literals
        )
    )

  def test_callback_with_multiple_modes(self):
    recorded_literals = []

    def my_callback(replica_id, partition_id, literal):
      recorded_literals.append((replica_id, partition_id, literal))

    @jax.jit
    def demo(a, b):
      r = a + b
      xla_debug_log(log_mode="GUARANTEED")(my_callback, r)
      xla_debug_log()(my_callback, r)
      return r

    a = np.array([1, 2, 3], dtype=np.int32)
    b = np.array([4, 5, 6], dtype=np.int32)

    demo(a, b).block_until_ready()

    self.assertLen(recorded_literals, 2)
    for _, _, literal in recorded_literals:
      np.testing.assert_allclose(literal, a + b)

  def test_module_annotated_with_log_mode(self):
    def my_callback(replica_id, partition_id, literal):
      del replica_id, partition_id, literal

    def make_fn(*log_modes):
      def fn(x):
        for log_mode in log_modes:
          kwargs = {} if log_mode is None else {"log_mode": log_mode}
          xla_debug_log(**kwargs)(my_callback, x)
        return x + 1

      return jax.jit(fn)

    x = np.array([1, 2, 3], dtype=np.int32)

    no_log_text = jax.jit(lambda x: x + 1).lower(x).as_text()
    self.assertNotIn("_xla_debug_log", no_log_text)

    default_text = make_fn(None).lower(x).as_text()
    self.assertIn('_xla_debug_log = "DEFAULT"', default_text)

    guaranteed_text = make_fn("GUARANTEED").lower(x).as_text()
    self.assertIn('_xla_debug_log = "GUARANTEED"', guaranteed_text)

    # Precedence order: FUSION_DEBUGGER > GUARANTEED > NO_FUSION > DEFAULT.
    for log_modes in (
        ("DEFAULT", "NO_FUSION"),
        ("NO_FUSION", "DEFAULT"),
    ):
      text = make_fn(*log_modes).lower(x).as_text()
      self.assertIn('_xla_debug_log = "NO_FUSION"', text)

    for log_modes in (
        ("DEFAULT", "GUARANTEED"),
        ("GUARANTEED", "DEFAULT"),
        ("NO_FUSION", "GUARANTEED"),
        ("GUARANTEED", "NO_FUSION"),
    ):
      text = make_fn(*log_modes).lower(x).as_text()
      self.assertIn('_xla_debug_log = "GUARANTEED"', text)

    # FUSION_DEBUGGER takes precedence regardless of the order of the logs.
    for log_modes in (
        ("GUARANTEED", "FUSION_DEBUGGER", None),
        ("FUSION_DEBUGGER", "GUARANTEED"),
        ("GUARANTEED", "inspect_fused"),
        ("inspect_fused", "GUARANTEED"),
    ):
      text = make_fn(*log_modes).lower(x).as_text()
      self.assertIn('_xla_debug_log = "FUSION_DEBUGGER"', text)

  def test_multi_value_callback_with_missing_operand(self):
    recorded_results = []

    def my_callback(replica_id, partition_id, *args):
      recorded_results.append(args)

    @jax.jit
    def demo(x):
      sin_x = jax.lax.sin(x)

      def cond_fun(state):
        loop_iter, _ = state
        return loop_iter < 2

      def body_fun(state):
        loop_iter, val = state
        new_loop_iter = loop_iter + 1
        xla_debug_log()(my_callback, new_loop_iter, sin_x)
        return new_loop_iter, val + 1.0

      return jax.lax.while_loop(cond_fun, body_fun, (0, x)), sin_x

    x = np.array([10.0, 20.0, 30.0], dtype=np.float32)
    demo(x)[0][0].block_until_ready()

    self.assertLen(recorded_results, 2)

    self.assertLen(recorded_results[0], 2)
    self.assertEqual(recorded_results[0][0], 1)
    self.assertIsNone(recorded_results[0][1])

    self.assertLen(recorded_results[1], 2)
    self.assertEqual(recorded_results[1][0], 2)
    self.assertIsNone(recorded_results[1][1])

  @parameterized.named_parameters(
      ("guaranteed", "GUARANTEED"),
      ("non_guaranteed", None),
  )
  def test_multi_value_callback(self, log_mode):
    recorded_results = []

    def my_callback(replica_id, partition_id, x, y, sum_val):
      recorded_results.append((x, y, sum_val))

    kwargs = {} if log_mode is None else {"log_mode": log_mode}

    @jax.jit
    def demo(x, y):
      sum_val = x + y
      xla_debug_log(**kwargs)(my_callback, x, y, sum_val)
      return sum_val

    x = np.array([1, 2, 3], dtype=np.int32)
    y = np.array([4, 5, 6], dtype=np.int32)

    demo(x, y).block_until_ready()

    self.assertLen(recorded_results, 1)
    val_x, val_y, val_sum = recorded_results[0]
    np.testing.assert_allclose(val_x, x)
    np.testing.assert_allclose(val_y, y)
    np.testing.assert_allclose(val_sum, x + y)

  def test_callback_with_free_form_arguments(self):
    recorded_args = []
    recorded_kwargs = []

    def my_callback(replica_id, partition_id, *args, **kwargs):
      recorded_args.append(args)
      recorded_kwargs.append(kwargs)

    @jax.jit
    def demo(a, b, c, d, e, f, g, h, i, j, k):
      xla_debug_log(log_mode="GUARANTEED")(
          my_callback,
          a,
          [b, c],
          (d, (e, f)),
          {"g": g},
          h=h,
          ijk={"i": i, "jk": [j, k]},
      )
      return a

    a = np.array([1], dtype=np.int32)
    b = np.array([2], dtype=np.int32)
    c = np.array([3], dtype=np.int32)
    d = np.array([4], dtype=np.int32)
    e = np.array([5], dtype=np.int32)
    f = np.array([6], dtype=np.int32)
    g = np.array([7], dtype=np.int32)
    h = np.array([8], dtype=np.int32)
    i = np.array([9], dtype=np.int32)
    j = np.array([10], dtype=np.int32)
    k = np.array([11], dtype=np.int32)

    demo(a, b, c, d, e, f, g, h, i, j, k).block_until_ready()

    self.assertLen(recorded_args, 1)
    self.assertLen(recorded_kwargs, 1)

    args = recorded_args[0]
    kwargs = recorded_kwargs[0]

    self.assertEqual(len(args), 4)
    np.testing.assert_allclose(args[0], a)

    self.assertIsInstance(args[1], list)
    self.assertEqual(len(args[1]), 2)
    np.testing.assert_allclose(args[1][0], b)
    np.testing.assert_allclose(args[1][1], c)

    self.assertIsInstance(args[2], tuple)
    self.assertEqual(len(args[2]), 2)
    np.testing.assert_allclose(args[2][0], d)
    self.assertIsInstance(args[2][1], tuple)
    self.assertEqual(len(args[2][1]), 2)
    np.testing.assert_allclose(args[2][1][0], e)
    np.testing.assert_allclose(args[2][1][1], f)

    self.assertIsInstance(args[3], dict)
    self.assertIn("g", args[3])
    np.testing.assert_allclose(args[3]["g"], g)

    self.assertIn("h", kwargs)
    np.testing.assert_allclose(kwargs["h"], h)

    self.assertIn("ijk", kwargs)
    self.assertIsInstance(kwargs["ijk"], dict)
    self.assertIn("i", kwargs["ijk"])
    np.testing.assert_allclose(kwargs["ijk"]["i"], i)
    self.assertIn("jk", kwargs["ijk"])
    self.assertIsInstance(kwargs["ijk"]["jk"], list)
    self.assertEqual(len(kwargs["ijk"]["jk"]), 2)
    np.testing.assert_allclose(kwargs["ijk"]["jk"][0], j)
    np.testing.assert_allclose(kwargs["ijk"]["jk"][1], k)

  def test_callback_exception_handled(self):
    unraisable_exceptions = []
    old_hook = sys.unraisablehook
    sys.unraisablehook = unraisable_exceptions.append

    def failing_callback(replica_id, partition_id, literal):
      del replica_id, partition_id, literal
      raise ValueError("Callback error")

    @jax.jit
    def demo(x):
      xla_debug_log(log_mode="GUARANTEED")(failing_callback, x)
      return x * 2

    try:
      x = np.array([1, 2, 3], dtype=np.int32)
      result = demo(x)
      result.block_until_ready()
    finally:
      sys.unraisablehook = old_hook

    np.testing.assert_allclose(result, x * 2)
    self.assertLen(unraisable_exceptions, 1)
    self.assertIsInstance(unraisable_exceptions[0].exc_value, ValueError)
    self.assertIn("Callback error", str(unraisable_exceptions[0].exc_value))

  def test_nested_jit_and_cond_callbacks_invoked(self):
    recorded_jit = []
    recorded_cond = []

    @jax.jit
    def inner(x):
      y = x * 2
      xla_debug_log(log_mode="GUARANTEED")(
          lambda r, p, lit: recorded_jit.append(np.array(lit)), y
      )
      return y

    @jax.jit
    def outer(a, b):
      return inner(a) + inner(b)

    a = np.array([1, 2, 3], dtype=np.int32)
    b = np.array([10, 20, 30], dtype=np.int32)
    outer(a, b).block_until_ready()

    self.assertLen(recorded_jit, 2)
    self.assertTrue(any(np.array_equal(v, a * 2) for v in recorded_jit))
    self.assertTrue(any(np.array_equal(v, b * 2) for v in recorded_jit))

    def branch_fn(z):
      w = z + 5
      xla_debug_log(log_mode="GUARANTEED")(
          lambda r, p, lit: recorded_cond.append(np.array(lit)), w
      )
      return w

    @jax.jit
    def run_cond(pred, z):
      return jax.lax.cond(pred, branch_fn, branch_fn, z)

    run_cond(True, a).block_until_ready()
    self.assertLen(recorded_cond, 1)
    np.testing.assert_array_equal(recorded_cond[0], a + 5)

  def test_callback_with_vmap_in_axes(self):
    recorded = []

    def fn(x_col, y_unmapped):
      z = x_col + y_unmapped
      xla_debug_log(log_mode="GUARANTEED")(
          lambda r, p, a, b, c: recorded.append((a, b, c)),
          x_col,
          y_unmapped,
          z,
      )
      return z

    x = np.arange(15, dtype=np.int32).reshape(3, 5)
    y = np.array([100, 200, 300], dtype=np.int32)

    out = jax.jit(jax.vmap(fn, in_axes=(1, None)))(x, y)
    out.block_until_ready()

    self.assertLen(recorded, 1)
    got_x, got_y, got_z = recorded[0]
    self.assertEqual(got_x.shape, (5, 3))
    self.assertEqual(got_y.shape, (5, 3))
    self.assertEqual(got_z.shape, (5, 3))
    np.testing.assert_array_equal(got_x, x.T)
    np.testing.assert_array_equal(got_y, np.broadcast_to(y, (5, 3)))
    np.testing.assert_array_equal(got_z, x.T + y)

    # Also verify nested vmap with distinct in_axes.
    recorded_nested = []

    def fn_nested(a_elem, b_elem):
      s = a_elem + b_elem
      xla_debug_log(log_mode="GUARANTEED")(
          lambda r, p, a_v, b_v, s_v: recorded_nested.append((a_v, b_v, s_v)),
          a_elem,
          b_elem,
          s,
      )
      return s

    a_nested = np.arange(2 * 3 * 4, dtype=np.int32).reshape(2, 3, 4)
    b_nested = np.arange(3 * 2, dtype=np.int32).reshape(3, 2)
    vmapped = jax.vmap(
        jax.vmap(fn_nested, in_axes=(1, None)),
        in_axes=(0, 1),
    )
    jax.jit(vmapped)(a_nested, b_nested).block_until_ready()

    self.assertLen(recorded_nested, 1)
    got_a, got_b, got_s = recorded_nested[0]
    expected_a = np.moveaxis(a_nested, 2, 1)  # (2, 4, 3)
    expected_b = np.broadcast_to(b_nested.T[:, None, :], (2, 4, 3))
    np.testing.assert_array_equal(got_a, expected_a)
    np.testing.assert_array_equal(got_b, expected_b)
    np.testing.assert_array_equal(got_s, expected_a + expected_b)

  def test_callback_arrays_are_read_only(self):
    writeable_flags = []
    mutation_errors = []
    second_callback_values = []

    def mutating_callback(replica_id, partition_id, literal):
      del replica_id, partition_id
      writeable_flags.append(literal.flags.writeable)
      try:
        literal[...] = 0
      except ValueError as e:
        mutation_errors.append(e)

    def observer_callback(replica_id, partition_id, literal):
      del replica_id, partition_id
      second_callback_values.append(np.array(literal))

    @jax.jit
    def demo(x):
      y = x + 10
      xla_debug_log()(mutating_callback, y)
      xla_debug_log()(observer_callback, y)
      return y

    x = np.array([1, 2, 3], dtype=np.int32)
    demo(x).block_until_ready()

    self.assertEqual(writeable_flags, [False])
    self.assertLen(mutation_errors, 1)
    self.assertLen(second_callback_values, 1)
    np.testing.assert_array_equal(second_callback_values[0], x + 10)

    # Also verify sub-byte dtype (int4) read-only conversion and values.
    int4_values = []

    def int4_callback(replica_id, partition_id, literal):
      del replica_id, partition_id
      int4_values.append((literal.flags.writeable, np.array(literal)))

    @jax.jit
    def demo_int4(v):
      xla_debug_log(log_mode="GUARANTEED")(int4_callback, v)
      return v

    x_int4 = jax.numpy.array([[-3, -1, 0, 7], [2, -8, 4, 5]], dtype=jax.numpy.int4)
    demo_int4(x_int4).block_until_ready()
    self.assertLen(int4_values, 1)
    self.assertFalse(int4_values[0][0])
    np.testing.assert_array_equal(
        int4_values[0][1].astype(np.int32),
        np.array([[-3, -1, 0, 7], [2, -8, 4, 5]], dtype=np.int32),
    )

  def _skip_if_fusion_debugger_unsupported(self):
    device_kind = jax.devices()[0].device_kind
    if any(k in device_kind.lower() for k in ("v2", "v3", "v4")):
      self.skipTest(f"FusionDebugger is not supported on {device_kind}")

  def test_callback_with_inspect_fused(self):
    self._skip_if_fusion_debugger_unsupported()
    recorded_literals = []

    def my_callback(replica_id, partition_id, literal):
      recorded_literals.append((replica_id, partition_id, literal))

    @jax.jit
    def demo(x, y):
      sum_val = x + y
      prod_val = sum_val * sum_val
      xla_debug_log(log_mode="inspect_fused")(my_callback, sum_val)
      return prod_val

    x = np.array([1, -2, 100000000], dtype=np.int32)
    y = np.array([4, 5, 7], dtype=np.int32)

    demo(x, y).block_until_ready()

    self.assertLen(recorded_literals, 1)
    actual = recorded_literals[0][2]
    self.assertEqual(actual.dtype, np.int32)
    np.testing.assert_array_equal(actual, x + y)

  def test_callback_with_inspect_fused_dtypes(self):
    self._skip_if_fusion_debugger_unsupported()
    recorded = {}

    def make_cb(name):
      def cb(replica_id, partition_id, val):
        del replica_id, partition_id
        recorded[name] = np.array(val)

      return cb

    @jax.jit
    def demo(x_bf16, y_bf16, a_s32, b_s32, a_s8, b_s8):
      bf16_sum = x_bf16 + y_bf16
      bf16_out = bf16_sum * jnp.bfloat16(2.0)
      pred_cmp = a_s32 < b_s32
      selected = jnp.where(pred_cmp, a_s32 + b_s32, a_s32 - b_s32)
      pred_root = a_s32 == b_s32
      s8_root = (a_s8 + b_s8) * jnp.int8(2)
      xla_debug_log(log_mode="inspect_fused")(make_cb("bf16"), bf16_sum)
      xla_debug_log(log_mode="inspect_fused")(make_cb("pred"), pred_cmp)
      xla_debug_log(log_mode="inspect_fused")(make_cb("pred_root"), pred_root)
      xla_debug_log(log_mode="inspect_fused")(make_cb("s8_root"), s8_root)
      return bf16_out, selected, pred_root, s8_root

    x_bf16 = jnp.array([1.5, -2.0, 3.25, 4.0], dtype=jnp.bfloat16)
    y_bf16 = jnp.array([0.5, 4.0, -1.25, 2.0], dtype=jnp.bfloat16)
    a_s32 = np.array([1, 10, -5, 7], dtype=np.int32)
    b_s32 = np.array([5, 2, 0, 7], dtype=np.int32)
    a_s8 = np.array([1, -3, 10, -12], dtype=np.int8)
    b_s8 = np.array([4, 5, -2, 7], dtype=np.int8)

    out_bf16, out_sel, out_pred_root, out_s8_root = demo(
        x_bf16, y_bf16, a_s32, b_s32, a_s8, b_s8
    )
    out_bf16.block_until_ready()
    out_sel.block_until_ready()
    out_pred_root.block_until_ready()
    out_s8_root.block_until_ready()

    self.assertIn("bf16", recorded)
    self.assertEqual(recorded["bf16"].dtype, jnp.bfloat16)
    np.testing.assert_allclose(
        recorded["bf16"].astype(np.float32),
        np.asarray(x_bf16 + y_bf16, dtype=np.float32),
    )

    self.assertIn("pred", recorded)
    self.assertEqual(recorded["pred"].dtype, np.bool_)
    np.testing.assert_array_equal(recorded["pred"], a_s32 < b_s32)

    self.assertIn("pred_root", recorded)
    self.assertEqual(recorded["pred_root"].dtype, np.bool_)
    np.testing.assert_array_equal(recorded["pred_root"], a_s32 == b_s32)

    self.assertIn("s8_root", recorded)
    self.assertEqual(recorded["s8_root"].dtype, np.int8)
    np.testing.assert_array_equal(
        recorded["s8_root"], (a_s8 + b_s8) * np.int8(2)
    )

  def test_callback_with_inspect_fused_and_default_mixed(self):
    self._skip_if_fusion_debugger_unsupported()
    fused_records = []
    default_records = []

    @jax.jit
    def demo(a, b, bias):
      dot_out = jnp.matmul(a, b)
      xla_debug_log(log_mode="DEFAULT")(
          lambda r, p, v: default_records.append(np.array(v)), dot_out
      )
      dot2 = jnp.matmul(dot_out, b)
      shifted = dot2 + bias
      scaled = shifted * 2.0
      xla_debug_log(log_mode="inspect_fused")(
          lambda r, p, v: fused_records.append(np.array(v)), shifted
      )
      return dot_out, scaled - 1.0

    a = np.arange(16, dtype=np.float32).reshape(4, 4)
    b = np.eye(4, dtype=np.float32) * 3.0
    bias = np.ones((4, 4), dtype=np.float32) * 5.0

    out_dot, out_scaled = demo(a, b, bias)
    out_dot.block_until_ready()
    out_scaled.block_until_ready()

    self.assertLen(default_records, 1)
    self.assertLen(fused_records, 1)
    np.testing.assert_allclose(default_records[0], a @ b)
    np.testing.assert_allclose(fused_records[0], ((a @ b) @ b) + bias)

  def test_callback_with_inspect_fused_loop(self):
    self._skip_if_fusion_debugger_unsupported()
    recorded_literals = []

    def my_callback(replica_id, partition_id, literal):
      recorded_literals.append((replica_id, partition_id, literal))

    @jax.jit
    def demo(x, y):
      def cond_fun(state):
        loop_iter, _ = state
        return loop_iter < 2

      def body_fun(state):
        loop_iter, val = state
        new_loop_iter = loop_iter + 1
        sum_val = val + y
        prod_val = sum_val * sum_val
        xla_debug_log(log_mode="inspect_fused")(my_callback, sum_val)
        return new_loop_iter, prod_val

      return jax.lax.while_loop(cond_fun, body_fun, (0, x))

    x = np.array([1, 2, 3], dtype=np.int32)
    y = np.array([4, 5, 6], dtype=np.int32)

    demo(x, y)[1].block_until_ready()

    self.assertLen(recorded_literals, 2)
    expected_0 = x + y
    expected_1 = (x + y) ** 2 + y

    actual_0 = recorded_literals[0][2]
    actual_1 = recorded_literals[1][2]
    self.assertEqual(actual_0.dtype, np.int32)
    self.assertEqual(actual_1.dtype, np.int32)
    np.testing.assert_array_equal(actual_0, expected_0)
    np.testing.assert_array_equal(actual_1, expected_1)


class XlaDebugLogLoweringTest(jtu.JaxTestCase):

  def test_zero_dynamic_operands_raises(self):
    cb = lambda *args, **kwargs: None
    with self.assertRaisesRegex(ValueError, "at least one dynamic"):
      xla_debug_log()(cb)
    with self.assertRaisesRegex(ValueError, "at least one dynamic"):
      xla_debug_log()(cb, "static_label", None, meta={"k": "v"})

  def test_invalid_log_mode_raises(self):
    with self.assertRaisesRegex(ValueError, "Unsupported log_mode"):
      xla_debug_log(log_mode="garanteed")
    with self.assertRaisesRegex(ValueError, "Invalid log_mode"):
      xla_debug_log(log_mode=None)

  def test_nested_jit_and_cond_unique_callback_ids_in_mlir(self):
    cb = lambda *args: None
    x = np.array([1, 2, 3], dtype=np.int32)

    for inline in (True, False):

      @partial(jax.jit, inline=inline)
      def inner(v):
        y = v + 1
        xla_debug_log(log_mode="GUARANTEED")(cb, y)
        return y

      @jax.jit
      def outer(a, b):
        return inner(a) + inner(b)

      lowered = outer.lower(x, x)
      mlir_text = lowered.as_text()
      ids = re.findall(r'callback_id(?:\\22|\\"|"):\s*(\d+)', mlir_text)
      self.assertLen(ids, 2)
      self.assertLen(set(ids), 2)

    def branch(v):
      y = v + 2
      xla_debug_log(log_mode="GUARANTEED")(cb, y)
      return y

    @jax.jit
    def cond_fn(pred, v):
      return jax.lax.cond(pred, branch, branch, v)

    cond_text = cond_fn.lower(True, x).as_text()
    cond_ids = re.findall(r'callback_id(?:\\22|\\"|"):\s*(\d+)', cond_text)
    self.assertLen(cond_ids, 2)
    self.assertLen(set(cond_ids), 2)

    # Repeated higher-order primitives (cond, shard_map) across non-inlined jits
    # must not hit ModuleContext.lowering_cache and duplicate callback_ids.
    @partial(jax.jit, inline=False)
    def cond_helper(pred, v):
      return jax.lax.cond(pred, branch, branch, v)

    @jax.jit
    def repeated_cond_fn(pred, a, b):
      return cond_helper(pred, a) + cond_helper(pred, b)

    repeated_cond_text = repeated_cond_fn.lower(True, x, x).as_text()
    repeated_cond_ids = re.findall(
        r'callback_id(?:\\22|\\"|"):\s*(\d+)', repeated_cond_text
    )
    self.assertLen(repeated_cond_ids, 4)
    self.assertLen(set(repeated_cond_ids), 4)

    mesh = Mesh(np.array(jax.devices()[:1]), axis_names=("x",))

    @partial(jax.jit, inline=False)
    def shmap_helper(v):
      @partial(
          jax.shard_map,
          mesh=mesh,
          in_specs=PartitionSpec("x"),
          out_specs=PartitionSpec("x"),
      )
      def body(local_v):
        y = local_v + 3
        xla_debug_log(log_mode="GUARANTEED")(cb, y)
        return y

      return body(v)

    @jax.jit
    def repeated_shmap_fn(a, b):
      return shmap_helper(a) + shmap_helper(b)

    x_even = np.array([1, 2], dtype=np.int32)
    repeated_shmap_text = repeated_shmap_fn.lower(x_even, x_even).as_text()
    repeated_shmap_ids = re.findall(
        r'callback_id(?:\\22|\\"|"):\s*(\d+)', repeated_shmap_text
    )
    self.assertLen(repeated_shmap_ids, 2)
    self.assertLen(set(repeated_shmap_ids), 2)

  def test_cpu_backend_lowering(self):
    cb = lambda *args: None
    cpu_device = jax.local_devices(backend="cpu")[0]
    x = jax.device_put(np.array([1, 2, 3], dtype=np.int32), cpu_device)

    @jax.jit
    def fn(v):
      xla_debug_log(log_mode="GUARANTEED")(cb, v)
      return v + 1

    lowered = fn.lower(x)
    self.assertIn("xla.debug.Log", lowered.as_text())


if __name__ == "__main__":
  absltest.main(testLoader=jtu.JaxTestLoader())
