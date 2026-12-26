# Copyright 2021 The JAX Authors.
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

import contextlib
import functools
import io
import re
import unittest
from absl.testing import absltest, parameterized
import jax
from jax._src import compilation_cache
from jax._src import config
from jax._src import core
from jax._src import monitoring
from jax._src import test_util as jtu
from jax._src.state.types import AbstractRef
from jax._src.lib import xla_client as xc
from jax.experimental import topologies
from jax.experimental.serialize_executable import (
    deserialize_and_load,
    serialize,
    _JaxPjrtPickler,
)
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P
from jax._src.stages import Stage
import numpy as np

jax.config.parse_flags_with_absl()

prev_xla_flags = None

with contextlib.suppress(ImportError):
  import pytest
  pytestmark = pytest.mark.multiaccelerator


class JaxAotTest(jtu.JaxTestCase):

  @jtu.run_on_devices('tpu', 'gpu')
  def test_pickle_jit_lower(self):
    def fun(x):
      return x * x

    n = jax.device_count()
    with jax.set_mesh(jax.sharding.Mesh(np.array(jax.devices()), ('data',))):
      lowered = jax.jit(
          fun, in_shardings=P('data'), out_shardings=P(None, 'data')
      ).lower(core.ShapedArray(shape=(n, n), dtype=np.float32))

    def verify_serialization(lowered):
      serialized, in_tree, out_tree = serialize(lowered.compile())
      compiled = deserialize_and_load(serialized, in_tree, out_tree)
      self.assertEqual(compiled.as_text(), lowered.compile().as_text())

    verify_serialization(lowered)
    verify_serialization(jax.jit(lambda x: x * x).lower(np.arange(100)))
    verify_serialization(
        jax.pmap(lambda x: x * x).lower(
            np.zeros((len(jax.devices()), 4), dtype=np.float32)))

  def test_topology_jit_serialize(self):
    try:
      aot_topo = topologies.get_topology_desc(
          platform=jax.devices()[0].platform
      )
    except (ValueError, NotImplementedError) as e:
      assert ('topology_name is not specified' in str(e) or
              'topology not implemented' in str(e))
      raise unittest.SkipTest('PJRT Topology not supported')

    if jtu.TEST_WITH_PERSISTENT_COMPILATION_CACHE.value:
      raise unittest.SkipTest('Compilation caching not yet supported.')

    @jax.jit
    def fn(x):
      return x * x

    def lower_and_load(mesh):
      s = jax.sharding.NamedSharding(mesh, P('x', 'y'))
      x_shape = jax.ShapeDtypeStruct(
          shape=(16, 16),
          dtype=jnp.dtype('float32'),
          sharding=s)
      lowered = fn.lower(x_shape)
      serialized, in_tree, out_tree = serialize(lowered.compile())
      compiled = deserialize_and_load(serialized, in_tree, out_tree)
      return compiled

    ref_topo = topologies.get_attached_topology()
    n = max(1, len(ref_topo.devices) // 2)
    mesh_shape = (len(ref_topo.devices) // n, n)

    ref_mesh = topologies.make_mesh(ref_topo, mesh_shape, ('x', 'y'))
    aot_mesh = topologies.make_mesh(aot_topo, mesh_shape, ('x', 'y'))

    # Unlike CPU and GPU, TPU lowerings retain debug info in text format. We'll
    # keep function-level info since that gives us confidence that things match,
    # but line/column level will never match so let's rip them out.
    def normalize_mlir_locations(ir_text: str) -> str:
      lines_removed = re.sub(r'line=(\d+)', 'line=stripped', ir_text)
      columns_removed = re.sub(
          r'column=(\d+)', 'column=stripped', lines_removed)
      return columns_removed

    self.assertEqual(
        normalize_mlir_locations(lower_and_load(ref_mesh).as_text()),
        normalize_mlir_locations(lower_and_load(aot_mesh).as_text())
    )

  def test_get_topology_from_devices(self):
    try:
      aot_topo = topologies.get_topology_desc(
          platform=jax.devices()[0].platform
      )
    except (ValueError, NotImplementedError) as e:
      assert ('topology_name is not specified' in str(e) or
              'topology not implemented' in str(e))
      raise unittest.SkipTest('PJRT Topology not supported')

    topo = xc.get_topology_for_devices(aot_topo.devices)
    ref_topo = xc.get_topology_for_devices(jax.devices())
    self.assertEqual(
        topo.platform_version, aot_topo.devices[0].client.platform_version
    )
    self.assertEqual(topo.platform_version, ref_topo.platform_version)
    self.assertEqual(
        aot_topo.devices[0].client.platform_version,
        jax.devices()[0].client.platform_version,
    )
    self.assertEqual(topo.fingerprint(), ref_topo.fingerprint())

  @jtu.run_on_devices('tpu')
  @jtu.thread_unsafe_test()
  def test_topology_persistent_compilation_cache(self):
    compilation_cache.reset_cache()
    self.addCleanup(compilation_cache.reset_cache)
    cache_dir = self.create_tempdir().full_path
    with (
        jtu.global_config_context(jax_logging_level='DEBUG'),
        config.enable_compilation_cache(True),
        config.raise_persistent_cache_errors(True),
        config.persistent_cache_min_compile_time_secs(0),
        config.persistent_cache_min_entry_size_bytes(0),
        config.compilation_cache_check_contents(False),
        config.compilation_cache_dir(cache_dir),
    ):
      events = []
      monitoring.register_event_listener(events.append)
      self.addCleanup(monitoring.unregister_event_listener, events.append)

      @jax.jit
      def fn(x):
        return x * x + 1.0

      tpu_topo = topologies.get_attached_topology()
      n = max(1, len(tpu_topo.devices) // 2)
      mesh_shape = (len(tpu_topo.devices) // n, n)

      # AOT compile on the CPU device targeting a compile-only TPU topology.
      aot_topo = topologies.get_topology_desc(
          platform=jax.devices()[0].platform
      )
      aot_mesh = topologies.make_mesh(aot_topo, mesh_shape, ('x', 'y'))
      aot_sharding = jax.sharding.NamedSharding(aot_mesh, P('x', 'y'))
      x_shape = jax.ShapeDtypeStruct(
          shape=(16, 16), dtype=jnp.float32, sharding=aot_sharding
      )
      with jax.default_device(jax.devices('cpu')[0]):
        compiled = fn.lower(x_shape).compile()

      # Verify the executable targets the compile-only TPU devices and was cached.
      self.assertEqual(aot_topo.devices[0].platform, 'tpu')
      self.assertEqual(
          aot_topo.devices[0].client.runtime_type, 'compile_only_runtime'
      )
      self.assertEqual(
          compiled.output_shardings.device_set, set(aot_topo.devices)
      )
      self.assertEqual(events.count('/jax/compilation_cache/cache_misses'), 1)
      self.assertEqual(events.count('/jax/compilation_cache/cache_hits'), 0)

      # Clear the in-memory JIT cache and run on the real attached TPU devices.
      fn.clear_cache()
      tpu_mesh = topologies.make_mesh(tpu_topo, mesh_shape, ('x', 'y'))
      tpu_sharding = jax.sharding.NamedSharding(tpu_mesh, P('x', 'y'))
      x_np = np.arange(256, dtype=np.float32).reshape(16, 16)
      x = jax.device_put(x_np, tpu_sharding)
      result = fn(x)

      # Verify the TPU run hit the persistent cache and executed on the TPUs.
      self.assertEqual(events.count('/jax/compilation_cache/cache_misses'), 1)
      self.assertEqual(events.count('/jax/compilation_cache/cache_hits'), 1)
      self.assertEqual(result.sharding.device_set, set(jax.devices('tpu')))
      self.assertArraysEqual(result, x_np * x_np + 1.0)

  def test_lower_as_text_with_and_without_debug_info(self):
    def my_function(x):
      return jnp.sin(x)

    lowered = jax.jit(my_function).lower(42.)
    stablehlo = lowered.as_text("stablehlo", debug_info=True)
    self.assertRegex(stablehlo, r"sine.* loc")
    stablehlo = lowered.as_text("stablehlo")
    self.assertNotRegex(stablehlo, r"sine.* loc")

    hlo = lowered.as_text("hlo", debug_info=True)
    self.assertRegex(hlo, r'sine.*metadata=.*[stack_frame_id|source_file]=.*')
    hlo = lowered.as_text("hlo")
    self.assertNotRegex(
        hlo, r'sine.*metadata=.*[stack_frame_id|source_file]=.*'
    )

  @parameterized.named_parameters(
      dict(testcase_name=f'hoist_{hoist_constants}',
           hoist_constants=hoist_constants)
      for hoist_constants in (True, False)
  )
  def test_constants_in_lowering_in_aot(self, hoist_constants):
    self.enter_context(
        config.embedded_constants_max_bytes(0 if hoist_constants else -1))
    const_size = 500
    const = jax.random.uniform(jax.random.key(0), (const_size,),
                               dtype=np.float32)

    def my_function(x):
      return jnp.sin(x) + const

    lowered = jax.jit(my_function).lower(np.full_like(const, 42., dtype=const.dtype))
    stablehlo = lowered.as_text("stablehlo")
    if hoist_constants:
      self.assertNotRegex(stablehlo, rf"stablehlo.constant dense.*tensor<{const_size}x")
      self.assertLen(lowered._lowering.const_args, 1)
      self.assertIs(lowered._lowering.const_args[0], const)
    else:
      self.assertRegex(stablehlo, rf"stablehlo.constant dense.*tensor<{const_size}x")
      self.assertLen(lowered._lowering.const_args, 0)

  @parameterized.named_parameters(
      dict(testcase_name=f'hoist_{hoist_constants}',
           hoist_constants=hoist_constants)
      for hoist_constants in (True, False)
  )
  def test_with_constants(self, hoist_constants):
    self.enter_context(
        config.embedded_constants_max_bytes(0 if hoist_constants else -1))
    const = jnp.arange(512.) + 42.  # A distinctive shape and value

    @jax.jit
    def f(x):
      return const[0:8] + x

    inp = jnp.arange(8.)
    compiled = f.lower(inp).compile()
    self.assertLen(compiled.args_info[0], 1)  # Not including const_args
    self.assertEqual(compiled.args_info[0][0]._aval.shape, inp.shape)
    self.assertLen(compiled.in_avals[0], 1)
    self.assertEqual(compiled.in_avals[0][0].shape, inp.shape)
    self.assertLen(compiled.input_shardings[0], 1)
    self.assertLen(compiled.input_formats[0], 1)
    if hoist_constants:
      self.assertLen(compiled._params.const_args, 1)
      self.assertIs(compiled._params.const_args[0], const)
    else:
      self.assertLen(compiled._params.const_args, 0)
    self.assertArraysEqual(compiled(inp), const[0:8] + inp)
    self.assertCacheMisses(lambda: compiled(inp), cpp=0, aot_call=0)

  @parameterized.named_parameters(
      dict(testcase_name=f'hoist_{hoist_constants}',
           hoist_constants=hoist_constants)
      for hoist_constants in (True, False)
  )
  def test_with_small_constants(self, hoist_constants):
    const1 = np.ones((4,), dtype=np.int32)  # Will be embedded
    const2 = jnp.ones((16,), dtype=np.int32)
    self.enter_context(
        config.embedded_constants_max_bytes(const1.nbytes if hoist_constants else -1))
    @jax.jit
    def f():
      return const1 + const2[:const1.shape[0]]

    compiled = f.lower().compile()
    if hoist_constants:
      self.assertLen(compiled._params.const_args, 1)
      self.assertIs(compiled._params.const_args[0], const2)
    else:
      self.assertLen(compiled._params.const_args, 0)

  def test_allowed_constants_max_bytes_tiers(self):
    const1 = np.ones((4,), dtype=np.int32)  # 16 bytes
    const2 = jnp.ones((16,), dtype=np.int32)  # 64 bytes
    const3 = jnp.ones((64,), dtype=np.int32)  # 256 bytes

    @jax.jit
    def f():
      return const1 + const2[:4] + const3[:4]

    with config.allowed_constants_max_bytes(-1), config.embedded_constants_max_bytes(32):
      compiled_unlimited = f.lower().compile()
      self.assertLen(compiled_unlimited._params.const_args, 2)

    # allowed=256 (all allowed), embedded=32 (const1 embedded, const2 & const3 hoisted)
    with config.allowed_constants_max_bytes(256), config.embedded_constants_max_bytes(32):
      compiled = f.lower().compile()
      self.assertLen(compiled._params.const_args, 2)
      self.assertIs(compiled._params.const_args[0], const2)
      self.assertIs(compiled._params.const_args[1], const3)

    # const3 (256 bytes) exceeds allowed limit of 100 bytes -> raises ValueError
    with config.allowed_constants_max_bytes(100), config.embedded_constants_max_bytes(32):
      with self.assertRaisesRegex(ValueError, r"exceeds jax_allowed_constants_max_bytes limit of 100 bytes") as cm:
        f.lower().compile()
      self.assertIn("aot_test.py", str(cm.exception))

    # allowed < embedded:
    @jax.jit
    def g():
      return const1

    with config.allowed_constants_max_bytes(16), config.embedded_constants_max_bytes(300):
      compiled_g = g.lower().compile()
      self.assertLen(compiled_g._params.const_args, 0)

    @jax.jit
    def h():
      return const2

    with config.allowed_constants_max_bytes(50), config.embedded_constants_max_bytes(300):
      with self.assertRaisesRegex(ValueError, r"exceeds jax_allowed_constants_max_bytes limit of 50 bytes"):
        h.lower().compile()

    # Dynamic config change on the same jitted function invalidates cache
    @jax.jit
    def f_jit():
      return const3

    with config.allowed_constants_max_bytes(-1):
      self.assertEqual(f_jit().shape, (64,))
    with config.allowed_constants_max_bytes(100):
      with self.assertRaises(ValueError):
        f_jit()

    # Sub-jaxpr where constant is used inside a cond branch
    @jax.jit
    def f_inside_cond():
      return jax.lax.cond(True, lambda: const3, lambda: jnp.zeros_like(const3))

    with config.allowed_constants_max_bytes(100):
      with self.assertRaisesRegex(ValueError, r"exceeds jax_allowed_constants_max_bytes limit of 100 bytes") as cm:
        f_inside_cond.lower().compile()
      self.assertIn("aot_test.py", str(cm.exception))

    # Sub-jaxpr where earlier sub-jaxpr does not use the constant
    @jax.jit
    def f_sub():
      _ = jax.lax.cond(True, lambda: 1, lambda: 0)
      return const3

    with config.allowed_constants_max_bytes(100):
      with self.assertRaisesRegex(ValueError, r"exceeds jax_allowed_constants_max_bytes limit of 100 bytes") as cm:
        f_sub.lower().compile()
      self.assertIn("aot_test.py", str(cm.exception))

  @parameterized.named_parameters(
      dict(testcase_name=f'hoist_{hoist_constants}',
           hoist_constants=hoist_constants)
      for hoist_constants in (True, False)
  )
  def test_with_constants_and_dce(self, hoist_constants):
    self.enter_context(
        config.embedded_constants_max_bytes(0 if hoist_constants else -1))
    const = jnp.arange(512.) + 42.  # A distinctive shape and value

    @jax.jit
    def f(x, y_dead):  # y is DCEed
      z = const[0:8] + x
      return z

    inp = jnp.arange(8.)
    y_dead = jnp.arange(24.)
    compiled = f.lower(inp, y_dead).compile()
    # `compiled.` fields include dead args, but not the const_args
    self.assertLen(compiled.args_info[0], 2)
    self.assertEqual(compiled.args_info[0][0]._aval.shape, inp.shape)
    self.assertEqual(compiled.args_info[0][1]._aval.shape, y_dead.shape)
    self.assertLen(compiled.in_avals[0], 2)
    self.assertEqual(compiled.in_avals[0][0].shape, inp.shape)
    self.assertEqual(compiled.in_avals[0][1].shape, y_dead.shape)
    self.assertLen(compiled.input_shardings[0], 2)
    self.assertLen(compiled.input_formats[0], 2)
    if hoist_constants:
      self.assertLen(compiled._params.const_args, 1)
      self.assertIs(compiled._params.const_args[0], const)
    else:
      self.assertLen(compiled._params.const_args, 0)
    self.assertArraysEqual(compiled(inp, y_dead), const[0:8] + inp)
    self.assertCacheMisses(lambda: compiled(inp, y_dead), cpp=0, aot_call=0)

  @jtu.parameterized_filterable(
      kwargs=[
          dict(hoist=hoist, use_np=use_np, lower=lower, compile=compile, exec=exec)
            for hoist in (False, True)
            for use_np in (False, True)
            for lower in (False, True)
            for compile in (False, True)
            for exec in (False, True)
  ])
  def test_with_constants_enable_x64(self, *, hoist, use_np, lower, compile, exec):
    # Closed-over constant is 64-bit. Each of lowering, compilation, and
    # execution can be run in 64-bit or 32-bit mode.
    self.enter_context(
        config.embedded_constants_max_bytes(0 if hoist else -1))
    with config.enable_x64(True):
      arange = np.arange if use_np else jnp.arange
      const = arange(512, dtype=np.int64) + 42

      @jax.jit
      def f(x):
        return const, x

    inp = np.arange(16., dtype=np.float32)
    with config.enable_x64(True) if lower else contextlib.nullcontext():
      lowered = f.lower(inp)
    with config.enable_x64(True) if compile else contextlib.nullcontext():
      compiled = lowered.compile()

    def run():
      with config.enable_x64(True) if exec else contextlib.nullcontext():
        return compiled(inp)

    self.assertLen(compiled.args_info[0], 1)  # Not including const_args
    self.assertLen(compiled.in_avals[0], 1)
    self.assertLen(compiled.input_shardings[0], 1)
    self.assertLen(compiled.input_formats[0], 1)
    if hoist:
      self.assertLen(compiled._params.const_args, 1)
      self.assertLen(compiled._executable.in_avals, 2)
      expected_dtype = np.int64
      if not config.enable_x64.value and use_np and not lower:
        expected_dtype = np.int32
      self.assertEqual(compiled._executable.in_avals[0].dtype, expected_dtype)

      if expected_dtype is np.int64:  # Otherwise, we made a copy of the const
        if not use_np:
          self.assertIs(compiled._params.const_args[0], const)
    else:
      self.assertLen(compiled._params.const_args, 0)
      self.assertLen(compiled._executable.in_avals, 1)

    out_const, out_inp = run()
    self.assertArraysEqual(out_const, const)
    self.assertArraysEqual(out_inp, inp)
    # Trigger cache hit
    self.assertCacheMisses(run, cpp=0, aot_call=0)

  def test_with_ref_constants(self):
    x_ref = core.new_ref(0)

    @jax.jit
    def f(x):
      x_ref[...] += x

    f_lowered = f.lower(1)
    with self.assertRaisesRegex(ValueError, 'serialize with a closed-over'):
      serialized, in_tree, out_tree = serialize(f_lowered.compile())

  def test_deserialize_version_1_legacy(self):
    @jax.jit
    def f(x, y):
      return x * 2 + y

    x = np.arange(4, dtype=np.int32)
    y = np.arange(4, dtype=np.int32) * 3
    compiled = f.lower(x, y).compile()
    unloaded_executable = getattr(compiled._executable, '_unloaded_executable', None)
    args_info_flat, in_tree = jax.tree_util.tree_flatten(compiled.args_info)
    out_tree = compiled.out_tree

    # Simulate legacy unversioned 3-tuple format (version 1)
    with io.BytesIO() as file:
      _JaxPjrtPickler(file).dump((unloaded_executable, args_info_flat,
                                  compiled._no_kwargs))
      legacy_serialized = file.getvalue()

    with self.assertRaisesRegex(ValueError, "Unexpected serialized version"):
      deserialize_and_load(legacy_serialized, in_tree, out_tree,
                           execution_devices=jax.devices()[:1])

  @parameterized.named_parameters(
      dict(testcase_name=f'hoist_{hoist_constants}_use_np_{use_np}',
           hoist_constants=hoist_constants, use_np=use_np)
      for hoist_constants in (True, False)
      for use_np in (True, False)
  )
  def test_serialize_with_constants(self, hoist_constants, use_np):
    from jax._src.interpreters import mlir
    arange = np.arange if use_np else jnp.arange
    const = arange(1024, dtype=np.float32) + 42.
    self.enterContext(
      config.embedded_constants_max_bytes(0 if hoist_constants else -1))

    @jax.jit
    def f(x):
      return const[0:512] + x

    inp = arange(512, dtype=np.float32)
    compiled = f.trace(inp).lower(_private_parameters=mlir.LoweringParameters(
        hoist_constants_as_args=hoist_constants)).compile()
    serialized, in_tree, out_tree = serialize(compiled)
    reloaded = deserialize_and_load(
        serialized, in_tree, out_tree, execution_devices=jax.devices()[:1]
    )

    if hoist_constants:
      self.assertLen(reloaded._params.const_args, 1)
    else:
      self.assertLen(reloaded._params.const_args, 0)

    expected = const[0:512] + inp
    out = reloaded(inp)
    self.assertArraysEqual(out, expected)

    # Test repeated invocation (cached execution path)
    self.assertCacheMisses(lambda: reloaded(inp), cpp=0, aot_call=0)

  @parameterized.named_parameters(
      dict(testcase_name=f'hoist_{hoist_constants}',
           hoist_constants=hoist_constants)
      for hoist_constants in (True, False)
  )
  def test_serialize_with_sharded_constants(self, hoist_constants: bool):
    self.enterContext(
      config.embedded_constants_max_bytes(0 if hoist_constants else -1))
    nr_devices = 2
    if len(jax.devices()) < nr_devices:
      self.skipTest(f"Need at least {nr_devices} devices")
    devices = jax.devices()[:nr_devices]
    mesh = jax.sharding.Mesh(devices, ("x",))
    sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("x"))

    const = jax.device_put(jnp.arange(512, dtype=np.float32) + 42., sharding)

    @jax.jit(in_shardings=sharding, out_shardings=sharding)
    def f(x):
      return const + x

    inp_np = np.arange(512, dtype=np.float32)
    inp = jax.device_put(inp_np, sharding)

    compiled = f.lower(inp).compile()
    serialized, in_tree, out_tree = serialize(compiled)
    reloaded = deserialize_and_load(
        serialized, in_tree, out_tree, execution_devices=devices)

    if hoist_constants:
      self.assertLen(reloaded._params.const_args, 1)
    else:
      self.assertLen(reloaded._params.const_args, 0)

    expected = const + inp_np
    out = reloaded(inp)
    self.assertEqual(out.sharding, sharding)
    self.assertArraysEqual(out, expected)

    # Test repeated invocation (cached execution path)
    self.assertCacheMisses(lambda: reloaded(inp), cpp=0, aot_call=0)

  @jtu.run_on_devices('gpu', 'tpu')
  def test_mismatched_backends_raises(self):
    @jax.jit
    def f(x):
      return x * 2

    x = jnp.arange(1)
    f_lowered = f.lower(x)
    serialized, in_tree, out_tree = serialize(f_lowered.compile())
    with self.assertRaisesRegex(
        ValueError,
        'Execution devices belong to a client other than `backend`'):
      deserialize_and_load(serialized, in_tree, out_tree, backend='cpu',
                           execution_devices=jax.devices()[:1])

  @jtu.run_on_devices('gpu')
  def test_deviceless_aot_compile(self):
    target_config = xc.get_topology_for_devices(jax.devices()).target_config
    gpu_platform = jax.devices()[0].platform  # Capture before switching to cpu
    with jtu.global_config_context(jax_platforms="cpu"):
      topology = topologies.get_topology_desc(
        platform=gpu_platform,
        target_config=target_config,
        topology="1x1x1",
      )
      assert topology.devices[0].client.runtime_type == "compile_only_runtime"
      mesh = topologies.make_mesh(topo=topology, mesh_shape=(1,), axis_names=("x",))
      x = jax.ShapeDtypeStruct(
        shape=(2, 2),
        dtype=jnp.float32,
        sharding=jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("x"))
      )
      compiled = jax.jit(lambda x: jnp.sum(x * x)).lower(x).compile()
      serialized_executable, _, _ = serialize(compiled)

    _, in_tree = jax.tree.flatten(((0,), {}))
    _, out_tree = jax.tree.flatten(0)
    compiled = deserialize_and_load(
        serialized_executable,
        in_tree,
        out_tree,
        backend=gpu_platform,
        execution_devices=jax.devices()[:1]
    )
    input = jnp.array([[0., 1.], [2., 3.]], dtype=jnp.float32, device=jax.devices()[0])
    result = compiled(input)
    self.assertEqual(result, 14.)

  @jtu.run_on_devices('gpu')
  def test_cross_compile_with_real_gpu(self):
    """Test that cross-compilation uses the real GPU for autotuning."""
    target_config = xc.get_topology_for_devices(jax.devices()).target_config
    gpu_platform = jax.devices()[0].platform

    # Create a compile-only topology, but DON'T switch to CPU so the real
    # GPU backend remains available for cross-compilation with autotuning.
    topology = topologies.get_topology_desc(
        platform=gpu_platform,
        target_config=target_config,
        topology="1x1x1",
    )
    assert topology.devices[0].client.runtime_type == "compile_only_runtime"
    mesh = topologies.make_mesh(
        topo=topology, mesh_shape=(1,), axis_names=("x",)
    )
    x = jax.ShapeDtypeStruct(
        shape=(2, 2),
        dtype=jnp.float32,
        sharding=jax.sharding.NamedSharding(
            mesh, jax.sharding.PartitionSpec("x")
        ),
    )
    compiled = jax.jit(lambda x: jnp.sum(x * x)).lower(x).compile()
    serialized_executable, _, _ = serialize(compiled)

    _, in_tree = jax.tree.flatten(((0,), {}))
    _, out_tree = jax.tree.flatten(0)
    compiled = deserialize_and_load(
        serialized_executable,
        in_tree,
        out_tree,
        backend=gpu_platform,
        execution_devices=jax.devices()[:1],
    )
    input = jnp.array(
        [[0., 1.], [2., 3.]], dtype=jnp.float32, device=jax.devices()[0]
    )
    result = compiled(input)
    self.assertEqual(result, 14.)

  @jtu.run_on_devices("tpu", "gpu")
  def test_topology_serialize_deserialize_aot_compile_reload(self):
    """Tests getting builtin topology, serializing, deserializing, compiling on it, and reloading executable on local devices."""
    if jtu.TEST_WITH_PERSISTENT_COMPILATION_CACHE.value:
      raise unittest.SkipTest("Compilation caching not yet supported.")

    orig_topo = topologies.TopologyDescription(jax.devices())
    serialized_topo = orig_topo.serialize()
    self.assertIsInstance(serialized_topo, bytes)
    self.assertNotEmpty(serialized_topo)

    restored_topo = topologies.TopologyDescription.deserialize(serialized_topo)
    self.assertLen(restored_topo.devices, len(orig_topo.devices))
    self.assertEqual(
        restored_topo.devices[0].client.runtime_type, "compile_only_runtime"
    )
    self.assertEqual(
        [d.id for d in restored_topo.devices],
        [d.id for d in orig_topo.devices],
    )

    mesh = jax.sharding.Mesh(np.array(restored_topo.devices[:1]), ("x",))
    x = jax.ShapeDtypeStruct(
        shape=(2, 2),
        dtype=jnp.float32,
        sharding=jax.sharding.NamedSharding(
            mesh, jax.sharding.PartitionSpec("x")
        ),
    )
    compiled = jax.jit(lambda x: jnp.sum(x * x)).lower(x).compile()
    serialized_exec, in_tree, out_tree = serialize(compiled)

    reloaded = deserialize_and_load(
        serialized_exec,
        in_tree,
        out_tree,
        backend=jax.devices()[0].platform,
        execution_devices=jax.devices()[:1],
    )

    inp = jnp.array(
        [[0.0, 1.0], [2.0, 3.0]], dtype=jnp.float32, device=jax.devices()[0]
    )
    result = reloaded(inp)
    self.assertEqual(result, 14.0)

  def test_serialized_topology_invalid_bytes_raises_error(self):
    """Tests that passing invalid serialized protobuf bytes raises ValueError."""
    with self.assertRaisesRegex(
        ValueError,
        "Failed to parse PjRtTopologyDescriptionProto from serialized bytes",
    ):
      topologies.TopologyDescription.deserialize(b"invalid_proto_bytes")

  def test_get_executable_version(self):
    """Tests LoadedExecutable.get_executable_version() returns non-empty version bytes."""
    x = jnp.ones((2, 2), dtype=jnp.float32)
    compiled = jax.jit(lambda x: x + 1).lower(x).compile()
    py_exec = compiled.runtime_executable()
    version_bytes = py_exec.get_executable_version()
    self.assertIsInstance(version_bytes, bytes)
    self.assertNotEmpty(version_bytes)

  @jtu.run_on_devices('tpu')
  def test_tpu_aot_memory_analysis_temp_size(self):
    # Regression test for https://github.com/jax-ml/jax/issues/41166
    topo = topologies.get_topology_desc(
        platform='tpu',
        topology_name='v6e:2x2',
        chips_per_host_bounds=(2, 2, 1),
        num_slices=1,
    )
    sharding = jax.sharding.NamedSharding(
        jax.sharding.Mesh(topo.devices, ('x',)), P('x')
    )
    compiled = (
        jax.jit(lambda a: jnp.tanh(a @ a.T).sum(), in_shardings=sharding)
        .lower(jax.ShapeDtypeStruct((128, 128), jnp.float32, sharding=sharding))
        .compile()
    )
    stats = compiled.memory_analysis()
    self.assertIsNotNone(stats)
    self.assertGreater(stats.temp_size_in_bytes, 0)
    self.assertLessEqual(stats.temp_size_in_bytes, stats.total_allocation_bytes)
    self.assertEqual(stats.temp_size_in_bytes % (16 * 1024), 0)

  def test_lojax_finalize_dce(self):
    @jax.jit
    def f(x, y):
      _ = jnp.cos(x)
      return jnp.sin(x)

    x = jnp.arange(4, dtype=jnp.float32)
    lo = f.trace(x, x).lojax
    self.assertLen(lo.jaxpr.invars, 2)
    self.assertLen(lo.jaxpr.eqns, 2)

    fin = lo.finalize()
    self.assertLen(fin.jaxpr.invars, 1)
    self.assertLen(fin.jaxpr.eqns, 1)
    self.assertEqual(fin.jaxpr.eqns[0].primitive.name, 'sin')

  def test_lojax_finalize_discharge_refs(self):
    @jax.jit
    def f(r):
      r[...] = r[...] + 1.0

    r = jax.new_ref(jnp.array(2.0, dtype=jnp.float32))
    lo = f.trace(r).lojax
    self.assertIsInstance(lo.jaxpr.in_avals[0], AbstractRef)
    self.assertNotEmpty(lo.jaxpr.effects)

    fin = lo.finalize()
    self.assertIsInstance(fin.jaxpr.in_avals[0], core.ShapedArray)
    self.assertEmpty(fin.jaxpr.effects)
    self.assertLen(fin.jaxpr.outvars, 1)


class StageCacheKeyTest(jtu.JaxTestCase):
  """Tests for Stage.cache_key on Traced, Lowered, and Compiled."""

  def test_base_stage_not_implemented(self):
    stage = Stage()
    with self.assertRaises(NotImplementedError):
      _ = stage.cache_key
    with self.assertRaises(NotImplementedError):
      _ = stage.version()

    # Immutable property: no setter
    with self.assertRaises(AttributeError):
      stage.cache_key = ("custom_key",)

  def test_traced_cache_key(self):
    f = jax.jit(lambda x: x + x)
    x1 = jnp.ones(4, dtype=jnp.float32)
    traced1 = f.trace(x1)

    # 1. Type
    self.assertIsInstance(traced1.cache_key, tuple)

    # 2. Key contains (jit_info, signature, in_avals, ctx_mesh)
    self.assertEqual(len(traced1.cache_key), 4)
    self.assertIsInstance(traced1.version(), tuple)
    self.assertEqual(traced1.cache_key[0], f._jit_info)
    self.assertEqual(traced1.cache_key[2], tuple(traced1.jaxpr.in_avals[traced1._num_consts:]))
    self.assertEqual(traced1.cache_key[3], traced1._params.get("ctx_mesh"))

    # 3. Stability on identical trace
    traced2 = f.trace(x1)
    self.assertEqual(traced1.cache_key, traced2.cache_key)

    # 4. Sensitivity to shape and dtype
    x_diff_shape = jnp.ones(8, dtype=jnp.float32)
    traced_diff_shape = f.trace(x_diff_shape)
    self.assertNotEqual(traced1.cache_key, traced_diff_shape.cache_key)

    x_diff_dtype = jnp.ones(4, dtype=jnp.int32)
    traced_diff_dtype = f.trace(x_diff_dtype)
    self.assertNotEqual(traced1.cache_key, traced_diff_dtype.cache_key)

    # 5. Read-only immutable
    with self.assertRaises(AttributeError):
      traced1.cache_key = ("user_override",)

  def test_lowered_cache_key(self):
    f = jax.jit(lambda x: x + x)
    x1 = jnp.ones(4, dtype=jnp.float32)
    lowered1 = f.lower(x1)

    # 1. Type
    self.assertIsInstance(lowered1.cache_key, tuple)

    # 2. Matches _cached_lowering_to_hlo arguments length (19)
    self.assertIsInstance(lowered1.version(), tuple)
    self.assertEqual(len(lowered1.cache_key), 19)

    # 3. Stability on identical lower
    lowered2 = f.lower(x1)
    self.assertEqual(lowered1.cache_key, lowered2.cache_key)

    # 4. Sensitivity to function operation
    f_diff_op = jax.jit(lambda x: x * x)
    lowered_diff_op = f_diff_op.lower(x1)
    self.assertNotEqual(lowered1.cache_key, lowered_diff_op.cache_key)

    # 5. Sensitivity to input shape/dtype
    lowered_diff_shape = f.lower(jnp.ones(8, dtype=jnp.float32))
    self.assertNotEqual(lowered1.cache_key, lowered_diff_shape.cache_key)

    # 6. Read-only immutable
    with self.assertRaises(AttributeError):
      lowered1.cache_key = ("lowered_override",)

  def test_compiled_cache_key(self):
    f = jax.jit(lambda x: x + x)
    x1 = jnp.ones(4, dtype=jnp.float32)
    compiled1 = f.lower(x1).compile()

    # 1. Type
    self.assertIsInstance(compiled1.cache_key, tuple)

    # 2. Matches _cached_compilation arguments length (10)
    self.assertIsInstance(compiled1.version(), tuple)
    self.assertEqual(len(compiled1.cache_key), 10)
    self.assertIsInstance(compiled1.cache_key[0], str)
    self.assertNotEmpty(compiled1.cache_key[0])

    # 3. Stability on identical compile
    compiled2 = f.lower(x1).compile()
    self.assertEqual(compiled1.cache_key, compiled2.cache_key)

    # 4. Sensitivity to function operation
    compiled_diff_op = jax.jit(lambda x: x * x).lower(x1).compile()
    self.assertNotEqual(compiled1.cache_key, compiled_diff_op.cache_key)
    self.assertNotEqual(compiled1.cache_key[0], compiled_diff_op.cache_key[0])

    # 5. Read-only immutable
    with self.assertRaises(AttributeError):
      compiled1.cache_key = ("compiled_override",)

  def test_named_sharding_cache_key(self):
    devices = np.array(jax.devices()[:1])
    mesh = jax.sharding.Mesh(devices, ('x',))
    sharding = jax.sharding.NamedSharding(mesh, P('x'))

    @functools.partial(jax.jit, in_shardings=sharding, out_shardings=sharding)
    def f(x):
      return x * 2

    x = jnp.ones((4, 4), dtype=jnp.float32)
    traced = f.trace(x)
    self.assertIsInstance(traced.cache_key, tuple)
    self.assertIsNotNone(traced.cache_key[3])

    lowered = f.lower(x)
    self.assertIsInstance(lowered.cache_key, tuple)
    self.assertIsNotNone(lowered.cache_key[6])
    self.assertIsNotNone(lowered.cache_key[7])

    compiled = lowered.compile()
    self.assertIsInstance(compiled.cache_key, tuple)
    self.assertIsInstance(compiled.cache_key[0], str)
    self.assertNotEmpty(compiled.cache_key[0])


if __name__ == '__main__':
  absltest.main(testLoader=jtu.JaxTestLoader())
