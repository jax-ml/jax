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

from __future__ import annotations

from collections import Counter
import glob
import json
import logging
import math
import os
import platform
import re
import tempfile
import unittest
from unittest import mock
from unittest import SkipTest

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import jit
from jax import lax
from jax import numpy as jnp
from jax import pmap
from jax._src import cache_key
from jax._src import compilation_cache as cc
from jax._src import compiler
from jax._src import config
from jax._src import distributed
from jax._src import monitoring
from jax._src import path as pathlib
from jax._src import test_util as jtu
from jax._src import test_warning_util
from jax._src import xla_bridge
from jax._src.compilation_cache_interface import CacheInterface
from jax._src.lib import jaxlib_extension_version
from jax._src.lib import xla_client as xc
from jax.interpreters import pxla
from jax.sharding import PartitionSpec as P
import numpy as np


config.parse_flags_with_absl()

FAKE_COMPILE_TIME = 10
_counts = Counter()  # Map event name to count


def increment_event_count(event):
  _counts[event] += 1


def msg_exists_in_logs(msg: str, records: list[logging.LogRecord],
                       level: int | None = None) -> bool:
  return any(msg in record.getMessage() for record in records
             if level is None or level == record.levelno)


# The autotune cache directory XLA will use: the new field if set, otherwise
# the deprecated xla_gpu_* field.
def _autotune_cache_dir(debug_options) -> str:
  if jaxlib_extension_version >= 541 and debug_options.xla_autotune_cache_dir:
    return debug_options.xla_autotune_cache_dir
  return debug_options.xla_gpu_per_fusion_autotune_cache_dir


# The autotune cache mode XLA will use: the new field if set, otherwise the
# deprecated xla_gpu_* field.
def _autotune_cache_mode(debug_options):
  if (
      jaxlib_extension_version >= 541
      and debug_options.xla_autotune_cache_mode
      != xc.AutotuneCacheMode.UNSPECIFIED
  ):
    return debug_options.xla_autotune_cache_mode
  return debug_options.xla_gpu_experimental_autotune_cache_mode


# Returns a tuple of (cleaned HLO string, list of backend configs).
# Unfortunately, the order of the fields can be different, so we need to match them separately.
def extract_and_normalize_backend_configs(hlo: str) -> tuple[str, list]:
  configs = []

  def replace_config(match):
    config_str = match.group(1)
    try:
      config = json.loads(config_str)
      configs.append(config)
    except json.JSONDecodeError:
      configs.append(config_str)
    return f", backend_config=<placeholder_{len(configs)-1}>"

  clean_hlo = re.sub(
      r", backend_config=(\{.*\}|'[^']*'|\"[^\"]*\")$",
      replace_config,
      hlo,
      flags=re.MULTILINE,
  )
  return clean_hlo, configs


class InMemoryCache(CacheInterface):
    """An in-memory cache for testing purposes."""

    # not used, but required by `CacheInterface`
    _path = pathlib.Path()

    def __init__(self):
        self._cache: dict[str, bytes] = {}

    def get(self, key: str) -> bytes | None:
        return self._cache.get(key)

    def put(self, key: str, value: bytes) -> None:
        self._cache[key] = value

    def clear(self) -> None:
        self._cache.clear()

    def __len__(self) -> int:
        return len(self._cache)


def count_cache_items() -> int:
  return 0 if cc._cache is None else len(cc._cache)


def clear_cache() -> None:
  if cc._cache is not None:
    cc._cache.clear()


@jtu.thread_unsafe_test_class()  # mocking isn't thread-safe
class CompilationCacheTestCase(jtu.JaxTestCase):

  def setUp(self):
    super().setUp()
    cc.reset_cache()
    cc._cache = InMemoryCache()
    monitoring.register_event_listener(increment_event_count)
    self.addCleanup(monitoring.unregister_event_listener, increment_event_count)

  def tearDown(self):
    cc.reset_cache()
    super().tearDown()


@jtu.with_config(
    jax_enable_compilation_cache=True,
    jax_raise_persistent_cache_errors=True,
    jax_persistent_cache_min_compile_time_secs=0,
    jax_persistent_cache_min_entry_size_bytes=0,
)
class CompilationCacheTest(CompilationCacheTestCase):
  def setUp(self):
    # Skip before calling the base setUp, which replaces the compilation cache
    # object. If setUp raises, tearDown does not run, so the cache would never
    # be reset.
    supported_platforms = ["tpu", "gpu", "cpu"]

    if not jtu.test_device_matches(supported_platforms):
      raise SkipTest(
          "serialize executable only works on " + ",".join(supported_platforms)
      )
    super().setUp()

  def test_cache_distinguishes_jaxlib_builds(self):
    with tempfile.TemporaryDirectory() as temp_dir:
      def mul_add(x):
        return x * 2 + 1

      def run(build_contents):
        build = pathlib.Path(temp_dir) / "native-build"
        build.write_bytes(build_contents)
        # Each invocation represents a fresh process/home for the native build,
        # while retaining the persistent cache entries from earlier invocations.
        cache_key._jaxlib_build_digest.cache_clear()
        try:
          with mock.patch.object(cache_key, "_jaxlib_build_path",
                                 return_value=str(build)):
            jax.clear_caches()
            self.assertEqual(
                int(jax.jit(mul_add)(np.int32(3)).block_until_ready()), 7
            )
        finally:
          cache_key._jaxlib_build_digest.cache_clear()

      run(b"build A")
      self.assertEqual(count_cache_items(), 1)
      run(b"build A")
      self.assertEqual(count_cache_items(), 1)
      run(b"build B")
      self.assertEqual(count_cache_items(), 2)
      run(b"build B")
      self.assertEqual(count_cache_items(), 2)

  def test_disabled_cache_does_not_read_jaxlib_build(self):
    with (config.enable_compilation_cache(False),
          mock.patch.object(cache_key, "_jaxlib_build_digest") as digest):
      self.assertEqual(int(jax.jit(lambda x: x + 1)(np.int32(2))), 3)
    digest.assert_not_called()
    self.assertEqual(count_cache_items(), 0)

  def test_unconfigured_cache_does_not_read_jaxlib_build(self):
    with (config.compilation_cache_dir(None),
          mock.patch.object(cc, "_cache", None),
          mock.patch.object(cache_key, "_jaxlib_build_digest") as digest):
      self.assertEqual(int(jax.jit(lambda x: x + 1)(np.int32(2))), 3)
    digest.assert_not_called()

  def test_multi_process_key_does_not_read_jaxlib_build(self):
    computation = jax.jit(lambda x: x + 1).lower(1).compiler_ir()
    backend = xla_bridge.get_backend()
    devices = mock.MagicMock(spec=xc.DeviceList)
    devices.process_indices = {0, 1}
    devices.__iter__.return_value = [jax.local_devices()[0]]
    options = compiler.get_compile_options(num_replicas=1, num_partitions=1)
    with mock.patch.object(cache_key, "_jaxlib_build_digest") as digest:
      digest.return_value = b"build A"
      key_a = compiler._get_cache_key(options, backend, computation, devices)
      digest.side_effect = OSError("could not read build")
      key_b = compiler._get_cache_key(options, backend, computation, devices)
    digest.assert_not_called()
    self.assertIsNotNone(key_a)
    self.assertEqual(key_a, key_b)

  def test_missing_jaxlib_build_skips_persistent_cache(self):
    cache_key._jaxlib_build_digest.cache_clear()
    self.addCleanup(cache_key._jaxlib_build_digest.cache_clear)
    with tempfile.TemporaryDirectory() as temp_dir:
      missing = pathlib.Path(temp_dir) / "missing-native-build"
      with mock.patch.object(cache_key, "_jaxlib_build_path",
                             return_value=str(missing)):
        self.assertEqual(int(jax.jit(lambda x: x + 1)(np.int32(2))), 3)
    self.assertEqual(count_cache_items(), 0)

  def test_get_no_executable(self):
    computation = jax.jit(lambda x, y: x + y).lower(1, 1).compiler_ir()
    devices = xc.DeviceList((jax.local_devices()[0],))
    compile_options = compiler.get_compile_options(
        num_replicas=1, num_partitions=1
    )
    backend = xla_bridge.get_backend()
    key = cc.get_cache_key(computation, devices, compile_options, backend)
    executable, compile_time = cc.get_executable_and_time(
        key, compile_options, backend, devices)
    self.assertIsNone(executable)
    self.assertIsNone(compile_time)

  def test_create_compile_options_device_list_and_ndarray(self):
    def add(x, y):
      return x + y

    computation = jax.jit(add).lower(1, 1).compiler_ir()
    local_devs = tuple(jax.local_devices())
    da = xc.DeviceList(local_devs)
    np_devs = np.array(local_devs, dtype=object)
    backend = xla_bridge.get_backend()
    opts_from_dl = pxla.create_compile_options(
        computation, False, [False, False], [False], backend, da, {}
    )
    opts_from_np = pxla.create_compile_options(
        computation, False, [False, False], [False], backend, np_devs, {}
    )
    self.assertEqual(
        opts_from_dl.SerializeAsString(), opts_from_np.SerializeAsString()
    )

  def test_diff_executables(self):
    computation1 = str(jax.jit(lambda x, y: x + y).lower(1, 1).compiler_ir())
    computation2 = str(jax.jit(lambda x, y: x * y).lower(2, 2).compiler_ir())
    compile_options = compiler.get_compile_options(
        num_replicas=1, num_partitions=1
    )
    backend = xla_bridge.get_backend()
    executable_devices = xc.DeviceList(tuple(backend.local_devices()))
    executable1 = backend.compile_and_load(
        computation1, executable_devices, compile_options)
    executable2 = backend.compile_and_load(
        computation2, executable_devices, compile_options)
    cc.put_executable_and_time(
        "key1", "computation1", executable1, backend, FAKE_COMPILE_TIME)
    cc.put_executable_and_time(
        "key2", "computation2", executable2, backend, FAKE_COMPILE_TIME)
    self.assertNotEqual(
        cc.get_executable_and_time(
            "key1", compile_options, backend, executable_devices)[0],
        cc.get_executable_and_time(
            "key2", compile_options, backend, executable_devices)[0]
    )

  def test_put_executable(self):
    computation = (
        jax.jit(lambda x, y: x + y)
        .lower(np.int32(1), np.int32(1))
        .compiler_ir()
    )
    devices = xc.DeviceList((jax.local_devices()[0],))
    compile_options = compiler.get_compile_options(
        num_replicas=1, num_partitions=1
    )
    backend = xla_bridge.get_backend()
    executable = backend.compile_and_load(
        str(computation), devices, compile_options)
    key = cc.get_cache_key(computation, devices, compile_options, backend)
    cc.put_executable_and_time(
        key, "alambda", executable, backend, FAKE_COMPILE_TIME)
    executable_retrieved, compile_time_retrieved = cc.get_executable_and_time(
        key, compile_options, backend, devices)
    inputs_to_executable = (
        jnp.array(1, dtype=np.int32),
        jnp.array(2, dtype=np.int32),
    )
    expected = executable.execute(inputs_to_executable)
    actual = executable_retrieved.execute(inputs_to_executable)
    self.assertEqual(expected, actual)
    self.assertEqual(FAKE_COMPILE_TIME, compile_time_retrieved)

  def test_pmap(self):
    f = pmap(lambda x: x - lax.psum(x, "i"), axis_name="i")
    x = np.arange(jax.device_count(), dtype=np.int32)
    f(x)
    self.assertEqual(count_cache_items(), 1)
    x = np.arange(jax.device_count(), dtype=np.float32)
    f(x)
    self.assertEqual(count_cache_items(), 2)
    # TODO: create a test for calling pmap with the same input more than once

  @parameterized.named_parameters(
      dict(testcase_name=f'hoist_{hoist}',
           hoist=hoist)
      for hoist in (True, False)
  )
  def test_pmap_with_consts(self, hoist):
    self.enter_context(
        config.embedded_constants_max_bytes(0 if hoist else -1))
    const = jnp.array([42, 43], dtype=np.int32)
    clear_cache()
    f = pmap(lambda x: x - lax.psum(x, "i") + const[0], axis_name="i")
    x = np.arange(jax.device_count(), dtype=np.int32)
    self.assertAllClose(f(x), x - np.sum(x, dtype=np.int32) + np.int32(42))
    self.assertEqual(count_cache_items(), 1)

    const1 = jnp.array([142, 143], dtype=np.int32)  # another const
    f1 = pmap(lambda x: x - lax.psum(x, "i") + const1[0], axis_name="i")
    expected_compilations = 0 if hoist else 1
    self.assertCacheMisses(lambda: f1(x),
                           lowering=1,
                           compilation_after_persistent_cache_miss=expected_compilations)
    self.assertAllClose(f1(x), x - np.sum(x, dtype=np.int32) + np.int32(142))
    self.assertEqual(count_cache_items(), 1 + expected_compilations)

  def test_jit(self):
    f = jit(lambda x: x * x)
    self.assertCacheMisses(lambda: f(1), lowering=1,
                           compilation_after_persistent_cache_miss=1)
    self.assertEqual(count_cache_items(), 1)
    f1 = jit(lambda x: x * x)
    self.assertCacheMisses(lambda: f1(2), lowering=1,
                           compilation_after_persistent_cache_miss=0)
    f(1.0)
    self.assertEqual(count_cache_items(), 2)

  def test_jit_sharded(self):
    mesh = jtu.create_mesh((2,), 'x')
    with jax.set_mesh(mesh):
      @jax.jit(in_shardings=(P("x"), P("x")), out_shardings=None)
      def f(x, y):
        return x + y

      shape = (8, 8)
      x = np.arange(math.prod(shape), dtype=np.int64).reshape(shape)
      f(x, x + 1)
      self.assertEqual(count_cache_items(), 1)
      x = np.arange(math.prod(shape), dtype=np.float32).reshape(shape)
      f(x, x + 1)
      self.assertEqual(count_cache_items(), 2)

  @parameterized.named_parameters(
      dict(testcase_name=f'hoist_{hoist}',
           hoist=hoist)
      for hoist in (True, False)
  )
  def test_jit_with_constants(self, hoist):
    self.enter_context(
        config.embedded_constants_max_bytes(0 if hoist else -1))
    const = jnp.array([42, 43])  #  A distinctive shape
    clear_cache()
    f = jit(lambda x: x * const[0])
    self.assertAllClose(f(2), 2 * 42)
    self.assertEqual(count_cache_items(), 1)

    const1 = jnp.array([142, 143])  # The closed over const can be different
    f1 = jit(lambda x: x * const1[0])
    expected_compilations = 0 if hoist else 1
    self.assertCacheMisses(
        lambda: f1(3), lowering=1,
        compilation_after_persistent_cache_miss=expected_compilations)
    self.assertAllClose(f1(3), 3 * 142)
    self.assertEqual(count_cache_items(), 1 + expected_compilations)

  def test_jit_with_host_callback(self):
    calls = []

    def record(x):
      calls.append(int(x))
      return x

    f = jit(lambda x: jax.experimental.io_callback(record, x, x))
    self.assertCacheMisses(
    # block_until_ready to make sure callback fires before we check `calls` below
      lambda: jax.block_until_ready(f(7)),
      lowering=1, compilation_after_persistent_cache_miss=1)
    self.assertEqual(count_cache_items(), 1)
    self.assertEqual(calls, [7])

    # Cache hit with same callback
    f1 = jit(lambda x: jax.experimental.io_callback(record, x, x))
    self.assertCacheMisses(
      lambda: jax.block_until_ready(f1(3)),
      lowering=1, compilation_after_persistent_cache_miss=0)
    self.assertEqual(count_cache_items(), 1)
    self.assertEqual(calls, [7, 3])

    # Cache hit with different callback, same signature
    def record2(x):
      calls.append(int(x) + 1)
      return x

    f2 = jit(lambda x: jax.experimental.io_callback(record2, x, x))
    self.assertCacheMisses(
      lambda: jax.block_until_ready(f2(4)),
      lowering=1, compilation_after_persistent_cache_miss=0)
    self.assertEqual(count_cache_items(), 1)
    self.assertEqual(calls, [7, 3, 5])

    # Cache miss with new signature
    def record3(x):
      calls.append(int(x))
      return x, x

    f3 = jit(lambda x: jax.experimental.io_callback(record3, (x, x), x))
    self.assertCacheMisses(
      lambda: jax.block_until_ready(f3(8)),
      lowering=1, compilation_after_persistent_cache_miss=1)
    self.assertEqual(count_cache_items(), 2)
    self.assertEqual(calls, [7, 3, 5, 8])

  def test_set_cache_dir_after_backends_init(self):
    # This a regression test for #25768
    with config.compilation_cache_dir(None):
      cc.reset_cache()
      backend = xla_bridge.get_backend()

      a = jnp.zeros((2,3))
      self.assertFalse(cc.is_persistent_cache_enabled())
      cache = cc._get_cache(backend)
      self.assertIsNone(cache)  # Not able to create cache

      with tempfile.TemporaryDirectory() as tmp_cache_dir:
        with config.compilation_cache_dir(tmp_cache_dir):
          f = jit(lambda x: x + 1)
          f(a)  # Compile and cache
          self.assertTrue(cc.is_persistent_cache_enabled())
          cache = cc._get_cache(backend)
          self.assertIsNotNone(cache)  # Cache is created

  def test_enable_compilation_cache(self):
    with tempfile.TemporaryDirectory() as tmp_cache_dir:
      with (
        config.enable_compilation_cache(False),
        config.compilation_cache_dir(tmp_cache_dir)
      ):
        cc.reset_cache() # reset cache before testing
        backend = xla_bridge.get_backend()
        f = jit(lambda x: x + 1)
        f(1)  # Compile and cache
        cache = cc._get_cache(backend)
        self.assertIsNone(cache) # Cache should not exist

        with config.enable_compilation_cache(True):
          cc.reset_cache()
          backend = xla_bridge.get_backend()
          g = jit(lambda x: x * 3)
          g(2)
          cache = cc._get_cache(backend)
          self.assertIsNotNone(cache) # Cache should be initialized

  def test_xla_autofdo_profile_version(self):
    original_profile_version = config.jax_xla_profile_version.value
    with config.jax_xla_profile_version(original_profile_version + 1):
      f = jit(lambda x: x * x)
      f(1)
      self.assertEqual(count_cache_items(), 1)
      # Clear the cache directory, then update the profile version and execute
      # again. The in-memory caches should be invalidated and a new persistent
      # cache entry created.
      clear_cache()
      with config.jax_xla_profile_version(original_profile_version + 2):
        f(1)
        self.assertEqual(count_cache_items(), 1)

  def test_cache_write_warning(self):
    f = jit(lambda x: x * x)

    backend = xla_bridge.get_backend()
    with (
      config.raise_persistent_cache_errors(False),
      mock.patch.object(cc._get_cache(backend).__class__, "put") as mock_put,
      test_warning_util.record_warnings() as w,
    ):
      mock_put.side_effect = RuntimeError("test error")
      self.assertEqual(f(2).item(), 4)
    if len(w) != 1:
      print("Warnings:", [str(w_) for w_ in w], flush=True)
    self.assertLen(w, 1)
    self.assertIn(
        (
            "Error writing persistent compilation cache entry "
            "for 'jit__lambda': RuntimeError: test error"
        ),
        str(w[0].message),
    )

  def test_cache_read_warning(self):
    f = jit(lambda x: x * x)

    backend = xla_bridge.get_backend()
    with (
      config.raise_persistent_cache_errors(False),
      mock.patch.object(cc._get_cache(backend).__class__, "get") as mock_get,
      test_warning_util.record_warnings() as w,
    ):
      mock_get.side_effect = RuntimeError("test error")
      # Calling assertEqual with the jitted f will generate two JIT
      # executables: Equal and the lambda function itself.
      self.assertEqual(f(2).item(), 4)
    if len(w) != 1:
      print("Warnings:", [str(w_) for w_ in w], flush=True)
    self.assertLen(w, 1)
    self.assertIn(
        (
            "Error reading persistent compilation cache entry "
            "for 'jit__lambda': RuntimeError: test error"
        ),
        str(w[0].message),
    )

  def test_min_entry_size(self):
    with (
      config.persistent_cache_min_compile_time_secs(0),
      config.persistent_cache_min_entry_size_bytes(1048576),  # 1MiB
    ):
      jit(lambda x: x + 1)(1)
      self.assertEqual(count_cache_items(), 0)

  def test_min_compile_time(self):
    with (
      config.persistent_cache_min_compile_time_secs(2),
      config.persistent_cache_min_entry_size_bytes(0),
    ):
      # Mock time to progress in small intervals so compilation time is small.
      with mock.patch("time.monotonic", side_effect=np.arange(0, 10, 0.1)):
        jit(lambda x: x + 1)(1)
        self.assertEqual(count_cache_items(), 0)

      # Mock time to progress in large intervals so compilation time is large.
      with mock.patch("time.monotonic", side_effect=np.arange(0, 100, 10)):
        jit(lambda x: x + 2)(1)
        self.assertEqual(count_cache_items(), 1)

  # This is perhaps related to mocking time.monotonic?
  @unittest.skipIf(platform.system() == "Windows", "Test fails on Windows")
  def test_cache_saving_metric(self):
    with (
      config.persistent_cache_min_compile_time_secs(2),
      config.persistent_cache_min_entry_size_bytes(0),
    ):
      durations = Counter()  # Map metric name to time duration.
      def append_metric_duration(metric, duration, **kwargs):
        del kwargs
        durations[metric] += duration

      with jtu.register_event_duration_listener(append_metric_duration):

        # Mock time to create a short compilation time, no cache saved, no cache
        # hit, no metric recorded.
        with mock.patch("time.monotonic", side_effect=np.arange(0, 1, 0.1)):
          jit(lambda x: x + 1)(1)

        jit(lambda x: x + 1)(1)
        self.assertNotIn(
            "/jax/compilation_cache/cache_retrieval_time_sec", durations)
        self.assertNotIn(
            "/jax/compilation_cache/compile_time_saved_sec", durations)

        # Mock time to create a long compilation time, metrics incremented with
        # a cache hit.
        with mock.patch("time.monotonic", side_effect=np.arange(0, 100, 10)):
          jit(lambda x: x + 2)(1)

        jit(lambda x: x + 2)(1)
        self.assertGreater(
            durations["/jax/compilation_cache/cache_retrieval_time_sec"], 0)
        self.assertGreater(
            durations["/jax/compilation_cache/compile_time_saved_sec"], 0)

  def test_task_using_cache_metric(self):
    count_before_first_use = _counts[
        "/jax/compilation_cache/tasks_using_cache"]
    jit(lambda x: x + 1)(1)
    count_after_first_use = _counts[
        "/jax/compilation_cache/tasks_using_cache"]
    self.assertEqual(count_after_first_use, count_before_first_use + 1)

    # Verify that the count is incremented only once per task.
    jit(lambda x: x + 3)(3)
    count_after_second_use = _counts[
        "/jax/compilation_cache/tasks_using_cache"]
    self.assertEqual(count_after_second_use, count_after_first_use)

  def test_compile_requests_use_cache_metric(self):
    previous_counts = Counter(_counts)
    jit(lambda x: x + 1)(1)
    jit(lambda x: x + 2)(1)
    jit(lambda x: x + 1)(1)

    self.assertEqual(
        _counts["/jax/compilation_cache/compile_requests_use_cache"]
        - previous_counts["/jax/compilation_cache/compile_requests_use_cache"],
        3)

  @parameterized.parameters(0, 1048576)  # 0 byte, 1 MiB
  def test_cache_misses_metric(self, min_entry_size):
    previous_counts = Counter(_counts)
    with (
      config.persistent_cache_min_compile_time_secs(2),
      config.persistent_cache_min_entry_size_bytes(min_entry_size),
    ):
      # Mock time to create a long compilation time and make cache misses.
      with mock.patch("time.monotonic", side_effect=np.arange(0, 100, 10)):
        jit(lambda x: x + 1)(1)
        jit(lambda x: x + 2)(1)

    if min_entry_size <= 0:
      self.assertEqual(
          _counts["/jax/compilation_cache/cache_misses"]
          - previous_counts["/jax/compilation_cache/cache_misses"],
          2)
    else:
      self.assertEqual(
          _counts["/jax/compilation_cache/cache_misses"]
          - previous_counts["/jax/compilation_cache/cache_misses"],
          0)

  def test_cache_hits_metric(self):
    previous_counts = Counter(_counts)
    with (
      config.persistent_cache_min_compile_time_secs(2),
      config.persistent_cache_min_entry_size_bytes(0),
    ):
      # Mock time to create a long compilation time, cache saved.
      with mock.patch("time.monotonic", side_effect=np.arange(0, 100, 10)):
        jit(lambda x: x + 1)(1)
      jit(lambda x: x + 1)(1)

    self.assertEqual(
        _counts["/jax/compilation_cache/cache_hits"]
        - previous_counts["/jax/compilation_cache/cache_hits"],
        1)

  def test_persistent_cache_hit_logging(self):
    jit(lambda x: x + 1)(1)
    msg = "Persistent compilation cache hit"

    # cache hits with `log_compiles` on should be in WARNING when enabled
    with config.log_compiles(True):
      with self.assertLogs(level="WARNING") as log:
        jit(lambda x: x + 1)(1)
      self.assertTrue(msg_exists_in_logs(msg, log.records, logging.WARNING))

  def test_persistent_cache_hit_no_logging(self):
    jit(lambda x: x + 1)(1)
    msg = "Persistent compilation cache hit"

    # cache hits with `log_compiles` off should NOT be in WARNING
    with config.log_compiles(False):
      with self.assertLogs(level="DEBUG") as log:
        jit(lambda x: x + 1)(1)
      self.assertFalse(msg_exists_in_logs(msg, log.records, logging.WARNING))

  def test_persistent_cache_miss_logging_with_explain(self):
    with tempfile.TemporaryDirectory() as tmp_dir:
      with (
          config.explain_cache_misses(True),
          config.compilation_cache_dir(tmp_dir),
      ):
        # omitting writing to cache because compilation is too fast
        with config.persistent_cache_min_compile_time_secs(1e5):
          with self.assertLogs(level="DEBUG") as log:
            jit(lambda x: x + 1)(1)
          msg1 = "Not writing persistent cache entry"
          msg2 = "because it took <"
          self.assertTrue(
              msg_exists_in_logs(msg1, log.records, logging.WARNING)
          )
          self.assertTrue(
              msg_exists_in_logs(msg2, log.records, logging.WARNING)
          )

        # omitting writing to cache because binary is too small
        with config.persistent_cache_min_entry_size_bytes(int(1e9)):
          with self.assertLogs(level="DEBUG") as log:
            jit(lambda x: x + 2)(1)
        msg1 = "Not writing persistent cache entry"
        msg2 = "is less than threshold"
        self.assertTrue(msg_exists_in_logs(msg1, log.records, logging.WARNING))
        self.assertTrue(msg_exists_in_logs(msg2, log.records, logging.WARNING))

        # successful cache write
        with config.persistent_cache_min_entry_size_bytes(1):
          with self.assertLogs(level="DEBUG") as log:
            jit(lambda x: x**2)(1)
          msg = "to persistent compilation cache with key"
          self.assertTrue(msg_exists_in_logs(msg, log.records, logging.WARNING))

  def test_persistent_cache_miss_logging_with_no_explain(self):
    # test that cache failure messages do not get logged in WARNING
    with (
        config.explain_cache_misses(False),
        config.compilation_cache_dir("jax-cache"),
    ):
      # omitting writing to cache because compilation is too fast
      with config.persistent_cache_min_compile_time_secs(1e3):
        with self.assertLogs(level="DEBUG") as log:
          jit(lambda x: x + 1)(1)
        msg1, msg2 = "Not writing persistent cache entry", "because it took <"
        self.assertFalse(msg_exists_in_logs(msg1, log.records, logging.WARNING))
        self.assertFalse(msg_exists_in_logs(msg2, log.records, logging.WARNING))

      # omitting writing to cache because binary is too small
      with config.persistent_cache_min_entry_size_bytes(int(1e9)):
        with self.assertLogs(level="DEBUG") as log:
          jit(lambda x: x + 2)(1)
      msg1 = "Not writing persistent cache entry"
      msg2 = "is less than threshold"
      self.assertFalse(msg_exists_in_logs(msg1, log.records, logging.WARNING))
      self.assertFalse(msg_exists_in_logs(msg2, log.records, logging.WARNING))

      # successful cache write
      with config.persistent_cache_min_entry_size_bytes(1):
        with self.assertLogs(level="DEBUG") as log:
          jit(lambda x: x**2)(1)
      msg = "to persistent compilation cache with key"
      self.assertFalse(msg_exists_in_logs(msg, log.records, logging.WARNING))

  @parameterized.parameters(0, 1)
  def test_cache_write_with_process_restriction(self, process_id):
    with (
      config.persistent_cache_min_compile_time_secs(0),
      config.persistent_cache_min_entry_size_bytes(0),
      mock.patch.object(distributed.global_state, "process_id", process_id),
    ):
      jit(lambda x: x + 1)(1)

      files_in_directory = count_cache_items()
      if process_id == 0:
        self.assertEqual(files_in_directory, 1)
      elif process_id == 1:
        self.assertEqual(files_in_directory, 0)

  def test_backend_serialization_deserialization(self):
    backend = xla_bridge.get_backend()
    executable = (
        jax.jit(lambda x, y: x + y)
        .lower(np.array(1.), np.array(1.))
        .compile()
        .runtime_executable()
    )
    serialized_executable = backend.serialize_executable(executable)
    deserialized_executable = backend.deserialize_executable(
        serialized_executable,
        xc.DeviceList(tuple(jax.local_devices(backend=backend))), None)
    self.assertEqual(
        executable.fingerprint, deserialized_executable.fingerprint)

  def test_persistent_cache_enable_xla_caches(self):
    s = os.sep
    with config.compilation_cache_dir("jax-cache"):
      with config.persistent_cache_enable_xla_caches("none"):
        compile_options = compiler.get_compile_options(
          num_replicas=1, num_partitions=1
        )
        self.assertEqual(compile_options.executable_build_options.debug_options.xla_gpu_kernel_cache_file, "")
        self.assertEqual(
            _autotune_cache_dir(
                compile_options.executable_build_options.debug_options
            ),
            "",
        )
        self.assertEqual(
            _autotune_cache_mode(
                compile_options.executable_build_options.debug_options
            ),
            xc.AutotuneCacheMode.UPDATE,
        )
      with config.persistent_cache_enable_xla_caches("all"):
        compile_options = compiler.get_compile_options(
          num_replicas=1, num_partitions=1
        )
        self.assertEqual(compile_options.executable_build_options.debug_options.xla_gpu_kernel_cache_file, f"jax-cache{s}xla_gpu_kernel_cache_file")
        self.assertEqual(
            _autotune_cache_dir(
                compile_options.executable_build_options.debug_options
            ),
            f"jax-cache{s}xla_gpu_per_fusion_autotune_cache_dir",
        )
        self.assertEqual(
            _autotune_cache_mode(
                compile_options.executable_build_options.debug_options
            ),
            xc.AutotuneCacheMode.UPDATE,
        )
      with config.persistent_cache_enable_xla_caches("xla_gpu_kernel_cache_file"):
        compile_options = compiler.get_compile_options(
          num_replicas=1, num_partitions=1
        )
        self.assertEqual(compile_options.executable_build_options.debug_options.xla_gpu_kernel_cache_file, f"jax-cache{s}xla_gpu_kernel_cache_file")
        self.assertEqual(
            _autotune_cache_dir(
                compile_options.executable_build_options.debug_options
            ),
            "",
        )
        self.assertEqual(
            _autotune_cache_mode(
                compile_options.executable_build_options.debug_options
            ),
            xc.AutotuneCacheMode.UPDATE,
        )
      with config.persistent_cache_enable_xla_caches("xla_gpu_per_fusion_autotune_cache_dir"):
        compile_options = compiler.get_compile_options(
          num_replicas=1, num_partitions=1
        )
        self.assertEqual(compile_options.executable_build_options.debug_options.xla_gpu_kernel_cache_file, "")
        self.assertEqual(
            _autotune_cache_dir(
                compile_options.executable_build_options.debug_options
            ),
            f"jax-cache{s}xla_gpu_per_fusion_autotune_cache_dir",
        )
        self.assertEqual(
            _autotune_cache_mode(
                compile_options.executable_build_options.debug_options
            ),
            xc.AutotuneCacheMode.UPDATE,
        )

  @jtu.skip_on_devices("tpu") # TPU backend does not dump on deserialize
  def test_dump_on_cache_hit(self):
    previous_counts = Counter(_counts)
    with (
      config.persistent_cache_min_compile_time_secs(0),
      config.persistent_cache_min_entry_size_bytes(0),
      tempfile.TemporaryDirectory() as dump_dir1,
      tempfile.TemporaryDirectory() as dump_dir2
    ):
      jit(lambda x: x + 1, compiler_options={"xla_dump_to": dump_dir1})(1)
      self.assertEqual(
        _counts["/jax/compilation_cache/cache_hits"],
        previous_counts["/jax/compilation_cache/cache_hits"],
      )
      jit(lambda x: x + 1, compiler_options={"xla_dump_to": dump_dir2, "xla_dump_hlo_as_proto": True, "xla_dump_hlo_as_text": True})(1)
      self.assertEqual(
          _counts["/jax/compilation_cache/cache_hits"],
          previous_counts["/jax/compilation_cache/cache_hits"] + 1,
      1)
      dump1_files = glob.glob(os.path.join(dump_dir1, "*after_optimizations.txt"))
      dump2_files = glob.glob(os.path.join(dump_dir2, "*after_optimizations.txt"))
      self.assertEqual(len(dump1_files), 1)
      self.assertEqual(len(dump2_files), 1)
      with (open(dump1_files[0]) as file1, open(dump2_files[0]) as file2):
        hlo1_clean, configs1 = extract_and_normalize_backend_configs(
            file1.read()
        )
        hlo2_clean, configs2 = extract_and_normalize_backend_configs(
            file2.read()
        )
        self.assertEqual(hlo1_clean, hlo2_clean)
        self.assertEqual(configs1, configs2)
      dump2_pbs = glob.glob(os.path.join(dump_dir2, "*after_optimizations.hlo.pb"))
      self.assertEqual(len(dump2_pbs), 1)

  def test_verification_cache(self):
    base_cache = InMemoryCache()
    v_cache = cc.VerificationCache(base_cache)

    key = "test_key"
    executable = b"test_executable"
    val1 = cc.compress_executable(cc.combine_executable_and_time(executable, 100))

    v_cache.put(key, val1)
    self.assertEqual(v_cache.get(key), val1)

    # Equivalent content with different timestamp should also be ok.
    v_cache.clear()
    self.assertIsNone(v_cache.get(key))
    val1_diff_time = cc.compress_executable(
        cc.combine_executable_and_time(executable, 200)
    )
    v_cache.put(key, val1_diff_time)
    self.assertEqual(v_cache.get(key), val1_diff_time)

    # Different content should raise.
    v_cache.clear()
    self.assertIsNone(v_cache.get(key))
    base_cache.put(
        key,
        cc.compress_executable(
            cc.combine_executable_and_time(b"different", 300)
        ),
    )

    with self.assertRaisesRegex(
        RuntimeError, "Persistent compilation cache inconsistency"
    ):
      v_cache.put(key, val1)

  def test_get_file_cache(self):
    with tempfile.TemporaryDirectory() as cache_dir:
      with config.compilation_cache_check_contents(False):
        cache, _ = cc.get_file_cache(cache_dir)
        self.assertNotIsInstance(cache, cc.VerificationCache)
        self.assertIsInstance(cache, CacheInterface)

      with config.compilation_cache_check_contents(True):
        cache, _ = cc.get_file_cache(cache_dir)
        self.assertIsInstance(cache, cc.VerificationCache)

  @parameterized.named_parameters(
      ("unsupported_serialization", "tpu", False, "pjrt_ifrt"),
      ("unsupported_runtime", "tpu", True, "unsupported_runtime"),
      ("unsupported_platform", "other", True, "pjrt_ifrt"),
  )
  def test_is_cache_used_per_backend(
      self,
      unsupported_platform,
      supports_executable_serialization,
      runtime_type,
  ):
    supported_backend = mock.Mock(
        platform="cpu",
        supports_executable_serialization=True,
        runtime_type="pjrt_ifrt",
    )
    unsupported_backend = mock.Mock(
        platform=unsupported_platform,
        supports_executable_serialization=supports_executable_serialization,
        runtime_type=runtime_type,
    )
    with mock.patch.object(
        cc, "_UNSUPPORTED_RUNTIMES", {"unsupported_runtime"}
    ):
      # Supported backend first must not latch cache use for unsupported ones.
      self.assertTrue(cc.is_cache_used(supported_backend))
      self.assertFalse(cc.is_cache_used(unsupported_backend))

      # Unsupported backend first must not latch cache off for supported ones.
      cc.reset_cache()
      before_count = _counts["/jax/compilation_cache/tasks_using_cache"]
      self.assertFalse(cc.is_cache_used(unsupported_backend))
      self.assertEqual(
          _counts["/jax/compilation_cache/tasks_using_cache"], before_count
      )
      self.assertTrue(cc.is_cache_used(supported_backend))
      self.assertEqual(
          _counts["/jax/compilation_cache/tasks_using_cache"], before_count + 1
      )
      self.assertTrue(cc.is_cache_used(supported_backend))
      self.assertEqual(
          _counts["/jax/compilation_cache/tasks_using_cache"], before_count + 1
      )

  def test_is_cache_used_dynamic_disable(self):
    backend = mock.Mock(
        platform="cpu",
        supports_executable_serialization=True,
        runtime_type="pjrt_ifrt",
    )
    self.assertTrue(cc.is_cache_used(backend))
    with config.enable_compilation_cache(False):
      self.assertFalse(cc.is_cache_used(backend))
    self.assertTrue(cc.is_cache_used(backend))

  def test_get_cache_key_compression_algorithm(self):
    computation = jax.jit(lambda x, y: x + y).lower(1, 1).compiler_ir()
    devices = xc.DeviceList((jax.local_devices()[0],))
    compile_options = compiler.get_compile_options(
        num_replicas=1, num_partitions=1
    )
    backend = xla_bridge.get_backend()

    # Verify get_cache_key hashes the same compression algorithm that
    # compress_executable actually produces (zstd frame magic: 0xFD2FB528 LE).
    compressed = cc.compress_executable(b"test")
    expected_algorithm = (
        "zstandard" if compressed.startswith(b"\x28\xb5\x2f\xfd") else "zlib"
    )
    expected_key = cc.cache_key.get(
        computation, devices, compile_options, backend, expected_algorithm,
        include_jaxlib_build=True,
    )
    self.assertEqual(
        cc.get_cache_key(computation, devices, compile_options, backend),
        expected_key,
    )


@jtu.with_config(
    jax_enable_compilation_cache=False,
    jax_persistent_cache_min_compile_time_secs=0,
    jax_persistent_cache_min_entry_size_bytes=0,
)
class CompilationCacheDisabledTest(CompilationCacheTestCase):
  # If the cache is disabled, there should be no files in the cache directory.
  # A call to set_cache_dir() does not affect this.
  def test_jit(self):
    # Sequence of flag settings for config.jax_enable_compilation_cache:
    # 1. Flag is disabled by @jtu.with_config() above.
    # 2. Flag is enabled by JaxTestCase for some test configs
    #    (see test_util.py).
    # We need the flag disabled for this test, so disable it below.
    with config.enable_compilation_cache(False):
      f = jit(lambda x: x * x)
      f(1)
      self.assertEqual(count_cache_items(), 0)

  def test_tasks_disable_cache_metric(self):
    with config.enable_compilation_cache(False):
      count_before_first_use = _counts[
          "/jax/compilation_cache/task_disabled_cache"]
      jit(lambda x: x + 1)(1)
      count_after_first_use = _counts[
          "/jax/compilation_cache/task_disabled_cache"]
      self.assertEqual(count_after_first_use - count_before_first_use, 1)

      # Verify that the count is incremented only once per task.
      jit(lambda x: x + 3)(3)
      count_after_second_use = _counts[
          "/jax/compilation_cache/task_disabled_cache"]
      self.assertEqual(count_after_second_use, count_after_first_use)

  def test_persistent_cache_enable_xla_caches_disabled(self):
    with config.enable_compilation_cache(False):
      compile_options = compiler.get_compile_options(
        num_replicas=1, num_partitions=1
      )
      self.assertEqual(compile_options.executable_build_options.debug_options.xla_gpu_kernel_cache_file, "")
      self.assertEqual(
          _autotune_cache_dir(
              compile_options.executable_build_options.debug_options
          ),
          "",
      )
      self.assertEqual(
          _autotune_cache_mode(
              compile_options.executable_build_options.debug_options
          ),
          xc.AutotuneCacheMode.UPDATE,
      )

if __name__ == "__main__":
  absltest.main(testLoader=jtu.JaxTestLoader())
