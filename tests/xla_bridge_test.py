# Copyright 2019 The JAX Authors.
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

import gc
import os
import platform

from absl import logging
from absl.testing import absltest
from jax import version
from jax._src import compiler
from jax._src import config
from jax._src import test_util as jtu
from jax._src import xla_bridge as xb
from jax._src.lib import _jax
from jax._src.lib import _profiler
from jax._src.lib import jaxlib_extension_version
from jax._src.lib import xla_client as xc

config.parse_flags_with_absl()
jtu.request_cpu_devices(4)

mock = absltest.mock


@jtu.thread_unsafe_test_class()  # Modifies ``os.environ``.
class GpuPluginOptionsTest(jtu.JaxTestCase):

  def setUp(self):
    super().setUp()
    self.enterContext(
        jtu.set_env(
            XLA_PYTHON_CLIENT_ALLOCATOR=None,
            XLA_CLIENT_MEM_FRACTION=None,
            XLA_PYTHON_CLIENT_MEM_FRACTION=None,
            XLA_PYTHON_CLIENT_PREALLOCATE=None,
            XLA_PYTHON_CLIENT_COLLECTIVE_MEM_SIZE_MB=None,
            XLA_PYTHON_CLIENT_ABORT_COLLECTIVES_ON_FAILURE=None,
            XLA_PYTHON_CLIENT_USE_TFRT_GPU_CLIENT=None,
            XLA_FLAGS=None,
        )
    )

  def test_default_memory_fraction_policy(self):
    for env in (
        {},
        {"XLA_CLIENT_MEM_FRACTION": "", "XLA_PYTHON_CLIENT_MEM_FRACTION": ""},
    ):
      with self.subTest(env=env), jtu.set_env(**env):
        options = xc.generate_pjrt_gpu_plugin_options()
        self.assertEqual(options["memory_fraction_policy"], "0.75+")
        self.assertNotIn("memory_fraction", options)

  def test_explicit_memory_fraction(self):
    for name in ("XLA_CLIENT_MEM_FRACTION", "XLA_PYTHON_CLIENT_MEM_FRACTION"):
      for fraction in ("0.5", "0.75", "0.9"):
        with self.subTest(name=name, fraction=fraction):
          with jtu.set_env(**{name: fraction}):
            options = xc.generate_pjrt_gpu_plugin_options()
          self.assertEqual(options["memory_fraction"], float(fraction))
          self.assertNotIn("memory_fraction_policy", options)

  def test_deprecated_fraction_with_empty_current_fraction(self):
    env = {
        "XLA_CLIENT_MEM_FRACTION": "",
        "XLA_PYTHON_CLIENT_MEM_FRACTION": "0.5",
    }
    with jtu.set_env(**env):
      options = xc.generate_pjrt_gpu_plugin_options()
    self.assertEqual(options["memory_fraction"], 0.5)
    self.assertNotIn("memory_fraction_policy", options)

  def test_conflicting_memory_fractions(self):
    env = {
        "XLA_CLIENT_MEM_FRACTION": "0.75",
        "XLA_PYTHON_CLIENT_MEM_FRACTION": "0.75",
    }
    with jtu.set_env(**env):
      with self.assertRaisesRegex(ValueError, "specified together"):
        xc.generate_pjrt_gpu_plugin_options()

  def test_explicit_preallocation(self):
    for value, expected in (
        ("false", False), ("False", False), ("0", False), ("true", True)
    ):
      with self.subTest(value=value):
        with jtu.set_env(XLA_PYTHON_CLIENT_PREALLOCATE=value):
          options = xc.generate_pjrt_gpu_plugin_options()
        self.assertEqual(options["memory_fraction_policy"], "0.75+")
        self.assertEqual(options["preallocate"], expected)

  def test_explicit_allocator(self):
    for allocator in (
        "default", "bfc", "platform", "cuda_async", "vmm", "address"
    ):
      with self.subTest(allocator=allocator):
        with jtu.set_env(XLA_PYTHON_CLIENT_ALLOCATOR=allocator):
          options = xc.generate_pjrt_gpu_plugin_options()
        self.assertEqual(options["allocator"], allocator)
        self.assertEqual(options["memory_fraction_policy"], "0.75+")

  def test_explicit_xla_flags_are_preserved(self):
    flags = "--xla_gpu_memory_fraction_policy=0.5"
    with jtu.set_env(XLA_FLAGS=flags):
      options = xc.generate_pjrt_gpu_plugin_options()
      self.assertEqual(os.environ["XLA_FLAGS"], flags)
    # XLA resolves its explicit flag ahead of the client policy.
    self.assertEqual(options["memory_fraction_policy"], "0.75+")


class XlaBridgeTest(jtu.JaxTestCase):

  def test_set_device_assignment_no_partition(self):
    compile_options = compiler.get_compile_options(
        num_replicas=4, num_partitions=1, device_assignment=[0, 1, 2, 3])
    self.assertEqual(compile_options.device_assignment.replica_count(), 4)
    self.assertEqual(compile_options.device_assignment.computation_count(), 1)

  def test_set_device_assignment_with_partition(self):
    compile_options = compiler.get_compile_options(
        num_replicas=2, num_partitions=2, device_assignment=[[0, 1], [2, 3]])
    self.assertEqual(compile_options.device_assignment.replica_count(), 2)
    self.assertEqual(compile_options.device_assignment.computation_count(), 2)

  def test_set_device_assignment_device_list(self):
    devices = xb.devices()
    da = xc.DeviceList(tuple(devices))
    compile_options = compiler.get_compile_options(
        num_replicas=1, num_partitions=len(da), device_assignment=da)
    self.assertEqual(compile_options.device_assignment.replica_count(), 1)
    self.assertEqual(
        compile_options.device_assignment.computation_count(), len(da))
    if len(devices) >= 4:
      expected = compiler.get_compile_options(
          num_replicas=2,
          num_partitions=2,
          device_assignment=[
              [d.id for d in devices[:2]],
              [d.id for d in devices[2:4]],
          ],
      )
      actual = compiler.get_compile_options(
          num_replicas=2,
          num_partitions=2,
          device_assignment=xc.DeviceList(tuple(devices[:4])),
      )
      self.assertEqual(
          actual.device_assignment.serialize(),
          expected.device_assignment.serialize(),
      )
    if jaxlib_extension_version >= 526:
      with self.assertRaisesRegex(_jax.JaxRuntimeError, "must be positive"):
        xc.DeviceAssignment.create(da, 0, len(da))
      with self.assertRaisesRegex(_jax.JaxRuntimeError, "does not match"):
        xc.DeviceAssignment.create(da, 1, len(da) + 1)
    with self.assertRaisesRegex(
        ValueError, "device_assignment length.*does not match"
    ):
      compiler.get_compile_options(
          num_replicas=1, num_partitions=len(da) + 1, device_assignment=da)

  def test_set_fdo_profile(self):
    compile_options = compiler.get_compile_options(
        num_replicas=1, num_partitions=1, fdo_profile=b"test_profile"
    )
    self.assertEqual(
        compile_options.executable_build_options.fdo_profile, b"test_profile")

  def test_autofdo_profile(self):

    class _DummyBackend:
      platform: str = "tpu"

    # --jax_xla_profile_version takes precedence.
    jax_flag_profile = 1
    another_profile = 2
    with config.jax_xla_profile_version(jax_flag_profile):
      with mock.patch.object(compiler, "get_latest_profile_version",
                             side_effect=lambda _: another_profile):
        self.assertEqual(
            compiler.get_compile_options(
                num_replicas=3, num_partitions=4, backend=_DummyBackend(),
            ).profile_version,
            jax_flag_profile,
        )

    # Use whatever non-zero value the function get_latest_profile_version
    # returns if --jax_xla_profile_version is not set.
    profile_version = 1
    with mock.patch.object(compiler, "get_latest_profile_version",
                           side_effect=lambda _: profile_version):
      self.assertEqual(
          compiler.get_compile_options(
              num_replicas=3, num_partitions=4, backend=_DummyBackend(),
          ).profile_version,
          profile_version,
      )

    # If the function returns 0, something is wrong, so expect that we set
    # profile_version to -1 instead to ensure that no attempt is made to
    # retrieve the latest profile later.
    error_return = 0
    no_profile_dont_retrieve = -1
    with mock.patch.object(compiler, "get_latest_profile_version",
                           side_effect=lambda _: error_return):
      self.assertEqual(
          compiler.get_compile_options(
              num_replicas=3, num_partitions=4, backend=_DummyBackend(),
          ).profile_version,
          no_profile_dont_retrieve,
      )

  def test_deterministic_serialization(self):
    c1 = compiler.get_compile_options(
        num_replicas=2,
        num_partitions=3,
        env_options_overrides={"1": "1", "2": "2"},
    )
    c2 = compiler.get_compile_options(
        num_replicas=2,
        num_partitions=3,
        env_options_overrides={"2": "2", "1": "1"},  # order changed
    )
    c1str = c1.SerializeAsString()

    # Idempotence.
    self.assertEqual(c1str, c1.SerializeAsString())
    # Map order does not matter.
    self.assertEqual(c1str, c2.SerializeAsString())

  def test_add_disabled_hlo_pass(self):
    self.assertEqual(
        compiler._add_disabled_hlo_pass("", "rematerialization"),
        "rematerialization",
    )
    self.assertEqual(
        compiler._add_disabled_hlo_pass(
            "scalar-constant-sinker", "rematerialization"
        ),
        "scalar-constant-sinker,rematerialization",
    )
    # No duplicates, and entries are normalized (XLA matches names exactly,
    # so a leading space would make a pass name unmatchable).
    self.assertEqual(
        compiler._add_disabled_hlo_pass(
            "scalar-constant-sinker, rematerialization", "rematerialization"
        ),
        "scalar-constant-sinker,rematerialization",
    )

  def test_disable_remat_pass(self):
    # Note: compile_options must outlive debug_options, which is a view
    # into it that does not keep it alive.
    with config.enable_remat_opt_pass(False):
      compile_options = compiler.get_compile_options(
          num_replicas=1, num_partitions=1
      )
      debug_options = compile_options.executable_build_options.debug_options
      disabled = debug_options.xla_disable_hlo_passes.split(",")
      self.assertEqual(disabled.count("rematerialization"), 1)
    with config.enable_remat_opt_pass(True):
      compile_options = compiler.get_compile_options(
          num_replicas=1, num_partitions=1
      )
      debug_options = compile_options.executable_build_options.debug_options
      self.assertNotIn(
          "rematerialization",
          debug_options.xla_disable_hlo_passes.split(","),
      )

  def test_local_devices(self):
    self.assertNotEmpty(xb.local_devices())
    with self.assertRaisesRegex(ValueError, "Unknown process_index 100"):
      xb.local_devices(100)
    with self.assertRaisesRegex(RuntimeError, "Unknown backend foo"):
      xb.local_devices(backend="foo")

  def test_register_plugin(self):
    self.enterContext(mock.patch.dict(xb._backend_factories))
    env_val = (
        "name1;path1,name2;path2,name3"
        if platform.system() == "Windows"
        else "name1:path1,name2:path2,name3"
    )
    with self.assertLogs(level="WARNING") as log_output:
      with (
          mock.patch.object(xc, "load_pjrt_plugin_dynamically", autospec=True),
          jtu.set_env(PJRT_NAMES_AND_LIBRARY_PATHS=env_val),
          mock.patch.object(
              _profiler, "register_plugin_profiler", autospec=True
          ),
      ):
        xb.register_pjrt_plugin_factories_from_env()
    registration = xb._backend_factories["name1"]
    with mock.patch.object(xc, "make_c_api_client", autospec=True) as mock_make:
      with mock.patch.object(
          xc,
          "pjrt_plugin_initialized",
          autospec=True,
      ):
        with mock.patch.object(xc, "initialize_pjrt_plugin", autospec=True):
          registration.factory()

    self.assertRegex(
        log_output[1][0],
        r"invalid value name3 in env var PJRT_NAMES_AND_LIBRARY_PATHS"
        r" name1.path1,name2.path2,name3",
    )
    self.assertIn("name1", xb._backend_factories)
    self.assertIn("name2", xb._backend_factories)
    self.assertEqual(registration.priority, 400)
    self.assertTrue(registration.experimental)

    options = {}
    if xb.get_backend().platform == 'tpu':
      options["ml_framework_name"] = "JAX"
      options["ml_framework_version"] = version.__version__
    mock_make.assert_called_once_with("name1", options, None)

  def test_register_plugin_with_config(self):
    self.enterContext(mock.patch.dict(xb._backend_factories))
    test_json_file_path = os.path.join(
        os.path.dirname(__file__), "testdata/example_pjrt_plugin_config.json"
    )
    env_val = (
        f"name1;{test_json_file_path}"
        if platform.system() == "Windows"
        else f"name1:{test_json_file_path}"
    )
    with (
        jtu.set_env(PJRT_NAMES_AND_LIBRARY_PATHS=env_val),
        mock.patch.object(xc, "load_pjrt_plugin_dynamically", autospec=True),
        mock.patch.object(_profiler, "register_plugin_profiler", autospec=True),
    ):
      xb.register_pjrt_plugin_factories_from_env()
    registration = xb._backend_factories["name1"]
    with mock.patch.object(xc, "make_c_api_client", autospec=True) as mock_make:
      with mock.patch.object(
          xc,
          "pjrt_plugin_initialized",
          autospec=True,
      ):
        with mock.patch.object(xc, "initialize_pjrt_plugin", autospec=True):
          registration.factory()

    self.assertIn("name1", xb._backend_factories)
    self.assertEqual(registration.priority, 400)
    self.assertTrue(registration.experimental)

    # The expectation is specified in example_pjrt_plugin_config.json.
    options = {
        "int_option": 64,
        "int_list_option": [32, 64],
        "string_option": "string",
        "float_option": 1.0,
        }
    if xb.get_backend().platform == 'tpu':
      options["ml_framework_name"] = "JAX"
      options["ml_framework_version"] = version.__version__

    mock_make.assert_called_once_with("name1", options, None)

  def test_register_plugin_with_lazy_config(self):
    self.enterContext(mock.patch.dict(xb._backend_factories))
    options = {"bar": "baz"}

    def getopts():
      return options

    def make_c_api_client(plugin_name, new_options, *args, **kwargs):
      for k in options:
        self.assertEqual(new_options[k], options[k])

    with mock.patch.object(xc, "load_pjrt_plugin_dynamically", autospec=True):
      with mock.patch.object(
          _profiler, "register_plugin_profiler", autospec=True
      ):
        xb.register_plugin("foo", options=getopts, library_path="/dev/null")
    with mock.patch.object(
        xc, "make_c_api_client", autospec=True, wraps=make_c_api_client
    ) as mock_make:
      with mock.patch.object(xc, "pjrt_plugin_initialized", autospec=True):
        xb._backend_factories["foo"].factory()
    mock_make.assert_called_once()

  def test_num_cpu_devices_update(self):
    xb.devices()

    current_val = config.config.jax_num_cpu_devices

    config.update("jax_num_cpu_devices", current_val)

    with self.assertRaisesRegex(
        RuntimeError,
        "jax_num_cpu_devices config should be updated before backends are"
        " initialized",
    ):
      config.update("jax_num_cpu_devices", current_val + 2)

  def test_proxy_backend_is_registered(self):
    registration = xb._backend_factories["proxy"]
    self.assertEqual(registration.priority, -1)
    self.assertTrue(registration.fail_quietly)

  def test_make_ifrt_proxy_client_requires_backend_target(self):
    with mock.patch.object(xb.BACKEND_TARGET, "value", ""):
      with self.assertRaisesRegex(RuntimeError, "JAX_BACKEND_TARGET"):
        xb.make_ifrt_proxy_client()

  def test_make_ifrt_proxy_client(self):
    mock_client = mock.Mock()
    with (
        mock.patch.object(xb.BACKEND_TARGET, "value", "grpc://localhost:1234"),
        mock.patch.object(
            xb.ifrt_proxy, "get_client", return_value=mock_client
        ) as mock_get_client,
    ):
      self.assertIs(xb.make_ifrt_proxy_client(), mock_client)
    mock_get_client.assert_called_once()
    (target, options), _ = mock_get_client.call_args
    self.assertEqual(target, "grpc://localhost:1234")
    self.assertIsInstance(options, xb.ifrt_proxy.ClientConnectionOptions)

  def test_uninitialized_client_gc_clear(self):
    client = _jax.Client.__new__(_jax.Client)
    cycle = [client]
    cycle.append(cycle)
    del client, cycle
    gc.collect()


class GetBackendTest(jtu.JaxTestCase):

  class _DummyBackend:

    def __init__(self, platform, device_count):
      self.platform = platform
      self._device_count = device_count

    def device_count(self):
      return self._device_count

    def process_index(self):
      return 0

    def devices(self):
      return []

    def local_devices(self):
      return []

    def _get_all_devices(self):
      return self.devices()

  def _register_factory(self, platform: str, priority, device_count=1,
                        assert_used_at_most_once=False, experimental=False):
    if assert_used_at_most_once:
      used = []
    def factory():
      if assert_used_at_most_once:
        if used:
          # We need to fail aggressively here since exceptions are caught by
          # the caller and suppressed.
          logging.fatal("Backend factory for %s was called more than once",
                        platform)
        else:
          used.append(True)
      return self._DummyBackend(platform, device_count)

    xb.register_backend_factory(platform, factory, priority=priority,
                                fail_quietly=False, experimental=experimental)

  def setUp(self):
    super().setUp()
    self._orig_factories = xb._backend_factories
    xb._backend_factories = {}
    self.enter_context(config.jax_platforms(""))
    self._save_backend_state()
    self._reset_backend_state()

    # get_backend logic assumes CPU platform is always present.
    self._register_factory("cpu", 0)

  def tearDown(self):
    super().tearDown()
    xb._backend_factories = self._orig_factories
    self._restore_backend_state()

  def _save_backend_state(self):
    self._orig_backends = xb._backends
    self._orig_backend_errors = xb._backend_errors
    self._orig_default_backend = xb._default_backend

  def _reset_backend_state(self):
    xb._backends = {}
    xb._backend_errors = {}
    xb._default_backend = None
    xb.get_backend.cache_clear()

  def _restore_backend_state(self):
    xb._backends = self._orig_backends
    xb._backend_errors = self._orig_backend_errors
    xb._default_backend = self._orig_default_backend
    xb.get_backend.cache_clear()

  def test_default(self):
    self._register_factory("platform_A", 20)
    self._register_factory("platform_B", 10)

    backend = xb.get_backend()
    self.assertEqual(backend.platform, "platform_A")
    # All backends initialized.
    self.assertEqual(len(xb._backends), len(xb._backend_factories))

  def test_specific_platform(self):
    self._register_factory("platform_A", 20)
    self._register_factory("platform_B", 10)

    backend = xb.get_backend("platform_B")
    self.assertEqual(backend.platform, "platform_B")
    # All backends initialized.
    self.assertEqual(len(xb._backends), len(xb._backend_factories))

  def test_unknown_backend_error(self):
    with self.assertRaisesRegex(RuntimeError, "Unknown backend foo"):
      xb.get_backend("foo")

  def test_backend_init_error(self):
    def factory():
      raise RuntimeError("I'm not a real backend")

    xb.register_backend_factory("error", factory, priority=10,
                                fail_quietly=False)

    with self.assertRaisesRegex(
      RuntimeError,
      "Unable to initialize backend 'error': I'm not a real backend"
    ):
      xb.get_backend("error")

  def test_no_devices(self):
    self._register_factory("no_devices", -10, device_count=0)
    with self.assertRaisesRegex(
        RuntimeError,
        "Unable to initialize backend 'no_devices': "
        "Backend 'no_devices' provides no devices."):
      xb.get_backend("no_devices")

  def test_factory_returns_none(self):
    xb.register_backend_factory("none", lambda: None, priority=10,
                                fail_quietly=False)
    with self.assertRaisesRegex(
        RuntimeError,
        "Unable to initialize backend 'none': "
        "Could not initialize backend 'none'"):
      xb.get_backend("none")

  def cpu_fallback_warning(self):
    with self.assertWarnsRegex(UserWarning, "No GPU/TPU found, falling back to CPU"):
      xb.get_backend()

  def test_jax_platforms_flag(self):
    self._register_factory("platform_A", 20, assert_used_at_most_once=True)
    self._register_factory("platform_B", 10, assert_used_at_most_once=True)

    with config.jax_platforms("cpu,platform_A"):
      backend = xb.get_backend()
      self.assertEqual(backend.platform, "cpu")
      # Only specified backends initialized.
      self.assertEqual(len(xb._backends), 2)

      backend = xb.get_backend("platform_A")
      self.assertEqual(backend.platform, "platform_A")

      with self.assertRaisesRegex(RuntimeError, "Unknown backend platform_B"):
        backend = xb.get_backend("platform_B")

  def test_jax_platforms_gpu_alias_with_cuda_only(self):
    self._register_factory("cuda", 20, assert_used_at_most_once=True)
    with (
        config.jax_platforms("gpu"),
        mock.patch.object(
            xb.hardware_utils, "has_visible_nvidia_gpu", return_value=True
        ),
    ):
      backend = xb.get_backend()
      self.assertEqual(backend.platform, "cuda")
      self.assertIn("cuda", xb._backends)
      self.assertNotIn("rocm", xb._backends)
      self.assertNotIn("oneapi", xb._backends)
      self.assertIn("rocm", xb._backend_errors)

  def test_jax_platforms_gpu_alias_with_rocm_only(self):
    self._register_factory("rocm", 20, assert_used_at_most_once=True)
    with (
        config.jax_platforms("gpu"),
        mock.patch.object(
            xb.hardware_utils, "has_visible_nvidia_gpu", return_value=False
        ),
    ):
      backend = xb.get_backend()
      self.assertEqual(backend.platform, "rocm")
      self.assertIn("rocm", xb._backends)
      self.assertNotIn("cuda", xb._backends)

  def test_jax_platforms_gpu_alias_fails_when_no_gpu_available(self):
    with (
        config.jax_platforms("gpu"),
        mock.patch.object(
            xb.hardware_utils, "has_visible_nvidia_gpu", return_value=False
        ),
    ):
      with self.assertRaisesRegex(
          RuntimeError,
          "Unable to initialize backend 'gpu'.*JAX_PLATFORMS=''",
      ):
        xb.get_backend()

  def test_jax_platforms_gpu_alias_before_cpu(self):
    self._register_factory("cuda", 20, assert_used_at_most_once=True)
    with (
        config.jax_platforms("gpu,cpu"),
        mock.patch.object(
            xb.hardware_utils, "has_visible_nvidia_gpu", return_value=True
        ),
    ):
      self.assertEqual(xb.get_backend().platform, "cuda")
      self.assertIn("cpu", xb._backends)
      self.assertIn("cuda", xb._backends)

  def test_jax_platforms_cpu_before_gpu_alias(self):
    self._register_factory("cuda", 20, assert_used_at_most_once=True)
    with (
        config.jax_platforms("cpu,gpu"),
        mock.patch.object(
            xb.hardware_utils, "has_visible_nvidia_gpu", return_value=True
        ),
    ):
      self.assertEqual(xb.get_backend().platform, "cpu")
      self.assertIn("cpu", xb._backends)
      self.assertIn("cuda", xb._backends)

  def test_jax_platforms_gpu_alias_with_cpu_fails_when_no_gpu(self):
    with (
        config.jax_platforms("gpu,cpu"),
        mock.patch.object(
            xb.hardware_utils, "has_visible_nvidia_gpu", return_value=False
        ),
    ):
      with self.assertRaisesRegex(
          RuntimeError,
          "Unable to initialize backend 'gpu'",
      ):
        xb.get_backend()

  def test_jax_platforms_explicit_rocm_still_fails_loudly(self):
    self._register_factory("cuda", 20)
    with (
        config.jax_platforms("rocm"),
        mock.patch.object(
            xb.hardware_utils, "has_visible_nvidia_gpu", return_value=True
        ),
    ):
      with self.assertRaisesRegex(
          RuntimeError,
          "Unable to initialize backend 'rocm'.*JAX_PLATFORMS=''",
      ):
        xb.get_backend()

  def test_experimental_warning(self):
    self._register_factory("platform_A", 20, experimental=True)

    with self.assertLogs("jax._src.xla_bridge", level="WARNING") as logs:
      _ = xb.get_backend()
    self.assertIn(
      "WARNING:jax._src.xla_bridge:Platform 'platform_A' is experimental and "
      "not all JAX functionality may be correctly supported!",
      logs.output
    )

  def _register_proxy_factory(self):
    xb.register_backend_factory("proxy", xb.make_ifrt_proxy_client,
                                priority=-1)

  def test_proxy_backend_not_default_without_backend_target(self):
    self._register_proxy_factory()
    with mock.patch.object(xb.BACKEND_TARGET, "value", ""):
      backend = xb.get_backend()
    self.assertEqual(backend.platform, "cpu")
    self.assertNotIn("proxy", xb._backends)
    self.assertIn("JAX_BACKEND_TARGET", xb._backend_errors["proxy"])

  def test_proxy_backend_requested_without_backend_target(self):
    self._register_proxy_factory()
    with (
        config.jax_platforms("proxy"),
        mock.patch.object(xb.BACKEND_TARGET, "value", ""),
    ):
      with self.assertRaisesRegex(
          RuntimeError,
          "Unable to initialize backend 'proxy': .*JAX_BACKEND_TARGET"):
        xb.get_backend()

  def test_proxy_backend_requested(self):
    self._register_proxy_factory()
    proxy_backend = self._DummyBackend("tpu", device_count=8)
    with (
        config.jax_platforms("proxy"),
        mock.patch.object(xb.BACKEND_TARGET, "value", "grpc://localhost:1234"),
        mock.patch.object(
            xb.ifrt_proxy, "get_client", return_value=proxy_backend
        ) as mock_get_client,
    ):
      self.assertIs(xb.get_backend(), proxy_backend)
      self.assertIs(xb.get_backend("proxy"), proxy_backend)
    mock_get_client.assert_called_once()
    self.assertEqual(mock_get_client.call_args.args[0], "grpc://localhost:1234")


if __name__ == "__main__":
  absltest.main(testLoader=jtu.JaxTestLoader())
