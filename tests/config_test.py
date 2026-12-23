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

import os
import types
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax._src import cloud_tpu_init as cloud_tpu_init_lib
from jax._src import config
from jax._src import test_util as jtu
from jax._src.cloud_tpu_init import cloud_tpu_init

jax.config.parse_flags_with_absl()


jax_test_bool_config = config.bool_state(
    name='jax_test_bool_config',
    default=True,
    help='Configuration only used for tests.',
)

jax_test_optional_bool_config = config.optional_bool_state(
    name='jax_test_optional_bool_config',
    default=None,
    help='Configuration only used for tests.',
)

jax_test_enum_config = config.enum_state(
    name='jax_test_enum_config',
    enum_values=['default', 'xxx', 'yyy'],
    default='default',
    help='Configuration only used for tests.',
)


class InvalidBool:
  def __bool__(self):
    raise ValueError("invalid bool")


@jtu.thread_unsafe_test_class()
class ConfigTest(jtu.JaxTestCase):
  @parameterized.named_parameters(
      {"testcase_name": "_enum", "config_name": "jax_test_enum_config",
       "config_obj": jax_test_enum_config, "default": "default", "val1": "xxx",
       "val2": "yyy"},
      {"testcase_name": "_bool", "config_name": "jax_test_bool_config",
       "config_obj": jax_test_bool_config, "default": True, "val1": False,
       "val2": True},
  )
  def test_config_setting_via_update(self, config_name, config_obj, default, val1, val2):
    self.assertEqual(config_obj.value, default)

    jax.config.update(config_name, val1)
    self.assertEqual(config_obj.value, val1)

    jax.config.update(config_name, val2)
    self.assertEqual(config_obj.value, val2)

    jax.config.update(config_name, default)
    self.assertEqual(config_obj.value, default)

  @parameterized.named_parameters(
      {"testcase_name": "_enum", "config_obj": jax_test_enum_config,
       "default": "default", "val1": "xxx", "val2": "yyy"},
      {"testcase_name": "_bool", "config_obj": jax_test_bool_config,
       "default": True, "val1": False, "val2": True},
  )
  def test_config_setting_via_context(self, config_obj, default, val1, val2):
    self.assertEqual(config_obj.value, default)

    with config_obj(val1):
      self.assertEqual(config_obj.value, val1)

      with config_obj(val2):
        self.assertEqual(config_obj.value, val2)

      self.assertEqual(config_obj.value, val1)

    self.assertEqual(config_obj.value, default)

  def test_config_update_validation(self):
    self.assertEqual(jax_test_enum_config.value, 'default')
    with self.assertRaisesRegex(ValueError, 'new enum value must be in.*'):
      jax.config.update('jax_test_enum_config', 'invalid')
    # Error should raise before changing the value
    self.assertEqual(jax_test_enum_config.value, 'default')

  def test_config_context_validation(self):
    self.assertEqual(jax_test_enum_config.value, 'default')
    with self.assertRaisesRegex(ValueError, 'new enum value must be in.*'):
      with jax_test_enum_config('invalid'):
        pass
    self.assertEqual(jax_test_enum_config.value, 'default')

  @parameterized.parameters(
      (jax_test_bool_config, InvalidBool(), TypeError),
      (jax_test_bool_config, 0, TypeError),
      (jax_test_bool_config, None, TypeError),
      (jax_test_bool_config, 'maybe', ValueError),
      (jax_test_optional_bool_config, InvalidBool(), TypeError),
      (jax_test_optional_bool_config, 0, TypeError),
      (jax_test_optional_bool_config, 'maybe', ValueError),
  )
  def test_bool_config_validation(self, cfg, bad_val, expected_exc):
    default = cfg.value
    with self.assertRaises(expected_exc):
      jax.config.update(cfg.name, bad_val)
    with self.assertRaises(expected_exc), cfg(bad_val):
      pass
    self.assertEqual(cfg.value, default)

  @parameterized.parameters(
      (jax_test_bool_config, 'false', False),
      (jax_test_bool_config, '0', False),
      (jax_test_bool_config, 'TRUE', True),
      (jax_test_optional_bool_config, 'no', False),
      (jax_test_optional_bool_config, 'true', True),
      (jax_test_optional_bool_config, None, None),
  )
  def test_bool_config_parsing(self, cfg, val, expected):
    with jtu.global_config_context(**{cfg.name: val}):
      self.assertIs(cfg.value, expected)
    with cfg(val):
      self.assertIs(cfg.value, expected)

  def test_cloud_tpu_init(self):
    if not jtu.is_cloud_tpu():
      self.skipTest('Not running on a Cloud TPU VM.')

    # Context manager resets the jax_platforms config to its original value.
    with jtu.global_config_context(jax_platforms=None):
      cloud_tpu_init()
      self.assertEqual(config.jax_platforms.value, 'tpu,cpu')

    with jtu.global_config_context(jax_platforms='platform_A'):
      cloud_tpu_init()
      self.assertEqual(config.jax_platforms.value, 'platform_A')

  def test_trace_context_names(self):
    self.assertLen(config.trace_context_names(), len(config.trace_context()))

  def test_jaxpr_eqn_ctx_names(self):
    self.assertLen(config.jaxpr_eqn_ctx_names(), len(config.jaxpr_eqn_ctx_vals()))

  def test_config_decorator_reentrancy(self):
    cfg = jax_test_bool_config
    self.assertTrue(cfg.value)

    @cfg(False)
    def decorated_func(recurse):
      if recurse:
        decorated_func(False)

    # Call it with recursion
    decorated_func(True)

    # Outside, it should be restored to True
    self.assertTrue(cfg.value)

  def test_is_libtpu_at_least_not_cloud_tpu(self):
    with mock.patch.object(
        cloud_tpu_init_lib, 'running_in_cloud_tpu_vm', False
    ):
      with mock.patch.dict(
          os.environ, {'LIBTPU_VERSION_OVERRIDE': '0.0.1'}, clear=False
      ):
        self.assertTrue(cloud_tpu_init_lib.is_libtpu_at_least('9.9.9'))

  def test_is_libtpu_at_least_version_override(self):
    with (
        mock.patch.object(cloud_tpu_init_lib, 'running_in_cloud_tpu_vm', True),
        mock.patch.dict(
            os.environ,
            {
                'LIBTPU_VERSION_OVERRIDE': '0.0.53',
                'TPU_LIBRARY_PATH': '/tmp/custom_libtpu.so',
            },
            clear=False,
        ),
    ):
      self.assertTrue(cloud_tpu_init_lib.is_libtpu_at_least('0.0.52'))
      self.assertTrue(cloud_tpu_init_lib.is_libtpu_at_least('0.0.53'))
      self.assertFalse(cloud_tpu_init_lib.is_libtpu_at_least('0.0.54'))

  def test_is_libtpu_at_least_custom_path_without_override_assumes_head(self):
    fake_libtpu = types.SimpleNamespace(
        __version__='0.0.50',
        get_library_path=lambda: '/venv/libtpu/libtpu.so',
    )
    with (
        mock.patch.object(cloud_tpu_init_lib, 'running_in_cloud_tpu_vm', True),
        mock.patch.object(
            cloud_tpu_init_lib, 'maybe_import_libtpu', return_value=fake_libtpu
        ),
        mock.patch.object(
            cloud_tpu_init_lib,
            'get_tpu_library_path',
            return_value='/tmp/custom_libtpu.so',
        ),
        mock.patch.dict(os.environ, {}, clear=False),
    ):
      os.environ.pop('LIBTPU_VERSION_OVERRIDE', None)
      self.assertTrue(cloud_tpu_init_lib.is_libtpu_at_least('0.0.55'))

  def test_is_libtpu_at_least_uses_installed_version(self):
    fake_libtpu = types.SimpleNamespace(
        __version__='0.0.54',
        get_library_path=lambda: '/venv/libtpu/libtpu.so',
    )
    with (
        mock.patch.object(cloud_tpu_init_lib, 'running_in_cloud_tpu_vm', True),
        mock.patch.object(
            cloud_tpu_init_lib, 'maybe_import_libtpu', return_value=fake_libtpu
        ),
        mock.patch.object(
            cloud_tpu_init_lib,
            'get_tpu_library_path',
            return_value='/venv/libtpu/libtpu.so',
        ),
        mock.patch.dict(os.environ, {}, clear=False),
    ):
      os.environ.pop('LIBTPU_VERSION_OVERRIDE', None)
      self.assertTrue(cloud_tpu_init_lib.is_libtpu_at_least('0.0.54'))
      self.assertFalse(cloud_tpu_init_lib.is_libtpu_at_least('0.0.55'))


if __name__ == '__main__':
  absltest.main(testLoader=jtu.JaxTestLoader())
