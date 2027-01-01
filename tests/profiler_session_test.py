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

import pathlib
import sys
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax._src import test_util as jtu
import jax.numpy as jnp

_TEST_SESSION_ID = 'my_custom_session_123'

jax.config.parse_flags_with_absl()


@jtu.pytest_mark_if_available('multiaccelerator')
@jtu.thread_unsafe_test_class()
class ProfilerSessionTest(jtu.JaxTestCase):

  def setUp(self):
    if hasattr(sys, '_is_gil_enabled') and not sys._is_gil_enabled():
      self.skipTest(
          'Profiler tests are not thread-safe under Python free threading'
      )

    super().setUp()
    # Ensure that any running profiler is stopped before starting the test.
    # This is in setUp rather than tearDown to defend against previous tests
    # that may have crashed or failed to clean up properly.
    try:
      jax.profiler.stop_trace()
    except RuntimeError:
      pass

  @parameterized.named_parameters(
      dict(testcase_name='without_session_id', session_id=None),
      dict(testcase_name='with_empty_session_id', session_id=''),
      dict(testcase_name='with_custom_session_id', session_id=_TEST_SESSION_ID),
  )
  def test_programmatic_profiling(self, session_id: str | None):
    tmpdir = pathlib.Path(self.create_tempdir())

    options = jax.profiler.ProfileOptions()
    if session_id is not None:
      options.session_id = session_id

    with jax.profiler.trace(tmpdir, profiler_options=options):
      jax.jit(lambda x: x + 1)(jnp.ones((10, 10))).block_until_ready()

    profile_plugin_dir = tmpdir / 'plugins' / 'profile'
    self.assertTrue(profile_plugin_dir.exists(), f'Not found at {profile_plugin_dir}')

    subdirs = [x.name for x in profile_plugin_dir.iterdir() if x.is_dir()]
    self.assertLen(subdirs, 1)

    if session_id is None or not session_id:
      self.assertNotIn(_TEST_SESSION_ID, subdirs)
      self.assertNotIn('', subdirs)
      target_dir = subdirs[0]
    else:
      self.assertIn(session_id, subdirs)
      target_dir = session_id

    session_dir = profile_plugin_dir / target_dir
    pb_files = list(session_dir.glob('*.xplane.pb'))
    self.assertNotEmpty(pb_files, f'No .xplane.pb files found in {session_dir}')

  def test_trace_returns_profile_session_with_log_dir(self):
    tmpdir = pathlib.Path(self.create_tempdir())
    with jax.profiler.trace(tmpdir) as session:
      self.assertIsInstance(session, jax.profiler.ProfileSession)
      self.assertTrue(session.is_running)
      self.assertIsNone(session.profile_data)
      jax.jit(lambda x: x + 1)(jnp.ones((10, 10))).block_until_ready()

    self.assertFalse(session.is_running)
    self.assertIsNotNone(session.profile_data)
    self.assertIsInstance(session.profile_data, jax.profiler.ProfileData)
    plane_names = [plane.name for plane in session.profile_data.planes]
    self.assertIn('/host:CPU', plane_names)
    if jtu.test_device_matches(['tpu']):
      self.assertTrue(
          any(name.startswith('/device:TPU') for name in plane_names)
      )
    cpu_plane = session.profile_data.find_plane_with_name('/host:CPU')
    self.assertIsNotNone(cpu_plane)
    self.assertEqual(cpu_plane.name, '/host:CPU')

  def test_trace_in_memory_without_log_dir(self):
    with jax.profiler.trace() as session:
      self.assertIsInstance(session, jax.profiler.ProfileSession)
      self.assertTrue(session.is_running)
      self.assertIsNone(session.profile_data)
      jax.jit(lambda x: x + 1)(jnp.ones((10, 10))).block_until_ready()

    self.assertFalse(session.is_running)
    self.assertIsNotNone(session.profile_data)
    plane_names = [plane.name for plane in session.profile_data.planes]
    self.assertIn('/host:CPU', plane_names)
    if jtu.test_device_matches(['tpu']):
      self.assertTrue(
          any(name.startswith('/device:TPU') for name in plane_names)
      )
    cpu_plane = session.profile_data.find_plane_with_name('/host:CPU')
    self.assertIsNotNone(cpu_plane)
    lines = list(cpu_plane.lines)
    self.assertNotEmpty(lines)

  def test_profile_session_explicit_start_stop(self):
    session = jax.profiler.ProfileSession()
    session.start()
    self.assertTrue(session.is_running)
    jax.jit(lambda x: x + 1)(jnp.ones((10, 10))).block_until_ready()
    profile_data = session.stop()
    self.assertFalse(session.is_running)
    self.assertIsNotNone(profile_data)
    self.assertIs(profile_data, session.profile_data)
    self.assertIsNotNone(session.profile_data.find_plane_with_name('/host:CPU'))

  def test_start_and_stop_trace_return_values(self):
    tmpdir = pathlib.Path(self.create_tempdir())
    session = jax.profiler.start_trace(tmpdir)
    self.assertIsInstance(session, jax.profiler.ProfileSession)
    self.assertTrue(session.is_running)
    jax.jit(lambda x: x + 1)(jnp.ones((10, 10))).block_until_ready()
    profile_data = jax.profiler.stop_trace()
    self.assertIsNotNone(profile_data)
    self.assertIsInstance(profile_data, jax.profiler.ProfileData)
    self.assertIs(profile_data, session.profile_data)
    self.assertFalse(session.is_running)
    cpu_plane = profile_data.find_plane_with_name('/host:CPU')
    self.assertIsNotNone(cpu_plane)
    self.assertNotEmpty(list(cpu_plane.lines))

  def test_start_and_stop_trace_with_log_dir(self):
    tmpdir = pathlib.Path(self.create_tempdir())
    # Ensure start_trace + stop_trace preserves custom
    # ProfileOptions.session_id rather than exporting to a timestamp directory.
    options = jax.profiler.ProfileOptions()
    options.session_id = _TEST_SESSION_ID
    session = jax.profiler.start_trace(tmpdir, profiler_options=options)
    self.assertIsInstance(session, jax.profiler.ProfileSession)
    self.assertTrue(session.is_running)
    jax.jit(lambda x: x + 1)(jnp.ones((10, 10))).block_until_ready()
    profile_data = jax.profiler.stop_trace()
    self.assertIsNotNone(profile_data)
    self.assertIsInstance(profile_data, jax.profiler.ProfileData)
    self.assertIs(profile_data, session.profile_data)
    self.assertFalse(session.is_running)
    cpu_plane = profile_data.find_plane_with_name('/host:CPU')
    self.assertIsNotNone(cpu_plane)
    self.assertNotEmpty(list(cpu_plane.lines))
    session_dir = tmpdir / 'plugins' / 'profile' / _TEST_SESSION_ID
    self.assertTrue(session_dir.exists())
    pb_files = list(session_dir.glob('*.xplane.pb'))
    self.assertNotEmpty(pb_files)

  def test_start_trace_stopped_via_session_stop(self):
    tmpdir = pathlib.Path(self.create_tempdir())
    options = jax.profiler.ProfileOptions()
    options.session_id = _TEST_SESSION_ID
    session = jax.profiler.start_trace(tmpdir, profiler_options=options)
    self.assertIsNotNone(session)
    self.assertEqual(session.log_dir, str(tmpdir))
    jax.jit(lambda x: x + 1)(jnp.ones((10, 10))).block_until_ready()
    profile_data = session.stop()
    self.assertIsNotNone(profile_data)
    self.assertFalse(session.is_running)
    session_dir = tmpdir / 'plugins' / 'profile' / _TEST_SESSION_ID
    self.assertTrue(session_dir.exists())
    pb_files = list(session_dir.glob('*.xplane.pb'))
    self.assertNotEmpty(pb_files)

  def test_profile_session_explicit_export(self):
    tmpdir = pathlib.Path(self.create_tempdir())
    session = jax.profiler.ProfileSession()
    with self.assertRaises(RuntimeError):
      session.export_profile_data(tmpdir)

    session.start()
    with self.assertRaises(RuntimeError):
      session.export_profile_data(tmpdir)

    jax.jit(lambda x: x + 1)(jnp.ones((10, 10))).block_until_ready()
    session.stop()

    session.export_profile_data(tmpdir)
    profile_plugin_dir = tmpdir / 'plugins' / 'profile'
    self.assertTrue(profile_plugin_dir.exists())
    pb_files = list(profile_plugin_dir.rglob('*.xplane.pb'))
    self.assertNotEmpty(pb_files)

  def test_jax_profiler_export_function(self):
    tmpdir1 = pathlib.Path(self.create_tempdir())
    tmpdir2 = pathlib.Path(self.create_tempdir())

    # Ensure exporting either ProfileSession or ProfileData directly
    # preserves custom ProfileOptions.session_id.
    options = jax.profiler.ProfileOptions()
    options.session_id = _TEST_SESSION_ID
    with jax.profiler.trace(profiler_options=options) as session:
      jax.jit(lambda x: x + 1)(jnp.ones((10, 10))).block_until_ready()

    # Export using ProfileSession
    jax.profiler.export_profile_data(session, tmpdir1)
    pb_files1 = list(
        (tmpdir1 / 'plugins' / 'profile' / _TEST_SESSION_ID).glob('*.xplane.pb')
    )
    self.assertNotEmpty(pb_files1)

    # Export using ProfileData directly
    jax.profiler.export_profile_data(session.profile_data, tmpdir2)
    pb_files2 = list(
        (tmpdir2 / 'plugins' / 'profile' / _TEST_SESSION_ID).glob('*.xplane.pb')
    )
    self.assertNotEmpty(pb_files2)

  def test_stop_resets_state_when_stop_raises(self):
    """ProfileSession.stop() clears global state on error so a retry works."""
    fake_raw = mock.MagicMock()
    fake_raw.stop_and_get_profile_data.side_effect = RuntimeError('stop boom')
    with mock.patch.object(
        jax._src.profiler._profiler, 'ProfilerSession', return_value=fake_raw
    ):
      session = jax.profiler.ProfileSession()
      session.start()
      with self.assertRaisesRegex(RuntimeError, 'stop boom'):
        session.stop()
      self.assertFalse(session.is_running)
      self.assertIsNone(jax._src.profiler._profile_state.session)

      fake_raw.stop_and_get_profile_data.side_effect = None
      fake_raw.stop_and_get_profile_data.return_value = mock.MagicMock()
      next_session = jax.profiler.ProfileSession()
      next_session.start()
      next_session.stop()

  def test_stop_and_get_fdo_profile_resets_state_on_error(self):
    """stop_and_get_fdo_profile() clears global state when stop fails."""
    fake_raw = mock.MagicMock()
    fake_raw.stop.side_effect = RuntimeError('fdo boom')
    with mock.patch.object(
        jax._src.profiler._profiler, 'ProfilerSession', return_value=fake_raw
    ):
      session = jax.profiler.ProfileSession()
      session.start()
      with self.assertRaisesRegex(RuntimeError, 'fdo boom'):
        jax._src.profiler.stop_and_get_fdo_profile()
      self.assertFalse(session.is_running)
      self.assertIsNone(jax._src.profiler._profile_state.session)

  def test_pgle_profiler_trace_clears_session_on_error(self):
    """PGLEProfiler.trace() clears current_session when stop fails."""
    fake_raw = mock.MagicMock()
    fake_raw.stop.side_effect = RuntimeError('pgle boom')
    runner = jax._src.profiler.PGLEProfiler(retries=2, percentile=90)
    with mock.patch.object(
        jax._src.profiler._profiler, 'ProfilerSession', return_value=fake_raw
    ):
      with self.assertRaisesRegex(RuntimeError, 'pgle boom'):
        with jax._src.profiler.PGLEProfiler.trace(runner):
          self.assertTrue(runner.is_running())
    self.assertFalse(runner.is_running())
    self.assertIsNone(runner.current_session)

  def test_trace_early_stop_and_get_fdo_profile(self):
    tmpdir = pathlib.Path(self.create_tempdir())
    with jax.profiler.trace(tmpdir) as session:
      jax.jit(lambda x: x + 1)(jnp.ones((10, 10))).block_until_ready()
      fdo_profile = jax._src.profiler.stop_and_get_fdo_profile()
    self.assertIsNotNone(fdo_profile)
    self.assertIsNone(session.profile_data)


if __name__ == '__main__':
  absltest.main(testLoader=jtu.JaxTestLoader())
