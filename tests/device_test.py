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

import gc
import threading

from absl.testing import absltest
import jax
from jax._src.lib import _jax
from jax._src.lib import jaxlib_extension_version
from jax._src import test_util as jtu
from jax._src.lib import xla_client as xc

jax.config.parse_flags_with_absl()


class DeviceTest(jtu.JaxTestCase):

  def test_uninitialized_device_list(self):
    dl = _jax.DeviceList.__new__(_jax.DeviceList)
    with self.assertRaises(TypeError):
      _ = dl.addressable_device_list
    with self.assertRaises(TypeError):
      _ = dl.memory_kinds
    with self.assertRaises(TypeError):
      _ = dl.default_memory_kind

  def test_uninitialized_device_gc_clear(self):
    dev = _jax.Device.__new__(_jax.Device)
    cycle = [dev]
    cycle.append(cycle)
    del dev, cycle
    gc.collect()

  def test_repr(self):
    device = jax.devices()[0]

    if jtu.is_device_cuda():
      self.assertEqual(device.platform, 'gpu')
      self.assertEqual(repr(device), 'CudaDevice(id=0)')
    elif jtu.is_device_rocm():
      self.assertEqual(device.platform, 'gpu')
      self.assertEqual(repr(device), 'RocmDevice(id=0)')
    elif jtu.test_device_matches(['tpu']):
      self.assertEqual(device.platform, 'tpu')
      self.assertEqual(
          repr(device),
          'TpuDevice(id=0, process_index=0, coords=(0,0,0), core_on_chip=0)',
      )
    elif jtu.is_device_oneapi():
      self.assertEqual(device.platform, 'gpu')
      self.assertEqual(repr(device), 'OneapiDevice(id=0)')
    elif jtu.test_device_matches(['cpu']):
      self.assertEqual(device.platform, 'cpu')
      self.assertEqual(repr(device), 'CpuDevice(id=0)')

  def test_str(self):
    device = jax.devices()[0]

    if jtu.is_device_cuda():
      self.assertEqual(str(device), 'cuda:0')
    elif jtu.is_device_rocm():
      self.assertEqual(str(device), 'rocm:0')
    elif jtu.test_device_matches(['tpu']):
      self.assertEqual(str(device), 'TPU_0(process=0,(0,0,0,0))')
    elif jtu.test_device_matches(['oneapi']):
      self.assertEqual(str(device), 'oneapi:0')
    elif jtu.test_device_matches(['cpu']):
      self.assertEqual(str(device), 'cpu:0')

  def test_empty_device_list_is_fully_addressable(self):
    dl = xc.DeviceList(())
    self.assertLen(dl, 0)
    self.assertEqual(dl.process_indices, set())
    self.assertTrue(dl.is_fully_addressable)
    self.assertEqual(dl.addressable_device_list, dl)

  def test_device_list_is_fully_addressable(self):
    self.assertTrue(
        xc.DeviceList(tuple(jax.local_devices())).is_fully_addressable
    )

    class FakeClient:

      def __init__(self, pid):
        self._pid = pid

      def process_index(self):
        return self._pid

    class FakeDevice:

      def __init__(self, client, pid):
        self.client = client
        self.process_index = pid

    c0, c2 = FakeClient(0), FakeClient(2)
    self.assertTrue(
        xc.DeviceList(
            (FakeDevice(c0, 0), FakeDevice(c0, 0))
        ).is_fully_addressable
    )
    self.assertTrue(
        xc.DeviceList(
            (FakeDevice(c2, 2), FakeDevice(c2, 2))
        ).is_fully_addressable
    )
    self.assertFalse(
        xc.DeviceList(
            (FakeDevice(c0, 1), FakeDevice(c0, 1))
        ).is_fully_addressable
    )
    for pids in ((0, 1), (1, 0)):
      dl = xc.DeviceList(tuple(FakeDevice(c0, p) for p in pids))
      self.assertFalse(dl.is_fully_addressable)
      self.assertEqual(dl.process_indices, {0, 1})

    if jaxlib_extension_version >= 540:

      class UnreachedDevice:
        client = c0

        @property
        def process_index(self):
          raise AssertionError('expected short-circuit before trailing device')

      self.assertFalse(
          xc.DeviceList(
              (FakeDevice(c0, 0), FakeDevice(c0, 1), UnreachedDevice())
          ).is_fully_addressable
      )
      d0, d2_local, d2_remote = (
          FakeDevice(c0, 0),
          FakeDevice(c2, 2),
          FakeDevice(c2, 0),
      )
      dl_mixed_local = xc.DeviceList((d0, d2_local))
      self.assertTrue(dl_mixed_local.is_fully_addressable)
      self.assertIs(dl_mixed_local.addressable_device_list, dl_mixed_local)
      self.assertEqual(dl_mixed_local.process_indices, {0, 2})
      dl_mixed_remote = xc.DeviceList((d0, d2_remote))
      self.assertFalse(dl_mixed_remote.is_fully_addressable)
      self.assertEqual(tuple(dl_mixed_remote.addressable_device_list), (d0,))

    if jaxlib_extension_version >= 537:
      entered, proceed = threading.Event(), threading.Event()
      block = True

      class BlockingDevice:
        client = c0

        def __init__(self, pid):
          self._pid = pid

        @property
        def process_index(self):
          nonlocal block
          if self._pid == 1 and block:
            block = False
            entered.set()
            proceed.wait()
          return self._pid

      dl = xc.DeviceList((BlockingDevice(0), BlockingDevice(1)))
      results = []
      t = threading.Thread(
          target=lambda: results.append(dl.is_fully_addressable)
      )
      t.start()
      self.assertTrue(entered.wait(timeout=5.0))
      try:
        self.assertFalse(dl.is_fully_addressable)
      finally:
        proceed.set()
        t.join()
      self.assertEqual(results, [False])

  @absltest.skipIf(
      jaxlib_extension_version < 537,
      'Requires jaxlib_extension_version >= 537',
  )
  def test_duck_typed_device_list_concurrent_process_indices(self):
    entered = threading.Event()
    proceed = threading.Event()
    block = True

    class FakeDevice:
      client = jax.devices()[0].client

      def __init__(self, pid):
        self.pid = pid

      @property
      def process_index(self):
        nonlocal block
        if self.pid == 1 and block:
          block = False
          entered.set()
          proceed.wait()
        return self.pid

    dl = xc.DeviceList((FakeDevice(0), FakeDevice(1)))
    t = threading.Thread(target=lambda: dl.process_indices)
    t.start()
    self.assertTrue(entered.wait(timeout=5.0))
    try:
      self.assertEqual(dl.process_indices, {0, 1})
      self.assertFalse(dl.is_fully_addressable)
    finally:
      proceed.set()
      t.join()

  @jtu.ignore_warning(
      category=RuntimeWarning,
      message='nanobind: attempted to access an uninitialized instance',
  )
  def test_device_list_from_tuple(self):
    devs = tuple(jax.devices())
    dl = xc.DeviceList(devs)
    self.assertEqual(tuple(dl), devs)

    class TupleSubclass(tuple):
      pass

    dl_sub = xc.DeviceList(TupleSubclass(devs))
    self.assertEqual(tuple(dl_sub), devs)

    # Non-PyDevice elements (including None and duck-typed objects) fall back.
    dl_none = xc.DeviceList((None,))
    self.assertEqual(tuple(dl_none), (None,))

    duck = object()
    dl_mixed = xc.DeviceList((devs[0], duck))
    self.assertEqual(tuple(dl_mixed), (devs[0], duck))

    if jaxlib_extension_version >= 538:
      uninit_dev = _jax.Device.__new__(_jax.Device)
      dl_uninit = xc.DeviceList((uninit_dev,))
      self.assertEqual(tuple(dl_uninit), (uninit_dev,))

      class SubDevice(_jax.Device):
        pass

      uninit_sub = SubDevice.__new__(SubDevice)
      dl_uninit_sub = xc.DeviceList((uninit_sub,))
      self.assertEqual(tuple(dl_uninit_sub), (uninit_sub,))


if __name__ == '__main__':
  absltest.main(testLoader=jtu.JaxTestLoader())
