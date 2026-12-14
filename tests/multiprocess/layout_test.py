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

"""Multihost tests for jax.experimental.layout."""

import math

from absl.testing import parameterized
import jax
from jax._src import test_multiprocess as jt_multiprocess
from jax._src import test_util as jtu
from jax.experimental.layout import Format, Layout
from jax.sharding import PartitionSpec as P
import numpy as np


class LayoutTestMultiHost(jt_multiprocess.MultiProcessTest):

  def _check_make_array_from_process_local_data(
      self, layout, memory_kind, expected_memory_space, infer_shape):
    mesh = jtu.create_mesh((jax.device_count(),), ("x",), iota_order=True)
    sharding = jax.sharding.NamedSharding(mesh, P("x"), memory_kind=memory_kind)
    target_format = Format(layout, sharding)

    rows_per_device = 256
    local_shape = (rows_per_device * jax.local_device_count(), 16)
    global_shape = (rows_per_device * jax.device_count(), 16)
    local_size = math.prod(local_shape)
    offset = jax.process_index() * local_size
    local_data = np.arange(
        offset, offset + local_size, dtype=np.float32).reshape(local_shape)

    out = jax.make_array_from_process_local_data(
        target_format, local_data, None if infer_shape else global_shape)
    self.assertEqual(out.shape, global_shape)
    self.assertEqual(out.format, target_format)
    self.assertEqual(out.sharding.memory_kind, memory_kind)
    self.assertEqual(out.aval.memory_space, expected_memory_space)
    expected_shards = np.split(local_data, jax.local_device_count())
    self.assertLen(out.addressable_shards, jax.local_device_count())
    for shard, expected in zip(
        out.addressable_shards, expected_shards, strict=True):
      np.testing.assert_array_equal(np.asarray(shard.data), expected)

  @parameterized.named_parameters(
      ("device_inferred", "device", jax.memory.Space.Device, True),
      ("device_explicit", "device", jax.memory.Space.Device, False),
      ("pinned_host_inferred", "pinned_host", jax.memory.Space.Host, True),
      ("pinned_host_explicit", "pinned_host", jax.memory.Space.Host, False),
  )
  @jtu.run_on_devices("tpu", "gpu")
  def test_make_array_from_process_local_data_format(
      self, memory_kind, expected_memory_space, infer_shape):
    tiling = ((8, 128),) if jtu.test_device_matches(["tpu"]) else ()
    layout = Layout(major_to_minor=(1, 0), tiling=tiling)
    self._check_make_array_from_process_local_data(
        layout, memory_kind, expected_memory_space, infer_shape)

  @parameterized.named_parameters(
      ("inferred_shape", True),
      ("explicit_shape", False),
  )
  @jtu.run_on_devices("tpu")
  def test_make_array_from_process_local_data_linear_pinned_host(
      self, infer_shape):
    layout = Layout(major_to_minor=(1, 0), tiling=((1,),))
    self._check_make_array_from_process_local_data(
        layout, "pinned_host", jax.memory.Space.Host, infer_shape)


if __name__ == "__main__":
  jt_multiprocess.main()
