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

  @parameterized.named_parameters(
      ("inferred_shape", True),
      ("explicit_shape", False),
  )
  @jtu.skip_on_devices("cpu")
  def test_make_array_from_process_local_data_format(self, infer_shape):
    self.assertGreater(jax.process_count(), 1)
    devices = jax.devices()
    mesh = jtu.create_mesh((len(devices),), ("x",), iota_order=True)
    device_sharding = jax.sharding.NamedSharding(mesh, P("x"))
    expected_global_shape = (256 * len(devices), 16)
    global_data = np.arange(
        math.prod(expected_global_shape), dtype=np.float32
    ).reshape(expected_global_shape)
    addressable_indices = sorted(
        device_sharding.addressable_devices_indices_map(
            expected_global_shape
        ).values(),
        key=lambda idx: idx[0].start or 0,
    )
    local_data = np.concatenate(
        [global_data[idx] for idx in addressable_indices], axis=0
    )
    self.assertNotEqual(local_data.shape[0], expected_global_shape[0])
    global_shape = None if infer_shape else expected_global_shape

    is_tpu = jtu.test_device_matches(["tpu"])
    tiling = ((8, 128),) if is_tpu else ()
    custom_dll = Layout(major_to_minor=(1, 0), tiling=tiling)
    target_formats = [Format(custom_dll, device_sharding)]
    if jtu.test_device_matches(["tpu", "gpu"]):
      host_sharding = jax.sharding.NamedSharding(
          mesh, P("x"), memory_kind="pinned_host"
      )
      target_formats.append(Format(custom_dll, host_sharding))
      if is_tpu:
        linear_dll = Layout(major_to_minor=(1, 0), tiling=((1,),))
        target_formats.append(Format(linear_dll, host_sharding))

    for target_format in target_formats:
      out = jax.make_array_from_process_local_data(
          target_format, local_data, global_shape
      )
      self.assertEqual(out.shape, expected_global_shape)
      self.assertEqual(out.format, target_format)
      if target_format.sharding.memory_kind == "pinned_host":
        self.assertEqual(out.sharding.memory_kind, "pinned_host")
        self.assertEqual(out.aval.memory_space, jax.memory.Space.Host)
      self.assertLen(out.addressable_shards, jax.local_device_count())
      for shard in out.addressable_shards:
        np.testing.assert_array_equal(
            np.asarray(shard.data), global_data[shard.index]
        )


if __name__ == "__main__":
  jt_multiprocess.main()
