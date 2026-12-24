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

"""Tests for the Pallas TPU matmul kernel."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import random
from jax._src import test_util as jtu
from jax.experimental.pallas.ops.tpu import matmul
import jax.numpy as jnp
import numpy as np

jax.config.parse_flags_with_absl()


@jtu.with_config(jax_numpy_dtype_promotion="standard")
class PallasTpuMatmulTest(jtu.JaxTestCase):

  def setUp(self):
    if not jtu.is_device_tpu_at_least(4):
      self.skipTest("Only supports TPU generation 4 or above")
    super().setUp()

  @parameterized.product(
      shape_cfg=(
          (512, 512, 512, (128, 128), 128),
          (1024, 1024, 1024, (256, 256), 256),
          (1024, 512, 256, (256, 256), 256),
          (2048, 2048, 2048, (256, 256), 256),
          (768, 512, 768, (256, 256), 256),
      ),
      dtype=(jnp.bfloat16, jnp.float32),
  )
  def test_matmul_widened_tiles(self, shape_cfg, dtype):
    m, k, n, block_shape, block_k = shape_cfg
    k1, k2 = random.split(random.key(0), 2)
    scale = jnp.asarray(1.0 / np.sqrt(k), dtype=dtype)
    x = random.normal(k1, (m, k), dtype=dtype) * scale
    y = random.normal(k2, (k, n), dtype=dtype) * scale
    out = matmul.matmul(x, y, block_shape=block_shape, block_k=block_k)
    ref = jnp.dot(x, y, preferred_element_type=jnp.float32).astype(dtype)
    atol = 2e-2 if dtype == jnp.bfloat16 else 1e-2
    rtol = 2e-2 if dtype == jnp.bfloat16 else 1e-2
    self.assertAllClose(out, ref, atol=atol, rtol=rtol)


if __name__ == "__main__":
  absltest.main(testLoader=jtu.JaxTestLoader())
