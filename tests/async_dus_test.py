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

from absl.testing import absltest
import jax
from jax._src import test_util as jtu
from jax._src.lax import slicing
from jax.experimental.overlap import program_order
import jax.numpy as jnp

jax.config.parse_flags_with_absl()


def _lower_tpu(fn, *args):
  # Lowering is registered for TPU only; target TPU ahead of time so
  # test_lowering runs on non TPU backends (CPU/GPU) without a TPU device.
  return jax.jit(fn).trace(*args).lower(lowering_platforms=('tpu',))


def _tpu_hlo(jitted_fn, *args):
  return jitted_fn.lower(*args).compile().as_text()


class AsyncDusTest(jtu.JaxTestCase):

  def _skip_unless_tpu_v4(self):
    # TPU v2/v3 lack the local HBM to HBM and VMEM to HBM DMA support required
    # by XLA:TPU's async dynamic update slice emitter.
    if not jtu.is_device_tpu_at_least(4):
      self.skipTest('Async DUS requires TPU v4+')

  def test_lowering(self):
    """Verifies StableHLO custom calls and HLO async start/done lowering."""

    def f(operand, update, idx):
      # Match the traced int32 index dtype when jax_enable_x64 is enabled.
      zero = jnp.int32(0)
      return slicing.dynamic_update_slice_async_start(
          operand, update, (idx, zero, zero)
      ).done()

    operand = jnp.zeros((8, 8, 128), jnp.float32)
    update = jnp.ones((2, 8, 128), jnp.float32)
    lowered = _lower_tpu(f, operand, update, jnp.int32(3))

    stablehlo = lowered.as_text()
    self.assertIn('xla.async_dynamic_update_slice_start', stablehlo)
    self.assertIn('xla.async_dynamic_update_slice_done', stablehlo)

    # Confirm MHLO to HLO export rewrites both custom calls into HLO async ops
    # with in place aliasing from operand 0 to the async bundle output.
    hlo = lowered.compiler_ir('hlo').as_hlo_text()
    self.assertIn('dynamic-update-slice-start', hlo)
    self.assertIn('dynamic-update-slice-done', hlo)
    self.assertIn('output_to_operand_aliasing={{1}: (0, {})}', hlo)
    self.assertNotIn('xla.async_dynamic_update_slice', hlo)

  @jtu.run_on_devices('tpu')
  def test_matches_sync_dus(self):
    """Verifies numeric parity against synchronous dynamic_update_slice."""
    self._skip_unless_tpu_v4()
    operand = jnp.arange(8 * 8 * 128, dtype=jnp.float32).reshape(8, 8, 128)
    update = jnp.arange(2 * 8 * 128, dtype=jnp.float32).reshape(2, 8, 128) + 100

    # Exercise both the future .done() method and the standalone done function
    # with a dynamic runtime start index.
    @jax.jit
    def f_async(o, u, idx):
      zero = jnp.int32(0)
      return slicing.dynamic_update_slice_async_start(
          o, u, (idx, zero, zero)
      ).done()

    @jax.jit
    def f_async_fn(o, u, idx):
      zero = jnp.int32(0)
      return slicing.dynamic_update_slice_async_done(
          slicing.dynamic_update_slice_async_start(o, u, (idx, zero, zero))
      )

    expected = jax.lax.dynamic_update_slice(operand, update, (3, 0, 0))
    self.assertArraysEqual(f_async(operand, update, jnp.int32(3)), expected)
    self.assertArraysEqual(f_async_fn(operand, update, jnp.int32(3)), expected)

  @jtu.run_on_devices('tpu')
  def test_overlap_with_program_order(self):
    """Verifies program_order keeps independent compute between start and done."""
    self._skip_unless_tpu_v4()

    @jax.jit
    def f(operand, update, x, y):
      @program_order(enforce=True)
      def body():
        fut = slicing.dynamic_update_slice_async_start(
            operand, update, (3, 0, 0)
        )
        z = x @ y
        return fut.done(), z

      return body()

    operand = jnp.zeros((8, 8, 128), jnp.float32)
    update = jnp.ones((2, 8, 128), jnp.float32)
    x = jnp.ones((256, 256), jnp.float32)
    y = jnp.full((256, 256), 2.0, jnp.float32)

    # Inspect the computation block containing the async pair to confirm the
    # matmul (lowered to dot or fusion) stays scheduled between start and done.
    compiled = _tpu_hlo(f, operand, update, x, y)
    blocks = [
        b for b in compiled.split('\n\n') if ' dynamic-update-slice-start(' in b
    ]
    self.assertLen(blocks, 1, f'Expected async DUS block in HLO:\n{compiled}')
    lines = [line.strip() for line in blocks[0].splitlines() if line.strip()]
    start = next(
        i for i, l in enumerate(lines) if ' dynamic-update-slice-start(' in l
    )
    done = next(
        (i for i, l in enumerate(lines) if ' dynamic-update-slice-done(' in l),
        None,
    )
    self.assertIsNotNone(done, f'Missing async done in block:\n{blocks[0]}')
    self.assertLess(start, done)
    self.assertTrue(
        any(' dot(' in l or ' fusion(' in l for l in lines[start + 1 : done]),
        f'Expected compute between start and done:\n{blocks[0]}',
    )

    out, z = f(operand, update, x, y)
    self.assertArraysEqual(
        out, jax.lax.dynamic_update_slice(operand, update, (3, 0, 0))
    )
    self.assertArraysEqual(z, x @ y)


if __name__ == '__main__':
  absltest.main(testLoader=jtu.JaxTestLoader())
