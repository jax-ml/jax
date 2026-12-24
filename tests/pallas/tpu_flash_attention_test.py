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

"""Tests for the Pallas TPU FlashAttention kernel."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import random
from jax._src import test_util as jtu
from jax.experimental.pallas.ops.tpu import flash_attention
import jax.numpy as jnp
import numpy as np

jax.config.parse_flags_with_absl()


@jtu.with_config(jax_numpy_dtype_promotion="standard")
class FlashAttentionTest(jtu.JaxTestCase):

  def setUp(self):
    if not jtu.is_device_tpu_at_least(4):
      self.skipTest("Only supports TPU generation 4 or above")
    super().setUp()

  @parameterized.product(
      batch_size=(1, 2, 4),
      seq_lens=((512, 512), (1024, 1024), (1024, 512), (384, 384)),
      d_model=(128, 256),
      dtype=(jnp.bfloat16, jnp.float32),
      causal=(False, True),
  )
  def test_flash_attention_default_blocks_fwd_and_bwd(
      self, batch_size, seq_lens, d_model, dtype, causal
  ):
    q_seq_len, kv_seq_len = seq_lens
    num_heads = 2
    sm_scale = float(1.0 / np.sqrt(d_model))
    k1, k2, k3, k4 = random.split(random.key(0), 4)
    q = random.normal(k1, (batch_size, num_heads, q_seq_len, d_model), dtype)
    k = random.normal(k2, (batch_size, num_heads, kv_seq_len, d_model), dtype)
    v = random.normal(k3, (batch_size, num_heads, kv_seq_len, d_model), dtype)
    do = random.normal(k4, (batch_size, num_heads, q_seq_len, d_model), dtype)

    out, vjp_fn = jax.vjp(
        lambda q_, k_, v_: flash_attention.flash_attention(
            q_, k_, v_, causal=causal, sm_scale=sm_scale
        ),
        q,
        k,
        v,
    )
    dq, dk, dv = vjp_fn(do)

    out_ref, vjp_ref = jax.vjp(
        lambda q_, k_, v_: flash_attention.mha_reference_no_custom_vjp(
            q_, k_, v_, ab=None, segment_ids=None, causal=causal, sm_scale=sm_scale
        ),
        q.astype(jnp.float32),
        k.astype(jnp.float32),
        v.astype(jnp.float32),
    )
    dq_ref, dk_ref, dv_ref = vjp_ref(do.astype(jnp.float32))

    atol = 3e-2 if dtype == jnp.bfloat16 else 2e-2
    rtol = 3e-2 if dtype == jnp.bfloat16 else 2e-2
    self.assertAllClose(out.astype(jnp.float32), out_ref, atol=atol, rtol=rtol)
    bwd_atol = 1.5e-1 if dtype == jnp.bfloat16 else 5e-2
    bwd_rtol = 5e-2 if dtype == jnp.bfloat16 else 3e-2
    self.assertAllClose(dq.astype(jnp.float32), dq_ref, atol=bwd_atol, rtol=bwd_rtol)
    self.assertAllClose(dk.astype(jnp.float32), dk_ref, atol=bwd_atol, rtol=bwd_rtol)
    self.assertAllClose(dv.astype(jnp.float32), dv_ref, atol=bwd_atol, rtol=bwd_rtol)

  def test_flash_attention_causal_with_bias_and_segments(self):
    batch_size, num_heads, seq_len, d_model = 2, 2, 1024, 128
    sm_scale = float(1.0 / np.sqrt(d_model))
    k1, k2, k3, k4, k5 = random.split(random.key(7), 5)
    q = random.normal(k1, (batch_size, num_heads, seq_len, d_model), jnp.bfloat16)
    k = random.normal(k2, (batch_size, num_heads, seq_len, d_model), jnp.bfloat16)
    v = random.normal(k3, (batch_size, num_heads, seq_len, d_model), jnp.bfloat16)
    ab = random.normal(k4, (batch_size, num_heads, seq_len, seq_len), jnp.float32) * 0.1
    do = random.normal(k5, (batch_size, num_heads, seq_len, d_model), jnp.bfloat16)
    seg = jnp.broadcast_to(
        (jnp.arange(seq_len) >= seq_len // 2).astype(jnp.int32)[None, :],
        (batch_size, seq_len),
    )
    segment_ids = flash_attention.SegmentIds(q=seg, kv=seg)

    out, vjp_fn = jax.vjp(
        lambda q_, k_, v_, ab_: flash_attention.flash_attention(
            q_, k_, v_, ab=ab_, segment_ids=segment_ids, causal=True, sm_scale=sm_scale
        ),
        q,
        k,
        v,
        ab,
    )
    dq, dk, dv, dab = vjp_fn(do)
    out_ref, vjp_ref = jax.vjp(
        lambda q_, k_, v_, ab_: flash_attention.mha_reference_no_custom_vjp(
            q_, k_, v_, ab=ab_, segment_ids=segment_ids, causal=True, sm_scale=sm_scale
        ),
        q.astype(jnp.float32),
        k.astype(jnp.float32),
        v.astype(jnp.float32),
        ab,
    )
    dq_ref, dk_ref, dv_ref, dab_ref = vjp_ref(do.astype(jnp.float32))
    self.assertAllClose(out.astype(jnp.float32), out_ref, atol=3e-2, rtol=3e-2)
    self.assertAllClose(dq.astype(jnp.float32), dq_ref, atol=1.5e-1, rtol=5e-2)
    self.assertAllClose(dk.astype(jnp.float32), dk_ref, atol=1.5e-1, rtol=5e-2)
    self.assertAllClose(dv.astype(jnp.float32), dv_ref, atol=1.5e-1, rtol=5e-2)
    self.assertAllClose(dab.astype(jnp.float32), dab_ref, atol=1.5e-1, rtol=5e-2)


if __name__ == "__main__":
  absltest.main(testLoader=jtu.JaxTestLoader())
