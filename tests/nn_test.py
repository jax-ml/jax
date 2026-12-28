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

import collections
from functools import partial
import itertools
import unittest

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import nn
from jax import random
from jax._src import ad_checkpoint
from jax._src import config
from jax._src import core
from jax._src import dtypes as _dtypes
from jax._src import test_util as jtu
from jax._src.cudnn.scaled_matmul_stablehlo import (
    quantize,
)
import jax.numpy as jnp
from jax.test_util import check_grads
import numpy as np
import scipy.stats

config.parse_flags_with_absl()

def _check_cudnn_backend(fn, *args, **kwargs):
  lowered = jax.jit(fn).lower(*args, **kwargs)
  hlo = lowered.as_text('stablehlo', debug_info=True)
  return '__cudnn$fmha' in hlo

_cudnn_dbias_error = 'cuDNN only supports bias gradient'

def quantize_to_qtype(x, q_dtype, compute_dtype, scale):
  # Explicitly cast the max values to the compute dtype to avoid unnecessary
  # casting to FP32 during the subsequent math operations."
  assert q_dtype in (jnp.float8_e4m3fn, jnp.float4_e2m1fn)
  dtype_max = jnp.finfo(q_dtype).max.astype(compute_dtype)
  scaled_x = x / jnp.broadcast_to(
      jnp.asarray(scale, dtype=compute_dtype), x.shape
  )
  clipped_x = jnp.clip(scaled_x, -dtype_max, dtype_max)
  return clipped_x.astype(q_dtype)

def quantize_dequantize(x, q_dtype, scale, compute_dtype):
  qx = quantize_to_qtype(x, q_dtype, compute_dtype, scale)
  out = qx.astype(x.dtype) * jnp.broadcast_to(
      jnp.asarray(scale, dtype=x.dtype), qx.shape
  )
  return out

def _generate_quantized_tensors(
    batch, lhs_non_contract, contract, rhs_non_contract,
    configs, dtype=jnp.float32,
  ):
  cast_to_representable = partial(
      quantize_dequantize,
      scale=jnp.ones((1,)),
      compute_dtype=dtype,
  )

  k1, k2 = jax.random.split(jax.random.key(123), 2)

  a = cast_to_representable(
      jax.random.uniform(
          k1, (batch, lhs_non_contract, contract), minval=-1.0, dtype=dtype
      ),
      configs[0].data_type,
  )
  b = cast_to_representable(
      jax.random.uniform(
          k2, (batch, rhs_non_contract, contract), minval=-1.0, dtype=dtype
      ),
      configs[1].data_type,
  )

  a_q, a_scales = quantize(a, configs[0])
  b_q, b_scales = quantize(b, configs[1])

  return a, b, a_q, b_q, a_scales, b_scales

def create_mx_configs(mode):
  return [nn.get_scaled_dot_general_config(mode) for _ in range(3)]


@jtu.with_config(jax_legacy_prng_key="allow",
                 jax_numpy_dtype_promotion="standard")
class NNFunctionsTest(jtu.JaxTestCase):

  @parameterized.product(
      mode=["mxfp8", "mxfp4", "nvfp4"],
      contract=[160, 96],
      lhs_non_contract=[240, 100],
      dtype=[jnp.float16, jnp.bfloat16, jnp.float32],
  )
  def testScaledMatmul(self, mode, contract, lhs_non_contract, dtype):
    if not jtu.test_device_matches(["gpu", "cpu"]):
      raise unittest.SkipTest("Test requires GPU or CPU.")
    if jtu.is_device_cuda() and not jtu.is_cuda_compute_capability_at_least("10.0"):
      raise unittest.SkipTest("Needs compute capability 10.0 or higher.")
    if jtu.is_device_rocm() and mode == "nvfp4":
      raise unittest.SkipTest("nvfp4 is not supported on ROCm")
    configs = create_mx_configs(mode)
    batch, rhs_non_contract = 4, 256
    a, b, a_q, b_q, a_scales, b_scales = _generate_quantized_tensors(
        batch, lhs_non_contract, contract, rhs_non_contract,
        configs, dtype=dtype,
    )
    out = nn.scaled_matmul(a_q, b_q, a_scales, b_scales,
                           preferred_element_type=dtype)
    out_ref = jnp.matmul(a.astype(jnp.float32),
                         jnp.transpose(b, (0, 2, 1)).astype(jnp.float32))
    if mode == "nvfp4":
      kwargs = {"rtol": 0.5, "atol": 0.5}
    else:
      kwargs = {"rtol": 1e-3, "atol": 1e-3}
    self.assertArraysAllClose(
        out, out_ref.astype(dtype), **kwargs
    )

  @parameterized.product(
      mode=["mxfp8", "mxfp4"],
      is_training=[True, False],
      output_type=[jnp.float16, jnp.bfloat16, jnp.float32],
  )
  def testScaledDotGeneral(
      self, mode, is_training, output_type):
    if not jtu.test_device_matches(["gpu"]):
      raise unittest.SkipTest("Test requires GPU.")
    if jtu.is_device_cuda() and not jtu.is_cuda_compute_capability_at_least("10.0"):
      raise unittest.SkipTest("Needs compute capability 10.0 or higher.")

    configs = create_mx_configs(mode)
    cast_to_representable = partial(
        quantize_dequantize,
        scale=jnp.ones((1,)),
        compute_dtype=jnp.float32,
    )
    k1, k2 = jax.random.split(jax.random.key(0), 2)
    a_shape = [2, 256, 96]
    b_shape = [2, 96, 160]
    dimension_numbers = (([2], [1]), ([0], [0]))
    a = cast_to_representable(
        jax.random.uniform(k1, a_shape, minval=-1.0, dtype=output_type),
        configs[0].data_type,
    )
    b = cast_to_representable(
        jax.random.uniform(k2, b_shape, minval=-1.0, dtype=output_type),
        configs[1].data_type,
    )

    scaled_dot_general_fn = partial(
        nn.scaled_dot_general, configs=configs
    )
    def fwd(a, b, is_ref=False):
      if is_ref:
        y = jax.lax.dot_general(
            a,
            b,
            dimension_numbers,
            preferred_element_type=output_type,
            precision=jax.lax.Precision.HIGH,
        )
      else:
        y = scaled_dot_general_fn(
            a, b, dimension_numbers, preferred_element_type=output_type
        )
      return jnp.sum(y)

    if is_training:
      j_train = jax.jit(jax.value_and_grad(fwd, argnums=[0, 1]))

      j_train_ref = jax.jit(
          jax.value_and_grad(partial(fwd, is_ref=True), argnums=[0, 1])
      )
      out, (x_grad, w_grad) = j_train(a, b)
      out_ref, (x_grad_ref, w_grad_ref) = j_train_ref(a, b)

      self.assertArraysAllClose(out, out_ref, rtol=1e-2, atol=1e-2)
      self.assertArraysAllClose(x_grad, x_grad_ref, rtol=1e-2, atol=1e1)
      self.assertArraysAllClose(w_grad, w_grad_ref, rtol=1e-2, atol=1e1)
    else:
      j_inference = jax.jit(fwd)
      j_inference_ref = jax.jit(partial(fwd, is_ref=True))
      out = j_inference(a, b)
      out_ref = j_inference_ref(a, b)
      self.assertArraysAllClose(out, out_ref, rtol=1e-2, atol=1e-2)

  @parameterized.product(
      mode=["mxfp8", "mxfp4"],
      dtype=[jnp.bfloat16, jnp.float32],
  )
  def testMxQuantize(self, mode, dtype):
    if not jtu.test_device_matches(["gpu"]):
      raise unittest.SkipTest("Test requires GPU.")
    config = create_mx_configs(mode)[0]
    max_value = float(jnp.finfo(config.data_type).max)

    # A block maximum of exactly `max_value * 2**k` selects the scale 2**k and
    # keeps that element at `max_value` after scaling. Computing the ratio in
    # the input dtype instead selects 2**(k+1) when the reciprocal of
    # `max_value` rounds up in that dtype, as 1 / 6 does in bfloat16.
    exponents = jnp.arange(-4, 4)
    x = jnp.zeros((1, 8, config.block_size), dtype)
    x = x.at[0, :, 0].set((max_value * 2.0 ** exponents).astype(dtype))
    x_q, scales = jax.jit(partial(quantize, config=config))(x)
    self.assertArraysEqual(scales.view(jnp.uint8).reshape(8),
                           (127 + exponents).astype(jnp.uint8))
    self.assertArraysEqual(x_q[0, :, 0].astype(jnp.float32),
                           jnp.full((8,), max_value, dtype=jnp.float32))

  @parameterized.product(mode=["mxfp8", "mxfp4"])
  def testScaledDotGeneralKeepsQuantization(self, mode):
    # Inputs that are not representable in the element format: the jitted
    # scaled dot must match a dequantized reference and differ from the
    # unquantized product. Under `xla_allow_excess_precision` (the default)
    # XLA folds convert chains such as f32 -> e4m3 -> f32 on the
    # dequantize-and-dot fallback, which would otherwise discard the
    # quantization; `quantize` guards its outputs with a barrier.
    if not jtu.test_device_matches(["gpu"]):
      raise unittest.SkipTest("Test requires GPU.")
    configs = create_mx_configs(mode)
    k1, k2 = jax.random.split(jax.random.key(1), 2)
    a = jax.random.normal(k1, (2, 64, 128), jnp.float32)
    b = jax.random.normal(k2, (2, 96, 128), jnp.float32)
    dimension_numbers = (([2], [2]), ([0], [0]))

    def dequantize(x_q, scales, config):
      blocks = x_q.astype(jnp.float32).reshape(
          x_q.shape[:-1] + (-1, config.block_size))
      return (blocks * scales.astype(jnp.float32)[..., None]).reshape(
          x_q.shape)

    a_q, a_scales = quantize(a, configs[0])
    b_q, b_scales = quantize(b, configs[1])
    dot = partial(jax.lax.dot_general, dimension_numbers=dimension_numbers,
                  precision=jax.lax.Precision.HIGHEST)
    out_ref = dot(dequantize(a_q, a_scales, configs[0]),
                  dequantize(b_q, b_scales, configs[1]))
    out_unquantized = dot(a, b)

    def fwd(a, b):
      return nn.scaled_dot_general(a, b, dimension_numbers, configs=configs)

    out = jax.jit(fwd)(a, b)

    self.assertArraysAllClose(out, out_ref, rtol=2e-2, atol=2e-2)
    self.assertGreater(float(jnp.max(jnp.abs(out_ref - out_unquantized))),
                       0.1)

  def testScaledDotGeneralMixedConfigsGrad(self):
    # The mixed mxfp4/mxfp8 configs from the scaled_dot_general docstring.
    if not jtu.test_device_matches(["gpu", "cpu"]):
      raise unittest.SkipTest("Test requires GPU or CPU.")
    mxfp4 = create_mx_configs("mxfp4")[0]
    mxfp8 = create_mx_configs("mxfp8")[0]
    configs = [mxfp4, mxfp4, mxfp8]

    # Inputs on the e2m1 grid are quantized losslessly, so the results must
    # match an unquantized float32 reference.
    cast_to_e2m1 = partial(quantize_dequantize, q_dtype=jnp.float4_e2m1fn,
                           scale=jnp.ones((1,)), compute_dtype=jnp.float32)
    uniform = partial(jax.random.uniform, dtype=jnp.float32, minval=-6.0,
                      maxval=6.0)
    k1, k2, k3 = jax.random.split(jax.random.key(2), 3)
    a = cast_to_e2m1(uniform(k1, (2, 64, 128)))
    b = cast_to_e2m1(uniform(k2, (2, 96, 128)))
    # The cotangent w is exact in e4m3 but not in e2m1, so quantizing it with
    # mxfp4 instead of the mxfp8 gradient config would change the gradients.
    w = 1.25 * cast_to_e2m1(uniform(k3, (2, 64, 96)))
    dimension_numbers = (([2], [2]), ([0], [0]))

    def loss(a, b, is_ref=False):
      if is_ref:
        out = jax.lax.dot_general(a, b, dimension_numbers,
                                  precision=jax.lax.Precision.HIGHEST)
      else:
        out = nn.scaled_dot_general(a, b, dimension_numbers, configs=configs)
      return jnp.sum(out * w)

    value, (a_grad, b_grad) = jax.jit(
        jax.value_and_grad(loss, argnums=(0, 1)))(a, b)
    value_ref, (a_grad_ref, b_grad_ref) = jax.jit(
        jax.value_and_grad(partial(loss, is_ref=True), argnums=(0, 1)))(a, b)

    self.assertAllClose(value, value_ref, rtol=1e-5, atol=1e-5)
    self.assertAllClose(a_grad, a_grad_ref, rtol=1e-5, atol=1e-5)
    self.assertAllClose(b_grad, b_grad_ref, rtol=1e-5, atol=1e-5)

  @parameterized.product(
      dtype=[jnp.bfloat16, jnp.float16],
      group_num=[1, 2, 4],
      use_vmap=[False, True],
      impl=['cudnn', 'xla'],
  )
  def testDotProductAttention(self, dtype, group_num, use_vmap, impl):
    if impl == 'cudnn' and jtu.is_device_rocm():
      raise unittest.SkipTest("cuDNN not available on ROCm.")
    if impl == 'cudnn' and not jtu.is_cuda_compute_capability_at_least("8.0"):
      raise unittest.SkipTest("Needs compute capability 8.0 or higher.")
    if impl == 'cudnn' and dtype == jnp.float32:
      raise unittest.SkipTest("cuDNN only supports fp16 or bf16.")
    if impl == 'cudnn' and jtu.is_cuda_version_at_least(13, 0):
      raise unittest.SkipTest("cuDNN creates no execution plans on CUDA 13.0.")

    S = T = 128 if impl == 'cudnn' else 32
    B, N, H, G = 2, 4, 32, group_num
    keys = random.split(random.PRNGKey(0), 5)
    Q = random.normal(keys[0], (B, T, N, H), dtype)
    K = random.normal(keys[1], (B, S, N // G, H), dtype)
    V = random.normal(keys[2], (B, S, N // G, H), dtype)
    grad = random.normal(keys[3], (B, T, N, H), dtype)
    lse_grad = random.normal(keys[4], (B, T, N), dtype)
    bias, mask = None, None

    sdpa = nn.dot_product_attention
    sdpa_ref = partial(sdpa, implementation=None)
    sdpa_ans = partial(sdpa, implementation=impl)
    sdpa_ref_lse = partial(sdpa, implementation=None, return_residual=True)
    sdpa_ans_lse = partial(sdpa, implementation=impl, return_residual=True)
    if use_vmap:
      sdpa_ans = jax.vmap(sdpa_ans, in_axes=(0, 0, 0, None, None), out_axes=0)

    # For testing purposes, we call the non-GQA version without vmap in the
    # reference code
    K_ref = jnp.repeat(K, G, axis=2)
    V_ref = jnp.repeat(V, G, axis=2)
    out_ref, sdpa_vjp_ref = jax.vjp(sdpa_ref, Q, K_ref, V_ref, bias, mask)
    out_ans, sdpa_vjp_ans = jax.vjp(sdpa_ans, Q, K, V, bias, mask)

    out_ref_lse, sdpa_vjp_ref_lse = jax.vjp(sdpa_ref_lse, Q, K_ref, V_ref, bias, mask)
    out_ans_lse, sdpa_vjp_ans_lse = jax.vjp(sdpa_ans_lse, Q, K, V, bias, mask)

    dQ_ref, dK_ref, dV_ref = sdpa_vjp_ref(grad)[:3]
    dQ_ans, dK_ans, dV_ans = sdpa_vjp_ans(grad)[:3]
    dK_ref = dK_ref.reshape(B, S, N // G, G, H).sum(axis=3)
    dV_ref = dV_ref.reshape(B, S, N // G, G, H).sum(axis=3)

    dQ_ref_lse, dK_ref_lse, dV_ref_lse = sdpa_vjp_ref_lse((grad, lse_grad))[:3]
    dQ_ans_lse, dK_ans_lse, dV_ans_lse = sdpa_vjp_ans_lse((grad, lse_grad))[:3]
    dK_ref_lse = dK_ref_lse.reshape(B, S, N // G, G, H).sum(axis=3)
    dV_ref_lse = dV_ref_lse.reshape(B, S, N // G, G, H).sum(axis=3)

    if impl == 'cudnn':
      self.assertTrue(_check_cudnn_backend(sdpa_ans, Q, K, V, bias, mask))
      self.assertTrue(_check_cudnn_backend(sdpa_vjp_ans, grad))
      self.assertTrue(_check_cudnn_backend(sdpa_ans_lse, Q, K, V, bias, mask))
      self.assertTrue(_check_cudnn_backend(sdpa_vjp_ans_lse, (grad, lse_grad)))

    self.assertAllClose(out_ref, out_ans, atol=.01, rtol=.01)
    self.assertAllClose(dQ_ref, dQ_ans, rtol=.01, atol=.01)
    self.assertAllClose(dK_ref, dK_ans, rtol=.01, atol=.01)
    self.assertAllClose(dV_ref, dV_ans, rtol=.01, atol=.01)

    self.assertAllClose(out_ref_lse[0], out_ans_lse[0], atol=.01, rtol=.01)
    self.assertAllClose(out_ref_lse[1], out_ans_lse[1], atol=.01, rtol=.01)
    self.assertAllClose(dQ_ref_lse, dQ_ans_lse, rtol=.01, atol=.01)
    self.assertAllClose(dK_ref_lse, dK_ans_lse, rtol=.01, atol=.01)
    self.assertAllClose(dV_ref_lse, dV_ans_lse, rtol=.01, atol=.01)

  @parameterized.product(
      mask_mode=['bias', 'causal', 'padding', 'custom', ('causal', 'padding'),
                 ('custom', 'padding'), ('bias', 'causal'),
                 ('causal', 'sliding_window')],
  )
  def testDotProductAttentionMask(self, mask_mode):
    if isinstance(mask_mode, str):
      mask_mode = (mask_mode,)
    # ROCm: use XLA implementation instead of cuDNN
    use_cudnn = jtu.is_device_cuda()
    if use_cudnn:
      if not jtu.is_cuda_compute_capability_at_least("8.0"):
        raise unittest.SkipTest("Requires compute capability 8.0 or higher.")
      if jtu.is_cuda_version_at_least(13, 0):
        raise unittest.SkipTest("cuDNN creates no execution plans on CUDA 13.0.")

    dtype = jnp.bfloat16
    S = T = 128 if use_cudnn else 32
    B, N, H = 2, 4, 32
    keys = random.split(random.PRNGKey(0), 4)
    Q = random.normal(keys[0], (B, T, N, H), dtype)
    K = random.normal(keys[1], (B, S, N, H), dtype)
    V = random.normal(keys[2], (B, S, N, H), dtype)
    grad = random.normal(keys[3], (B, T, N, H), dtype)
    bias, mask = None, None
    q_seqlen, kv_seqlen = None, None
    window_size = None

    is_causal = 'causal' in mask_mode
    if 'padding' in mask_mode:
      q_seqlen = jnp.array([T // 2, T // 4], dtype=jnp.int32)
      kv_seqlen = jnp.array([S // 4, S // 2], dtype=jnp.int32)
    if 'custom' in mask_mode:
      # Use a generated causal mask as the custom mask.
      custom_mask = jnp.tril(jnp.ones((T, S), dtype=jnp.bool_))
      mask = custom_mask[None, None, :, :]
    if 'bias' in mask_mode:
      bias = random.normal(keys[4], (1, N, T, S), dtype)
    if 'sliding_window' in mask_mode:
      window_size = (3, 2) if is_causal else (3, 0)

    sdpa = nn.dot_product_attention
    impl = 'cudnn' if use_cudnn else 'xla'
    sdpa_ref = partial(sdpa, is_causal=is_causal, implementation=None)
    sdpa_ans = partial(sdpa, is_causal=is_causal, implementation=impl)

    args = (Q, K, V, bias, mask)
    kwargs = {'query_seq_lengths': q_seqlen, 'key_value_seq_lengths': kv_seqlen}

    # Convert the kargs to positional args for the jax.vjp.
    fn_ref = lambda q, k, v, b, m, qs, kvs: sdpa_ref(
        q, k, v, b, m, query_seq_lengths=qs, key_value_seq_lengths=kvs,
        local_window_size=window_size,
    )
    fn_ans = lambda q, k, v, b, m, qs, kvs: sdpa_ans(
        q, k, v, b, m, query_seq_lengths=qs, key_value_seq_lengths=kvs,
        local_window_size=window_size,
    )
    out_ref, sdpa_vjp_ref = jax.vjp(fn_ref, *args, q_seqlen, kv_seqlen)
    out_ans, sdpa_vjp_ans = jax.vjp(fn_ans, *args, q_seqlen, kv_seqlen)
    dQ_ref, dK_ref, dV_ref, dbias_ref = sdpa_vjp_ref(grad)[:4]
    dQ_ans, dK_ans, dV_ans, dbias_ans = sdpa_vjp_ans(grad)[:4]

    # Check if cudnn backend is called (only on CUDA).
    if use_cudnn:
      self.assertTrue(_check_cudnn_backend(sdpa_ans, *args, **kwargs))
      self.assertTrue(_check_cudnn_backend(sdpa_vjp_ans, grad))

    self.assertAllClose(out_ref, out_ans, atol=.01, rtol=.01)
    self.assertAllClose(dQ_ref, dQ_ans, rtol=.02, atol=.02)
    self.assertAllClose(dK_ref, dK_ans, rtol=.02, atol=.02)
    self.assertAllClose(dV_ref, dV_ans, rtol=.01, atol=.01)
    self.assertAllClose(dbias_ref, dbias_ans, rtol=.02, atol=.02)

  def testDotProductAttentionFloat64MaskDebugInfs(self):
    # Regression test for https://github.com/jax-ml/jax/issues/37422
    with jax.enable_x64():
      T, S, K, N, H = 5, 7, 3, 6, 11
      mask = jnp.arange(S) <= S // 2
      with self.assertNoWarnings():
        with jax.debug_infs(True):
          out = nn.dot_product_attention(
              jnp.zeros((T, N, H), dtype=jnp.float64),
              jnp.zeros((S, K, H), dtype=jnp.float64),
              jnp.zeros((S, K, H), dtype=jnp.float64),
              mask=mask,
          )
          out.block_until_ready()

  @parameterized.product(
      batch_size=[1, 16],
      use_vmap=[False, True],
  )
  def testDotProductAttentionBiasGradient(self, batch_size, use_vmap):
    # ROCm: use XLA implementation instead of cuDNN
    use_cudnn = jtu.is_device_cuda()
    if use_cudnn:
      if not jtu.is_cuda_compute_capability_at_least("8.0"):
        raise unittest.SkipTest("Requires compute capability 8.0 or higher.")
      if jtu.is_cuda_version_at_least(13, 0):
        raise unittest.SkipTest("cuDNN creates no execution plans on CUDA 13.0.")

    dtype = jnp.bfloat16
    S = 128 if use_cudnn else 32
    B, N, H = batch_size, 4, 32
    keys = random.split(random.PRNGKey(0), 2)
    x = random.normal(keys[0], (B, S, N, H), dtype)
    bias = random.normal(keys[1], (B, N, S, S), dtype=dtype)
    mask = jnp.ones((1, 1, S), dtype=jnp.bool_)

    def attention(x, bias, mask, impl):
      return jax.nn.dot_product_attention(
          query=x,
          key=x,
          value=x,
          bias=bias,
          mask=mask,
          is_causal=False,
          implementation=impl,
      )
    attn_ref = partial(attention, impl=None)
    attn_ans = partial(attention, impl='cudnn' if use_cudnn else 'xla')
    if use_vmap:
      attn_batched_ref = jax.vmap(attn_ref, in_axes=(0, 0, None))
      attn_batched_ans = jax.vmap(attn_ans, in_axes=(0, 0, None))
    else:
      attn_batched_ref = attn_ref
      attn_batched_ans = attn_ans

    fwd_ref = jax.jit(attn_batched_ref)
    fwd_ans = jax.jit(attn_batched_ans)
    y_ref = fwd_ref(x, bias, mask)
    y_ans = fwd_ans(x, bias, mask)
    self.assertAllClose(y_ref, y_ans)

    @jax.jit
    def bwd_ref(x, bias, mask):
      _, f_vjp = jax.vjp(attn_ref, x, bias, mask)
      return f_vjp(x)
    @jax.jit
    def bwd_ans(x, bias, mask):
      _, f_vjp = jax.vjp(attn_ans, x, bias, mask)
      return f_vjp(x)

    _, dbias_ref, _ = bwd_ref(x, bias, mask)
    _, dbias_ans, _ = bwd_ans(x, bias, mask)
    self.assertAllClose(dbias_ans, dbias_ref, rtol=0.1, atol=0.1)

  @jtu.sample_product(dtype=[jnp.bfloat16, jnp.float16])
  def testDotProductAttentionJitGrad(self, dtype):
    # Regression test for https://github.com/jax-ml/jax/pull/42168
    if dtype == jnp.float16 and jtu.test_device_matches(["tpu"]):
      raise unittest.SkipTest("F16_F16_F32 is not supported on TPU.")
    if jtu.is_device_cuda():
      if dtype == jnp.bfloat16 and not jtu.is_cuda_compute_capability_at_least("8.0"):
        raise unittest.SkipTest("BF16_BF16_F32 requires CUDA compute capability >= 8.0.")
      if dtype == jnp.float16 and not jtu.is_cuda_compute_capability_at_least("7.0"):
        raise unittest.SkipTest("F16_F16_F32 requires CUDA compute capability >= 7.0.")
    B, S, T, N, H = 2, 64, 64, 4, 32
    keys = random.split(random.PRNGKey(0), 3)
    Q = random.normal(keys[0], (B, T, N, H), dtype)
    K = random.normal(keys[1], (B, S, N, H), dtype)
    V = random.normal(keys[2], (B, S, N, H), dtype)

    def loss(q, k, v):
      out = nn.dot_product_attention(q, k, v, implementation='xla')
      return jnp.sum(out.astype(jnp.float32) ** 2)

    value_and_grad = jax.jit(jax.value_and_grad(loss, argnums=(0, 1, 2)))
    value, grads = value_and_grad(Q, K, V)
    value_ref, grads_ref = value_and_grad(
        Q.astype(jnp.float32), K.astype(jnp.float32), V.astype(jnp.float32))

    self.assertAllClose(value, value_ref, rtol=.01, atol=.01)
    for g, g_ref in zip(grads, grads_ref):
      self.assertEqual(g.dtype, dtype)
      self.assertAllClose(g.astype(jnp.float32), g_ref, rtol=.02, atol=.02)

  def testSoftplusGrad(self):
    check_grads(nn.softplus, (1e-8,), order=4,
                rtol=1e-2 if jtu.test_device_matches(["tpu"]) else None,
                modes=["fwd"])
    check_grads(nn.softplus, (1e-8,), order=4,
                rtol=1e-2 if jtu.test_device_matches(["tpu"]) else None,
                modes=["rev"])

  def testSoftplusGradZero(self):
    check_grads(nn.softplus, (0.,), order=1,
                rtol=1e-2 if jtu.test_device_matches(["tpu"]) else None)

  def testSoftplusGradInf(self):
    self.assertAllClose(
        1., jax.grad(nn.softplus)(float('inf')))

  def testSoftplusGradNegInf(self):
    check_grads(nn.softplus, (-float('inf'),), order=1,
                rtol=1e-2 if jtu.test_device_matches(["tpu"]) else None)

  def testSoftplusGradNan(self):
    check_grads(nn.softplus, (float('nan'),), order=1,
                rtol=1e-2 if jtu.test_device_matches(["tpu"]) else None)

  @parameterized.parameters([int, float] + jtu.dtypes.floating + jtu.dtypes.integer)
  def testSoftplusZero(self, dtype):
    self.assertEqual(jnp.log(dtype(2)), nn.softplus(dtype(0)))

  def testSparseplusGradZero(self):
    check_grads(nn.sparse_plus, (-2.,), order=1,
                rtol=1e-2 if jtu.test_device_matches(["tpu"]) else None)

  def testSparseplusGrad(self):
    check_grads(nn.sparse_plus, (0.,), order=1,
                rtol=1e-2 if jtu.test_device_matches(["tpu"]) else None)

  def testSparseplusAndSparseSigmoid(self):
    self.assertAllClose(
        jax.grad(nn.sparse_plus)(0.), nn.sparse_sigmoid(0.),
        check_dtypes=False)
    self.assertAllClose(
        jax.grad(nn.sparse_plus)(2.), nn.sparse_sigmoid(2.),
        check_dtypes=False)
    self.assertAllClose(
        jax.grad(nn.sparse_plus)(-2.), nn.sparse_sigmoid(-2.),
        check_dtypes=False)

  def testSquareplusGrad(self):
    check_grads(nn.squareplus, (1e-8,), order=4,
                rtol=1e-2 if jtu.test_device_matches(["tpu"]) else None,
                modes=["fwd"])
    check_grads(nn.squareplus, (1e-8,), order=4,
                rtol=1e-2 if jtu.test_device_matches(["tpu"]) else None,
                modes=["rev"])

  def testSquareplusGradZero(self):
    check_grads(nn.squareplus, (0.,), order=1,
                rtol=1e-2 if jtu.test_device_matches(["tpu"]) else None)

  def testSquareplusGradNegInf(self):
    check_grads(nn.squareplus, (-float('inf'),), order=1,
                rtol=1e-2 if jtu.test_device_matches(["tpu"]) else None)

  def testSquareplusGradNan(self):
    check_grads(nn.squareplus, (float('nan'),), order=1,
                rtol=1e-2 if jtu.test_device_matches(["tpu"]) else None)

  @parameterized.parameters([float] + jtu.dtypes.floating)
  def testSquareplusZero(self, dtype):
    self.assertEqual(dtype(1), nn.squareplus(dtype(0), dtype(4)))

  def testMishGrad(self):
    check_grads(nn.mish, (1e-8,), order=4,
                rtol=1e-2 if jtu.test_device_matches(["tpu"]) else None,
                modes=["fwd"])
    check_grads(nn.mish, (1e-8,), order=4,
                rtol=1e-2 if jtu.test_device_matches(["tpu"]) else None,
                modes=["rev"])

  def testMishGradZero(self):
    check_grads(nn.mish, (0.,), order=1,
                rtol=1e-2 if jtu.test_device_matches(["tpu"]) else None)

  def testMishGradNegInf(self):
    check_grads(nn.mish, (-float('inf'),), order=1,
                rtol=1e-2 if jtu.test_device_matches(["tpu"]) else None)

  def testMishGradNan(self):
    check_grads(nn.mish, (float('nan'),), order=1,
                rtol=1e-2 if jtu.test_device_matches(["tpu"]) else None)

  @parameterized.parameters([float] + jtu.dtypes.floating)
  def testMishZero(self, dtype):
    self.assertEqual(dtype(0), nn.mish(dtype(0)))

  def testReluGrad(self):
    rtol = 1e-2 if jtu.test_device_matches(["tpu"]) else None
    check_grads(nn.relu, (1.,), order=3, rtol=rtol)
    check_grads(nn.relu, (-1.,), order=3, rtol=rtol)
    jaxpr = jax.make_jaxpr(jax.grad(nn.relu))(0.)
    self.assertGreaterEqual(len(jaxpr.eqns), 2)

  def testReluGradAtZero(self):
    # https://dl.acm.org/doi/10.5555/3540261.3540297
    grad = jax.grad(nn.relu)(0.)
    self.assertEqual(grad, 0.)

  def testRelu6Grad(self):
    rtol = 1e-2 if jtu.test_device_matches(["tpu"]) else None
    check_grads(nn.relu6, (1.,), order=3, rtol=rtol)
    check_grads(nn.relu6, (-1.,), order=3, rtol=rtol)
    self.assertAllClose(jax.grad(nn.relu6)(0.), 0., check_dtypes=False)
    self.assertAllClose(jax.grad(nn.relu6)(6.), 0., check_dtypes=False)

  def testSoftplusValue(self):
    val = nn.softplus(89.)
    self.assertAllClose(val, 89., check_dtypes=False)

  @jtu.sample_product(dtype=jtu.dtypes.floating)
  def testSoftSignValueAndGrad(self, dtype):
    finfo = jnp.finfo(dtype)
    infs = jnp.array([-jnp.inf, jnp.inf], dtype=dtype)
    self.assertArraysEqual(
        nn.soft_sign(infs), jnp.array([-1.0, 1.0], dtype=dtype)
    )

    d1_fn = jax.jit(jax.vmap(jax.grad(nn.soft_sign)))
    d2_fn = jax.jit(jax.vmap(jax.grad(jax.grad(nn.soft_sign))))
    d3_fn = jax.jit(jax.vmap(jax.grad(jax.grad(jax.grad(nn.soft_sign)))))
    self.assertArraysEqual(d1_fn(infs), jnp.zeros_like(infs))
    self.assertArraysEqual(d2_fn(infs), jnp.zeros_like(infs))
    self.assertArraysEqual(d3_fn(infs), jnp.zeros_like(infs))
    self.assertEqual(jax.grad(nn.soft_sign)(dtype(0.0)), dtype(1.0))

    # Include |x| >= 1 / eps where |x| + 1 == |x| in working precision (where
    # the quotient-rule JVP 1/(|x|+1) - |x|/(|x|+1)^2 cancels to 0) and
    # |x| ~ 1 / sqrt(eps) where the quotient rule loses half the precision.
    x_mid = 2.0 ** (finfo.nmant // 2 + 1)
    x_tail = 2.0 ** (finfo.nmant + 1)
    xs_f64 = np.array(
        [-x_tail, -x_mid, -2.0, -0.5, 0.5, 2.0, x_mid, x_tail],
        dtype=np.float64,
    )
    xs = jnp.array(xs_f64, dtype=dtype)
    # For x_tail in float64, 1 / (|x| + 1)^k == 1 / |x|^k to > 53 bits.
    inv = 1.0 / (np.abs(xs_f64) + 1.0)
    is_tpu = jtu.test_device_matches(["tpu"])
    tol = 2e-4 if is_tpu else 16 * float(finfo.eps)
    self.assertAllClose(
        np.asarray(d1_fn(xs), np.float64), inv**2, atol=0, rtol=tol
    )
    self.assertAllClose(
        np.asarray(d2_fn(xs), np.float64),
        -2.0 * np.sign(xs_f64) * inv**3,
        atol=0,
        rtol=tol,
    )
    self.assertAllClose(
        np.asarray(d3_fn(xs), np.float64), 6.0 * inv**4, atol=0, rtol=tol
    )

    z_dtype = np.complex64 if dtype == np.float32 else np.complex128
    if z_dtype in jtu.dtypes.complex:
      z = jnp.array(1.5 - 2.0j, dtype=z_dtype)
      check_grads(
          nn.soft_sign,
          (z,),
          order=2,
          modes=["fwd", "rev"],
          rtol=1e-2 if (dtype == np.float32 or is_tpu) else None,
          atol=1e-2 if (dtype == np.float32 or is_tpu) else None,
      )

  def testSparseplusValue(self):
    val = nn.sparse_plus(89.)
    self.assertAllClose(val, 89., check_dtypes=False)

  def testSparsesigmoidValue(self):
    self.assertAllClose(nn.sparse_sigmoid(-2.), 0., check_dtypes=False)
    self.assertAllClose(nn.sparse_sigmoid(2.), 1., check_dtypes=False)
    self.assertAllClose(nn.sparse_sigmoid(0.), .5, check_dtypes=False)

  def testSquareplusValue(self):
    val = nn.squareplus(1e3)
    self.assertAllClose(val, 1e3, check_dtypes=False, atol=1e-3)

  @jtu.sample_product(dtype=jtu.dtypes.floating)
  def testSquareplusValueAndGrad(self, dtype):
    tol = {
        np.float16: 1e-2,
        _dtypes.bfloat16: 1e-2,
        np.float32: 1e-4,
        np.float64: 1e-4,
    }

    def ref_squareplus(x):
      return np.where(
          x < 0, 2.0 / (np.hypot(x, 2.0) - x), (x + np.hypot(x, 2.0)) / 2.0
      )

    def ref_grad(x):
      return ref_squareplus(x) / np.hypot(x, 2.0)

    x = jnp.array([-100.0, -10.0, 0.0, 10.0, 300.0], dtype=dtype)
    expected = ref_squareplus(np.asarray(x, dtype=np.float64)).astype(dtype)

    val = nn.squareplus(x)
    self.assertAllClose(val, expected, atol=tol, rtol=tol)

    grad_expected = ref_grad(np.asarray(x, dtype=np.float64)).astype(dtype)
    grad_val = jax.vmap(jax.grad(nn.squareplus))(x)
    self.assertAllClose(grad_val, grad_expected, atol=tol, rtol=tol)

  def testMishValue(self):
    val = nn.mish(1e3)
    self.assertAllClose(val, 1e3, check_dtypes=False, atol=1e-3)

  def testEluGrad(self):
    check_grads(nn.elu, (1e4,), order=4, eps=1., modes=["fwd"])
    check_grads(nn.elu, (1e4,), order=4, eps=1., modes=["rev"])

  def testEluValue(self):
    val = nn.elu(1e4)
    self.assertAllClose(val, 1e4, check_dtypes=False)

  def testCeluGrad(self):
    check_grads(nn.celu, (1e4,), order=4, eps=1., modes=["fwd"])
    check_grads(nn.celu, (1e4,), order=4, eps=1., modes=["rev"])
    check_grads(
        lambda x: nn.celu(x, alpha=2.0),
        (jnp.array([-2.0, -0.5, 0.5, 2.0]),),
        order=2,
        modes=["fwd", "rev"],
    )
    check_grads(
        lambda a: nn.celu(jnp.array([-2.0, -0.5, 0.5, 2.0]), alpha=a),
        (2.0,),
        order=2,
        modes=["fwd", "rev"],
    )
    # Continuous derivative at x = 0 for non-zero alpha.
    self.assertAllClose(
        jax.grad(lambda x: nn.celu(x, alpha=2.0))(0.0), 1.0, check_dtypes=False
    )

  def testCeluValue(self):
    val = nn.celu(1e4)
    self.assertAllClose(val, 1e4, check_dtypes=False)

  @jtu.sample_product(dtype=jtu.dtypes.all_floating)
  def testCeluAlphaZero(self, dtype):
    # Regression test for https://github.com/jax-ml/jax/issues/43782
    x = jnp.array([-2.0, -0.5, 0.0, 0.5, 2.0], dtype=dtype)
    expected = jnp.array([0.0, 0.0, 0.0, 0.5, 2.0], dtype=dtype)
    with jax.debug_nans(True), jax.debug_infs(True):
      out = nn.celu(x, alpha=0.0)
      self.assertEqual(out.dtype, dtype)
      self.assertArraysAllClose(out, expected)
      out_neg_zero = nn.celu(x, alpha=-0.0)
      self.assertArraysAllClose(out_neg_zero, expected)

      grad_x = jax.vmap(jax.grad(lambda v: nn.celu(v, alpha=0.0)))(x)
      self.assertArraysAllClose(
          grad_x, jnp.array([0.0, 0.0, 0.0, 1.0, 1.0], dtype=dtype)
      )
      grad_alpha = jax.vmap(
          jax.grad(lambda a: nn.celu(jnp.array(2.0, dtype=dtype), alpha=a))
      )(jnp.array([0.0, 1.0], dtype=dtype))
      self.assertArraysAllClose(grad_alpha, jnp.zeros((2,), dtype=dtype))

    # Mixed array alpha (zero and non-zero elements) and special values.
    alpha_arr = jnp.array([0.0, 1.0, 0.0, 0.0, 2.0], dtype=dtype)
    mixed = nn.celu(x, alpha=alpha_arr)
    expected_mixed = jnp.array(
        [0.0, float(jnp.expm1(jnp.array(-0.5, dtype=dtype))), 0.0, 0.5, 2.0],
        dtype=dtype,
    )
    self.assertArraysAllClose(mixed, expected_mixed)

    special = jnp.array([jnp.nan, jnp.inf, -jnp.inf], dtype=dtype)
    self.assertArraysEqual(
        nn.celu(special, alpha=0.0),
        jnp.array([jnp.nan, jnp.inf, 0.0], dtype=dtype),
    )
    self.assertArraysEqual(
        nn.celu(jnp.array([-1.0, 0.0, 2.0], dtype=dtype), alpha=jnp.nan),
        jnp.array([jnp.nan, jnp.nan, 2.0], dtype=dtype),
    )

  def testGluValue(self):
    val = nn.glu(jnp.array([1.0, 0.0]), axis=0)
    self.assertAllClose(val, jnp.array([0.5]))

  @parameterized.parameters(False, True)
  def testGeluIntType(self, approximate):
    val_float = nn.gelu(jnp.array(-1.0), approximate=approximate)
    val_int = nn.gelu(jnp.array(-1), approximate=approximate)
    self.assertAllClose(val_float, val_int)

  @parameterized.parameters(False, True)
  def testGelu(self, approximate):
    def gelu_reference(x):
      return x * scipy.stats.norm.cdf(x)
    args_maker = lambda: [jnp.linspace(-12, 5, 10000, dtype=jnp.float32)]
    rtol = 2e-5
    atol = 1e-3 if approximate else 0
    self._CheckAgainstNumpy(
        gelu_reference,
        partial(nn.gelu, approximate=approximate),
        args_maker,
        check_dtypes=False,
        tol=0,
        rtol=rtol,
        atol=atol,
    )

  @parameterized.parameters(*itertools.product(
      (jnp.float32, jnp.bfloat16, jnp.float16),
      (partial(nn.gelu, approximate=False),
       partial(nn.gelu, approximate=True),
       nn.relu, nn.identity, nn.softplus, nn.sparse_plus, nn.sigmoid, nn.squareplus, nn.mish, nn.celu)))
  def testDtypeMatchesInput(self, dtype, fn):
    x = jnp.zeros((), dtype=dtype)
    out = fn(x)
    self.assertEqual(out.dtype, dtype)

  def testEluMemory(self):
    # see https://github.com/jax-ml/jax/pull/1640
    with jax.enable_checks(False):  # With checks we materialize the array
      jax.make_jaxpr(lambda: nn.elu(jnp.ones((10 ** 12,))))  # don't oom

  def testCeluMemory(self):
    with jax.enable_checks(False):  # With checks we materialize the array
      jax.make_jaxpr(lambda: nn.celu(jnp.ones((10 ** 12,))))  # don't oom

  def testHardTanhMemory(self):
    # see https://github.com/jax-ml/jax/pull/1640
    with jax.enable_checks(False):  # With checks we materialize the array
      jax.make_jaxpr(lambda: nn.hard_tanh(jnp.ones((10 ** 12,))))  # don't oom

  @parameterized.parameters([nn.softmax, nn.log_softmax])
  def testSoftmaxEmptyArray(self, fn):
    x = jnp.array([], dtype=float)
    self.assertArraysEqual(fn(x), x)

  @parameterized.parameters([nn.softmax, nn.log_softmax])
  def testSoftmaxEmptyMask(self, fn):
    x = jnp.array([5.5, 1.3, -4.2, 0.9])
    m = jnp.zeros_like(x, dtype=bool)
    expected = jnp.full_like(x, 0.0 if fn is nn.softmax else -jnp.inf)
    self.assertArraysEqual(fn(x, where=m), expected)

  @parameterized.parameters([nn.softmax, nn.log_softmax])
  def testSoftmaxWhereMask(self, fn):
    x = jnp.array([5.5, 1.3, -4.2, 0.9])
    m = jnp.array([True, False, True, True])

    out = fn(x, where=m)
    self.assertAllClose(out[m], fn(x[m]))

    probs = out if fn is nn.softmax else jnp.exp(out)
    self.assertAllClose(probs.sum(), 1.0)

    # TODO(mattjj): include log_softmax in these extra tests if/when we add a
    # custom_jvp rule for it (since otherwise it doesn't pass the numerical
    # checks below).
    tol = 1e-2 if jtu.test_device_matches(["tpu"]) else None
    if fn is nn.softmax and config.softmax_custom_jvp.value:
      g_fun = lambda x: jnp.take(fn(x, where=m), jnp.array([0, 2, 3]))
      jtu.check_grads(g_fun, (x,), order=2, atol=tol, rtol=tol)

  @parameterized.parameters([nn.softmax, nn.log_softmax])
  def testSoftmaxWhereGrad(self, fn):
    # regression test for https://github.com/jax-ml/jax/issues/19490
    x = jnp.array([36., 10000.])
    mask = x < 1000

    f = lambda x, mask: fn(x, where=mask)[0]

    self.assertAllClose(jax.grad(f)(x, mask), jnp.zeros_like(x))

  @parameterized.parameters([False, True])
  def testSoftmaxWhereGradMaskedNan(self, custom_jvp):
    x = jnp.array([36., 10000.])
    mask = x < 1000

    # Masked entropy/KL pattern: p == 0 at ~mask causes p * log(p) to evaluate
    # 0 * (-inf) = NaN at ~mask, passing a NaN cotangent into softmax.
    def entropy(x, mask):
      p = nn.softmax(x, where=mask)
      logp = nn.log_softmax(x, where=mask)
      return jnp.sum(p * logp, where=mask)

    with jax.softmax_custom_jvp(custom_jvp):
      self.assertAllClose(jax.grad(entropy)(x, mask), jnp.zeros_like(x))
      _, y_dot = jax.jvp(
          lambda x: nn.softmax(x, where=mask),
          (x,),
          (jnp.where(mask, 1.0, jnp.nan),),
      )
      self.assertAllClose(y_dot, jnp.zeros_like(x))

  def testSoftmaxGrad(self):
    x = jnp.array([5.5, 1.3, -4.2, 0.9])
    jtu.check_grads(nn.softmax, (x,), order=2, atol=5e-3)

  def testSoftmaxGradResiduals(self):
    if not config.softmax_custom_jvp.value:
      raise unittest.SkipTest("only applies when upgrade flag enabled")
    x = jnp.array([5.5, 1.3, -4.2, 0.9])
    res = ad_checkpoint.saved_residuals(nn.softmax, x)
    self.assertLen(res, 1)

  def testSoftmaxGradFlag(self):
    x = jnp.array([5.5, 1.3, -4.2, 0.9])

    with jax.softmax_custom_jvp(False):
      res = ad_checkpoint.saved_residuals(nn.softmax, x)
    self.assertLen(res, 3)
    self.assertEqual(sum(a.size for a, _ in res), 9)

    with jax.softmax_custom_jvp(True):
      res = ad_checkpoint.saved_residuals(nn.softmax, x)
    self.assertLen(res, 1)
    self.assertEqual(sum(a.size for a, _ in res), 4)

  def testLogSumExpGrad(self):
    x = jnp.array([5.5, 1.3, -4.2, 0.9])
    jtu.check_grads(nn.logsumexp, (x,), order=2, atol=5e-3)
    jtu.check_grads(
        partial(nn.logsumexp, keepdims=True), (x,), order=2, atol=5e-3
    )

    x2 = jnp.array([[5.5, 1.3], [-4.2, 0.9]])
    jtu.check_grads(partial(nn.logsumexp, axis=0), (x2,), order=2, atol=5e-3)
    jtu.check_grads(partial(nn.logsumexp, axis=1), (x2,), order=2, atol=5e-3)
    jtu.check_grads(
        partial(nn.logsumexp, axis=-1, keepdims=True), (x2,), order=2, atol=5e-3
    )

  def testLogSumExpWhereGrad(self):
    x = jnp.array([5.5, 1.3, -4.2, 0.9])
    m = jnp.array([True, False, True, True])
    jtu.check_grads(partial(nn.logsumexp, where=m), (x,), order=2, atol=5e-3)

  def testLogSumExpGradResiduals(self):
    x = jnp.array([5.5, 1.3, -4.2, 0.9])
    res = ad_checkpoint.saved_residuals(nn.logsumexp, x)
    self.assertLen(res, 1)
    res_sign = ad_checkpoint.saved_residuals(
        partial(nn.logsumexp, return_sign=True), x
    )
    self.assertLen(res_sign, 1)

  def testLogSumExpReturnSignGrad(self):
    x = jnp.array([5.5, 1.3, -4.2, 0.9])
    jtu.check_grads(
        lambda x_: nn.logsumexp(x_, return_sign=True)[0], (x,), order=2,
        atol=5e-3
    )
    # Gradient of sign should always be everywhere zero
    _, sign_dot = jax.jvp(
        lambda x_: nn.logsumexp(x_, return_sign=True)[1], (x,),
        (jnp.ones_like(x),)
    )
    self.assertAllClose(sign_dot, jnp.zeros_like(sign_dot))
    sign_grad = jax.grad(
        lambda x_: nn.logsumexp(x_, return_sign=True)[1].sum()
    )(x)
    self.assertAllClose(sign_grad, jnp.zeros_like(sign_grad))

  def testLogSumExpFallbackGrad(self):
    x = jnp.array([5.5, 1.3, -4.2, 0.9])
    b = jnp.array([0.5, 1.0, 2.0, 0.1])
    jtu.check_grads(partial(nn.logsumexp, b=b), (x,), order=2, atol=5e-3)
    jtu.check_grads(lambda b_: nn.logsumexp(x, b=b_), (b,), order=1, atol=5e-3)

  def testStandardizeWhereMask(self):
    x = jnp.array([5.5, 1.3, -4.2, 0.9])
    m = jnp.array([True, False, True, True])
    x_filtered = jnp.take(x, jnp.array([0, 2, 3]))

    out_masked = jnp.take(nn.standardize(x, where=m), jnp.array([0, 2, 3]))
    out_filtered = nn.standardize(x_filtered)

    self.assertAllClose(out_masked, out_filtered)

  def testStandardizeNegativeVariance(self):
    # Regression test for https://github.com/google/jax/issues/30426
    x = jnp.array([-11., -11., -11.]) + 3e-6
    result = jax.nn.standardize(x)
    self.assertFalse(jnp.any(jnp.isnan(result)))

  def testStandardizeStableAlgorithm(self):
    # Regression test for https://github.com/jax-ml/jax/issues/37281
    # The stable algorithm should give consistent results regardless of
    # compilation context.
    x = jnp.array([1e6, 1e6 + 1, 1e6 + 2], dtype=jnp.float32)
    result_eager = nn.standardize(x, algorithm="stable")
    result_jit = jax.jit(lambda x: nn.standardize(x, algorithm="stable"))(x)
    self.assertAllClose(result_eager, result_jit, atol=1e-5)
    # Should be close to [-1, 0, 1] * scale
    self.assertFalse(jnp.any(jnp.isnan(result_eager)))
    # Fast algorithm should also work (backward compat)
    result_fast = nn.standardize(x, algorithm="fast")
    self.assertFalse(jnp.any(jnp.isnan(result_fast)))

  def testOneHot(self):
    actual = nn.one_hot(jnp.array([0, 1, 2]), 3)
    expected = jnp.array([[1., 0., 0.],
                          [0., 1., 0.],
                          [0., 0., 1.]])
    self.assertAllClose(actual, expected, check_dtypes=False)

    actual = nn.one_hot(jnp.array([1, 2, 0]), 3)
    expected = jnp.array([[0., 1., 0.],
                          [0., 0., 1.],
                          [1., 0., 0.]])
    self.assertAllClose(actual, expected, check_dtypes=False)

  @parameterized.named_parameters(
      ("uint8_classification", jnp.uint8, 1, 1000),
      ("int8_ignored_label", jnp.int8, -1, 256),
      ("uint8_in_range", jnp.uint8, 1, 200))
  def testOneHotNarrowIntegerLabels(self, dtype, label, num_classes):
    y = jnp.array([label], dtype=dtype)
    z = jnp.zeros((1, num_classes))
    def loss(logits, targets):
      return -jnp.sum(nn.one_hot(targets, num_classes) *
                      jax.nn.log_softmax(logits))
    y32 = y.astype(jnp.int32)
    with jax.numpy_dtype_promotion("strict"):
      self.assertAllClose(jax.jit(nn.one_hot, static_argnums=1)(y, num_classes),
                          nn.one_hot(y32, num_classes))
      self.assertAllClose(jax.grad(loss)(z, y), jax.grad(loss)(z, y32))

  def testOneHotOutOfBound(self):
    actual = nn.one_hot(jnp.array([-1, 3]), 3)
    expected = jnp.array([[0., 0., 0.],
                          [0., 0., 0.]])
    self.assertAllClose(actual, expected, check_dtypes=False)

  def testOneHotNonArrayInput(self):
    actual = nn.one_hot([0, 1, 2], 3)
    expected = jnp.array([[1., 0., 0.],
                          [0., 1., 0.],
                          [0., 0., 1.]])
    self.assertAllClose(actual, expected, check_dtypes=False)

  def testOneHotCustomDtype(self):
    actual = nn.one_hot(jnp.array([0, 1, 2]), 3, dtype=jnp.bool_)
    expected = jnp.array([[True, False, False],
                          [False, True, False],
                          [False, False, True]])
    self.assertAllClose(actual, expected)

  def testOneHotConcretizationError(self):
    # https://github.com/jax-ml/jax/issues/3654
    msg = r"in jax.nn.one_hot argument `num_classes`"
    with self.assertRaisesRegex(core.ConcretizationTypeError, msg):
      jax.jit(nn.one_hot)(3, 5)

  def testOneHotAxis(self):
    expected = jnp.array([[0., 1., 0.],
                          [0., 0., 1.],
                          [1., 0., 0.]]).T

    actual = nn.one_hot(jnp.array([1, 2, 0]), 3, axis=0)
    self.assertAllClose(actual, expected, check_dtypes=False)

    actual = nn.one_hot(jnp.array([1, 2, 0]), 3, axis=-2)
    self.assertAllClose(actual, expected, check_dtypes=False)

  def testOneHotNonInteger(self):
    with self.assertDeprecationWarnsOrRaises("jax-nn-one-hot-float-input",
                                             "jax.nn.one_hot input should be integer-typed"):
      nn.one_hot(jnp.array([1.0]), 3)

  def testTanhExists(self):
    nn.tanh  # doesn't crash

  def testCustomJVPLeak(self):
    # https://github.com/jax-ml/jax/issues/8171
    @jax.jit
    def fwd():
      a = jnp.array(1.)

      def f(hx, _):
        hx = jax.nn.sigmoid(hx + a)
        return hx, None

      hx = jnp.array(0.)
      jax.lax.scan(f, hx, None, length=2)

    with jax.checking_leaks():
      fwd()  # doesn't crash

  def testCustomJVPLeak2(self):
    # https://github.com/jax-ml/jax/issues/8171
    # The above test uses jax.nn.sigmoid, as in the original #8171, but that
    # function no longer actually has a custom_jvp! So we inline the old def.

    @jax.custom_jvp
    def sigmoid(x):
      one = jnp.float32(1)
      return jax.lax.div(one, jax.lax.add(one, jax.lax.exp(jax.lax.neg(x))))
    sigmoid.defjvps(lambda g, ans, x: g * ans * (jnp.float32(1) - ans))

    @jax.jit
    def fwd():
      a = jnp.array(1., 'float32')

      def f(hx, _):
        hx = sigmoid(hx + a)
        return hx, None

      hx = jnp.array(0., 'float32')
      jax.lax.scan(f, hx, None, length=2)

    with jax.checking_leaks():
      fwd()  # doesn't crash

  @parameterized.product(
      shape=[(5,), (3, 5), (2, 3, 5)],
      use_where=[True, False],
      keepdims=[True, False],
  )
  def testLogMeanExp(self, shape, use_where, keepdims):
    x = self.rng().rand(*shape) * 2 - 1
    axis = self.rng().randint(0, x.ndim)
    if use_where:
      where = self.rng().randint(0, 2, size=shape).astype(bool)
    else:
      where = None
    got = nn.logmeanexp(x, axis=axis, where=where, keepdims=keepdims)
    expected = jnp.log(jnp.mean(jnp.exp(x), axis=axis, where=where, keepdims=keepdims))
    self.assertAllClose(got, expected, atol=1e-3)

  def testLog1mExp(self):
    x, expected = jnp.array([
        [0.1, jnp.log(1 - jnp.exp(-0.1))],
        [1.1, jnp.log(1 - jnp.exp(-1.1))],
        [0, -jnp.inf],
        [1, -0.45867515],
        [1e2, 0.0],
        [1e-5, jnp.log(1e-5)],
        [-1, jnp.nan],
        [-1e-2, jnp.nan],
        [-1e2, jnp.nan],
        [jnp.inf, 0.0],
    ]).T
    got = nn.log1mexp(x)
    self.assertAllClose(got, expected, rtol=1e-3, atol=1e-3)

  def testLog1mExpGrad(self):
    check_grads(
        nn.log1mexp,
        (jnp.array([1e-2, 1e-1, 1e0, 1e1, 1e2]),),
        order=2,
        rtol=1e-2 if jtu.test_device_matches(["tpu"]) else 1e-3,
        atol=1e-3,
    )
    zero = jnp.float32(0.0)
    self.assertAllClose(
        jax.grad(nn.log1mexp)(jnp.float32(100.0)), zero, atol=1e-43
    )
    self.assertAllClose(
        jax.grad(jax.grad(nn.log1mexp))(jnp.float32(100.0)), zero, atol=1e-43
    )
    for x in [jnp.float32(110.0), jnp.float32(jnp.inf)]:
      self.assertEqual(jax.grad(nn.log1mexp)(x), 0.0)
      self.assertEqual(jax.grad(jax.grad(nn.log1mexp))(x), 0.0)
    self.assertTrue(jnp.isnan(jax.grad(nn.log1mexp)(-1.0)))

  def testDotProductAttention_localWindowSizeWithoutMask(self):
    dtype = jnp.float32
    B, S, T, N, H = 2, 128, 128, 4, 32
    keys = random.split(random.PRNGKey(0), 3)
    Q = random.normal(keys[0], (B, T, N, H), dtype)
    K = random.normal(keys[1], (B, S, N, H), dtype)
    V = random.normal(keys[2], (B, S, N, H), dtype)

    output_large_window = nn.dot_product_attention(
        Q, K, V, mask=None, local_window_size=(32, 32)
    )

    output_small_window = nn.dot_product_attention(
        Q, K, V, mask=None, local_window_size=(1, 1)
    )

    self.assertFalse(
        jnp.allclose(output_large_window, output_small_window),
        "Attention output should differ with different local_window_size, even without a mask.",
    )


InitializerRecord = collections.namedtuple(
  "InitializerRecord",
  ["name", "initializer", "shapes", "dtypes"])

ALL_SHAPES = [(), (2,), (2, 2), (2, 3), (3, 2), (2, 3, 4), (4, 3, 2), (2, 3, 4, 5)]

def initializer_record(name, initializer, dtypes, min_dims=2, max_dims=4):
  shapes = [shape for shape in ALL_SHAPES
            if min_dims <= len(shape) <= max_dims]
  return InitializerRecord(name, initializer, shapes, dtypes)

INITIALIZER_RECS = [
    initializer_record("uniform", nn.initializers.uniform, jtu.dtypes.floating, 1),
    initializer_record("normal", nn.initializers.normal, jtu.dtypes.inexact, 1),
    initializer_record("he_normal", nn.initializers.he_normal, jtu.dtypes.inexact),
    initializer_record("he_uniform", nn.initializers.he_uniform, jtu.dtypes.inexact),
    initializer_record("glorot_normal", nn.initializers.glorot_normal, jtu.dtypes.inexact),
    initializer_record("glorot_uniform", nn.initializers.glorot_uniform, jtu.dtypes.inexact),
    initializer_record("lecun_normal", nn.initializers.lecun_normal, jtu.dtypes.inexact),
    initializer_record("lecun_uniform", nn.initializers.lecun_uniform, jtu.dtypes.inexact),
    initializer_record("orthogonal", nn.initializers.orthogonal, jtu.dtypes.floating, 2, 2),
    initializer_record("truncated_normal", nn.initializers.truncated_normal, jtu.dtypes.floating, 1),
    initializer_record("delta_orthogonal", nn.initializers.delta_orthogonal, jtu.dtypes.floating, 4, 4),
    initializer_record(
        "variance_scaling_fan_geo_avg",
        partial(nn.initializers.variance_scaling, 1, "fan_geo_avg", "normal"),
        jtu.dtypes.floating,
    ),
    initializer_record(
        "variance_scaling_fan_in",
        partial(nn.initializers.variance_scaling, 1, "fan_in", "normal", in_axis=[0], out_axis=[]),
        jtu.dtypes.floating,
        min_dims=1,
    ),
    initializer_record(
        "variance_scaling_fan_in",
        partial(nn.initializers.variance_scaling, 1, "fan_in", "normal", in_axis=[], out_axis=[0]),
        jtu.dtypes.floating,
        min_dims=1,
    ),
    initializer_record(
        "variance_scaling_fan_in",
        partial(nn.initializers.variance_scaling, 1, "fan_in", "normal", in_axis=[], out_axis=[]),
        jtu.dtypes.floating,
        min_dims=0,
    ),
]


@jtu.with_config(jax_legacy_prng_key="allow")
class NNInitializersTest(jtu.JaxTestCase):
  @jtu.sample_product(
      [
          dict(initializer_provider=rec.initializer, shape=shape, dtype=dtype)
          for rec in INITIALIZER_RECS
          for shape in rec.shapes
          for dtype in rec.dtypes
      ]
  )
  def testInitializer(self, initializer_provider, shape, dtype):
    rng = random.PRNGKey(0)
    val = initializer_provider()(rng, shape, dtype)
    self.assertEqual(shape, jnp.shape(val))
    self.assertEqual(jax.dtypes.canonicalize_dtype(dtype), val.dtype)

    val = initializer_provider(dtype=dtype)(rng, shape)
    self.assertEqual(shape, jnp.shape(val))
    self.assertEqual(jax.dtypes.canonicalize_dtype(dtype), val.dtype)

  @jtu.sample_product(
    rows=range(4),
    cols=range(4),
    dtype=jtu.dtypes.floating,
  )
  def testInitializerOrthogonalZeroSize(self, rows, cols, dtype):
    rng = random.PRNGKey(0)
    initializer = nn.initializers.orthogonal()
    val = initializer(rng, (rows, cols), dtype)
    assert val.shape == (rows, cols)
    assert val.dtype == dtype

    if jtu.test_device_matches(["tpu", "gpu"]):
      atol = 3e-3
      rtol = 1e-2
    else:
      atol = None
      rtol = None

    if rows <= cols:
      m = val @ val.T
      self.assertAllClose(m, jnp.eye(rows, dtype=dtype), atol=atol, rtol=rtol)

    if cols <= rows:
      m = val.T @ val
      self.assertAllClose(m, jnp.eye(cols, dtype=dtype), atol=atol, rtol=rtol)

  def testVarianceScalingMultiAxis(self):
    rng = random.PRNGKey(0)
    shape = (2, 3, 4, 5)
    initializer = nn.initializers.variance_scaling(
      scale=1.0, mode='fan_avg', distribution='truncated_normal',
      in_axis=(0, 1), out_axis=(-2, -1))
    val = initializer(rng, shape)

    self.assertEqual(shape, jnp.shape(val))

  def testVarianceScalingBatchAxis(self):
    rng = random.PRNGKey(0)
    shape = (2, 3, 4, 5)
    initializer = nn.initializers.variance_scaling(
      scale=1.0, mode='fan_avg', distribution='truncated_normal',
      in_axis=0, out_axis=(2, 3), batch_axis=1)
    val = initializer(rng, shape)

    self.assertEqual(shape, jnp.shape(val))

  def testVarianceScalingError(self):
    rng = random.PRNGKey(0)
    shape = (5,)
    initializer = nn.initializers.variance_scaling(
      scale=1.0, mode='fan_avg', distribution='truncated_normal')

    with self.assertRaisesRegex(
      ValueError,
      "Can't compute input and output sizes of a 1-dimensional"
      " weights tensor with default in_axis. Must be at least 2D or specify"
      " in_axis explicitly.",
    ):
      initializer(rng, shape)

  @jtu.sample_product(
    initializer=[
      nn.initializers.he_normal(),
      nn.initializers.lecun_normal(),
      nn.initializers.glorot_normal(),
    ],
    shape=[
      (8, 0),
      (0, 8),
      (0, 0),
    ],
  )
  def testVarianceScalingDivisionByZero(self, initializer, shape):
    rng = random.PRNGKey(0)
    initializer(rng, shape)

  def testIdentity(self):
    x  = jnp.array([1., 2., 3.])
    self.assertAllClose(nn.identity(x), x, check_dtypes=False)
    grad = jax.grad(nn.identity)(6.0)
    self.assertEqual(grad, 1.)

  def testAccidentalUpcasting(self):
    rng = random.PRNGKey(0)
    shape = (4, 4)
    scalar_param = jnp.array(1.0, dtype=jnp.float32)
    for init_fn in (nn.initializers.uniform(scalar_param, jnp.bfloat16),
                    nn.initializers.normal(scalar_param, jnp.bfloat16),
                    nn.initializers.truncated_normal(scalar_param, jnp.bfloat16),
                   ):
      sub_rng, rng = random.split(rng)
      val = init_fn(sub_rng, shape)
      self.assertEqual(val.dtype, jnp.bfloat16)

if __name__ == "__main__":
  absltest.main(testLoader=jtu.JaxTestLoader())
