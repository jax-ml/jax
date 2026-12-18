# Copyright 2018 The JAX Authors.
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
from __future__ import annotations

from functools import partial
import itertools
import math
import operator
import types
import unittest
from unittest import SkipTest

from absl.testing import absltest
from absl.testing import parameterized

import numpy as np

import jax
from jax import export
from jax import jvp, grad
from jax import lax
import jax.numpy as jnp
from jax.test_util import check_grads

from jax.interpreters import batching
from jax._src import array
from jax._src import config
from jax._src import core
from jax._src import dtypes
from jax._src import lax_reference
from jax._src import literals
from jax._src import test_util as jtu
from jax._src.errors import UnexpectedTracerError
from jax._src.interpreters import mlir
from jax._src.interpreters import pxla
from jax._src.internal_test_util import lax_test_util
from jax._src.lax import lax as lax_internal
from jax._src.lax import utils as lax_utils
from jax._src.lib.mlir.dialects import hlo as stablehlo_dialect
from jax._src.sharding_impls import make_single_device_sharding
from jax._src.util import safe_zip
from jax._src.tree_util import tree_map

config.parse_flags_with_absl()


### lax tests

# We check cases where the preferred type is at least as wide as the input
# type and where both are either both floating-point or both integral,
# which are the only supported configurations.
preferred_type_combinations = [
  (np.float16, np.float16), (np.float16, np.float32), (np.float16, np.float64),
  (dtypes.bfloat16, dtypes.bfloat16), (dtypes.bfloat16, np.float32),
  (dtypes.bfloat16, np.float64), (np.float32, np.float32), (np.float32, np.float64),
  (np.float64, np.float64), (np.int8, np.int8), (np.int8, np.int16), (np.int8, np.int32),
  (np.int8, np.int64), (np.int16, np.int16), (np.int16, np.int32), (np.int16, np.int64),
  (np.int32, np.int32), (np.int32, np.int64), (np.int64, np.int64),
  (np.complex64, np.complex64), (np.complex64, np.complex128), (np.complex128, np.complex128),
  (np.int8, np.float16), (np.int8, dtypes.bfloat16), (np.int8, np.float32), (np.int8, np.float64),
  (np.int16, np.float16), (np.int16, dtypes.bfloat16), (np.int16, np.float32), (np.int16, np.float64),
  (np.int32, np.float32), (np.int32, np.float64), (np.int64, np.float64)]


def _reduce_custom_add(x, y):
  return x + y

def _reduce_custom_mul(x, y):
  return x * y

def _reduce_custom_sub(x, y):
  return x - y

def _reduce_custom_min(x, y):
  return jnp.minimum(x, y)

def _reduce_custom_max(x, y):
  return jnp.maximum(x, y)


class LaxTest(jtu.JaxTestCase):
  """Numerical tests for LAX operations."""

  @parameterized.parameters(itertools.chain.from_iterable(
      jtu.sample_product_testcases(
          [dict(op_name=rec.op, rng_factory=rec.rng_factory)],
          shapes=itertools.chain.from_iterable(
              itertools.combinations_with_replacement(shape_group, rec.nargs)
              for shape_group in lax_test_util.compatible_shapes),
          dtype=rec.dtypes)
      for rec in lax_test_util.lax_ops()))
  def testOp(self, op_name, rng_factory, shapes, dtype):
    if op_name == "fma" and not lax_test_util.backend_supports_fma(dtype):
      raise SkipTest(f"fma not supported for {dtype} on this backend")
    rng = rng_factory(self.rng())
    args_maker = lambda: [rng(shape, dtype) for shape in shapes]
    op = getattr(lax, op_name)
    self._CompileAndCheck(op, args_maker)

  @parameterized.parameters(itertools.chain.from_iterable(
      jtu.sample_product_testcases(
        [dict(op_name=rec.op, rng_factory=rec.rng_factory, tol=rec.tol)],
        shapes=itertools.chain.from_iterable(
          itertools.combinations_with_replacement(shape_group, rec.nargs)
          for shape_group in lax_test_util.compatible_shapes),
        dtype=rec.dtypes)
      for rec in lax_test_util.lax_ops()))
  @jtu.ignore_warning(message="invalid value", category=RuntimeWarning)
  def testOpAgainstNumpy(self, op_name, rng_factory, shapes, dtype, tol):
    if op_name == "fma" and not lax_test_util.backend_supports_fma(dtype):
      raise SkipTest(f"fma not supported for {dtype} on this backend")
    if (not config.enable_x64.value and op_name == "nextafter"
        and dtype == np.float64):
      raise SkipTest("64-bit mode disabled")
    rng = rng_factory(self.rng())
    args_maker = lambda: [rng(shape, dtype) for shape in shapes]
    op = getattr(lax, op_name)
    numpy_op = getattr(lax_reference, op_name)
    tol = tol or jtu.default_tolerance()
    if jtu.test_device_matches(["tpu"]):
      if dtype in (np.float32, np.complex64) and op_name in (
        "acosh", "asinh", "betainc", "cos", "cosh", "digamma", "exp", "exp2", "igamma",
        "igammac", "log", "log2", "log1p", "logistic", "pow", "sin", "sinh", "tan"):
        tol = jtu.join_tolerance(tol, 2e-4)
      elif op_name == "asinh" and dtype == np.float16:
        tol = jtu.join_tolerance(tol, 1e-3)
      elif op_name == "lgamma" and dtype == np.float32:
        tol = jtu.join_tolerance(tol, 1e-3)
    elif op_name == "pow" and dtype == np.complex128:
      tol = jtu.join_tolerance(tol, 2e-15)
    self._CheckAgainstNumpy(numpy_op, op, args_maker, tol=tol)

  @parameterized.parameters(itertools.chain.from_iterable(
      jtu.sample_product_testcases(
          [dict(op_name=rec.op, rng_factory=rec.rng_factory)],
          [dict(dtype=dtype, out_dtype=preferred)
           for dtype, preferred in preferred_type_combinations],
          shapes=itertools.chain.from_iterable(
              itertools.combinations_with_replacement(shape_group, rec.nargs)
              for shape_group in lax_test_util.compatible_shapes))
      for rec in lax_test_util.lax_out_dtype_ops()))
  def testOpOutDtype(self, op_name, rng_factory, shapes, dtype, out_dtype):
    rng = rng_factory(self.rng())
    args_maker = lambda: [rng(shape, dtype) for shape in shapes]
    op = partial(getattr(lax, op_name), out_dtype=out_dtype)
    numpy_op = partial(getattr(lax_reference, op_name), out_dtype=out_dtype)

    self._CheckAgainstNumpy(numpy_op, op, args_maker)
    self._CompileAndCheck(op, args_maker)

  @parameterized.parameters(["logistic", "tanh"])
  def testEvenFunctionGrads(self, op_name):
    op = getattr(lax, op_name)
    x = jnp.arange(0.0, 80.0, 1.0, dtype=jnp.float32)
    high_acc_op = lambda x: op(x, accuracy=lax.AccuracyMode.HIGHEST)
    grads = jax.vmap(jax.grad(high_acc_op))(x)
    neg_grads = jax.vmap(jax.grad(high_acc_op))(-x)
    self.assertAllClose(
        grads, neg_grads, atol=jtu.default_tolerance()[np.dtype(np.float32)], rtol=0.0
    )

  def testTanhSaturatedGrad(self):
    # Regression test for https://github.com/jax-ml/jax/issues/40388.
    # For x <= -9.0109138 in float32, tanh(x) rounds to -1.0. Because the default
    # JVP rule computes the derivative from the forward output y = tanh(x) as
    # (1 + y) * (1 - y), it suffers catastrophic cancellation and returns 0.0.
    # With accuracy=AccuracyMode.HIGHEST, the derivative is computed directly
    # from x as 4 * logistic(2x) * logistic(-2x), preserving the non-zero float32
    # gradient in the saturated region.
    x = jnp.float32(-9.010913848876953)
    expected = jnp.float32(5.9604584379258085e-08)
    default_grad = jax.grad(lax.tanh)(x)
    self.assertEqual(default_grad, 0.0)
    high_acc_grad = jax.grad(
        lambda z: lax.tanh(z, accuracy=lax.AccuracyMode.HIGHEST)
    )(x)
    rtol = (
        2e-6
        if (
            jtu.is_device_tpu()
            and not jtu.is_device_tpu(5, "p")
            and not jtu.is_device_tpu_at_least(6)
        )
        else 1e-6
    )
    self.assertAllClose(high_acc_grad, expected, atol=0.0, rtol=rtol)

  def testTanhGradSymmetry(self):
    # Because tanh(-x) == -tanh(x) and floating-point multiplication is
    # commutative, g * ((1 + tanh(x)) * (1 - tanh(x))) is bit-for-bit identical
    # for +x and -x for any x and any tangent/cotangent g.
    x = jnp.linspace(0.1, 8.9, 100, dtype=jnp.float32)
    g = jnp.full_like(x, 1.3)
    _, jvp_pos = jax.jvp(lax.tanh, (x,), (g,))
    _, jvp_neg = jax.jvp(lax.tanh, (-x,), (g,))
    self.assertArraysEqual(jvp_pos, jvp_neg)
    grad_fn = jax.vmap(jax.grad(lambda z: jnp.float32(1.3) * lax.tanh(z)))
    self.assertArraysEqual(grad_fn(x), grad_fn(-x))

  def testExpm1Grad(self):
    x = jnp.arange(-80.0, 80.0, 1.0, dtype=jnp.float32)
    expected = jax.vmap(jax.grad(lambda x: lax.exp(x, accuracy=lax.AccuracyMode.HIGHEST)))(x)
    actual = jax.vmap(jax.grad(lambda x: lax.expm1(x, accuracy=lax.AccuracyMode.HIGHEST)))(x)
    self.assertAllClose(
        actual, expected, atol=jtu.default_tolerance()[np.dtype(np.float32)], rtol=0.0
    )

  def testExpm1GradDefault(self):
    # Regression test for https://github.com/google/jax/issues/39794
    # The default (non-HIGHEST) gradient path computed `expm1(x) + 1`, which
    # cancels to exactly 0.0 for large-negative x where expm1(x) rounds to -1.0.
    # The analytic derivative is simply exp(x).
    x = jnp.arange(-80.0, 80.0, 1.0, dtype=jnp.float32)
    expected = jax.vmap(jax.grad(lax.exp))(x)
    actual = jax.vmap(jax.grad(lax.expm1))(x)
    self.assertAllClose(
        actual, expected, atol=jtu.default_tolerance()[np.dtype(np.float32)], rtol=0.0
    )

  def testExp2(self):
    x = jnp.array([0.25, 0.5, 1.0, 2.0, 4.0], dtype=jnp.float32)
    ln2 = np.float32(np.log(2.0))
    self.assertAllClose(lax.exp2(x), np.exp2(x))
    self.assertAllClose(
        jax.grad(lambda z: jnp.sum(lax.exp2(z)))(x),
        np.exp2(x) * ln2,
    )

  def testLog2(self):
    x = jnp.array([0.25, 0.5, 1.0, 2.0, 4.0], dtype=jnp.float32)
    ln2 = np.float32(np.log(2.0))
    self.assertAllClose(lax.log2(x), np.log2(x))
    self.assertAllClose(
        jax.grad(lambda z: jnp.sum(lax.log2(z)))(x),
        1.0 / (x * ln2),
    )

  @jtu.sample_product(dtype=lax_test_util.float_dtypes)
  @jtu.ignore_warning(message="invalid value", category=RuntimeWarning)
  def testLogPow(self, dtype):
    # Regression test for https://github.com/jax-ml/jax/issues/41261
    a = np.array([-1.0, -2.0, -2.0, -2.0, 2.0, -1.0], dtype=dtype)
    b = np.array([0.5, 0.5, 3.0, 2.0, 0.5, 0.0], dtype=dtype)
    args_maker = lambda: [a, b]
    tol = {np.float32: 2e-4} if jtu.test_device_matches(["tpu"]) else None
    self._CheckAgainstNumpy(
        lambda x, y: np.log(np.power(x, y)),
        lambda x, y: lax.log(lax.pow(x, y)),
        args_maker,
        tol=tol,
    )
    self._CompileAndCheck(
        lambda x, y: lax.log(lax.pow(x, y)), args_maker, tol=tol
    )

  @parameterized.named_parameters(
      ("f32", jnp.float32, 1.0 + 2**-20, 1.0 - 2**-20, -1.0, -(2**-40), 0.0),
      ("f64", jnp.float64, 1.0 + 2**-30, 1.0 - 2**-30, -1.0, -(2**-60), 0.0),
      # 1.5 * (1 + 2^-7) - 2^-24 is strictly below the bf16 midpoint.
      ("bf16_midpoint", jnp.bfloat16, 1.5, 1.0 + 2**-7, -(2**-24),
       1.5 + 2**-7, 1.5 + 2**-6),
      # (1 - 2^-14) * 2^-126 rounds to 2^-126 in bf16, or 0 under f32 FTZ.
      ("bf16_underflow", jnp.bfloat16, 129.0 * 2**-70, 127.0 * 2**-70, 0.0,
       2**-126, 0.0),
      # 1.5 * (1 + 2^-10) - 2^-24 is strictly below the f16 midpoint.
      ("f16_midpoint", jnp.float16, 1.5, 1.0 + 2**-10, -(2**-24),
       1.5 + 2**-10, 1.5 + 2**-9),
      # Native f16 (fused or unfused) gives 1 + 2^-10; f32 upcast gives 1 + 2^-9.
      ("f16_upcast", jnp.float16, 9.0 / 8.0, 1823.0 / 2048.0, 2**-14 - 2**-24,
       1.0 + 2**-10, 1.0 + 2**-9),
      ("f8_e4m3fn", jnp.float8_e4m3fn, 1.5, 2.0, 0.5, 3.5, 3.5),
      ("f8_e5m2", jnp.float8_e5m2, 1.5, 2.0, 0.5, 3.5, 3.5),
  )
  def testFmaSingleRounding(self, dtype, a, b, c, expected, alt):
    if dtype == jnp.float64 and not config.enable_x64.value:
      raise SkipTest("64-bit mode disabled")
    if dtype == jnp.float64:
      self.assertEqual(lax_reference._float64_fma_scalar(a, b, c), expected)
    a, b, c, expected, alt = (
        jnp.asarray(v, dtype=dtype) for v in (a, b, c, expected, alt)
    )
    self.assertEqual(lax_reference.fma(a, b, c), np.asarray(expected))
    if lax_test_util.backend_supports_fma(dtype):
      self.assertEqual(lax.fma(a, b, c), expected)
      self.assertEqual(jax.jit(lax.fma)(a, b, c), expected)
    self.assertIn(lax.fmuladd(a, b, c), (expected, alt))
    self.assertIn(jax.jit(lax.fmuladd)(a, b, c), (expected, alt))

  @parameterized.parameters([lax.fma, lax.fmuladd])
  def testFmaJvpMixedShapes(self, op):
    if op is lax.fma and not lax_test_util.backend_supports_fma(jnp.float32):
      raise SkipTest("fma not supported on this backend")
    a = jnp.float32(2.0)
    b = jnp.float32(3.0)
    c = jnp.ones((3, 4), dtype=jnp.float32)
    da = jnp.float32(0.5)
    db = jnp.float32(0.25)

    p_out, t_out = jax.jvp(lambda x, y: op(x, y, c), (a, b), (da, db))
    self.assertEqual(p_out.shape, (3, 4))
    self.assertEqual(t_out.shape, (3, 4))
    self.assertAllClose(t_out, jnp.full((3, 4), da * b + a * db))

    p_out_a, t_out_a = jax.jvp(lambda x: op(x, b, c), (a,), (da,))
    self.assertEqual(p_out_a.shape, (3, 4))
    self.assertEqual(t_out_a.shape, (3, 4))
    self.assertAllClose(t_out_a, jnp.full((3, 4), da * b))

    a_arr = jnp.ones((3, 4), dtype=jnp.float32)
    c_scalar = jnp.float32(1.0)
    dc = jnp.float32(0.75)
    p_out_c, t_out_c = jax.jvp(
        lambda z: op(a_arr, b, z), (c_scalar,), (dc,))
    self.assertEqual(p_out_c.shape, (3, 4))
    self.assertEqual(t_out_c.shape, (3, 4))
    self.assertAllClose(t_out_c, jnp.full((3, 4), dc))

  @parameterized.parameters([lax.fma, lax.fmuladd])
  def testFmaLinearTranspose(self, op):
    a = jnp.arange(3, dtype=jnp.float32).reshape(3, 1)
    b = jnp.arange(4, dtype=jnp.float32).reshape(1, 4)
    c = jnp.float32(2.0)
    ct = jnp.arange(12, dtype=jnp.float32).reshape(3, 4)

    t_ac = jax.linear_transpose(lambda x, z: op(x, b, z), a, c)
    da, dc = t_ac(ct)
    self.assertEqual(da.shape, (3, 1))
    self.assertEqual(dc.shape, ())
    self.assertAllClose(da, jnp.sum(ct * b, axis=1, keepdims=True))
    self.assertAllClose(dc, jnp.sum(ct))

    t_bc = jax.linear_transpose(lambda y, z: op(a, y, z), b, c)
    db, dc2 = t_bc(ct)
    self.assertEqual(db.shape, (1, 4))
    self.assertEqual(dc2.shape, ())
    self.assertAllClose(db, jnp.sum(a * ct, axis=0, keepdims=True))
    self.assertAllClose(dc2, jnp.sum(ct))

  def testFmuladdPlatformLowering(self):
    if not jtu.stablehlo_version_at_least("1.24.0"):
      self.skipTest("Requires StableHLO >= 1.24.0")
    f = jax.jit(lax.fmuladd)
    a32 = jnp.ones((2, 3), dtype=jnp.float32)
    for platform in ("cpu", "cuda", "rocm"):
      hlo_text = f.trace(a32, a32, a32).lower(lowering_platforms=(platform,)).as_text()
      self.assertIn("stablehlo.fma", hlo_text)
      self.assertNotIn("stablehlo.convert", hlo_text)
    tpu_hlo = f.trace(a32, a32, a32).lower(lowering_platforms=("tpu",)).as_text()
    self.assertIn("stablehlo.multiply", tpu_hlo)
    self.assertIn("stablehlo.add", tpu_hlo)
    self.assertNotIn("stablehlo.fma", tpu_hlo)

    exported = export.export(f, platforms=("cpu", "cuda", "tpu"))(a32, a32, a32)
    self.assertNotIn("stablehlo.fma", exported.mlir_module())

    a16 = jnp.ones((2, 3), dtype=jnp.float16)
    cpu_f16_hlo = f.trace(a16, a16, a16).lower(lowering_platforms=("cpu",)).as_text()
    self.assertIn("stablehlo.convert", cpu_f16_hlo)
    self.assertIn("stablehlo.fma", cpu_f16_hlo)
    for platform in ("cuda", "rocm"):
      gpu_f16_hlo = f.trace(a16, a16, a16).lower(lowering_platforms=(platform,)).as_text()
      self.assertIn("stablehlo.fma", gpu_f16_hlo)
      self.assertNotIn("stablehlo.convert", gpu_f16_hlo)

    abf16 = jnp.ones((2, 3), dtype=jnp.bfloat16)
    for platform in ("cpu", "cuda", "rocm"):
      bf16_hlo = f.trace(abf16, abf16, abf16).lower(lowering_platforms=(platform,)).as_text()
      self.assertIn("stablehlo.convert", bf16_hlo)
      self.assertIn("stablehlo.fma", bf16_hlo)
    tpu_bf16_hlo = f.trace(abf16, abf16, abf16).lower(lowering_platforms=("tpu",)).as_text()
    self.assertIn("stablehlo.multiply", tpu_bf16_hlo)
    self.assertIn("stablehlo.add", tpu_bf16_hlo)
    self.assertNotIn("stablehlo.fma", tpu_bf16_hlo)

    proxy_module_ctx = mlir.ModuleContext(
        platforms=("cpu",),
        backend=types.SimpleNamespace(
            platform="cpu", runtime_type="proxy/pjrt_cpu"
        ),  # type: ignore[arg-type]
        axis_context=None,  # type: ignore[arg-type]
        keepalives=[],
        channel_iterator=itertools.count(1),
        host_callbacks=[],
        lowering_parameters=mlir.LoweringParameters(),
    )
    proxy_rule_ctx = mlir.LoweringRuleContext(
        module_context=proxy_module_ctx,
        name_stack=mlir.source_info_util.NameStack(),
        traceback=None,
        primitive=None,
        avals_in=(),
        avals_out=(),
        tokens_in=mlir.TokenSet(),
        tokens_out=None,
        const_lowering={},
    )
    self.assertTrue(proxy_rule_ctx.is_forward_compat())

  @jtu.sample_product(dtype=lax_test_util.int_dtypes + lax_test_util.uint_dtypes)
  @jtu.thread_unsafe_test()  # mock.patch mutates module-global lax_internal.xla_version
  def testMulhiForwardCompatLowering(self, dtype):
    info = dtypes.iinfo(dtype)
    if not config.enable_x64.value and info.bits == 64:
      self.skipTest("64-bit mode disabled")
    half = 1 << (info.bits // 2)
    if dtypes.issubdtype(dtype, np.signedinteger):
      edge_vals = [info.min, info.min + 1, -half, -1, 0, 1, half, info.max - 1, info.max]
    else:
      edge_vals = [0, 1, half - 1, half, info.max - 1, info.max]
    edge = np.array(edge_vals, dtype=dtype)
    x_edge, y_edge = edge[:, None], edge[None, :]
    rng = jtu.rand_fullrange(self.rng())
    x_rand, y_rand = rng((3, 4), dtype), rng((3, 4), dtype)

    for x, y in [(x_edge, y_edge), (x_rand, y_rand)]:
      expected = lax_reference.mulhi(x, y)

      exported = export.export(jax.jit(lax.mulhi))(x, y)
      self.assertNotIn("chlo.mulhi", exported.mlir_module())
      self.assertArraysEqual(exported.call(x, y), expected)

  # TODO test shift_left, shift_right_arithmetic, shift_right_logical

  @jtu.sample_product(
    [dict(from_dtype=from_dtype, to_dtype=to_dtype)
     for from_dtype, to_dtype in itertools.product(
      [None, np.float32, np.int32, "float32", "int32"], repeat=2)],
    weak_type=[False, True],
  )
  def testConvertElementType(self, from_dtype, to_dtype, weak_type):
    rng = jtu.rand_default(self.rng())
    args_maker = lambda: [rng((2, 3), from_dtype)]
    to_dtype_canonicalized = (
        dtypes.canonicalize_dtype(to_dtype) if to_dtype is not None else None
    )
    op = lambda x: lax_internal._convert_element_type(
        x, to_dtype_canonicalized, weak_type
    )
    self._CompileAndCheck(op, args_maker)

    x = rng((1,), from_dtype)
    out = op(x)
    self.assertEqual(out.dtype, dtypes.canonicalize_dtype(to_dtype or x.dtype))
    self.assertEqual(out.aval.weak_type, weak_type)

  def testConvertElementTypeOOB(self):
    out = lax.convert_element_type(2 ** 32, 'int32')
    self.assertEqual(out, 0)

  def testConvertElementTypeNanToInt(self):
    # TODO(phawkins): raise a ValueError in the future
    lax.convert_element_type(np.nan, np.int32)
    lax.convert_element_type(jnp.bfloat16(np.nan), np.int32)
    with jtu.ignore_warning(category=np.exceptions.ComplexWarning):
      for re, im in [(np.nan, 0.0), (0.0, np.nan), (np.nan, np.nan)]:
        lax.convert_element_type(complex(re, im), np.int32)

  @jtu.sample_product(
    [dict(from_dtype=from_dtype, to_dtype=to_dtype)
     for from_dtype, to_dtype in itertools.product(
      [np.float32, np.int32, "float32", "int32"], repeat=2)],
  )
  def testConvertElementTypeAgainstNumpy(self, from_dtype, to_dtype):
    rng = jtu.rand_default(self.rng())
    args_maker = lambda: [rng((2, 3), from_dtype)]
    op = lambda x: lax.convert_element_type(x, to_dtype)
    numpy_op = lambda x: lax_reference.convert_element_type(x, to_dtype)
    self._CheckAgainstNumpy(numpy_op, op, args_maker)

  @jtu.sample_product(
    from_dtype=['int4', 'uint4'] + jtu.dtypes.all_floating + jtu.dtypes.all_integer + jtu.dtypes.all_unsigned,
    to_dtype=['int4', 'uint4'] + jtu.dtypes.all_floating + jtu.dtypes.all_integer + jtu.dtypes.all_unsigned,
    shape = [(), (2,), (2, 3)]
  )
  def testBitcastConvertType(self, from_dtype, to_dtype, shape):
    rng = jtu.rand_default(self.rng())
    nbits_in = dtypes.itemsize_bits(from_dtype)
    nbits_out = dtypes.itemsize_bits(to_dtype)
    if nbits_in < nbits_out:
      shape = (*shape, nbits_out // nbits_in)
    args_maker = lambda: [rng(shape, from_dtype)]
    jnp_op = lambda x: lax.bitcast_convert_type(x, to_dtype)
    self._CompileAndCheck(jnp_op, args_maker)

    # Test the shape and dtype of the output. We avoid testing the values here
    # because the bitwise representation may vary from platform to platform.
    out = jnp_op(*args_maker())
    if nbits_in == nbits_out:
      expected_shape = shape
    elif nbits_in < nbits_out:
      expected_shape = shape[:-1]
    else:
      expected_shape = (*shape, nbits_in // nbits_out)
    self.assertEqual(out.dtype, to_dtype)
    self.assertEqual(out.shape, expected_shape)

  @jtu.sample_product(
    [dict(from_dtype=from_dtype, to_dtype=to_dtype)
     for from_dtype, to_dtype in itertools.product(
       ['int4', 'uint4', np.int8, np.uint8, np.int32, np.float16, np.float32],
       repeat=2)],
    shape=[(4,), (2, 4), (2, 3, 4)]
  )
  def testBitcastConvertTypeAgainstNumpy(self, from_dtype, to_dtype, shape):
    nbits_in = dtypes.itemsize_bits(from_dtype)
    nbits_out = dtypes.itemsize_bits(to_dtype)
    if nbits_in < nbits_out:
      shape = (*shape, nbits_out // nbits_in)
    rng = jtu.rand_default(self.rng())
    args_maker = lambda: [rng(shape, from_dtype)]
    jnp_op = lambda x: lax.bitcast_convert_type(x, to_dtype)
    np_op = lambda x: lax_reference.bitcast_convert_type(x, to_dtype)
    self._CheckAgainstNumpy(np_op, jnp_op, args_maker)

  @jtu.sample_product(
    [dict(from_dtype=from_dtype, to_dtype=to_dtype)
     for from_dtype, to_dtype in itertools.product(
       [np.float32, np.int32, "float32", "int32"], repeat=2)],
    weak_type=[False, True],
  )
  def testBitcastConvertWeakType(self, from_dtype, to_dtype, weak_type):
    rng = jtu.rand_default(self.rng())
    x_in = lax_internal._convert_element_type(rng((2, 3), np.dtype(from_dtype)),
                                              weak_type=weak_type)
    op = lambda x: lax.bitcast_convert_type(x, to_dtype)
    self.assertEqual(dtypes.is_weakly_typed(x_in), weak_type)
    x_out = op(x_in)
    self.assertEqual(dtypes.is_weakly_typed(x_out), False)
    x_out_jit = jax.jit(op)(x_in)
    self.assertEqual(dtypes.is_weakly_typed(x_out_jit), False)

  @jtu.sample_product(
    [dict(min_shape=min_shape, operand_shape=operand_shape, max_shape=max_shape)
     for min_shape, operand_shape, max_shape in [
          [(), (2, 3), ()],
          [(2, 3), (2, 3), ()],
          [(), (2, 3), (2, 3)],
          [(2, 3), (2, 3), (2, 3)],
     ]],
    dtype=lax_test_util.default_dtypes,
  )
  def testClamp(self, min_shape, operand_shape, max_shape, dtype):
    rng = jtu.rand_default(self.rng())
    shapes = [min_shape, operand_shape, max_shape]
    args_maker = lambda: [rng(shape, dtype) for shape in shapes]
    self._CompileAndCheck(lax.clamp, args_maker)

  @jtu.sample_product(
    [dict(min_shape=min_shape, operand_shape=operand_shape, max_shape=max_shape)
     for min_shape, operand_shape, max_shape in [
          [(), (2, 3), ()],
          [(2, 3), (2, 3), ()],
          [(), (2, 3), (2, 3)],
          [(2, 3), (2, 3), (2, 3)],
     ]],
    dtype=lax_test_util.default_dtypes,
  )
  def testClampAgainstNumpy(self, min_shape, operand_shape, max_shape, dtype):
    rng = jtu.rand_default(self.rng())
    shapes = [min_shape, operand_shape, max_shape]
    args_maker = lambda: [rng(shape, dtype) for shape in shapes]
    self._CheckAgainstNumpy(lax_reference.clamp, lax.clamp, args_maker)

  @jtu.sample_product(
    [dict(base_shape=shape, dim=dim) for shape in [(4,), (3, 4), (2, 3, 4)]
     for dim in range(len(shape))],
    num_arrs=[3],
    dtype=lax_test_util.default_dtypes,
  )
  def testConcatenate(self, dim, base_shape, dtype, num_arrs):
    rng = jtu.rand_default(self.rng())
    shapes = [base_shape[:dim] + (size,) + base_shape[dim+1:]
              for size, _ in zip(itertools.cycle([3, 1, 4]), range(num_arrs))]
    args_maker = lambda: [rng(shape, dtype) for shape in shapes]
    op = lambda *args: lax.concatenate(args, dim)
    self._CompileAndCheck(op, args_maker)

  @jtu.sample_product(
    [dict(base_shape=shape, dim=dim) for shape in [(4,), (3, 4), (2, 3, 4)]
     for dim in range(len(shape))],
    num_arrs=[3],
    dtype=lax_test_util.default_dtypes,
  )
  def testConcatenateAgainstNumpy(self, dim, base_shape, dtype, num_arrs):
    rng = jtu.rand_default(self.rng())
    shapes = [base_shape[:dim] + (size,) + base_shape[dim+1:]
              for size, _ in zip(itertools.cycle([3, 1, 4]), range(num_arrs))]
    args_maker = lambda: [rng(shape, dtype) for shape in shapes]
    op = lambda *args: lax.concatenate(args, dim)
    numpy_op = lambda *args: lax_reference.concatenate(args, dim)
    self._CheckAgainstNumpy(numpy_op, op, args_maker)

  @jtu.sample_product(
    [dict(base_shape=shape, axis=axis) for shape in [(4,), (3, 4), (2, 3, 4)]
     for axis in range(len(shape))],
    num_pieces=range(3),
    dtype=lax_test_util.default_dtypes,
  )
  def testSplit(self, axis, base_shape, dtype, num_pieces):
    sizes = jtu.rand_int(self.rng(), 5)((num_pieces + 1,), np.int64)
    shape = list(base_shape)
    shape[axis] = np.sum(sizes)
    rng = jtu.rand_default(self.rng())
    args_maker = lambda: [rng(shape, dtype)]
    op = lambda x: lax.split(x, sizes, axis=axis)
    def numpy_op(x):
      return np.split(x, np.cumsum(sizes[:-1]), axis=axis)
    self._CompileAndCheck(op, args_maker)
    self._CheckAgainstNumpy(numpy_op, op, args_maker)

  def testSplitErrors(self):
    with self.assertRaisesRegex(ValueError,
                                "Sizes passed to split must be nonnegative"):
      lax.split(np.arange(5), [-1])
    with self.assertRaisesRegex(ValueError, "Sum of sizes 6 must be equal"):
      lax.split(np.arange(5), [6])
    with self.assertRaisesRegex(ValueError, "axis 1 is out of bounds"):
      lax.split(np.arange(5), sizes=(), axis=1)

  @jtu.sample_product(
      [
          dict(lhs_shape=(b, i, 9, 10), rhs_shape=(j, i, 4, 5))
          for b, i, j in itertools.product([2, 3], repeat=3)
      ],
      dtype=lax_test_util.float_dtypes,
      strides=[(1, 1), (1, 2), (2, 1)],
      padding=["VALID", "SAME", "SAME_LOWER"],
  )
  def testConv(self, lhs_shape, rhs_shape, dtype, strides, padding):
    rng = jtu.rand_small(self.rng())
    args_maker = lambda: [rng(lhs_shape, dtype), rng(rhs_shape, dtype)]

    def fun(lhs, rhs):
      return lax.conv(lhs, rhs, strides, padding)

    self._CompileAndCheck(fun, args_maker)

  @jtu.sample_product(
    [dict(lhs_shape=(b, i, 9, 10), rhs_shape=(j, i, 4, 5))
     for b, i, j in itertools.product([2, 3], repeat=3)],
    [dict(dtype=dtype, preferred_element_type=preferred)
     for dtype, preferred in preferred_type_combinations]
  )
  @jax.default_matmul_precision("float32")
  def testConvPreferredElement(self, lhs_shape, rhs_shape, dtype, preferred_element_type):
    if (not config.enable_x64.value and
       (dtype == np.float64 or preferred_element_type == np.float64
        or dtype == np.int64 or preferred_element_type == np.int64
        or dtype == np.complex128 or preferred_element_type == np.complex128)):
      raise SkipTest("64-bit mode disabled")
    if (jtu.test_device_matches(["tpu"]) and
       (dtype == np.complex128 or preferred_element_type == np.complex128)):
      raise SkipTest("np.complex128 is not yet supported on TPU")
    if jtu.test_device_matches(["gpu"]) and np.issubdtype(dtype, np.integer):
      # TODO(b/183565702): Support integer convolutions on CPU/GPU.
      raise SkipTest("Integer convolution not yet supported on GPU")
    # x64 implementation is only accurate to ~float32 precision for this case.
    if dtype == np.complex64 and preferred_element_type == np.complex128:
      tol = 1e-5
    else:
      tol = {np.float64: 1e-14}
    if (jtu.test_device_matches(["tpu"]) and dtype == np.float16 and
        preferred_element_type == np.float32):
      tol = 2e-3
    if (jtu.test_device_matches(["tpu"]) and dtype == jnp.bfloat16 and
        preferred_element_type == np.float32):
      tol = 1e-5

    rng = jtu.rand_default(self.rng())
    x = rng(lhs_shape, dtype)
    y = rng(rhs_shape, dtype)
    # We first compute the conv when both inputs are a lower-precision type and
    # preferred_element_type is a higher-precision type. We then compute results
    # where the inputs are first upcast to the higher-precision type and no
    # `preferred_element_type` is given. We expect the result to be extremely
    # similar given the semantics of `preferred_element_type`.
    result_with_preferred_type = lax.conv(
      x, y, (1, 1), "VALID",
      preferred_element_type=preferred_element_type)
    result_with_upcast_inputs = lax.conv(
      x.astype(preferred_element_type),
      y.astype(preferred_element_type),
      (1, 1), "VALID")
    self.assertArraysAllClose(
      result_with_preferred_type, result_with_upcast_inputs, rtol=tol, atol=tol)

  @jtu.sample_product(
    [dict(lhs_shape=(b, i, 9, 10), rhs_shape=(j, i, 4, 5))
     for b, i, j in itertools.product([2, 3], repeat=3)],
    dtype=lax_test_util.float_dtypes,
    strides=[(1, 1), (1, 2), (2, 1)],
    padding=["VALID", "SAME"],
  )
  def testConvAgainstNumpy(self, lhs_shape, rhs_shape, dtype, strides, padding):
    rng = jtu.rand_small(self.rng())
    args_maker = lambda: [rng(lhs_shape, dtype), rng(rhs_shape, dtype)]
    op = lambda lhs, rhs: lax.conv(lhs, rhs, strides, padding)
    numpy_op = lambda lhs, rhs: lax_reference.conv(lhs, rhs, strides, padding)
    self._CheckAgainstNumpy(numpy_op, op, args_maker)

  @jtu.sample_product(
    [dict(lhs_shape=(b, i, 9, 10), rhs_shape=(j, i, 4, 5))
     for b, i, j in itertools.product([1, 2, 3], repeat=3)],
    dtype=lax_test_util.float_dtypes,
    strides=[(1, 1), (1, 2), (2, 1)],
    padding=[((0, 0), (0, 0)), ((1, 2), (2, 0))],
    lhs_dilation=[(1, 1), (1, 2), (2, 2)],
    rhs_dilation=[(1, 1), (1, 2), (2, 2)],
  )
  def testConvWithGeneralPadding(self, lhs_shape, rhs_shape, dtype, strides,
                                 padding, lhs_dilation, rhs_dilation):
    rng = jtu.rand_small(self.rng())
    args_maker = lambda: [rng(lhs_shape, dtype), rng(rhs_shape, dtype)]

    def fun(lhs, rhs):
      return lax.conv_with_general_padding(
          lhs, rhs, strides, padding, lhs_dilation, rhs_dilation)

    self._CompileAndCheck(fun, args_maker)

  @jtu.sample_product(
    [dict(lhs_shape=(b, i, 9, 10), rhs_shape=(j, i, 4, 5))
     for b, i, j in itertools.product([1, 2, 3], repeat=3)],
    dtype=[np.float32],
    strides=[(1, 1), (1, 2), (2, 1)],
    padding=[((0, 0), (0, 0)), ((1, 2), (2, 0))],
    lhs_dilation=[(1, 1), (1, 2), (2, 2)],
    rhs_dilation=[(1, 1), (1, 2), (2, 2)],
  )
  def testConvWithGeneralPaddingAgainstNumpy(
      self, lhs_shape, rhs_shape, dtype, strides, padding, lhs_dilation,
      rhs_dilation):
    rng = jtu.rand_small(self.rng())
    args_maker = lambda: [rng(lhs_shape, dtype), rng(rhs_shape, dtype)]

    def fun(lhs, rhs):
      return lax.conv_with_general_padding(
          lhs, rhs, strides, padding, lhs_dilation, rhs_dilation,
          precision=lax.Precision.HIGHEST)

    def numpy_fun(lhs, rhs):
      return lax_reference.conv_with_general_padding(
          lhs, rhs, strides, padding, lhs_dilation, rhs_dilation)

    self._CheckAgainstNumpy(numpy_fun, fun, args_maker)

  @jtu.sample_product(
      [
          dict(
              lhs_shape=(b * batch_group_count, i * feature_group_count),
              rhs_shape=(j * feature_group_count * batch_group_count, i),
              batch_group_count=batch_group_count,
              feature_group_count=feature_group_count,
          )
          for batch_group_count, feature_group_count in [(1, 1), (2, 1), (1, 2)]
          for b, i, j in itertools.product([2, 3], repeat=3)
      ],
      [dict(dimension_numbers=("NC", "OI", "NC"), perms=([0, 1], [0, 1]))],
      dtype=lax_test_util.all_dtypes,
  )
  def testConvGeneralDilated0D(self, lhs_shape, rhs_shape, dtype,
                               feature_group_count, batch_group_count,
                               dimension_numbers, perms):
    if np.issubdtype(dtype, np.integer) or np.issubdtype(dtype, np.bool_):
      # TODO(b/183565702): Support integer convolutions on CPU/GPU.
      if jtu.test_device_matches(["gpu"]):
        raise SkipTest("Integer convolution not yet supported on GPU")
    rng = jtu.rand_small(self.rng())
    lhs_perm, rhs_perm = perms  # permute to compatible shapes

    def args_maker():
      return [lax.transpose(rng(lhs_shape, dtype), lhs_perm),
              lax.transpose(rng(rhs_shape, dtype), rhs_perm)]

    def fun(lhs, rhs):
      return lax.conv_general_dilated(
          lhs, rhs, window_strides=(), padding=(),
          dimension_numbers=dimension_numbers,
          feature_group_count=feature_group_count,
          batch_group_count=batch_group_count)

    self._CompileAndCheck(fun, args_maker)

  @jtu.sample_product(
      [
          dict(
              lhs_shape=(b * batch_group_count, i * feature_group_count, 9, w),
              rhs_shape=(j * feature_group_count * batch_group_count, i, 4, 5),
              batch_group_count=batch_group_count,
              feature_group_count=feature_group_count,
          )
          for batch_group_count, feature_group_count in [(1, 1), (2, 1), (1, 2)]
          for w in [0, 10]
          for b, i, j in itertools.product([2, 3], repeat=3)
      ],
      [
          dict(
              dimension_numbers=("NCHW", "OIHW", "NCHW"),
              perms=([0, 1, 2, 3], [0, 1, 2, 3]),
          ),
          dict(
              dimension_numbers=("NHWC", "HWIO", "NHWC"),
              perms=([0, 2, 3, 1], [2, 3, 1, 0]),
          ),
          dict(
              dimension_numbers=("NCHW", "HWIO", "NHWC"),
              perms=([0, 1, 2, 3], [2, 3, 1, 0]),
          ),
      ],
      dtype=lax_test_util.all_dtypes,
      strides=[(1, 1), (2, 1)],
      padding=[((1, 2), (2, 0)), ((10, 8), (7, 13))],
      lhs_dilation=[(1, 1), (1, 2), (1, 4)],
      rhs_dilation=[(1, 1), (1, 2), (1, 4)],
  )
  def testConvGeneralDilated(self, lhs_shape, rhs_shape, dtype, strides,
                             padding, lhs_dilation, rhs_dilation,
                             feature_group_count, batch_group_count,
                             dimension_numbers, perms):
    if np.issubdtype(dtype, np.integer) or np.issubdtype(dtype, np.bool_):
      # TODO(b/183565702): Support integer convolutions on CPU/GPU.
      if jtu.test_device_matches(["gpu"]):
        raise SkipTest("Integer convolution not yet supported on GPU")
    rng = jtu.rand_small(self.rng())
    lhs_perm, rhs_perm = perms  # permute to compatible shapes

    def args_maker():
      return [lax.transpose(rng(lhs_shape, dtype), lhs_perm),
              lax.transpose(rng(rhs_shape, dtype), rhs_perm)]

    def fun(lhs, rhs):
      return lax.conv_general_dilated(
          lhs, rhs, strides, padding, lhs_dilation, rhs_dilation,
          dimension_numbers, feature_group_count=feature_group_count,
          batch_group_count=batch_group_count)

    self._CompileAndCheck(fun, args_maker)

  @jax.default_matmul_precision("float32")
  def testConvGeneralDilatedPatchesOverlapping1D(self):
    lhs = np.array([[1]], np.float32).reshape((1, 1))
    patches = lax.conv_general_dilated_patches(
      lhs=lhs,
      filter_shape=(),
      window_strides=(),
      padding='SAME'
    )
    self.assertAllClose(lhs, patches)

    dn = ('NHC', 'OIH', 'NHC')
    lhs = np.array([1, 2, 3, 4, 5], np.float32).reshape((1, -1, 1))

    patches = lax.conv_general_dilated_patches(
        lhs=lhs,
        filter_shape=(2,),
        window_strides=(2,),
        padding='VALID',
        dimension_numbers=dn
    )
    self.assertAllClose(
        np.array([[1, 2],
                  [3, 4]], np.float32).reshape((1, 2, 2)), patches)

    patches = lax.conv_general_dilated_patches(
        lhs=lhs,
        filter_shape=(3,),
        window_strides=(1,),
        padding='SAME',
        dimension_numbers=dn
    )
    self.assertAllClose(
        np.array([[0, 1, 2],
                  [1, 2, 3],
                  [2, 3, 4],
                  [3, 4, 5],
                  [4, 5, 0]], np.float32).reshape((1, 5, 3)), patches)

    patches = lax.conv_general_dilated_patches(
        lhs=lhs,
        filter_shape=(3,),
        window_strides=(1,),
        padding='SAME',
        rhs_dilation=(2,),
        dimension_numbers=dn
    )
    self.assertAllClose(
        np.array([[0, 1, 3],
                  [0, 2, 4],
                  [1, 3, 5],
                  [2, 4, 0],
                  [3, 5, 0]], np.float32).reshape((1, 5, 3)), patches)

  def testConvGeneralDilatedPatchesOverlapping2D(self):
    lhs = np.array([[1, 2, 3],
                    [4, 5, 6]], np.float32).reshape((1, 2, 3, 1))
    patches = lax.conv_general_dilated_patches(
        lhs=lhs,
        filter_shape=(2, 2),
        window_strides=(1, 1),
        padding='SAME',
        dimension_numbers=('NHWC', 'OIHW', 'NHWC')
    )
    self.assertAllClose(np.array([[1, 2, 4, 5],
                                  [2, 3, 5, 6],
                                  [3, 0, 6, 0],
                                  [4, 5, 0, 0],
                                  [5, 6, 0, 0],
                                  [6, 0, 0, 0]],
                                 np.float32).reshape((1, 2, 3, 4)), patches)

  @jtu.sample_product(
      [
          dict(
              lhs_shape=lhs_shape,
              filter_shape=filter_shape,
              strides=strides,
              padding=padding,
              dimension_numbers=dim_nums,
          )
          for lhs_shape, filter_shape, strides, padding, dim_nums in [
              ((2, 5), (), (), [], ("NC", "OI", "CN")),
              ((2, 3, 4), (2,), (2,), [(0, 2)], ("CNH", "OHI", "HNC")),
              (
                  (3, 1, 4, 5),
                  (1, 3),
                  (1, 3),
                  [(3, 1), (2, 2)],
                  ("NCHW", "OIHW", "NCHW"),
              ),
              ((3, 2, 5, 6), (4, 3), (4, 3), [(5, 2), (2, 4)], None),
              (
                  (1, 2, 3, 4),
                  (1, 1),
                  (1, 1),
                  [(0, 0), (0, 0)],
                  ("NCWH", "OHWI", "CNHW"),
              ),
              (
                  (1, 2, 3, 4),
                  (3, 2),
                  (1, 1),
                  [(0, 0), (0, 0)],
                  ("CWHN", "HOWI", "NCHW"),
              ),
              (
                  (2, 3, 4, 5, 6),
                  (2, 1, 3),
                  (2, 1, 3),
                  [(1, 2), (5, 3), (3, 5)],
                  ("NHWDC", "HDIWO", "DCWNH"),
              ),
          ]
      ],
      dtype=lax_test_util.all_dtypes,
      precision=[
          None,
          lax.Precision.DEFAULT,
          lax.Precision.HIGH,
          lax.Precision.HIGHEST,
      ],
  )
  def testConvGeneralDilatedPatchesNonOverlapping(self,
                                                  lhs_shape,
                                                  filter_shape,
                                                  dtype,
                                                  strides,
                                                  padding,
                                                  dimension_numbers,
                                                  precision):
    if np.issubdtype(dtype, np.integer) or np.issubdtype(dtype, np.bool_):
      # TODO(b/183565702): Support integer convolutions on CPU/GPU.
      if jtu.test_device_matches(["gpu"]):
        raise SkipTest("Integer convolution not yet supported on GPU")
    rng = jtu.rand_small(self.rng())
    lhs = rng(lhs_shape, dtype)

    if dimension_numbers is None:
      lhs_spec, rhs_spec, out_spec = "NCHW", "OIHW", "NCHW"
    else:
      lhs_spec, rhs_spec, out_spec = dimension_numbers

    filter_spec = ''.join(c for c in rhs_spec if c not in ('I', 'O'))
    patches_spec = out_spec.replace('C', 'C' + filter_spec.lower())

    full_padding = []
    for c in lhs_spec:
      if c in ('N', 'C'):
        full_padding += [(0, 0)]
      else:
        full_padding += [padding[filter_spec.index(c)]]

    lhs_padded = np.pad(lhs, full_padding, 'constant')
    out = lax.transpose(lhs_padded, [lhs_spec.index(c) for c in out_spec])

    patches = lax.conv_general_dilated_patches(
        lhs=lhs,
        filter_shape=filter_shape,
        window_strides=strides,
        padding=padding,
        dimension_numbers=dimension_numbers,
        precision=precision
    )

    source = []

    # Test that output spatial shape is factored into `#patches x patch_size`.
    for c in out_spec:
      out_c = out.shape[out_spec.index(c)]
      patch_c = patches.shape[out_spec.index(c)]

      if c == 'N':
        self.assertEqual(out_c, patch_c)
      elif c == 'C':
        self.assertEqual(out_c * math.prod(filter_shape), patch_c)
      else:
        self.assertEqual(out_c, patch_c * filter_shape[filter_spec.index(c)])

        source += [patches_spec.index(c), patches_spec.index(c.lower())]

    # Test that stacking patches together gives the source image, padded.
    c = out_spec.index('C')
    patches = patches.reshape(patches.shape[:c] +
                              (lhs_shape[lhs_spec.index('C')],) +
                              filter_shape +
                              patches.shape[c + 1:]
                              )
    patches = np.moveaxis(patches, source, range(len(source)))
    for i in range(len(filter_shape)):
      patches = patches.reshape(patches.shape[:i] + (-1,) +
                                patches.shape[2 + i:])
    patches = np.moveaxis(
        patches,
        range(len(filter_shape)),
        [out_spec.index(c) for c in out_spec if c not in ('N', 'C')])
    tol = None
    if jtu.test_device_matches(["tpu", "gpu"]) and precision in (
        None,
        lax.Precision.DEFAULT,
    ):
      tol = 1e-3
    self.assertAllClose(out, patches, atol=tol, rtol=tol)

  @jtu.sample_product(
      [
          dict(n=n, lhs_spec=lhs_spec, rhs_spec=rhs_spec, out_spec=out_spec)
          for n in [1, 2]
          for lhs_spec in [
              "".join(s) for s in itertools.permutations("NCHWD"[: n + 2])
          ]
          for rhs_spec in [
              "".join(s) for s in itertools.permutations("OIHWDX"[: n + 2])
          ]
          for out_spec in [
              "".join(s) for s in itertools.permutations("NCHWDX"[: n + 2])
          ]
      ],
      dtype=lax_test_util.inexact_dtypes,
      precision=[
          None,
          lax.Precision.DEFAULT,
          lax.Precision.HIGH,
          lax.Precision.HIGHEST,
          (lax.Precision.DEFAULT, lax.Precision.HIGHEST),
      ],
      padding=["SAME", "VALID"],
  )
  def testConvGeneralDilatedLocal(self, dtype, precision, n, padding, lhs_spec,
                                  rhs_spec, out_spec):
    """Make sure LCN with tiled CNN kernel matches CNN."""
    lhs_spec_default = 'NCHWDX'[:n + 2]
    rhs_spec_default = 'OIHWDX'[:n + 2]

    rng = jtu.rand_small(self.rng())

    lhs_default = rng((2, 4, 7, 6, 5, 8)[:n + 2], dtype)
    rhs_default = rng((5, 4, 2, 3, 1, 2)[:n + 2], dtype)

    window_strides = (1, 2, 3, 4)[:n]
    rhs_dilation = (2, 1, 3, 2)[:n]

    lhs_perm = [lhs_spec_default.index(c) for c in lhs_spec]
    lhs = np.transpose(lhs_default, lhs_perm)

    rhs_perm = [rhs_spec_default.index(c) for c in rhs_spec]
    rhs = np.transpose(rhs_default, rhs_perm)

    kwargs = dict(
        lhs=lhs,
        window_strides=window_strides,
        padding=padding,
        rhs_dilation=rhs_dilation,
        dimension_numbers=(lhs_spec, rhs_spec, out_spec),
        precision=precision
    )

    out_conv = lax.conv_general_dilated(rhs=rhs, **kwargs)

    rhs_local = np.moveaxis(rhs, (rhs_spec.index('O'), rhs_spec.index('I')),
                            (0, 1))
    rhs_local = rhs_local.reshape((rhs_local.shape[0], -1) + (1,) * n)

    rhs_shape = (rhs_local.shape[:2] +
                 tuple(out_conv.shape[out_spec.index(c)]
                       for c in rhs_spec_default[2:]))

    rhs_local = np.broadcast_to(rhs_local, rhs_shape)
    rhs_local = np.transpose(rhs_local, rhs_perm)

    filter_shape = [rhs.shape[i]
                    for i in range(n + 2) if rhs_spec[i] not in ('O', 'I')]
    out_local = lax.conv_general_dilated_local(rhs=rhs_local,
                                               filter_shape=filter_shape,
                                               **kwargs)

    self.assertAllClose(out_conv, out_local)

  # TODO(mattjj): test conv_general_dilated against numpy

  def testConv0DIsDot(self):
    rng = jtu.rand_default(self.rng())
    def args_maker():
      return [rng((10, 5), np.float32), rng((5, 7), np.float32)]
    jnp_fun = partial(lax.conv_general_dilated, window_strides=(),
                      padding='VALID', dimension_numbers=('NC', 'IO', 'NC'))
    self._CompileAndCheck(jnp_fun, args_maker)
    self._CheckAgainstNumpy(np.dot, jnp_fun, args_maker, tol=.1)

  def testGradConv0D(self):
    # Reproduces a failure in neural_tangents not caught in our presubmit tests
    # See cl/367416742.
    lhs = np.ones((2, 5), dtype=np.float32)
    rhs = np.ones((5, 10), dtype=np.float32)

    def f_jax(lhs, rhs):
      return lax.conv_general_dilated(
          lhs, rhs, window_strides=(),
          padding=(), lhs_dilation=(), rhs_dilation=(),
          dimension_numbers=lax.ConvDimensionNumbers((0, 1), (1, 0), (0, 1)),
          batch_group_count=1, feature_group_count=1, precision=None,
          preferred_element_type=None)
    res, pullback = jax.vjp(f_jax, lhs, rhs)
    grad = pullback(np.ones_like(res))
    self.assertAllClose((lhs * 10., rhs * 2.), grad)

  @staticmethod
  def _conv_transpose_via_grad(data, kernel, strides, padding,
                               rhs_dilation=None, dimension_numbers=None):
    """Helper method: calculates conv transpose via grad for testing."""
    assert len(data.shape) == len(kernel.shape)
    nspatial = len(data.shape) - 2
    one = (1,) * nspatial
    rhs_dilation = rhs_dilation or one
    dn = lax.conv_dimension_numbers(data.shape, kernel.shape,
                                    dimension_numbers)
    in_shape = np.take(data.shape, dn.lhs_spec)
    in_sdims = in_shape[2:]
    k_shape = np.take(kernel.shape, dn.rhs_spec)
    k_sdims = k_shape[2:]
    e_k_sdims = [(k-1) * r + 1 for k, r in zip(k_sdims, rhs_dilation)]
    if padding == 'VALID':
      o_sdims = [in_sdims[i]*strides[i] + max(e_k_sdims[i]-strides[i],0)
                 for i in range(nspatial)]
    elif padding == 'SAME':
      o_sdims = [in_sdims[i]*strides[i] for i in range(nspatial)]
    else:
      o_sdims = [in_sdims[i]*strides[i] + max(e_k_sdims[i]-strides[i],0) - np.sum(p)
                 for i, p in enumerate(padding)]
    o_shape =  [in_shape[0], k_shape[1]] + o_sdims
    out_spec_inv = [x[0] for x in
                    sorted(enumerate(dn.out_spec), key=lambda x: x[1])]
    o_layout = np.take(np.array(o_shape), out_spec_inv)
    placeholder = np.ones(o_layout, data.dtype)
    conv = lambda x: lax.conv_general_dilated(x, kernel, strides, padding,
                                              one, rhs_dilation, dn)
    _, g = jax.vjp(conv, placeholder)
    return g(data)[0]

  @staticmethod
  def _transpose_conv_kernel(data, kernel, dimension_numbers):
    dn = lax.conv_dimension_numbers(data.shape, kernel.shape,
                                    dimension_numbers)
    spatial_axes = np.array(dn.rhs_spec)[2:]
    for axis in spatial_axes:
      kernel = np.flip(kernel, axis)
    kernel = np.swapaxes(kernel, dn.rhs_spec[0], dn.rhs_spec[1])
    return kernel

  @jtu.sample_product(
      [
          dict(lhs_shape=lhs_shape, rhs_shape=rhs_shape)
          for lhs_shape, rhs_shape in [
              (
                  (b, 9, 10, i),
                  (k, k, j, i),
              )  # NB: i,j flipped in RHS for transpose
              for b, i, j, k in itertools.product(
                  [2, 3], [2, 3], [2, 3], [3, 4, 5]
              )
          ]
      ],
      dtype=lax_test_util.float_dtypes,
      strides=[(1, 1), (1, 2), (2, 1), (2, 2), (3, 3)],
      padding=list(itertools.product(
        itertools.product([0,1,2], [0,1,2]),
        itertools.product([0,1,2], [0,1,2]))) + ["VALID", "SAME"],
      dspec=[
          ("NHWC", "HWIO", "NHWC"),
      ],
      rhs_dilation=[None, (2, 2)],
  )
  @jtu.skip_on_flag("jax_skip_slow_tests", True)
  def testConvTranspose2DT(self, lhs_shape, rhs_shape, dtype, strides,
                          padding, dspec, rhs_dilation):
    rng = jtu.rand_small(self.rng())
    args_maker = lambda: [rng(lhs_shape, dtype), rng(rhs_shape, dtype)]

    # NB: this test calculates conv_transpose performing identically to the
    # lhs-grad of conv.
    def fun(lhs, rhs):
      return lax.conv_transpose(lhs, rhs, strides, padding,
                                rhs_dilation=rhs_dilation,
                                dimension_numbers=dspec,
                                transpose_kernel=True,
                                use_consistent_padding=True)

    def fun_via_grad(lhs, rhs):
      return self._conv_transpose_via_grad(lhs, rhs, strides, padding,
                                           rhs_dilation=rhs_dilation,
                                           dimension_numbers=dspec)

    # NB: below just checks for agreement, we're not calling numpy.
    self._CheckAgainstNumpy(fun_via_grad, fun, args_maker)

  @jtu.sample_product(
      [
          dict(lhs_shape=lhs_shape, rhs_shape=rhs_shape)
          for lhs_shape, rhs_shape in [
              ((b, 9, 10, i), (k, k, i, j))
              for b, i, j, k in itertools.product(
                  [2, 3], [2, 3], [2, 3], [3, 4, 5]
              )
          ]
      ],
      dtype=lax_test_util.float_dtypes,
      strides=[(1, 1), (1, 2), (2, 1), (2, 2), (3, 3)],
      padding=list(itertools.product(
        itertools.product([0,1,2], [0,1,2]),
        itertools.product([0,1,2], [0,1,2]))) + ["VALID", "SAME"],
      dspec=[
          ("NHWC", "HWIO", "NHWC"),
      ],
      rhs_dilation=[None, (2, 2)],
  )
  @jtu.skip_on_flag("jax_skip_slow_tests", True)
  def testConvTranspose2D(self, lhs_shape, rhs_shape, dtype, strides,
                          padding, dspec, rhs_dilation):
    rng = jtu.rand_small(self.rng())
    args_maker = lambda: [rng(lhs_shape, dtype), rng(rhs_shape, dtype)]

    def fun(lhs, rhs):
      return lax.conv_transpose(lhs, rhs, strides, padding,
                                rhs_dilation=rhs_dilation,
                                dimension_numbers=dspec,
                                transpose_kernel=False,
                                use_consistent_padding=True)

    def fun_via_grad(lhs, rhs):
      rhs_t = self._transpose_conv_kernel(lhs, rhs, dimension_numbers=dspec)
      return self._conv_transpose_via_grad(lhs, rhs_t, strides, padding,
                                           rhs_dilation=rhs_dilation,
                                           dimension_numbers=dspec)

    # NB: below just checks for agreement, we're not calling numpy.
    self._CheckAgainstNumpy(fun_via_grad, fun, args_maker)

  @jtu.sample_product(
      [
          dict(lhs_shape=lhs_shape, rhs_shape=rhs_shape)
          for lhs_shape, rhs_shape in [
              ((b, 10, i), (k, i, j))
              for b, i, j, k in itertools.product(
                  [2, 3], [2, 3], [2, 3], [3, 4, 5]
              )
          ]
      ],
      dtype=lax_test_util.float_dtypes,
      strides=[(1,), (2,), (3,)],
      padding=["VALID", "SAME"],
      dspec=[
          ("NHC", "HIO", "NHC"),
      ],
      rhs_dilation=[None, (2,)],
  )
  def testConvTranspose1D(self, lhs_shape, rhs_shape, dtype, strides,
                          padding, dspec, rhs_dilation):
    rng = jtu.rand_small(self.rng())
    args_maker = lambda: [rng(lhs_shape, dtype), rng(rhs_shape, dtype)]

    def fun(lhs, rhs):
      return lax.conv_transpose(lhs, rhs, strides, padding,
                                dimension_numbers=dspec,
                                rhs_dilation=rhs_dilation,
                                transpose_kernel=False)

    def fun_via_grad(lhs, rhs):
      rhs_t = self._transpose_conv_kernel(lhs, rhs, dimension_numbers=dspec)
      return self._conv_transpose_via_grad(lhs, rhs_t, strides, padding,
                                           rhs_dilation=rhs_dilation,
                                           dimension_numbers=dspec)

    # NB: below just checks for agreement, we're not calling numpy.
    self._CheckAgainstNumpy(fun_via_grad, fun, args_maker)

  @jtu.sample_product(
      [
          dict(lhs_shape=lhs_shape, rhs_shape=rhs_shape)
          for lhs_shape, rhs_shape in [
              ((b, i), (i, j))
              for b, i, j in itertools.product([2, 3], [2, 3], [2, 3])
          ]
      ],
      dtype=lax_test_util.float_dtypes,
      strides=[()],
      padding=["VALID", "SAME"],
      dspec=[
          ("NC", "IO", "NC"),
      ],
      rhs_dilation=[None, ()],
  )
  def testConvTranspose0D(self, lhs_shape, rhs_shape, dtype, strides,
                          padding, dspec, rhs_dilation):
    rng = jtu.rand_small(self.rng())
    args_maker = lambda: [rng(lhs_shape, dtype), rng(rhs_shape, dtype)]

    def fun(lhs, rhs):
      return lax.conv_transpose(lhs, rhs, strides, padding,
                                dimension_numbers=dspec,
                                rhs_dilation=rhs_dilation,
                                transpose_kernel=False)

    def fun_via_grad(lhs, rhs):
      rhs_t = self._transpose_conv_kernel(lhs, rhs, dimension_numbers=dspec)
      return self._conv_transpose_via_grad(lhs, rhs_t, strides, padding,
                                           rhs_dilation=rhs_dilation,
                                           dimension_numbers=dspec)

    # NB: below just checks for agreement, we're not calling numpy.
    self._CheckAgainstNumpy(fun_via_grad, fun, args_maker)

  def testConvTransposePaddingList(self):
    # Regression test for https://github.com/jax-ml/jax/discussions/8695
    a = jnp.ones((28,28))
    b = jnp.ones((3,3))
    c = lax.conv_general_dilated(a[None, None], b[None, None], (1,1), [(0,0),(0,0)], (1,1))
    self.assertAllClose(c, 9 * jnp.ones((1, 1, 26, 26)))

  def testConvInvalidPadding(self):
    x = jnp.ones((1, 10, 10, 5), dtype=jnp.bfloat16)
    with self.assertRaisesRegex(ValueError,
                                r"padding argument.*, got \(3, 3\)"):
      jax.lax.conv_general_dilated_patches(x, (5, 5), window_strides=(1, 1),
                                           padding=(3, 3))

  @jtu.sample_product(
      [dict(lhs_shape=lhs_shape, rhs_shape=rhs_shape)
       for lhs_shape in [(3,), (4, 3)] for rhs_shape in [(3,), (3, 6)]],
      [dict(lhs_dtype=lhs_dtype, rhs_dtype=rhs_dtype)
       for lhs_dtype, rhs_dtype in
       itertools.chain(
           itertools.product(lax_test_util.int_dtypes +
                             lax_test_util.float_dtypes +
                             lax_test_util.complex_dtypes +
                             lax_test_util.uint_dtypes,
                             repeat=2),
           zip(lax_test_util.bool_dtypes, lax_test_util.bool_dtypes))],
      precision=[
          None,
          lax.Precision.DEFAULT,
          lax.Precision.HIGH,
          lax.Precision.HIGHEST,
          (lax.Precision.DEFAULT, lax.Precision.HIGHEST),
      ],
  )
  def testDot(self, lhs_shape, rhs_shape, lhs_dtype, rhs_dtype, precision):
    rng = jtu.rand_default(self.rng())
    args_maker = lambda: [rng(lhs_shape, lhs_dtype), rng(rhs_shape, rhs_dtype)]
    self._CompileAndCheck(partial(lax.dot, precision=precision), args_maker)

  def testDotPositionalArgumentDeprecation(self):
    lhs = jnp.arange(5.0)
    rhs = jnp.arange(5.0)

    with self.assertRaisesRegex(TypeError, r"dot\(\) takes 2 positional arguments"):
      lax.dot(lhs, rhs, lax.Precision.DEFAULT)

  def testPsendPrecvDeprecation(self):
    with self.assertWarnsRegex(DeprecationWarning, "jax.lax.psend is deprecated."):
      _ = lax.psend
    with self.assertWarnsRegex(DeprecationWarning, "jax.lax.precv is deprecated."):
      _ = lax.precv

  @parameterized.parameters([
      (algorithm, dtype)
      for algorithm, test_dtypes in [
          (lax.DotAlgorithm(
              lhs_precision_type=np.float32,
              rhs_precision_type=np.float32,
              accumulation_type=np.float32,
              lhs_component_count=1,
              rhs_component_count=1,
              num_primitive_operations=1,
              allow_imprecise_accumulation=False,
          ), [np.float32]),
          (lax.DotAlgorithm(
              lhs_precision_type=np.float16,
              rhs_precision_type=np.float16,
              accumulation_type=np.float32,
          ), [np.float16]),
          ("F16_F16_F32", [np.float16]),
          (lax.DotAlgorithmPreset.DEFAULT, lax_test_util.float_dtypes),
          (lax.DotAlgorithmPreset.ANY_F8_ANY_F8_F32, dtypes._float8_dtypes),
          (lax.DotAlgorithmPreset.ANY_F8_ANY_F8_F32_FAST_ACCUM, dtypes._float8_dtypes),
          (lax.DotAlgorithmPreset.F16_F16_F16, [np.float16]),
          (lax.DotAlgorithmPreset.F16_F16_F32, [np.float16]),
          (lax.DotAlgorithmPreset.BF16_BF16_BF16, [dtypes.bfloat16]),
          (lax.DotAlgorithmPreset.BF16_BF16_F32, [dtypes.bfloat16]),
          (lax.DotAlgorithmPreset.BF16_BF16_F32_X3, [np.float32]),
          (lax.DotAlgorithmPreset.BF16_BF16_F32_X6, [np.float32]),
          (lax.DotAlgorithmPreset.BF16_BF16_F32_X9, [np.float32]),
          (lax.DotAlgorithmPreset.F8E4M3FN_F8E4M3FN_F32_X3,
           [dtypes.bfloat16, np.float32]),
          (lax.DotAlgorithmPreset.F8E4M3FN_F8E4M3FN_F32_X4,
           [dtypes.bfloat16, np.float32]),
          (lax.DotAlgorithmPreset.TF32_TF32_F32, [np.float32]),
          (lax.DotAlgorithmPreset.TF32_TF32_F32_X3, [np.float32]),
          (lax.DotAlgorithmPreset.F32_F32_F32, [np.float32]),
          (lax.DotAlgorithmPreset.F64_F64_F64, [np.float64]),
      ] for dtype in test_dtypes
      if jtu.dtypes.supported([dtype])
  ])
  def testDotAlgorithm(self, algorithm, dtype):
    if jtu.test_device_matches(["cpu"]):
      if algorithm not in {
          "F16_F16_F32",
          lax.DotAlgorithmPreset.DEFAULT,
          lax.DotAlgorithmPreset.F16_F16_F16,
          lax.DotAlgorithmPreset.F16_F16_F32,
          lax.DotAlgorithmPreset.F32_F32_F32,
          lax.DotAlgorithmPreset.F64_F64_F64,
          lax.DotAlgorithmPreset.BF16_BF16_F32,
          lax.DotAlgorithmPreset.BF16_BF16_F32_X3,
          lax.DotAlgorithmPreset.BF16_BF16_F32_X6,
      }:
        raise SkipTest(
            f"The dot algorithm '{algorithm}' is not supported on CPU.")
    if jtu.test_device_matches(["gpu"]):
      # TF32 presets are not currently supported on OneAPI.
      # TODO(Intel-tf): Remove this skip once OneAPI supports TF32 presets.
      if algorithm in {
          lax.DotAlgorithmPreset.TF32_TF32_F32,
          lax.DotAlgorithmPreset.TF32_TF32_F32_X3,
      }:
        if jtu.test_device_matches(["oneapi"]):
          raise SkipTest(
              f"The dot algorithm '{algorithm}' is not supported on OneAPI.")
      # GPU algorithm support is a little spotty. It is checked in
      # xla/service/algorithm_util.cc and the logic is copied here.
      if algorithm in {
          lax.DotAlgorithmPreset.F16_F16_F32,
          lax.DotAlgorithmPreset.TF32_TF32_F32,
          lax.DotAlgorithmPreset.BF16_BF16_F32,
          lax.DotAlgorithmPreset.BF16_BF16_F32_X3,
          lax.DotAlgorithmPreset.BF16_BF16_F32_X6,
          lax.DotAlgorithmPreset.BF16_BF16_F32_X9,
      }:
        if jtu.test_device_matches(["cuda"]) and not jtu.is_cuda_compute_capability_at_least("8.0"):
          raise SkipTest(
              f"The dot algorithm '{algorithm}' requires CUDA compute "
              "capability >= 8.0.")
      elif algorithm in {
          lax.DotAlgorithmPreset.F8E4M3FN_F8E4M3FN_F32_X3,
          lax.DotAlgorithmPreset.F8E4M3FN_F8E4M3FN_F32_X4,
      }:
        self._skipIfF8E4M3FNDotAlgorithmUnsupported(algorithm)
      elif algorithm not in {
          lax.DotAlgorithmPreset.DEFAULT,
          lax.DotAlgorithmPreset.ANY_F8_ANY_F8_F32,
          lax.DotAlgorithmPreset.ANY_F8_ANY_F8_F32_FAST_ACCUM,
          lax.DotAlgorithmPreset.F32_F32_F32,
          lax.DotAlgorithmPreset.F64_F64_F64,
      }:
        raise SkipTest(
            f"The dot algorithm '{algorithm}' is not supported on GPU.")
    if jtu.test_device_matches(["tpu"]):
      if algorithm in {
          lax.DotAlgorithmPreset.F8E4M3FN_F8E4M3FN_F32_X3,
          lax.DotAlgorithmPreset.F8E4M3FN_F8E4M3FN_F32_X4,
      }:
        self._skipIfF8E4M3FNDotAlgorithmUnsupported(algorithm)
      elif algorithm not in {
          lax.DotAlgorithmPreset.DEFAULT,
          lax.DotAlgorithmPreset.BF16_BF16_F32,
          lax.DotAlgorithmPreset.BF16_BF16_F32_X3,
          lax.DotAlgorithmPreset.BF16_BF16_F32_X6,
      }:
        raise SkipTest(
            f"The dot algorithm '{algorithm}' is not supported on TPU."
        )
    lhs_shape = (3, 4)
    rhs_shape = (4, 3)
    rng = jtu.rand_default(self.rng())
    args_maker = lambda: [rng(lhs_shape, dtype), rng(rhs_shape, dtype)]
    self._CompileAndCheck(partial(lax.dot, precision=algorithm), args_maker,
                          rtol={np.float64: 3e-15})
    self.assertEqual(lax.dot(*args_maker(), precision=algorithm).dtype, dtype)

  def _skipIfF8E4M3FNDotAlgorithmUnsupported(self, algorithm):
    if not jtu.stablehlo_version_at_least("1.21.0"):
      raise SkipTest(
          f"The dot algorithm '{algorithm}' requires StableHLO >= 1.21.0."
      )
    if jtu.test_device_matches(["cuda"]):
      if not jtu.is_cuda_compute_capability_at_least("8.9"):
        raise SkipTest(
            f"The dot algorithm '{algorithm}' requires CUDA compute "
            "capability >= 8.9."
        )
    elif jtu.test_device_matches(["tpu"]):
      # float8_e4m3fn dots require TPU v5+.
      if not jtu.is_device_tpu_at_least(5):
        raise SkipTest(
            f"The dot algorithm '{algorithm}' requires TPU v5+."
        )
    else:
      raise SkipTest(
          f"The dot algorithm '{algorithm}' is only supported on CUDA and TPU."
      )

  @jtu.sample_product(dtype=[dtypes.bfloat16, np.float32])
  def testF8E4M3FNDotAlgorithmAccuracy(self, dtype):
    x3 = lax.DotAlgorithmPreset.F8E4M3FN_F8E4M3FN_F32_X3
    x4 = lax.DotAlgorithmPreset.F8E4M3FN_F8E4M3FN_F32_X4
    self._skipIfF8E4M3FNDotAlgorithmUnsupported(x3)
    if dtype == dtypes.bfloat16 and jtu.is_cuda_compute_capability_equal("8.9"):
      # TODO(samginzburg): Calibrate bfloat16 X4 accuracy bounds on SM 8.9.
      raise SkipTest("bfloat16 X4 accuracy check fails on CUDA 8.9.")
    rng = jtu.rand_default(self.rng())
    lhs, rhs = rng((64, 512), dtype), rng((512, 64), dtype)
    ref = np.dot(lhs.astype(np.float64), rhs.astype(np.float64))

    def rel_err(algorithm):
      out = lax.dot(
          lhs, rhs, precision=algorithm, preferred_element_type=np.float32
      )
      self.assertEqual(out.dtype, np.float32)
      out = np.asarray(out, np.float64)
      return np.linalg.norm(out - ref) / np.linalg.norm(ref)

    err_x3 = rel_err(x3)
    err_x4 = rel_err(x4)
    out_bf16 = lax.dot(
        lhs, rhs, precision=x4, preferred_element_type=dtypes.bfloat16
    )
    self.assertEqual(out_bf16.dtype, dtypes.bfloat16)
    err_x4_bf16 = np.linalg.norm(
        np.asarray(out_bf16, np.float64) - ref
    ) / np.linalg.norm(ref)
    self.assertLess(err_x4_bf16, 1e-2)
    dx, dy = jax.grad(
        lambda x, y: jnp.sum(
            lax.dot(x, y, precision=x3, preferred_element_type=np.float32)
        ),
        argnums=(0, 1),
    )(lhs, rhs)
    self.assertEqual(dx.dtype, dtype)
    self.assertEqual(dy.dtype, dtype)

    # 1D vector dot and its backward pass (which emits a zero contracting dim
    # outer product), plus explicit outer product under default_matmul_precision.
    u, v = lhs[0, :64], rhs[:64, 0]
    du, dv = jax.grad(
        lambda x, y: lax.dot(
            x, y, precision=x4, preferred_element_type=np.float32
        ),
        argnums=(0, 1),
    )(u, v)
    self.assertArraysAllClose(du, v, rtol=1e-2, atol=1e-2, check_dtypes=True)
    self.assertArraysAllClose(dv, u, rtol=1e-2, atol=1e-2, check_dtypes=True)
    with jax.default_matmul_precision(x3.name):
      outer = jnp.einsum("i,j->ij", u[:8], v[:6])
    self.assertArraysAllClose(
        outer, np.outer(u[:8], v[:6]).astype(dtype), rtol=1e-2, atol=1e-2
    )

    # All zero channel rows must clamp cleanly without producing NaNs.
    lhs_zero = lhs.copy()
    lhs_zero[0] = 0
    out_zero = lax.dot(
        lhs_zero, rhs, precision=x4, preferred_element_type=np.float32
    )
    self.assertTrue(np.isfinite(out_zero).all())
    self.assertTrue(np.all(out_zero[0] == 0))
    if jtu.is_device_tpu_at_least(7):
      self.assertLess(err_x3, 5e-3)
      self.assertLess(err_x4, err_x3)
      return
    # X3 drops the residual by residual product, about 2**-10 relative to the
    # result.
    self.assertLess(err_x3, 4e-3)
    if dtype == dtypes.bfloat16:
      if jtu.test_device_matches(
          ["cuda"]
      ) and not jtu.is_cuda_compute_capability_at_least("10.0"):
        # Before Blackwell, cuBLASLt FP8 uses a reduced precision accumulator.
        self.assertLess(err_x4, 1e-4)
        self.assertLess(err_x4, err_x3 / 10)
      else:
        # The initial float8_e4m3fn term and residual term preserve all 8
        # bfloat16 significand bits, so X4 matches BF16_BF16_F32.
        self.assertLess(err_x4, 1e-5)
        self.assertLess(err_x4, err_x3 / 100)
    else:
      # float32 inputs lose the bits below the residual term; both presets
      # should still beat a single bfloat16 pass, and X4 should beat X3.
      err_bf16 = rel_err(lax.DotAlgorithmPreset.BF16_BF16_F32)
      self.assertLess(err_x3, err_bf16)
      self.assertLess(err_x4, err_x3)

  def testDotAlgorithmInvalidFloat8Type(self):
    if jtu.test_device_matches(["cpu"]):
      raise SkipTest("Not supported on CPU.")
    lhs_shape = (3, 4)
    rhs_shape = (4, 3)
    rng = jtu.rand_default(self.rng())
    lhs, rhs = rng(lhs_shape, np.float32), rng(rhs_shape, dtypes.float8_e4m3fn)
    with self.assertRaisesRegex(ValueError, "The dot algorithm"):
      lax.dot(lhs, rhs, precision="ANY_F8_ANY_F8_F32")

  @jtu.sample_product(precision=["F32_F32_F32", "F16_F16_F32"])
  def testDotAlgorithmCasting(self, precision):
    if jtu.test_device_matches(["tpu"]):
      raise SkipTest(f"{precision} is not supported on TPU.")
    def fun(lhs, rhs):
      return lax.dot(lhs, rhs, precision=precision)
    lhs_shape = (3, 4)
    rhs_shape = (4, 3)
    rng = jtu.rand_default(self.rng())
    lhs, rhs = rng(lhs_shape, np.float16), rng(rhs_shape, np.float16)
    self.assertEqual(fun(lhs, rhs).dtype, np.float16)

  def testDotAlgorithmAllowedOutputStorage(self):
    # see https://github.com/jax-ml/jax/issues/24794
    if not jtu.test_device_matches(["gpu"]):
      self.skipTest("Only supported on GPU.")
    def fun(lhs, rhs):
      return lax.dot(lhs, rhs, precision="F16_F16_F32",
                     preferred_element_type=np.float16)
    lhs_shape = (3, 4)
    rhs_shape = (4, 3)
    rng = jtu.rand_default(self.rng())
    lhs, rhs = rng(lhs_shape, np.float16), rng(rhs_shape, np.float16)
    self.assertNotIn("convert", jax.jit(fun).lower(lhs, rhs).as_text())

  def testDotAlgorithmConfig(self):
    lhs_shape = (3, 4)
    rhs_shape = (4, 3)
    rng = jtu.rand_default(self.rng())
    lhs, rhs = rng(lhs_shape, np.float32), rng(rhs_shape, np.float32)

    expected = ("algorithm = <lhs_precision_type = f32, rhs_precision_type = "
                "f32, accumulation_type = f32")
    with jax.default_matmul_precision("F32_F32_F32"):
      hlo = jax.jit(lax.dot).lower(lhs, rhs).as_text()
      self.assertRegex(hlo, expected)

    lhs_f16 = rng(lhs_shape, np.float16)
    rhs_f16 = rng(rhs_shape, np.float16)
    for num_ops in (3, 4):
      preset = f"F8E4M3FN_F8E4M3FN_F32_X{num_ops}"
      expected = (
          "algorithm = <lhs_precision_type = f8E4M3FN, rhs_precision_type = "
          "f8E4M3FN, accumulation_type = f32, lhs_component_count = 1, "
          f"rhs_component_count = 1, num_primitive_operations = {num_ops}"
      )
      with jax.default_matmul_precision(preset):
        # CPU rejects these presets, so lower for TPU.
        hlo = (
            jax.jit(lax.dot)
            .trace(lhs, rhs)
            .lower(lowering_platforms=("tpu",))
            .as_text()
        )
        self.assertIn(expected, hlo)
        hlo_outer = (
            jax.jit(lambda x, y: jnp.einsum("i,j->ij", x, y))
            .trace(lhs[0], rhs[0])
            .lower(lowering_platforms=("tpu",))
            .as_text()
        )
        self.assertNotIn("algorithm =", hlo_outer)
      hlo_bf16_out = (
          jax.jit(
              partial(
                  lax.dot,
                  precision=preset,
                  preferred_element_type=dtypes.bfloat16,
              )
          )
          .trace(lhs, rhs)
          .lower(lowering_platforms=("tpu",))
          .as_text()
      )
      self.assertIn(expected, hlo_bf16_out)
      self.assertNotIn("convert", hlo_bf16_out)
      hlo_f16 = (
          jax.jit(partial(lax.dot, precision=preset))
          .trace(lhs_f16, rhs_f16)
          .lower(lowering_platforms=("tpu",))
          .as_text()
      )
      self.assertIn(
          "(tensor<3x4xf32>, tensor<4x3xf32>) -> tensor<3x3xf32>", hlo_f16
      )

  @jtu.sample_product(
    [dict(lhs_shape=lhs_shape, rhs_shape=rhs_shape)
     for lhs_shape in [(3,), (4, 3)] for rhs_shape in [(3,), (3, 6)]],
    [dict(dtype=d, preferred_element_type=p)
     for d, p in preferred_type_combinations],
  )
  def testDotPreferredElement(self, lhs_shape, rhs_shape, dtype,
                              preferred_element_type):
    if (not config.enable_x64.value and
       (dtype == np.float64 or preferred_element_type == np.float64
        or dtype == np.int64 or preferred_element_type == np.int64
        or dtype == np.complex128 or preferred_element_type == np.complex128)):
      raise SkipTest("64-bit mode disabled")
    if (jtu.test_device_matches(["tpu"]) and
       (dtype == np.complex128 or preferred_element_type == np.complex128)):
      raise SkipTest("np.complex128 is not yet supported on TPU")
    if jtu.test_device_matches(["gpu"]):
      # TODO(b/189287598)
      raise SkipTest("dot_general with preferred_element_type returns NaN "
                     "non-deterministically on GPU")
    rng = jtu.rand_default(self.rng())
    x = rng(lhs_shape, dtype)
    y = rng(rhs_shape, dtype)
    # We first compute the dot when both inputs are a lower-precision type and
    # preferred_element_type is a higher-precision type. We then compute results
    # where the inputs are first upcast to the higher-precision type and no
    # `preferred_element_type` is given. We expect the result to be extremely
    # similar given the semantics of `preferred_element_type`.
    result_with_preferred_type = lax.dot(x, y, preferred_element_type=preferred_element_type)
    result_with_upcast_inputs = lax.dot(
      x.astype(preferred_element_type),
      y.astype(preferred_element_type))
    self.assertArraysAllClose(result_with_preferred_type, result_with_upcast_inputs)

  @jtu.sample_product(
      [
          dict(dtype=d, preferred_element_type=p, msg=m, is_deprecated=dep)
          for d, p, m, dep in [
              (np.float32, np.int32, "Input type is incompatible", True),
              (np.float32, np.uint32, "Input type is incompatible", True),
              (np.float32, np.bool_, "Input type is incompatible", True),
              (np.float32, np.complex64, "Input type is incompatible", True),
              (dtypes.bfloat16, np.int32, "Input type is incompatible", True),
              (np.int32, np.complex64, "Input type is incompatible", True),
              (np.complex64, np.float32, "Input type is incompatible", True),
              (np.complex64, np.int32, "Input type is incompatible", True),
              (np.int8, np.uint16, "Signed input type is incompatible", True),
              (np.int32, np.uint32, "Signed input type is incompatible", True),
              (np.int32, np.bool_, "must not be narrower", False),
              (np.int32, np.int16, "must not be narrower", False),
              (np.int32, np.float16, "must not be narrower", False),
              (np.int8, dtypes.int4, "must not be narrower", False),
          ]
      ],
  )
  def testDotPreferredElementIncompatible(
      self, dtype, preferred_element_type, msg, is_deprecated
  ):
    # Regression test for https://github.com/jax-ml/jax/issues/42951.
    x = jnp.ones((2, 3), dtype=dtype)
    y = jnp.ones((3, 2), dtype=dtype)
    if is_deprecated:
      ctx = partial(
          self.assertDeprecationWarnsOrRaises,
          "jax-lax-dot-general-preferred-element-type",
          msg,
          error_class=TypeError,
      )
    else:
      ctx = partial(self.assertRaisesRegex, TypeError, msg)
    with ctx():
      jax.eval_shape(
          partial(lax.dot, preferred_element_type=preferred_element_type), x, y
      )
    with ctx():
      jax.eval_shape(
          partial(jnp.matmul, preferred_element_type=preferred_element_type),
          x,
          y,
      )

  @jtu.sample_product(
    [dict(lhs_shape=lhs_shape, rhs_shape=rhs_shape)
     for lhs_shape in [(3,), (4, 3)] for rhs_shape in [(3,), (3, 6)]],
    [dict(dtype_lhs=dtype_lhs, dtype_rhs=dtype_rhs)
     for dtype_lhs, dtype_rhs in [(dtypes.float8_e4m3fn, dtypes.float8_e5m2),
                                  (dtypes.float8_e5m2, dtypes.float8_e4m3fn),
                                  (dtypes.float8_e4m3fnuz, dtypes.float8_e5m2fnuz),
                                  (dtypes.float8_e5m2fnuz, dtypes.float8_e4m3fnuz)]],
  )
  def test_mixed_fp8_dot_general(self, lhs_shape, rhs_shape, dtype_lhs, dtype_rhs):
    if jtu.test_device_matches(["tpu"]):
      raise SkipTest("Mixed fp8 precision matmul is not yet supported on TPU")
    if not jtu.is_device_rocm() and (
        dtype_lhs in [dtypes.float8_e4m3fnuz, dtypes.float8_e5m2fnuz] or
        dtype_rhs in [dtypes.float8_e4m3fnuz, dtypes.float8_e5m2fnuz]
    ):
      raise SkipTest(
          "float8_e4m3fnuz and float8_e5m2fnuz types are only supported on ROCm"
      )
    rng = jtu.rand_default(self.rng())
    lhs = rng(lhs_shape, dtype=dtype_lhs)
    rhs = rng(rhs_shape, dtype=dtype_rhs)
    dot_general_result = lax.dot(
        lhs, rhs,
        preferred_element_type=jnp.float32
    )

    lhs_upcasted = lhs.astype(jnp.float32)
    rhs_upcasted = rhs.astype(jnp.float32)
    dot_general_result_upcasted = lax.dot(
        lhs_upcasted, rhs_upcasted,
        preferred_element_type=jnp.float32
    )
    self.assertArraysAllClose(
        dot_general_result, dot_general_result_upcasted, rtol=1e-3, atol=1e-3)

  @jtu.sample_product(
    [dict(lhs_shape=lhs_shape, rhs_shape=rhs_shape)
     for lhs_shape in [(3,), (4, 3)] for rhs_shape in [(3,), (3, 6)]],
    [dict(dtype_lhs=dtype_lhs, dtype_rhs=dtype_rhs,
          preferred_element_type=preferred_element_type)
     for dtype_lhs, dtype_rhs, preferred_element_type in [
         (np.int8, dtypes.bfloat16, np.int32),
         (dtypes.bfloat16, np.int8, np.int32),
         (np.int32, np.float32, np.int32),
         (np.int16, np.float16, np.int32),
         (dtypes.float8_e4m3fn, np.int8, np.int32),
         (np.int64, np.float64, np.int64),
     ]],
  )
  def test_mixed_float_int_dot_general_int_preferred_element(
      self, lhs_shape, rhs_shape, dtype_lhs, dtype_rhs,
      preferred_element_type):
    # Regression test for https://github.com/jax-ml/jax/issues/40581: a float
    # operand paired with an integer operand, accumulated into an integer
    # output, used to CHECK-fail the TPU compiler instead of computing a
    # result or raising a catchable error.
    if (not config.enable_x64.value and
        (dtype_lhs == np.int64 or dtype_rhs == np.float64 or
         preferred_element_type == np.int64)):
      raise SkipTest("64-bit mode disabled")
    rng = jtu.rand_default(self.rng())
    lhs = rng(lhs_shape, dtype_lhs)
    rhs = rng(rhs_shape, dtype_rhs)
    result = lax.dot(lhs, rhs, preferred_element_type=preferred_element_type)
    expected = lax.dot(lhs.astype(preferred_element_type),
                        rhs.astype(preferred_element_type))
    self.assertArraysEqual(result, expected)

  def test_mixed_float_int_dot_general_int_preferred_element_overflow(self):
    # The cast-then-multiply semantics this fix relies on (matching the
    # pre-existing CPU/GPU behavior for this dtype combination) saturate and
    # map non-finite floats to 0/INT_MAX/INT_MIN on cast, rather than raising.
    # Pin that down explicitly, since the parametrized test above only draws
    # small finite values from jtu.rand_default and wouldn't otherwise
    # exercise this.
    lhs = jnp.array([1000.0, float('nan'), float('inf'), -float('inf')],
                     dtype=np.float32)
    rhs = jnp.ones((4,), dtype=np.int8)
    result = lax.dot(lhs, rhs, preferred_element_type=np.int32)
    expected = lax.dot(lhs.astype(np.int32), rhs.astype(np.int32))
    self.assertArraysEqual(result, expected)

  def test_mixed_float_int_dot_general_int_preferred_element_algorithm(self):
    # Regression test for https://github.com/jax-ml/jax/issues/40581: the
    # DotAlgorithmPreset.DEFAULT path (which an explicit precision= argument
    # routes through, unlike the implicit default tested above) independently
    # bypassed the fix, since its supported_lhs_types/supported_rhs_types are
    # None and so leave lhs_dtype/rhs_dtype unmodified. TPU-only: CPU's
    # DotAlgorithmPreset.DEFAULT path for this dtype combination has its own
    # pre-existing, unrelated behavior (implicit float accumulation before
    # the final cast) that numerically differs from the cast-first semantics
    # used here to avoid the TPU compiler crash, so the two platforms are not
    # expected to agree on this specific, unusual combination.
    if not jtu.test_device_matches(["tpu"]):
      raise SkipTest("Only tests a TPU-specific compiler workaround; CPU/GPU "
                      "take a different, pre-existing code path here")
    lhs = jnp.array([1.7, -2.5, 3.9], dtype=dtypes.bfloat16)
    rhs = jnp.ones((3,), dtype=np.int8)
    result = jax.jit(lambda a, b: lax.dot_general(
        a, b, (((0,), (0,)), ((), ())),
        precision=lax.DotAlgorithmPreset.DEFAULT,
        preferred_element_type=np.int32))(lhs, rhs)
    expected = lax.dot(lhs.astype(np.int32), rhs.astype(np.int32))
    self.assertArraysEqual(result, expected)

  def test_tpu_dot_algorithm_default_int_accum_cast_scoping(self):
    # Regression guard for the DotAlgorithmPreset.DEFAULT-only scoping in
    # _tpu_dot_algorithm_default_needs_int_accum_cast (see
    # https://github.com/jax-ml/jax/issues/40581): this must stay True only
    # for DEFAULT, never for another preset or a user-constructed
    # DotAlgorithm, which can legitimately declare per-operand precision
    # types that _convert_to_hlo_attr encodes verbatim regardless of any
    # cast applied to operand storage. Runs everywhere (no lowering/HLO
    # involved), unlike the TPU-only test above, so it can't be skipped past.
    needs_cast = lax_internal._tpu_dot_algorithm_default_needs_int_accum_cast
    self.assertTrue(needs_cast(
        lax.DotAlgorithmPreset.DEFAULT, np.int8, dtypes.bfloat16, np.int32))
    self.assertFalse(needs_cast(
        lax.DotAlgorithmPreset.F32_F32_F32, np.int8, dtypes.bfloat16,
        np.int32))
    self.assertFalse(needs_cast(
        lax.DotAlgorithm(lhs_precision_type=np.float32,
                          rhs_precision_type=np.int8,
                          accumulation_type=np.int32),
        np.float32, np.int8, np.int32))

  @jtu.sample_product(
      [
          dict(lhs_shape=lhs_shape, rhs_shape=rhs_shape)
          for lhs_shape in [(3,), (4, 3)]
          for rhs_shape in [(3,), (3, 6)]
      ],
      dtype=lax_test_util.all_dtypes,
  )
  def testDotAgainstNumpy(self, lhs_shape, rhs_shape, dtype):
    rng = jtu.rand_default(self.rng())
    args_maker = lambda: [rng(lhs_shape, dtype), rng(rhs_shape, dtype)]
    tol = {
      np.float16: 1e-2,
      np.float64: max(jtu.default_tolerance()[np.dtype(np.float64)], 1e-14),
      np.complex128: max(jtu.default_tolerance()[np.dtype(np.complex128)],
                          1e-14),
      jnp.bfloat16: 1e-1
    }
    lax_op = partial(lax.dot, precision=lax.Precision.HIGHEST)
    self._CheckAgainstNumpy(lax_reference.dot, lax_op, args_maker, tol=tol)

  @jtu.sample_product(
      [
          dict(
              lhs_shape=lhs_shape,
              rhs_shape=rhs_shape,
              lhs_contracting=lhs_contracting,
              rhs_contracting=rhs_contracting,
          )
          for lhs_shape, rhs_shape, lhs_contracting, rhs_contracting in [
              [(5,), (5,), [0], [0]],
              [(5, 7), (5,), [0], [0]],
              [(7, 5), (5,), [1], [0]],
              [(3, 5), (2, 5), [1], [1]],
              [(5, 3), (5, 2), [0], [0]],
              [(5, 3, 2), (5, 2, 4), [0], [0]],
              [(5, 3, 2), (5, 2, 4), [0, 2], [0, 1]],
              [(5, 3, 2), (3, 5, 2, 4), [0, 2], [1, 2]],
              [(1, 2, 2, 3), (1, 2, 3, 1), [1], [1]],
              [(3, 2), (2, 4), [1], [0]],
          ]
      ],
      dtype=lax_test_util.all_dtypes,
  )
  def testDotGeneralContractOnly(self, lhs_shape, rhs_shape, dtype,
                                 lhs_contracting, rhs_contracting):
    rng = jtu.rand_small(self.rng())
    args_maker = lambda: [rng(lhs_shape, dtype), rng(rhs_shape, dtype)]
    dimension_numbers = ((lhs_contracting, rhs_contracting), ([], []))

    def fun(lhs, rhs):
      return lax.dot_general(lhs, rhs, dimension_numbers)

    self._CompileAndCheck(fun, args_maker, check_dtypes=False)

  @jtu.sample_product(
      [
          dict(
              lhs_shape=lhs_shape,
              rhs_shape=rhs_shape,
              dimension_numbers=dimension_numbers,
          )
          for lhs_shape, rhs_shape, dimension_numbers in [
              ((3, 3, 2), (3, 2, 4), (([2], [1]), ([0], [0]))),
              ((3, 3, 2), (2, 3, 4), (([2], [0]), ([0], [1]))),
              ((3, 4, 2, 4), (3, 4, 3, 2), (([2], [3]), ([0, 1], [0, 1]))),
          ]
      ],
      dtype=lax_test_util.all_dtypes,
  )
  def testDotGeneralContractAndBatch(self, lhs_shape, rhs_shape, dtype,
                                     dimension_numbers):
    rng = jtu.rand_small(self.rng())
    args_maker = lambda: [rng(lhs_shape, dtype), rng(rhs_shape, dtype)]

    def fun(lhs, rhs):
      return lax.dot_general(lhs, rhs, dimension_numbers)

    self._CompileAndCheck(fun, args_maker, check_dtypes=False)

  @jtu.sample_product(
      [
          dict(
              lhs_shape=lhs_shape,
              rhs_shape=rhs_shape,
              dimension_numbers=dimension_numbers,
          )
          for lhs_shape, rhs_shape, dimension_numbers in [
              ((3, 3, 2), (3, 2, 4), (([2], [1]), ([0], [0]))),
              ((3, 3, 2), (2, 3, 4), (([2], [0]), ([0], [1]))),
              ((3, 4, 2, 4), (3, 4, 3, 2), (([2], [3]), ([0, 1], [0, 1]))),
          ]
      ],
      dtype=lax_test_util.all_dtypes,
  )
  def testDotGeneralAgainstNumpy(self, lhs_shape, rhs_shape, dtype,
                                 dimension_numbers):
    rng = jtu.rand_small(self.rng())
    args_maker = lambda: [rng(lhs_shape, dtype), rng(rhs_shape, dtype)]
    op = lambda x, y: lax.dot_general(x, y, dimension_numbers)
    numpy_op = lambda x, y: lax_reference.dot_general(x, y, dimension_numbers)
    self._CheckAgainstNumpy(numpy_op, op, args_maker)

  @jtu.sample_product(
      shape=[(), (2, 3)],
      dtype=lax_test_util.default_dtypes,
      broadcast_sizes=[(), (2,), (1, 2)],
  )
  def testBroadcast(self, shape, dtype, broadcast_sizes):
    rng = jtu.rand_default(self.rng())
    args_maker = lambda: [rng(shape, dtype)]
    op = lambda x: lax.broadcast(x, broadcast_sizes)
    self._CompileAndCheck(op, args_maker)

  @jtu.sample_product(
      shape=[(), (2, 3)],
      dtype=lax_test_util.default_dtypes,
      broadcast_sizes=[(), (2,), (1, 2)],
  )
  def testBroadcastAgainstNumpy(self, shape, dtype, broadcast_sizes):
    rng = jtu.rand_default(self.rng())
    args_maker = lambda: [rng(shape, dtype)]
    op = lambda x: lax.broadcast(x, broadcast_sizes)
    numpy_op = lambda x: lax_reference.broadcast(x, broadcast_sizes)
    self._CheckAgainstNumpy(numpy_op, op, args_maker)

  @jtu.sample_product(
      [
          dict(inshape=inshape, outshape=outshape, dimensions=dimensions)
          for inshape, outshape, dimensions in [
              ([2], [2, 2], [0]),
              ([2], [2, 2], [1]),
              ([2], [2, 3], [0]),
              ([], [2, 3], []),
              ([1], [2, 3], [1]),
              ([3, 1], [2, 3, 4], [1, 2]),
              ([3, 1], [2, 3, 4], [1, 0]),
          ]
      ],
      dtype=lax_test_util.default_dtypes,
  )
  def testBroadcastInDim(self, inshape, dtype, outshape, dimensions):
    rng = jtu.rand_default(self.rng())
    args_maker = lambda: [rng(inshape, dtype)]
    op = lambda x: lax.broadcast_in_dim(x, outshape, dimensions)
    self._CompileAndCheck(op, args_maker)

  def testBroadcastInDimOperandShapeTranspose(self):
    # Regression test for https://github.com/jax-ml/jax/issues/5276
    def f(x):
      return lax.broadcast_in_dim(x, (2, 3, 4), broadcast_dimensions=(0, 1, 2)).sum()
    def g(x):
      return lax.broadcast_in_dim(x.reshape((3,)), (2, 3, 4), broadcast_dimensions=(1,)).sum()
    x = np.ones((1, 3, 1))
    self.assertArraysEqual(jax.grad(f)(x), jax.grad(g)(x))

  @parameterized.parameters(
    {"inshape": inshape, "outshape": outshape,
      "broadcast_dimensions": broadcast_dimensions, "err_msg": err_msg}
    for inshape, outshape, broadcast_dimensions, err_msg in [
      ([2], [2, 2], [0, 1], ('broadcast_dimensions must have length equal to '
                              'operand ndim')),
      ([2, 2], [2], [0, 1], ('target broadcast shape must have equal or higher rank '
                             'to the operand shape')),
      ([2], [2, 3], [2], ('broadcast_in_dim broadcast_dimensions must be a subset of output '
                          'dimensions')),
      ([2], [3], [0], ('operand dimension sizes must either be 1, or be '
                       'equal to their corresponding dimensions in the target broadcast shape')),
      ([2, 2], [2, 2], [0, 0], ('broadcast_in_dim broadcast_dimensions must not contain duplicates')),
    ])
  def testBroadcastInDimShapeCheck(self, inshape, outshape, broadcast_dimensions, err_msg):
    rng = jtu.rand_default(self.rng())
    x = rng(inshape, np.float32)
    with self.assertRaisesRegex(TypeError, err_msg):
      lax.broadcast_in_dim(x, shape=outshape, broadcast_dimensions=broadcast_dimensions)

  @jtu.sample_product(
      [
          dict(inshape=inshape, outshape=outshape, dimensions=dimensions)
          for inshape, outshape, dimensions in [
              ([2], [2, 2], [0]),
              ([2], [2, 2], [1]),
              ([2], [2, 3], [0]),
              ([], [2, 3], []),
              ([1], [2, 3], [1]),
          ]
      ],
      dtype=lax_test_util.default_dtypes,
  )
  def testBroadcastInDimAgainstNumpy(self, inshape, dtype, outshape, dimensions):
    rng = jtu.rand_default(self.rng())
    args_maker = lambda: [rng(inshape, dtype)]
    op = lambda x: lax.broadcast_in_dim(x, outshape, dimensions)
    numpy_op = lambda x: lax_reference.broadcast_in_dim(x, outshape, dimensions)
    self._CheckAgainstNumpy(numpy_op, op, args_maker)

  @jtu.sample_product(
      [
          dict(arg_shape=arg_shape, reps=reps)
          for arg_shape, reps in [
              [(3,), (2,)],
              [(2, 3), (1, 0)],
              [(2, 3), (1, 2)],
              [(2, 3), (2, 1)],
              [(2, 1, 3), (1, 2, 3)],
              [(1, 1, 4), (1, 3, 1)],
          ]
      ],
      dtype=lax_test_util.default_dtypes,
  )
  def testTile(self, arg_shape, reps, dtype):
    rng = jtu.rand_default(self.rng())
    args_maker = lambda: [rng(arg_shape, dtype)]
    op = lambda x: lax.tile(x, reps)
    numpy_op = lambda x: np.tile(x, reps)
    self._CompileAndCheck(op, args_maker)
    self._CheckAgainstNumpy(numpy_op, op, args_maker)

  @parameterized.parameters(
    {"inshape": inshape, "dimensions": dimensions, "error_type": error_type,
     "err_msg": err_msg}
    for inshape, dimensions, error_type, err_msg in [
      ((1, 2, 3), (0, 0), ValueError, 'dimensions are not unique'),
      ((1, 2, 3), (3,), ValueError, 'axis 3 is out of bounds'),
      ((1, 2, 3), (-4,), ValueError, 'axis -4 is out of bounds'),
      ((1, 2, 3), (1,), ValueError, 'cannot select an axis to squeeze out'),
      ((1, 2, 3), (None,), TypeError, 'cannot be interpreted as an integer'),
    ])
  def testSqueezeShapeCheck(self, inshape, dimensions, error_type, err_msg):
    rng = jtu.rand_default(self.rng())
    x = rng(inshape, np.float32)
    with self.assertRaisesRegex(error_type, err_msg):
      lax.squeeze(x, dimensions=dimensions)

  @jtu.sample_product(
    [dict(arg_shape=arg_shape, dimensions=dimensions)
      for arg_shape, dimensions in [
        [(1,), (0,)],
        [(1,), (-1,)],
        [(2, 1, 4), (1,)],
        [(2, 1, 3, 1), (1,)],
        [(2, 1, 3, 1), (1, 3)],
        [(2, 1, 3, 1), (3,)],
      ]],
  )
  def testSqueeze(self, arg_shape, dimensions):
    rng = jtu.rand_default(self.rng())
    args_maker = lambda: [rng(arg_shape, np.float32)]
    op = lambda x: lax.squeeze(x, dimensions)
    numpy_op = lambda x: lax_reference.squeeze(x, dimensions)
    self._CompileAndCheck(op, args_maker)
    self._CheckAgainstNumpy(numpy_op, op, args_maker)
    check_grads(op, args_maker(), 3, ["fwd", "rev"], eps=1.)

  @jtu.sample_product(
    input_type=["np.array", "jnp.array", "float", "np.float32"],
    jit=[True, False],
  )
  def testEmptySqueezeReturnType(self, input_type, jit):
    if input_type == "np.array":
      operand = np.arange(5)
    elif input_type == "jnp.array":
      operand = jnp.arange(5)
    elif input_type == "float":
      operand = 2.0
    elif input_type == "np.float32":
      operand = np.float32(2.0)
    else:
      raise ValueError(f"Unrecognized {input_type=}")

    op = lambda x: lax.squeeze(x, dimensions=())
    if jit:
      op = jax.jit(op)
    result = op(operand)
    self.assertIsInstance(result, jax.Array)

  @jtu.sample_product(
    [dict(arg_shape=arg_shape, out_shape=out_shape)
     for arg_shape, out_shape in [
        [(3, 4), (12,)], [(2, 1, 4), (8,)], [(2, 2, 4), (2, 8)]
     ]],
    dtype=lax_test_util.default_dtypes,
  )
  def testReshape(self, arg_shape, out_shape, dtype):
    rng = jtu.rand_default(self.rng())
    args_maker = lambda: [rng(arg_shape, dtype)]
    op = lambda x: lax.reshape(x, out_shape)
    self._CompileAndCheck(op, args_maker)

  @jtu.sample_product(
    [dict(arg_shape=arg_shape, out_shape=out_shape)
     for arg_shape, out_shape in [
        [(3, 4), (12,)], [(2, 1, 4), (8,)], [(2, 2, 4), (2, 8)]
     ]],
    dtype=lax_test_util.default_dtypes,
  )
  def testReshapeAgainstNumpy(self, arg_shape, out_shape, dtype):
    rng = jtu.rand_default(self.rng())
    args_maker = lambda: [rng(arg_shape, dtype)]
    op = lambda x: lax.reshape(x, out_shape)
    numpy_op = lambda x: lax_reference.reshape(x, out_shape)
    self._CheckAgainstNumpy(numpy_op, op, args_maker)

  def testRoundRoundingMethods(self):
    x = np.array([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5], dtype=np.float32)
    self.assertAllClose(lax.round(x, lax.RoundingMethod.AWAY_FROM_ZERO),
                        np.array([-3, -2, -1, 1, 2, 3], dtype=np.float32))
    self.assertAllClose(lax.round(x, lax.RoundingMethod.TO_NEAREST_EVEN),
                        np.array([-2, -2, 0, 0, 2, 2], dtype=np.float32))

  @jtu.sample_product(
    [dict(shape=shape, pads=pads) for shape, pads in [
        ((0, 2), [(1, 2, 1), (0, 1, 0)]),
        ((2, 3), [(1, 2, 1), (0, 1, 0)]),
        ((2,), [(1, 2, 0)]),
        ((1, 2), [(1, 2, 0), (3, 4, 0)]),
        ((1, 2), [(0, 0, 0), (0, 0, 0)]),
        ((2,), [(1, 2, 3),]),
        ((3, 2), [(1, 2, 1), (3, 4, 2)]),
        ((2,), [(-1, 2, 0),]),
        ((4, 2), [(-1, -2, 0), (1, 2, 0)]),
        ((4, 2), [(-1, 2, 0), (1, 2, 2)]),
        ((5,), [(-1, -2, 2),]),
        ((4, 2), [(-1, -2, 1), (1, 2, 2)])
      ]
    ],
    dtype=lax_test_util.default_dtypes,
  )
  def testPad(self, shape, dtype, pads):
    rng = jtu.rand_small(self.rng())
    args_maker = lambda: [rng(shape, dtype)]
    fun = lambda operand: lax.pad(operand, np.array(0, dtype), pads)
    self._CompileAndCheck(fun, args_maker)

  @jtu.sample_product(
    shape=[(2, 3)],
    dtype=lax_test_util.default_dtypes,
    pads=[
        [(0, 0, 0), (0, 0, 0)],  # no padding
        [(1, 1, 0), (2, 2, 0)],  # only positive edge padding
        [(1, 2, 1), (0, 1, 0)],  # edge padding and interior padding
        [(0, 0, 0), (-1, -1, 0)],  # negative padding
        [(0, 0, 0), (-2, -2, 4)],  # add big dilation then remove from edges
        [(0, 0, 0), (-2, -3, 1)],  # remove everything in one dimension
    ]
  )
  def testPadAgainstNumpy(self, shape, dtype, pads):
    rng = jtu.rand_small(self.rng())
    args_maker = lambda: [rng(shape, dtype)]
    op = lambda x: lax.pad(x, np.array(0, dtype), pads)
    numpy_op = lambda x: lax_reference.pad(x, np.array(0, dtype), pads)
    self._CheckAgainstNumpy(numpy_op, op, args_maker)

  def testPadErrors(self):
    with self.assertRaisesRegex(ValueError, "padding_value must be a scalar"):
      lax.pad(np.zeros(2), np.zeros(2), [(0, 0, 0)])
    with self.assertRaisesRegex(ValueError, "padding_config"):
      lax.pad(np.zeros(2), 0., [(0, 1, 0), (0, 1, 0)])
    with self.assertRaisesRegex(ValueError, "interior padding in padding_config must be nonnegative"):
      lax.pad(np.zeros(2), 0., [(0, 1, -1)])
    with self.assertRaisesRegex(ValueError, "Dimension size after padding is not at least 0"):
      lax.pad(np.zeros(2), 0., [(-3, 0, 0)])
    with self.assertRaisesRegex(ValueError, "Dimension size after padding is not at least 0"):
      lax.pad(np.zeros(2), 0., [(-4, 0, 1)])

  @jtu.sample_product(
    [dict(in_shape=in_shape, window_shape=window_shape,
          window_strides=window_strides, padding=padding)
     for in_shape, window_shape, window_strides, padding in [
       ((10, 10), (5, 5), (1, 1), 'SAME'),
       ((8, 8), (3, 3), (2, 2), 'SAME_LOWER'),
       ((7, 7), (3, 3), (2, 2), 'VALID'),
     ]
     ],
  )
  def testPadtypeToPadsReturnsInts(self, in_shape, window_shape, window_strides,
                                   padding):
    """Test that padtype_to_pads returns Python ints, not NumPy scalars."""
    in_shape_arr = np.array(in_shape, dtype=np.int64)
    window_shape_arr = np.array(window_shape, dtype=np.int64)
    window_strides_arr = np.array(window_strides, dtype=np.int64)

    pads = lax.padtype_to_pads(in_shape_arr, window_shape_arr,
                               window_strides_arr, padding)

    for i, (low, high) in enumerate(pads):
      self.assertIsInstance(low, int,
                            f"Padding dimension {i} low value is {type(low)}, expected int")
      self.assertIsInstance(high, int,
                            f"Padding dimension {i} high value is {type(high)}, expected int")

  def testReverse(self):
    rev = jax.jit(lambda operand: lax.rev(operand, dimensions))

    dimensions = []
    self.assertAllClose(np.array([0, 1, 2, 3]), rev(np.array([0, 1, 2, 3])),
                        check_dtypes=False)

    dimensions = [0]
    self.assertAllClose(np.array([3, 2, 1]), rev(np.array([1, 2, 3])),
                        check_dtypes=False)

    dimensions = [0, 1]
    self.assertAllClose(np.array([[6, 5, 4], [3, 2, 1]]),
                        rev(np.array([[1, 2, 3], [4, 5, 6]])),
                        check_dtypes=False)

  @jtu.sample_product(
    [dict(arg_shape=arg_shape, pred_shape=pred_shape)
      for arg_shape in [(), (3,), (2, 3)]
      for pred_shape in ([(), arg_shape] if arg_shape else [()])
    ],
    arg_dtype=lax_test_util.default_dtypes,
  )
  def testSelect(self, pred_shape, arg_shape, arg_dtype):
    rng = jtu.rand_default(self.rng())
    def args_maker():
      return [rng(pred_shape, np.bool_), rng(arg_shape, arg_dtype),
              rng(arg_shape, arg_dtype)]
    return self._CheckAgainstNumpy(lax_reference.select, lax.select, args_maker)
    return self._CompileAndCheck(lax.select, args_maker)

  @jtu.sample_product(
      [
          dict(arg_shape=arg_shape, pred_shape=pred_shape)
          for arg_shape in [(), (3,), (2, 3)]
          for pred_shape in ([(), arg_shape] if arg_shape else [()])
      ],
      [
          dict(pred_dtype=pred_dtype, num_args=num_args)
          for (pred_dtype, num_args) in (
              list(
                  itertools.product(
                      [np.dtype(np.bool_), np.dtype(np.int32)], [1, 2]
                  )
              )
              + [(np.dtype(np.int32), 6)]
          )
      ],
      arg_dtype=lax_test_util.default_dtypes,
  )
  def testSelectN(self, pred_dtype, pred_shape, arg_shape, arg_dtype, num_args):
    if pred_dtype == np.bool_:
      pred_rng = jtu.rand_default(self.rng())
    else:
      pred_rng = jtu.rand_int(self.rng(), low=-1, high=num_args + 1)
    rng = jtu.rand_default(self.rng())
    def args_maker():
      return [pred_rng(pred_shape, pred_dtype)] + (
          [rng(arg_shape, arg_dtype) for _ in range(num_args)])
    return self._CheckAgainstNumpy(lambda c, *xs: np.choose(c, xs, mode='clip'),
                                   lax.select_n, args_maker)
    return self._CompileAndCheck(lax.select_n, args_maker)

  @jtu.sample_product(
      [
          dict(
              shape=shape, starts=indices, limits=limit_indices, strides=strides
          )
          for shape, indices, limit_indices, strides in [
              [(3,), (1,), (2,), None],
              [(7,), (4,), (7,), None],
              [(5,), (1,), (5,), (2,)],
              [(8,), (1,), (6,), (2,)],
              [(5, 3), (1, 1), (3, 2), None],
              [(5, 3), (1, 1), (3, 1), None],
              [(7, 5, 3), (4, 0, 1), (7, 1, 3), None],
              [(5, 3), (1, 1), (2, 1), (1, 1)],
              [(5, 3), (1, 1), (5, 3), (2, 1)],
          ]
      ],
      dtype=lax_test_util.default_dtypes,
  )
  def testSlice(self, shape, dtype, starts, limits, strides):
    rng = jtu.rand_default(self.rng())
    args_maker = lambda: [rng(shape, dtype)]
    op = lambda x: lax.slice(x, starts, limits, strides)
    self._CompileAndCheck(op, args_maker)

  @jtu.sample_product(
      [
          dict(
              shape=shape, starts=indices, limits=limit_indices, strides=strides
          )
          for shape, indices, limit_indices, strides in [
              [(3,), (1,), (2,), None],
              [(7,), (4,), (7,), None],
              [(5,), (1,), (5,), (2,)],
              [(8,), (1,), (6,), (2,)],
              [(5, 3), (1, 1), (3, 2), None],
              [(5, 3), (1, 1), (3, 1), None],
              [(7, 5, 3), (4, 0, 1), (7, 1, 3), None],
              [(5, 3), (1, 1), (2, 1), (1, 1)],
              [(5, 3), (1, 1), (5, 3), (2, 1)],
          ]
      ],
      dtype=lax_test_util.default_dtypes,
  )
  def testSliceAgainstNumpy(self, shape, dtype, starts, limits, strides):
    rng = jtu.rand_default(self.rng())
    args_maker = lambda: [rng(shape, dtype)]
    op = lambda x: lax.slice(x, starts, limits, strides)
    numpy_op = lambda x: lax_reference.slice(x, starts, limits, strides)
    self._CheckAgainstNumpy(numpy_op, op, args_maker)

  @jtu.sample_product(
      [
          dict(shape=shape, indices=indices, size_indices=size_indices)
          for shape, indices, size_indices in [
              [(3,), np.array((1,)), (1,)],
              [(5, 3), (1, 1), (3, 1)],
              [(5, 3), np.array((1, 1)), (3, 1)],
              [(7, 5, 3), np.array((4, 1, 0)), (2, 0, 1)],
          ]
      ],
      dtype=lax_test_util.default_dtypes,
  )
  def testDynamicSlice(self, shape, dtype, indices, size_indices):
    rng = jtu.rand_default(self.rng())
    args_maker = lambda: [rng(shape, dtype), np.array(indices)]
    op = lambda x, starts: lax.dynamic_slice(x, starts, size_indices)
    self._CompileAndCheck(op, args_maker)

  @jtu.sample_product(
      [
          dict(shape=shape, indices=indices, size_indices=size_indices)
          for shape, indices, size_indices in [
              [(3,), (1,), (1,)],
              [(5, 3), (1, 1), (3, 1)],
              [(7, 5, 3), (4, 1, 0), (2, 0, 1)],
          ]
      ],
      dtype=lax_test_util.default_dtypes,
  )
  def testDynamicSliceAgainstNumpy(self, shape, dtype, indices, size_indices):
    rng = jtu.rand_default(self.rng())
    args_maker = lambda: [rng(shape, dtype), np.array(indices)]
    op = lambda x, s: lax.dynamic_slice(x, s, size_indices)
    numpy_op = lambda x, s: lax_reference.dynamic_slice(x, s, size_indices)
    self._CheckAgainstNumpy(numpy_op, op, args_maker)

  def testDynamicSliceInDim(self):
    # Regression test for mixed type problem in dynamic_slice_in_dim.
    rng = jtu.rand_default(self.rng())
    x = rng((6, 7), np.int32)
    np.testing.assert_equal(lax.dynamic_slice_in_dim(x, 2, 3), x[2:5])

  def testDynamicSliceArraySliceSizes(self):
    rng = jtu.rand_default(self.rng())
    x = rng((6, 7), np.int32)
    np.testing.assert_equal(lax.dynamic_slice(x, [2, 3], jnp.array([2, 2])),
                            x[2:4, 3:5])

  def testDynamicSliceWithNonScalarIndex(self):
    x = jnp.ones((6, 7), np.int32)
    with self.assertRaises(TypeError):
      lax.dynamic_slice_in_dim(x, jnp.array([2, 2]), 3)

  def testNestedDynamicSliceOutOfBounds(self):
    # Regression test for https://github.com/jax-ml/jax/issues/40849
    buf = jnp.arange(10, dtype=np.int32)

    @jax.jit
    def f(x, i, j):
      w = lax.dynamic_slice(x, (i,), (4,))
      return lax.dynamic_slice(w, (j,), (1,))

    for i, j, expected in [
        (9, 0, 6),  # inner start index > 10 - 4
        (3, 5, 6),  # outer start index > 4 - 1
        (-12, 1, 1),  # inner start index < -10 (negative after normalization)
        (3, -6, 3),  # outer start index < -4 (negative after normalization)
        (6, 0, 6),  # in-bounds boundary
    ]:
      self.assertArraysEqual(f(buf, i, j), np.array([expected], dtype=np.int32))

  @jtu.sample_product(
      [
          dict(shape=shape, indices=indices, update_shape=update_shape)
          for shape, indices, update_shape in [
              [(3,), (1,), (1,)],
              [(5, 3), (1, 1), (3, 1)],
              [(7, 5, 3), (4, 1, 0), (2, 0, 1)],
          ]
      ],
      dtype=lax_test_util.default_dtypes,
  )
  def testDynamicUpdateSlice(self, shape, dtype, indices, update_shape):
    rng = jtu.rand_default(self.rng())

    def args_maker():
      return [rng(shape, dtype), rng(update_shape, dtype), np.array(indices)]

    self._CompileAndCheck(lax.dynamic_update_slice, args_maker)

  @jtu.sample_product(
      [
          dict(shape=shape, indices=indices, update_shape=update_shape)
          for shape, indices, update_shape in [
              [(3,), (1,), (1,)],
              [(5, 3), (1, 1), (3, 1)],
              [(7, 5, 3), (4, 1, 0), (2, 0, 1)],
          ]
      ],
      dtype=lax_test_util.default_dtypes,
  )
  def testDynamicUpdateSliceAgainstNumpy(self, shape, dtype, indices,
                                         update_shape):
    rng = jtu.rand_default(self.rng())

    def args_maker():
      return [rng(shape, dtype), rng(update_shape, dtype), np.array(indices)]

    self._CheckAgainstNumpy(lax_reference.dynamic_update_slice,
                            lax.dynamic_update_slice, args_maker)

  def testDynamicUpdateSliceBatched(self):
    # Regression test for https://github.com/jax-ml/jax/issues/9083
    x = jnp.arange(5)
    y = jnp.arange(6, 9)
    ind = jnp.arange(6)
    expected = jnp.vstack([lax.dynamic_update_slice(x, y, (i,)) for i in ind])
    actual = jax.vmap(lax.dynamic_update_slice, (None, None, 0))(x, y, (ind,))
    self.assertAllClose(expected, actual)

  def testDynamicUpdateSliceWithNonScalarIndex(self):
    x = jnp.ones((6, 7), np.int32)
    with self.assertRaises(TypeError):
      lax.dynamic_update_slice_in_dim(x, jnp.ones((2, 7), np.int32),
                                      jnp.array([2, 2]), axis=0)

  @jtu.sample_product(
      [
          dict(shape=shape, perm=perm)
          for shape, perm in [
              [(3, 4), (1, 0)],
              [(3, 4), (0, 1)],
              [(3, 4, 5), (2, 1, 0)],
              [(3, 4, 5), (1, 0, 2)],
          ]
      ],
      dtype=lax_test_util.default_dtypes,
  )
  def testTranspose(self, shape, dtype, perm):
    rng = jtu.rand_default(self.rng())
    args_maker = lambda: [rng(shape, dtype)]
    op = lambda x: lax.transpose(x, perm)
    self._CompileAndCheck(op, args_maker)

  def testTransposeWithArrayPermutation(self):
    x = lax.transpose(np.ones((2, 3)), jnp.array([1, 0]))
    self.assertEqual((3, 2), x.shape)

  @jtu.sample_product(
      [
          dict(shape=shape, perm=perm)
          for shape, perm in [
              [(3, 4), (1, 0)],
              [(3, 4), (0, 1)],
              [(3, 4, 5), (2, 1, 0)],
              [(3, 4, 5), (1, 0, 2)],
          ]
      ],
      dtype=lax_test_util.default_dtypes,
  )
  def testTransposeAgainstNumpy(self, shape, dtype, perm):
    rng = jtu.rand_default(self.rng())
    args_maker = lambda: [rng(shape, dtype)]
    op = lambda x: lax.transpose(x, perm)
    numpy_op = lambda x: lax_reference.transpose(x, perm)
    self._CheckAgainstNumpy(numpy_op, op, args_maker)

  @jtu.sample_product(
      [
          dict(
              op=rec.op,
              reference_op=rec.reference_op,
              init_val=rec.init_val,
              primitive=rec.primitive,
              dtype=dtype,
          )
          for rec in lax_test_util.lax_reduce_ops()
          for dtype in rec.dtypes
      ],
      [
          dict(shape=shape, dims=dims)
          for shape, dims in [
              [(3, 4, 5), (0,)],
              [(3, 4, 5), (1, 2)],
              [(3, 4, 5), (0, 2)],
              [(3, 4, 5), (0, 1, 2)],
          ]
      ],
  )
  def testReduce(self, op, reference_op, init_val, shape, dtype, dims, primitive):
    if not config.enable_x64.value and dtype in (np.float64, np.int64, np.uint64):
      raise SkipTest("x64 mode is disabled.")
    def reference_fun(operand):
      if hasattr(reference_op, "reduce"):
        initial = np.array(init_val, dtype=dtype)
        result = reference_op.reduce(operand, axis=dims, initial=initial)
      else:
        result = reference_op(operand, axis=dims)

      return result.astype(dtype)

    rng_factory = (jtu.rand_default if dtypes.issubdtype(dtype, np.integer)
                   else jtu.rand_small)
    rng = rng_factory(self.rng())
    init_val = np.asarray(init_val).astype(dtype)
    fun = lambda operand, init_val: lax.reduce(operand, init_val, op, dims)
    args_maker = lambda: [rng(shape, dtype), init_val]
    self._CompileAndCheck(fun, args_maker)

    # we separately test the version that uses a concrete init_val because it
    # can hit different code paths
    fun = lambda operand: lax.reduce(operand, init_val, op, dims)
    args_maker = lambda: [rng(shape, dtype)]
    self._CompileAndCheck(fun, args_maker)
    self._CheckAgainstNumpy(reference_fun, fun, args_maker)

    # check that the correct monoid reducer primitive is used inside the jaxpr.
    # This requires the init_val (monoid identity element) to be static
    jaxpr = jax.make_jaxpr(fun)(rng(shape, dtype))
    self.assertEqual(jaxpr.eqns[0].primitive, primitive)

  @jtu.sample_product(
      [
          dict(
              op=rec.op,
              reference_op=rec.reference_op,
              dtype=dtype,
          )
          for rec in lax_test_util.lax_named_reduce_ops()
          for dtype in rec.dtypes
      ],
      [
          dict(shape=shape, dims=dims)
          for shape, dims in [
              [(3, 4, 5), (0,)],
              [(3, 4, 5), (1, 2)],
              [(3, 4, 5), (0, 2)],
              [(3, 4, 5), (0, 1, 2)],
          ]
      ],
  )
  def testNamedReduceOperators(self, op, reference_op, dtype, shape, dims):
    rng_factory = (jtu.rand_default if dtypes.issubdtype(dtype, np.integer)
                   else jtu.rand_small)
    rng = rng_factory(self.rng())
    args_maker = lambda: [rng(shape, dtype)]

    def lax_fun(operand):
      return op(operand, dims)

    def reference_fun(operand):
      return reference_op(operand, dims).astype(dtype)

    self._CompileAndCheck(lax_fun, args_maker)
    self._CheckAgainstNumpy(reference_fun, lax_fun, args_maker)

  def testUnaryReduceSqueezesSizeOneAxes(self):
    x = np.arange(4, dtype=np.float32).reshape(1, 4)

    def reduce_empty(a):
      return lax.reduce_sum(a, ())

    def reduce_unit(a):
      return lax.reduce_sum(a, (0,))

    hlo_empty = jax.jit(reduce_empty).lower(x).as_text("stablehlo")
    self.assertNotIn("stablehlo.reduce(", hlo_empty)
    self.assertNotIn("stablehlo.reshape", hlo_empty)
    self.assertArraysEqual(jax.jit(reduce_empty)(x), x)

    hlo_unit = jax.jit(reduce_unit).lower(x).as_text("stablehlo")
    self.assertNotIn("stablehlo.reduce(", hlo_unit)
    self.assertIn("stablehlo.reshape", hlo_unit)
    self.assertArraysEqual(jax.jit(reduce_unit)(x), np.sum(x, axis=0))

  @jtu.sample_product(
    op=["add", "mul"],
    op_namespace=[lax, operator],
    arr_weak_type=[False, True],
    init_weak_type=[False, True],
  )
  def testReduceWeakType(self, op_namespace, op, arr_weak_type, init_weak_type):
    op = getattr(op_namespace, op)
    arr = lax_internal._convert_element_type(np.arange(10), dtypes.dtype(int),
                                             weak_type=arr_weak_type)
    init = lax_internal._convert_element_type(1, dtypes.dtype(int),
                                              weak_type=init_weak_type)
    fun = lambda arr, init: lax.reduce(arr, init, op, (0,))
    out = fun(arr, init)
    self.assertEqual(dtypes.is_weakly_typed(out), arr_weak_type and init_weak_type)
    out_jit = jax.jit(fun)(arr, init)
    self.assertEqual(dtypes.is_weakly_typed(out_jit), arr_weak_type and init_weak_type)

  def testReduceWindowScalar(self):
    rng = jtu.rand_small(self.rng())
    dtype = jnp.float32
    init_val = np.asarray(0, dtype=dtype)
    op = lax.add

    def fun(operand, init_val):
      return lax.reduce_window(
          operand, init_val, op, window_dimensions=(), window_strides=(),
          padding=(), base_dilation=(), window_dilation=())

    def reference_fun(operand, init_val):
      return lax_reference.reduce_window(
          operand, init_val, op, window_dimensions=(), window_strides=(),
          padding=(), base_dilation=())

    args_maker = lambda: [rng((), dtype), init_val]
    self._CompileAndCheck(fun, args_maker)
    self._CheckAgainstNumpy(reference_fun, fun, args_maker)

  @jtu.sample_product(
    [dict(init_val=init_val, op=op, dtype=dtype)
      for init_val, op, dtypes in [
          (0, lax.add, [np.float32]),
          (-np.inf, lax.max, [np.float32]),
          (np.inf, lax.min, [np.float32]),
      ]
      for dtype in dtypes
    ],
    [dict(shape=shape, dims=dims, strides=strides, padding=padding,
          base_dilation=base_dilation, window_dilation=window_dilation)
      for shape, dims, strides, padding, base_dilation, window_dilation in (
        itertools.chain(
          itertools.product(
            [(4, 6)],
            [(2, 1), (1, 2)],
            [(1, 1), (2, 1), (1, 2)],
            ["VALID", "SAME", [(0, 3), (1, 2)]],
            [(1, 1), (2, 3)],
            [(1, 1), (1, 2)]),
          itertools.product(
            [(3, 2, 4, 6)], [(1, 1, 2, 1), (2, 1, 2, 1)],
            [(1, 2, 2, 1), (1, 1, 1, 1)],
            ["VALID", "SAME", [(0, 1), (1, 0), (2, 3), (0, 2)]],
            [(1, 1, 1, 1), (2, 1, 3, 2)],
            [(1, 1, 1, 1), (1, 2, 2, 1)])))
    ],
  )
  def testReduceWindow(self, op, init_val, dtype, shape, dims, strides, padding,
                       base_dilation, window_dilation):
    rng = jtu.rand_small(self.rng())
    init_val = np.asarray(init_val, dtype=dtype)

    def fun(operand, init_val):
      return lax.reduce_window(operand, init_val, op, dims, strides, padding,
                               base_dilation, window_dilation)

    def reference_fun(operand, init_val):
      return lax_reference.reduce_window(operand, init_val, op, dims, strides,
                                         padding, base_dilation)

    args_maker = lambda: [rng(shape, dtype), init_val]
    self._CompileAndCheck(fun, args_maker)
    if all(d == 1 for d in window_dilation):
      self._CheckAgainstNumpy(reference_fun, fun, args_maker)

    # we separately test the version that uses a concrete init_val because it
    # can hit different code paths
    def fun(operand):
      return lax.reduce_window(
          operand,
          init_val,
          op,
          dims,
          strides,
          padding,
          base_dilation,
          window_dilation,
      )

    args_maker = lambda: [rng(shape, dtype)]
    self._CompileAndCheck(fun, args_maker)

  # TODO(voz): I broke these out to their own test for 2 reasons:
  # 1. I wanted to show that general ops work, there's a small subset of
  # ops, specifically, the ones used in the test above, lax.add, lax.max, and
  # lax.min that actually route to a monoid operator that *doesn't* pass JVP
  # tests.
  # 2. Slightly different parameterization.
  @jtu.sample_product(
      [
          dict(init_val=init_val, op=op, dtype=dtype)
          for init_val, op, dtypes in [
              (1, _reduce_custom_add, [np.float32]),
              (0, _reduce_custom_mul, [np.float32]),
              (0, _reduce_custom_sub, [np.float32]),
          ]
          for dtype in dtypes
      ],
      [
          dict(
              shape=shape,
              dims=dims,
              strides=strides,
              padding=padding,
              base_dilation=base_dilation,
              window_dilation=window_dilation,
          )
          for shape, dims, strides, padding, base_dilation, window_dilation in (
              itertools.chain(
                  itertools.product(
                      [(4, 6)],
                      [(2, 1), (1, 2)],
                      [(1, 1), (2, 1), (1, 2)],
                      ['VALID', 'SAME', [(0, 3), (1, 2)]],
                      [(1, 1), (2, 3)],
                      [(1, 1), (1, 2)],
                  ),
                  itertools.product(
                      [(3, 2, 4, 6)],
                      [(1, 1, 2, 1), (2, 1, 2, 1)],
                      [(1, 2, 2, 1), (1, 1, 1, 1)],
                      ['VALID', 'SAME', [(0, 1), (1, 0), (2, 3), (0, 2)]],
                      [(1, 1, 1, 1), (2, 1, 3, 2)],
                      [(1, 1, 1, 1), (1, 2, 2, 1)],
                  ),
              )
          )
      ],
  )
  @jtu.skip_on_devices('cuda') # jax.lax.mul has an XLA bug on CUDA GPU b/339071103
  @jtu.skip_on_devices('tpu') # b/39342488
  def testReduceWindowGeneralJVP(
      self,
      op,
      init_val,
      dtype,
      shape,
      dims,
      strides,
      padding,
      base_dilation,
      window_dilation,
  ):
    rng = jtu.rand_small(self.rng())
    init_val = np.asarray(init_val, dtype=dtype)

    def fun(operand, init_val):
      return lax.reduce_window(
          operand,
          init_val,
          op,
          dims,
          strides,
          padding,
          base_dilation,
          window_dilation,
      )

    args_maker = lambda: [rng(shape, dtype), init_val]
    self._CompileAndCheck(fun, args_maker)
    args = args_maker()
    init_val = args[1]

    # we separately test the version that uses a concrete init_val because it
    # can hit different code paths
    def fun2(operand):
      return lax.reduce_window(
          operand,
          init_val,
          op,
          dims,
          strides,
          padding,
          base_dilation,
          window_dilation,
      )

    args_maker = lambda: [rng(shape, dtype)]
    self._CompileAndCheck(fun2, args_maker)

    operand = args_maker()[0]
    jtu.check_jvp(fun2, partial(jax.jvp, fun2), (operand,))
    check_grads(fun2, (operand,), 3, ["fwd"], eps=1.)

  @jtu.sample_product(
      [
          dict(init_val=init_val, op=op, dtype=dtype)
          for init_val, op, dtypes in [
              (-np.inf, lax.max, [np.float32]),
              (np.inf, lax.min, [np.float32]),
              (0, lax.add, [np.float32]),
          ]
          for dtype in dtypes
      ],
      [
          dict(
              shape=shape,
              dims=dims,
              strides=strides,
              padding=padding,
              base_dilation=base_dilation,
              window_dilation=window_dilation,
          )
          for shape, dims, strides, padding, base_dilation, window_dilation in (
              itertools.chain(
                  itertools.product(
                      [(4, 6)],
                      [(2, 1), (1, 2)],
                      [(1, 1), (2, 1), (1, 2)],
                      ['VALID', 'SAME', [(0, 3), (1, 2)]],
                      [(1, 1), (2, 3)],
                      [(1, 1), (1, 2)],
                  ),
                  itertools.product(
                      [(3, 2, 4, 6)],
                      [(1, 1, 2, 1), (2, 1, 2, 1)],
                      [(1, 2, 2, 1), (1, 1, 1, 1)],
                      ['VALID', 'SAME', [(0, 1), (1, 0), (2, 3), (0, 2)]],
                      [(1, 1, 1, 1), (2, 1, 3, 2)],
                      [(1, 1, 1, 1), (1, 2, 2, 1)],
                  ),
              )
          )
      ],
  )
  @jtu.skip_on_devices('cuda') # jax.lax.mul has an XLA bug on CUDA GPU b/339071103
  @jtu.skip_on_devices('tpu') # b/39342488
  def testReduceWindowCustomSameAsMonoid(
      self,
      op,
      init_val,
      dtype,
      shape,
      dims,
      strides,
      padding,
      base_dilation,
      window_dilation,
  ):
    rng = jtu.rand_small(self.rng())
    init_val = np.asarray(init_val, dtype=dtype)

    def fun(op_, operand_):
      return lax.reduce_window(
          operand_,
          init_val,
          op_,
          dims,
          strides,
          padding,
          base_dilation,
          window_dilation,
      )

    args_maker = lambda: [rng(shape, dtype)]
    args = args_maker()
    operand = args[0]
    rng = np.random.RandomState(0)
    tangent = tree_map(partial(jtu.rand_like, rng), operand)

    # There are "special" paths for "monoid" ops that have
    # their jvp defined separately, either for legacy reasons
    # or for optimization - compare across both and prove
    # that their jvp is the same.
    # TODO(voz): Look into the "monoid" paths and collapse them as necessary.
    # Especially when we go to add support for (1) recursive is_jvp (hessians),
    # and (2) transpose?
    custom_equiv = {
        lax.max: _reduce_custom_max,
        lax.min: _reduce_custom_min,
        lax.add: _reduce_custom_add,
    }
    custom_op = custom_equiv[op]
    custom_primals, custom_tangents = jax.jvp(
        partial(fun, custom_op),
        primals=(operand,),
        tangents=(tangent,),
    )
    lax_primals, lax_tangents = jax.jvp(
        partial(fun, op),
        primals=(operand,),
        tangents=(tangent,),
    )
    # tol = 1e-4
    # None is sane defaults, but useful to have here for debugging.
    tol = None
    jtu.check_close(
        lax_primals,
        custom_primals,
        atol=tol,
        rtol=tol,
        err_msg='Mismatched primal',
    )
    jtu.check_close(
        lax_tangents,
        custom_tangents,
        atol=tol,
        rtol=tol,
        err_msg='Mismatched tangents',
    )
    # Numerical jvp comparison for min and max values
    # does not work - the underlying implementation of the test util
    # nans on infs.
    if init_val.item() in (np.inf, -np.inf):
      return
    op_bound_fn = partial(fun, op)
    jtu.check_jvp(
        op_bound_fn,
        partial(jax.jvp, op_bound_fn),
        (operand,),
    )
    check_grads(partial(fun, op), [operand], 3, ["fwd"], eps=1.)
    check_grads(partial(fun, custom_op), [operand], 3, ["fwd"], eps=1.)

  # TODO(b/183233858): variadic reduce-window is not implemented on XLA:GPU
  @jtu.sample_product(
      [
          dict(
              shape=shape,
              dims=dims,
              strides=strides,
              padding=padding,
              base_dilation=base_dilation,
              window_dilation=window_dilation,
          )
          for shape, dims, strides, padding, base_dilation, window_dilation in (
              itertools.chain(
                  itertools.product(
                      [(4, 6)],
                      [(2, 1), (1, 2)],
                      [(1, 1), (2, 1), (1, 2)],
                      ['VALID', 'SAME', [(0, 3), (1, 2)]],
                      [(1, 1), (2, 3)],
                      [(1, 1), (1, 2)],
                  ),
                  itertools.product(
                      [(3, 2, 4, 6)],
                      [(1, 1, 2, 1), (2, 1, 2, 1)],
                      [(1, 2, 2, 1), (1, 1, 1, 1)],
                      ['VALID', 'SAME', [(0, 1), (1, 0), (2, 3), (0, 2)]],
                      [(1, 1, 1, 1), (2, 1, 3, 2)],
                      [(1, 1, 1, 1), (1, 2, 2, 1)],
                  ),
              )
          )
      ],
      dtype=[np.float32],
  )
  @jtu.skip_on_devices('cuda')
  def testReduceWindowVariadic(self, dtype, shape, dims, strides, padding,
                               base_dilation, window_dilation):
    if (jtu.test_device_matches(["tpu"]) and
        any(d != 1 for d in window_dilation)):
      raise SkipTest("TPU support missing for arbitrary window dilation.")
    rng = jtu.rand_small(self.rng())
    init_values = (np.asarray(0, dtype=dtype), np.array(-np.inf, dtype=dtype))

    def reducer(xs, ys):
      x1, x2 = xs
      y1, y2 = ys
      return (x1 + y1, lax.max(x2, y2))

    def fun(*operands):
      return lax.reduce_window(operands, init_values, reducer, dims, strides,
                               padding, base_dilation, window_dilation)

    def reference_fun(*operands):
      return [
          lax_reference.reduce_window(operand, init_val, op, dims, strides,
                                      padding, base_dilation)
          for operand, init_val, op in zip(operands, init_values,
                                           [np.add, np.maximum])]

    args_maker = lambda: [rng(shape, dtype), rng(shape, dtype)]
    self._CompileAndCheck(fun, args_maker)
    if all(d == 1 for d in window_dilation):
      self._CheckAgainstNumpy(reference_fun, fun, args_maker)

  def testReduceWindowFailures(self):
    def empty_window_test():
      return lax.reduce_window(np.ones((1,)), 0., lax.add, padding='VALID',
                               window_dimensions=(0,), window_strides=(1,))

    def zero_stride_test():
      return lax.reduce_window(np.ones((1,)), 0., lax.add, padding='VALID',
                               window_dimensions=(1,), window_strides=(0,))

    for failure_fun in [empty_window_test, zero_stride_test]:
      with self.assertRaisesRegex(TypeError, "must have every element be"):
        failure_fun()

    with self.assertRaisesRegex(
        ValueError,
        "reduce_window output must have the same tree structure as the "
        "operands.*"):
      return lax.reduce_window(
          np.ones((1,)), 0., lambda x, y: [x + y],
          padding='VALID', window_dimensions=(1,), window_strides=(1,))

  @jtu.sample_product(
    [dict(shape=shape, window_dimensions=window_dimensions,
          base_dilation=base_dilation, window_dilation=window_dilation)
      for shape, window_dimensions, base_dilation, window_dilation in (
        itertools.chain(
          itertools.product(
            [(4, 6)],
            [(1, 1), (3, 4)],
            [(1, 1), (1, 2), (2, 13), (40, 60)],
            [(1, 1), (1, 2), (2, 13), (40, 60)]),
          itertools.product(
            [(3, 2, 4, 6)],
            [(1, 1, 1, 1), (2, 1, 2, 1)],
            [(1, 1, 1, 1), (1, 2, 2, 1), (30, 40, 3, 2)],
            [(1, 1, 1, 1), (1, 2, 2, 1), (30, 40, 3, 2)])))
     ],
  )
  def testReduceWindowShapeDilation(self, shape, window_dimensions,
                                    base_dilation, window_dilation):
    operand, padding, strides = np.ones(shape), 'SAME', (1,) * len(shape)
    result = lax.reduce_window(operand, 0., lax.add, padding=padding,
                               window_strides=strides,
                               window_dimensions=window_dimensions)
    # With a stride of 1 in each direction and a padding of 'SAME', the
    # shape of the input should be equal to the shape of the result according
    # to https://www.openxla.org/xla/operation_semantics#reducewindow.
    self.assertEqual(shape, result.shape)

  def testReduceWindowWithEmptyOutput(self):
    # https://github.com/jax-ml/jax/issues/10315
    shape = (5, 3, 2)
    operand, padding, strides = np.ones(shape), 'VALID', (1,) * len(shape)
    out = jax.eval_shape(lambda x: lax.reduce_window(x, 0., lax.add, padding=padding,
                         window_strides=strides,
                         window_dimensions=(3, 1, 1),
                         window_dilation=(3, 1, 1)), operand)
    self.assertEqual((0, 3, 2), out.shape)

  @jtu.sample_product(
      [
          dict(
              shape=shape,
              window_dimensions=window_dimensions,
              window_dilation=window_dilation,
          )
          for shape, window_dimensions, window_dilation in [
              ((), (), None),
              ((5,), (2,), None),
              ((5,), (2,), (3,)),
              ((4, 5), (2, 3), None),
              ((4, 5), (2, 2), (1, 2)),
          ]
      ],
      padding=['VALID', 'SAME', 'SAME_LOWER'],
  )
  def testReduceWindowDefaultStrides(
      self, shape, window_dimensions, window_dilation, padding
  ):
    rng = jtu.rand_small(self.rng())
    init_val = np.asarray(0, dtype=np.float32)

    def fun_default(operand, init_val):
      return lax.reduce_window(
          operand,
          init_val,
          lax.add,
          window_dimensions,
          padding=padding,
          window_dilation=window_dilation,
      )

    def fun_explicit(operand, init_val):
      return lax.reduce_window(
          operand,
          init_val,
          lax.add,
          window_dimensions,
          window_strides=(1,) * len(window_dimensions),
          padding=padding,
          window_dilation=window_dilation,
      )

    operand = rng(shape, np.float32)
    self.assertAllClose(
        fun_default(operand, init_val), fun_explicit(operand, init_val)
    )
    self._CompileAndCheck(
        fun_default, lambda: [rng(shape, np.float32), init_val]
    )
    # Separately test concrete init_val to cover the monoid reducer path.
    self._CompileAndCheck(
        lambda x: fun_default(x, init_val), lambda: [rng(shape, np.float32)]
    )

  @jtu.sample_product(
    [dict(op=op, np_op=np_op) for op, np_op in [
      (lax.cumsum, np.cumsum),
      (lax.cumprod, np.cumprod),
      (lax.cummax, np.maximum.accumulate),
      (lax.cummin, np.minimum.accumulate),
    ]],
    [dict(shape=shape, axis=axis)
     for shape in [[10], [3, 4, 5]] for axis in range(len(shape))],
    dtype=lax_test_util.default_dtypes,
    reverse=[False, True],
  )
  def testCumulativeReduce(self, op, np_op, shape, dtype, axis, reverse):
    rng_factory = (jtu.rand_default if dtypes.issubdtype(dtype, np.integer)
                   else jtu.rand_small)
    rng = rng_factory(self.rng())
    fun = partial(op, axis=axis, reverse=reverse)
    def np_fun(x):
      if reverse:
        return np.flip(np_op(np.flip(x, axis), axis=axis, dtype=dtype), axis)
      else:
        return np_op(x, axis=axis, dtype=dtype)
    args_maker = lambda: [rng(shape, dtype)]
    self._CompileAndCheck(fun, args_maker)
    self._CheckAgainstNumpy(np_fun, fun, args_maker)

  @jtu.sample_product(
    [dict(shape=shape, axis=axis)
     for shape in [[10], [3, 4, 5]] for axis in range(len(shape))],
    dtype=lax_test_util.float_dtypes,
    reverse=[False, True],
  )
  def testCumulativeLogSumExp(self, shape, dtype, axis, reverse):
    # This op only works on floating-point types, so we've separated out the
    # test.
    rng = jtu.rand_small(self.rng())
    fun = partial(lax.cumlogsumexp, axis=axis, reverse=reverse)
    def np_fun(x):
      if reverse:
        return np.flip(np.logaddexp.accumulate(
            np.flip(x, axis), axis=axis, dtype=dtype), axis)
      else:
        return np.logaddexp.accumulate(x, axis=axis, dtype=dtype)
    args_maker = lambda: [rng(shape, dtype)]
    self._CompileAndCheck(fun, args_maker)
    tol = None
    if jtu.test_device_matches(["tpu"]) and dtype == np.float32:
      tol = 1e-4
    self._CheckAgainstNumpy(np_fun, fun, args_maker, atol=tol, rtol=tol)

  @jtu.sample_product(dtype=lax_test_util.complex_dtypes)
  def testCumulativeLogSumExpComplex(self, dtype):
    # Regression test for https://github.com/jax-ml/jax/issues/42942
    x = np.array([-np.inf, -np.inf, 1.0, 2.0], dtype=dtype)
    expected = np.logaddexp.accumulate(x.real).astype(dtype)
    tol = 1e-3 if jtu.test_device_matches(["tpu"]) and dtype == np.complex64 else None
    self.assertAllClose(lax.cumlogsumexp(x), expected, atol=tol, rtol=tol)

  @jtu.sample_product(
    shape=[(), (3,), (3, 4)],
    dtype=lax_test_util.float_dtypes,
    out_dtype=lax_test_util.float_dtypes,
  )
  def testReducePrecision(self, shape, dtype, out_dtype):
    rng = jtu.rand_default(self.rng())
    args_maker = lambda: [rng(shape, dtype)]
    info = dtypes.finfo(out_dtype)
    fun = lambda x: lax.reduce_precision(x, info.nexp, info.nmant)
    np_fun = lambda x: np.asarray(x).astype(out_dtype).astype(dtype)
    self._CheckAgainstNumpy(np_fun, fun, args_maker)
    self._CompileAndCheck(fun, args_maker)

  def testReducePrecisionGrad(self):
    info = dtypes.finfo(jnp.dtype('bfloat16'))
    y, f_vjp = jax.vjp(lambda x: lax.reduce_precision(x, info.nexp, info.nmant), jnp.pi)
    y2 = f_vjp(jnp.pi)
    y3 = lax.reduce_precision(jnp.pi, info.nexp, info.nmant)
    self.assertArraysEqual(y, y2)
    self.assertArraysEqual(y, y3)

  @jtu.sample_product(
    [dict(shape=shape, axis=axis)
     for shape in [(5,), (5, 7)] for axis in [-1, len(shape) - 1]],
    dtype=lax_test_util.all_dtypes,
    is_stable=[False, True],
  )
  def testSort(self, shape, dtype, axis, is_stable):
    rng = jtu.rand_default(self.rng())
    args_maker = lambda: [rng(shape, dtype)]
    fun = lambda x: lax.sort(x, dimension=axis, is_stable=is_stable)
    self._CompileAndCheck(fun, args_maker)

  @jtu.sample_product(dtype=lax_test_util.float_dtypes)
  def testSortFloatSpecialValues(self, dtype):
    # Test confirms that
    # - NaNs are sorted to the end, regardless of representation
    # - sign bit of 0.0 is ignored
    x = jnp.array([-np.inf, 0.0, -0.0, np.inf, np.nan, -np.nan], dtype=dtype)
    index = lax.iota(int, x.size)
    argsort = lambda x: lax.sort_key_val(x, lax.iota(int, x.size), is_stable=True)[1]
    self.assertArraysEqual(argsort(x), index)
    self.assertArraysEqual(jax.jit(argsort)(x), index)

  @jtu.sample_product(
    [dict(shape=shape, axis=axis)
     for shape in [(5,), (5, 7)] for axis in [-1, len(shape) - 1]],
    dtype=lax_test_util.all_dtypes,
    is_stable=[False, True],
  )
  def testSortAgainstNumpy(self, shape, dtype, axis, is_stable):
    rng = jtu.rand_default(self.rng())
    args_maker = lambda: [rng(shape, dtype)]
    op = lambda x: lax.sort(x, dimension=axis, is_stable=is_stable)
    def numpy_op(x):
      if is_stable:
        return lax_reference.sort(x, axis, kind='stable')
      else:
        return lax_reference.sort(x, axis)
    self._CheckAgainstNumpy(numpy_op, op, args_maker)

  @jtu.sample_product(
    [dict(shape=shape, axis=axis)
     for shape in [(3,), (5, 3)] for axis in [-1, len(shape) - 1]],
    key_dtype=lax_test_util.float_dtypes + lax_test_util.complex_dtypes +
              lax_test_util.int_dtypes + lax_test_util.uint_dtypes,
    val_dtype=[np.float32, np.int32, np.uint32],
    is_stable=[False, True],
  )
  def testSortKeyVal(self, shape, key_dtype, val_dtype, axis, is_stable):
    if (np.issubdtype(key_dtype, np.complexfloating) and
        jtu.test_device_matches(["cpu"])):
      raise SkipTest("Complex-valued sort not implemented")
    rng = jtu.rand_default(self.rng())
    # This test relies on the property that wherever keys are tied, values are
    # too, since we don't guarantee the same ordering of values with equal keys.
    # To avoid that case, we generate unique keys (globally in the key array).
    def args_maker():
      flat_keys = np.arange(math.prod(shape), dtype=key_dtype)
      keys = self.rng().permutation(flat_keys).reshape(shape)
      values = rng(shape, val_dtype)
      return keys, values

    fun = lambda keys, values: lax.sort_key_val(keys, values, axis, is_stable)
    self._CompileAndCheck(fun, args_maker)

  @jtu.sample_product(
    [dict(shape=shape, num_keys=num_keys)
     for shape in [(3, 5), (4, 3)] for num_keys in range(1, shape[0] + 1)],
    dtype=lax_test_util.all_dtypes,
  )
  def testSortNumKeys(self, shape, dtype, num_keys):
    rng = jtu.rand_default(self.rng())
    args_maker = lambda: [rng(shape, dtype)]
    lax_fun = lambda x: lax.sort(tuple(x), num_keys=num_keys)
    numpy_fun = lambda x: tuple(x[:, np.lexsort(x[:num_keys][::-1])])
    # self._CompileAndCheck(lax_fun, args_maker)
    self._CheckAgainstNumpy(numpy_fun, lax_fun, args_maker)

  @jtu.sample_product(
    [dict(shape=shape, axis=axis)
     for shape in [(3,), (5, 3)] for axis in [-1, len(shape) - 1]],
    key_dtype=lax_test_util.float_dtypes + lax_test_util.complex_dtypes +
              lax_test_util.int_dtypes + lax_test_util.uint_dtypes,
    val_dtype=[np.float32, np.int32, np.uint32],
  )
  def testSortKeyValAgainstNumpy(self, shape, key_dtype, val_dtype, axis):
    if (np.issubdtype(key_dtype, np.complexfloating) and
        jtu.test_device_matches(["cpu"])):
      raise SkipTest("Complex-valued sort not implemented")
    rng = jtu.rand_default(self.rng())
    # This test relies on the property that wherever keys are tied, values are
    # too, since we don't guarantee the same ordering of values with equal keys.
    # To avoid that case, we generate unique keys (globally in the key array).
    def args_maker():
      flat_keys = np.arange(math.prod(shape), dtype=key_dtype)
      keys = self.rng().permutation(flat_keys).reshape(shape)
      values = rng(shape, val_dtype)
      return keys, values

    op = lambda ks, vs: lax.sort_key_val(ks, vs, axis)
    numpy_op = lambda ks, vs: lax_reference.sort_key_val(ks, vs, axis)
    self._CheckAgainstNumpy(numpy_op, op, args_maker)

  @jtu.sample_product(
    dtype=[np.float32, np.int32, np.uint32],
    shape=[(20,), (8, 20), (2000,)],
    k=[1, 3, 8],
    axis=[0, -1],
    is_stable=[True, False]
  )
  def testTopK(self, shape, dtype, k, axis, is_stable):
    rng = jtu.rand_some_equal(self.rng())
    def args_maker():
      return [rng(shape, dtype)]
    op = lambda vs: lax.top_k(vs, k=k, axis=axis, is_stable=is_stable)
    ref_op = lambda vs: lax_reference.top_k(vs, k=k, axis=axis, is_stable=is_stable)
    if is_stable:
      self._CheckAgainstNumpy(op, ref_op, args_maker)
    else:
      # Unstable sort. Validate the values match
      args = args_maker()[0]
      ref_values, _ = ref_op(args)
      xla_values, xla_indices = op(args)
      self.assertAllClose(ref_values, xla_values)

      # Validate the indices actually point to the correct top-k values
      gathered_values = np.take_along_axis(args, xla_indices, axis=axis)
      self.assertAllClose(ref_values, gathered_values)

    self._CompileAndCheck(op, args_maker)

  def testTopKOverflow(self):
    x = jax.ShapeDtypeStruct((2 ** 31 + 1,), np.dtype('bfloat16'))
    with self.assertRaisesRegex(ValueError, "top_k returns int32 indices, which will overflow"):
      jax.eval_shape(lambda x: jax.lax.top_k(x, 100), x)

  @jtu.sample_product(
    [dict(lhs_shape=lhs_shape, rhs_shape=rhs_shape)
      for lhs_shape, rhs_shape in [((3, 2), (2, 4)),
                                   ((5, 3, 2), (5, 2, 4)),
                                   ((1, 2, 2, 3), (1, 2, 3, 1))]],
    dtype=lax_test_util.float_dtypes,
  )
  def testBatchMatMul(self, lhs_shape, rhs_shape, dtype):
    rng = jtu.rand_small(self.rng())
    arg_maker = lambda: [rng(lhs_shape, dtype), rng(rhs_shape, dtype)]
    self._CompileAndCheck(lax.batch_matmul, arg_maker)

  def testCollapse(self):

    @jax.jit
    def collapse_first_two(x):
      return lax.collapse(x, 0, 2)

    self.assertEqual((6,), collapse_first_two(np.zeros((2, 3))).shape)
    self.assertEqual((6, 4), collapse_first_two(np.zeros((2, 3, 4))).shape)
    self.assertEqual((2, 3, 4),
                     collapse_first_two(np.zeros((1, 2, 3, 4))).shape)

  def testCollapseLastTwo(self):

    @jax.jit
    def collapse_last_two_none_end(x):
      return lax.collapse(x, -2)

    @jax.jit
    def collapse_last_two_pos_end(x):
      return lax.collapse(x, -2)

    self.assertEqual((4, 3, 10),
                     collapse_last_two_none_end(np.zeros((4, 3, 2, 5))).shape)
    self.assertEqual((4, 3, 10),
                     collapse_last_two_pos_end(np.zeros((4, 3, 2, 5))).shape)

  @jtu.sample_product(
    [dict(shape=shape, idxs=idxs, axes=axes)
      for shape, idxs, axes in [
          [(3, 4, 5), (np.array([0, 2, 1]),), (0,)],
          [(3, 4, 5), (np.array([-1, -2]),), (0,)],
          [(3, 4, 5), (np.array([0, 2]), np.array([1, 3])), (0, 1)],
          [(3, 4, 5), (np.array([0, 2]), np.array([1, 3])), [0, 2]],
    ]],
    dtype=lax_test_util.all_dtypes,
  )
  def testIndexTake(self, shape, dtype, idxs, axes):
    rng = jtu.rand_default(self.rng())
    rand_idxs = lambda: tuple(rng(e.shape, e.dtype) for e in idxs)
    args_maker = lambda: [rng(shape, dtype), rand_idxs()]
    fun = lambda src, idxs: lax.index_take(src, idxs, axes)
    self._CompileAndCheck(fun, args_maker)

  @jtu.sample_product(
    [dict(shape=shape, idxs=idxs, dnums=dnums, slice_sizes=slice_sizes)
      for shape, idxs, dnums, slice_sizes in [
          ((5,), np.array([[0], [2]]), lax.GatherDimensionNumbers(
            offset_dims=(), collapsed_slice_dims=(0,), start_index_map=(0,)),
            (1,)),
          ((10,), np.array([[0], [0], [0]]), lax.GatherDimensionNumbers(
            offset_dims=(1,), collapsed_slice_dims=(), start_index_map=(0,)),
            (2,)),
          ((10, 5,), np.array([[0], [2], [1]]), lax.GatherDimensionNumbers(
            offset_dims=(1,), collapsed_slice_dims=(0,), start_index_map=(0,)),
            (1, 3)),
          ((10, 5), np.array([[0, 2], [1, 0]]), lax.GatherDimensionNumbers(
            offset_dims=(1,), collapsed_slice_dims=(0,), start_index_map=(0, 1)),
            (1, 3)),
          ((2, 5), np.array([[[0], [2]], [[1], [1]]]),
           lax.GatherDimensionNumbers(
               offset_dims=(), collapsed_slice_dims=(1,),
               start_index_map=(1,), operand_batching_dims=(0,),
               start_indices_batching_dims=(0,)),
           (1, 1)),
          ((2, 3, 10), np.array([[[0], [1]], [[2], [3]], [[4], [5]]]),
           lax.GatherDimensionNumbers(
               offset_dims=(2,), collapsed_slice_dims=(),
               start_index_map=(2,), operand_batching_dims=(0, 1),
               start_indices_batching_dims=(1, 0)),
           (1, 1, 3)),
          # This test verifies that we allow slice sizes that would not fit in
          # the operand if indices were empty. This is a useful base case.
          ((0,), np.zeros((0, 1), dtype=np.int32), lax.GatherDimensionNumbers(
            offset_dims=(), collapsed_slice_dims=(0,), start_index_map=(0,)),
            (1,)),
    ]],
    dtype=lax_test_util.all_dtypes,
  )
  def testGather(self, shape, dtype, idxs, dnums, slice_sizes):
    rng = jtu.rand_default(self.rng())
    rng_idx = jtu.rand_int(self.rng(), high=max(shape))
    rand_idxs = lambda: rng_idx(idxs.shape, idxs.dtype)
    args_maker = lambda: [rng(shape, dtype), rand_idxs()]
    fun = partial(lax.gather, dimension_numbers=dnums, slice_sizes=slice_sizes)
    self._CompileAndCheck(fun, args_maker)

  # These tests are adapted from the corresponding tests in
  # tensorflow/compiler/xla/service/shape_inference_test.cc with slight
  # variations to account for the implicit setting of index_vector_dim in JAX.
  @parameterized.named_parameters(
      {"testcase_name": f"_{testcase_name}", "operand_shape": operand_shape,
       "indices_shape": indices_shape,
       "dimension_numbers": dimension_numbers,
       "slice_sizes": slice_sizes, "msg": msg}
      for (testcase_name, operand_shape, indices_shape, dimension_numbers,
           slice_sizes, msg) in [
        ("NonAscendingWindowIndices", (10, 9, 8, 7, 6), (5, 4, 3, 2, 1),
         lax.GatherDimensionNumbers(
             offset_dims=(4, 5, 6, 8, 7), collapsed_slice_dims=(),
             start_index_map=(0, 1, 2, 3, 4)),
         (10, 9, 8, 7, 6), "offset_dims in gather op must be sorted"),
        ("RepeatedWindowIndices", (10, 9, 8, 7, 6), (5, 4, 3, 2, 1),
         lax.GatherDimensionNumbers(
             offset_dims=(4, 5, 6, 7, 7), collapsed_slice_dims=(),
             start_index_map=(0, 1, 2, 3, 4)),
         (10, 9, 8, 7, 6), "offset_dims in gather op must not repeat"),
        ("WindowIndexOutOfBounds", (10, 9, 8, 7, 6), (5, 4, 3, 2, 1),
         lax.GatherDimensionNumbers(
             offset_dims=(4, 5, 100, 101, 102), collapsed_slice_dims=(),
             start_index_map=(0, 1, 2, 3, 4)),
         (10, 9, 8, 7, 6), "Offset dimension 2 in gather op is out of bounds"),
        ("WindowIndexBarelyOutOfBounds", (10, 9, 8, 7, 6), (5, 4, 3, 2, 1),
         lax.GatherDimensionNumbers(
             offset_dims=(4, 5, 6, 7, 9), collapsed_slice_dims=(),
             start_index_map=(0, 1, 2, 3, 4)),
         (10, 9, 8, 7, 6), "Offset dimension 4 in gather op is out of bounds"),
        ("MismatchingElidedWindowDims", (10, 9, 8, 7, 6), (5, 4, 3, 2, 5),
         lax.GatherDimensionNumbers(
             offset_dims=(4, 5, 6, 7, 8), collapsed_slice_dims=(4,),
             start_index_map=(0, 1, 2, 3, 4)),
         (10, 9, 8, 7, 6),
         ("All components of the offset index in a gather op must either be a "
          "offset dimension or explicitly collapsed/batching")),
        ("MismatchingElidedWindowDimsV2", (10, 9, 8, 7, 6, 5), (10, 4, 3, 2, 4),
         lax.GatherDimensionNumbers(
             offset_dims=(4, 5, 6, 7, 8), collapsed_slice_dims=(4,),
             start_index_map=(1, 2, 3, 4), operand_batching_dims=(0,),
             start_indices_batching_dims=(0,)),
         (10, 9, 8, 7, 6, 5),
         ("All components of the offset index in a gather op must either be a "
          "offset dimension or explicitly collapsed/batching")),
        ("OutOfBoundsWindowToInputMapping", (10, 9, 8, 7, 6), (5, 4, 3, 2, 5),
         lax.GatherDimensionNumbers(
             offset_dims=(4, 5, 6, 7, 8), collapsed_slice_dims=(0, 1, 2, 3, 19),
             start_index_map=(0, 1, 2, 3, 4)),
         (10, 9, 8, 7, 6),
         "Invalid collapsed_slice_dims set in gather op; valid range is"),
        ("RepeatedWindowToInputMapping", (10, 9, 8, 7, 6), (5, 4, 3, 2, 5),
         lax.GatherDimensionNumbers(
             offset_dims=(4, 5, 6, 7, 8), collapsed_slice_dims=(0, 1, 2, 3, 3),
             start_index_map=(0, 1, 2, 3, 4)),
         (10, 9, 8, 7, 6), "collapsed_slice_dims in gather op must not repeat"),
        ("MismatchingGatherToInputMapping", (10, 9, 8, 7, 6), (5, 4, 3, 2, 5),
         lax.GatherDimensionNumbers(
             offset_dims=(4, 5, 6, 7, 8), collapsed_slice_dims=(),
             start_index_map=(0, 1, 2, 3)),
         (10, 9, 8, 7, 6),
         ("Gather op has 4 elements in start_index_map and the bound of "
          "dimension index_vector_dim=4 of indices is 5. These two "
          "numbers must be equal.")),
        ("OutOfBoundsGatherToInputMapping", (10, 9, 8, 7, 6), (5, 4, 3, 2, 5),
         lax.GatherDimensionNumbers(
             offset_dims=(4, 5, 6, 7, 8), collapsed_slice_dims=(),
             start_index_map=(0, 1, 2, 3, 7)),
         (10, 9, 8, 7, 6), "Invalid start_index_map"),
        ("RepeatedGatherToInputMapping", (10, 9, 8, 7, 6), (5, 4, 3, 2, 5),
         lax.GatherDimensionNumbers(
             offset_dims=(4, 5, 6, 7, 8), collapsed_slice_dims=(),
             start_index_map=(0, 1, 2, 3, 3)),
         (10, 9, 8, 7, 6), "start_index_map in gather op must not repeat"),
        ("NonAscendingElidedWindowDims", (10, 9, 8, 7, 6), (5, 4, 3, 2, 5),
         lax.GatherDimensionNumbers(
             offset_dims=(4, 5, 6, 7, 8), collapsed_slice_dims=(2, 1),
             start_index_map=(0, 1, 2, 3, 4)),
         (10, 9, 8, 7, 6),
         "collapsed_slice_dims in gather op must be sorted"),
        ("WindowBoundsTooLarge", (10, 9, 8, 7, 6), (5, 4, 3, 2, 5),
         lax.GatherDimensionNumbers(
             offset_dims=(4, 5, 6, 7), collapsed_slice_dims=(2,),
             start_index_map=(0, 1, 2, 3, 4)),
         (10, 9, 8, 100, 6),
         "Slice size at index 3 in gather op is out of range"),
        ("MismatchingNumberOfWindowBounds", (10, 9, 8, 7, 6), (5, 4, 3, 2, 5),
         lax.GatherDimensionNumbers(
             offset_dims=(4, 5, 6, 7), collapsed_slice_dims=(),
             start_index_map=(0, 1, 2, 3, 4)),
         (10, 9, 8, 7),
         "Gather op must have one slice size for every input dimension"),
        ("WindowBoundsNot1ForElidedDim", (10, 9, 8, 7, 6), (5, 4, 3, 2, 5),
         lax.GatherDimensionNumbers(
             offset_dims=(4, 5, 6, 7), collapsed_slice_dims=(1,),
             start_index_map=(0, 1, 2, 3, 4)),
         (10, 9, 8, 7, 6),
         ("Gather op can only collapse slice dims with bound 1, but bound "
          "is 9 for index 1 at position 0.")),
        ("RepeatedOperandBatchingDims", (10, 9, 8, 7, 6), (5, 4, 3, 2, 3),
         lax.GatherDimensionNumbers(
             offset_dims=(4, 5, 6), collapsed_slice_dims=(0, 1),
             start_index_map=(0, 1, 4), operand_batching_dims=(2, 3, 3)),
         (10, 9, 8, 7, 6),
         "operand_batching_dims in gather op must not repeat"),
        ("NonAscendingOperandBatchingDims", (10, 9, 8, 7, 6), (5, 4, 3, 2, 3),
         lax.GatherDimensionNumbers(
             offset_dims=(4, 5, 6), collapsed_slice_dims=(0, 1),
             start_index_map=(0, 1, 4), operand_batching_dims=(3, 2)),
         (10, 9, 8, 7, 6),
         "operand_batching_dims in gather op must be sorted"),
        ("OutOfBoundsOperandBatchingDims", (10, 9, 8, 7, 6),
         (5, 4, 3, 2, 5),
         lax.GatherDimensionNumbers(
             offset_dims=(4, 5, 6), collapsed_slice_dims=(0, 1),
             start_index_map=(0, 1, 2, 3, 4),
             operand_batching_dims=(0, 10)),
         (10, 9, 8, 7, 6),
         "Invalid operand_batching_dims set in gather op; valid range is"),
        ("NonDisjointCollapsedAndBatchingDims", (10, 9, 8, 7, 6),
         (5, 4, 3, 2, 3),
         lax.GatherDimensionNumbers(
             offset_dims=(4, 5, 6), collapsed_slice_dims=(0, 1, 2),
             start_index_map=(0, 1, 4), operand_batching_dims=(2, 3)),
         (10, 9, 8, 7, 6),
         ("collapsed_slice_dims and operand_batching_dims in gather op must be "
          "disjoint")),
        ("NonDisjointStartIndexMapAndBatchingDims", (10, 9, 8, 7, 6),
         (5, 4, 3, 2, 4),
         lax.GatherDimensionNumbers(
             offset_dims=(4, 5, 6), collapsed_slice_dims=(0, 1),
             start_index_map=(0, 1, 2, 4), operand_batching_dims=(2, 3)),
         (10, 9, 8, 7, 6),
         ("start_index_map and operand_batching_dims in gather op must be "
          "disjoint")),
        ("WindowBoundsNot1ForBatchingDim", (10, 9, 8, 7, 6), (9, 4, 3, 2, 4),
         lax.GatherDimensionNumbers(
             offset_dims=(4, 5, 6, 7), collapsed_slice_dims=(),
             start_index_map=(0, 2, 3, 4), operand_batching_dims=(1,),
             start_indices_batching_dims=(0,)),
         (10, 9, 8, 7, 6),
         ("Gather op can only have operand batching dims with bound 0/1, but "
          "bound is 9 for index 1 at position 0.")),
        ("RepeatedStartIndicesBatchingDims", (10, 9, 8, 7, 6), (5, 4, 3, 2, 5),
         lax.GatherDimensionNumbers(
             offset_dims=(4, 5, 6), collapsed_slice_dims=(0, 1),
             start_index_map=(0, 1, 2, 3, 4),
             start_indices_batching_dims=(0, 1, 0)),
         (10, 9, 8, 7, 6),
         "start_indices_batching_dims in gather op must not repeat"),
        ("OutOfBoundsStartIndicesBatchingDims", (10, 9, 8, 7, 6),
         (5, 4, 3, 2, 5),
         lax.GatherDimensionNumbers(
             offset_dims=(4, 5, 6), collapsed_slice_dims=(0, 1),
             start_index_map=(0, 1, 2, 3, 4),
             start_indices_batching_dims=(0, 5)),
         (10, 9, 8, 7, 6),
         "Invalid start_indices_batching_dims set in gather op; valid range"),
        ("IndexVectorDimInStartIndicesBatchingDims", (10, 9, 8, 7, 6),
         (5, 4, 3, 2, 5),
         lax.GatherDimensionNumbers(
             offset_dims=(4, 5, 6), collapsed_slice_dims=(0, 1),
             start_index_map=(0, 1, 2, 3, 4),
             start_indices_batching_dims=(0, 4)),
         (10, 9, 8, 7, 6),
         ("Gather op cannot have the index vector dimension as a batching "
          "dimension")),
        ("MismatchingNumberOfBatchingDims", (10, 9, 8, 7, 6), (5, 4, 3, 2, 4),
         lax.GatherDimensionNumbers(
             offset_dims=(4, 5, 6), collapsed_slice_dims=(1, 2),
             start_index_map=(1, 2, 3, 4), operand_batching_dims=(0,),
             start_indices_batching_dims=(0, 1)),
         (10, 9, 8, 7, 6),
         ("Gather op requires equal numbers of operand_batching_dims and "
          "start_indices_batching_dims")),
        ("MismatchingBatchingDimSizes", (10, 9, 8, 7, 6), (10, 9, 3, 2, 3),
         lax.GatherDimensionNumbers(
             offset_dims=(4, 5, 6, 7, 8), collapsed_slice_dims=(2, 3, 4),
             start_index_map=(2, 3, 4), operand_batching_dims=(0, 1),
             start_indices_batching_dims=(1, 0)),
         (10, 9, 8, 7, 6),
         ("Gather op requires operand batching dimensions and indices batching "
          "dimensions to have the same shape"))
      ]
  )
  def testGatherShapeCheckingRule(self, operand_shape, indices_shape,
                                  dimension_numbers, slice_sizes, msg):
    """

    Args:
      operand_shape:
      indices_shape:
      dimension_numbers:
      slice_sizes:
      msg:
    """
    operand = np.ones(operand_shape, dtype=np.int32)
    indices = np.ones(indices_shape, dtype=np.int32)

    with self.assertRaisesRegex(TypeError, msg):
      lax.gather(operand, indices, dimension_numbers, slice_sizes)

  @jtu.sample_product(
    [dict(arg_shape=arg_shape, idxs=idxs, update_shape=update_shape,
          dnums=dnums)
      for arg_shape, idxs, update_shape, dnums in [
          ((5,), np.array([[0], [2]]), (2,), lax.ScatterDimensionNumbers(
            update_window_dims=(), inserted_window_dims=(0,),
            scatter_dims_to_operand_dims=(0,))),
          ((10,), np.array([[0], [0], [0]]), (3, 2), lax.ScatterDimensionNumbers(
            update_window_dims=(1,), inserted_window_dims=(),
            scatter_dims_to_operand_dims=(0,))),
          ((10, 5), np.array([[0], [2], [1]]), (3, 3), lax.ScatterDimensionNumbers(
            update_window_dims=(1,), inserted_window_dims=(0,),
            scatter_dims_to_operand_dims=(0,))),
          ((2, 5), np.array([[[0], [2]], [[1], [1]]]), (2, 2),
           lax.ScatterDimensionNumbers(
               update_window_dims=(), inserted_window_dims=(1,),
               scatter_dims_to_operand_dims=(1,), operand_batching_dims=(0,),
               scatter_indices_batching_dims=(0,))),
          ((2, 3, 10), np.array([[[0], [1]], [[2], [3]], [[4], [5]]]),
           (3, 2, 3), lax.ScatterDimensionNumbers(
               update_window_dims=(2,), inserted_window_dims=(),
               scatter_dims_to_operand_dims=(2,), operand_batching_dims=(0, 1),
               scatter_indices_batching_dims=(1, 0)))
    ]],
    dtype=lax_test_util.inexact_dtypes,
    mode=["clip", "fill", None],
    op=[lax.scatter_add, lax.scatter_sub],
  )
  def testScatterAddSub(self, arg_shape, dtype, idxs, update_shape, dnums, mode, op):
    rng = jtu.rand_default(self.rng())
    rng_idx = jtu.rand_int(self.rng(), high=max(arg_shape))
    rand_idxs = lambda: rng_idx(idxs.shape, idxs.dtype)
    args_maker = lambda: [rng(arg_shape, dtype), rand_idxs(),
                          rng(update_shape, dtype)]
    fun = partial(op, dimension_numbers=dnums, mode=mode)
    self._CompileAndCheck(fun, args_maker)

  @jtu.sample_product(
    [dict(arg_shape=arg_shape, idxs=idxs, update_shape=update_shape,
          dnums=dnums)
      for arg_shape, idxs, update_shape, dnums in [
          ((5,), np.array([[0], [2]]), (2,), lax.ScatterDimensionNumbers(
            update_window_dims=(), inserted_window_dims=(0,),
            scatter_dims_to_operand_dims=(0,))),
          ((10,), np.array([[0], [0], [0]]), (3, 2), lax.ScatterDimensionNumbers(
            update_window_dims=(1,), inserted_window_dims=(),
            scatter_dims_to_operand_dims=(0,))),
          ((10, 5), np.array([[0], [2], [1]], dtype=np.uint64), (3, 3), lax.ScatterDimensionNumbers(
            update_window_dims=(1,), inserted_window_dims=(0,),
            scatter_dims_to_operand_dims=(0,))),
          ((2, 5), np.array([[[0], [2]], [[1], [1]]]), (2, 2),
           lax.ScatterDimensionNumbers(
               update_window_dims=(), inserted_window_dims=(1,),
               scatter_dims_to_operand_dims=(1,), operand_batching_dims=(0,),
               scatter_indices_batching_dims=(0,))),
          ((2, 3, 10), np.array([[[0], [1]], [[2], [3]], [[4], [5]]]),
           (3, 2, 3), lax.ScatterDimensionNumbers(
               update_window_dims=(2,), inserted_window_dims=(),
               scatter_dims_to_operand_dims=(2,), operand_batching_dims=(0, 1),
               scatter_indices_batching_dims=(1, 0)))
    ]],
    dtype=lax_test_util.float_dtypes,
  )
  def testScatterMin(self, arg_shape, dtype, idxs, update_shape, dnums):
    rng = jtu.rand_default(self.rng())
    rng_idx = jtu.rand_int(self.rng(), high=max(arg_shape))
    rand_idxs = lambda: rng_idx(idxs.shape, idxs.dtype)
    args_maker = lambda: [rng(arg_shape, dtype), rand_idxs(),
                          rng(update_shape, dtype)]
    fun = partial(lax.scatter_min, dimension_numbers=dnums)
    self._CompileAndCheck(fun, args_maker)

  @jtu.sample_product(
    [dict(arg_shape=arg_shape, idxs=idxs, update_shape=update_shape,
          dnums=dnums)
      for arg_shape, idxs, update_shape, dnums in [
          ((5,), np.array([[0], [2]]), (2,), lax.ScatterDimensionNumbers(
            update_window_dims=(), inserted_window_dims=(0,),
            scatter_dims_to_operand_dims=(0,))),
          ((10,), np.array([[0], [0], [0]]), (3, 2), lax.ScatterDimensionNumbers(
            update_window_dims=(1,), inserted_window_dims=(),
            scatter_dims_to_operand_dims=(0,))),
          ((10, 5), np.array([[0], [2], [1]]), (3, 3), lax.ScatterDimensionNumbers(
            update_window_dims=(1,), inserted_window_dims=(0,),
            scatter_dims_to_operand_dims=(0,))),
          ((2, 5), np.array([[[0], [2]], [[1], [1]]]), (2, 2),
           lax.ScatterDimensionNumbers(
               update_window_dims=(), inserted_window_dims=(1,),
               scatter_dims_to_operand_dims=(1,), operand_batching_dims=(0,),
               scatter_indices_batching_dims=(0,))),
          ((2, 3, 10), np.array([[[0], [1]], [[2], [3]], [[4], [5]]]),
           (3, 2, 3), lax.ScatterDimensionNumbers(
               update_window_dims=(2,), inserted_window_dims=(),
               scatter_dims_to_operand_dims=(2,), operand_batching_dims=(0, 1),
               scatter_indices_batching_dims=(1, 0)))
    ]],
    dtype=lax_test_util.float_dtypes,
  )
  def testScatterMax(self, arg_shape, dtype, idxs, update_shape, dnums):
    rng = jtu.rand_default(self.rng())
    rng_idx = jtu.rand_int(self.rng(), high=max(arg_shape))
    rand_idxs = lambda: rng_idx(idxs.shape, idxs.dtype)
    args_maker = lambda: [rng(arg_shape, dtype), rand_idxs(),
                          rng(update_shape, dtype)]
    fun = partial(lax.scatter_max, dimension_numbers=dnums)
    self._CompileAndCheck(fun, args_maker)

  @jtu.sample_product(
    [dict(arg_shape=arg_shape, idxs=idxs, update_shape=update_shape, dnums=dnums)
      for arg_shape, idxs, update_shape, dnums in [
          ((5,), np.array([[0], [2]]), (2,), lax.ScatterDimensionNumbers(
            update_window_dims=(), inserted_window_dims=(0,),
            scatter_dims_to_operand_dims=(0,))),
          ((10,), np.array([[0], [0], [0]]), (3, 2), lax.ScatterDimensionNumbers(
            update_window_dims=(1,), inserted_window_dims=(),
            scatter_dims_to_operand_dims=(0,))),
          ((10, 5), np.array([[0], [2], [1]]), (3, 3), lax.ScatterDimensionNumbers(
            update_window_dims=(1,), inserted_window_dims=(0,),
            scatter_dims_to_operand_dims=(0,))),
          ((2, 5), np.array([[[0], [2]], [[1], [1]]]), (2, 2),
           lax.ScatterDimensionNumbers(
               update_window_dims=(), inserted_window_dims=(1,),
               scatter_dims_to_operand_dims=(1,), operand_batching_dims=(0,),
               scatter_indices_batching_dims=(0,))),
          ((2, 3, 10), np.array([[[0], [1]], [[2], [3]], [[4], [5]]]),
           (3, 2, 3), lax.ScatterDimensionNumbers(
               update_window_dims=(2,), inserted_window_dims=(),
               scatter_dims_to_operand_dims=(2,), operand_batching_dims=(0, 1),
               scatter_indices_batching_dims=(1, 0)))
    ]],
    dtype=lax_test_util.float_dtypes,
  )
  def testScatterApply(self, arg_shape, dtype, idxs, update_shape, dnums):
    rng = jtu.rand_default(self.rng())
    rng_idx = jtu.rand_int(self.rng(), high=max(arg_shape))
    rand_idxs = lambda: rng_idx(idxs.shape, idxs.dtype)
    args_maker = lambda: [rng(arg_shape, dtype), rand_idxs()]
    fun = partial(lax.scatter_apply, func=jnp.sin, update_shape=update_shape, dimension_numbers=dnums)
    self._CompileAndCheck(fun, args_maker)

  @jtu.sample_product(
    [dict(arg_shape=arg_shape, idxs=idxs, update_shape=update_shape,
          dnums=dnums)
      for arg_shape, idxs, update_shape, dnums in [
          ((5,), np.array([[0], [2]]), (2,), lax.ScatterDimensionNumbers(
            update_window_dims=(), inserted_window_dims=(0,),
            scatter_dims_to_operand_dims=(0,))),
          ((10,), np.array([[0], [0], [0]]), (3, 2), lax.ScatterDimensionNumbers(
            update_window_dims=(1,), inserted_window_dims=(),
            scatter_dims_to_operand_dims=(0,))),
          ((10, 5), np.array([[0], [2], [1]]), (3, 3), lax.ScatterDimensionNumbers(
            update_window_dims=(1,), inserted_window_dims=(0,),
            scatter_dims_to_operand_dims=(0,))),
          ((2, 5), np.array([[[0], [2]], [[1], [1]]]), (2, 2),
           lax.ScatterDimensionNumbers(
               update_window_dims=(), inserted_window_dims=(1,),
               scatter_dims_to_operand_dims=(1,), operand_batching_dims=(0,),
               scatter_indices_batching_dims=(0,))),
          ((2, 3, 10), np.array([[[0], [1]], [[2], [3]], [[4], [5]]]),
           (3, 2, 3), lax.ScatterDimensionNumbers(
               update_window_dims=(2,), inserted_window_dims=(),
               scatter_dims_to_operand_dims=(2,), operand_batching_dims=(0, 1),
               scatter_indices_batching_dims=(1, 0)))
    ]],
    dtype=lax_test_util.float_dtypes,
  )
  def testScatter(self, arg_shape, dtype, idxs, update_shape, dnums):
    rng = jtu.rand_default(self.rng())
    rng_idx = jtu.rand_int(self.rng(), high=max(arg_shape))
    rand_idxs = lambda: rng_idx(idxs.shape, idxs.dtype)
    args_maker = lambda: [rng(arg_shape, dtype), rand_idxs(),
                          rng(update_shape, dtype)]
    fun = partial(lax.scatter, dimension_numbers=dnums)
    self._CompileAndCheck(fun, args_maker)

  # These tests are adapted from the corresponding tests in
  # tensorflow/compiler/xla/service/shape_inference_test.cc with slight
  # variations to account for the implicit setting of index_vector_dim in JAX.
  @parameterized.named_parameters(
      {"testcase_name": f"_{testcase_name}", "operand_shape": operand_shape,
       "indices_shape": indices_shape, "update_shape": update_shape,
       "dimension_numbers": dimension_numbers,
       "msg": msg}
      for (testcase_name, operand_shape, indices_shape, update_shape,
           dimension_numbers, msg) in [
              ("ScatterWithUpdatesBiggerThanInput", (64, 48), (32, 1), (65, 32),
               lax.ScatterDimensionNumbers(
                   update_window_dims=(0,), inserted_window_dims=(1,),
                   scatter_dims_to_operand_dims=(1,)),
               "Bounds of the window dimensions"),
              ("ScatterWithUpdatesBiggerThanInputV2", (64, 48), (32, 1),
               (32, 49), lax.ScatterDimensionNumbers(
                   update_window_dims=(1,), inserted_window_dims=(0,),
                   scatter_dims_to_operand_dims=(1,)),
               "Bounds of the window dimensions"),
              ("ScatterWithUpdatesNotMatchingIndices", (64, 48), (32, 1),
               (64, 31), lax.ScatterDimensionNumbers(
                   update_window_dims=(1,), inserted_window_dims=(0,),
                   scatter_dims_to_operand_dims=(1,)),
               "Bounds of the scatter dimensions"),
              ("ScatterWithUpdatesNotMatchingIndicesV2", (64, 48), (32, 1),
               (31, 48), lax.ScatterDimensionNumbers(
                   update_window_dims=(1,), inserted_window_dims=(0,),
                   scatter_dims_to_operand_dims=(1,)),
               "Bounds of the scatter dimensions"),
              ("ScatterNdWithUpdatesBiggerThanInput", (64, 48),
               (10, 9, 8, 7, 1), (10, 9, 8, 7, 65),
               lax.ScatterDimensionNumbers(
                   update_window_dims=(4,), inserted_window_dims=(1,),
                   scatter_dims_to_operand_dims=(1,)),
               "Bounds of the window dimensions"),
              ("ScatterNdWithUpdatesNotMatchingIndices", (64, 48),
               (10, 9, 8, 7, 1), (9, 9, 8, 7, 64),
               lax.ScatterDimensionNumbers(
                   update_window_dims=(4,), inserted_window_dims=(1,),
                   scatter_dims_to_operand_dims=(0,)),
               "Bounds of the scatter dimensions"),
              ("InvalidUpdates", (50, 49, 48, 47, 46), (10, 9, 8, 7, 5),
               (10, 9, 8, 7, 3, 2, 4, 1),
               lax.ScatterDimensionNumbers(
                   update_window_dims=(4, 5, 6), inserted_window_dims=(1, 2),
                   scatter_dims_to_operand_dims=(0, 1, 2, 3, 4)),
               "Updates tensor must be of rank 7; got 8."),
              ("NonAscendingUpdateWindowDims", (6, 5, 4, 3, 2), (5, 4, 3, 2, 1),
               (10, 9, 8, 7, 6, 5, 4, 3, 2),
               lax.ScatterDimensionNumbers(
                   update_window_dims=(4, 5, 6, 8, 7), inserted_window_dims=(),
                   scatter_dims_to_operand_dims=(0, 1, 2, 3, 4)),
               "update_window_dims in scatter op must be sorted"),
              ("RepeatedUpdateWindowDims", (6, 5, 4, 3, 2), (5, 4, 3, 2, 1),
               (10, 9, 8, 7, 6, 5, 4, 3, 2),
               lax.ScatterDimensionNumbers(
                   update_window_dims=(4, 5, 6, 7, 7), inserted_window_dims=(),
                   scatter_dims_to_operand_dims=(0, 1, 2, 3, 4)),
               "update_window_dims in scatter op must not repeat"),
              ("OutOfBoundsUpdateWindowDims", (6, 5, 4, 3, 2), (5, 4, 3, 2, 1),
               (10, 9, 8, 7, 6, 5, 4, 3, 2),
               lax.ScatterDimensionNumbers(
                   update_window_dims=(4, 5, 6, 7, 9), inserted_window_dims=(),
                   scatter_dims_to_operand_dims=(0, 1, 2, 3, 4)),
               "Invalid update_window_dims set in scatter op"),
              ("NonAscendingInsertedWindowDims", (50, 49, 48, 47, 46),
               (10, 9, 8, 7, 5), (10, 9, 8, 7, 3, 2, 4),
               lax.ScatterDimensionNumbers(
                   update_window_dims=(4, 5, 6), inserted_window_dims=(2, 1),
                   scatter_dims_to_operand_dims=(0, 1, 2, 3, 4)),
               "inserted_window_dims in scatter op must be sorted"),
              ("RepeatedInsertedWindowDims", (50, 49, 48, 47, 46),
               (10, 9, 8, 7, 5), (10, 9, 8, 7, 3, 2, 4),
               lax.ScatterDimensionNumbers(
                   update_window_dims=(4, 5, 6), inserted_window_dims=(1, 1),
                   scatter_dims_to_operand_dims=(0, 1, 2, 3, 4)),
               "inserted_window_dims in scatter op must not repeat"),
              ("OutOfBoundsInsertedWindowDims", (50, 49, 48, 47, 46),
               (10, 9, 8, 7, 5), (10, 9, 8, 7, 3, 2, 4),
               lax.ScatterDimensionNumbers(
                   update_window_dims=(4, 5, 6), inserted_window_dims=(1, 5),
                   scatter_dims_to_operand_dims=(0, 1, 2, 3, 4)),
               "Invalid inserted_window_dims set in scatter op"),
              ("MismatchingScatterDimsToOperandDims", (50, 49, 48, 47, 46),
               (10, 9, 8, 7, 5), (10, 9, 8, 7, 3, 2, 4),
               lax.ScatterDimensionNumbers(
                   update_window_dims=(4, 5, 6), inserted_window_dims=(1, 2),
                   scatter_dims_to_operand_dims=(0, 1, 2, 3)),
               ("Scatter op has 4 elements in scatter_dims_to_operand_dims and "
                "the bound of dimension index_vector_dim=4 of indices "
                "is 5. These two numbers must be equal")),
              ("OutOfBoundsScatterDimsToOperandDims", (50, 49, 48, 47, 46),
               (10, 9, 8, 7, 5), (10, 9, 8, 7, 3, 2, 4),
               lax.ScatterDimensionNumbers(
                   update_window_dims=(4, 5, 6), inserted_window_dims=(1, 2),
                   scatter_dims_to_operand_dims=(0, 1, 2, 3, 10)),
               "Invalid scatter_dims_to_operand_dims mapping"),
              ("RepeatedValuesInScatterDimsToOperandDims", (50, 49, 48, 47, 46),
               (10, 9, 8, 7, 5), (10, 9, 8, 7, 3, 2, 4),
               lax.ScatterDimensionNumbers(
                   update_window_dims=(4, 5, 6), inserted_window_dims=(1, 2),
                   scatter_dims_to_operand_dims=(0, 1, 2, 2, 3)),
               "scatter_dims_to_operand_dims in scatter op must not repeat"),
              ("InsufficientWindowDims", (50, 49, 48, 47, 46),
               (10, 9, 8, 7, 4), (10, 9, 8, 7, 3, 2, 4),
               lax.ScatterDimensionNumbers(
                   update_window_dims=(4, 5, 6), inserted_window_dims=(1,),
                   scatter_dims_to_operand_dims=(0, 1, 2, 3)),
               ("Scatter op has window of size 4; doesn't match operand of "
                "rank 5.")),
              ("InsufficientWindowDimsV2", (10, 49, 48, 47, 46, 45),
               (10, 9, 8, 7, 3), (10, 9, 8, 7, 3, 2, 4),
               lax.ScatterDimensionNumbers(
                   update_window_dims=(4, 5, 6), inserted_window_dims=(1,),
                   scatter_dims_to_operand_dims=(1, 2, 3),
                   operand_batching_dims=(0,),
                   scatter_indices_batching_dims=(0,)),
               ("Scatter op has window of size 5; doesn't match operand of "
                "rank 6.")),
              ("RepeatedOperandBatchingDims", (50, 49, 48, 47, 46),
               (10, 9, 8, 7, 5), (10, 9, 8, 7, 3, 2, 4),
               lax.ScatterDimensionNumbers(
                   update_window_dims=(4, 5, 6), inserted_window_dims=(0, 1),
                   scatter_dims_to_operand_dims=(0, 1, 4),
                   operand_batching_dims=(2, 3, 3)),
               "operand_batching_dims in scatter op must not repeat"),
              ("NonAscendingOperandBatchingDims", (50, 49, 48, 47, 46),
               (10, 9, 8, 7, 5), (10, 9, 8, 7, 3, 2, 4),
               lax.ScatterDimensionNumbers(
                   update_window_dims=(4, 5, 6), inserted_window_dims=(0, 1),
                   scatter_dims_to_operand_dims=(0, 1, 4),
                   operand_batching_dims=(3, 2)),
               "operand_batching_dims in scatter op must be sorted"),
               ("OutOfBoundsOperandBatchingDims", (50, 49, 48, 47, 46),
               (10, 9, 8, 7, 5), (10, 9, 8, 7, 3, 2, 4),
               lax.ScatterDimensionNumbers(
                   update_window_dims=(4, 5, 6), inserted_window_dims=(),
                   scatter_dims_to_operand_dims=(0, 1, 2, 3, 4),
                   operand_batching_dims=(0, 10)),
               ("Invalid operand_batching_dims set in scatter op; valid range "
                "is")),
              ("NonDisjointCollapsedAndBatchingDims", (50, 49, 48, 47, 46, 45),
               (10, 9, 8, 7, 5), (10, 9, 8, 7, 3, 2, 4),
               lax.ScatterDimensionNumbers(
                   update_window_dims=(4, 5, 6), inserted_window_dims=(0, 1),
                   scatter_dims_to_operand_dims=(0, 1, 4),
                   operand_batching_dims=(1, 2)),
               ("inserted_window_dims and operand_batching_dims in scatter op "
                "must be disjoint")),
              ("NonDisjointScatterDimsToOperandDimsAndBatchingDims",
               (50, 49, 48, 47, 46), (10, 9, 8, 7, 5),
               (10, 9, 8, 7, 3, 2, 4),
               lax.ScatterDimensionNumbers(
                   update_window_dims=(4, 5, 6), inserted_window_dims=(0, 1),
                   scatter_dims_to_operand_dims=(0, 1, 2, 4),
                   operand_batching_dims=(2, 3)),
               ("scatter_dims_to_operand_dims and operand_batching_dims in "
                "scatter op must be disjoint")),
              ("RepeatedScatterIndicesBatchingDims", (50, 49, 48, 47, 46),
               (10, 9, 8, 7, 5), (10, 9, 8, 7, 3, 2, 4),
               lax.ScatterDimensionNumbers(
                   update_window_dims=(4, 5, 6), inserted_window_dims=(0, 1),
                   scatter_dims_to_operand_dims=(0, 1, 2, 3, 4),
                   scatter_indices_batching_dims=(0, 1, 0)),
               "scatter_indices_batching_dims in scatter op must not repeat"),
              ("OutOfBoundsScatterIndicesBatchingDims", (50, 49, 48, 47, 46),
               (10, 9, 8, 7, 5), (10, 9, 8, 7, 3, 2, 4),
               lax.ScatterDimensionNumbers(
                   update_window_dims=(4, 5, 6), inserted_window_dims=(0, 1),
                   scatter_dims_to_operand_dims=(0, 1, 2, 3, 4),
                   scatter_indices_batching_dims=(0, 5)),
               ("Invalid scatter_indices_batching_dims set in scatter op; "
                "valid range")),
              ("IndexVectorDimInScatterIndicesBatchingDims",
               (50, 49, 48, 47, 46), (10, 9, 8, 7, 5),
               (10, 9, 8, 7, 3, 2, 4),
               lax.ScatterDimensionNumbers(
                   update_window_dims=(4, 5, 6), inserted_window_dims=(0, 1),
                   scatter_dims_to_operand_dims=(0, 1, 2, 3, 4),
                   scatter_indices_batching_dims=(0, 4)),
               ("Scatter op cannot have the index vector dimension as a "
                "batching dimension")),
              ("MismatchingNumberOfBatchingDims", (50, 49, 48, 47, 46, 45),
               (10, 9, 8, 7, 4), (10, 9, 8, 7, 3, 2, 4),
               lax.ScatterDimensionNumbers(
                   update_window_dims=(4, 5, 6), inserted_window_dims=(1, 2),
                   scatter_dims_to_operand_dims=(1, 2, 3, 4),
                   operand_batching_dims=(0,),
                   scatter_indices_batching_dims=(0, 1)),
               ("Scatter op requires equal numbers of operand_batching_dims "
                "and scatter_indices_batching_dims")),
              ("MismatchingBatchingDimSizes", (10, 9, 48, 47, 46, 45),
               (10, 9, 8, 7, 2), (10, 9, 8, 7, 3, 2, 4),
               lax.ScatterDimensionNumbers(
                   update_window_dims=(4, 5, 6), inserted_window_dims=(2,),
                   scatter_dims_to_operand_dims=(2, 3),
                   operand_batching_dims=(0, 1),
                   scatter_indices_batching_dims=(1, 0)),
               ("Scatter op requires operand batching dimensions and indices "
                "batching dimensions to have the same shape"))
           ]
      )
  def testScatterShapeCheckingRule(self, operand_shape, indices_shape,
                                   update_shape, dimension_numbers, msg):
    indices = np.zeros(indices_shape, dtype=np.int32)
    def f(x, y):
      operand = lax.broadcast(x, operand_shape)
      updates = lax.broadcast(y, update_shape)
      return lax.scatter(operand, indices, updates, dimension_numbers)
    with self.assertRaisesRegex(TypeError, msg):
      jax.eval_shape(f, np.int32(1), np.int32(1))

  def testIssue831(self):
    # Tests the DeviceTuple constant handler
    def f(x):
      g = lambda *args: args[1]
      return jax.jit(lax.fori_loop, static_argnums=(2,))( 0, 10, g, x)

    jax.jit(f)(1.)  # doesn't crash

  def testReshapeWithUnusualShapes(self):
    ans = lax.reshape(np.ones((3,), np.float32), (lax.add(1, 2), 1))
    self.assertAllClose(ans, np.ones((3, 1), np.float32))

    self.assertRaisesRegex(
      TypeError,
      "Shapes must be 1D sequences of concrete values of integer type.*",
      lambda: lax.reshape(np.ones(3,), (np.array([3, 1]),)))

    self.assertRaisesRegex(
      TypeError,
      "Shapes must be 1D sequences of concrete values of integer type.*",
      lambda: lax.reshape(np.ones(3,), (1.5, 2.0)))

  def testDynamicSliceTypeErrors(self):
    self.assertRaisesRegex(
      TypeError,
      "index arguments to dynamic_slice must be integers of the same type",
      lambda: lax.dynamic_slice(np.ones((3, 4), dtype=np.float32),
                                (np.int32(1), np.int16(2)), (2, 2)))

  def testDynamicUpdateSliceTypeErrors(self):
    self.assertRaisesRegex(
      TypeError,
      "index arguments to dynamic_update_slice must be integers of the same "
      "type",
      lambda: lax.dynamic_update_slice(np.ones((3, 4), dtype=np.float32),
                                       np.zeros((2, 2), dtype=np.float32),
                                       (np.int32(1), np.int16(2))))

  def test_reduction_with_repeated_axes_error(self):
    with self.assertRaisesRegex(ValueError, "duplicate value in 'axes' .*"):
      lax.reduce(np.arange(3), 0, lax.add, (0, 0))

  @parameterized.parameters([lax.rem, lax.lt, lax.gt, lax.ge, lax.le])
  def test_ops_do_not_accept_complex_dtypes(self, op):
    with self.assertRaisesRegex(TypeError, ".*does not accept dtype complex.*"):
      op(2+3j, 4+5j)

  @parameterized.parameters([lax.add, lax.mul, lax.div, lax.rem, lax.lt, lax.gt,
                             lax.ge, lax.le, lax.eq, lax.ne])
  def test_ops_error_on_mismatched_dtypes(self, op):
    with self.assertRaisesRegex(TypeError, ".*requires arguments to have the same dtypes.*"):
      op(0, 0.0)

  def test_population_count_booleans_not_supported(self):
    # https://github.com/jax-ml/jax/issues/3886
    msg = "population_count does not accept dtype bool"
    with self.assertRaisesRegex(TypeError, msg):
      lax.population_count(True)

  def test_conv_general_dilated_different_input_ranks_error(self):
    # https://github.com/jax-ml/jax/issues/4316
    msg = ("conv_general_dilated lhs and rhs must have the same number of "
           "dimensions")
    dimension_numbers = lax.ConvDimensionNumbers(lhs_spec=(0, 1, 2),
                                                 rhs_spec=(0, 1, 2),
                                                 out_spec=(0, 1, 2))
    kwargs = { 'window_strides': (1,)
             , 'padding': ((0, 0),)
             , 'lhs_dilation': (1,)
             , 'rhs_dilation': (1,)
             , 'dimension_numbers': dimension_numbers
             , 'feature_group_count': 1
             , 'batch_group_count': 1
             , 'precision': None
             }
    lhs, rhs = np.ones((1, 1, 1)), np.ones((1, 1, 1, 1))
    with self.assertRaisesRegex(ValueError, msg):
      lax.conv_general_dilated(lhs, rhs, **kwargs)

  def test_window_strides_dimension_shape_rule(self):
    # https://github.com/jax-ml/jax/issues/5087
    msg = ("conv_general_dilated window and window_strides must have "
           "the same number of dimensions")
    lhs = jax.numpy.zeros((1, 1, 3, 3))
    rhs = np.zeros((1, 1, 1, 1))
    with self.assertRaisesRegex(ValueError, msg):
      jax.lax.conv(lhs, rhs, [1], 'SAME')

  def test_reduce_window_scalar_init_value_shape_rule(self):
    # https://github.com/jax-ml/jax/issues/4574
    args = { "operand": np.ones((4, 4), dtype=np.int32)
           , "init_value": np.zeros((1,), dtype=np.int32)
           , "computation": lax.max
           , "window_dimensions": (2, 2)
           , "window_strides": (2, 2)
           , "padding": "VALID"
           , "base_dilation": (1, 1)
           , "window_dilation": (1, 1)
           }

    msg = (r"reduce_window expected init_values to be scalars but init_values "
           r"have shapes \[\(1,\)\].")
    with self.assertRaisesRegex(TypeError, msg):
      lax.reduce_window(**args)

  def test_reduce_correctly_works_with_pytrees(self):
    operands = {'x': [np.ones(5), np.arange(5)]}
    init_values = {'x': [0., 0]}
    result = lax.reduce(operands, init_values,
                        lambda x, y: jax.tree.map(lax.add, x, y),
                        [0])
    self.assertDictEqual(result, {'x': [5., 10]})

  def test_reduce_with_mismatched_pytrees_errors(self):
    operands = {'x': np.ones(5)}
    bad_init_values = {'y': 0.}

    with self.assertRaisesRegex(ValueError, 'Operands must have the same '
                                'tree structure as init_values'):
      lax.reduce(operands, bad_init_values,
                 lambda x, y: dict(x=x['x'] + y['x']), [0])

  def test_reduce_with_nonscalar_inits_errors(self):
    operands = {'x': np.ones(5)}
    bad_init_values = {'x': np.ones(5)}

    with self.assertRaisesRegex(ValueError,
                                'reduce found non-scalar initial value'):
      lax.reduce(operands, bad_init_values,
                 lambda x, y: dict(x=x['x'] + y['x']), [0])

  def test_select_jvp_complexity(self):
    jaxpr = jax.make_jaxpr(lambda x: jax.jvp(lambda x: lax.select(True, x, x),
                                             (x,), (1.,)))(1.)
    self.assertLen(jaxpr.eqns, 2)

  def testRngBitGenerator(self):
    # This test covers the original behavior of lax.rng_bit_generator, which
    # required x64=True, and only checks shapes and jit invariance.
    if not config.enable_x64.value:
      raise SkipTest("RngBitGenerator requires 64bit key")

    key = np.array((1, 2)).astype(np.uint64)
    def fn(k):
      return lax.rng_bit_generator(
          k, shape=(5, 7), algorithm=lax.RandomAlgorithm.RNG_THREE_FRY)

    out = fn(key)
    out_jit = jax.jit(fn)(key)
    self.assertEqual(out[0].shape, (2,))
    self.assertEqual(out[1].shape, (5, 7))
    self.assertArraysEqual(out[0], out_jit[0])
    self.assertArraysEqual(out[1], out_jit[1])

  def testRngBitGenerator2(self):
    def f(key):
      return lax.rng_bit_generator(key, shape=(5, 7))

    key = np.array((1, 2, 3, 4)).astype(np.uint32)
    out1 = f(key)
    out2 = jax.jit(f)(key)
    self.assertEqual(out1[0].shape, (4,))
    self.assertEqual(out1[1].shape, (5, 7))
    self.assertArraysEqual(out1[0], out2[0])
    self.assertArraysEqual(out1[1], out2[1])

  @jtu.skip_on_devices("tpu")
  def testRngBitGeneratorReturnedKey(self):
    # This test ensures that the key bit-packing/unpacking operations used in
    # the translation rule for rng_bit_generator, on older jaxlibs and at time
    # of writing on GPU, are inverses of one another.
    key = np.array([3, 1, 4, 2], dtype=np.dtype('uint32'))
    new_key, _ = lax.rng_bit_generator(key, (0,))
    self.assertAllClose(key, new_key)

  def test_rng_bit_generator_vmap(self):
    def f(key):
      return lax.rng_bit_generator(key, shape=(5, 7))

    keys = np.arange(3 * 4).reshape((3, 4)).astype(np.uint32)
    out_keys, bits = jax.vmap(f)(keys)
    self.assertEqual(out_keys.shape, (3, 4))
    self.assertEqual(bits.shape, (3, 5, 7))

  def test_rng_bit_generator_vmap_vmap(self):
    def f(key):
      return lax.rng_bit_generator(key, shape=(5, 7))

    keys = np.arange(2 * 3 * 4).reshape((2, 3, 4)).astype(np.uint32)
    out_keys, bits = jax.vmap(jax.vmap(f))(keys)
    self.assertEqual(out_keys.shape, (2, 3, 4))
    self.assertEqual(bits.shape, (2, 3, 5, 7))

  @jtu.sample_product(
      dtype=lax_test_util.all_dtypes + lax_test_util.python_scalar_types,
      weak_type=[True, False],
  )
  def test_const(self, dtype, weak_type):
    if dtype in set(lax_test_util.python_scalar_types):
      val = dtype(0)
    else:
      val = lax_internal._convert_element_type(0, np.dtype(dtype),
                                               weak_type=weak_type)

    const = lax_internal._const(val, 0)
    self.assertEqual(dtypes.dtype(val), dtypes.dtype(const))

  def testIgammaSpecial(self):
    self.assertEqual(lax.igamma(1., np.inf), 1.)
    self.assertEqual(lax.igammac(1., np.inf), 0.)

  def testRegressionIssue5728(self):
    # The computation in this test gave garbage data on CPU due to an LLVM bug.
    @jax.jit
    def f(inputs):
      out_action_2 = lax.slice_in_dim(inputs, 0, 15, axis=-1)
      mask = lax.slice_in_dim(inputs, 7, 22, axis=-1)
      out_action_2 = lax.select(lax.eq(mask, np.float32(0)),
                                lax.broadcast(np.float32(42), (1, 15)),
                                out_action_2)
      return lax.pad(out_action_2, np.float32(42), [(0, 0, 0), (0, 15, 0)])
    self.assertArraysEqual(np.full((1, 30), np.float32(42)),
                           f(np.zeros((1, 24), dtype=np.float32)))

  def testDynamicSliceUnsignedNoNormalization(self):
    # Test that no negative index correction is done for unsigned indices.
    f = lambda x, i: lax.dynamic_slice(x, [i], [1])
    x = np.arange(200)
    i = np.uint32(128)
    jaxpr = jax.make_jaxpr(f)(x, i)
    self.assertLen(jaxpr.eqns, 1)
    self.assertEqual(jaxpr.eqns[0].primitive, lax.dynamic_slice_p)

  def testDynamicSliceU8Index(self):
    # Regression test for u8 index in dynamic-slice (#6122)
    x = np.arange(200)
    np.testing.assert_equal(
        np.array(lax.dynamic_slice(x, np.uint8([128]), (1,))), [128])

  def testDynamicSliceNarrowSignedNegativeIndex(self):
    # Regression test for https://github.com/jax-ml/jax/issues/42354
    x = jnp.arange(200, dtype=jnp.int32)
    self.assertArraysEqual(
        lax.dynamic_slice(x, (jnp.int8(-1),), (1,)),
        np.array([199], dtype=np.int32),
    )
    self.assertArraysEqual(
        lax.dynamic_slice(x, (np.int8(-1),), (1,)),
        np.array([199], dtype=np.int32),
    )
    x2d = jnp.arange(2000, dtype=jnp.int32).reshape(200, 10)
    self.assertArraysEqual(
        lax.dynamic_slice_in_dim(x2d, jnp.int8(-1), 1, axis=0),
        x2d[199:200],
    )
    updated = lax.dynamic_update_index_in_dim(
        jnp.zeros((200, 2), dtype=jnp.int32),
        jnp.array([7, 8], dtype=jnp.int32),
        jnp.int8(-1),
        axis=0,
    )
    self.assertArraysEqual(updated[199], np.array([7, 8], dtype=np.int32))

  def test_dot_general_batching_python_builtin_arg(self):
    # https://github.com/jax-ml/jax/issues/16805
    @jax.remat
    def f(x):
      return jax.lax.dot_general(x, x, (([], []), ([], [])))

    jax.hessian(f)(1.0)  # don't crash

  def test_constant_folding_complex_to_real_scan_regression(self):
    # regression test for github.com/jax-ml/jax/issues/19059
    def g(hiddens):
      hiddens_aug = jnp.vstack((hiddens[0], hiddens))
      new_hiddens = hiddens_aug.copy()
      diff = new_hiddens[:-1] - hiddens
      diff = new_hiddens[:-1] - hiddens
      out = jnp.trace(jnp.conj(diff).T @ diff).real
      return jnp.array(out, dtype=jnp.complex64)

    def _step(carry, arg):
      primals, f_vjp = jax.vjp(
          g,
          jax.random.normal(jax.random.key(0), (9, 8), dtype=jnp.complex64),
      )
      f_vjp(np.array(1.0 + 0j, 'complex64'))[0]
      return carry, carry

    a, b = jax.lax.scan(_step, 0, jnp.arange(4, dtype=jnp.complex64))

  @parameterized.parameters([float, np.array, np.float32, jnp.float32])
  def testAsarray(self, typ):
    x = typ(1.0)
    x_arr = lax_internal.asarray(x)
    self.assertArraysEqual(x, x_arr)
    self.assertIsInstance(x_arr, jax.Array)

    # jaxpr should not bind any primitives, whether called directly or
    # as a closure:
    jaxpr = jax.make_jaxpr(lax_internal.asarray)(x)
    self.assertLen(jaxpr.eqns, 0)

    asarray_closure = lambda: lax_internal.asarray(x)
    jaxpr = jax.make_jaxpr(asarray_closure)()
    self.assertLen(jaxpr.eqns, 0)

    # Regression test for https://github.com/jax-ml/jax/issues/19334
    # lax.asarray as a closure should not trigger transfer guard.
    with jax.transfer_guard('disallow'):
      jax.jit(asarray_closure)()

  def test_optimization_barrier(self):
    x = lax.optimization_barrier((2, 3))
    self.assertEqual((2, 3), x)

  def test_optimization_barrier_autodiff(self):
    def f(x):
      y = 1. * x
      x, y = lax.optimization_barrier((x, y))
      z = 2. * x
      return y + z
    g = jax.grad(f)(5.)  # doesn't crash
    self.assertAllClose(g, 3., check_dtypes=False)

  def test_optimization_barrier_backward_pass_zeros(self):
    def f(x):
      y = jnp.log(x)
      y, x = jax.lax.optimization_barrier((y, x))
      return x
    not_nan = jax.grad(f)(0.)
    self.assertFalse(jnp.isnan(not_nan))

  @jtu.sample_product(
      use_jit=[True, False],
      zero_all_val_cts=[True, False],
  )
  def test_optimization_barrier_grad_refs(self, use_jit, zero_all_val_cts):
    x_ref = jax.new_ref(2.0)
    y_ref = jax.new_ref(5.0)

    def f(x, x_ref, y, y_ref, z):
      x, x_ref, y, y_ref, z = jax.lax.optimization_barrier(
          (x, x_ref, y, y_ref, z)
      )
      if zero_all_val_cts:
        return x_ref[...] * y_ref[...]
      return x * x_ref[...] + z * y_ref[...]

    if use_jit:
      f = jax.jit(f)

    _, f_vjp = jax.vjp(f, 3.0, x_ref, 7.0, y_ref, 11.0)
    x_grad_ref = jax.new_ref(0.0)
    y_grad_ref = jax.new_ref(0.0)
    f_vjp = f_vjp.with_refs(
        jax.ad.GradValue(),
        x_grad_ref,
        jax.ad.GradValue(),
        y_grad_ref,
        jax.ad.GradValue(),
    )
    dx, dx_ref, dy, dy_ref, dz = f_vjp(1.0)
    self.assertIsInstance(dx_ref, jax.ad.GradRef)
    self.assertIsInstance(dy_ref, jax.ad.GradRef)
    if zero_all_val_cts:
      self.assertAllClose(dx, 0.0)
      self.assertAllClose(dy, 0.0)
      self.assertAllClose(dz, 0.0)
      self.assertAllClose(x_grad_ref[...], 5.0)
      self.assertAllClose(y_grad_ref[...], 2.0)
    else:
      self.assertAllClose(dx, 2.0)
      self.assertAllClose(dy, 0.0)
      self.assertAllClose(dz, 5.0)
      self.assertAllClose(x_grad_ref[...], 3.0)
      self.assertAllClose(y_grad_ref[...], 11.0)

  def test_shape_as_value_handles_static_shapes(self):
    result = lax.shape_as_value(())
    self.assertArraysEqual(result, lax.full((0,), np.array(0, np.int32)))

    result = lax.shape_as_value((2,))
    self.assertArraysEqual(result, np.asarray((2,), np.int32))

    result = lax.shape_as_value((2, 3))
    self.assertArraysEqual(result, np.asarray((2, 3), np.int32))

  def test_shape_as_value_handles_polymorphic_shapes(self):
    @jax.jit
    def f(x):
      return lax.shape_as_value(x.shape)

    exported = export.export(f)(
        jax.ShapeDtypeStruct(export.symbolic_shape("a"), jnp.float32)
    )
    result = exported.call(np.ones((1), dtype=np.float32))
    self.assertArraysEqual(result, np.asarray((1,), np.int64))
    result = exported.call(np.ones((2), dtype=np.float32))
    self.assertArraysEqual(result, np.asarray((2,), np.int64))

    exported = export.export(f)(
        jax.ShapeDtypeStruct(export.symbolic_shape("a, b"), jnp.float32)
    )
    result = exported.call(np.ones((1, 2), dtype=np.float32))
    self.assertArraysEqual(result, np.asarray((1, 2), np.int64))
    result = exported.call(np.ones((3, 4), dtype=np.float32))
    self.assertArraysEqual(result, np.asarray((3, 4), np.int64))

  @jtu.sample_product(
      name = ['abs'],
      dtype = ['int4', 'uint4'],
  )
  def test_int4_non_support_errors(self, name, dtype):
    func = getattr(lax, name)
    arg = lax.iota(dtype, 3)
    with self.assertRaisesRegex(TypeError, f'{name} does not accept dtype {dtype}.'):
      func(arg)

  @jtu.sample_product(
      name = ['bitwise_not', 'neg', 'sign'],
      dtype = ['int4', 'uint4'],
  )
  def test_int4_unary_ops(self, name, dtype):
    func = getattr(lax, name)
    rng = jtu.rand_default(self.rng())
    x = rng(3, dtype)
    actual = func(x)
    expected = func(x.astype('int8')).astype(dtype)
    self.assertArraysEqual(actual, expected, check_dtypes=True)

  @jtu.sample_product(
      name = ['add', 'sub', 'mul', 'div', 'rem', 'max', 'min',
              'shift_left', 'shift_right_arithmetic', 'shift_right_logical',
              'bitwise_and', 'bitwise_or', 'bitwise_xor',
              'eq', 'ne', 'gt', 'ge', 'lt', 'le'],
      dtype = ['int4', 'uint4'],
  )
  def test_int4_binary_ops(self, name, dtype):
    func = getattr(lax, name)
    rng = jtu.rand_default(self.rng())
    x, y = rng(3, dtype), rng(3, dtype)
    actual = func(x, y)
    expected = func(x.astype('int8'), y.astype('int8'))
    if expected.dtype == 'int8':
      expected = expected.astype(dtype)
    self.assertArraysEqual(actual, expected, check_dtypes=True)

  def test_gather_with_asymmetric_dtype(self):
    @jax.custom_vjp
    def f(x):
      return x

    def f_fwd(x):
      return f(x), ()

    def f_bwd(res, g):
      del res
      return g.astype(jnp.bfloat16),

    f.defvjp(f_fwd, f_bwd)

    def g(x):
      idx = jnp.argsort(x)
      x = x.at[idx].get()
      return f(x)

    x = jnp.arange(8, dtype=jnp.float8_e4m3fn)
    _, vjp_fn = jax.vjp(g, x)
    cts = vjp_fn(jnp.ones((8,), dtype=jnp.float8_e4m3fn))  # Don't crash
    self.assertEqual(cts[0].dtype, jnp.bfloat16)

  def test_stop_gradient_on_ints(self):
    # https://github.com/jax-ml/jax/issues/33689
    @jax.custom_gradient
    def f(x):
      def fbwd(g):
        return jnp.ones_like(x)
      return (x, jnp.round(x).astype(jnp.int32)), fbwd

    def loss(x):
      y, i = f(x)
      y_nograd, i_nograd = jax.lax.stop_gradient((y, i))
      self.assertEqual(type(y_nograd), type(i_nograd))
      return jnp.sum(f(y)[0])

    jax.grad(loss)(jnp.ones((3,)))

  def test_no_complex_to_real_cast_warning_in_transpose(self):
    # https://github.com/jax-ml/jax/issues/33521
    def f(x, y):
      return jax.lax.dot(x, y).real

    x = jnp.arange(5, dtype='float32')
    y = jnp.arange(5, dtype='complex64')
    with self.assertNoWarnings():
      jax.jacobian(f)(x, y)

  def test_dce_sink_prevents_xla_dce(self):

    x = jnp.array(1.0)

    def f(x):
      y = x + 1
      lax.dce_sink(y, prevent_mlir_dce=True)
      return x
    hlo = jax.jit(f).lower(x).compile().as_text()
    self.assertIn("custom_call", hlo)
    self.assertIn("dce_sink", hlo)
    self.assertIn("add", hlo)

    def g(x):
      y = x + 1
      lax.dce_sink(y)  # default prevent_mlir_dce=False
      return x
    hlo = jax.jit(g).lower(x).compile().as_text()
    self.assertNotIn("add", hlo)

  def test_dce_sink_vmap_of_while(self):
    # dce_sink is a 0-output, effect-only primitive; its batching rule must
    # not emit an output. Regression test for a batching-arity bug that made
    # vmap over a while_loop containing a dce_sink fail with
    # "foreach() argument 2 is longer than argument 1".
    def cond(c):
      x, i = c
      return i < 3
    def body(c):
      x, i = c
      lax.dce_sink(x > 0)
      return x + 1., i + 1
    def f(x):
      x, _ = lax.while_loop(cond, body, (x, jnp.int32(0)))
      return x
    out = jax.jit(jax.vmap(f))(jnp.arange(3.))
    self.assertAllClose(out, jnp.arange(3.) + 3., check_dtypes=False)

  def testStagePreservesWeakType(self):
    aval = core.ShapedArray((), np.float32, weak_type=True)
    x = literals.TypedNdArray(np.array(1.0, dtype=np.float32), aval=aval)
    y = lax_internal.stage(x)
    self.assertTrue(dtypes.is_weakly_typed(y))

  def test_polynomial_scan_no_prebroadcast(self):
    # When lax.polynomial lowers via lax.scan (len(coeffs) > unroll),
    # coefficients should only be broadcast to their joint coefficient shape
    # before stacking, rather than pre-broadcast to the output shape outside the
    # while loop.
    def while_operand_shapes(lowered):
      module = lowered.compiler_ir()
      main = module.body.operations[0]
      while_ops = [
          op for op in main.body.blocks[0].operations
          if op.operation.name == "stablehlo.while"
      ]
      self.assertLen(while_ops, 1)
      return [tuple(v.type.shape) for v in while_ops[0].operands]

    x = jnp.arange(100, dtype=jnp.float32)
    coeffs = [1.0, 2.0, 3.0, 4.0]
    fn_scan = jax.jit(lambda z: lax.polynomial(z, coeffs, unroll=1))
    fn_unrolled = jax.jit(lambda z: lax.polynomial(z, coeffs, unroll=len(coeffs)))
    self.assertAllClose(fn_scan(x), fn_unrolled(x))
    # Operands are: stacked coeffs (4,), x (100,), loop index (), carry (100,).
    self.assertCountEqual(
        while_operand_shapes(fn_scan.lower(x)),
        [(4,), (100,), (), (100,)],
    )

    # Mixed scalar and size-1 non-scalar coefficients with a (100, 5) input
    # should stack to (4, 1, 5), not (4, 100, 5).
    x2 = jnp.ones((100, 5), dtype=jnp.float32)
    c_row = jnp.arange(5, dtype=jnp.float32)[None, :]
    fn_scan2 = jax.jit(
        lambda z, c: lax.polynomial(z, [1.0, c, 3.0, c], unroll=1)
    )
    fn_unrolled2 = jax.jit(
        lambda z, c: lax.polynomial(z, [1.0, c, 3.0, c], unroll=4)
    )
    self.assertAllClose(fn_scan2(x2, c_row), fn_unrolled2(x2, c_row))
    self.assertCountEqual(
        while_operand_shapes(fn_scan2.lower(x2, c_row)),
        [(4, 1, 5), (100, 5), (), (100, 5)],
    )

  def test_polynomial_uses_fmuladd(self):
    x = jnp.float32(1.0 + 2**-20)
    c0 = jnp.float32(-1.0)
    c1 = jnp.float32(1.0 - 2**-20)
    expected_fused = jnp.float32(-(2**-40))

    unrolled_fn = jax.jit(lambda z: lax.polynomial(z, [c0, c1, 0.0], unroll=4))
    scan_fn = jax.jit(lambda z: lax.polynomial(z, [c0, c1, 0.0, 0.0], unroll=1))
    polyval_fn = jax.jit(lambda p, z: jnp.polyval(p, z))

    for fn in (unrolled_fn, scan_fn):
      cpu_hlo = fn.trace(x).lower(lowering_platforms=("cpu",)).as_text()
      if jtu.stablehlo_version_at_least("1.24.0"):
        self.assertIn("stablehlo.fma", cpu_hlo)
      tpu_hlo = fn.trace(x).lower(lowering_platforms=("tpu",)).as_text()
      self.assertNotIn("stablehlo.fma", tpu_hlo)

    if jtu.stablehlo_version_at_least("1.24.0"):
      polyval_cpu_hlo = (
          polyval_fn.trace(jnp.array([c1, c0]), x)
          .lower(lowering_platforms=("cpu",))
          .as_text()
      )
      self.assertIn("stablehlo.fma", polyval_cpu_hlo)

    exported_poly = export.export(unrolled_fn, platforms=("cpu",))(x)
    self.assertNotIn("stablehlo.fma", exported_poly.mlir_module())

    if jtu.test_device_matches(["cpu", "gpu"]) and lax_test_util.backend_supports_fma(jnp.float32):
      self.assertEqual(lax.polynomial(x, [c0, c1]), expected_fused)
      self.assertEqual(scan_fn(x), expected_fused)
      self.assertEqual(polyval_fn(jnp.array([c1, c0]), x), expected_fused)
    else:
      self.assertIn(
          lax.polynomial(x, [c0, c1]), (expected_fused, jnp.float32(0.0))
      )

    # Integer and complex polynomials continue to lower via mul + add.
    xi = jnp.int32(3)
    self.assertEqual(lax.polynomial(xi, [1, 5, 2]), jnp.int32(34))
    self.assertEqual(jnp.polyval(jnp.array([2, 5, 1], dtype=jnp.int32), xi), jnp.int32(34))
    xc = jnp.complex64(1.0 + 2.0j)
    cc = [jnp.complex64(1.0), jnp.complex64(2.0 - 1.0j), jnp.complex64(0.5j)]
    self.assertAllClose(
        lax.polynomial(xc, cc), cc[0] + xc * (cc[1] + xc * cc[2])
    )


class LazyConstantTest(jtu.JaxTestCase):
  def _Check(self, make_const, expected):
    # check casting to ndarray works
    asarray_result = np.asarray(make_const())

    # check passing as an argument works (should hit constant handler)
    zero = np.array(0, expected.dtype)
    argument_result = lax.add(zero, make_const())

    # check looping into a compiled computation works
    jit_result = jax.jit(lambda x: lax.add(x, make_const()))(zero)

    # ensure they're all the same
    self.assertAllClose(asarray_result, expected)
    self.assertAllClose(argument_result, expected)
    self.assertAllClose(jit_result, expected)

    # ensure repr doesn't crash
    repr(make_const())

  @jtu.sample_product(
    dtype=lax_test_util.default_dtypes + [None],
    shape=[(), (3,), (2, 3), (2, 3, 4), (1001, 1001)],
    fill_value=[0, 1, np.pi],
  )
  def testFilledConstant(self, shape, fill_value, dtype):
    make_const = lambda: lax.full(shape, fill_value, dtype)
    expected = np.full(shape, fill_value,
                        dtype or dtypes.dtype(fill_value))
    self._Check(make_const, expected)

  @jtu.sample_product(
    [dict(shape=shape, dimension=dimension)
     for shape in [(), (3,), (2, 3), (2, 3, 4)]
     # TODO(mattjj): re-enable (1001, 1001), (101, 101, 101),
     for dimension in range(len(shape))],
    dtype=lax_test_util.default_dtypes,
  )
  def testIotaConstant(self, dtype, shape, dimension):
    make_const = lambda: lax.broadcasted_iota(dtype, shape, dimension)

    arr = np.arange(shape[dimension], dtype=dtypes.canonicalize_dtype(dtype))
    singleton_shape = [1] * len(shape)
    singleton_shape[dimension] = shape[dimension]
    expected = np.broadcast_to(arr.reshape(singleton_shape), shape)

    self._Check(make_const, expected)

  @jtu.sample_product(
    [dict(shape=shape, axes=axes)
      for shape, axes in [
          [(2, 3), (0, 1)],
          [(2, 3, 4), (0, 1)],
          [(2, 3, 4), (0, 2)],
          [(2, 3, 4), (1, 2)],
          [(2, 3, 4), (0, 1, 2)],
          [(2, 3, 4, 2), (0, 1, 2)],
          [(2, 3, 4, 2), (0, 2, 3)],
          [(1001, 1001), (0, 1)],
      ]],
    dtype=lax_test_util.default_dtypes,
  )
  def testDeltaConstant(self, dtype, shape, axes):
    make_const = lambda: lax_internal._delta(dtype, shape, axes)
    # don't check the asarray case, just assume it's right
    expected = np.asarray(make_const())
    self._Check(make_const, expected)

  def testBroadcastInDim(self):
    arr = lax.full((2, 1), 1.) + 1.
    arr_np = np.full((2, 1), 1.) + 1.
    expected = lax_reference.broadcast_in_dim(arr_np, (2, 1, 3), (0, 2))
    make_const = lambda: lax.broadcast_in_dim(arr, (2, 1, 3), (0, 2))
    self._Check(make_const, expected)

  @jtu.sample_product(
    input_type=[int, float, np.int32, np.float32, np.array],
    dtype=[np.int32, np.float32],
    jit=[True, False],
    value=[0, 1],
  )
  def testConvertElementReturnType(self, input_type, dtype, value, jit):
    op = lambda x: lax.convert_element_type(x, dtype)
    if jit:
      op = jax.jit(op)
    result = op(input_type(value))
    assert isinstance(result, jax.Array)

  @jtu.sample_product(
      dtype_in=lax_test_util.all_dtypes, dtype_out=lax_test_util.all_dtypes)
  @jtu.ignore_warning(category=np.exceptions.ComplexWarning)
  def testConvertElementTypeAvoidsCopies(self, dtype_in, dtype_out):
    x = jax.device_put(np.zeros(5, dtype_in))
    self.assertEqual(x.dtype, dtype_in)
    y = lax.convert_element_type(x, dtype_out)
    self.assertEqual(y.dtype, dtype_out)
    x_buf = x
    y_buf = y
    if np.dtype(dtype_in) == np.dtype(dtype_out):
      self.assertEqual(x_buf.unsafe_buffer_pointer(),
                       y_buf.unsafe_buffer_pointer())
    else:
      self.assertNotEqual(x_buf.unsafe_buffer_pointer(),
                          y_buf.unsafe_buffer_pointer())

  @jtu.sample_product(
    index_dtype=jtu.dtypes.all_inexact + jtu.dtypes.boolean,
    jax_fn=[lax.argmin, lax.argmax],
  )
  def testArgMinMaxIndexDtypeError(self, jax_fn, index_dtype):
    with self.assertRaisesRegex(TypeError,
                                "index_dtype must be an integer type"):
      jax_fn(np.ones((2, 2)), axis=0, index_dtype=index_dtype)

  @parameterized.parameters([lax.argmin, lax.argmax])
  def testArgMinMaxEmptyError(self, jax_fn):
    with self.assertRaisesRegex(ValueError,
                                "require non-empty reduced dimension"):
      jax_fn(np.ones((0, 2)), axis=0, index_dtype=np.int32)

  @parameterized.parameters([lax.argmin, lax.argmax])
  def testArgMinMaxInvalidAxisError(self, jax_fn):
    with self.assertRaisesRegex(ValueError,
                                "Invalid axis -1 for operand"):
      jax_fn(np.ones((2, 3)), axis=-1, index_dtype=np.int32)

  @jtu.sample_product(
    jax_fn=[lax.argmin, lax.argmax],
    weak_type=[False, True],
  )
  def testArgMinMaxWeakType(self, jax_fn, weak_type):
    op = lambda x: jax_fn(x, axis=0, index_dtype=np.int32)
    x_in = lax_internal._convert_element_type(np.ones((2, 2)),
                                              weak_type=weak_type)
    self.assertEqual(dtypes.is_weakly_typed(x_in), weak_type)
    x_out = op(x_in)
    self.assertEqual(dtypes.is_weakly_typed(x_out), False)
    x_out_jit = jax.jit(op)(x_in)
    self.assertEqual(dtypes.is_weakly_typed(x_out_jit), False)

  def testArgMaxOfNanChoosesNaN(self):
    self.assertEqual(lax.argmax(np.array([0., np.nan]), axis=0,
                                index_dtype=np.int32), 1)

  unary_op_types = {}
  for r in lax_test_util.lax_ops():
    if r.nargs == 1:
      unary_op_types[r.op] = (unary_op_types.get(r.op, set()) |
                              {np.dtype(t) for t in r.dtypes})

  @parameterized.named_parameters(
      {"testcase_name": f"_{op}", "op_name": op, "rec_dtypes": dtypes}
      for op, dtypes in unary_op_types.items())
  def testUnaryWeakTypes(self, op_name, rec_dtypes):
    """Test that all lax unary ops propagate weak_type information appropriately."""
    if op_name == "bitwise_not":
      raise unittest.SkipTest("https://github.com/jax-ml/jax/issues/12066")
    # Find a valid dtype for the function.
    for dtype in [float, int, complex, bool]:
      dtype = dtypes.canonicalize_dtype(dtype)
      if dtype in rec_dtypes:
        py_val = dtype.type(1).item()
        lax_val = lax.full((), py_val, dtype)
        break
    else:
      raise ValueError(f"no available dtypes in {rec_dtypes}")

    op = getattr(lax, op_name)
    py_op = op(py_val)
    lax_op = op(lax_val)

    self.assertAllClose(py_op, lax_op, check_dtypes=True)
    self.assertFalse(lax_op.aval.weak_type)
    if type(py_val) == bool:
      # Booleans should have weak types stripped.
      self.assertFalse(py_op.aval.weak_type)
    else:
      self.assertTrue(py_op.aval.weak_type)

  def testCumsumLengthOne(self):
    # regression test for issue 4672
    x = lax.full((1,), 1)
    out = lax.cumsum(x)
    self.assertArraysEqual(out, x)

  def testLog1pNearOne(self):
    expected = np.log1p(np.float32(1e-5))
    np.testing.assert_array_almost_equal_nulp(
        expected.astype(np.float32), lax.log1p(np.float32(1e-5)))
    np.testing.assert_array_almost_equal_nulp(
        expected.astype(np.complex64), lax.log1p(np.complex64(1e-5)))


class FooTyRules:
  # handlers

  @staticmethod
  def physical_element_aval(dtype) -> core.ShapedArray:
    return core.ShapedArray((2,), jnp.dtype('uint32'))

  @staticmethod
  def result_handler(sticky_device, aval):
    del sticky_device
    def handler(_, buf):
      return FooArray(aval.shape, buf)
    return handler

  @staticmethod
  def global_sharded_result_handler(aval, out_sharding, committed):
    phys_sharding = out_sharding  # unlike KeyTyRules, assume same shape
    phys_aval = core.physical_aval(aval)
    phys_handler_maker = pxla.global_result_handlers[core.ShapedArray]
    phys_handler = phys_handler_maker(phys_aval, phys_sharding, committed)
    return phys_handler.wrap(lambda arr: FooArray(aval.shape, arr))


class FooTy(dtypes.ExtendedDType):
  type = dtypes.extended
  name = 'foo'
  _rules = FooTyRules

  def __hash__(self) -> int:
    return hash(FooTy)
  def __eq__(self, other) -> bool:
    return type(other) is FooTy
  def __repr__(self) -> str:
    return self.name
  __str__ = __repr__

# primitives

make_p = core.Primitive('make')
bake_p = core.Primitive('bake')
take_p = core.Primitive('take')
jake_p = core.Primitive('jake')

def make(shape): return make_p.bind(shape=tuple(shape))
def bake(k):     return bake_p.bind(k)
def take(k):     return take_p.bind(k)
def jake(k):     return jake_p.bind(k)

@make_p.def_abstract_eval
def make_abstract_eval(*, shape):
  return core.ShapedArray(shape, FooTy())

@bake_p.def_abstract_eval
def bake_abstract_eval(x):
  if type(x.dtype) != FooTy: raise TypeError
  return core.ShapedArray(tuple(reversed(x.shape)), FooTy())

@take_p.def_abstract_eval
def take_abstract_eval(x):
  return core.ShapedArray(x.shape, jnp.dtype('float32'))

@jake_p.def_abstract_eval
def jake_abstract_eval(x):
  return x

# runtime ('outside jit') data types

class FooArray:
  shape: tuple[int, ...]
  data: jax.Array

  def __init__(self, shape, data):
    assert data.shape == (*shape, 2)
    self.shape = shape
    self.data = data

  def __repr__(self) -> str:
    shape = ','.join(map(str, self.shape))
    return f'foo[{shape}] with value\n{self.data}'

  size = property(lambda self: self.data.size // 2)
  ndim = property(lambda self: self.data.ndim - 1)


dtypes.register_canonicalize_value_handler(FooArray, None)


def shard_foo_array_handler(xs, shardings, layouts, copy_semantics):
  results = []
  for x, sharding in safe_zip(xs, shardings):
    device, = sharding._addressable_device_assignment
    aval = core.typeof(x.data)
    results.append(pxla.batched_device_put(
        aval, make_single_device_sharding(device), [x.data], [device]))
  return results

def foo_array_constant_handler(x, aval):
  return array._array_mlir_constant_handler(x.data, aval)

def make_lowering(*, shape):
  return jnp.zeros((*shape, 2), 'uint32')

def bake_lowering(k):
  return k.T

def take_lowering(k):
  return jnp.broadcast_to(jnp.float32(k.size), k.shape)

def jake_lowering(k):
  return jnp.ones((*k.shape, 2), 'uint32')

def bake_vmap(batched_args, batch_dims):
  xs, = batched_args
  bdim_in, = batch_dims
  ys = bake(xs)
  perm = list(reversed(range(xs.ndim)))
  bdim_out = perm[bdim_in]
  return ys, bdim_out


# All tests in this test class are thread-hostile because they add and remove
# primitives from global maps.
@jtu.thread_unsafe_test_class()  # registration isn't thread-safe
class CustomElementTypesTest(jtu.JaxTestCase):

  def setUp(self):
    core.pytype_aval_mappings[FooArray] = \
        lambda x: core.ShapedArray(x.shape, FooTy(), sharding=None)
    pxla.shard_arg_handlers[FooArray] = shard_foo_array_handler
    mlir._constant_handlers[FooArray] = foo_array_constant_handler
    mlir.register_lowering(make_p, mlir.lower_fun(make_lowering, False))
    mlir.register_lowering(bake_p, mlir.lower_fun(bake_lowering, False))
    mlir.register_lowering(take_p, mlir.lower_fun(take_lowering, False))
    mlir.register_lowering(jake_p, mlir.lower_fun(jake_lowering, False))
    batching.defvectorized(take_p)
    batching.primitive_batchers[bake_p] = bake_vmap

  def tearDown(self):
    del core.pytype_aval_mappings[FooArray]
    del mlir._constant_handlers[FooArray]
    del mlir._lowerings[make_p]
    del mlir._lowerings[bake_p]
    del mlir._lowerings[take_p]
    del batching.primitive_batchers[take_p]
    del batching.primitive_batchers[bake_p]

  def test_shaped_array_construction(self):
    aval = core.ShapedArray((), FooTy())
    self.assertEqual(aval.str_short(), 'foo[]')
    aval = core.ShapedArray((3, 4), FooTy())
    self.assertEqual(aval.str_short(), 'foo[3,4]')

  def test_make_jaxpr_identity(self):
    x = types.SimpleNamespace(shape=(3,), dtype=FooTy())
    jaxpr = jax.make_jaxpr(lambda x: x)(x).jaxpr
    # { lambda ; a:foo[3]. let  in (a,) }
    self.assertLen(jaxpr.invars, 1)
    a, = jaxpr.invars
    self.assertEqual(a.aval, core.ShapedArray((3,), FooTy()))
    self.assertLen(jaxpr.outvars, 1)
    a, = jaxpr.outvars
    self.assertEqual(a.aval, core.ShapedArray((3,), FooTy()))

  # tests after here need the primitives

  def test_make_jaxpr_with_primitives(self):
    def f():
      k1 = make((3, 4))
      k2 = bake(k1)
      x  = take(k2)
      return x

    jaxpr = jax.make_jaxpr(f)().jaxpr
    # { lambda ; . let
    #     a:foo[3,4] = make[shape=(3, 4)]
    #     b:foo[4,3] = bake a
    #     c:f32[4,3] = take b
    #   in (c,) }
    self.assertLen(jaxpr.invars, 0)
    self.assertLen(jaxpr.eqns, 3)
    e1, e2, e3 = jaxpr.eqns

    self.assertIs(e1.primitive, make_p)
    self.assertLen(e1.outvars, 1)
    a, = e1.outvars
    self.assertEqual(a.aval, core.ShapedArray((3, 4), FooTy()))

    self.assertIs(e2.primitive, bake_p)
    self.assertLen(e2.outvars, 1)
    b, = e2.outvars
    self.assertEqual(b.aval, core.ShapedArray((4, 3), FooTy()))

    self.assertIs(e3.primitive, take_p)
    self.assertLen(e3.outvars, 1)
    c, = e3.outvars
    self.assertEqual(c.aval, core.ShapedArray((4, 3), np.dtype('float32')))

  # tests after here need FooArray and lowerings

  def test_jit_closure(self):
    k = FooArray((), jnp.arange(2, dtype='uint32'))

    @jax.jit
    def f():
      jnp.add(1, 1)  # make jit not hit trivial dispatch path
      return k

    y = f()  # doesn't crash
    self.assertIsInstance(y, FooArray)
    self.assertEqual(y.shape, ())

  def test_jit_identity(self):
    k = FooArray((), jnp.arange(2, dtype='uint32'))

    @jax.jit
    def f(k):
      jnp.add(1, 1)  # make jit not hit trivial dispatch path
      return k

    y = f(k)  # doesn't crash
    self.assertIsInstance(y, FooArray)
    self.assertEqual(y.shape, ())

  def test_jit_multiple_primitives(self):
    @jax.jit
    def f():
      k1 = make((3,))
      k2 = bake(k1)
      y  = take(k2)
      return y

    y = f()
    self.assertArraysAllClose(y, jnp.array([3., 3., 3.]), check_dtypes=False)

  def test_scan_jaxpr(self):
    ks = jax.jit(lambda: make((3, 4)))()
    f = lambda ks: jax.lax.scan(lambda _, k: (None, bake(k)), None, ks)
    jaxpr = jax.make_jaxpr(f)(ks).jaxpr
    # { lambda ; a:foo[3,4]. let
    #     b:foo[3,4] = scan[
    #       jaxpr={ lambda ; c:foo[4]. let d:foo[4] = bake c in (d,) }
    #     ] a
    #   in (b,) }
    self.assertLen(jaxpr.invars, 1)
    a, = jaxpr.invars
    self.assertEqual(a.aval, core.ShapedArray((3, 4), FooTy()))
    self.assertLen(jaxpr.eqns, 1)
    e, = jaxpr.eqns
    self.assertLen(e.outvars, 1)
    b, = e.outvars
    self.assertEqual(b.aval, core.ShapedArray((3, 4), FooTy()))

  @unittest.skip('removed split_transpose')
  def test_scan_jaxpr_split_transpose(self):
    def stage(x, w):
      x = x @ w
      x = jnp.tanh(x)
      return (x, ())
    def loss(ws, x, split_transpose=False):
      return jnp.sum(jax.lax.scan(stage, x, ws,
                                  _split_transpose=split_transpose)[0])

    def fn(*args, split_transpose=False):
      v, fn_transpose = jax.vjp(
          partial(loss, split_transpose=split_transpose), *args)
      grads = fn_transpose(1.0)
      return *grads, v

    # x : [batch, d_model]
    x = jax.random.uniform(jax.random.key(0), [256, 100])
    # wss : [layers, d_model, d_model]
    wss = jax.random.uniform(jax.random.key(1), [7, 100, 100])

    jaxpr = jax.make_jaxpr(partial(fn))(wss, x)
    jaxpr_split_transpose = jax.make_jaxpr(partial(fn, split_transpose=True))(
        wss, x
    )

    # Check that the shapes were preserved.
    self.assertEqual(jaxpr.in_avals, jaxpr_split_transpose.in_avals)
    self.assertEqual(jaxpr.out_avals, jaxpr_split_transpose.out_avals)

    # The first two outvars (corresponding to gradients of params and inputs)
    # must come from two different loops.
    ct_ws = jaxpr_split_transpose.jaxpr.outvars[0]
    ct_x = jaxpr_split_transpose.jaxpr.outvars[1]

    # The last two equations are the two loops we care about
    backprop_scan = jaxpr_split_transpose.jaxpr.eqns[-2]
    self.assertEqual(backprop_scan.primitive, jax.lax.scan_p)

    param_gradient_map = jaxpr_split_transpose.jaxpr.eqns[-1]
    self.assertEqual(param_gradient_map.primitive, jax.lax.scan_p)
    consts_g, carry_g, _ = param_gradient_map.params['ft_in'].unpack()
    self.assertEqual([len(consts_g), len(carry_g)], [0, 0])

    # Assert that parameter gradients come from the map.
    self.assertEqual(ct_ws, param_gradient_map.outvars[0])
    # And that activation gradients come from the scan.
    self.assertEqual(ct_x, backprop_scan.outvars[0])

  def test_scan_lowering(self):
    ks = jax.jit(lambda: make((3, 4)))()
    f = lambda ks: jax.lax.scan(lambda _, k: (None, bake(k)), None, ks)
    _, out = jax.jit(f)(ks)  # doesn't crash
    self.assertIsInstance(out, FooArray)
    self.assertEqual(out.shape, (3, 4))

  def test_vmap(self):
    ks = jax.jit(lambda: make((3, 4, 5)))()
    ys = jax.vmap(jax.jit(lambda k: take(bake(k))))(ks)
    expected = jnp.broadcast_to(3 * 4 * 5, (3, 5, 4)).astype('float32')
    self.assertAllClose(ys, expected)

  def test_slice(self):
    ks = jax.jit(lambda: make((3, 4)))()
    ys = jax.jit(lambda x: lax.slice_in_dim(x, 1, 3))(ks)
    self.assertIsInstance(ys, FooArray)
    self.assertEqual(ys.shape, (2, 4))

  def test_dynamic_slice(self):
    ks = jax.jit(lambda: make((3, 4)))()
    ys = jax.jit(lambda x, i: lax.dynamic_slice_in_dim(x, i, 2))(ks, 1)
    self.assertIsInstance(ys, FooArray)
    self.assertEqual(ys.shape, (2, 4))

  def test_transpose(self):
    ks = jax.jit(lambda: make((3, 4)))()
    ys = jax.jit(lambda x: x.T)(ks)
    self.assertIsInstance(ys, FooArray)
    self.assertEqual(ys.shape, (4, 3))

  def test_gather(self):
    ks = jax.jit(lambda: make((3, 4)))()
    ys = jax.jit(lambda x: x[1])(ks)
    self.assertIsInstance(ys, FooArray)
    self.assertEqual(ys.shape, (4,))

    ks = jax.jit(lambda: make((3, 4, 5)))()

    ys = jax.jit(lambda x: x[1])(ks)
    self.assertIsInstance(ys, FooArray)
    self.assertEqual(ys.shape, (4, 5))

    ys = jax.jit(lambda x: x[1, 2:4])(ks)
    self.assertIsInstance(ys, FooArray)
    self.assertEqual(ys.shape, (2, 5))

    ys = jax.jit(lambda x: x[1, 2:4, 3])(ks)
    self.assertIsInstance(ys, FooArray)
    self.assertEqual(ys.shape, (2,))

    ys = jax.jit(lambda x: x[:, 2:4, 3:4])(ks)
    self.assertIsInstance(ys, FooArray)
    self.assertEqual(ys.shape, (3, 2, 1))

  def test_gather_batched_index_dtype(self):
    # Regression test for https://github.com/jax-ml/jax/issues/16557
    dtype = jnp.int8
    size = jnp.iinfo(dtype).max + 10
    indices = jnp.zeros(size, dtype=dtype)
    values = jnp.zeros((size, 1))
    results = jax.vmap(lambda x, i: jnp.take(x, i, axis=0))(values, indices)
    self.assertArraysEqual(results, jnp.zeros(size))

  @parameterized.parameters([
    (0,),
    (slice(1),),
    (np.array([0, 2]),),
    (np.array([False, True, True]),)
  ])
  def test_scatter(self, idx):
    k  = jax.jit(lambda: make(()))()
    ks = jax.jit(lambda: make((3,)))()
    ys = jax.jit(lambda x, y: x.at[idx].set(y))(ks, k)
    self.assertIsInstance(ys, FooArray)
    self.assertEqual(ys.shape, (3,))

  def test_equality(self):
    eq = jax.jit(lambda k1, k2: k1 == k2)
    ne = jax.jit(lambda k1, k2: k1 != k2)

    k1 = jax.jit(lambda: make(()))()
    k2 = jax.jit(lambda: jake(make(())))()

    self.assertTrue(eq(k1, k1))
    self.assertFalse(eq(k1, k2))
    self.assertTrue(ne(k1, k2))
    self.assertFalse(ne(k1, k1))

    size = 5
    idx = slice(2, 4)
    ks = jax.jit(lambda k: jake(make((size,))).at[idx].set(k))(k1)
    expected = jnp.zeros(size, dtype=bool).at[idx].set(True)
    self.assertArraysEqual(eq(k1, ks), expected)
    self.assertArraysEqual(ne(k1, ks), ~expected)

  def test_select(self):
    ks = jax.jit(lambda: make((3,)))()
    cs = jnp.array([True, False, False])
    ys = jax.jit(lax.select)(cs, ks, ks)
    self.assertIsInstance(ys, FooArray)
    self.assertEqual(ys.shape, (3,))

  def test_xla_reverse_bug(self):
    # Regression test for b/248295786
    # This was an XLA bug related to an incorrect optimization of reverse
    def f(x):
      y = jnp.array([2, 5])
      return lax.rev(x * y, (0,))
    x = jnp.array([1, 2])
    self.assertArraysEqual(f(x), jax.jit(f)(x))

  # TODO(frostig,mattjj): more polymorphic primitives tests


class FunctionAccuracyTest(jtu.JaxTestCase):

  @parameterized.named_parameters(
    dict(testcase_name=f"_{dtype.__name__}", dtype=dtype)
    for dtype in jtu.dtypes.supported([np.float32, np.float64, np.complex64, np.complex128]))
  def testMPMathUtils(self, dtype):
    try:
      import mpmath
    except ImportError as msg:
      self.skipTest(f'could not import mpmath: {msg}')

    prec = {np.float32: 24, np.float64: 53, np.complex64: 24, np.complex128: 53}[dtype]
    is_complex = dtype().dtype.kind == 'c'

    def func(x):
      assert isinstance(x, mpmath.ctx_mp_python.mpnumeric)
      assert x.context.prec == prec
      assert isinstance(x, x.context.mpc if is_complex else x.context.mpf)
      return x

    ufunc = jtu.vectorize_with_mpmath(func, mpmath=mpmath)

    with jtu.ignore_warning(category=RuntimeWarning, message="(overflow|invalid value|divide by zero) encountered in.*"):
      if is_complex:
        arr = jtu.complex_plane_sample(dtype=dtype, size_re=11)
      else:
        cdtype = getattr(np, ufunc.map_float_to_complex[dtype.__name__])
        arr = jtu.complex_plane_sample(dtype=cdtype, size_re=11, size_im=0)[1:2].real

    arr2 = ufunc.mptonp(ufunc.nptomp(arr))
    with jtu.ignore_warning(category=RuntimeWarning, message="(overflow|invalid value|divide by zero) encountered in.*"):
      self.assertAllClose(arr, arr2, atol=0, rtol=0)

    arr3 = ufunc(arr)
    with jtu.ignore_warning(category=RuntimeWarning, message="(overflow|invalid value|divide by zero) encountered in.*"):
      self.assertAllClose(arr, arr3, atol=0, rtol=0)

    if is_complex:
      # tests scale in normalize
      v = dtype(1.1071487177940644+1.1102230246251565e-16j)
      r = dtype(1.1071487177940644+0j)
      mnp = jtu.numpy_with_mpmath(mpmath, extra_prec=1)
      nr, nv = mnp.normalize(r, r, v)
      self.assertAllClose(nr, nv)

  _functions_on_complex_plane = [
    'arccos', 'arccosh', 'arcsin', 'arcsinh',
    'arctan', 'arctanh', 'conjugate', 'cos',
    'cosh', 'exp', 'exp2', 'expm1', 'log',
    'log10', 'log1p', 'log2', 'sin', 'sinh', 'sqrt',
    'square', 'tan', 'tanh', 'sinc', 'positive',
    'negative', 'absolute', 'sign'
  ]

  @parameterized.named_parameters(
    dict(testcase_name=f"_{name}_{dtype.__name__}", name=name, dtype=dtype)
    for name, dtype in itertools.product(
        _functions_on_complex_plane,
        jtu.dtypes.supported([np.complex64, np.complex128]),
    ))
  @jtu.skip_on_devices("tpu")
  def testSuccessOnComplexPlane(self, name, dtype):
    self._testOnComplexPlaneWorker(name, dtype, 'success')

  @parameterized.named_parameters(
    dict(testcase_name=f"_{name}_{dtype.__name__}", name=name, dtype=dtype)
    for name, dtype in itertools.product(
        _functions_on_complex_plane,
        jtu.dtypes.supported([np.complex64, np.complex128]),
    ))
  @jtu.skip_on_devices("tpu")
  def testFailureOnComplexPlane(self, name, dtype):
    self._testOnComplexPlaneWorker(name, dtype, 'failure')

  def testSincInfinities(self):
    for dtype in jtu.dtypes.supported([np.float32, np.float64]):
      x = np.array([-np.inf, np.inf], dtype=dtype)
      self.assertAllClose(jnp.sinc(x), np.zeros(2, dtype=dtype))
    for dtype in jtu.dtypes.supported([np.complex64, np.complex128]):
      x = np.array([-np.inf + 0j, np.inf + 0j, -np.inf + 1.5j, np.inf - 2j],
                   dtype=dtype)
      self.assertAllClose(jnp.sinc(x), np.zeros(4, dtype=dtype))

  def _testOnComplexPlaneWorker(self, name, dtype, kind):
    try:
      import mpmath
    except ImportError as msg:
      self.skipTest(f'could not import mpmath: {msg}')

    is_cpu = jtu.test_device_matches(["cpu"])
    # TODO: remove is_arm_cpu as previously arm cpu related failures
    # were due to numpy issues. Confirm?
    is_cuda = jtu.test_device_matches(["cuda"])

    size_re = 11
    size_im = 11
    atol = None

    if name in {"arccos", "arcsin", "arcsinh", "arccosh", "arctan", "arctanh"}:
      # TODO(pearu): eliminate this if-block when a fix to mpmath#787
      # becomes available
      extra_prec_multiplier = 20
    else:
      extra_prec_multiplier = 1

    mnp = jtu.numpy_with_mpmath(mpmath, extra_prec=1, extra_prec_multiplier=extra_prec_multiplier)
    mnp2 = jtu.numpy_with_mpmath(mpmath, extra_prec_multiplier=extra_prec_multiplier)

    ref_op = getattr(mnp, name)
    ref2_op = getattr(mnp2, name)
    jnp_op = getattr(jnp, name)

    with jtu.ignore_warning(category=RuntimeWarning, message="(overflow|invalid value|divide by zero) encountered in.*"):
      args = (jtu.complex_plane_sample(dtype=dtype, size_re=size_re, size_im=size_im),)
      result = np.asarray(jnp_op(*args))
      expected = ref_op(*args)
      expected2 = ref2_op(*args)

    normalized_expected, normalized_result = mnp2.normalize(expected2, expected, result)

    # When comparing the results with expected, we'll divide the
    # complex plane grid into smaller regions and perform the
    # closeness tests on each region separately. The reason for this
    # is that the inaccuracy or incorrectness issues with a particular
    # function exists typically in specific regions while in other
    # regions the function is accurate. So, such a division of the
    # complex plane helps to identify the problematic regions as well
    # as to fix the inaccuracy or incorrectness issues.
    #
    # Regions in complex plane:
    #
    #       (                pinfj                 )
    #              (  q2   ) (posj) (  q1   )
    #       (ninf) (  neg  ) (zero) (  pos  ) (pinf)
    #              (  q3   ) (negj) (  q4   )
    #       (                 ninfj                )
    #
    # In addition, the 1/3 middle parts of regions q1, q2, q3, q4,
    # neg, pos are tested separately as these don't contain extremely
    # small or extremely large values and functions on these regions
    # ought not to possess any incorrectness issues.

    s0, s1 = size_re, size_im
    s03, s13 = s0 // 3, s1 // 3
    s_dict = dict(
      q1=(slice(s0 + 2, -1), slice(s1 + 2, -1)),
      q2=(slice(s0 + 2, -1), slice(1, s1 + 1)),
      q3=(slice(1, s0 + 1), slice(1, s1 + 1)),
      q4=(slice(1, s0 + 1), slice(s1 + 2, -1)),
      neg=(s0 + 1, slice(1, s1 + 1)),
      pos=(s0 + 1, slice(s1 + 2, -1)),
      negj=(slice(1, s0 + 1), s1 + 1),
      posj=(slice(s0 + 2, -1), s1 + 1),
      ninf=(slice(None), 0),
      pinf=(slice(None), -1),
      ninfj=(0, slice(None)),
      pinfj=(-1, slice(None)),
      zero=(slice(s0 + 1, s0 + 2), slice(s1 + 1, s1 + 2)),
    )

    if s03 and s13:
      s_dict.update(
        mq1 = (slice(s0 + 3 + s03, s0 + 3 + 2 * s03), slice(s1 + 3 + s13, s1 + 3 + 2 * s13)),
        mq2 = (slice(s0 + 3 + s03, s0 + 3 + 2 * s03), slice(2 + s13, 2 + 2 * s13)),
        mq3 = (slice(2 + s03, 2 + 2 * s03), slice(2 + s13, 2 + 2 * s13)),
        mq4 = (slice(2 + s03, 2 + 2 * s03), slice(s1 + 3 + s13, s1 + 3 + 2 * s13)),
        mneg=(s0 + 1, slice(2 + s13, 2 + 2 * s13)),
        mpos=(s0 + 1, slice(s1 + 3 + s13, s1 + 3 + 2 * s13)),
        mnegj=(slice(2 + s03, 2 + 2 * s03), s1 + 1),
        mposj=(slice(s0 + 3 + s03, s0 + 3 + 2 * s03), s1 + 1),
      )

    # The regions are split to real and imaginary parts (of function
    # return values) to (i) workaround numpy 1.x assert_allclose bug
    # in comparing complex infinities, and (ii) expose more details
    # about failing cases:
    s_dict_parts = {}
    for k, v in s_dict.items():
      s_dict_parts[k + '.real'] = v
      s_dict_parts[k + '.imag'] = v

    # Start with an assumption that all regions are problematic for a
    # particular function:
    regions_with_inaccuracies = list(s_dict_parts)

    # Next, we'll remove non-problematic regions from the
    # regions_with_inaccuracies list by explicitly keeping problematic
    # regions:
    def regions_with_inaccuracies_keep(*to_keep):
      to_keep_parts = []
      for r in to_keep:
        if r.endswith('.real') or r.endswith('.imag'):
          to_keep_parts.append(r)
        else:
          to_keep_parts.append(r + '.real')
          to_keep_parts.append(r + '.imag')
      for item in regions_with_inaccuracies[:]:
        if item not in to_keep_parts:
          regions_with_inaccuracies.remove(item)

    if name == 'absolute':
      regions_with_inaccuracies.clear()

    elif name == 'sign':
      regions_with_inaccuracies_keep('q1', 'q2', 'q3', 'q4')

    elif name in ('log', 'log2', 'log10'):
      regions_with_inaccuracies_keep('q1.real', 'q2.real', 'q3.real', 'q4.real', 'ninf.imag', 'pinf.imag', 'ninfj.imag', 'pinfj.imag')

    elif name == 'exp':
      # TODO(b/586593072): Update once supported XLA has openxla/stablehlo#3039.
      regions_with_inaccuracies_keep('pos.imag', 'ninf', 'pinf', 'ninfj', 'pinfj', 'mpos.imag')

    elif name == 'exp2':
      # TODO: Remove 'ninfj' and 'pinfj' from the list once all supported XLA
      # versions include https://github.com/llvm/llvm-project/pull/232791,
      # which changed exp2(+-inf + I*y) for y = +-inf to the C99 values
      # (0 and inf + nanj) on CPU and GPU, while mpmath gives nan + nanj.
      if dtype == np.complex64:
        regions_with_inaccuracies_keep('q1', 'q2', 'q3', 'q4', 'pos.imag', 'negj', 'posj', 'ninf', 'pinf', 'ninfj', 'pinfj', 'mq1', 'mq2', 'mq3', 'mq4', 'mpos.imag', 'mnegj', 'mposj')
      if dtype == np.complex128:
        regions_with_inaccuracies_keep('q1', 'q2', 'q3', 'q4', 'pos.imag', 'negj', 'posj', 'ninf', 'pinf', 'ninfj', 'pinfj', 'mpos.imag')

    elif name == 'sinc':
      regions_with_inaccuracies_keep('q1', 'q2', 'q3', 'q4', 'neg', 'pos', 'negj', 'posj', 'mq1', 'mq2', 'mq3', 'mq4',
                                     'mneg.real', 'mpos.real', 'mnegj', 'mposj',
                                     'ninf', 'pinf', 'ninfj', 'pinfj')

    elif name == 'sinh':
      # TODO(b/586593072): Update once supported XLA has openxla/stablehlo#3039.
      if is_cuda:
        regions_with_inaccuracies_keep('q1.real', 'q2.real', 'q3.real', 'q4.real', 'neg', 'pos',
                                       'ninf', 'pinf', 'mq1.real', 'mq2.real', 'mq3.real', 'mq4.real', 'mneg', 'mpos',
                                       'ninfj.real', 'pinfj.real')
      if is_cpu:
        regions_with_inaccuracies_keep('q1', 'q2', 'q3', 'q4', 'neg', 'pos', 'negj.imag', 'posj.imag', 'ninf', 'pinf',
                                       'mq1.real', 'mq2.real', 'mq3.real', 'mq4.real', 'mneg', 'mpos',
                                       'ninfj.real', 'pinfj.real')
    elif name == 'cosh':
      # TODO(b/586593072): Update once supported XLA has openxla/stablehlo#3039.
      regions_with_inaccuracies_keep('neg.imag', 'pos.imag', 'ninf', 'pinf', 'mneg.imag', 'mpos.imag',
                                     'ninfj', 'pinfj')

    elif name == 'tanh':
      regions_with_inaccuracies_keep('ninf', 'pinf', 'ninfj', 'pinfj')

    elif name in {'cos', 'sin'}:
      regions_with_inaccuracies_keep('ninf.imag', 'pinf.imag')

    elif name in {'positive', 'negative', 'conjugate', 'sin', 'cos', 'sqrt', 'expm1', 'log1p', 'tan',
                  'arcsinh', 'arcsin', 'arccosh', 'arccos', 'arctan', 'arctanh', 'square'}:
      regions_with_inaccuracies.clear()

    else:
      assert 0  # unreachable

    # Finally, perform the closeness tests per region:
    unexpected_success_regions = []
    for region_name, region_slice in s_dict_parts.items():
      region = args[0][region_slice]
      if region_name.endswith('.real'):
        _result_slice, _expected_slice = result[region_slice].real, expected[region_slice].real
        normalized_result_slice, normalized_expected_slice = normalized_result[region_slice].real, normalized_expected[region_slice].real
      elif region_name.endswith('.imag'):
        _result_slice, _expected_slice = result[region_slice].imag, expected[region_slice].imag
        normalized_result_slice, normalized_expected_slice = normalized_result[region_slice].imag, normalized_expected[region_slice].imag
      else:
        _result_slice, _expected_slice = result[region_slice], expected[region_slice]
        normalized_result_slice, normalized_expected_slice = normalized_result[region_slice], normalized_expected[region_slice]

      inexact_indices = np.where(normalized_result_slice != normalized_expected_slice)

      if inexact_indices[0].size == 0:
        inexact_samples = ''
      else:
        inexact_samples = []
        for ind in zip(*inexact_indices):
          x = region[ind]
          y1, y2 = result[region_slice][ind],  expected[region_slice][ind]
          ny1, ny2 = normalized_result[region_slice][ind],  normalized_expected[region_slice][ind]
          if str(y1) == str(y2):  # skip equal nan-s
            continue
          max_abs_diff = abs(ny1 - ny2).max() if np.isfinite(y1) and np.isfinite(y1) else np.inf
          inexact_samples.append((max_abs_diff, f'jax.numpy.{name}({x}) -> {y1} [{ny1}], expected {y2} [{ny2}]'))
        inexact_samples = "\n".join([msg for _, msg in sorted(inexact_samples)])

      if kind == 'success' and region_name not in regions_with_inaccuracies:
        with jtu.ignore_warning(category=RuntimeWarning, message="overflow encountered in.*"):
          self.assertAllClose(
            normalized_result_slice, normalized_expected_slice, atol=atol,
            err_msg=f"{name} in {region_name}, {is_cpu=} {is_cuda=},\n{inexact_samples}")

      if kind == 'failure' and region_name in regions_with_inaccuracies:
        try:
          with self.assertRaises(AssertionError, msg=f"{name} in {region_name}, {is_cpu=} {is_cuda=}"):
            with jtu.ignore_warning(category=RuntimeWarning, message="overflow encountered in.*"):
              self.assertAllClose(normalized_result_slice, normalized_expected_slice)
        except AssertionError as msg:
          if str(msg).startswith('AssertionError not raised'):
            unexpected_success_regions.append(region_name)
          else:
            raise  # something else is wrong..

    def eliminate_parts(seq):
      # replace n.real and n.imag items in seq with n.
      result = []
      for part_name in seq:
        name = part_name.split('.')[0]
        if name in result:
          continue
        if name + '.real' in seq and name + '.imag' in seq:
          result.append(name)
        else:
          result.append(part_name)
      return result

    regions_with_inaccuracies = eliminate_parts(regions_with_inaccuracies)
    unexpected_success_regions = eliminate_parts(unexpected_success_regions)

    if kind == 'success' and regions_with_inaccuracies:
      reason = "xfail: problematic regions: " + ", ".join(regions_with_inaccuracies)
      raise unittest.SkipTest(reason)

    if kind == 'failure':
      if not regions_with_inaccuracies:
        raise unittest.SkipTest("no problematic regions")
      elif unexpected_success_regions:
        # This skip ought to be effective only when fixing functions
        # on problematic regions in XLA that should follow up a JAX PR
        # that enables testing the functions on these regions for
        # success.
        raise unittest.SkipTest(
          f"detected success in regions {', '.join(unexpected_success_regions)}, please update regions_with_inaccuracies!"
        )


class CompositeTest(jtu.JaxTestCase):

  def test_composite(self):
    def my_square_impl(x):
      return x ** 2
    my_square = lax.composite(my_square_impl, name="my.square")

    x = jnp.array(2.0, dtype=jnp.float32)
    output = my_square(x)
    self.assertEqual(output, jnp.array(4.0, dtype=jnp.float32))

    mlir_module = jax.jit(my_square).lower(x).as_text()
    self.assertIn(
        'stablehlo.composite "my.square" %arg0 {decomposition = @my.square} : '
        '(tensor<f32>) -> tensor<f32>', mlir_module)
    self.assertIn('@my.square(%arg0: tensor<f32>) -> tensor<f32> {', mlir_module)
    self.assertIn('stablehlo.multiply %arg0, %arg0 : tensor<f32>', mlir_module)

  def test_composite_decorator(self):
    @partial(lax.composite, name="my.square")
    def my_square(x):
      return x ** 2

    x = jnp.array(2.0, dtype=jnp.float32)
    output = my_square(x)
    self.assertEqual(output, jnp.array(4.0, dtype=jnp.float32))

    mlir_module = jax.jit(my_square).lower(x).as_text()
    self.assertIn(
        'stablehlo.composite "my.square" %arg0 {decomposition = @my.square} : '
        '(tensor<f32>) -> tensor<f32>', mlir_module)
    self.assertIn('@my.square(%arg0: tensor<f32>) -> tensor<f32> {', mlir_module)
    self.assertIn('stablehlo.multiply %arg0, %arg0 : tensor<f32>', mlir_module)

  def test_composite_with_jit_function(self):
    def my_square_impl(x):
      return x ** 2
    my_square = jax.jit(lax.composite(my_square_impl, name="my.square"))

    x = jnp.array(2.0, dtype=jnp.float32)
    output = my_square(x)
    self.assertEqual(output, jnp.array(4.0, dtype=jnp.float32))

    mlir_module = my_square.lower(x).as_text()
    self.assertIn(
        'stablehlo.composite "my.square" %arg0 {decomposition = @my.square} : '
        '(tensor<f32>) -> tensor<f32>', mlir_module)
    self.assertIn('@my.square(%arg0: tensor<f32>) -> tensor<f32> {', mlir_module)
    self.assertIn('stablehlo.multiply %arg0, %arg0 : tensor<f32>', mlir_module)

  def test_composite_with_attributes(self):
    # The static_argnames is required here since k is a constant that should
    # come out of a larger context, but we unit test one op (composite) here.
    @jax.jit(static_argnames=['k'])
    @partial(lax.composite, name="my.top_k")
    def my_top_k(x, *, k):
      return lax.top_k(x, k)

    x = jnp.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=jnp.float32)
    output, indices = my_top_k(x, k=3)
    self.assertArraysEqual(output, jnp.array([5.0, 4.0, 3.0], dtype=jnp.float32))
    self.assertArraysEqual(indices, jnp.array([4, 3, 2], dtype=jnp.int32))

    mlir_module = my_top_k.lower(x, k=3).as_text()
    self.assertIn(
        'stablehlo.composite "my.top_k" %arg0 '
        '{composite_attributes = {k = 3 : i64}, decomposition = @my.top_k} : '
        '(tensor<5xf32>) -> (tensor<3xf32>, tensor<3xi32>)', mlir_module)
    self.assertIn('@my.top_k(%arg0: tensor<5xf32>) -> (tensor<3xf32>, tensor<3xi32>) {', mlir_module)
    self.assertIn('chlo.top_k(%arg0, k = 3) : tensor<5xf32> -> (tensor<3xf32>, tensor<3xi32>)', mlir_module)

  def test_composite_with_attributes_unstable(self):
    # The static_argnames is required here since k is a constant that should
    # come out of a larger context, but we unit test one op (composite) here.
    @jax.jit(static_argnames=['k', 'is_stable'])
    @partial(lax.composite, name="my.top_k")
    def my_top_k(x, *, k, is_stable):
      return lax.top_k(x, k, is_stable=is_stable)

    x = jnp.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=jnp.float32)
    output, indices = my_top_k(x, k=3, is_stable=False)
    self.assertArraysEqual(output, jnp.array([5.0, 4.0, 3.0], dtype=jnp.float32))
    self.assertArraysEqual(indices, jnp.array([4, 3, 2], dtype=jnp.int32))

    mlir_module = my_top_k.lower(x, k=3, is_stable=False).as_text()
    self.assertIn(
        'stablehlo.composite "my.top_k" %arg0 '
        '{composite_attributes = {is_stable = false, k = 3 : i64}, decomposition = @my.top_k} : '
        '(tensor<5xf32>) -> (tensor<3xf32>, tensor<3xi32>)', mlir_module)
    self.assertIn('@my.top_k(%arg0: tensor<5xf32>) -> (tensor<3xf32>, tensor<3xi32>) {', mlir_module)
    self.assertIn('chlo.top_k(%arg0, k = 3, is_stable = false) : tensor<5xf32> -> (tensor<3xf32>, tensor<3xi32>)', mlir_module)

  def test_composite_attribute_dtypes(self):
    @jax.jit
    def my_tangent_composite_with_attributes(x):
      def decomposition(x, **_):
        return lax.sin(x) / lax.cos(x)
      return lax.composite(decomposition, "my.tangent")(
          x,
          dtype=np.dtype(np.float32),
          int=1,
          omit=None,
          str="bar",
          tensor=np.zeros((1, 2), dtype=np.float32),
          tensor_r1=np.zeros((2,), dtype=np.float32),
      )

    pi = jnp.pi
    x = jnp.array([0.0, pi / 4, 3 * pi / 4, pi], dtype=jnp.float32)
    output = my_tangent_composite_with_attributes(x)
    self.assertArraysAllClose(
        output, jnp.array([0.0, 1.0, -1.0, 0.0], dtype=jnp.float32)
    )

    mlir_module = my_tangent_composite_with_attributes.lower(x).as_text()
    self.assertIn(
        'stablehlo.composite "my.tangent" %arg0 {composite_attributes = {'
        'dtype = f32, int = 1 : i64, str = "bar", '
        'tensor = dense<0.000000e+00> : tensor<1x2xf32>, '
        'tensor_r1 = dense<0.000000e+00> : tensor<2xf32>}, '
        'decomposition = @my.tangent} : (tensor<4xf32>) -> tensor<4xf32>',
        mlir_module)
    self.assertIn("func.func private @my.tangent", mlir_module)

  def test_composite_unsupported_attribute_dtypes(self):

    def my_tangent_composite_with_attributes(x):
      def decomposition(x, **_):
        return lax.sin(x) / lax.cos(x)
      return lax.composite(decomposition, "my.tangent")(
          x, tensor=jnp.zeros((1, 2), dtype=jnp.float32)
      )

    pi = jnp.pi
    x = jnp.array([0.0, pi / 4, 3 * pi / 4, pi], dtype=jnp.float32)

    with self.assertRaisesRegex(
        UnexpectedTracerError,
        "Note: If you are passing jax arrays as attributes, use numpy arrays "
        "instead."
    ):
      jax.jit(my_tangent_composite_with_attributes).lower(x).as_text()

  def test_composite_with_non_default_version(self):
    @partial(lax.composite, name="my.square", version=1)
    def my_square_with_version(x):
      return x ** 2

    x = jnp.array(2.0, dtype=jnp.float32)
    out = my_square_with_version(x)
    self.assertEqual(out, 4.0)

    mlir_module = jax.jit(my_square_with_version).lower(x).as_text()
    self.assertIn(
        'stablehlo.composite "my.square" %arg0 {decomposition = @my.square, '
        'version = 1 : i32} : (tensor<f32>) -> tensor<f32>', mlir_module)

  def test_composite_with_no_args(self):
    @partial(lax.composite, name="my.one")
    def one():
      return jnp.array(1.0, dtype=jnp.float32)

    out = one()
    self.assertEqual(out, jnp.array(1.0, dtype=jnp.float32))

    mlir_module = jax.jit(one).lower().as_text()
    self.assertIn('stablehlo.composite "my.one"', mlir_module)
    self.assertIn('{decomposition = @my.one} : () -> tensor<f32>', mlir_module)
    self.assertIn('@my.one() -> tensor<f32>', mlir_module)
    self.assertIn('stablehlo.constant dense<1.000000e+00> : tensor<f32>', mlir_module)

  def test_composite_with_variadic_input_output(self):
    @partial(lax.composite, name="my.ident")
    def ident(*args):
      return args

    x = jnp.array(1.0, dtype=jnp.float32)
    y = jnp.array(2.0, dtype=jnp.float32)
    z = jnp.array(3.0, dtype=jnp.float32)
    a, b, c = ident(x, y, z)
    self.assertEqual(a, x)
    self.assertEqual(b, y)
    self.assertEqual(c, z)

    mlir_module = jax.jit(ident).lower(x, y, z).as_text()
    self.assertIn(
        'stablehlo.composite "my.ident" %arg0, %arg1, %arg2 '
        '{decomposition = @my.ident} : (tensor<f32>, tensor<f32>, tensor<f32>) '
        '-> (tensor<f32>, tensor<f32>, tensor<f32>)', mlir_module)
    self.assertIn(
        '@my.ident(%arg0: tensor<f32>, %arg1: tensor<f32>, %arg2: tensor<f32>) '
        '-> (tensor<f32>, tensor<f32>, tensor<f32>)', mlir_module)
    self.assertIn('return %arg0, %arg1, %arg2 : tensor<f32>, tensor<f32>, tensor<f32>', mlir_module)

  def test_composite_with_symbolic_shapes(self):
    # Executing this export requires StableHLO shape refinement support for
    # composite decompositions with dynamic shapes (see #40486).
    @partial(lax.composite, name="my.square")
    def my_square(x):
      return x * x

    exp = export.export(jax.jit(my_square))(
        jax.ShapeDtypeStruct(export.symbolic_shape("b"), jnp.float32))
    mlir_module = str(exp.mlir_module())
    # The decomposition takes the dimension variable as its first argument, so
    # the composite must pass it too.
    self.assertRegex(
        mlir_module,
        r'stablehlo.composite "my.square" %arg0, %arg1 '
        r'\{decomposition = @my.square\} : '
        r'\(tensor<i..>, tensor<\?xf32>\) -> tensor<\?xf32>')
    self.assertRegex(
        mlir_module,
        r'@my.square\(%arg0: tensor<i..>.*jax.global_constant = "b".*, '
        r'%arg1: tensor<\?xf32>.*\) -> tensor<\?xf32>')

  def test_composite_with_symbolic_shapes_execution(self):
    @partial(lax.composite, name="my.square")
    def my_square(x):
      return x * x

    # This decomposition accepts the enclosing export's dimension variables,
    # but returns a scalar value so that it does not require shape refinement
    # to execute
    def f(x):
      return my_square(x.sum())

    exp = export.export(jax.jit(f))(
        jax.ShapeDtypeStruct(export.symbolic_shape("b"), jnp.float32))
    for b in (3, 5):
      x = jnp.arange(b, dtype=jnp.float32)
      self.assertArraysEqual(exp.call(x), x.sum() ** 2)

  def test_composite_with_multiple_platforms(self):
    @partial(lax.composite, name="my.square")
    def my_square(x):
      return x * x

    x = jnp.arange(4, dtype=jnp.float32)
    exp = export.export(jax.jit(my_square), platforms=("cpu", "tpu"))(x)
    mlir_module = str(exp.mlir_module())
    # Multi-platform lowering adds a platform index argument to every function,
    # including the decomposition, so the composite must pass it too.
    self.assertRegex(
        mlir_module,
        r'stablehlo.composite "my.square" %arg0, %arg1 '
        r'\{decomposition = @my.square\} : '
        r'\(tensor<i..>, tensor<4xf32>\) -> tensor<4xf32>')
    self.assertRegex(
        mlir_module,
        r'@my.square\(%arg0: tensor<i..>.*jax.global_constant = "_platform_index".*, '
        r'%arg1: tensor<4xf32>.*\) -> tensor<4xf32>')
    x_cpu = jax.device_put(x, jax.devices("cpu")[0])
    self.assertArraysEqual(exp.call(x_cpu), x * x)

  def test_composite_jvp(self):
    @partial(lax.composite, name="my.square")
    def my_square(x):
      return x ** 2

    with self.assertRaisesRegex(
        ValueError,
        "JVP rule for composite not implemented. You can use `jax.custom_jvp` "
        "to add support. See "
        "https://docs.jax.dev/en/latest/_autosummary/jax.custom_jvp.html"
    ):
      jvp(my_square, (1.0,), (2.0,))

  def test_composite_grad(self):
    @partial(lax.composite, name="my.square")
    def my_square(x):
      return x ** 2

    with self.assertRaisesRegex(
        ValueError,
        "JVP rule for composite not implemented. You can use `jax.custom_jvp` "
        "to add support. See "
        "https://docs.jax.dev/en/latest/_autosummary/jax.custom_jvp.html"
    ):
      grad(my_square)(1.0)

  def test_composite_with_array_consts(self):
    self.enter_context(config.embedded_constants_max_bytes(4))
    @partial(lax.composite, name="my.consts")
    def my_consts(x, /, *, scale):
      return jnp.round(x / scale)

    scale = np.array([0.5, 0.4, 0.3], dtype=np.float32)
    x = jnp.array([1.0, 2.0, 3.0], dtype=jnp.float32)
    self.assertAllClose(my_consts(x, scale=scale), jnp.round(x / scale))

    mlir_module = jax.jit(partial(my_consts, scale=scale)).lower(x).as_text()
    self.assertIn(
        "@main(%arg0: tensor<3xf32> {jax.const = true}, %arg1: tensor<3xf32>)", mlir_module
    )
    self.assertIn(
        "@my.consts(%arg0: tensor<3xf32>, %arg1: tensor<3xf32>) -> tensor<3xf32>", mlir_module
    )

  def test_composite_with_tracer_consts(self):
    def fun(x, scale):
      @partial(lax.composite, name="my.consts")
      def my_consts(y):
        return jnp.round(y / scale)
      return my_consts(x)

    scale = jnp.array([0.5, 0.4, 0.3], dtype=jnp.float32)
    x = jnp.array([1.0, 2.0, 3.0], dtype=jnp.float32)
    self.assertAllClose(fun(x, scale), jnp.round(x / scale))
    self.assertAllClose(
        jax.jit(partial(fun, scale=scale))(x), jnp.round(x / scale))
    with self.assertRaisesRegex(
        UnexpectedTracerError,
        "Found a JAX Tracer as a constant in the decomposition for the "
        "composite op 'my.consts'."):
      jax.jit(fun)(x, scale)

  def test_composite_custom_vjp(self):
    with config.custom_vjp3(True):
      @jax.custom_vjp
      def f(x):
        return 2.0 * x

      f.defvjp(lambda x: (2.0 * x, ()), lambda res, g: (2.0 * g,))

      @partial(lax.composite, name="my.custom_vjp")
      def comp(x):
        return f(x)

      x = jnp.array(3.0)
      self.assertEqual(comp(x), 6.0)
      self.assertEqual(jax.jit(comp)(x), 6.0)


class RaggedTest(jtu.JaxTestCase):

  def check_wsc_in_lowered(self, text):
    self.assertIn('sdy.sharding_constraint', text)

  def _test_ragged_dot(self, m, k, n, num_groups, dtype):
    """Tests ragged_dot.

    The ragged_dot is tested against numpy reference implementation, and by
    running JAX compilation.

    Raises:
      SkipTest: in the case dtype is not supported.
    """
    if (dtype == np.float16):
      raise SkipTest(f"unsupported dtype for ragged_dot: {dtype}")
    lhs_shape = (m, k)
    rhs_shape = (num_groups, k, n)

    def group_sizes(m, num_groups):
      ends_no_final = jnp.sort(self.rng().choice(m, size=num_groups - 1))
      ends = jnp.concatenate(
          [ends_no_final, jnp.array([m], dtype=ends_no_final.dtype)])
      starts = jnp.concatenate(
          [jnp.zeros(1, dtype=ends_no_final.dtype), ends_no_final])
      return ends - starts

    rng = jtu.rand_small(self.rng())
    args_maker = lambda: [
        rng(lhs_shape, dtype),
        rng(rhs_shape, dtype),
        group_sizes(m, num_groups),
    ]
    self._CompileAndCheck(lax.ragged_dot, args_maker)
    self._CheckAgainstNumpy(
        lax_reference.ragged_dot, lax.ragged_dot, args_maker)

  @jtu.sample_product(
      [
          {"m": 64, "k": 4, "n": 3, "num_groups": 1},
          {"m": 64, "k": 9, "n": 8, "num_groups": 2},
      ],
      dtype=jtu.dtypes.all_floating,
  )
  def test_ragged_dot(self, m, k, n, num_groups, dtype):
    return self._test_ragged_dot(m, k, n, num_groups, dtype)

  @parameterized.parameters([True, False])
  def test_ragged_dot_use_ragged_dot_instruction(self, use_instruction):
    with config.jax_ragged_dot_use_ragged_dot_instruction(use_instruction):
      self._test_ragged_dot(16, 4, 3, 2, jnp.float32)
      if jtu.test_device_matches(["tpu"]) and use_instruction:
        self.assertIn(
            "chlo.ragged_dot",
            jax.jit(lax.ragged_dot)
            .lower(
                core.ShapedArray((16, 4), dtype=jnp.float32),
                core.ShapedArray((2, 4, 3), dtype=jnp.float32),
                core.ShapedArray((2,), dtype=jnp.int32),
            )
            .as_text(dialect="stablehlo"),
        )

  def test_ragged_dot_general_preserves_named_scope(self):
    if not jtu.test_device_matches(["tpu"]):
      raise unittest.SkipTest("Test only runs on TPU")



    m, k, n = (8, 8, 8)
    num_groups = 2
    group_size = m // num_groups

    lhs = jnp.ones((m, k), dtype=jnp.float32)
    rhs = jnp.ones((num_groups, k, n), dtype=jnp.float32)
    group_sizes = jnp.full((num_groups,), group_size, dtype=jnp.int32)

    def run_bench():
      with jax.named_scope("ragged_dot_test_outer"):
        with jax.named_scope("ragged_dot_test_inner"):
          return jax.lax.ragged_dot(lhs, rhs, group_sizes)

    lowered = jax.jit(run_bench).trace().lower()
    compiled_text = lowered.compile().as_text()
    self.assertIsNotNone(compiled_text, "Compiled text should not be None")
    self.assertIn("ragged_dot_test_outer", compiled_text)
    self.assertIn("ragged_dot_test_inner", compiled_text)

  @parameterized.parameters(
      {"m": 5, "k": 4, "n": 3, "num_groups": 1},
      {"m": 5, "k": 4, "n": 3, "num_groups": 2},
      {"m": 9, "k": 4, "n": 3, "num_groups": 1},
      {"m": 10, "k": 9, "n": 8, "num_groups": 2},
  )
  def test_ragged_dot_small_m(self, m, k, n, num_groups):
    lhs_shape = (m, k)
    rhs_shape = (num_groups, k, n)
    group_sizes_shape = (num_groups,)

    args_maker = lambda: [
        jnp.ones(lhs_shape, dtype=jnp.float32),
        jnp.ones(rhs_shape, dtype=jnp.float32),
        jnp.ones(group_sizes_shape, dtype=jnp.int32),
    ]
    self._CompileAndCheck(lax.ragged_dot, args_maker)

  @parameterized.parameters(
      {
          "lhs_shape": lhs_shape,
          "rhs_shape": rhs_shape,
          "group_sizes_shape": group_sizes_shape,
          "ragged_dot_dimension_numbers": ragged_dot_dimension_numbers,
          "err_msg": err_msg,
      }
      for lhs_shape, rhs_shape, group_sizes_shape, ragged_dot_dimension_numbers, err_msg in [
          (
              [11, 5],
              [3, 5, 7],
              [3],
              lax.RaggedDotDimensionNumbers(
                  dot_dimension_numbers=(([1], [1]), ([], [])),
                  lhs_ragged_dimensions=[0, 1],
                  rhs_group_dimensions=[0],
              ),
              "ragged_dot_general expects exactly one lhs ragged dimension",
          ),
          (
              [11, 5],
              [3, 5, 7],
              [3],
              lax.RaggedDotDimensionNumbers(
                  dot_dimension_numbers=(([1], [1]), ([], [])),
                  lhs_ragged_dimensions=[2],
                  rhs_group_dimensions=[0],
              ),
              (
                  "ragged_dot_general requires lhs ragged dimension numbers to "
                  "be nonnegative and less than the number of axes of the lhs"
              ),
          ),
          (
              [11, 5],
              [3, 5, 7],
              [2, 3],
              lax.RaggedDotDimensionNumbers(
                  dot_dimension_numbers=(([1], [1]), ([], [])),
                  lhs_ragged_dimensions=[0],
                  rhs_group_dimensions=[0],
              ),
              r"expected group_sizes to have shape \(3,\), got \(2, 3\)",
          ),
          (
              [19, 17, 11, 5],
              [3, 19, 5, 7],
              [19, 11, 3],
              lax.RaggedDotDimensionNumbers(
                  dot_dimension_numbers=(([3], [2]), ([0], [1])),
                  lhs_ragged_dimensions=[2],
                  rhs_group_dimensions=[0],
              ),
              (
                  r"expected group_sizes to have shape \(19, 17, 3\), "
                  r"got \(19, 11, 3\)"
              ),
          ),
          (
              [19, 11, 17, 5],
              [19, 17, 5, 7],
              [19, 11, 3],
              lax.RaggedDotDimensionNumbers(
                  dot_dimension_numbers=(([2, 3], [1, 2]), ([0], [0])),
                  lhs_ragged_dimensions=[3],
                  rhs_group_dimensions=[],
              ),
              (
                  r"expected group_sizes to have shape \(19, 17, 3\), "
                  r"got \(19, 11, 3\)"
              ),
          ),
          (
              [17, 19, 11, 5],
              [17, 19, 5, 7],
              [19, 3],
              lax.RaggedDotDimensionNumbers(
                  dot_dimension_numbers=(([3], [2]), ([0, 1], [0, 1])),
                  lhs_ragged_dimensions=[1],
                  rhs_group_dimensions=[],
              ),
              (
                  r"expected group_sizes to have shape \(17, 3\), "
                  r"got \(19, 3\)"
              ),
          ),
          (
              [19, 11, 5],
              [19, 5, 7],
              [19, 3],
              lax.RaggedDotDimensionNumbers(
                  dot_dimension_numbers=(([2], [1]), ([0], [0])),
                  lhs_ragged_dimensions=[1],
                  rhs_group_dimensions=[0],
              ),
              (
                  "ragged_dot_general requires rhs group dimension numbers to "
                  "be distinct from contracting and batch dimensions"
              ),
          ),
          (
              [11, 3],
              [3, 3, 7],
              [3],
              lax.RaggedDotDimensionNumbers(
                  dot_dimension_numbers=(([1], [1]), ([], [])),
                  lhs_ragged_dimensions=[0],
                  rhs_group_dimensions=[1],
              ),
              (
                  "ragged_dot_general requires rhs group dimension numbers to "
                  "be distinct from contracting and batch dimensions"
              ),
          ),
          (
              [11, 5],
              [3, 5, 7],
              [2],
              lax.RaggedDotDimensionNumbers(
                  dot_dimension_numbers=(([1], [1]), ([], [])),
                  lhs_ragged_dimensions=[0],
                  rhs_group_dimensions=[0],
              ),
              "expected rhs group dimension size to be 2, got 3",
          ),
          (
              [2, 11, 5],
              [3, 2, 5, 7],
              [3],
              lax.RaggedDotDimensionNumbers(
                  dot_dimension_numbers=(([2], [2]), ([0], [1])),
                  lhs_ragged_dimensions=[0],
                  rhs_group_dimensions=[0],
              ),
              (
                  "ragged_dot_general requires zero group dimensions in "
                  "the rhs when lhs ragged dimension is contracting or batch"
              ),
          ),
          (
              [11, 5],
              [3, 5, 7],
              [3],
              lax.RaggedDotDimensionNumbers(
                  dot_dimension_numbers=(([1], [1]), ([], [])),
                  lhs_ragged_dimensions=[1],
                  rhs_group_dimensions=[0],
              ),
              (
                  "ragged_dot_general requires zero group dimensions in "
                  "the rhs when lhs ragged dimension is contracting or batch"
              ),
          ),
          (
              [11, 5],
              [5, 7],
              [3],
              lax.RaggedDotDimensionNumbers(
                  dot_dimension_numbers=(([1], [0]), ([], [])),
                  lhs_ragged_dimensions=[0],
                  rhs_group_dimensions=[],
              ),
              (
                  "ragged_dot_general requires exactly one rhs group dimension "
                  "when lhs ragged dimension is noncontracting"
              ),
          ),
      ]
  )
  def test_ragged_dot_general_shape_inference_failure(
      self, lhs_shape, rhs_shape, group_sizes_shape,
      ragged_dot_dimension_numbers, err_msg):
    lhs = jnp.ones(lhs_shape, dtype=jnp.float32)
    rhs = jnp.ones(rhs_shape, dtype=jnp.float32)
    group_sizes = jnp.ones(group_sizes_shape, dtype=jnp.int32)
    with self.assertRaisesRegex(TypeError, err_msg):
      lax.ragged_dot_general(lhs, rhs, group_sizes,
                             ragged_dot_dimension_numbers)

  @parameterized.parameters(
      {
          "lhs_shape": lhs_shape,
          "rhs_shape": rhs_shape,
          "group_sizes_shape": group_sizes_shape,
          "ragged_dnums": ragged_dnums,
          "out_shape": out_shape,
      }
      for lhs_shape, rhs_shape, group_sizes_shape, ragged_dnums, out_shape in [
          ( # Ragged non-contracting.
              [11, 5],
              [3, 5, 7],
              [3],
              lax.RaggedDotDimensionNumbers(
                  dot_dimension_numbers=(([1], [1]), ([], [])),
                  lhs_ragged_dimensions=[0],
                  rhs_group_dimensions=[0],
              ),
              (11, 7),
          ),
          ( # Ragged contracting.
              [11, 5],
              [5, 7],
              [3],
              lax.RaggedDotDimensionNumbers(
                  dot_dimension_numbers=(([1], [0]), ([], [])),
                  lhs_ragged_dimensions=[1],
                  rhs_group_dimensions=[],
              ),
              (3, 11, 7),
          ),
          (  # Ragged contracting with batch dimensions.
              [2, 11, 5],
              [2, 5, 7],
              [2, 3],
              lax.RaggedDotDimensionNumbers(
                  dot_dimension_numbers=(([2], [1]), ([0], [0]),
                  ),
                  lhs_ragged_dimensions=[2],
                  rhs_group_dimensions=[],
              ),
              (3, 2, 11, 7),
          ),
      ]
  )
  def test_ragged_dot_general_shape_inference_success(
      self, lhs_shape, rhs_shape, group_sizes_shape, ragged_dnums, out_shape):
    lhs = jnp.ones(lhs_shape, dtype=jnp.float32)
    rhs = jnp.ones(rhs_shape, dtype=jnp.float32)
    group_sizes = jnp.ones(group_sizes_shape, dtype=jnp.int32)
    if jtu.test_device_matches(["tpu"]):
      actual_shape = lax_internal._ragged_dot_general_shape_rule(
          lhs, rhs, group_sizes, ragged_dot_dimension_numbers=ragged_dnums,
          precision=jax.lax.Precision.DEFAULT,
          preferred_element_type=jnp.float32,
          group_offset=None, out_sharding=None,
      )
    else:
      actual_shape = lax.ragged_dot_general(
          lhs, rhs, group_sizes, ragged_dnums
      ).shape
    self.assertEqual(actual_shape, out_shape)

  @parameterized.product(
      batch_size=[3, 5],
      m=[128, 256],
      k=[128, 256],
      n=[128, 256],
      num_groups=[2, 4],
  )
  def test_ragged_dot_general_vmap(
      self, batch_size: int, m: int, k: int, n: int, num_groups: int
  ):
    if (jtu.test_device_matches(["tpu"])):
      raise SkipTest("batched ragged_dot not yet supported on TPU")

    lhs_shape = (batch_size, m, k)
    rhs_shape = (batch_size, num_groups, k, n)
    dtype = jnp.float32

    def make_group_sizes(m, num_groups):
      ends_no_final = jnp.sort(self.rng().choice(m, size=num_groups - 1))
      ends = jnp.concatenate(
          [ends_no_final, jnp.array([m], dtype=ends_no_final.dtype)])
      starts = jnp.concatenate(
          [jnp.zeros(1, dtype=ends_no_final.dtype), ends_no_final])
      return ends - starts

    rng = jtu.rand_small(self.rng())
    args_maker = lambda: [
        rng(lhs_shape, dtype),
        rng(rhs_shape, dtype),
        jnp.array([make_group_sizes(m, num_groups) for _ in range(batch_size)]),
    ]
    lhs, rhs, group_sizes = args_maker()

    out_dtype = jnp.float32
    precision = jax.lax.Precision.HIGHEST
    ragged_dot = partial(
        jax.lax.ragged_dot,
        preferred_element_type=out_dtype,
        precision=precision,
    )
    tol = 1e-5

    batch_res = jax.vmap(ragged_dot)(lhs, rhs, group_sizes)
    for i in range(batch_size):
      # The ragged_dot does not zero out the output in the case sum(group_sizes)
      # < m, hence we need to compare only the valid part of the output.
      upper_bound = group_sizes[i].sum(axis=0)
      ref_res = ragged_dot(lhs[i], rhs[i], group_sizes[i])[0:upper_bound, :]
      self.assertArraysAllClose(
          batch_res[i, 0:upper_bound, :], ref_res, rtol=tol, atol=tol
      )

  @jtu.with_explicit_mesh((1,), ("x",))
  def test_ragged_dot_out_sharding(self, mesh):
    args = [jnp.ones((16, 4)), jnp.ones((2, 4, 3)), jnp.array([8, 8])]

    def f(lhs, rhs, gs):
      out = lax.ragged_dot(lhs, rhs, gs, out_sharding=jax.P("x", None))
      self.assertEqual(jax.typeof(out).sharding.spec, jax.P("x", None))
      return out

    # Eager mode
    out = f(*args)
    self.assertEqual(out.sharding, jax.NamedSharding(mesh, jax.P("x", None)))

    # JIT mode
    f_jit = jax.jit(f)
    out = f_jit(*args)
    self.assertEqual(out.sharding, jax.NamedSharding(mesh, jax.P("x", None)))

    # HLO lowering
    self.check_wsc_in_lowered(f_jit.lower(*args).as_text())

  @jtu.with_explicit_mesh((1,), ("x",))
  def test_ragged_dot_general_out_sharding(self, mesh):
    args = [jnp.ones((16, 4)), jnp.ones((2, 4, 3)), jnp.array([8, 8])]
    dnums = lax.RaggedDotDimensionNumbers((([1], [1]), ([], [])), [0], [0])

    def f(lhs, rhs, gs):
      out = lax.ragged_dot_general(lhs, rhs, gs, dnums,
                                   out_sharding=jax.P("x", None))
      self.assertEqual(jax.typeof(out).sharding.spec, jax.P("x", None))
      return out

    # Eager mode
    out = f(*args)
    self.assertEqual(out.sharding, jax.NamedSharding(mesh, jax.P("x", None)))

    # JIT mode
    f_jit = jax.jit(f)
    out = f_jit(*args)
    self.assertEqual(out.sharding, jax.NamedSharding(mesh, jax.P("x", None)))

    # HLO lowering
    self.check_wsc_in_lowered(f_jit.lower(*args).as_text())

class LaxUtilsTest(jtu.JaxTestCase):

  def test_int_dtype_for_dim(self):
    self.assertEqual(lax_utils.int_dtype_for_dim(10, signed=True), np.int32)
    self.assertEqual(lax_utils.int_dtype_for_dim(10, signed=False), np.uint32)
    self.assertEqual(
        lax_utils.int_dtype_for_dim(np.iinfo(np.int32).max, signed=True),
        np.int32,
    )
    self.assertEqual(
        lax_utils.int_dtype_for_dim(np.iinfo(np.int32).max + 1, signed=True),
        np.int64,
    )
    self.assertEqual(
        lax_utils.int_dtype_for_dim(np.iinfo(np.uint32).max, signed=False),
        np.uint32,
    )
    self.assertEqual(
        lax_utils.int_dtype_for_dim(np.iinfo(np.uint32).max + 1, signed=False),
        np.uint64,
    )

  def test_int_dtype_for_shape(self):
    self.assertEqual(
        lax_utils.int_dtype_for_shape([10, 20], signed=True), np.int32
    )
    self.assertEqual(
        lax_utils.int_dtype_for_shape([10, 20], signed=False), np.uint32
    )
    self.assertEqual(
        lax_utils.int_dtype_for_shape(
            [10, np.iinfo(np.int32).max], signed=True
        ),
        np.int32,
    )
    self.assertEqual(
        lax_utils.int_dtype_for_shape(
            [np.iinfo(np.int32).max + 1, 20], signed=True
        ),
        np.int64,
    )
    self.assertEqual(
        lax_utils.int_dtype_for_shape(
            [10, np.iinfo(np.uint32).max], signed=False
        ),
        np.uint32,
    )
    self.assertEqual(
        lax_utils.int_dtype_for_shape(
            [np.iinfo(np.uint32).max + 1, 20], signed=False
        ),
        np.uint64,
    )


# Contract lhs dimension 1 with rhs dimension 0.
_DNUMS = (((1,), (0,)), ((), ()))
_F8 = jnp.float8_e4m3fn
_E8M0 = jnp.float8_e8m0fnu


def _sds(shape, dtype, **kwargs):
  return jax.ShapeDtypeStruct(shape, dtype, **kwargs)


def _dot_general_ext(make_kwargs, **params):
  """`dot_general_ext` of `lhs`, `rhs` and extra arrays passed as arguments.

  `make_kwargs` maps the extra arrays to the block scaling and sparsity
  arguments, so that they are traced like `lhs` and `rhs`.
  """
  return lambda lhs, rhs, *arrays: jax.lax.dot_general_ext(
      lhs, rhs, _DNUMS, **params, **make_kwargs(*arrays)
  )


def _lhs_scaling(**kwargs):
  return lambda scale: dict(
      lhs_block_scaling=jax.lax.BlockScaling(scale, **kwargs)
  )


class DotGeneralExtTest(jtu.JaxTestCase):
  """Tests `jax.lax.dot_general_ext`.

  Operands follow MX block scaling: (128, 1024) by (1024, 256) fp8 operands
  with one e8m0 scale per 32 elements of K, unless a test says otherwise.
  """

  def _skip_if_stablehlo_too_old(self):
    # Also checks jaxlib's own StableHLO, since CPU reports no plugin version.
    required = lax_internal._STABLEHLO_DOT_GENERAL_EXT_MIN_VERSION
    if not jtu.stablehlo_version_at_least(required) or (
        stablehlo_dialect.get_smaller_version(
            stablehlo_dialect.get_current_version(), required
        )
        != required
    ):
      self.skipTest(f"dot_general_ext requires StableHLO >= {required}")

  def test_forward_compatible_lowering_is_rejected(self):
    # Exported programs are downgraded to an older StableHLO version, which
    # cannot represent the extensions.
    fn = jax.jit(_dot_general_ext(_lhs_scaling()))
    args = (
        _sds((128, 1024), _F8),
        _sds((1024, 256), _F8),
        _sds((128, 32), _E8M0),
    )
    with self.assertRaisesRegex(
        NotImplementedError, "does not support forward compatible lowering"
    ):
      export.export(fn, platforms=("tpu",))(*args)

  @parameterized.named_parameters(
      # Asymmetric int8 quantization of both operands.
      dict(
          testcase_name="two_sided_with_zero_points",
          operands=[
              ((128, 1024), np.int8),
              ((1024, 256), np.int8),
              ((128, 32), jnp.bfloat16),
              ((128, 32), np.int8),
              ((32, 256), jnp.bfloat16),
              ((32, 256), np.int8),
          ],
          make_kwargs=lambda ls, lz, rs, rz: dict(
              lhs_block_scaling=jax.lax.BlockScaling(ls, lz),
              rhs_block_scaling=jax.lax.BlockScaling(rs, rz),
          ),
          expected=[
              "scale_idx = 2, zero_idx = 3",
              "scale_idx = 4, zero_idx = 5",
          ],
      ),
      # Blocks of 64 elements, split into chunks of 32 with stride 256.
      dict(
          testcase_name="strided_blocks",
          operands=[((128, 1024), _F8), ((1024, 256), _F8), ((128, 16), _E8M0)],
          make_kwargs=_lhs_scaling(block_stride=[256], block_steps=[32]),
          expected=["strides = [0, 256]", "steps = [0, 32]"],
      ),
      # 33 padded scales of 32 elements cover K = 1024; 33 does not divide K.
      dict(
          testcase_name="padded_scales",
          operands=[((128, 1024), _F8), ((1024, 256), _F8), ((128, 33), _E8M0)],
          make_kwargs=_lhs_scaling(block_sizes=[32]),
          expected=["block_sizes = [1, 32]"],
      ),
      # 1:4 sparsity stores the dense (128, 1024) lhs as (128, 256).
      dict(
          testcase_name="sparsity",
          operands=[
              ((128, 256), _F8),
              ((1024, 256), _F8),
              ((128, 256), np.uint8),
          ],
          make_kwargs=lambda idx: dict(
              lhs_sparsity=jax.lax.StructuredSparsity(
                  idx, n=1, m=4, dimension=1
              )
          ),
          expected=["sparsity_config", "block_size = 4"],
      ),
  )
  def test_lowering(self, operands, make_kwargs, expected):
    self._skip_if_stablehlo_too_old()
    fn = _dot_general_ext(make_kwargs, preferred_element_type=np.float32)
    mlir = (
        jax.jit(fn)
        .lower(*(_sds(*o) for o in operands))
        .as_text(dialect="stablehlo")
    )
    self.assertIn("-> tensor<128x256xf32>", mlir)
    for text in expected:
      self.assertIn(text, mlir)

  @parameterized.named_parameters(
      dict(testcase_name="fp8", lhs=_F8, rhs=_F8),
      dict(
          testcase_name="fp8_preferred_f32",
          lhs=_F8,
          rhs=_F8,
          preferred=np.float32,
      ),
      dict(testcase_name="mixed_fp8", lhs=_F8, rhs=jnp.float8_e5m2),
      dict(
          testcase_name="fp8_tie", lhs=jnp.float8_e4m3, rhs=jnp.float8_e4m3fnuz
      ),
  )
  def test_same_dtype_rules_as_dot_general(self, lhs, rhs, preferred=None):
    # The e8m0 scale never changes the result dtype.
    def result_dtype(fn, *arrays):
      try:
        return jax.eval_shape(
            fn, _sds((128, 1024), lhs), _sds((1024, 256), rhs), *arrays
        ).dtype
      except TypeError:
        return TypeError

    plain = lambda l, r: jax.lax.dot_general(
        l, r, _DNUMS, preferred_element_type=preferred
    )
    scaled = _dot_general_ext(_lhs_scaling(), preferred_element_type=preferred)
    self.assertEqual(
        result_dtype(scaled, _sds((128, 32), _E8M0)), result_dtype(plain)
    )

  def test_requires_block_scaling_or_sparsity(self):
    with self.assertRaisesRegex(ValueError, "use jax.lax.dot_general"):
      jax.eval_shape(
          lambda l, r: jax.lax.dot_general_ext(l, r, _DNUMS),
          _sds((128, 1024), _F8),
          _sds((1024, 256), _F8),
      )

  @parameterized.named_parameters(
      dict(
          testcase_name="scale_does_not_divide",
          scale=(128, 30),
          error="must be divisible by scale size",
      ),
      # Blocks span only contracting dimensions, not M.
      dict(
          testcase_name="blocked_non_contracting",
          scale=(64, 32),
          error="must match lhs shape .* along non contracting dimension 0",
      ),
      dict(
          testcase_name="broadcast_non_contracting",
          scale=(1, 32),
          error="must match lhs shape .* along non contracting dimension 0",
      ),
      dict(
          testcase_name="stride_without_steps",
          kwargs=dict(block_stride=[256]),
          error="must be given together",
      ),
      # Superblocks of 512 elements do not divide K = 768.
      dict(
          testcase_name="partial_superblock",
          k=768,
          scale=(128, 12),
          kwargs=dict(block_stride=[256], block_steps=[32]),
          error="multiple of the superblock size 512",
      ),
      dict(
          testcase_name="block_sizes_length",
          kwargs=dict(block_sizes=[32, 32]),
          error="block_sizes length must match 1 contracting dims",
      ),
      # 16 scales of 32 cover 512 elements, but K = 1024.
      dict(
          testcase_name="block_sizes_under_cover",
          scale=(128, 16),
          kwargs=dict(block_sizes=[32]),
          error="size 16 times block size 32 must cover lhs size 1024",
      ),
      dict(
          testcase_name="block_sizes_positive",
          scale=(128, 33),
          kwargs=dict(block_sizes=[0]),
          error="block_sizes .* must be positive",
      ),
      # Steps of 32 do not divide the explicit block size of 48.
      dict(
          testcase_name="block_sizes_with_steps",
          scale=(128, 22),
          kwargs=dict(block_sizes=[48], block_stride=[256], block_steps=[32]),
          error="must divide the block size 48",
      ),
  )
  def test_block_scaling_validation(
      self, error, scale=(128, 16), k=1024, kwargs=None
  ):
    fn = _dot_general_ext(_lhs_scaling(**(kwargs or {})))
    with self.assertRaisesRegex(ValueError, error):
      jax.eval_shape(
          fn, _sds((128, k), _F8), _sds((k, 256), _F8), _sds(scale, _E8M0)
      )

  def test_sparsity_validation(self):
    fn = _dot_general_ext(
        lambda idx: dict(
            lhs_sparsity=jax.lax.StructuredSparsity(idx, n=1, m=4, dimension=1)
        )
    )
    with self.assertRaisesRegex(ValueError, "lhs_indices shape .* must match"):
      jax.eval_shape(
          fn,
          _sds((128, 256), _F8),
          _sds((1024, 256), _F8),
          _sds((128, 128), np.uint8),
      )

  def _eval_sharded(self, fn, *operands):
    """Evaluates `fn` on `(shape, dtype, spec)` operands on 4 abstract devices."""
    mesh = jax.sharding.AbstractMesh(
        (4,), ("x",), (jax.sharding.AxisType.Explicit,)
    )
    avals = [
        _sds(shape, dtype, sharding=jax.NamedSharding(mesh, spec))
        for shape, dtype, spec in operands
    ]
    with jax.sharding.use_abstract_mesh(mesh):
      return jax.eval_shape(fn, *avals)

  def test_sharding_along_contracting_dimension(self):
    # Each of the 4 shards of K holds 256 elements, which is 8 whole blocks.
    out = self._eval_sharded(
        _dot_general_ext(_lhs_scaling(), out_sharding=jax.P()),
        ((128, 1024), _F8, jax.P(None, "x")),
        ((1024, 256), _F8, jax.P("x", None)),
        ((128, 32), _E8M0, jax.P(None, "x")),
    )
    self.assertEqual(out.shape, (128, 256))
    self.assertEqual(out.sharding.spec, jax.P(None, None))

  def test_unreduced_out_sharding(self):
    # Rejected at abstract evaluation, which `jit(...).lower` also runs.
    with self.assertRaisesRegex(
        core.ShardingTypeError,
        "does not support unreduced axes in out_sharding",
    ):
      self._eval_sharded(
          _dot_general_ext(
              _lhs_scaling(), out_sharding=jax.P(None, None, unreduced={"x"})
          ),
          ((128, 1024), _F8, jax.P(None, "x")),
          ((1024, 256), _F8, jax.P("x", None)),
          ((128, 32), _E8M0, jax.P(None, "x")),
      )

  @parameterized.named_parameters(
      dict(
          testcase_name="scale_replicated",
          lhs_spec=jax.P("x", None),
          rhs_spec=jax.P(),
          scale=((128, 32), _E8M0, jax.P()),
          error="sharded like its operand along dimension 0",
      ),
      # Superblocks of 512 elements, but each of the 4 shards of K holds 256.
      dict(
          testcase_name="shard_splits_superblock",
          lhs_spec=jax.P(None, "x"),
          rhs_spec=jax.P("x", None),
          scale=((128, 16), _E8M0, jax.P(None, "x")),
          kwargs=dict(block_stride=[256], block_steps=[32]),
          out_sharding=jax.P(),
          error="whole units of 512 elements",
      ),
      # 36 scales of 32 cover 1152 elements, so each of the 4 shards of K holds
      # 8 blocks of the operand but 9 scales.
      dict(
          testcase_name="padded_scale",
          lhs_spec=jax.P(None, "x"),
          rhs_spec=jax.P("x", None),
          scale=((128, 36), _E8M0, jax.P(None, "x")),
          kwargs=dict(block_sizes=[32]),
          out_sharding=jax.P(),
          error="cannot shard dimension 1 of lhs, .* does not cover exactly",
      ),
  )
  def test_sharding_mismatch(
      self, lhs_spec, rhs_spec, scale, error, kwargs=None, out_sharding=None
  ):
    fn = _dot_general_ext(
        _lhs_scaling(**(kwargs or {})), out_sharding=out_sharding
    )
    with self.assertRaisesRegex(core.ShardingTypeError, error):
      self._eval_sharded(
          fn, ((128, 1024), _F8, lhs_spec), ((1024, 256), _F8, rhs_spec), scale
      )

  def test_block_scaling_as_jit_argument(self):
    self._skip_if_stablehlo_too_old()
    fn = lambda l, r, scaling: jax.lax.dot_general_ext(
        l, r, _DNUMS, lhs_block_scaling=scaling
    )
    scaling = jax.lax.BlockScaling(_sds((128, 32), _E8M0))
    mlir = (
        jax.jit(fn)
        .lower(_sds((128, 1024), _F8), _sds((1024, 256), _F8), scaling)
        .as_text(dialect="stablehlo")
    )
    self.assertIn("scale_idx = 2", mlir)


if __name__ == '__main__':
  absltest.main(testLoader=jtu.JaxTestLoader())
