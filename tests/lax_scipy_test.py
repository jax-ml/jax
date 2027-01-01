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


from functools import partial
import itertools
import unittest

from absl.testing import absltest

import numpy as np
import scipy.integrate
import scipy.special as osp_special
import scipy.cluster as osp_cluster

import jax
import jax.dtypes
from jax import numpy as jnp
from jax import lax
from jax import scipy as jsp
from jax._src.scipy import special as lsp_special_internal
from jax._src import deprecations
from jax._src import test_util as jtu
from jax._src.lib import gpu_solver
from jax.scipy import special as lsp_special
from jax.scipy import cluster as lsp_cluster

jax.config.parse_flags_with_absl()

scipy_version = jtu.parse_version(scipy.version.version)

all_shapes = [(), (4,), (3, 4), (3, 1), (1, 4), (2, 1, 4)]
compatible_shapes = [[(), ()],
                     [(4,), (3, 4)],
                     [(3, 1), (1, 4)],
                     [(2, 3, 4), (2, 1, 4)]]

float_dtypes = jtu.dtypes.floating
complex_dtypes = jtu.dtypes.complex
int_dtypes = jtu.dtypes.integer

# Params for the polar tests.
polar_shapes = [(16, 12), (12, 16), (128, 128)]
n_zero_svs = [0, 4]
degeneracies = [0, 4]
geometric_spectra = [False, True]
max_svs = [0.1, 10.]
nonzero_condition_numbers = [0.1, 100000]
sides = ["right", "left"]
methods = ["qdwh", "svd"]
seeds = [1, 10]


def _initialize_polar_test(rng, shape, n_zero_svs, degeneracy, geometric_spectrum,
                           max_sv, nonzero_condition_number, dtype):

  n_rows, n_cols = shape
  min_dim = min(shape)
  left_vecs = rng.randn(n_rows, min_dim).astype(np.float64)
  left_vecs, _ = np.linalg.qr(left_vecs)
  right_vecs = rng.randn(n_cols, min_dim).astype(np.float64)
  right_vecs, _ = np.linalg.qr(right_vecs)

  min_nonzero_sv = max_sv / nonzero_condition_number
  num_nonzero_svs = min_dim - n_zero_svs
  if geometric_spectrum:
    nonzero_svs = np.geomspace(min_nonzero_sv, max_sv, num=num_nonzero_svs,
                               dtype=np.float64)
  else:
    nonzero_svs = np.linspace(min_nonzero_sv, max_sv, num=num_nonzero_svs,
                              dtype=np.float64)
  half_point = n_zero_svs // 2
  for i in range(half_point, half_point + degeneracy):
    nonzero_svs[i] = nonzero_svs[half_point]
  svs = np.zeros(min(shape), dtype=np.float64)
  svs[n_zero_svs:] = nonzero_svs
  svs = svs[::-1]

  result = np.dot(left_vecs * svs, right_vecs.conj().T)
  result = jnp.array(result).astype(dtype)
  return (result,
          left_vecs[:, :num_nonzero_svs].astype(dtype),
          right_vecs[:, :num_nonzero_svs].astype(dtype))


class LaxBackedScipyTests(jtu.JaxTestCase):
  """Tests for LAX-backed Scipy implementation."""

  @jtu.sample_product(
    [dict(shapes=shapes, axis=axis, use_b=use_b)
      for shape_group in compatible_shapes
      for use_b in [False, True]
      for shapes in itertools.product(*(
        (shape_group, shape_group) if use_b else (shape_group,)))
      for axis in range(-max(len(shape) for shape in shapes),
                         max(len(shape) for shape in shapes))
    ],
    dtype=float_dtypes + complex_dtypes + int_dtypes,
    keepdims=[False, True],
    return_sign=[False, True],
  )
  @jtu.ignore_warning(category=RuntimeWarning, message="invalid value encountered in .*")
  @jax.numpy_rank_promotion('allow')  # This test explicitly exercises implicit rank promotion.
  def testLogSumExp(self, shapes, dtype, axis,
                    keepdims, return_sign, use_b):
    if use_b and scipy_version >= (1, 15) and scipy_version < (1, 15, 3):
      self.skipTest(
          "TODO(https://github.com/scipy/scipy/issues/22903): logsumexp with a"
          " b scale array is buggy in scipy 1.15"
      )
    rng = jtu.rand_default(self.rng())
    # TODO(mattjj): test autodiff
    if use_b:
      def scipy_fun(array_to_reduce, scale_array):
        res = osp_special.logsumexp(array_to_reduce, axis, keepdims=keepdims,
                                    return_sign=return_sign, b=scale_array)
        if dtype == np.int32:
          res = jax.tree.map(lambda x: x.astype('float32'), res)
        return res

      def lax_fun(array_to_reduce, scale_array):
        return lsp_special.logsumexp(array_to_reduce, axis, keepdims=keepdims,
                                     return_sign=return_sign, b=scale_array)

      args_maker = lambda: [rng(shapes[0], dtype), rng(shapes[1], dtype)]
    else:
      def scipy_fun(array_to_reduce):
        res = osp_special.logsumexp(array_to_reduce, axis, keepdims=keepdims,
                                    return_sign=return_sign)
        if dtype == np.int32:
          res = jax.tree.map(lambda x: x.astype('float32'), res)
        return res

      def lax_fun(array_to_reduce):
        return lsp_special.logsumexp(array_to_reduce, axis, keepdims=keepdims,
                                     return_sign=return_sign)

      args_maker = lambda: [rng(shapes[0], dtype)]
    tol = (
        {np.float32: 2e-4, np.complex64: 2e-4}
        if jtu.test_device_matches(["tpu"])
        else None
    )
    self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, rtol=tol, atol=tol)
    tol = {np.float32: 1E-6, np.float64: 1E-14}
    self._CompileAndCheck(lax_fun, args_maker, rtol=tol, atol=tol)

  def testLogSumExpComplexSign(self):
    # Tests behavior of complex sign, which changed in SciPy 1.13
    x = jnp.array([1 + 1j, 2 - 1j, -2 + 3j])
    logsumexp, sign = lsp_special.logsumexp(x, return_sign=True)
    expected_sumexp = jnp.exp(x).sum()
    expected_sign = expected_sumexp / abs(expected_sumexp).astype(x.dtype)
    self.assertEqual(logsumexp.dtype, sign.real.dtype)
    tol = 1E-4 if jtu.test_device_matches(['tpu']) else 1E-6
    self.assertAllClose(sign, expected_sign, rtol=tol)
    self.assertAllClose(sign * np.exp(logsumexp).astype(x.dtype), expected_sumexp, rtol=tol)

  def testLogSumExpZeros(self):
    # Regression test for https://github.com/jax-ml/jax/issues/5370
    scipy_fun = lambda a, b: osp_special.logsumexp(a, b=b)
    lax_fun = lambda a, b: lsp_special.logsumexp(a, b=b)
    args_maker = lambda: [np.array([-1000, -2]), np.array([1, 0])]
    self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker)
    self._CompileAndCheck(lax_fun, args_maker)

  def testLogSumExpZeroWeightJacobian(self):
    # Regression for https://github.com/jax-ml/jax/issues/22398.
    a = jnp.zeros(2)
    b = jnp.array([1., 0.])
    fun = lambda b: lsp_special.logsumexp(a, axis=0, b=b)
    for jac in (jax.jacfwd, jax.jacrev):
      self.assertAllClose(jac(fun)(b), jnp.ones_like(b))
      self.assertAllClose(jax.jit(jac(fun))(b), jnp.ones_like(b))

  @jtu.sample_product(large=[False, True], negative=[False, True], jit=[False, True])
  def testLogSumExpZeroWeightMixedDerivatives(self, large, negative, jit):
    a = jnp.array([0., 90. if large else 1.], dtype=jnp.float32)
    b = jnp.array([-10. if negative else 10., 0.], dtype=jnp.float32)
    def fun(a, b):
      return lsp_special.logsumexp(a, b=b, return_sign=True)[0]

    # Calculate the analytic result in host float64; no JAX x64 is needed.
    q = np.exp(np.asarray(a, np.float64)) / float(b[0])
    p = np.asarray(b, np.float64) * q
    mixed = ((np.eye(2) - p[:, None]) * q[None, :]).astype(np.float32)
    q = q.astype(np.float32)
    run = jax.jit if jit else lambda f: f
    self.assertAllClose(run(jax.jacfwd(fun, 1))(a, b), q, rtol=1e-5, atol=1e-6)
    for jac in (jax.jacfwd(jax.grad(fun, 0), 1),
                lambda a, b: jax.jacfwd(jax.grad(fun, 1), 0)(a, b).T):
      self.assertAllClose(run(jac)(a, b), mixed, rtol=1e-5, atol=1e-6)

  @jax.numpy_rank_promotion('allow')
  def testLogSumExpZeroWeightMixedBroadcastMask(self):
    a = jnp.array([[0., 1., -1.], [1., -1., 0.]])
    b = jnp.array([2., 0., -0.25])
    mask = jnp.array([[True, True, False], [True, True, True]])
    def fun(a, b):
      return lsp_special.logsumexp(a, b=b, where=mask, axis=1,
                                   return_sign=True)[0].sum()
    def reference(a, b):
      return jnp.log(jnp.abs(jnp.where(mask, b * jnp.exp(a), 0).sum(1))).sum()
    for inner, outer in ((0, 1), (1, 0)):
      actual = jax.jit(jax.jacfwd(jax.grad(fun, inner), outer))(a, b)
      expected = jax.jacfwd(jax.grad(reference, inner), outer)(a, b)
      self.assertAllClose(actual, expected, rtol=1e-5, atol=1e-6)

  def testLogSumExpDominantWeightMixedDerivative(self):
    # The smaller mass is below one ulp at 1, but its contribution to
    # the mixed derivative is representable.
    a = jnp.array([0., -60.], dtype=jnp.float32)
    b = jnp.array([2.**-40, 1.], dtype=jnp.float32)
    fun = lambda a, b: lsp_special.logsumexp(a, b=b)
    expected = np.float32(np.exp(-60.) / (2.**-40 + np.exp(-60.))**2)
    for inner, outer in ((0, 1), (1, 0)):
      mixed = jax.jacfwd(jax.grad(fun, inner), outer)(a, b)
      self.assertAllClose(mixed[0, 0], expected, rtol=1e-5, atol=0)

  @jax.numpy_dtype_promotion('standard')
  def testLogSumExpIntegerWeightsGradient(self):
    a = jnp.array([0., 1.])
    b = jnp.array([2, 0])
    fun = lambda a, b: lsp_special.logsumexp(a, b=b)
    for run in (lambda f: f, jax.jit):
      self.assertAllClose(run(jax.grad(fun, 0))(a, b), jnp.array([1., 0.]))
      self.assertEqual(run(jax.grad(fun, 1, allow_int=True))(a, b).dtype,
                       jax.dtypes.float0)

  @jtu.sample_product(keepdims=[False, True], negative=[False, True])
  @jax.numpy_rank_promotion('allow')
  def testLogSumExpZeroWeightMask(self, keepdims, negative):
    a = jnp.log(jnp.array([1., 2., 3.]))
    b = jnp.array([[2., 0., 1.], [1., 0., 1.]])
    if negative:
      b = -b
    mask = jnp.array([[True, True, False], [True, True, True]])

    def fun(a, b):
      return lsp_special.logsumexp(a, axis=1, b=b, where=mask,
                                   keepdims=keepdims, return_sign=True)[0]

    def reference(a, b):
      total = jnp.where(mask, b * jnp.exp(a), 0).sum(1, keepdims=keepdims)
      return jnp.log(jnp.abs(total))

    for jac in (jax.jacfwd, jax.jacrev):
      self.assertAllClose(jax.jit(jac(fun, argnums=(0, 1)))(a, b),
                          jac(reference, argnums=(0, 1))(a, b))

  def testLogSumExpZeroWeightNonfinite(self):
    a = jnp.array([0., jnp.inf, jnp.nan, 1000.])
    b = jnp.array([2., 0., 0., 0.])
    fun = lambda a, b: lsp_special.logsumexp(a, b=b)
    self.assertAllClose(fun(a, b), jnp.log(b[0]))
    for jac in (jax.jacfwd, jax.jacrev):
      with jax.debug_infs(True), jax.debug_nans(True):
        da, db = jax.jit(jac(fun, argnums=(0, 1)))(a, b)
      self.assertAllClose(da, jnp.array([1., 0., 0., 0.]))
      self.assertAllClose(db, jnp.array([0.5, 0., 0., 0.]))
    self.assertTrue(jnp.isnan(fun(jnp.array([0., jnp.nan]), jnp.ones(2))))

  def testLogSumExpZeroWeightBfloat16(self):
    dtype = jnp.bfloat16
    a = jnp.array([0., 88.5, 89.], dtype=dtype)
    b = jnp.array([1., 0., 0.], dtype=dtype)
    fun = lambda b: lsp_special.logsumexp(a, b=b)
    expected = jnp.stack([jnp.ones_like(a[0]), jnp.exp(a[1]), jnp.zeros_like(a[0])])
    for jac in (jax.jacfwd, jax.jacrev):
      self.assertAllClose(jax.jit(jac(fun))(b), expected)

  def testLogSumExpOnes(self):
    # Regression test for https://github.com/jax-ml/jax/issues/7390
    args_maker = lambda: [np.ones(4, dtype='float32')]
    with jax.debug_infs(True):
      self._CheckAgainstNumpy(osp_special.logsumexp, lsp_special.logsumexp, args_maker)
      self._CompileAndCheck(lsp_special.logsumexp, args_maker)

  def testLogSumExpNans(self):
    # Regression test for https://github.com/jax-ml/jax/issues/7634
    with jax.debug_nans(True):
      with jax.disable_jit():
        result = lsp_special.logsumexp(1.0)
        self.assertEqual(result, 1.0)

        result = lsp_special.logsumexp(1.0, b=1.0)
        self.assertEqual(result, 1.0)

  def testLogSumExpInfs(self):
    out, sign = lsp_special.logsumexp(jnp.array([1.0, np.inf]), return_sign=True)
    self.assertEqual(out, np.inf)
    self.assertEqual(sign, 1.0)

  @jtu.sample_product(
    shape=[(0,), (1,), (2,), (3,), (4,), (5,)],
    dtype=float_dtypes,
  )
  def testLogSumExpWhere(self, shape, dtype):
    rng = jtu.rand_default(self.rng())
    x = rng(shape, dtype)
    rng = jtu.rand_bool(self.rng())
    mask = rng(shape, bool)
    y_expected = osp_special.logsumexp(x[mask]) if mask.any() else -jnp.inf
    y_actual = lsp_special.logsumexp(x, where=mask)
    self.assertAllClose(y_expected, y_actual, check_dtypes=False)

  def testLogSumExpWhereGrad(self):
    x = jnp.array([0., 0., 0., 0., 100.])
    g = jax.grad(lambda x: lsp_special.logsumexp(x, where=jnp.arange(5) < 4))(x)
    self.assertAllClose(g, jnp.array([0.25, 0.25, 0.25, 0.25, 0.]))

  @jtu.sample_product(
    shape=all_shapes,
    dtype=float_dtypes,
    d=[1, 2, 5],
  )
  @jax.numpy_rank_promotion('raise')
  def testMultigammaln(self, shape, dtype, d):
    def scipy_fun(a):
      return osp_special.multigammaln(a, d)

    def lax_fun(a):
      return lsp_special.multigammaln(a, d)

    rng = jtu.rand_positive(self.rng())
    args_maker = lambda: [rng(shape, dtype) + (d - 1) / 2.]
    self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker,
                            tol={np.float32: 1e-3, np.float64: 1e-14},
                            check_dtypes=False)
    self._CompileAndCheck(
        lax_fun, args_maker, rtol={
            np.float32: 5e-5 if jtu.test_device_matches(["tpu"]) else 1e-05,
            np.float64: 4e-15
        })

  def testIssue980(self):
    x = np.full((4,), -1e20, dtype=np.float32)
    self.assertAllClose(np.zeros((4,), dtype=np.float32),
                        lsp_special.expit(x))

  def testIssue13267(self):
    """Tests betaln(x, 1) across wide range of x."""
    xs = jnp.geomspace(1, 1e30, 1000)
    primals_out, tangents_out = jax.jvp(lsp_special.betaln, primals=[xs, 1.0], tangents=[jnp.ones_like(xs), 0.0])
    # Check that betaln(x, 1) = -log(x).
    # Betaln is still not perfect for small values, hence the atol (but it's close)
    atol = 1e-3 if jtu.test_device_matches(["tpu"]) else 1e-5
    self.assertAllClose(primals_out, -jnp.log(xs), atol=atol)
    # Check that d/dx betaln(x, 1) = d/dx -log(x) = -1/x.
    self.assertAllClose(tangents_out, -1 / xs, atol=atol)

  def testXlogyShouldReturnZero(self):
    self.assertAllClose(lsp_special.xlogy(0., 0.), 0., check_dtypes=False)

  def testGradOfXlogyAtZero(self):
    # https://github.com/jax-ml/jax/issues/15598
    x0, y0 = 0.0, 3.0
    d_xlog1py_dx = jax.grad(lsp_special.xlogy, argnums=0)(x0, y0)
    self.assertAllClose(d_xlog1py_dx, lax.log(y0))

    d_xlog1py_dy = jax.grad(lsp_special.xlogy, argnums=1)(x0, y0)
    self.assertAllClose(d_xlog1py_dy, 0.0)

    jtu.check_grads(lsp_special.xlogy, (x0, y0), order=2)

  def testGradOfXlogyDoesNotOverflowCotangent(self):
    # https://github.com/jax-ml/jax/issues/43242
    # The pullback divided the cotangent by y before scaling it by x, so it
    # overflowed float16 for primals whose derivative is nowhere near the
    # maximum. Forward mode never had the problem, so the two disagreed.
    x = jnp.float16(0.08416)
    y = jnp.float16(0.06146)
    cotangent = jnp.float16(8192.0)
    expected = np.float16(np.float64(x) * np.float64(cotangent) / np.float64(y))

    _, vjp = jax.vjp(lsp_special.xlogy, x, y)
    _, d_xlogy_dy = vjp(cotangent)
    self.assertAllClose(d_xlogy_dy, expected)

    _, tangent = jax.jvp(lsp_special.xlogy, (x, y),
                         (jnp.zeros_like(x), cotangent))
    self.assertAllClose(d_xlogy_dy, tangent)

  def testXlog1pyShouldReturnZero(self):
    self.assertAllClose(lsp_special.xlog1py(0., -1.), 0., check_dtypes=False)

  def testXlogyPropagatesNaNInY(self):
    # https://github.com/jax-ml/jax/issues/37751
    # scipy.special.xlogy(0, nan) returns nan; ensure JAX matches.
    self.assertAllClose(lsp_special.xlogy(0., np.nan), np.nan)

  def testXlog1pyPropagatesNaNInY(self):
    # https://github.com/jax-ml/jax/issues/37751
    # scipy.special.xlog1py(0, nan) returns nan; ensure JAX matches.
    self.assertAllClose(lsp_special.xlog1py(0., np.nan), np.nan)

  def testGradOfXlog1pyAtZero(self):
    # https://github.com/jax-ml/jax/issues/15598
    x0, y0 = 0.0, 3.0
    d_xlog1py_dx = jax.grad(lsp_special.xlog1py, argnums=0)(x0, y0)
    self.assertAllClose(d_xlog1py_dx, lax.log1p(y0))

    d_xlog1py_dy = jax.grad(lsp_special.xlog1py, argnums=1)(x0, y0)
    self.assertAllClose(d_xlog1py_dy, 0.0)

    jtu.check_grads(lsp_special.xlog1py, (x0, y0), order=2)

  def testGradOfXlog1pyDoesNotOverflowCotangent(self):
    # https://github.com/jax-ml/jax/issues/43242
    x = jnp.float16(0.0842)
    y = jnp.float16(-0.9385)
    cotangent = jnp.float16(8192.0)
    expected = np.float16(
        np.float64(x) * np.float64(cotangent) / (1.0 + np.float64(y)))

    _, vjp = jax.vjp(lsp_special.xlog1py, x, y)
    _, d_xlog1py_dy = vjp(cotangent)
    self.assertAllClose(d_xlog1py_dy, expected)

    _, tangent = jax.jvp(lsp_special.xlog1py, (x, y),
                         (jnp.zeros_like(x), cotangent))
    self.assertAllClose(d_xlog1py_dy, tangent)

  @jtu.sample_product(
      [dict(name="xlogy", y0=0.0), dict(name="xlog1py", y0=-1.0)],
      scalar_type=[float, np.float32],
  )
  def testGradOfXlogyAtBoundaryScalar(self, name, y0, scalar_type):
    # Regression test for https://github.com/jax-ml/jax/pull/43260.
    fn = getattr(lsp_special, name)
    x, y = scalar_type(0.0), scalar_type(y0)
    x_arr, y_arr = jnp.array(x), jnp.array(y)
    for argnum in (0, 1):
      with self.assertNoWarnings():
        actual = jax.grad(fn, argnums=argnum)(x, y)
      self.assertAllClose(actual, jax.grad(fn, argnums=argnum)(x_arr, y_arr))

  def testXLogX(self):
    scipy_op = lambda x: osp_special.xlogy(x, x)
    lax_op = lsp_special_internal._xlogx
    rng = jtu.rand_positive(self.rng())
    args_maker = lambda: [rng((2, 3, 4), np.float32)]
    self._CheckAgainstNumpy(
        scipy_op, lax_op, args_maker,
        rtol=5e-4 if jtu.test_device_matches(["tpu"]) else None)
    self._CompileAndCheck(lax_op, args_maker)
    jtu.check_grads(lax_op, args_maker(), order=1,
                    atol=.1 if jtu.test_device_matches(["tpu"]) else 1e-3,
                    rtol=.1, eps=1e-3)

  def testGradOfEntrAtZero(self):
    # https://github.com/jax-ml/jax/issues/15709
    self.assertEqual(jax.jacfwd(lsp_special.entr)(0.0), jnp.inf)
    self.assertEqual(jax.jacrev(lsp_special.entr)(0.0), jnp.inf)

  @jtu.sample_product(
    [dict(order=order, z=z, n_iter=n_iter)
     for order, z, n_iter in zip(
         [0, 1, 2, 3, 6], [0.01, 1.1, 11.4, 30.0, 100.6], [5, 20, 50, 80, 200]
     )],
  )
  def testBesselJn(self, order, z, n_iter):
    def lax_fun(z):
      return lsp_special_internal.bessel_jn(z, v=order, n_iter=n_iter)

    def scipy_fun(z):
      vals = [osp_special.jv(v, z) for v in range(order+1)]
      return np.array(vals)

    args_maker = lambda : [z]
    self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, rtol=1E-6)
    self._CompileAndCheck(lax_fun, args_maker, rtol=1E-8)

  @jtu.sample_product(
    order=[3, 4],
    shape=[(2,), (3,), (4,), (3, 5), (2, 2, 3)],
    dtype=float_dtypes,
  )
  def testBesselJnRandomPositiveZ(self, order, shape, dtype):
    rng = jtu.rand_default(self.rng(), scale=1)
    points = jnp.abs(rng(shape, dtype))

    args_maker = lambda: [points]

    def lax_fun(z):
      return lsp_special_internal.bessel_jn(z, v=order, n_iter=15)

    def scipy_fun(z):
      vals = [osp_special.jv(v, z) for v in range(order+1)]
      return np.stack(vals, axis=0)

    self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, rtol=1E-6)
    self._CompileAndCheck(lax_fun, args_maker, rtol=1E-8)

  def testBesselJnDeprecation(self):
    msg = "jax.scipy.special.bessel_jn is deprecated"
    if deprecations.is_accelerated_attribute(lsp_special, "bessel_jn"):
      with self.assertRaisesRegex(AttributeError, msg):
        _ = lsp_special.bessel_jn
    else:
      with self.assertWarnsRegex(DeprecationWarning, msg):
        self.assertIs(lsp_special.bessel_jn, lsp_special_internal.bessel_jn)

  @jtu.sample_product(
    l_max=[1, 2, 3, 6],
    shape=[(5,), (10,)],
    dtype=float_dtypes,
  )
  @jtu.ignore_warning(category=DeprecationWarning, message=".*scipy.special.lpmn.*")
  @unittest.skipIf(scipy_version >= (1, 17, 0), "scipy.special.lpmn has been removed.")
  def testLpmn(self, l_max, shape, dtype):
    if jtu.is_device_tpu_at_least(6):
      self.skipTest("TODO(b/364258243): fails on TPU v6+")
    rng = jtu.rand_uniform(self.rng(), low=-0.2, high=0.9)
    args_maker = lambda: [rng(shape, dtype)]

    lax_fun = partial(lsp_special.lpmn, l_max, l_max)

    def scipy_fun(z, m=l_max, n=l_max):
      # scipy only supports scalar inputs for z, so we must loop here.
      vals, derivs = zip(*(osp_special.lpmn(m, n, zi) for zi in z.astype('float64')))
      return np.dstack(vals).astype(z.dtype), np.dstack(derivs).astype(z.dtype)

    self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, rtol=1e-5,
                            atol=3e-3, check_dtypes=False)
    self._CompileAndCheck(lax_fun, args_maker, rtol=1E-5, atol=3e-3)

  @jtu.sample_product(
    l_max=[3, 4, 6, 32],
    shape=[(2,), (3,), (4,), (64,)],
    dtype=float_dtypes,
  )
  @jtu.ignore_warning(category=DeprecationWarning, message=".*scipy.special.lpmn.*")
  @unittest.skipIf(scipy_version >= (1, 17, 0), "scipy.special.lpmn_values has been removed.")
  def testNormalizedLpmnValues(self, l_max, shape, dtype):
    rng = jtu.rand_uniform(self.rng(), low=-0.2, high=0.9)
    args_maker = lambda: [rng(shape, dtype)]

    # Note: we test only the normalized values, not the derivatives.
    lax_fun = partial(lsp_special.lpmn_values, l_max, l_max, is_normalized=True)

    def scipy_fun(z, m=l_max, n=l_max):
      # scipy only supports scalar inputs for z, so we must loop here.
      vals, _ = zip(*(osp_special.lpmn(m, n, zi) for zi in z.astype('float64')))
      a = np.dstack(vals)

      # apply the normalization
      num_m, num_l, _ = a.shape
      a_normalized = np.zeros_like(a)
      for m in range(num_m):
        for l in range(num_l):
          c0 = (2.0 * l + 1.0) * osp_special.factorial(l - m)
          c1 = (4.0 * np.pi) * osp_special.factorial(l + m)
          c2 = np.sqrt(c0 / c1)
          a_normalized[m, l] = c2 * a[m, l]
      return a_normalized.astype(z.dtype)

    self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker,
                            rtol=1e-5, atol=1e-5, check_dtypes=False)
    self._CompileAndCheck(lax_fun, args_maker, rtol=1E-6, atol=1E-6)

  @jtu.sample_product(
    [dict(l_max=l_max, num_z=num_z)
      for l_max, num_z in zip([1, 3, 8, 10], [2, 6, 7, 8])
    ],
    dtype=jtu.dtypes.all_integer,
  )
  @jax.numpy_dtype_promotion('standard')  # This test explicitly exercises dtype promotion
  def testSphHarmY(self, l_max, num_z, dtype):
    if jtu.is_device_tpu_at_least(6):
      self.skipTest("TODO(b/364258243): fails on TPU v6+")
    n_max = l_max
    shape = (num_z,)
    rng = jtu.rand_int(self.rng(), -l_max, l_max + 1)

    def args_maker():
      m = rng(shape, dtype)
      n = abs(m)
      theta = np.linspace(-2.0, 1.0, num_z)
      phi = np.linspace(-4.0, 5.0, num_z)
      return n, m, theta, phi

    lsp_special_fn = partial(lsp_special.sph_harm_y, n_max=n_max)
    self._CompileAndCheck(lsp_special_fn, args_maker)
    self._CheckAgainstNumpy(osp_special.sph_harm_y, lsp_special_fn, args_maker)

  @jtu.sample_product(
    n_zero_sv=n_zero_svs,
    degeneracy=degeneracies,
    geometric_spectrum=geometric_spectra,
    max_sv=max_svs,
    shape=polar_shapes,
    method=methods,
    side=sides,
    nonzero_condition_number=nonzero_condition_numbers,
    dtype=jtu.dtypes.inexact,
    seed=seeds,
  )
  def testPolar(
    self, n_zero_sv, degeneracy, geometric_spectrum, max_sv, shape, method,
      side, nonzero_condition_number, dtype, seed):
    """ Tests jax.scipy.linalg.polar."""
    if not jtu.test_device_matches(["cpu"]):
      if jnp.dtype(dtype).name in ("bfloat16", "float16"):
        raise unittest.SkipTest("Skip half precision off CPU.")

    # polar(method="svd") calls lax.linalg.svd (default algorithm). Any ROCm SVD
    # FFI (gesvd / gesvdj / gesdd) is sufficient; it does not depend on gesdd.
    if method == "svd" and jtu.is_device_rocm():
      rocm_targets = frozenset(
          name for name, _, _ in gpu_solver.registrations().get("ROCM", []))
      rocm_svd_ffis = frozenset({
          "hipsolver_gesvd_ffi",
          "hipsolver_gesvdj_ffi",
          "hipsolver_gesdd_ffi",
      })
      if not rocm_targets & rocm_svd_ffis:
        self.skipTest(
            "polar(method='svd') on ROCm requires a HIPSolver SVD FFI "
            "(gesvd / gesvdj / gesdd); none registered in this plugin build."
        )

    matrix, left_vecs, right_vecs = _initialize_polar_test(
      self.rng(), shape, n_zero_sv, degeneracy, geometric_spectrum, max_sv,
      nonzero_condition_number, dtype)
    if jnp.dtype(dtype).name in ("bfloat16", "float16"):
      self.assertRaises(
        NotImplementedError, jsp.linalg.polar, matrix, method=method,
        side=side)
      return

    unitary, posdef = jsp.linalg.polar(matrix, method=method, side=side)
    if shape[0] >= shape[1]:
      ub = np.matmul(unitary, right_vecs)
      should_be_eye = np.matmul(ub.conj().T, ub)
    else:
      ub = np.matmul(left_vecs.conj().T, unitary)
      should_be_eye = np.matmul(ub, ub.conj().T)
    tol = 650 * float(jnp.finfo(matrix.dtype).eps)
    eye_mat = np.eye(should_be_eye.shape[0], dtype=should_be_eye.dtype)
    with self.subTest('Test unitarity.'):
      self.assertAllClose(
        eye_mat, should_be_eye, atol=tol * min(shape))

    with self.subTest('Test Hermiticity.'):
      self.assertAllClose(
        posdef, posdef.conj().T, atol=tol * jnp.linalg.norm(posdef))

    ev, _ = np.linalg.eigh(posdef)
    ev = ev[np.abs(ev) > tol * np.linalg.norm(posdef)]
    negative_ev = jnp.sum(ev < 0.)
    with self.subTest('Test positive definiteness.'):
      self.assertEqual(negative_ev, 0)

    if side == "right":
      recon = jnp.matmul(unitary, posdef, precision=lax.Precision.HIGHEST)
    elif side == "left":
      recon = jnp.matmul(posdef, unitary, precision=lax.Precision.HIGHEST)
    with self.subTest('Test reconstruction.'):
      recon_atol = tol * jnp.linalg.norm(matrix)
      if method == "svd" and not jtu.test_device_matches(["cpu"]):
        # SVD-backed polar reconstruction can accumulate error on GPU (e.g. ROCm).
        recon_atol = max(recon_atol, 6e-5)
      self.assertAllClose(matrix, recon, atol=recon_atol)

  @jtu.sample_product(
    n_obs=[1, 3, 5],
    n_codes=[1, 2, 4],
    n_feats=[()] + [(i,) for i in range(1, 3)],
    dtype=float_dtypes + int_dtypes, # scipy doesn't support complex
  )
  def test_vq(self, n_obs, n_codes, n_feats, dtype):
    rng = jtu.rand_default(self.rng())
    args_maker = lambda: [rng((n_obs, *n_feats), dtype), rng((n_codes, *n_feats), dtype)]
    with jtu.ignore_warning(category=DeprecationWarning,
                            message="use `scipy.cluster.vq.vq` instead"):
      self._CheckAgainstNumpy(osp_cluster.vq.vq, lsp_cluster.vq.vq, args_maker, check_dtypes=False)
    self._CompileAndCheck(lsp_cluster.vq.vq, args_maker)

  @jtu.sample_product(
    shape=all_shapes,
    dtype=float_dtypes,
  )
  def test_spence(self, shape, dtype):
    rng = jtu.rand_positive(self.rng())
    args_maker = lambda: [rng(shape, dtype)]

    with self.subTest('Test against SciPy'):
      rtol = 1e-4 if jtu.test_device_matches(["tpu"]) else 1e-8
      self._CheckAgainstNumpy(osp_special.spence, lsp_special.spence, args_maker,
                              rtol=rtol, check_dtypes=False)

    with self.subTest('Test JIT compatibility'):
      self._CompileAndCheck(lsp_special.spence, args_maker)

    # This function is not defined for negative values, this makes sure they are nan
    with self.subTest('Test Negative Values'):
      x = -rng(shape, dtype)
      nan_array = jnp.nan * jnp.ones_like(x)
      actual = lsp_special.spence(x)
      self.assertArraysEqual(actual, nan_array, check_dtypes=False)

  @jtu.sample_product(dtype=float_dtypes)
  def test_spence_grad(self, dtype):
    # d/dx spence(x) = log(x) / (1 - x), with limit -1 at x = 1.
    # Regression test: the gradient used to be 0 at x = 1 and NaN for
    # 1 < x <= 2.
    x = jnp.array([0.25, 0.5, 1.0, 1.25, 1.5, 2.0, 4.0], dtype=dtype)
    grad = jax.grad(lambda x: jnp.sum(lsp_special.spence(x)))(x)
    expected = jnp.where(x == 1.0, -1.0, jnp.log(x) / (1.0 - x))
    self.assertAllClose(
        grad, expected,
        rtol={
            np.float32: 1e-3 if jtu.test_device_matches(["tpu"]) else 1e-6,
            np.float64: 1e-12,
        },
        check_dtypes=False)

  @jtu.sample_product(
    [dict(yshape=yshape, xshape=xshape, dx=dx, axis=axis)
      for yshape, xshape, dx, axis in [
        ((10,), None, 1.0, -1),
        ((3, 10), None, 2.0, -1),
        ((3, 10), None, 3.0, -0),
        ((10, 3), (10,), 1.0, -2),
        ((3, 10), (10,), 1.0, -1),
        ((3, 10), (3, 10), 1.0, -1),
        ((2, 3, 10), (3, 10), 1.0, -2),
      ]
    ],
    dtype=float_dtypes + int_dtypes,
  )
  @jtu.skip_on_devices("tpu")  # TODO(jakevdp): fix and re-enable this test.
  @jax.numpy_rank_promotion('allow')  # This test explicitly exercises implicit rank promotion.
  def testIntegrateTrapezoid(self, yshape, xshape, dtype, dx, axis):
    rng = jtu.rand_default(self.rng())
    args_maker = lambda: [rng(yshape, dtype), rng(xshape, dtype) if xshape is not None else None]
    np_fun = partial(scipy.integrate.trapezoid, dx=dx, axis=axis)
    jnp_fun = partial(jax.scipy.integrate.trapezoid, dx=dx, axis=axis)
    tol = jtu.tolerance(dtype, {np.float16: 2e-3, np.float32: 5e-6,
                                np.float64: 1e-12, jax.dtypes.bfloat16: 4e-2})
    self._CheckAgainstNumpy(np_fun, jnp_fun, args_maker, tol=tol,
                            check_dtypes=False)
    self._CompileAndCheck(jnp_fun, args_maker, atol=tol, rtol=tol,
                          check_dtypes=False)

if __name__ == "__main__":
  absltest.main(testLoader=jtu.JaxTestLoader())
