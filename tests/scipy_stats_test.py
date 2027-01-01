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

from absl.testing import absltest

import numpy as np
import scipy.stats as osp_stats

import jax
import jax.numpy as jnp
from jax._src import test_util as jtu
from jax.scipy import stats as lsp_stats
from jax.scipy.special import expit

osp_norm = osp_stats.norm
osp_truncnorm = osp_stats.truncnorm
lsp_truncnorm = lsp_stats.truncnorm

jax.config.parse_flags_with_absl()

all_shapes = [(), (4,), (3, 4), (3, 1), (1, 4), (2, 1, 4)]
one_and_two_dim_shapes = [(4,), (3, 4), (3, 1), (1, 4)]


def genNamedParametersNArgs(n, **kw):
  return jtu.sample_product(
    shapes=itertools.combinations_with_replacement(all_shapes, n),
    dtypes=itertools.combinations_with_replacement(jtu.dtypes.floating, n),
    **kw,
  )


# Allow implicit rank promotion in these tests, as virtually every test exercises it.
@jtu.with_config(jax_numpy_rank_promotion="allow")
class LaxBackedScipyStatsTests(jtu.JaxTestCase):
  """Tests for LAX-backed scipy.stats implementations"""

  @genNamedParametersNArgs(2)
  def testVonMisesPdf(self, shapes, dtypes):
    rng = jtu.rand_default(self.rng())
    scipy_fun = osp_stats.vonmises.pdf
    lax_fun = lsp_stats.vonmises.pdf

    def args_maker():
      x, kappa = map(rng, shapes, dtypes)
      kappa = np.where(kappa < 0, kappa * -1, kappa).astype(kappa.dtype)
      return [x, kappa]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                            tol=1e-3)
      self._CompileAndCheck(lax_fun, args_maker)

  @genNamedParametersNArgs(2)
  def testVonMisesLogPdf(self, shapes, dtypes):
    rng = jtu.rand_default(self.rng())
    scipy_fun = osp_stats.vonmises.logpdf
    lax_fun = lsp_stats.vonmises.logpdf

    def args_maker():
      x, kappa = map(rng, shapes, dtypes)
      kappa = np.where(kappa < 0, kappa * -1, kappa).astype(kappa.dtype)
      return [x, kappa]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                            tol=1e-3)
      self._CompileAndCheck(lax_fun, args_maker)

  def testVonMisesPdfKappaZero(self):
    # Regression test for https://github.com/jax-ml/jax/issues/38621
    x = np.array([-np.pi, 0.0, 1.0, np.inf])
    self.assertAllClose(lsp_stats.vonmises.pdf(x, 0.0),
                        osp_stats.vonmises.pdf(x, 0.0), check_dtypes=False,
                        atol=1e-5)
    self.assertAllClose(lsp_stats.vonmises.logpdf(x, 0.0),
                        osp_stats.vonmises.logpdf(x, 0.0), check_dtypes=False,
                        atol=1e-5)
    grad_fn = jax.vmap(jax.grad(lsp_stats.vonmises.logpdf, argnums=1),
                       in_axes=(0, None))
    self.assertAllClose(grad_fn(x[:3], 0.0), np.cos(x[:3]),
                        check_dtypes=False, atol=1e-5)

  @genNamedParametersNArgs(2)
  def testWrappedCauchyPdf(self, shapes, dtypes):
    rng = jtu.rand_default(self.rng())
    rng_uniform = jtu.rand_uniform(self.rng(), low=1e-3, high=1 - 1e-3)
    scipy_fun = osp_stats.wrapcauchy.pdf
    lax_fun = lsp_stats.wrapcauchy.pdf

    def args_maker():
      x = rng(shapes[0], dtypes[0])
      c = rng_uniform(shapes[1], dtypes[1])
      return [x, c]

    tol = {
        np.float32: 1e-4 if jtu.test_device_matches(["tpu"]) else 1e-5,
        np.float64: 1e-11,
    }
    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker,
                              check_dtypes=False, tol=tol)
      self._CompileAndCheck(lax_fun, args_maker, tol=tol)

  @genNamedParametersNArgs(2)
  def testWrappedCauchyLogPdf(self, shapes, dtypes):
    rng = jtu.rand_default(self.rng())
    rng_uniform = jtu.rand_uniform(self.rng(), low=1e-3, high=1 - 1e-3)
    scipy_fun = osp_stats.wrapcauchy.logpdf
    lax_fun = lsp_stats.wrapcauchy.logpdf

    def args_maker():
      x = rng(shapes[0], dtypes[0])
      c = rng_uniform(shapes[1], dtypes[1])
      return [x, c]

    tol = {
        np.float32: 1e-4 if jtu.test_device_matches(["tpu"]) else 1e-5,
        np.float64: 1e-11,
    }
    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker,
                              check_dtypes=False, tol=tol)
      self._CompileAndCheck(lax_fun, args_maker, tol=tol)

  @genNamedParametersNArgs(3)
  def testPoissonLogPmf(self, shapes, dtypes):
    rng = jtu.rand_default(self.rng())
    scipy_fun = osp_stats.poisson.logpmf
    lax_fun = lsp_stats.poisson.logpmf

    def args_maker():
      k, mu, loc = map(rng, shapes, dtypes)
      # clipping to ensure that rate parameter is strictly positive
      mu = np.clip(np.abs(mu), a_min=0.1, a_max=None).astype(mu.dtype)
      loc = np.floor(loc)
      return [k, mu, loc]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                              tol=1e-3)
      self._CompileAndCheck(lax_fun, args_maker, rtol={np.float64: 1e-14})

  def testPoissonLogPmfFractionalLoc(self):
    k = np.array([1.5, 2.0])
    mu = 1.0
    loc = 0.5
    result = lsp_stats.poisson.logpmf(jnp.asarray(k), mu=mu, loc=loc)
    expected = osp_stats.poisson.logpmf(k, mu=mu, loc=loc)
    self.assertAllClose(result, expected, check_dtypes=False,
                        atol=1e-3, rtol=1e-3)

  def testPoissonLogPmfFloat16FarTail(self):
    # The rates are normal float16 values, but rate / count is subnormal.
    k = np.asarray([100, 1000, 3000, 1000], dtype=np.float16)
    mu = np.asarray([1e-4, 1e-4, 1e-4, 1e-3], dtype=np.float16)
    def args_maker():
      return [k, mu]

    self._CheckAgainstNumpy(
        osp_stats.poisson.logpmf, lsp_stats.poisson.logpmf, args_maker,
        check_dtypes=False, rtol=1e-3, atol=0)
    self._CompileAndCheck(lsp_stats.poisson.logpmf, args_maker,
                          rtol=1e-3, atol=0)

  @jtu.sample_product(dtype=jtu.dtypes.floating)
  def testPoissonLogPmfCentralAccuracy(self, dtype):
    mu = np.asarray([1e7, 1e8, 1e9], dtype=dtype)[:, None]
    offsets = np.asarray([-5, -3, -1, 0, 1, 3, 5], dtype=dtype)
    k = np.round(mu + offsets * np.sqrt(mu))
    rates = np.broadcast_to(mu, k.shape)

    def args_maker():
      return [k, rates]

    self._CheckAgainstNumpy(
        osp_stats.poisson.logpmf, lsp_stats.poisson.logpmf, args_maker,
        check_dtypes=False, rtol=1e-6, atol=5e-5)
    self._CompileAndCheck(
        lsp_stats.poisson.logpmf, args_maker, check_dtypes=False,
        rtol=1e-5 if dtype == np.float32 else 1e-7,
        atol=5e-4 if dtype == np.float32 else 5e-5)

  @jtu.sample_product(dtype=jtu.dtypes.floating)
  def testPoissonLogPmfLargeFarTail(self, dtype):
    k = np.full(4, 1e9, dtype=dtype)
    mu = k * np.asarray([0.2, 0.3, 0.4, 0.49], dtype=dtype)

    def args_maker():
      return [k, mu]

    # A relative tolerance on log probabilities of order 1e9 admits
    # hundreds of log units of error. Float32 resolves these values in
    # increments of roughly 64, so use an absolute tolerance.
    atol = 128.0 if dtype == np.float32 else 1e-4
    self._CheckAgainstNumpy(
        osp_stats.poisson.logpmf, lsp_stats.poisson.logpmf, args_maker,
        check_dtypes=False, rtol=0.0, atol=atol)
    self._CompileAndCheck(
        lsp_stats.poisson.logpmf, args_maker,
        check_dtypes=False, rtol=0.0, atol=atol)
    # Public API support checks share this boundary vector test.
    boundary_k = np.asarray([np.inf, 1.0], dtype=dtype)
    boundary_mu = np.asarray([0.0, -1.0], dtype=dtype)
    boundary = np.asarray(lsp_stats.poisson.logpmf(boundary_k, boundary_mu))
    self.assertEqual(boundary[0], -np.inf)
    self.assertTrue(np.isnan(boundary[1]))

  @jtu.sample_product(dtype=jtu.dtypes.floating)
  def testPoissonLogPmfHighPrecisionAndFloat32Maximum(self, dtype):
    # Independently evaluated high-precision values cover the large-rate
    # central region where SciPy's direct lgamma expression loses accuracy.
    if dtype == np.float32:
      mu = np.asarray([1e12] * 5 + [1e36, 1e37, 1e38], dtype=dtype)
      k = np.asarray([
          999996981248.0, 999999012864.0, 999999995904.0,
          1000000978944.0, 1000003010560.0, 1e36, 1e37, 1e38,
      ], dtype=dtype)
      expected = np.asarray([
          -19.278527565852926, -15.217632578709662,
          -14.73444908912103, -15.217633245090314,
          -19.27852144795942,
          *(-0.5 * (np.log(2 * np.pi)
                     + np.log(np.asarray([1e36, 1e37, 1e38],
                                         dtype=np.float64)))),
      ], dtype=np.float64)
      atol = 2e-5
    else:
      mu = np.asarray([1e12] * 5, dtype=dtype)
      k = np.asarray([
          999997000000.0, 999999000000.0, 1000000000000.0,
          1000001000000.0, 1000003000000.0,
      ], dtype=dtype)
      expected = np.asarray([
          -19.23445209117353, -15.23444875783553,
          -14.73444909116903, -15.234449424502197,
          -19.23444609117353,
      ], dtype=np.float64)
      atol = 1e-8

    def args_maker():
      return [k, mu]

    self.assertAllClose(lsp_stats.poisson.logpmf(k, mu), expected,
                        check_dtypes=False, rtol=0.0, atol=atol)
    self._CompileAndCheck(lsp_stats.poisson.logpmf, args_maker,
                          check_dtypes=False, rtol=0.0, atol=atol)

  @jtu.sample_product(derivative_order=[1, 2], use_jit=[False, True])
  def testPoissonLogPmfTinyRateDerivatives(
      self, derivative_order, use_jit):
    k = np.repeat(np.asarray([0.0, 1.0, 2.0], np.float32), 3)
    mu = np.tile(np.asarray([0.0, 1e-12, 1e-8], np.float32), 3)
    # These far-tail cases have representable first and second rate
    # derivatives, but the quotient/log transpose can overflow.
    k = np.concatenate([k, np.asarray([1e10, 1e15, 1e20, 1e25],
                                      dtype=np.float32)])
    mu = np.concatenate([mu, np.asarray([1e-10, 1e-8, 1e-5, 1.0],
                                        dtype=np.float32)])
    valid = (k == 0) | (mu > 0)
    counts = jnp.asarray(k[valid])
    rates = jnp.asarray(mu[valid])

    def scalar_logpmf(rate, count):
      return lsp_stats.poisson.logpmf(count, rate)

    if derivative_order == 1:
      derivative = jax.grad(scalar_logpmf, argnums=0)
      expected = np.where(
          k[valid] == 0, -1.0,
          k[valid] / np.where(k[valid] == 0, 1.0, mu[valid]) - 1.0,
      )
    else:
      derivative = jax.grad(
          jax.grad(scalar_logpmf, argnums=0), argnums=0)
      expected = (
          -k[valid]
          / np.where(k[valid] == 0, 1.0, mu[valid]) ** 2
      )

    derivative = jax.vmap(derivative, in_axes=(0, 0))
    if use_jit:
      derivative = jax.jit(derivative)
    result = np.asarray(derivative(rates, counts))
    self.assertTrue(np.isfinite(result).all())
    np.testing.assert_allclose(result, expected, rtol=3e-5)

  @jtu.sample_product([
      dict(k=[1e38, 2e38, 3e38, 3e38, 3e38, 3e38],
           ratio=[.6, .6, .6, .75, .9, .98]),
      dict(k=[3.32750129e38], ratio=None),
  ], constant_count=[False, True])
  def testPoissonLogPmfExtremeCountRateGradient(self, k, ratio, constant_count):
    k = np.asarray(k, dtype=np.float32)
    mu = (np.asarray([np.finfo(np.float32).max], dtype=np.float32)
          if ratio is None else k * np.asarray(ratio, dtype=np.float32))
    k64, mu64 = k.astype(np.float64), mu.astype(np.float64)
    expected_grad = (k64 - mu64) / mu64
    # Float64 SciPy is accurate here because the rate differs from the
    # count by at least 2 percent and lgamma does not overflow in float64.
    if constant_count:
      fn = lambda rate: lsp_stats.poisson.logpmf(k, rate)
      scipy_fn = lambda rate: osp_stats.poisson.logpmf(k64, rate.astype(np.float64))
      args_maker = lambda: [mu]
    else:
      fn = lambda rate, count: lsp_stats.poisson.logpmf(count, rate)
      scipy_fn = lambda rate, count: osp_stats.poisson.logpmf(
          count.astype(np.float64), rate.astype(np.float64))
      args_maker = lambda: [mu, k]
    self._CheckAgainstNumpy(scipy_fn, fn, args_maker, check_dtypes=False,
                            rtol=2e-5, atol=0)
    self._CompileAndCheck(fn, args_maker, rtol=2e-5, atol=0)
    derivative = jax.jit(jax.grad(lambda rate, *args: fn(rate, *args).sum()))
    np.testing.assert_allclose(derivative(*args_maker()), expected_grad,
                               rtol=3e-5, atol=1e-7)

  @genNamedParametersNArgs(3)
  def testPoissonPmf(self, shapes, dtypes):
    rng = jtu.rand_default(self.rng())
    scipy_fun = osp_stats.poisson.pmf
    lax_fun = lsp_stats.poisson.pmf

    def args_maker():
      k, mu, loc = map(rng, shapes, dtypes)
      # clipping to ensure that rate parameter is strictly positive
      mu = np.clip(np.abs(mu), a_min=0.1, a_max=None).astype(mu.dtype)
      loc = np.floor(loc)
      return [k, mu, loc]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                              tol=1e-3)
      self._CompileAndCheck(lax_fun, args_maker)

  @genNamedParametersNArgs(3)
  def testPoissonCdf(self, shapes, dtypes):
    rng = jtu.rand_default(self.rng())
    scipy_fun = osp_stats.poisson.cdf
    lax_fun = lsp_stats.poisson.cdf

    def args_maker():
      k, mu, loc = map(rng, shapes, dtypes)
      # clipping to ensure that rate parameter is strictly positive
      mu = np.clip(np.abs(mu), a_min=0.1, a_max=None).astype(mu.dtype)
      return [k, mu, loc]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                              tol=1e-3)
      self._CompileAndCheck(lax_fun, args_maker)

  @jtu.sample_product(dtype=jtu.dtypes.floating)
  def testPoissonCdfIntegerBoundaries(self, dtype):
    integers = np.array([1, 2, 4], dtype=dtype)
    k = np.concatenate([np.nextafter(integers, dtype(0)), integers])
    expected = osp_stats.poisson.cdf(k, mu=2.)
    result = lsp_stats.poisson.cdf(k, mu=2.)
    self.assertAllClose(result, expected, check_dtypes=False, rtol=1e-5)

  @genNamedParametersNArgs(3)
  def testBernoulliLogPmf(self, shapes, dtypes):
    rng = jtu.rand_default(self.rng())
    scipy_fun = osp_stats.bernoulli.logpmf
    lax_fun = lsp_stats.bernoulli.logpmf

    def args_maker():
      x, logit, loc = map(rng, shapes, dtypes)
      x = np.floor(x)
      p = expit(logit)
      loc = np.floor(loc)
      return [x, p, loc]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                              tol=1e-4)
      self._CompileAndCheck(lax_fun, args_maker)

  def testBernoulliLogPmfFractionalLoc(self):
    lax_fun = lsp_stats.bernoulli.logpmf
    scipy_fun = osp_stats.bernoulli.logpmf

    def args_maker():
      k = np.array([0.5, 1.0, 1.5, 2.0])
      p, loc = 0.3, 0.5
      return [k, p, loc]

    self._CheckAgainstNumpy(
        scipy_fun, lax_fun, args_maker, check_dtypes=False, tol=1e-4
    )
    self._CompileAndCheck(lax_fun, args_maker)

  @genNamedParametersNArgs(2)
  def testBernoulliCdf(self, shapes, dtypes):
    rng_int = jtu.rand_int(self.rng(), -100, 100)
    rng_uniform = jtu.rand_uniform(self.rng())
    scipy_fun = osp_stats.bernoulli.cdf
    lax_fun = lsp_stats.bernoulli.cdf

    def args_maker():
      x = rng_int(shapes[0], dtypes[0])
      p = rng_uniform(shapes[1], dtypes[1])
      return [x, p]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                            tol=5e-4)
      self._CompileAndCheck(lax_fun, args_maker)

  @genNamedParametersNArgs(2)
  def testBernoulliPpf(self, shapes, dtypes):
    rng = jtu.rand_default(self.rng())
    scipy_fun = osp_stats.bernoulli.ppf
    lax_fun = lsp_stats.bernoulli.ppf

    def args_maker():
      q, p = map(rng, shapes, dtypes)
      q = expit(q)
      p = expit(p)
      return [q, p]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                             tol=5e-4)
      self._CompileAndCheck(lax_fun, args_maker, rtol=3e-4)

  @genNamedParametersNArgs(3)
  def testGeomLogPmf(self, shapes, dtypes):
    rng = jtu.rand_default(self.rng())
    scipy_fun = osp_stats.geom.logpmf
    lax_fun = lsp_stats.geom.logpmf

    def args_maker():
      x, logit, loc = map(rng, shapes, dtypes)
      x = np.floor(x)
      p = expit(logit)
      loc = np.floor(loc)
      return [x, p, loc]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                              tol=1e-4)
      self._CompileAndCheck(lax_fun, args_maker)

  def testGeomLogPmfFractionalLoc(self):
    lax_fun = lsp_stats.geom.logpmf
    scipy_fun = osp_stats.geom.logpmf

    def args_maker():
      k = np.array([1.5, 2.0, 2.5, 3.0])
      p, loc = 0.3, 0.5
      return [k, p, loc]

    self._CheckAgainstNumpy(
        scipy_fun, lax_fun, args_maker, check_dtypes=False, tol=1e-4
    )
    self._CompileAndCheck(lax_fun, args_maker)

  @genNamedParametersNArgs(5)
  def testBetaLogPdf(self, shapes, dtypes):
    rng = jtu.rand_default(self.rng())
    scipy_fun = osp_stats.beta.logpdf
    lax_fun = lsp_stats.beta.logpdf

    def args_maker():
      x, a, b, loc, scale = map(rng, shapes, dtypes)
      return [x, a, b, loc, scale]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                              tol=1e-3)
      self._CompileAndCheck(lax_fun, args_maker,
                            rtol={np.float32: 2e-3, np.float64: 1e-4})

  @genNamedParametersNArgs(5)
  def testBetaLogCdf(self, shapes, dtypes):
    rng = jtu.rand_positive(self.rng())
    scipy_fun = osp_stats.beta.logcdf
    lax_fun = lsp_stats.beta.logcdf

    def args_maker():
      x, a, b, loc, scale = map(rng, shapes, dtypes)
      return [x, a, b, loc, scale]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                              tol=1e-3)
      self._CompileAndCheck(lax_fun, args_maker,
                            rtol={np.float32: 2e-3, np.float64: 1e-4})

  @genNamedParametersNArgs(5)
  def testBetaSf(self, shapes, dtypes):
    rng = jtu.rand_positive(self.rng())
    scipy_fun = osp_stats.beta.sf
    lax_fun = lsp_stats.beta.sf

    def args_maker():
      x, a, b, loc, scale = map(rng, shapes, dtypes)
      return [x, a, b, loc, scale]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                              tol=1e-3)
      self._CompileAndCheck(lax_fun, args_maker,
                            rtol={np.float32: 2e-3, np.float64: 1e-4})

  @genNamedParametersNArgs(5)
  def testBetaLogSf(self, shapes, dtypes):
    rng = jtu.rand_positive(self.rng())
    scipy_fun = osp_stats.beta.logsf
    lax_fun = lsp_stats.beta.logsf

    def args_maker():
      x, a, b, loc, scale = map(rng, shapes, dtypes)
      return [x, a, b, loc, scale]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                              tol=1e-3)
      self._CompileAndCheck(lax_fun, args_maker,
                            rtol={np.float32: 2e-3, np.float64: 1e-4})

  def testBetaLogPdfZero(self):
    # Regression test for https://github.com/jax-ml/jax/issues/7645
    a = b = 1.
    x = np.array([0., 1.])
    self.assertAllClose(
      osp_stats.beta.pdf(x, a, b), lsp_stats.beta.pdf(x, a, b), atol=1e-5,
      rtol=2e-5)

  def testBetaLogPdfNegativeConstants(self):
    a = b = -1.1
    x = jnp.array([0., 0.5, 1.])
    self.assertAllClose(
      osp_stats.beta.pdf(x, a, b), lsp_stats.beta.pdf(x, a, b), atol=1e-5,
      rtol=2e-5)

  def testBetaLogPdfNegativeScale(self):
    a = b = 1.
    x = jnp.array([0., 0.5, 1.])
    loc = 0
    scale = -1
    self.assertAllClose(
      osp_stats.beta.pdf(x, a, b, loc, scale),
      lsp_stats.beta.pdf(x, a, b, loc, scale), atol=1e-5,
      rtol=2e-5)

  @genNamedParametersNArgs(3)
  def testCauchyLogPdf(self, shapes, dtypes):
    rng = jtu.rand_default(self.rng())
    scipy_fun = osp_stats.cauchy.logpdf
    lax_fun = lsp_stats.cauchy.logpdf

    def args_maker():
      x, loc, scale = map(rng, shapes, dtypes)
      # clipping to ensure that scale is not too low
      scale = np.clip(np.abs(scale), a_min=0.1, a_max=None).astype(scale.dtype)
      return [x, loc, scale]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                              tol=1e-4)
      self._CompileAndCheck(lax_fun, args_maker, tol={np.float64: 1E-14})

  @genNamedParametersNArgs(3)
  def testCauchyLogCdf(self, shapes, dtypes):
    rng = jtu.rand_default(self.rng())
    scipy_fun = osp_stats.cauchy.logcdf
    lax_fun = lsp_stats.cauchy.logcdf

    def args_maker():
      x, loc, scale = map(rng, shapes, dtypes)
      # clipping to ensure that scale is not too low
      scale = np.clip(np.abs(scale), a_min=0.1, a_max=None).astype(scale.dtype)
      return [x, loc, scale]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                              tol=1e-4)
      self._CompileAndCheck(lax_fun, args_maker, rtol={np.float64: 1e-14},
                            atol={np.float64: 1e-14})

  @genNamedParametersNArgs(3)
  def testCauchyCdf(self, shapes, dtypes):
    rng = jtu.rand_default(self.rng())
    scipy_fun = osp_stats.cauchy.cdf
    lax_fun = lsp_stats.cauchy.cdf

    def args_maker():
      x, loc, scale = map(rng, shapes, dtypes)
      # clipping to ensure that scale is not too low
      scale = np.clip(np.abs(scale), a_min=0.1, a_max=None).astype(scale.dtype)
      return [x, loc, scale]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                              tol=1e-4)
      self._CompileAndCheck(lax_fun, args_maker, rtol={np.float64: 1e-14},
                            atol={np.float64: 1e-14})

  @genNamedParametersNArgs(3)
  def testCauchyLogSf(self, shapes, dtypes):
    rng = jtu.rand_default(self.rng())
    scipy_fun = osp_stats.cauchy.logsf
    lax_fun = lsp_stats.cauchy.logsf

    def args_maker():
      x, loc, scale = map(rng, shapes, dtypes)
      # clipping to ensure that scale is not too low
      scale = np.clip(np.abs(scale), a_min=0.1, a_max=None).astype(scale.dtype)
      return [x, loc, scale]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                              tol=1e-4)
      self._CompileAndCheck(lax_fun, args_maker, rtol={np.float64: 1e-14},
                            atol={np.float64: 1e-14})

  @genNamedParametersNArgs(3)
  def testCauchySf(self, shapes, dtypes):
    rng = jtu.rand_default(self.rng())
    scipy_fun = osp_stats.cauchy.sf
    lax_fun = lsp_stats.cauchy.sf

    def args_maker():
      x, loc, scale = map(rng, shapes, dtypes)
      # clipping to ensure that scale is not too low
      scale = np.clip(np.abs(scale), a_min=0.1, a_max=None).astype(scale.dtype)
      return [x, loc, scale]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                              tol=1e-4)
      self._CompileAndCheck(lax_fun, args_maker, rtol={np.float64: 1e-14},
                            atol={np.float64: 1e-14})

  @genNamedParametersNArgs(3)
  def testCauchyIsf(self, shapes, dtypes):
    rng = jtu.rand_default(self.rng())
    scipy_fun = osp_stats.cauchy.isf
    lax_fun = lsp_stats.cauchy.isf

    def args_maker():
      q, loc, scale = map(rng, shapes, dtypes)
      # clipping to ensure that q is in desired range
      # since lax.tan and numpy.tan work different near divergence points
      q = np.clip(q, 5e-3, 1 - 5e-3).astype(q.dtype)
      # clipping to ensure that scale is not too low
      scale = np.clip(np.abs(scale), a_min=0.1, a_max=None).astype(scale.dtype)
      return [q, loc, scale]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                              tol=2e-4)
      self._CompileAndCheck(lax_fun, args_maker, rtol=3e-4)

  @genNamedParametersNArgs(3)
  def testCauchyPpf(self, shapes, dtypes):
    rng = jtu.rand_default(self.rng())
    scipy_fun = osp_stats.cauchy.ppf
    lax_fun = lsp_stats.cauchy.ppf

    def args_maker():
      q, loc, scale = map(rng, shapes, dtypes)
      # clipping to ensure that q is in desired
      # since lax.tan and numpy.tan work different near divergence points
      q = np.clip(q, 5e-3, 1 - 5e-3).astype(q.dtype)
      # clipping to ensure that scale is not too low
      scale = np.clip(np.abs(scale), a_min=0.1, a_max=None).astype(scale.dtype)
      return [q, loc, scale]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                              tol=2e-4)
      self._CompileAndCheck(lax_fun, args_maker, rtol=3e-4)

  @jtu.sample_product(fun=["ppf", "isf"], dtype=jtu.dtypes.floating)
  def testCauchyQuantileEdgeCases(self, fun, dtype):
    # Regression test for https://github.com/jax-ml/jax/issues/38318
    finfo = np.finfo(dtype)
    q = np.array(
      [0.0, -0.0, 0.5, 1.0, -0.1, 1.1, np.nan, finfo.tiny, 1 - finfo.epsneg],
      dtype,
    )
    scipy_fun = getattr(osp_stats.cauchy, fun)
    lax_fun = getattr(lsp_stats.cauchy, fun)
    self.assertAllClose(lax_fun(q), scipy_fun(q), check_dtypes=False, atol=0)

  @jtu.sample_product(fun=["ppf", "isf"], dtype=jtu.dtypes.floating)
  def testCauchyQuantileGrad(self, fun, dtype):
    lax_fun = getattr(lsp_stats.cauchy, fun)
    expected = dtype(np.pi if fun == "ppf" else -np.pi)
    self.assertAllClose(jax.grad(lax_fun)(dtype(0.5)), expected)

  @jtu.sample_product(fun=["cdf", "logcdf", "sf", "logsf"], dtype=jtu.dtypes.floating)
  def testCauchyCdfEdgeCases(self, fun, dtype):
    tail = 10 / np.finfo(dtype).eps
    x = np.array([-np.inf, -tail, -1.0, 0.0, 1.0, tail, np.inf, np.nan], dtype)
    scipy_fun = getattr(osp_stats.cauchy, fun)
    lax_fun = getattr(lsp_stats.cauchy, fun)
    rtol = {np.float32: 3e-4} if jtu.test_device_matches(["tpu"]) else None
    self.assertAllClose(
      lax_fun(x), scipy_fun(x.astype(np.float64)), check_dtypes=False, rtol=rtol, atol=0
    )
    self.assertTrue(np.isnan(lax_fun(dtype(0.5), scale=dtype(-1.0))))
    self.assertAllClose(
      jax.grad(lsp_stats.cauchy.logcdf)(dtype(0.0)), dtype(2 / np.pi)
    )

  @jtu.sample_product(
    shapes=[
      [x_shape, alpha_shape]
      for x_shape in one_and_two_dim_shapes
      for alpha_shape in [(x_shape[0],), (x_shape[0] + 1,)]
    ],
    dtypes=itertools.combinations_with_replacement(jtu.dtypes.floating, 2),
  )
  def testDirichletLogPdf(self, shapes, dtypes):
    rng = jtu.rand_positive(self.rng())

    def _normalize(x, alpha):
      x_norm = x.sum(0) + (0.0 if x.shape[0] == alpha.shape[0] else 0.1)
      return (x / x_norm).astype(x.dtype), alpha

    def lax_fun(x, alpha):
      return lsp_stats.dirichlet.logpdf(*_normalize(x, alpha))

    def scipy_fun(x, alpha):
      # scipy validates the x normalization using float64 arithmetic, so we must
      # cast x to float64 before normalization to ensure this passes.
      x, alpha = _normalize(x.astype('float64'), alpha)

      result = osp_stats.dirichlet.logpdf(x, alpha)
      # if x.shape is (N, 1), scipy flattens the output, while JAX returns arrays
      # of a consistent rank. This check ensures the results have the same shape.
      return result if x.ndim == 1 else np.atleast_1d(result)

    def args_maker():
      # Don't normalize here, because we want normalization to happen at 64-bit
      # precision in the scipy version.
      x, alpha = map(rng, shapes, dtypes)
      return x, alpha

    tol = {np.float32: 1E-3, np.float64: 1e-5}

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                              tol=tol)
      self._CompileAndCheck(lax_fun, args_maker, atol=tol, rtol=tol)

  @genNamedParametersNArgs(3)
  def testExponLogPdf(self, shapes, dtypes):
    rng = jtu.rand_positive(self.rng())
    scipy_fun = osp_stats.expon.logpdf
    lax_fun = lsp_stats.expon.logpdf

    def args_maker():
      x, loc, scale = map(rng, shapes, dtypes)
      return [x, loc, scale]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                              tol=1e-4)
      self._CompileAndCheck(lax_fun, args_maker)

  @genNamedParametersNArgs(3)
  def testExponLogCdf(self, shapes, dtypes):
    rng = jtu.rand_positive(self.rng())
    scipy_fun = osp_stats.expon.logcdf
    lax_fun = lsp_stats.expon.logcdf

    def args_maker():
      x, loc, scale = map(rng, shapes, dtypes)
      return [x, loc, scale]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(
        scipy_fun, lax_fun, args_maker, check_dtypes=False, tol=5e-4
      )
      self._CompileAndCheck(lax_fun, args_maker)

  @genNamedParametersNArgs(3)
  def testExponCdf(self, shapes, dtypes):
    rng = jtu.rand_positive(self.rng())
    scipy_fun = osp_stats.expon.cdf
    lax_fun = lsp_stats.expon.cdf

    def args_maker():
      x, loc, scale = map(rng, shapes, dtypes)
      return [x, loc, scale]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(
        scipy_fun, lax_fun, args_maker, check_dtypes=False, tol=5e-4
      )
      self._CompileAndCheck(lax_fun, args_maker)

  @genNamedParametersNArgs(3)
  def testExponSf(self, shapes, dtypes):
    rng = jtu.rand_positive(self.rng())
    scipy_fun = osp_stats.expon.sf
    lax_fun = lsp_stats.expon.sf

    def args_maker():
      x, loc, scale = map(rng, shapes, dtypes)
      return [x, loc, scale]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(
        scipy_fun, lax_fun, args_maker, check_dtypes=False, tol=5e-4
      )
      self._CompileAndCheck(lax_fun, args_maker)

  @genNamedParametersNArgs(3)
  def testExponLogSf(self, shapes, dtypes):
    rng = jtu.rand_positive(self.rng())
    scipy_fun = osp_stats.expon.logsf
    lax_fun = lsp_stats.expon.logsf

    def args_maker():
      x, loc, scale = map(rng, shapes, dtypes)
      return [x, loc, scale]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(
        scipy_fun, lax_fun, args_maker, check_dtypes=False, tol=5e-4
      )
      self._CompileAndCheck(lax_fun, args_maker)

  @genNamedParametersNArgs(3)
  def testExponPpf(self, shapes, dtypes):
    rng = jtu.rand_positive(self.rng())
    scipy_fun = osp_stats.expon.ppf
    lax_fun = lsp_stats.expon.ppf

    def args_maker():
      q, loc, scale = map(rng, shapes, dtypes)
      return [q, loc, scale]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(
        scipy_fun, lax_fun, args_maker, check_dtypes=False, tol=5e-4
      )
      self._CompileAndCheck(lax_fun, args_maker)

  def testExponPpfNonUnitScale(self):
    # Regression test for https://github.com/jax-ml/jax/issues/36757
    # Previously expon.ppf ignored ``scale`` and returned the unit-rate value.
    q = 0.5
    for scale in (0.5, 2.0, 10.0):
      for loc in (0.0, 1.5):
        self.assertAllClose(
          osp_stats.expon.ppf(q, loc=loc, scale=scale),
          lsp_stats.expon.ppf(q, loc=loc, scale=scale),
          atol=1e-6,
        )

  @jtu.sample_product(dtype=jtu.dtypes.floating)
  def testExponLogCdfSmallX(self, dtype):
    # Regression test for https://github.com/jax-ml/jax/issues/40965
    # Previously logcdf returned -inf once exp(-x) rounded to 1.
    x = np.array([-1.0, 1e-30, 1e-10, 1e-3, 1.0, 20.0], dtype=dtype)
    tol = {np.float32: 5e-4, np.float64: 1e-12}

    def args_maker():
      return [x, 0.0, 2.0]

    self._CheckAgainstNumpy(osp_stats.expon.logcdf, lsp_stats.expon.logcdf,
                            args_maker, check_dtypes=False, tol=tol)
    self._CompileAndCheck(lsp_stats.expon.logcdf, args_maker)
    grads = jax.vmap(jax.grad(lsp_stats.expon.logcdf))(x)
    self.assertAllClose(grads, np.where(x < 0, 0, 1 / np.expm1(x)),
                        check_dtypes=False, rtol=tol)

  @genNamedParametersNArgs(4)
  def testGammaLogPdf(self, shapes, dtypes):
    rng = jtu.rand_positive(self.rng())
    scipy_fun = osp_stats.gamma.logpdf
    lax_fun = lsp_stats.gamma.logpdf

    def args_maker():
      x, a, loc, scale = map(rng, shapes, dtypes)
      return [x, a, loc, scale]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                              tol=5e-4)
      self._CompileAndCheck(lax_fun, args_maker)

  def testGammaLogPdfZero(self):
    # Regression test for https://github.com/jax-ml/jax/issues/7256
    self.assertAllClose(
      osp_stats.gamma.pdf(0.0, 1.0), lsp_stats.gamma.pdf(0.0, 1.0), atol=1E-6)

  def testGammaDebugNans(self):
    # Regression test for https://github.com/jax-ml/jax/issues/24939
    with jax.debug_nans(True):
      self.assertAllClose(
          osp_stats.gamma.pdf(0.0, 1.0, 1.0), lsp_stats.gamma.pdf(0.0, 1.0, 1.0)
      )

  @genNamedParametersNArgs(4)
  def testGammaLogCdf(self, shapes, dtypes):
    rng = jtu.rand_positive(self.rng())
    scipy_fun = osp_stats.gamma.logcdf
    lax_fun = lsp_stats.gamma.logcdf

    def args_maker():
      x, a, loc, scale = map(rng, shapes, dtypes)
      x = np.clip(x, 0, None).astype(x.dtype)
      return [x, a, loc, scale]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                              tol=5e-4)
      self._CompileAndCheck(lax_fun, args_maker)

  @genNamedParametersNArgs(4)
  def testGammaLogSf(self, shapes, dtypes):
    rng = jtu.rand_positive(self.rng())
    scipy_fun = osp_stats.gamma.logsf
    lax_fun = lsp_stats.gamma.logsf

    def args_maker():
      x, a, loc, scale = map(rng, shapes, dtypes)
      return [x, a, loc, scale]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                              tol=5e-4)
      self._CompileAndCheck(lax_fun, args_maker)

  @genNamedParametersNArgs(4)
  def testGammaSf(self, shapes, dtypes):
    rng = jtu.rand_positive(self.rng())
    scipy_fun = osp_stats.gamma.sf
    lax_fun = lsp_stats.gamma.sf

    def args_maker():
      x, a, loc, scale = map(rng, shapes, dtypes)
      return [x, a, loc, scale]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                              tol=5e-4)
      self._CompileAndCheck(lax_fun, args_maker)

  @genNamedParametersNArgs(2)
  def testGenNormLogPdf(self, shapes, dtypes):
    rng = jtu.rand_default(self.rng())
    scipy_fun = osp_stats.gennorm.logpdf
    lax_fun = lsp_stats.gennorm.logpdf

    def args_maker():
      x, p = map(rng, shapes, dtypes)
      return [x, p]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                              tol=1e-4, rtol=1e-3)
      self._CompileAndCheck(lax_fun, args_maker)

  @genNamedParametersNArgs(2)
  def testGenNormCdf(self, shapes, dtypes):
    rng = jtu.rand_default(self.rng())
    scipy_fun = osp_stats.gennorm.cdf
    lax_fun = lsp_stats.gennorm.cdf

    def args_maker():
      x, p = map(rng, shapes, dtypes)
      return [x, p]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                              tol=1e-4, rtol=1e-3)
      self._CompileAndCheck(lax_fun, args_maker, atol={np.float32: 3e-5},
                            rtol={np.float32: 3e-5})

  @genNamedParametersNArgs(4)
  def testNBinomLogPmf(self, shapes, dtypes):
    rng = jtu.rand_positive(self.rng())
    scipy_fun = osp_stats.nbinom.logpmf
    lax_fun = lsp_stats.nbinom.logpmf

    def args_maker():
      k, n, logit, loc = map(rng, shapes, dtypes)
      k = np.floor(np.abs(k))
      n = np.ceil(np.abs(n))
      p = expit(logit)
      loc = np.floor(loc)
      return [k, n, p, loc]

    tol = {np.float32: 1e-6, np.float64: 1e-8}

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                              tol=5e-4)
      self._CompileAndCheck(lax_fun, args_maker, rtol=tol, atol=tol)

  def testNBinomLogPmfFractionalLoc(self):
    lax_fun = lsp_stats.nbinom.logpmf
    scipy_fun = osp_stats.nbinom.logpmf

    def args_maker():
      k = np.array([0.5, 1.0, 1.5, 2.0])
      n, p, loc = 5.0, 0.4, 0.5
      return [k, n, p, loc]

    self._CheckAgainstNumpy(
        scipy_fun, lax_fun, args_maker, check_dtypes=False, tol=5e-4
    )
    self._CompileAndCheck(lax_fun, args_maker)

  def testNBinomLogPmfFloat32Precision(self):
    # Regression test for https://github.com/jax-ml/jax/issues/42145
    # 1. Large n, small k (avoid gammaln(k + n) - gammaln(n) cancellation)
    k = jnp.array([0.0, 1.0, 2.0, 5.0, 100.0], dtype=jnp.float32)
    n = jnp.float32(1e6)
    p = jnp.float32(0.99999)
    expected = osp_stats.nbinom.logpmf(
        np.asarray(k, dtype=np.float64), float(n), float(p)
    )
    self.assertAllClose(
        lsp_stats.nbinom.logpmf(k, n, p),
        expected,
        check_dtypes=False,
        atol=1e-3,
        rtol=1e-4,
    )

    # 2. Large k, small n, small p (avoid gammaln(k + n) - gammaln(k + 1)
    # cancellation and 1 - p rounding in xlogy(k, 1 - p))
    k = jnp.array([1e5, 1e6, 5e6], dtype=jnp.float32)
    n = jnp.float32(5.0)
    p = jnp.float32(1e-6)
    expected = osp_stats.nbinom.logpmf(
        np.asarray(k, dtype=np.float64), float(n), float(p)
    )
    self.assertAllClose(
        lsp_stats.nbinom.logpmf(k, n, p),
        expected,
        check_dtypes=False,
        atol=1e-4,
        rtol=1e-4,
    )

    # 3. Very small p where float32(1 - p) loses precision
    k = jnp.float32(1e7)
    n = jnp.float32(1.0)
    p = jnp.float32(1e-7)
    expected = osp_stats.nbinom.logpmf(float(k), float(n), float(p))
    self.assertAllClose(
        lsp_stats.nbinom.logpmf(k, n, p),
        expected,
        check_dtypes=False,
        atol=1e-5,
        rtol=1e-5,
    )

    # 4. Gradients w.r.t. (n, p) at k = 0 are finite (no NaN from betaln(n, 0)
    # or log(0) in the unselected jnp.where branch).
    grad_fn = jax.grad(lsp_stats.nbinom.logpmf, argnums=(1, 2))
    dn, dp = grad_fn(jnp.float32(0.0), jnp.float32(5.0), jnp.float32(0.4))
    self.assertAllClose(dn, jnp.log(jnp.float32(0.4)), atol=1e-6, rtol=1e-6)
    self.assertAllClose(
        dp, jnp.float32(5.0) / jnp.float32(0.4), atol=1e-6, rtol=1e-6
    )

  @genNamedParametersNArgs(3)
  def testLaplaceLogPdf(self, shapes, dtypes):
    rng = jtu.rand_positive(self.rng())
    scipy_fun = osp_stats.laplace.logpdf
    lax_fun = lsp_stats.laplace.logpdf

    def args_maker():
      x, loc, scale = map(rng, shapes, dtypes)
      # clipping to ensure that scale is not too low
      scale = np.clip(scale, a_min=0.1, a_max=None).astype(scale.dtype)
      return [x, loc, scale]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                              tol=1e-4)
      self._CompileAndCheck(lax_fun, args_maker)

  @genNamedParametersNArgs(3)
  def testLaplaceCdf(self, shapes, dtypes):
    rng = jtu.rand_default(self.rng())
    scipy_fun = osp_stats.laplace.cdf
    lax_fun = lsp_stats.laplace.cdf

    def args_maker():
      x, loc, scale = map(rng, shapes, dtypes)
      # ensure that scale is not too low
      scale = np.clip(scale, a_min=0.1, a_max=None).astype(scale.dtype)
      return [x, loc, scale]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                              tol={np.float32: 1e-5, np.float64: 1e-6})
      self._CompileAndCheck(lax_fun, args_maker)

  def testLaplaceCdfGradInTails(self):
    # https://github.com/jax-ml/jax/issues/40966
    x = jnp.array([-1000., -1., 0., 1., 1000.])
    self.assertAllClose(lsp_stats.laplace.cdf(x), osp_stats.laplace.cdf(x),
                        check_dtypes=False)
    grad = jax.vmap(jax.grad(lsp_stats.laplace.cdf))(x)
    self.assertAllClose(grad, lsp_stats.laplace.pdf(x))

  @genNamedParametersNArgs(3)
  def testLogisticCdf(self, shapes, dtypes):
    rng = jtu.rand_default(self.rng())
    scipy_fun = osp_stats.logistic.cdf
    lax_fun = lsp_stats.logistic.cdf

    def args_maker():
      x, loc, scale = map(rng, shapes, dtypes)
      # ensure that scale is not too low
      scale = np.clip(scale, a_min=0.1, a_max=None).astype(scale.dtype)
      return [x, loc, scale]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                              tol=3e-5)
      self._CompileAndCheck(lax_fun, args_maker)

  @genNamedParametersNArgs(3)
  def testLogisticLogpdf(self, shapes, dtypes):
    rng = jtu.rand_default(self.rng())
    scipy_fun = osp_stats.logistic.logpdf
    lax_fun = lsp_stats.logistic.logpdf

    def args_maker():
      x, loc, scale = map(rng, shapes, dtypes)
      # ensure that scale is not too low
      scale = np.clip(scale, a_min=0.1, a_max=None).astype(scale.dtype)
      return [x, loc, scale]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                              tol=1e-3)
      self._CompileAndCheck(lax_fun, args_maker)

  def testLogisticLogpdfOverflow(self):
    # Regression test for https://github.com/jax-ml/jax/issues/10219
    self.assertAllClose(
      np.array([-100, -100], np.float32),
      lsp_stats.logistic.logpdf(np.array([-100, 100], np.float32)),
      check_dtypes=False)

  @genNamedParametersNArgs(3)
  def testLogisticPpf(self, shapes, dtypes):
    rng = jtu.rand_default(self.rng())
    scipy_fun = osp_stats.logistic.ppf
    lax_fun = lsp_stats.logistic.ppf

    def args_maker():
      x, loc, scale = map(rng, shapes, dtypes)
      # ensure that scale is not too low
      scale = np.clip(scale, a_min=0.1, a_max=None).astype(scale.dtype)
      return [x, loc, scale]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                              atol=1e-3, rtol=1e-3)
      self._CompileAndCheck(lax_fun, args_maker, rtol=3e-4)

  @genNamedParametersNArgs(3)
  def testLogisticSf(self, shapes, dtypes):
    rng = jtu.rand_default(self.rng())
    scipy_fun = osp_stats.logistic.sf
    lax_fun = lsp_stats.logistic.sf

    def args_maker():
      x, loc, scale = map(rng, shapes, dtypes)
      # ensure that scale is not too low
      scale = np.clip(scale, a_min=0.1, a_max=None).astype(scale.dtype)
      return [x, loc, scale]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                              tol=2e-5)
      self._CompileAndCheck(lax_fun, args_maker)

  @genNamedParametersNArgs(3)
  def testLogisticIsf(self, shapes, dtypes):
    rng = jtu.rand_default(self.rng())
    scipy_fun = osp_stats.logistic.isf
    lax_fun = lsp_stats.logistic.isf

    def args_maker():
      x, loc, scale = map(rng, shapes, dtypes)
      # ensure that scale is not too low
      scale = np.clip(scale, a_min=0.1, a_max=None).astype(scale.dtype)
      return [x, loc, scale]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                              tol=1e-4)
      self._CompileAndCheck(lax_fun, args_maker, rtol=3e-4)

  @genNamedParametersNArgs(3)
  def testNormLogPdf(self, shapes, dtypes):
    rng = jtu.rand_default(self.rng())
    scipy_fun = osp_stats.norm.logpdf
    lax_fun = lsp_stats.norm.logpdf

    def args_maker():
      x, loc, scale = map(rng, shapes, dtypes)
      # clipping to ensure that scale is not too low
      scale = np.clip(np.abs(scale), a_min=0.1, a_max=None).astype(scale.dtype)
      return [x, loc, scale]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                              tol=1e-3)
      self._CompileAndCheck(lax_fun, args_maker)

  @genNamedParametersNArgs(3)
  def testNormLogCdf(self, shapes, dtypes):
    rng = jtu.rand_default(self.rng())
    scipy_fun = osp_stats.norm.logcdf
    lax_fun = lsp_stats.norm.logcdf

    def args_maker():
      x, loc, scale = map(rng, shapes, dtypes)
      # clipping to ensure that scale is not too low
      scale = np.clip(np.abs(scale), a_min=0.1, a_max=None).astype(scale.dtype)
      return [x, loc, scale]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                              tol=1e-4)
      self._CompileAndCheck(lax_fun, args_maker)

  @genNamedParametersNArgs(3)
  def testNormCdf(self, shapes, dtypes):
    rng = jtu.rand_default(self.rng())
    scipy_fun = osp_stats.norm.cdf
    lax_fun = lsp_stats.norm.cdf

    def args_maker():
      x, loc, scale = map(rng, shapes, dtypes)
      # clipping to ensure that scale is not too low
      scale = np.clip(np.abs(scale), a_min=0.1, a_max=None).astype(scale.dtype)
      return [x, loc, scale]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                              tol=1e-6)
      self._CompileAndCheck(lax_fun, args_maker)

  @genNamedParametersNArgs(3)
  def testNormLogSf(self, shapes, dtypes):
    rng = jtu.rand_default(self.rng())
    scipy_fun = osp_stats.norm.logsf
    lax_fun = lsp_stats.norm.logsf

    def args_maker():
      x, loc, scale = map(rng, shapes, dtypes)
      # clipping to ensure that scale is not too low
      scale = np.clip(np.abs(scale), a_min=0.1, a_max=None).astype(scale.dtype)
      return [x, loc, scale]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                              tol=1e-4)
      self._CompileAndCheck(lax_fun, args_maker)

  @genNamedParametersNArgs(3)
  def testNormSf(self, shapes, dtypes):
    rng = jtu.rand_default(self.rng())
    scipy_fun = osp_stats.norm.sf
    lax_fun = lsp_stats.norm.sf

    def args_maker():
      x, loc, scale = map(rng, shapes, dtypes)
      # clipping to ensure that scale is not too low
      scale = np.clip(np.abs(scale), a_min=0.1, a_max=None).astype(scale.dtype)
      return [x, loc, scale]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                              tol=1e-6)
      self._CompileAndCheck(lax_fun, args_maker)

  def testNormSfNearZero(self):
    # Regression test for https://github.com/jax-ml/jax/issues/17199
    value = np.array(10, np.float32)
    self.assertAllClose(osp_stats.norm.sf(value).astype('float32'),
                        lsp_stats.norm.sf(value),
                        atol=0, rtol=1E-5)

  @genNamedParametersNArgs(3)
  def testNormPpf(self, shapes, dtypes):
    rng = jtu.rand_default(self.rng())
    scipy_fun = osp_stats.norm.ppf
    lax_fun = lsp_stats.norm.ppf

    def args_maker():
      q, loc, scale = map(rng, shapes, dtypes)
      # ensure probability is between 0 and 1:
      q = np.clip(np.abs(q / 3), a_min=None, a_max=1).astype(q.dtype)
      # clipping to ensure that scale is not too low
      scale = np.clip(np.abs(scale), a_min=0.1, a_max=None).astype(scale.dtype)
      return [q, loc, scale]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, tol=1e-4)
      self._CompileAndCheck(lax_fun, args_maker, rtol=3e-4)

  @genNamedParametersNArgs(3)
  def testNormIsf(self, shapes, dtypes):
    rng = jtu.rand_default(self.rng())
    scipy_fun = osp_stats.norm.isf
    lax_fun = lsp_stats.norm.isf

    def args_maker():
      q, loc, scale = map(rng, shapes, dtypes)
      # ensure probability is between 0 and 1:
      q = np.clip(np.abs(q / 3), a_min=None, a_max=1).astype(q.dtype)
      # clipping to ensure that scale is not too low
      scale = np.clip(np.abs(scale), a_min=0.1, a_max=None).astype(scale.dtype)
      return [q, loc, scale]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, tol=1e-4)
      self._CompileAndCheck(lax_fun, args_maker, rtol=3e-4, atol=3e-4)

  @jtu.sample_product(dtype=jtu.dtypes.floating)
  def testNormIsfExtremeTails(self, dtype):
    if dtype == np.float32:
      quantiles = np.array([1e-5, 1e-10, 1e-15, 1e-20, 1e-30], dtype=dtype)
    else:
      quantiles = np.array(
        [1e-10, 1e-16, 1e-17, 1e-20, 1e-50, 1e-100], dtype=dtype
      )

    def args_maker():
      return quantiles, 3.5, 2.0

    self._CheckAgainstNumpy(osp_stats.norm.isf, lsp_stats.norm.isf, args_maker, tol=1e-4)
    self._CompileAndCheck(lsp_stats.norm.isf, args_maker, rtol=3e-4, atol=3e-4)

  @genNamedParametersNArgs(5)
  def testTruncnormLogPdf(self, shapes, dtypes):
    rng = jtu.rand_default(self.rng())
    scipy_fun = osp_stats.truncnorm.logpdf
    lax_fun = lsp_stats.truncnorm.logpdf

    def args_maker():
      x, a, b, loc, scale = map(rng, shapes, dtypes)

      # clipping to ensure that scale is not too low
      scale = np.clip(np.abs(scale), a_min=0.1, a_max=None).astype(scale.dtype)
      return [x, a, b, loc, scale]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                              tol=1e-3)

  @genNamedParametersNArgs(5)
  def testTruncnormPdf(self, shapes, dtypes):
    rng = jtu.rand_default(self.rng())
    scipy_fun = osp_stats.truncnorm.pdf
    lax_fun = lsp_stats.truncnorm.pdf

    def args_maker():
      x, a, b, loc, scale = map(rng, shapes, dtypes)

      # clipping to ensure that scale is not too low
      scale = np.clip(np.abs(scale), a_min=0.1, a_max=None).astype(scale.dtype)
      return [x, a, b, loc, scale]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                              tol=1e-3)

  @genNamedParametersNArgs(5)
  def testTruncnormLogCdf(self, shapes, dtypes):
    rng = jtu.rand_default(self.rng())
    scipy_fun = osp_stats.truncnorm.logcdf
    lax_fun = lsp_stats.truncnorm.logcdf

    def args_maker():
      x, a, b, loc, scale = map(rng, shapes, dtypes)

      # clipping to ensure that scale is not too low
      scale = np.clip(np.abs(scale), a_min=0.1, a_max=None).astype(scale.dtype)
      return [x, a, b, loc, scale]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                              tol=1e-3)

  @genNamedParametersNArgs(5)
  def testTruncnormCdf(self, shapes, dtypes):
    rng = jtu.rand_default(self.rng())
    scipy_fun = osp_stats.truncnorm.cdf
    lax_fun = lsp_stats.truncnorm.cdf

    def args_maker():
      x, a, b, loc, scale = map(rng, shapes, dtypes)

      # clipping to ensure that scale is not too low
      scale = np.clip(np.abs(scale), a_min=0.1, a_max=None).astype(scale.dtype)
      return [x, a, b, loc, scale]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                              tol=1e-3)

  @genNamedParametersNArgs(5)
  def testTruncnormLogSf(self, shapes, dtypes):
    rng = jtu.rand_default(self.rng())
    scipy_fun = osp_stats.truncnorm.logsf
    lax_fun = lsp_stats.truncnorm.logsf

    def args_maker():
      x, a, b, loc, scale = map(rng, shapes, dtypes)

      # clipping to ensure that scale is not too low
      scale = np.clip(np.abs(scale), a_min=0.1, a_max=None).astype(scale.dtype)
      return [x, a, b, loc, scale]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                              tol=1e-3)

  @genNamedParametersNArgs(5)
  def testTruncnormSf(self, shapes, dtypes):
    rng = jtu.rand_default(self.rng())
    scipy_fun = osp_stats.truncnorm.sf
    lax_fun = lsp_stats.truncnorm.sf

    def args_maker():
      x, a, b, loc, scale = map(rng, shapes, dtypes)

      # clipping to ensure that scale is not too low
      scale = np.clip(np.abs(scale), a_min=0.1, a_max=None).astype(scale.dtype)
      return [x, a, b, loc, scale]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                              tol=1e-3)

  def _check_truncnorm_low_prec(self, fun, uab, dtype):
    fn = getattr(lsp_truncnorm, fun)
    u, a, b = jnp.asarray(uab, dtype=dtype).T
    out = fn(u, a, b)
    self.assertEqual(out.dtype, dtype)
    self.assertTrue(np.all(np.isfinite(out)))
    if jnp.finfo(dtype).bits < 32:
      ref = fn(*[v.astype(np.float32) for v in (u, a, b)])
      self.assertAllClose(out, ref.astype(dtype), rtol=2e-2, atol=2e-2)

  def _check_truncnorm_grads_at(self, fun, args, dtype):
    # Check second derivatives (float64 only) in forward mode alone, since each
    # second-order differentiation mode pair compiles a large separate kernel.
    is_f32 = jnp.finfo(dtype).bits <= 32
    tol = 3e-2 if is_f32 else 1e-5
    kwargs = dict(eps=1e-3 if is_f32 else 1e-5, atol=tol, rtol=tol)
    fn = getattr(lsp_truncnorm, fun)
    jtu.check_grads(fn, args, 1 if is_f32 else 2, modes=("fwd",), **kwargs)
    jtu.check_grads(fn, args, 1, modes=("rev",), **kwargs)

  def _check_truncnorm_grads(self, fun, uab, dtype, *, standardized_u=False):
    u, a, b = jnp.asarray(np.array(uab, dtype=dtype)).T
    loc, scale = jnp.array(0.5, dtype=dtype), jnp.array(1.5, dtype=dtype)
    if standardized_u:
      u = loc + scale * u
    self._check_truncnorm_grads_at(fun, (u, a, b, loc, scale), dtype)

  def _check_truncnorm_edge_grads(
      self, fun, cases, dtype, *, standardized_u=False
  ):
    u, a, b = jnp.asarray(np.array(cases, dtype=dtype)).T
    loc, scale = jnp.array(0.5, dtype=dtype), jnp.array(1.5, dtype=dtype)
    if standardized_u:
      u = loc + scale * u
    loss = lambda args: jnp.sum(getattr(lsp_truncnorm, fun)(*args))
    grads = jax.grad(loss)((u, a, b, loc, scale))
    for i, g in enumerate(grads):
      self.assertTrue(np.all(np.isfinite(g)), f"non-finite grad[{i}]: {g}")
    return grads

  @jtu.sample_product(
    fun=["logpdf", "pdf", "cdf", "sf", "logcdf", "logsf", "ppf", "isf"],
    dtype=jtu.dtypes.floating,
  )
  def testTruncnormNanPropagation(self, fun, dtype):
    # https://github.com/jax-ml/jax/issues/38606: NaN in any argument -> NaN.
    x = np.array([np.nan, 3, -3, 0.5, 0.5, 0.5], dtype)
    q = np.array([np.nan, 0.5, 0.2, 0.5, 0.5, 0.5], dtype)
    u = q if fun in ("ppf", "isf") else x
    a = np.array([-1, np.nan, -1, -1, -1, -1], dtype)
    b = np.array([2, 2, np.nan, 2, 2, 2], dtype)
    loc = np.array([0, 0, 0, np.nan, 0, 0], dtype)
    scale = np.array([1, 1, 1, 1, np.nan, 1], dtype)
    self._CheckAgainstNumpy(getattr(osp_stats.truncnorm, fun),
                            getattr(lsp_stats.truncnorm, fun),
                            lambda: [u, a, b, loc, scale],
                            check_dtypes=False, tol=1e-3)
    if fun in ("ppf", "isf"):
      # When z is +-inf, loc = nan and opposite-sign loc = +-inf must produce
      # nan (while same-sign loc = +-inf stays +-inf), matching SciPy.
      inf = np.inf
      q_inf = np.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0], dtype)
      if fun == "isf":
        q_inf = 1.0 - q_inf
      a_inf = np.array([-inf, -1.0, -inf, -1.0, -inf, -1.0], dtype)
      b_inf = np.array([1.0, inf, 1.0, inf, 1.0, inf], dtype)
      loc_inf = np.array([np.nan, np.nan, inf, -inf, -inf, inf], dtype)
      scale_inf = np.ones(6, dtype)
      with np.errstate(invalid="ignore"):
        self._CheckAgainstNumpy(
            getattr(osp_stats.truncnorm, fun),
            getattr(lsp_stats.truncnorm, fun),
            lambda: [q_inf, a_inf, b_inf, loc_inf, scale_inf],
            check_dtypes=False,
        )

  @jtu.sample_product(
      fun=["logpdf", "pdf", "cdf", "sf", "logcdf", "logsf", "ppf", "isf"],
      dtype=jtu.dtypes.floating,
  )
  def testTruncnormInvalidParams(self, fun, dtype):
    u = np.array([0.5, 0.5, 0.5, 0.5], dtype)
    a = np.array([2.0, 3.0, -1.0, -1.0], dtype)
    b = np.array([2.0, 1.0, 2.0, 2.0], dtype)
    loc = np.zeros(4, dtype)
    scale = np.array([1.0, 1.0, 0.0, -1.0], dtype)
    with np.errstate(divide="ignore"):
      self._CheckAgainstNumpy(
          getattr(osp_truncnorm, fun),
          getattr(lsp_truncnorm, fun),
          lambda: [u, a, b, loc, scale],
          check_dtypes=False,
      )

  @jtu.sample_product(dtype=jtu.dtypes.floating)
  def testTruncnormExtremeTail(self, dtype):
    # For large `a` (1000, offset = 2^-10), the truncated normal on `[a, b]`
    # approaches a shifted Exp(rate=a), so logpdf is roughly log(a) - a * offset
    # and the CDF is roughly 1 - exp(-a * offset).
    offset = 2.0**-10
    a, b, x = dtype(1000.0), dtype(1002.0), dtype(1000.0 + offset)
    rate_offset = 1000.0 * offset
    expected_logpdf = dtype(np.log(1000.0) - rate_offset)
    expected_cdf = dtype(-np.expm1(-rate_offset))
    self.assertAllClose(
        lsp_truncnorm.logpdf(x, a, b), expected_logpdf, rtol=1e-4
    )
    self.assertAllClose(lsp_truncnorm.cdf(x, a, b), expected_cdf, rtol=1e-4)

    # Near-fmax tails (both in [0.1 * fmax, 0.2 * fmax] and above 0.2 * fmax
    # where plain erfcx flushes on FTZ CPU/TPU) and tiny normal widths where
    # 0.5 * (b - a) flushes on FTZ hardware.
    fmax = float(jnp.finfo(dtype).max)
    tiny = float(jnp.finfo(dtype).tiny)
    for frac in (0.15, 0.6):
      a_tail = dtype(frac * fmax)
      self.assertAllClose(
          lsp_truncnorm.logpdf(a_tail, a_tail, dtype(np.inf)),
          dtype(np.log(frac * fmax)),
          rtol=1e-5,
      )
      self.assertAllClose(
          lsp_truncnorm.pdf(a_tail, a_tail, dtype(np.inf)), a_tail, rtol=1e-5
      )
      self.assertAllClose(
          lsp_truncnorm.cdf(dtype(1.2 * frac * fmax), a_tail, dtype(np.inf)),
          dtype(1.0),
      )
    # 2/3 (cdf) and 1/3 (sf) with IEEE subnormals (GPU); 1.0 and 0.0 on FTZ
    # hardware (CPU/TPU) where subnormal b - z flushes to 0.
    for x_c, a_c, b_c in (
        (tiny, 0.0, 1.5 * tiny),
        (11.0 * tiny, 10.0 * tiny, 11.5 * tiny),
    ):
      cdf_val = float(lsp_truncnorm.cdf(dtype(x_c), dtype(a_c), dtype(b_c)))
      sf_val = float(lsp_truncnorm.sf(dtype(x_c), dtype(a_c), dtype(b_c)))
      self.assertGreater(cdf_val, 0.6)
      self.assertLess(sf_val, 0.4)

  @jtu.sample_product(dtype=jtu.dtypes.all_floating)
  def testTruncnormTinyScale(self, dtype):
    # A positive scale whose square underflows must still yield a finite logpdf.
    tiny_scale = dtype(float(jnp.finfo(dtype).tiny) * 4.0)
    logpdf = lsp_truncnorm.logpdf(0.0, -1.0, 1.0, 0.0, tiny_scale)
    self.assertEqual(logpdf.dtype, dtype)
    self.assertTrue(np.isfinite(logpdf))

  @jtu.sample_product(
      fun=["logpdf", "pdf", "logcdf", "cdf", "logsf", "sf", "ppf", "isf"],
      dtype=jtu.dtypes.all_floating,
  )
  def testTruncnormLowPrecisionDtypes(self, fun, dtype):
    # Outer product of central/tail/wide intervals with interior fractions or
    # quantiles.
    ab = [(0.5, 0.6), (5.0, 7.0), (-1.0, 20.0)]
    if fun in ("ppf", "isf"):
      uab = [(q, a, b) for q in (0.25, 0.75) for a, b in ab]
    else:
      uab = [(a + t * (b - a), a, b) for t in (0.25, 0.5, 0.75) for a, b in ab]
    self._check_truncnorm_low_prec(fun, uab, dtype)

  @jtu.sample_product(
      fun=["logpdf", "pdf", "logcdf", "cdf", "logsf", "sf", "ppf", "isf"],
      dtype=jtu.dtypes.floating,
  )
  def testTruncnormGradients(self, fun, dtype):
    # Outer product of central, narrow, and tail intervals with interior
    # fractions or quantiles.
    ab = [(-1.0, 1.0), (1.2, 1.4), (0.5, 0.65), (6.0, 8.0)]
    is_quantile = fun in ("ppf", "isf")
    if is_quantile:
      uab = [(q, a, b) for q in (0.25, 0.7) for a, b in ab]
    else:
      uab = [(a + t * (b - a), a, b) for t in (0.25, 0.6) for a, b in ab]
    self._check_truncnorm_grads(
        fun, uab, dtype, standardized_u=not is_quantile
    )

  @jtu.sample_product(
      fun=["logpdf", "cdf", "ppf"],
      dtype=jtu.dtypes.floating,
  )
  def testTruncnormBroadcastGradients(self, fun, dtype):
    is_f32 = jnp.finfo(dtype).bits <= 32
    u = jnp.array([[0.25], [0.7]], dtype=dtype)
    a = jnp.array([[-1.5, -0.5]], dtype=dtype)
    b = jnp.array(2.5, dtype=dtype)
    loc, scale = jnp.array(0.5, dtype=dtype), jnp.array(1.5, dtype=dtype)
    tol = 1e-5 if is_f32 else 1e-12
    fn = getattr(lsp_truncnorm, fun)
    grad_fn = jax.jit(jax.grad(lambda *xs: jnp.sum(fn(*xs)), (0, 1, 2, 3, 4)))
    with jax.numpy_rank_promotion("raise"):
      actual = grad_fn(u, a, b, loc, scale)
    bcast = jnp.broadcast_arrays(u, a, b, loc, scale)
    gu, ga, gb, gloc, gscale = grad_fn(*bcast)
    expected = (
        jnp.sum(gu, axis=1, keepdims=True),
        jnp.sum(ga, axis=0, keepdims=True),
        jnp.sum(gb),
        jnp.sum(gloc),
        jnp.sum(gscale),
    )
    self.assertAllClose(actual, expected, atol=tol, rtol=tol)

  @jtu.sample_product(
      fun=["logpdf", "pdf", "logcdf", "cdf", "logsf", "sf"],
      dtype=jtu.dtypes.floating,
  )
  def testTruncnormEdgeGradients(self, fun, dtype):
    # Standardized `(z, a, b)` edge cases: gradients must stay finite with
    # infinite bounds, out-of-support `z`, and deep tails (returning zero
    # gradients outside the support and when the bounds overflow).
    inf = np.inf
    fmax = float(jnp.finfo(dtype).max)
    tiny = float(jnp.finfo(dtype).tiny)
    huge = 2.0 * float(np.sqrt(fmax))
    outside_xs = (-inf, -20.0, -5.0, -1.0, 1.0, 5.0, 20.0, inf)
    outside_ab = (
        (-1.0, 2.0), (2.0, inf), (-inf, -2.0), (-10.0, 2.0), (-2.0, 10.0)
    )
    outside_cases = [
        (x, a, b) for x in outside_xs for a, b in outside_ab if x < a or x > b
    ]
    inside_ab = ((-1.0, 1.0), (-inf, 2.0), (-inf, inf))
    inside_cases = [(x, a, b) for x in (-0.5, 0.0) for a, b in inside_ab]
    inside_cases.extend([(3.0, 2.0, inf), (100.0, 0.0, inf)])
    zero_cases = [(0.0, huge, inf)]
    if fun == "pdf":
      # Keep 0.5 + 1.5 * u < fmax under standardized_u scaling (scale = 1.5).
      zero_cases.extend([
          (100.0, 0.0, inf),
          (0.5 * fmax, 0.3 * fmax, inf),
      ])

    cases = [*outside_cases, *inside_cases, *zero_cases]
    grads = self._check_truncnorm_edge_grads(
        fun, cases, dtype, standardized_u=True
    )
    num_outside = len(outside_cases)
    for g in grads[:3]:
      self.assertArraysEqual(
          g[:num_outside], jnp.zeros(num_outside, dtype=dtype)
      )
    # All five parameter gradients vanish when every element is out of support
    # or its PDF underflows to zero.
    zero_grads = self._check_truncnorm_edge_grads(
        fun, zero_cases, dtype, standardized_u=True
    )
    for g in zero_grads:
      self.assertArraysEqual(g, jnp.zeros_like(g))

    # Out-of-support lanes where `(x - loc) / scale` or `interior / scale`
    # overflows must not contaminate reverse-mode `grad` w.r.t. `scale`.
    fn = getattr(lsp_truncnorm, fun)
    grad_all = jax.jit(jax.grad(lambda *xs: jnp.sum(fn(*xs)), (0, 1, 2, 3, 4)))
    small_scale = float(np.sqrt(tiny))
    overflow_z_args = (
        jnp.array([1.0 / small_scale, 1e-3 * small_scale], dtype=dtype),
        jnp.array([-1.0, 0.0], dtype=dtype),
        jnp.array([1.0, 1e-6], dtype=dtype),
        jnp.zeros((), dtype=dtype),
        jnp.asarray(1e-6 * small_scale, dtype=dtype),
    )
    for g in grad_all(*overflow_z_args):
      self.assertArraysEqual(g, jnp.zeros_like(g))
    # At x == loc (z == 0) with tiny normal scale, d/d(scale) is -1 / scale for
    # logpdf and 0 (not 0 * inf = NaN when d/dz / scale overflows) for the
    # remaining functions; out-of-support lanes on ultra-narrow intervals also
    # have zero gradients w.r.t. all parameters.
    at_loc_grad_scale = jax.jit(jax.grad(fn, argnums=4))(
        dtype(1.0), dtype(-0.01), dtype(0.01), dtype(1.0), dtype(2.0 * tiny)
    )
    if fun == "logpdf":
      self.assertAllClose(
          at_loc_grad_scale, dtype(-1.0 / (2.0 * tiny)), rtol=1e-5
      )
    else:
      self.assertArraysEqual(at_loc_grad_scale, dtype(0.0))
    narrow_outside = (
        dtype(1.0),
        dtype(tiny),
        dtype(1.0625 * tiny),
        dtype(0.0),
        dtype(1.0),
    )
    for g in grad_all(*narrow_outside):
      self.assertArraysEqual(g, jnp.zeros_like(g))
    if jtu.device_under_test() == "gpu":
      sub_width_outside = (
          dtype(1.0),
          dtype(0.0),
          dtype(0.01 * tiny),
          dtype(0.0),
          dtype(1.0),
      )
      for g in grad_all(*sub_width_outside):
        self.assertArraysEqual(g, jnp.zeros_like(g))
    if dtype == np.float32 and fun in ("cdf", "sf", "logcdf", "logsf"):
      # Interior point within 2^-64 of b on a narrow normal interval: partials
      # must remain finite without intermediate coefficient overflow.
      narrow_interior = (
          dtype(5.409872e-19),
          dtype(1.0056654e-19),
          dtype(5.446321e-19),
          dtype(0.0),
          dtype(1.0),
      )
      for g in grad_all(*narrow_interior):
        self.assertTrue(bool(jnp.isfinite(g)))
    if fun == "pdf":
      # Unscaled near-fmax interior underflow (phawkins's pdf(3e38, 2e38, inf)).
      near_fmax_underflow = (
          dtype(0.9 * fmax),
          dtype(0.6 * fmax),
          dtype(inf),
          dtype(0.0),
          dtype(1.0),
      )
      self.assertEqual(float(fn(*near_fmax_underflow)), 0.0)
      for g in grad_all(*near_fmax_underflow):
        self.assertArraysEqual(g, jnp.zeros_like(g))
      # Finite interior std_pdf(0.1) ~= 500 overflowing after dividing by tiny
      # normal scale (100 * tiny): all five gradients must be zero, not NaN.
      tiny_scale_ovf = (
          dtype(10.0 * tiny),
          dtype(0.099),
          dtype(0.101),
          dtype(0.0),
          dtype(100.0 * tiny),
      )
      self.assertEqual(float(fn(*tiny_scale_ovf)), np.inf)
      for g in grad_all(*tiny_scale_ovf):
        self.assertArraysEqual(g, jnp.zeros_like(g))
      # Normal endpoints (tiny < x < b) whose 2^-4 * tiny width overflows pdf
      # to +inf on both IEEE (GPU) and FTZ (CPU/TPU) backends; gradients w.r.t.
      # (x, a, b) must be zero rather than NaN.
      ovf_x, ovf_a, ovf_b = map(dtype, (1.03125 * tiny, tiny, 1.0625 * tiny))
      self.assertEqual(float(lsp_truncnorm.pdf(ovf_x, ovf_a, ovf_b)), np.inf)
      pdf_grad_ab = jax.jit(jax.grad(lsp_truncnorm.pdf, argnums=(0, 1, 2)))
      for g in pdf_grad_ab(ovf_x, ovf_a, ovf_b):
        self.assertArraysEqual(g, jnp.zeros_like(g))

  @genNamedParametersNArgs(5, fun=["ppf", "isf"])
  def testTruncnormQuantiles(self, fun, shapes, dtypes):
    rng_q = jtu.rand_uniform(self.rng(), low=0.01, high=0.99)
    rng = jtu.rand_default(self.rng())
    scipy_fun = getattr(osp_truncnorm, fun)
    lax_fun = getattr(lsp_truncnorm, fun)

    def args_maker():
      q = rng_q(shapes[0], dtypes[0])
      a, b, loc, scale = map(rng, shapes[1:], dtypes[1:])
      scale = np.clip(np.abs(scale), a_min=0.1, a_max=None).astype(scale.dtype)
      return [q, a, b, loc, scale]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(
          scipy_fun, lax_fun, args_maker, check_dtypes=False, tol=1e-3
      )

  @jtu.sample_product(
      [dict(fun="ppf", inv="cdf"), dict(fun="isf", inv="sf")],
      dtype=jtu.dtypes.floating,
  )
  def testTruncnormQuantileNarrowAndTail(self, fun, inv, dtype):
    is_f32 = jnp.finfo(dtype).bits <= 32
    eps = float(jnp.finfo(dtype).eps)
    # Narrow enough (around sqrt(eps)) to cancel in naive CDF subtraction while
    # still wide enough to roundtrip cleanly.
    width = 1e-4 if is_f32 else 1e-8
    # Far enough into the tail that 1 - Phi(a) rounds to zero (about 5.4 in
    # float32, 8.3 in float64) so tail-scaled erfcx runs; 25 also probes deep
    # float64 tails.
    tail_a = 8.0 if is_f32 else 25.0
    qs = (0.1, 0.25, 0.5, 0.75, 0.9)
    ab = (
        (1.2, 1.2 + width),
        (tail_a, tail_a + 2.0),
        (-tail_a - 2.0, -tail_a),
        (-np.inf, -3.0),
        (2.0, np.inf),
    )
    rows = [(q, a, b) for q in qs for a, b in ab]
    q, a, b = np.array(rows, dtype=dtype).T
    loc, scale = dtype(0.5), dtype(1.5)

    x = getattr(lsp_truncnorm, fun)(q, a, b, loc, scale)
    expected = getattr(osp_truncnorm, fun)(q, a, b, loc, scale).astype(dtype)
    tol = 1e-5 if is_f32 else 1e-12
    self.assertAllClose(x, expected, rtol=tol, atol=tol)

    # Rounding x by 1 ULP on [1.2, 1.2 + width] shifts the CDF and survival
    # function by ulp(x) / (scale * width) = O(eps / width).
    roundtrip_tol = 5.0 * eps / width
    q_roundtrip = getattr(lsp_truncnorm, inv)(x, a, b, loc, scale)
    self.assertAllClose(q_roundtrip, q, rtol=roundtrip_tol, atol=roundtrip_tol)

  @jtu.sample_product(dtype=jtu.dtypes.floating)
  def testTruncnormQuantileUltraNarrow(self, dtype):
    # On [0, tiny_width] with tiny_width much smaller than eps,
    # Phi(tiny_width) - Phi(0) falls below 1 ULP of Phi(0) = 0.5, yet ppf must
    # still resolve z to roughly q * tiny_width.
    eps = float(jnp.finfo(dtype).eps)
    tol = 100.0 * eps
    tiny_width = dtype(0.01 * eps)
    q = np.array([0.1, 0.25, 0.75, 0.9], dtype=dtype)
    z = lsp_truncnorm.ppf(q, dtype(0.0), tiny_width)
    self.assertAllClose(z / tiny_width, q, rtol=tol, atol=tol)
    self.assertAllClose(
        lsp_truncnorm.cdf(z, dtype(0.0), tiny_width), q, rtol=tol, atol=tol
    )

  @jtu.sample_product(fun=["ppf", "isf"], dtype=jtu.dtypes.floating)
  def testTruncnormQuantileEdges(self, fun, dtype):
    q = np.array([-0.1, 0.0, 1.0, 1.1], dtype)
    self.assertAllClose(
        getattr(lsp_truncnorm, fun)(q, -1.0, 2.0, 0.5, 1.5),
        getattr(osp_truncnorm, fun)(q, -1.0, 2.0, 0.5, 1.5),
        check_dtypes=False,
        atol=0,
    )

  @jtu.sample_product(fun=["ppf", "isf"], dtype=jtu.dtypes.floating)
  def testTruncnormQuantileOverflowingBounds(self, fun, dtype):
    # When |a| exceeds sqrt(fmax), a^2 overflows; quantiles for 0 < q < 1
    # collapse onto the finite bound instead of returning +-inf.
    fmax = float(jnp.finfo(dtype).max)
    huge = dtype(2.0 * np.sqrt(fmax))
    half, inf = dtype(0.5), dtype(np.inf)
    lax_fun = getattr(lsp_truncnorm, fun)
    self.assertAllClose(lax_fun(half, huge, inf), huge)
    self.assertAllClose(lax_fun(half, -inf, -huge), -huge)

  @jtu.sample_product(fun=["ppf", "isf"], dtype=jtu.dtypes.all_floating)
  def testTruncnormQuantileSymmetricMedian(self, fun, dtype):
    # Symmetric intervals around zero (including narrow ones with b <= 0.08)
    # return exact 0 at q = 0.5, and near-symmetric zero-straddling intervals
    # near density underflow are antisymmetric under (a, b) -> (-b, -a).
    b = jnp.array([0.01, 0.05, 0.5, 2.0, 10.0, 100.0, np.inf], dtype=dtype)
    fn = getattr(lsp_truncnorm, fun)
    out = fn(dtype(0.5), -b, b)
    self.assertEqual(out.dtype, dtype)
    self.assertAllClose(out, jnp.zeros_like(b), atol=0, rtol=0)
    if jnp.finfo(dtype).bits >= 32:
      lo, hi = (12.92, 13.22) if dtype == np.float32 else (37.6, 37.7)
      self.assertAllClose(
          fn(dtype(0.5), dtype(-hi), dtype(lo)),
          -fn(dtype(0.5), dtype(-lo), dtype(hi)),
          atol=0,
          rtol=0,
      )

  @jtu.sample_product(fun=["ppf", "isf"], dtype=jtu.dtypes.floating)
  def testTruncnormQuantileNearZeroGradients(self, fun, dtype):
    # Three-dimensional outer product covering the three near-zero quantile
    # regimes (q <= 0.25, 0.25 < q < 0.75, and q >= 0.75) across symmetric,
    # narrow/wide zero-straddling, and strictly positive intervals.
    qs = (0.15, 0.5, 0.85)
    a_vals = (-2.0, -1.0, -0.4, -0.1, 0.05)
    b_vals = (0.1, 0.6, 1.0, 2.0, 2.5)
    rows = [(q, a, b) for q in qs for a in a_vals for b in b_vals]
    q, a, b = jnp.array(rows, dtype=dtype).T
    self._check_truncnorm_grads_at(fun, (q, a, b), dtype)

  @jtu.sample_product(fun=["ppf", "isf"], dtype=jtu.dtypes.floating)
  def testTruncnormQuantileEdgeGradients(self, fun, dtype):
    # Gradients stay finite with infinite bounds and when a^2 overflows.
    inf = np.inf
    fmax = float(jnp.finfo(dtype).max)
    huge = 2.0 * float(np.sqrt(fmax))
    near_max = 0.15 * fmax
    subnormal_erfcx = 0.6 * fmax
    unbounded_ab = ((-inf, inf), (-huge, huge))
    unbounded_cases = [(q, a, b) for q in (0.4, 0.5) for a, b in unbounded_ab]
    half_inf_ab = (
        (huge, inf), (-inf, -huge), (near_max, inf), (-inf, -near_max)
    )
    half_inf_huge = [
        (q, a, b) for q in (1e-3, 0.5, 1.0 - 1e-3) for a, b in half_inf_ab
    ]
    bounded_ab = (
        (-inf, 2.0), (2.0, inf), (huge, 2.0 * huge), (-2.0 * huge, -huge)
    )
    bounded_and_half_inf = [
        (q, a, b) for q in (0.25, 0.75) for a, b in bounded_ab
    ]
    cases = [*unbounded_cases, *half_inf_huge, *bounded_and_half_inf]
    grads = self._check_truncnorm_edge_grads(fun, cases, dtype)
    # Endpoint gradients d/da and d/db vanish on [-inf, inf] and [-huge, huge].
    num_unbounded = len(unbounded_cases)
    for g in grads[1:3]:
      self.assertArraysEqual(
          g[:num_unbounded], jnp.zeros(num_unbounded, dtype=dtype)
      )
    # Check 0.6 * fmax per-element (avoiding 3 * 0.6 * fmax > fmax in jnp.sum),
    # where plain erfcx(|z| / sqrt(2)) is subnormal on GPU and 0 on FTZ CPU/TPU.
    fn = getattr(lsp_truncnorm, fun)
    sub_ab = ((subnormal_erfcx, inf), (-inf, -subnormal_erfcx))
    sub_rows = [(q, a, b) for q in (1e-3, 0.5, 1.0 - 1e-3) for a, b in sub_ab]
    sub_q, sub_a, sub_b = jnp.asarray(np.array(sub_rows, dtype=dtype)).T
    grad_5 = jax.grad(fn, argnums=(0, 1, 2, 3, 4))
    vgrad_5 = jax.jit(jax.vmap(grad_5, in_axes=(0, 0, 0, None, None)))
    sub_grads = vgrad_5(sub_q, sub_a, sub_b, dtype(0.5), dtype(1.0))
    for i, g in enumerate(sub_grads):
      self.assertTrue(np.all(np.isfinite(g)), f"non-finite sub_grad[{i}]: {g}")
    # Lane 2 is (q=0.5, a=0.6*fmax, b=inf): d/da is 1.0 for both ppf and isf.
    self.assertAllClose(sub_grads[1][2], dtype(1.0), rtol=1e-5)
    # At 0.15 * fmax, erfcx is normal even on FTZ hardware, so d/da of
    # ppf(0.5, near_max, inf) (and d/db of isf) is 1.0.
    grad_ab = jax.jit(jax.grad(fn, argnums=(1, 2)))
    da, db = grad_ab(dtype(0.5), dtype(near_max), dtype(inf))
    self.assertAllClose(da, dtype(1.0), rtol=1e-5)
    self.assertArraysEqual(db, dtype(0.0))

  @jtu.sample_product(fun=["ppf", "isf"], dtype=jtu.dtypes.floating)
  def testTruncnormQuantileAnalyticGrad(self, fun, dtype):
    # Compare d/dq against +-1 / pdf(x) at the median of [-b, b], near q = 0,
    # and at exact endpoints q in {0, 1} (both finite and infinite bounds).
    sign = 1.0 if fun == "ppf" else -1.0
    rtol = 1e-5 if jnp.finfo(dtype).bits <= 32 else 1e-12
    fn = getattr(lsp_truncnorm, fun)
    grad_q = jax.jit(jax.grad(lambda q_, a_, b_: jnp.sum(fn(q_, a_, b_))))

    b_sym = np.array([0.75, 1.0, 2.0, 3.0])
    q = jnp.asarray([*([0.5] * len(b_sym)), 1e-20, 0.0, 1.0], dtype=dtype)
    a = jnp.asarray([*(-b_sym), 1.2, 1.2, 1.2], dtype=dtype)
    b = jnp.asarray([*b_sym, 3.0, 3.0, 3.0], dtype=dtype)
    grad = grad_q(q, a, b)
    expected_median = (
        sign * (2.0 * osp_norm.cdf(b_sym) - 1.0) * np.sqrt(2 * np.pi)
    )
    prob_12_3 = osp_norm.cdf(3.0) - osp_norm.cdf(1.2)
    end_q0 = sign * prob_12_3 / osp_norm.pdf(1.2 if fun == "ppf" else 3.0)
    end_q1 = sign * prob_12_3 / osp_norm.pdf(3.0 if fun == "ppf" else 1.2)
    expected = np.array(
        [*expected_median, end_q0, end_q0, end_q1], dtype=dtype
    )
    self.assertAllClose(grad, expected, rtol=rtol)

    # Full 5-arg gradients at q in {0, 1} on finite bounds, and infinite-bound
    # limit d/dq = +-inf at q = 0 without contaminating scale gradients.
    loc, scale = dtype(0.5), dtype(1.5)
    grad_5 = jax.jit(jax.grad(fn, argnums=(0, 1, 2, 3, 4)))
    dq0, da0, db0, dloc0, dscale0 = grad_5(
        dtype(0.0), dtype(1.2), dtype(3.0), loc, scale
    )
    self.assertAllClose(dq0, dtype(1.5 * end_q0), rtol=rtol)
    self.assertAllClose(da0, dtype(1.5 if fun == "ppf" else 0.0), rtol=rtol)
    self.assertAllClose(db0, dtype(0.0 if fun == "ppf" else 1.5), rtol=rtol)
    self.assertAllClose(dloc0, dtype(1.0), rtol=rtol)
    self.assertAllClose(
        dscale0, dtype(1.2 if fun == "ppf" else 3.0), rtol=rtol
    )
    dq_inf, da_inf, db_inf, dloc_inf, dscale_inf = grad_5(
        dtype(0.0), dtype(-np.inf), dtype(np.inf), loc, scale
    )
    self.assertEqual(float(dq_inf), sign * np.inf)
    for g in (da_inf, db_inf, dloc_inf, dscale_inf):
      self.assertArraysEqual(g, dtype(0.0))

    # Wide finite intervals at q in {0, 1} where phi(inactive) / phi(active)
    # overflows must still give 0 (not NaN) for the inactive bound's gradient.
    wide = 14.0 if jnp.finfo(dtype).bits <= 32 else 40.0
    q_lo = 0.0 if fun == "ppf" else 1.0
    q_hi = 1.0 - q_lo
    _, da_w0, db_w0, dloc_w0, dscale_w0 = grad_5(
        dtype(q_lo), dtype(-wide), dtype(0.0), loc, scale
    )
    self.assertAllClose(da_w0, scale, rtol=rtol)
    self.assertArraysEqual(db_w0, dtype(0.0))
    self.assertAllClose(dloc_w0, dtype(1.0), rtol=rtol)
    self.assertAllClose(dscale_w0, dtype(-wide), rtol=rtol)
    _, da_w1, db_w1, dloc_w1, dscale_w1 = grad_5(
        dtype(q_hi), dtype(0.0), dtype(wide), loc, scale
    )
    self.assertArraysEqual(da_w1, dtype(0.0))
    self.assertAllClose(db_w1, scale, rtol=rtol)
    self.assertAllClose(dloc_w1, dtype(1.0), rtol=rtol)
    self.assertAllClose(dscale_w1, dtype(wide), rtol=rtol)
    q_batch = jnp.asarray([q_lo, 0.3, 0.7], dtype=dtype)
    grad_b = jax.jit(
        jax.grad(lambda q_, b_: jnp.sum(fn(q_, dtype(-wide), b_)), argnums=1)
    )
    self.assertAllClose(
        grad_b(q_batch, dtype(0.0)), grad_b(q_batch[1:], dtype(0.0)), rtol=rtol
    )

  @genNamedParametersNArgs(4)
  def testParetoLogPdf(self, shapes, dtypes):
    rng = jtu.rand_positive(self.rng())
    scipy_fun = osp_stats.pareto.logpdf
    lax_fun = lsp_stats.pareto.logpdf

    def args_maker():
      x, b, loc, scale = map(rng, shapes, dtypes)
      return [x, b, loc, scale]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                              tol=1e-3)
      self._CompileAndCheck(lax_fun, args_maker)

  @genNamedParametersNArgs(4)
  def testParetoPdf(self, shapes, dtypes):
    rng = jtu.rand_positive(self.rng())
    scipy_fun = osp_stats.pareto.pdf
    lax_fun = lsp_stats.pareto.pdf

    def args_maker():
      x, b, loc, scale = map(rng, shapes, dtypes)
      return [x, b, loc, scale]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(
        scipy_fun, lax_fun, args_maker, check_dtypes=False, tol=1e-3
      )
      self._CompileAndCheck(lax_fun, args_maker)

  @genNamedParametersNArgs(4)
  def testParetoLogCdf(self, shapes, dtypes):
    rng = jtu.rand_positive(self.rng())
    scipy_fun = osp_stats.pareto.logcdf
    lax_fun = lsp_stats.pareto.logcdf

    def args_maker():
      x, b, loc, scale = map(rng, shapes, dtypes)
      return [x, b, loc, scale]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(
        scipy_fun, lax_fun, args_maker, check_dtypes=False, tol=1e-3
      )
      self._CompileAndCheck(lax_fun, args_maker)

  @genNamedParametersNArgs(4)
  def testParetoCdf(self, shapes, dtypes):
    rng = jtu.rand_positive(self.rng())
    scipy_fun = osp_stats.pareto.cdf
    lax_fun = lsp_stats.pareto.cdf

    def args_maker():
      x, b, loc, scale = map(rng, shapes, dtypes)
      return [x, b, loc, scale]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(
        scipy_fun, lax_fun, args_maker, check_dtypes=False, tol=1e-3
      )
      self._CompileAndCheck(lax_fun, args_maker)

  @genNamedParametersNArgs(4)
  def testParetoPpf(self, shapes, dtypes):
    rng_positive = jtu.rand_positive(self.rng())
    rng_uniform = jtu.rand_uniform(self.rng())
    scipy_fun = osp_stats.pareto.ppf
    lax_fun = lsp_stats.pareto.ppf

    def args_maker():
      q = rng_uniform(shapes[0], dtypes[0])
      b, loc, scale = map(rng_positive, shapes[1:], dtypes[1:])
      return [q, b, loc, scale]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(
        scipy_fun, lax_fun, args_maker, check_dtypes=False, tol=1e-3
      )
      self._CompileAndCheck(lax_fun, args_maker)

  @genNamedParametersNArgs(4)
  def testParetoSf(self, shapes, dtypes):
    rng = jtu.rand_positive(self.rng())
    scipy_fun = osp_stats.pareto.sf
    lax_fun = lsp_stats.pareto.sf

    def args_maker():
      x, b, loc, scale = map(rng, shapes, dtypes)
      return [x, b, loc, scale]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(
        scipy_fun, lax_fun, args_maker, check_dtypes=False, tol=1e-3
      )
      self._CompileAndCheck(lax_fun, args_maker)

  @genNamedParametersNArgs(4)
  def testParetoLogSf(self, shapes, dtypes):
    rng = jtu.rand_positive(self.rng())
    scipy_fun = osp_stats.pareto.logsf
    lax_fun = lsp_stats.pareto.logsf

    def args_maker():
      x, b, loc, scale = map(rng, shapes, dtypes)
      return [x, b, loc, scale]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(
        scipy_fun, lax_fun, args_maker, check_dtypes=False, tol=1e-3
      )
      self._CompileAndCheck(lax_fun, args_maker)

  @jtu.sample_product(
    fun=["logpdf", "pdf", "cdf", "logcdf", "sf", "logsf", "ppf"],
  )
  def testParetoGradOutsideSupport(self, fun):
    # Regression test for https://github.com/jax-ml/jax/issues/41445
    fn = getattr(lsp_stats.pareto, fun)
    x = jnp.array([-0.5, 1.5]) if fun == "ppf" else jnp.array([-1.0, 0.0, 0.5])
    b = 2.0
    grad_x = jax.vmap(jax.grad(fn), in_axes=(0, None))(x, b)
    self.assertAllClose(grad_x, jnp.zeros_like(x))
    grad_b = jax.vmap(jax.grad(fn, argnums=1), in_axes=(0, None))(x, b)
    self.assertAllClose(grad_b, jnp.zeros_like(x))

  @genNamedParametersNArgs(4)
  def testTLogPdf(self, shapes, dtypes):
    rng = jtu.rand_default(self.rng())
    scipy_fun = osp_stats.t.logpdf
    lax_fun = lsp_stats.t.logpdf

    def args_maker():
      x, df, loc, scale = map(rng, shapes, dtypes)
      # clipping to ensure that scale is not too low
      scale = np.clip(np.abs(scale), a_min=0.1, a_max=None).astype(scale.dtype)
      return [x, df, loc, scale]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                              tol=1e-3)
      self._CompileAndCheck(lax_fun, args_maker,
                            rtol={np.float64: 1e-14}, atol={np.float64: 1e-14})

  @jtu.sample_product(dtype=jtu.dtypes.floating)
  def testTLogPdfLargeDf(self, dtype):
    # Regression test for https://github.com/jax-ml/jax/issues/41203
    x = np.array([-2.0, 0.0, 1.5], dtype=dtype)[:, None]
    df = np.array([1e5, 1e6, 1e7, 1e10], dtype=dtype)
    self.assertAllClose(lsp_stats.t.logpdf(x, df), osp_stats.t.logpdf(x, df),
                        check_dtypes=False)
    self.assertAllClose(lsp_stats.t.pdf(x, df), osp_stats.t.pdf(x, df),
                        check_dtypes=False)

  @genNamedParametersNArgs(3)
  def testUniformLogPdf(self, shapes, dtypes):
    rng = jtu.rand_default(self.rng())
    scipy_fun = osp_stats.uniform.logpdf
    lax_fun = lsp_stats.uniform.logpdf

    def args_maker():
      x, loc, scale = map(rng, shapes, dtypes)
      return [x, loc, np.abs(scale)]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                              tol=1e-4)
      self._CompileAndCheck(lax_fun, args_maker)

  @genNamedParametersNArgs(3)
  def testUniformCdf(self, shapes, dtypes):
    rng = jtu.rand_default(self.rng())
    scipy_fun = osp_stats.uniform.cdf
    lax_fun = lsp_stats.uniform.cdf

    def args_maker():
      x, loc, scale = map(rng, shapes, dtypes)
      return [x, loc, np.abs(scale)]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                              tol=1e-5)
      self._CompileAndCheck(lax_fun, args_maker)

  @genNamedParametersNArgs(3)
  def testUniformPpf(self, shapes, dtypes):
    rng = jtu.rand_default(self.rng())
    scipy_fun = osp_stats.uniform.ppf
    lax_fun = lsp_stats.uniform.ppf

    def args_maker():
      q, loc, scale = map(rng, shapes, dtypes)
      return [q, loc, np.abs(scale)]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                              tol=1e-5)
      self._CompileAndCheck(lax_fun, args_maker)

  @jtu.sample_product(
    fun=["logpdf", "pdf", "cdf"],
    dtype=jtu.dtypes.floating,
  )
  def testUniformNanPropagation(self, fun, dtype):
    # https://github.com/jax-ml/jax/issues/38317: NaN in any argument -> NaN.
    x = np.array([np.nan, -1, 2, 0.5, 0.5], dtype)
    loc = np.array([0, 0, 0, np.nan, 0], dtype)
    scale = np.array([1, np.nan, np.nan, 1, 1], dtype)
    self._CheckAgainstNumpy(getattr(osp_stats.uniform, fun),
                            getattr(lsp_stats.uniform, fun),
                            lambda: [x, loc, scale], check_dtypes=False)

  @genNamedParametersNArgs(4)
  def testChi2LogPdf(self, shapes, dtypes):
    rng = jtu.rand_positive(self.rng())
    scipy_fun = osp_stats.chi2.logpdf
    lax_fun = lsp_stats.chi2.logpdf

    def args_maker():
      x, df, loc, scale = map(rng, shapes, dtypes)
      return [x, df, loc, scale]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                              tol=5e-4)
      self._CompileAndCheck(lax_fun, args_maker)

  def testChi2LogPdfBoundary(self):
    # Regression test for https://github.com/jax-ml/jax/issues/38316
    x = np.array([0.0, np.inf])
    self.assertAllClose(lsp_stats.chi2.logpdf(x, 2.0),
                        np.array([-np.log(2.0), -np.inf]), check_dtypes=False)

  @genNamedParametersNArgs(4)
  def testChi2LogCdf(self, shapes, dtypes):
    rng = jtu.rand_positive(self.rng())
    scipy_fun = osp_stats.chi2.logcdf
    lax_fun = lsp_stats.chi2.logcdf

    def args_maker():
      x, df, loc, scale = map(rng, shapes, dtypes)
      return [x, df, loc, scale]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                              tol=5e-4)
      self._CompileAndCheck(lax_fun, args_maker)

  @genNamedParametersNArgs(4)
  def testChi2Cdf(self, shapes, dtypes):
    rng = jtu.rand_positive(self.rng())
    scipy_fun = osp_stats.chi2.cdf
    lax_fun = lsp_stats.chi2.cdf

    def args_maker():
      x, df, loc, scale = map(rng, shapes, dtypes)
      return [x, df, loc, scale]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                              tol=5e-4)
      self._CompileAndCheck(lax_fun, args_maker)

  @genNamedParametersNArgs(4)
  def testChi2Sf(self, shapes, dtypes):
    rng = jtu.rand_positive(self.rng())
    scipy_fun = osp_stats.chi2.sf
    lax_fun = lsp_stats.chi2.sf

    def args_maker():
      x, df, loc, scale = map(rng, shapes, dtypes)
      return [x, df, loc, scale]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                              tol=5e-4)
      self._CompileAndCheck(lax_fun, args_maker)

  @genNamedParametersNArgs(4)
  def testChi2LogSf(self, shapes, dtypes):
    rng = jtu.rand_positive(self.rng())
    scipy_fun = osp_stats.chi2.logsf
    lax_fun = lsp_stats.chi2.logsf

    def args_maker():
      x, df, loc, scale = map(rng, shapes, dtypes)
      return [x, df, loc, scale]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                              tol=5e-4)
      self._CompileAndCheck(lax_fun, args_maker)

  @genNamedParametersNArgs(5)
  def testBetaBinomLogPmf(self, shapes, dtypes):
    rng = jtu.rand_positive(self.rng())
    lax_fun = lsp_stats.betabinom.logpmf

    def args_maker():
      k, n, a, b, loc = map(rng, shapes, dtypes)
      k = np.floor(k)
      n = np.ceil(n)
      loc = np.floor(loc)
      return [k, n, a, b, loc]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      scipy_fun = osp_stats.betabinom.logpmf
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                              tol=5e-4)

  def testBetaBinomLogPmfZerokZeron(self):
    self.assertEqual(lsp_stats.betabinom.logpmf(0, 0, 10, 5, 0),
                     osp_stats.betabinom.logpmf(0, 0, 10, 5, 0))

  def testBetaBinomLogPmfNegativeLoc(self):
    lax_fun = lsp_stats.betabinom.logpmf
    scipy_fun = osp_stats.betabinom.logpmf

    def args_maker():
      k = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
      n, a, b, loc = 4.0, 2.0, 3.0, -2.0
      return [k, n, a, b, loc]

    self._CheckAgainstNumpy(
        scipy_fun, lax_fun, args_maker, check_dtypes=False, tol=5e-4
    )
    self._CompileAndCheck(lax_fun, args_maker)

  def testBetaBinomLogPmfFractionalLoc(self):
    lax_fun = lsp_stats.betabinom.logpmf
    scipy_fun = osp_stats.betabinom.logpmf

    def args_maker():
      k = np.array([-1.5, -0.5, 0.5, 1.5])
      n, a, b, loc = 4.0, 2.0, 3.0, -2.0
      return [k, n, a, b, loc]

    self._CheckAgainstNumpy(
        scipy_fun, lax_fun, args_maker, check_dtypes=False, tol=5e-4
    )
    self._CompileAndCheck(lax_fun, args_maker)

  @genNamedParametersNArgs(4)
  def testBinomLogPmf(self, shapes, dtypes):
    rng = jtu.rand_positive(self.rng())
    scipy_fun = osp_stats.binom.logpmf
    lax_fun = lsp_stats.binom.logpmf

    def args_maker():
      k, n, logit, loc = map(rng, shapes, dtypes)
      k = np.floor(k)
      n = np.ceil(n)
      p = expit(logit)
      loc = np.floor(loc)
      return [k, n, p, loc]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                              tol=5e-4)

  def testBinomPmfOutOfRange(self):
    # Regression test for https://github.com/jax-ml/jax/issues/19150
    self.assertEqual(lsp_stats.binom.pmf(k=6.5, n=5, p=0.8), 0.0)

  def testBinomLogPmfZerokZeron(self):
    self.assertEqual(lsp_stats.binom.logpmf(0, 0, 0.8, 0),
                     osp_stats.binom.logpmf(0, 0, 0.8, 0))

  def testBinomLogPmfFractionalLoc(self):
    lax_fun = lsp_stats.binom.logpmf
    scipy_fun = osp_stats.binom.logpmf

    def args_maker():
      k = np.array([0.5, 1.0, 1.5, 2.0])
      n, p, loc = 4.0, 0.3, 0.5
      return [k, n, p, loc]

    self._CheckAgainstNumpy(
        scipy_fun, lax_fun, args_maker, check_dtypes=False, tol=5e-4
    )
    self._CompileAndCheck(lax_fun, args_maker)

  def testIssue972(self):
    self.assertAllClose(
      np.ones((4,), np.float32),
      lsp_stats.norm.cdf(np.full((4,), np.inf, np.float32)),
      check_dtypes=False)

  @jtu.sample_product(
    [dict(x_dtype=x_dtype, p_dtype=p_dtype)
     for x_dtype, p_dtype in itertools.product(jtu.dtypes.integer, jtu.dtypes.floating)
    ],
    [dict(x_shape=x_shape, p_shape=p_shape)
     for x_shape, p_shape in [((4,), (4,)), ((3, 5), (5,)), ((5,), (3, 5)),
                              ((2, 3, 4), (3, 4))]
    ],
  )
  def testMultinomialLogPmf(self, x_shape, p_shape, x_dtype, p_dtype):
    rng = jtu.rand_positive(self.rng())
    scipy_fun = osp_stats.multinomial.logpmf
    lax_fun = lsp_stats.multinomial.logpmf

    def args_maker():
      x = rng(x_shape, x_dtype)
      n = np.sum(x, axis=-1, dtype=x.dtype)
      if n.ndim > 0:
        n[0] += 1
      p = rng(p_shape, p_dtype)
      # Normalize the array such that it sums it's entries sum to 1 (or close enough to)
      p = p / np.sum(p, axis=-1, keepdims=True)
      return [x, n, p]

    self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                            tol=5e-4)

  @jtu.sample_product(
    [dict(x_shape=x_shape, mean_shape=mean_shape, cov_shape=cov_shape)
      for x_shape, mean_shape, cov_shape in [
          # # These test cases cover default values for mean/cov, but we don't
          # # support those yet (and they seem not very valuable).
          # [(), None, None],
          # [(), (), None],
          # [(2,), None, None],
          # [(2,), (), None],
          # [(2,), (2,), None],
          # [(3, 2), (3, 2,), None],
          # [(5, 3, 2), (5, 3, 2,), None],

          [(), (), ()],
          [(3,), (), ()],
          [(3,), (3,), ()],
          [(3,), (3,), (3, 3)],
          [(3, 4), (4,), (4, 4)],
          [(2, 3, 4), (4,), (4, 4)],
      ]
    ],
    [dict(x_dtype=x_dtype, mean_dtype=mean_dtype, cov_dtype=cov_dtype)
     for x_dtype, mean_dtype, cov_dtype in itertools.combinations_with_replacement(jtu.dtypes.floating, 3)
    ],
    # if (mean_shape is not None or mean_dtype == np.float32)
    # and (cov_shape is not None or cov_dtype == np.float32)))
  )
  def testMultivariateNormalLogpdf(self, x_shape, x_dtype, mean_shape,
                                   mean_dtype, cov_shape, cov_dtype):
    rng = jtu.rand_default(self.rng())
    def args_maker():
      args = [rng(x_shape, x_dtype)]
      if mean_shape is not None:
        args.append(5 * rng(mean_shape, mean_dtype))
      if cov_shape is not None:
        if cov_shape == ():
          args.append(0.1 + rng(cov_shape, cov_dtype) ** 2)
        else:
          factor_shape = (*cov_shape[:-1], 2 * cov_shape[-1])
          factor = rng(factor_shape, cov_dtype)
          args.append(np.matmul(factor, np.swapaxes(factor, -1, -2)))
      return [a.astype(x_dtype) for a in args]

    self._CheckAgainstNumpy(osp_stats.multivariate_normal.logpdf,
                            lsp_stats.multivariate_normal.logpdf,
                            args_maker, tol=1e-3, check_dtypes=False)
    self._CompileAndCheck(lsp_stats.multivariate_normal.logpdf, args_maker,
                          rtol=1e-4, atol=1e-4)

  @jtu.sample_product(
    [dict(x_shape=x_shape, mean_shape=mean_shape, cov_shape=cov_shape)
      for x_shape, mean_shape, cov_shape in [
          # These test cases are where scipy flattens things, which has
          # different batch semantics than some might expect, so we manually
          # vectorize scipy's outputs for the sake of testing.
          [(5, 3, 2), (5, 3, 2), (5, 3, 2, 2)],
          [(2,), (5, 3, 2), (5, 3, 2, 2)],
          [(5, 3, 2), (2,), (5, 3, 2, 2)],
          [(5, 3, 2), (5, 3, 2,), (2, 2)],
          [(1, 3, 2), (3, 2,), (5, 1, 2, 2)],
          [(5, 3, 2), (1, 2,), (2, 2)],
      ]
    ],
    [dict(x_dtype=x_dtype, mean_dtype=mean_dtype, cov_dtype=cov_dtype)
     for x_dtype, mean_dtype, cov_dtype in itertools.combinations_with_replacement(jtu.dtypes.floating, 3)
    ],
  )
  def testMultivariateNormalLogpdfBroadcasted(self, x_shape, x_dtype, mean_shape,
                                              mean_dtype, cov_shape, cov_dtype):
    rng = jtu.rand_default(self.rng())
    def args_maker():
      args = [rng(x_shape, x_dtype)]
      if mean_shape is not None:
        args.append(5 * rng(mean_shape, mean_dtype))
      if cov_shape is not None:
        if cov_shape == ():
          args.append(0.1 + rng(cov_shape, cov_dtype) ** 2)
        else:
          factor_shape = (*cov_shape[:-1], 2 * cov_shape[-1])
          factor = rng(factor_shape, cov_dtype)
          args.append(np.matmul(factor, np.swapaxes(factor, -1, -2)))
      return [a.astype(x_dtype) for a in args]

    osp_fun = np.vectorize(osp_stats.multivariate_normal.logpdf,
                           signature="(n),(n),(n,n)->()")

    self._CheckAgainstNumpy(osp_fun, lsp_stats.multivariate_normal.logpdf,
                            args_maker, tol=1e-3, check_dtypes=False)
    self._CompileAndCheck(lsp_stats.multivariate_normal.logpdf, args_maker,
                          rtol=1e-4, atol=1e-4)

  @jtu.sample_product(
    ndim=[2, 3],
    nbatch=[1, 3, 5],
    dtype=jtu.dtypes.floating,
  )
  def testMultivariateNormalLogpdfBatch(self, ndim, nbatch, dtype):
    # Regression test for #5570
    rng = jtu.rand_default(self.rng())
    x = rng((nbatch, ndim), dtype)
    mean = 5 * rng((nbatch, ndim), dtype)
    factor = rng((nbatch, ndim, 2 * ndim), dtype)
    cov = factor @ factor.transpose(0, 2, 1)

    result1 = lsp_stats.multivariate_normal.logpdf(x, mean, cov)
    result2 = jax.vmap(lsp_stats.multivariate_normal.logpdf)(x, mean, cov)
    self.assertArraysAllClose(result1, result2, check_dtypes=False)

  @genNamedParametersNArgs(3)
  def testGumbelRLogPdf(self, shapes, dtypes):
    rng = jtu.rand_default(self.rng())
    scipy_fun = osp_stats.gumbel_r.logpdf
    lax_fun = lsp_stats.gumbel_r.logpdf

    def args_maker():
      x, loc, scale = map(rng, shapes, dtypes)
      scale = np.abs(scale) + np.array(0.1, dtype=scale.dtype)  # Ensure scale > 0
      return [x, loc, scale]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                              tol=5e-3)
      self._CompileAndCheck(lax_fun, args_maker)

  @genNamedParametersNArgs(3)
  def testGumbelRPdf(self, shapes, dtypes):
    rng = jtu.rand_default(self.rng())
    scipy_fun = osp_stats.gumbel_r.pdf
    lax_fun = lsp_stats.gumbel_r.pdf

    def args_maker():
      x, loc, scale = map(rng, shapes, dtypes)
      scale = np.abs(scale) + np.array(0.1, dtype=scale.dtype)  # Ensure scale > 0
      return [x, loc, scale]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                              tol=5e-3)
      self._CompileAndCheck(lax_fun, args_maker)

  @genNamedParametersNArgs(3)
  def testGumbelRLogCdf(self, shapes, dtypes):
    rng = jtu.rand_default(self.rng())
    scipy_fun = osp_stats.gumbel_r.logcdf
    lax_fun = lsp_stats.gumbel_r.logcdf

    def args_maker():
      x, loc, scale = map(rng, shapes, dtypes)
      scale = np.abs(scale) + np.array(0.1, dtype=scale.dtype)  # Ensure scale > 0
      return [x, loc, scale]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                              tol=5e-3)
      self._CompileAndCheck(lax_fun, args_maker)

  @genNamedParametersNArgs(3)
  def testGumbelRCdf(self, shapes, dtypes):
    rng = jtu.rand_default(self.rng())
    scipy_fun = osp_stats.gumbel_r.cdf
    lax_fun = lsp_stats.gumbel_r.cdf

    def args_maker():
      x, loc, scale = map(rng, shapes, dtypes)
      scale = np.abs(scale) + np.array(0.1, dtype=scale.dtype)  # Ensure scale > 0
      return [x, loc, scale]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                              tol=5e-3)
      self._CompileAndCheck(lax_fun, args_maker)

  @genNamedParametersNArgs(3)
  def testGumbelRPpf(self, shapes, dtypes):
    rng_p = jtu.rand_uniform(self.rng(), low=0.01, high=0.99)
    rng = jtu.rand_default(self.rng())
    scipy_fun = osp_stats.gumbel_r.ppf
    lax_fun = lsp_stats.gumbel_r.ppf

    def args_maker():
      p = rng_p(shapes[0], dtypes[0])
      loc = rng(shapes[1], dtypes[1])
      scale = rng(shapes[2], dtypes[2])
      scale = np.abs(scale) + np.array(0.1, dtype=scale.dtype)  # Ensure scale > 0
      return [p, loc, scale]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                              tol=5e-3)
      self._CompileAndCheck(lax_fun, args_maker)

  @genNamedParametersNArgs(3)
  def testGumbelRSf(self, shapes, dtypes):
    rng = jtu.rand_default(self.rng())
    scipy_fun = osp_stats.gumbel_r.sf
    lax_fun = lsp_stats.gumbel_r.sf

    def args_maker():
      x, loc, scale = map(rng, shapes, dtypes)
      scale = np.abs(scale) + np.array(0.1, dtype=scale.dtype)  # Ensure scale > 0
      return [x, loc, scale]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                              tol=5e-3)
      self._CompileAndCheck(lax_fun, args_maker)

  @genNamedParametersNArgs(3)
  def testGumbelRLogSf(self, shapes, dtypes):
    rng = jtu.rand_default(self.rng())
    scipy_fun = osp_stats.gumbel_r.logsf
    lax_fun = lsp_stats.gumbel_r.logsf

    def args_maker():
      x, loc, scale = map(rng, shapes, dtypes)
      scale = np.abs(scale) + np.array(0.1, dtype=scale.dtype)  # Ensure scale > 0
      return [x, loc, scale]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                              tol=5e-3)
      self._CompileAndCheck(lax_fun, args_maker)

  @genNamedParametersNArgs(3)
  def testGumbelLLogPdf(self, shapes, dtypes):
    rng = jtu.rand_default(self.rng())
    scipy_fun = osp_stats.gumbel_l.logpdf
    lax_fun = lsp_stats.gumbel_l.logpdf

    def args_maker():
      x, loc, scale = map(rng, shapes, dtypes)
      scale = np.abs(scale) + np.array(0.1, dtype=scale.dtype)  # Ensure scale > 0
      return [x, loc, scale]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                              tol=5e-3)
      self._CompileAndCheck(lax_fun, args_maker)

  @genNamedParametersNArgs(3)
  def testGumbelLPdf(self, shapes, dtypes):
    rng = jtu.rand_default(self.rng())
    scipy_fun = osp_stats.gumbel_l.pdf
    lax_fun = lsp_stats.gumbel_l.pdf

    def args_maker():
      x, loc, scale = map(rng, shapes, dtypes)
      scale = np.abs(scale) + np.array(0.1, dtype=scale.dtype)  # Ensure scale > 0
      return [x, loc, scale]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                              tol=5e-3)
      self._CompileAndCheck(lax_fun, args_maker)

  @genNamedParametersNArgs(3)
  def testGumbelLLogCdf(self, shapes, dtypes):
    rng = jtu.rand_default(self.rng())
    scipy_fun = osp_stats.gumbel_l.logcdf
    lax_fun = lsp_stats.gumbel_l.logcdf

    def args_maker():
      x, loc, scale = map(rng, shapes, dtypes)
      scale = np.abs(scale) + np.array(0.1, dtype=scale.dtype)  # Ensure scale > 0
      return [x, loc, scale]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                              tol=5e-3)
      self._CompileAndCheck(lax_fun, args_maker)

  @genNamedParametersNArgs(3)
  def testGumbelLCdf(self, shapes, dtypes):
    rng = jtu.rand_default(self.rng())
    scipy_fun = osp_stats.gumbel_l.cdf
    lax_fun = lsp_stats.gumbel_l.cdf

    def args_maker():
      x, loc, scale = map(rng, shapes, dtypes)
      scale = np.abs(scale) + np.array(0.1, dtype=scale.dtype)  # Ensure scale > 0
      return [x, loc, scale]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                              tol=5e-3)
      self._CompileAndCheck(lax_fun, args_maker)

  @genNamedParametersNArgs(3)
  def testGumbelLPpf(self, shapes, dtypes):
    rng_p = jtu.rand_uniform(self.rng(), low=0.01, high=0.99)
    rng = jtu.rand_default(self.rng())
    scipy_fun = osp_stats.gumbel_l.ppf
    lax_fun = lsp_stats.gumbel_l.ppf

    def args_maker():
      p = rng_p(shapes[0], dtypes[0])
      loc = rng(shapes[1], dtypes[1])
      scale = rng(shapes[2], dtypes[2])
      scale = np.abs(scale) + np.array(0.1, dtype=scale.dtype)  # Ensure scale > 0
      return [p, loc, scale]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                              tol=5e-3)
      self._CompileAndCheck(lax_fun, args_maker)

  @genNamedParametersNArgs(3)
  def testGumbelLSf(self, shapes, dtypes):
    rng = jtu.rand_default(self.rng())
    scipy_fun = osp_stats.gumbel_l.sf
    lax_fun = lsp_stats.gumbel_l.sf

    def args_maker():
      x, loc, scale = map(rng, shapes, dtypes)
      scale = np.abs(scale) + np.array(0.1, dtype=scale.dtype)  # Ensure scale > 0
      return [x, loc, scale]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                              tol=5e-3)
      self._CompileAndCheck(lax_fun, args_maker)

  @genNamedParametersNArgs(3)
  def testGumbelLLogSf(self, shapes, dtypes):
    rng = jtu.rand_default(self.rng())
    scipy_fun = osp_stats.gumbel_l.logsf
    lax_fun = lsp_stats.gumbel_l.logsf

    def args_maker():
      x, loc, scale = map(rng, shapes, dtypes)
      scale = np.abs(scale) + np.array(0.1, dtype=scale.dtype)  # Ensure scale > 0
      return [x, loc, scale]

    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                              tol=5e-3)
      self._CompileAndCheck(lax_fun, args_maker)

  # Edge case tests
  def testGumbelRPdfZero(self):
    # Test at specific values
    self.assertAllClose(
      osp_stats.gumbel_r.pdf(0.0, 0.0, 1.0), lsp_stats.gumbel_r.pdf(0.0, 0.0, 1.0), atol=1E-6)

  def testGumbelLPdfZero(self):
    # Test at specific values
    self.assertAllClose(
      osp_stats.gumbel_l.pdf(0.0, 0.0, 1.0), lsp_stats.gumbel_l.pdf(0.0, 0.0, 1.0), atol=1E-6)

  @jtu.sample_product(
    inshape=[(50,), (3, 50), (2, 12)],
    dtype=jtu.dtypes.floating,
    outsize=[None, 10],
    weights=[False, True],
    method=[None, "scott", "silverman", 1.5, "callable"],
    func=[None, "evaluate", "logpdf", "pdf"],
  )
  @jax.default_matmul_precision("float32")
  def testKde(self, inshape, dtype, outsize, weights, method, func):
    if method == "callable":
      method = lambda kde: kde.neff ** -1./(kde.d+4)

    def scipy_fun(dataset, points, w):
      w = np.abs(w) if weights else None
      kde = osp_stats.gaussian_kde(dataset, bw_method=method, weights=w)
      if func is None:
        result = kde(points)
      else:
        result = getattr(kde, func)(points)
      # Note: the scipy implementation _always_ returns float64
      return result.astype(dtype)

    def lax_fun(dataset, points, w):
      w = jax.numpy.abs(w) if weights else None
      kde = lsp_stats.gaussian_kde(dataset, bw_method=method, weights=w)
      if func is None:
        result = kde(points)
      else:
        result = getattr(kde, func)(points)
      return result

    if outsize is None:
      outshape = inshape
    else:
      outshape = inshape[:-1] + (outsize,)
    rng = jtu.rand_default(self.rng())
    args_maker = lambda: [
      rng(inshape, dtype), rng(outshape, dtype), rng(inshape[-1:], dtype)]
    self._CheckAgainstNumpy(
        scipy_fun, lax_fun, args_maker, tol={
            np.float32: 2e-2 if jtu.test_device_matches(["tpu"]) else 1e-3,
            np.float64: 3e-14
        })
    self._CompileAndCheck(
        lax_fun, args_maker, rtol={np.float32: 3e-5, np.float64: 3e-14},
        atol={np.float32: 3e-4, np.float64: 3e-14})

  @jtu.sample_product(
    shape=[(15,), (3, 15), (1, 12)],
    dtype=jtu.dtypes.floating,
  )
  def testKdeIntegrateGaussian(self, shape, dtype):
    def scipy_fun(dataset, weights):
      kde = osp_stats.gaussian_kde(dataset, weights=np.abs(weights))
      # Note: the scipy implementation _always_ returns float64
      return kde.integrate_gaussian(mean, covariance).astype(dtype)

    def lax_fun(dataset, weights):
      kde = lsp_stats.gaussian_kde(dataset, weights=jax.numpy.abs(weights))
      return kde.integrate_gaussian(mean, covariance)

    # Construct a random mean and positive definite covariance matrix
    rng = jtu.rand_default(self.rng())
    ndim = shape[0] if len(shape) > 1 else 1
    mean = rng(ndim, dtype)
    L = rng((ndim, ndim), dtype)
    L[np.triu_indices(ndim, 1)] = 0.0
    L[np.diag_indices(ndim)] = np.exp(np.diag(L)) + 0.01
    covariance = L @ L.T

    args_maker = lambda: [
      rng(shape, dtype), rng(shape[-1:], dtype)]
    self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker,
                            tol={np.float32: 1e-3, np.float64: 1e-14})
    self._CompileAndCheck(
        lax_fun, args_maker, rtol={np.float32: 3e-07, np.float64: 4e-15})

  @jtu.sample_product(
    shape=[(15,), (12,)],
    dtype=jtu.dtypes.floating,
  )
  def testKdeIntegrateBox1d(self, shape, dtype):
    def scipy_fun(dataset, weights):
      kde = osp_stats.gaussian_kde(dataset, weights=np.abs(weights))
      # Note: the scipy implementation _always_ returns float64
      return kde.integrate_box_1d(-0.5, 1.5).astype(dtype)

    def lax_fun(dataset, weights):
      kde = lsp_stats.gaussian_kde(dataset, weights=jax.numpy.abs(weights))
      return kde.integrate_box_1d(-0.5, 1.5)

    rng = jtu.rand_default(self.rng())
    args_maker = lambda: [
      rng(shape, dtype), rng(shape[-1:], dtype)]
    self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker,
                            tol={np.float32: 1e-3, np.float64: 1e-14})
    self._CompileAndCheck(
        lax_fun, args_maker, rtol={np.float32: 3e-07, np.float64: 4e-15})

  @jtu.sample_product(
    shape=[(15,), (3, 15), (1, 12)],
    dtype=jtu.dtypes.floating,
  )
  def testKdeIntegrateKde(self, shape, dtype):
    def scipy_fun(dataset, weights):
      kde = osp_stats.gaussian_kde(dataset, weights=np.abs(weights))
      other = osp_stats.gaussian_kde(
        dataset[..., :-3] + 0.1, weights=np.abs(weights[:-3]))
      # Note: the scipy implementation _always_ returns float64
      return kde.integrate_kde(other).astype(dtype)

    def lax_fun(dataset, weights):
      kde = lsp_stats.gaussian_kde(dataset, weights=jax.numpy.abs(weights))
      other = lsp_stats.gaussian_kde(
        dataset[..., :-3] + 0.1, weights=jax.numpy.abs(weights[:-3]))
      return kde.integrate_kde(other)

    rng = jtu.rand_default(self.rng())
    args_maker = lambda: [
      rng(shape, dtype), rng(shape[-1:], dtype)]
    self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker,
                            tol={np.float32: 1e-3, np.float64: 1e-14})
    self._CompileAndCheck(
        lax_fun, args_maker, rtol={np.float32: 3e-07, np.float64: 4e-15})

  @jtu.sample_product(
    shape=[(15,), (3, 15), (1, 12)],
    dtype=jtu.dtypes.floating,
  )
  @jax.legacy_prng_key('allow')
  def testKdeResampleShape(self, shape, dtype):
    def resample(key, dataset, weights, *, shape):
      kde = lsp_stats.gaussian_kde(dataset, weights=jax.numpy.abs(weights))
      return kde.resample(key, shape=shape)

    rng = jtu.rand_default(self.rng())
    args_maker = lambda: [
      jax.random.PRNGKey(0), rng(shape, dtype), rng(shape[-1:], dtype)]

    ndim = shape[0] if len(shape) > 1 else 1

    func = partial(resample, shape=())
    result = func(*args_maker())
    assert result.shape == (ndim,)

    func = partial(resample, shape=(4,))
    result = func(*args_maker())
    assert result.shape == (ndim, 4)

  @jtu.sample_product(
    shape=[(15,), (1, 12)],
    dtype=jtu.dtypes.floating,
  )
  @jax.legacy_prng_key('allow')
  def testKdeResample1d(self, shape, dtype):
    rng = jtu.rand_default(self.rng())
    dataset = rng(shape, dtype)
    weights = jax.numpy.abs(rng(shape[-1:], dtype))
    kde = lsp_stats.gaussian_kde(dataset, weights=weights)
    samples = jax.numpy.squeeze(kde.resample(jax.random.PRNGKey(5), shape=(1000,)))

    def cdf(x):
      result = jax.vmap(partial(kde.integrate_box_1d, -np.inf))(x)
      # Manually casting to numpy in order to avoid type promotion error
      return np.array(result)

    self.assertGreater(osp_stats.kstest(np.asarray(samples), cdf).pvalue, 0.01)

  def testKdePyTree(self):
    @jax.jit
    def evaluate_kde(kde, x):
      return kde.evaluate(x)

    dtype = np.float32
    rng = jtu.rand_default(self.rng())
    dataset = rng((3, 15), dtype)
    x = rng((3, 12), dtype)
    kde = lsp_stats.gaussian_kde(dataset)
    leaves, treedef = jax.tree.flatten(kde)
    kde2 = jax.tree.unflatten(treedef, leaves)
    jax.tree.map(lambda a, b: self.assertAllClose(a, b), kde, kde2)
    self.assertAllClose(evaluate_kde(kde, x), kde.evaluate(x))

  @jtu.sample_product(
    [dict(shape=shape, axis=axis)
      for shape, axis in (
        ((0,), None),
        ((0,), 0),
        ((7,), None),
        ((7,), 0),
        ((47, 8), None),
        ((47, 8), 0),
        ((47, 8), 1),
        ((0, 2, 3), None),
        ((0, 2, 3), -3),
        ((0, 2, 3), -2),
        ((0, 2, 3), -1),
        ((10, 5, 21), None),
        ((10, 5, 21), 0),
        ((10, 5, 21), 1),
        ((10, 5, 21), 2),
      )
    ],
    dtype=jtu.dtypes.integer + jtu.dtypes.floating,
    contains_nans=[True, False],
    keepdims=[True, False]
  )
  @jtu.ignore_warning(
      category=RuntimeWarning,
      message="One or more sample arguments is too small; all returned values will be NaN"
  )
  @jtu.ignore_warning(
      category=RuntimeWarning,
      message="All axis-slices of one or more sample arguments are too small",
  )
  def testMode(self, shape, dtype, axis, contains_nans, keepdims):
    if contains_nans:
      rng = jtu.rand_some_nan(self.rng())
    else:
      rng = jtu.rand_default(self.rng())
    args_maker = lambda: [rng(shape, dtype)]

    def scipy_mode_wrapper(a, axis=0, nan_policy='propagate', keepdims=None):
      """Wrapper to manage the shape discrepancies between scipy and jax"""
      result = osp_stats.mode(a, axis=axis, nan_policy=nan_policy, keepdims=keepdims)

      if a.size != 0 and axis == None and keepdims == True:
        output_shape = tuple(1 for _ in a.shape)
        return (result.mode.reshape(output_shape), result.count.reshape(output_shape))
      return result

    scipy_fun = partial(scipy_mode_wrapper, axis=axis, keepdims=keepdims)
    scipy_fun = jtu.ignore_warning(category=RuntimeWarning,
                                   message="Mean of empty slice.*")(scipy_fun)
    scipy_fun = jtu.ignore_warning(category=RuntimeWarning,
                                   message="invalid value encountered.*")(scipy_fun)
    lax_fun = partial(lsp_stats.mode, axis=axis, keepdims=keepdims)
    tol_spec = {np.float32: 2e-4, np.float64: 5e-6}
    tol = jtu.tolerance(dtype, tol_spec)
    self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                            tol=tol)
    self._CompileAndCheck(lax_fun, args_maker, rtol=tol)

  @jtu.sample_product(
    [dict(shape=shape, axis=axis)
      for shape in [(0,), (7,), (47, 8), (0, 2, 3), (10, 5, 21)]
      for axis in [None, *range(len(shape))
    ]],
    dtype=jtu.dtypes.integer + jtu.dtypes.floating,
    method=['average', 'min', 'max', 'dense', 'ordinal'],
    sampler=[jtu.rand_default, jtu.rand_some_nan],
  )
  def testRankData(self, shape, dtype, axis, method, sampler):

    rng = sampler(self.rng())
    args_maker = lambda: [rng(shape, dtype)]

    scipy_fun = partial(osp_stats.rankdata, method=method, axis=axis)
    lax_fun = partial(lsp_stats.rankdata, method=method, axis=axis)
    tol_spec = {np.float32: 2e-4, np.float64: 5e-6}
    tol = jtu.tolerance(dtype, tol_spec)
    self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                            tol=tol)
    self._CompileAndCheck(lax_fun, args_maker, rtol=tol)

  @jtu.sample_product(
    [dict(shape=shape, axis=axis, ddof=ddof, nan_policy=nan_policy, keepdims=keepdims)
      for shape in [(5,), (5, 6), (5, 6, 7)]
      for axis in [None, *range(len(shape))]
      for ddof in [0, 1, 2, 3]
      for nan_policy in ["propagate", "omit"]
      for keepdims in [True, False]
    ],
    dtype=jtu.dtypes.integer + jtu.dtypes.floating,
  )
  def testSEM(self, shape, dtype, axis, ddof, nan_policy, keepdims):

    rng = jtu.rand_default(self.rng())
    args_maker = lambda: [rng(shape, dtype)]

    scipy_fun = partial(osp_stats.sem, axis=axis, ddof=ddof, nan_policy=nan_policy,
                        keepdims=keepdims)
    lax_fun = partial(lsp_stats.sem, axis=axis, ddof=ddof, nan_policy=nan_policy,
                      keepdims=keepdims)
    tol_spec = {np.float32: 2e-4, np.float64: 5e-6}
    tol = jtu.tolerance(dtype, tol_spec)
    self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,
                            atol=tol)
    self._CompileAndCheck(lax_fun, args_maker, atol=tol)

  @jtu.sample_product(
    shape=[(), (5,), (3, 4)],
    dtype=jtu.dtypes.floating,
  )
  def testPoissonEntropy(self, shape, dtype):
    rng = jtu.rand_positive(self.rng())
    scipy_fun = osp_stats.poisson.entropy
    lax_fun = lsp_stats.poisson.entropy

    args_maker = lambda: [rng(shape, dtype)]
    tol = ({np.float32: 1e-2, np.float64: 1e-4} if jtu.test_device_matches(["tpu"])
           else {np.float32: 2e-4, np.float64: 5e-6})
    self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker,check_dtypes=False, tol=tol)

  @genNamedParametersNArgs(2)
  def testPoissonEntropyWithLoc(self, shapes, dtypes):
    rng = jtu.rand_positive(self.rng())
    scipy_fun = lambda mu, loc: osp_stats.poisson.entropy(mu, loc=loc)
    lax_fun = lambda mu, loc: lsp_stats.poisson.entropy(mu, loc)

    args_maker = lambda: [rng(shapes[0], dtypes[0]), rng(shapes[1], dtypes[1])]
    tol = ({np.float32: 1e-2, np.float64: 1e-4} if jtu.test_device_matches(["tpu"])
           else {np.float32: 2e-4, np.float64: 5e-6})
    with jtu.strict_promotion_if_dtypes_match(dtypes):
      self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker, check_dtypes=False,  tol=tol)

  @jtu.sample_product(
    dtype=jtu.dtypes.floating,
  )
  def testPoissonEntropyEdgeCases(self, dtype):
    """Test edge cases: invalid mu and very small mu"""
    tol = ({np.float32: 1e-2, np.float64: 1e-4} if jtu.test_device_matches(["tpu"])
           else {np.float32: 2e-4, np.float64: 5e-6})

    # Invalid mu (should return NaN)
    invalid_mu = jnp.array([-1.0, 0.0, -5.0], dtype=dtype)
    jax_result = lsp_stats.poisson.entropy(invalid_mu)
    scipy_result = osp_stats.poisson.entropy(np.array(invalid_mu))
    self.assertAllClose(jax_result, scipy_result, check_dtypes=False, rtol=tol)

    # Very small mu
    small_mu = jnp.array([0.01, 0.1, 0.5], dtype=dtype)
    jax_result = lsp_stats.poisson.entropy(small_mu)
    scipy_result = osp_stats.poisson.entropy(np.array(small_mu))
    self.assertAllClose(jax_result, scipy_result,check_dtypes=False, rtol=tol)

  @jtu.sample_product(
    dtype=jtu.dtypes.floating,
  )
  def testPoissonEntropyRegimes(self, dtype):
    """Test all three computational regimes"""
    mu = jnp.array([2.0, 5.0, 9.0, 15.0, 50.0, 99.0, 100.0, 200.0, 500.0], dtype=dtype)
    scipy_fun = lambda m: osp_stats.poisson.entropy(m)
    lax_fun = lambda m: lsp_stats.poisson.entropy(m)
    args_maker = lambda: [mu]

    tol = ({np.float32: 1e-2, np.float64: 1e-4} if jtu.test_device_matches(["tpu"])
           else {np.float32: 2e-4, np.float64: 5e-6})
    self._CheckAgainstNumpy(scipy_fun, lax_fun, args_maker,check_dtypes=False, tol=tol)

  @jtu.sample_product(
    dtype=jtu.dtypes.floating,
  )
  def testPoissonEntropyGrad(self, dtype):
    # Regression test for https://github.com/jax-ml/jax/issues/40969
    mu = np.array([0.0, 1e-25, 1e-3, 0.1, 5.0, 50.0, 150.0, 1e3, 1e6], dtype=dtype)

    def expected_grad(mu):
      if mu == 0:
        return 0.0
      if mu >= 100:  # Derivative of the asymptotic expansion.
        return 1 / (2 * mu) + 1 / (12 * mu ** 2)
      k = np.arange(250)
      logp = osp_stats.poisson.logpmf(k, mu)
      return -np.sum(np.exp(logp) * (k / mu - 1) * logp)

    expected = np.array([expected_grad(float(m)) for m in mu])
    actual = jax.vmap(jax.grad(lsp_stats.poisson.entropy))(mu)
    tol = ({np.float32: 1e-2, np.float64: 1e-4} if jtu.test_device_matches(["tpu"])
           else {np.float32: 1e-3, np.float64: 1e-5})
    self.assertAllClose(actual, expected, check_dtypes=False, rtol=tol)

if __name__ == "__main__":
  absltest.main(testLoader=jtu.JaxTestLoader())
