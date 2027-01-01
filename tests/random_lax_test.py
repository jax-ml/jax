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
import math
from unittest import SkipTest

from absl.testing import absltest
from absl.testing import parameterized

import numpy as np
import scipy.linalg
import scipy.stats

import jax
from jax import grad
from jax import lax
from jax import numpy as jnp
from jax import random
from jax._src import config
from jax._src import core
from jax._src import dtypes
from jax._src.random.core import (
    _bits_to_normal,
    _check_broadcast_shapes,
    _poisson_from_normal,
    _safe_int_to_float,
    _signed_midpoint_and_complement,
)
from jax._src import test_util as jtu
from jax import vmap

from jax._src.random import prng as prng_internal
from jax._src.random import threefry2x32 as threefry2x32_internal

config.parse_flags_with_absl()

jtu.request_cpu_devices(8)

float_dtypes = jtu.dtypes.all_floating
complex_dtypes = jtu.dtypes.complex
int_dtypes = jtu.dtypes.all_integer
uint_dtypes = jtu.dtypes.all_unsigned


@jtu.with_config(jax_legacy_prng_key='allow')
class RandomTestBase(jtu.JaxTestCase):

  def _CheckCollisions(self, samples, nbits):
    fail_prob = 0.01  # conservative bound on statistical fail prob by Chebyshev
    nitems = len(samples)
    nbins = 2 ** nbits
    nexpected = nbins * (1 - ((nbins - 1) / nbins) ** nitems)
    ncollisions = len(np.unique(samples))
    sq_percent_deviation = ((ncollisions - nexpected) / nexpected) ** 2
    self.assertLess(sq_percent_deviation, 1 / np.sqrt(nexpected * fail_prob))

  def _CheckKolmogorovSmirnovCDF(self, samples, cdf, pval=None):
    # conservative bound on statistical fail prob by Kolmo CDF
    # bfloat16 quantization creates much lower p-values in large distributions
    fail_prob = pval or (0.003 if samples.dtype == jnp.bfloat16 else 0.01)
    # TODO(frostig): This reads enable_custom_prng as a proxy for
    # whether RBG keys may be involved, but that's no longer exact.
    if config.enable_custom_prng.value and samples.dtype == jnp.bfloat16:
      return
    # kstest does not understand bfloat16 input, so cast to float32.
    if samples.dtype == jnp.bfloat16:
      samples = samples.astype('float32')
    self.assertGreater(
        scipy.stats.kstest(np.asarray(samples), cdf).pvalue, fail_prob)

  def _CheckChiSquared(self, samples, pmf, *, pval=None):
    if samples.dtype == bool:
      samples = samples.astype(int)
    alpha = pval or 0.01  # significance level, threshold for p-value

    # scipy.stats.chisquare requires the sum of expected and actual to
    # match; this is only the case if we compute the expected frequency
    # at *all* nonzero values of the pmf. We don't know this a priori,
    # so we add extra values past the largest observed value. The number
    # below is empirically enough to get full coverage for the current set
    # of tests. If a new test is added where this is not enough, chisquare()
    # below will error due to the sums of the inputs not matching.
    extra_values = 100
    actual_freq = np.bincount(samples, minlength=samples.max() + extra_values)
    values = np.arange(len(actual_freq))

    expected_freq = pmf(values) * samples.size

    valid = expected_freq > 0
    actual_freq = actual_freq[valid]
    expected_freq = expected_freq[valid]

    _, p_value = scipy.stats.chisquare(actual_freq, expected_freq)
    self.assertGreater(
        p_value, alpha,
        msg=f'Failed chi-squared test with p={p_value}.\n'
            'Expected vs. actual frequencies:\n'
            f'{expected_freq}\n{actual_freq}')

  def make_key(self, seed):
    return random.PRNGKey(seed, impl='threefry2x32')


class CommonRandomTest(RandomTestBase):
  """
  Tests of common functionality that should be run with all PRNG impls.
  """
  @jtu.sample_product(
    num=(None, 6, (6,), (2, 3), (2, 3, 4)),
  )
  def test_split_size_shape(self, num):
    key = self.make_key(0)
    if num is None:
      key_split = jax.random.split(key)
    else:
      key_split = jax.random.split(key, num)

    if num is None:
      self.assertEqual(key_split.shape, (2, *key.shape))
    elif type(num) is tuple:
      self.assertEqual(key_split.shape, (*num, *key.shape))
    else:
      self.assertEqual(key_split.shape, (num, *key.shape))

  @jtu.sample_product(dtype=jtu.dtypes.floating)
  def testNumpyAndXLAAgreeOnFloatEndianness(self, dtype):
    bits_dtype = np.uint32 if jnp.finfo(dtype).bits == 32 else np.uint64
    numpy_bits = np.array(1., dtype).view(bits_dtype)
    xla_bits = jax.jit(
        lambda: lax.bitcast_convert_type(np.array(1., dtype), bits_dtype))()
    self.assertEqual(numpy_bits, xla_bits)

  @jtu.sample_product(
      dtype=float_dtypes, use_jit=[False, True], legacy=[False, True]
  )
  def testRngUniform(self, dtype, use_jit, legacy):
    with config.legacy_random_uniform(legacy):
      key = self.make_key(0)
      rand = random.uniform if not use_jit else jax.jit(
          random.uniform, static_argnames=['shape', 'dtype'])
      samples = rand(key, shape=(10000,), dtype=dtype)
      n_bits = jnp.finfo(dtype).nmant + (0 if legacy else 1)
      self._CheckCollisions(samples, n_bits)
      self._CheckKolmogorovSmirnovCDF(samples, scipy.stats.uniform().cdf)

  @jtu.sample_product(dtype=int_dtypes + uint_dtypes, use_jit=[False, True])
  def testRngRandint(self, dtype, use_jit):
    lo = 5
    hi = 10

    key = self.make_key(0)
    rand = random.randint if not use_jit else jax.jit(
        random.randint, static_argnames=['shape', 'dtype'])
    samples = rand(key, shape=(10000,), minval=lo, maxval=hi, dtype=dtype)
    self.assertTrue(np.all(lo <= samples))
    self.assertTrue(np.all(samples < hi))

  def test_eval_shape_big_random_array(self):
    def f(x):
      return random.normal(self.make_key(x), (int(1e12),))
    with jax.enable_checks(False):  # check_jaxpr will materialize array
      jax.eval_shape(f, 0)  # doesn't error

  @jtu.sample_product(
    type_=["int", "np.array", "jnp.array"],
    seed=[-1, 0, 1, (1 << 32) - 1, (1 << 63) - 1, np.uint64((1 << 64) - 1)],
  )
  def test_prng_jit_invariance(self, seed, type_):
    if type_ == "int" and seed == (1 << 64) - 1:
      self.skipTest("Expected failure: Python int too large.")
    if not config.enable_x64.value and seed > np.iinfo(np.int32).max:
      self.skipTest("Expected failure: Python int too large.")
    type_ = {"int": int, "np.array": np.array, "jnp.array": jnp.array}[type_]
    args_maker = lambda: [type_(seed)]
    f = lambda s: random.key_data(self.make_key(s))
    self._CompileAndCheck(f, args_maker)

  def test_prng_errors(self):
    seed = np.iinfo(np.int64).max + 1
    with self.assertRaises(OverflowError):
      self.make_key(seed)
    with self.assertRaises(OverflowError):
      jax.jit(self.make_key)(seed)

  def test_large_prng(self):
    # https://github.com/jax-ml/jax/issues/11010
    def f():
      return random.uniform(
          self.make_key(3), (308000000, 128), dtype=jnp.bfloat16)

    # TODO(jakevdp): key reuse checks for this OOM because of slice masking.
    # Can we fix this?
    with jax.debug_key_reuse(False):
      # just lower, don't run, takes too long
      jax.jit(f).lower()



_OUT_SHARDING_CASES = [
    ('bernoulli', lambda key, n, s: random.bernoulli(key, p=0.5, shape=(n,), out_sharding=s)),
    ('beta', lambda key, n, s: random.beta(key, 0.2, 5.0, shape=(n,), out_sharding=s)),
    ('bits', lambda key, n, s: random.bits(key, shape=(n,), out_sharding=s)),
    ('ball', lambda key, n, s: random.ball(key, d=3, shape=(n,), out_sharding=s)),
    ('categorical_1', lambda key, n, s: random.categorical(key, jnp.asarray([0.0, 1.0, 2.0]), shape=(n,), out_sharding=s, replace=True)),
    ('categorical_2', lambda key, n, s: random.categorical(key, jnp.ones((n,)), shape=(n,), out_sharding=s, replace=False)),
    ('categorical_3', lambda key, n, s: random.categorical(key, jnp.ones((n, 3), out_sharding=s), shape=(n,), out_sharding=s, replace=True)),
    ('categorical_4', lambda key, n, s: random.categorical(key, jnp.ones((n, 3), out_sharding=s), shape=(n,), out_sharding=s, replace=False)),
    ('cauchy', lambda key, n, s: random.cauchy(key, shape=(n,), out_sharding=s)),
    ('chisquare', lambda key, n, s: random.chisquare(key, df=1.0, shape=(n,), out_sharding=s)),
    ('dirichlet', lambda key, n, s: random.dirichlet(key, jnp.ones(3), shape=(n,), out_sharding=s)),
    ('exponential', lambda key, n, s: random.exponential(key, shape=(n,), out_sharding=s)),
    ('f', lambda key, n, s: random.f(key, dfnum=2.0, dfden=3.0, shape=(n,), out_sharding=s)),
    ('generalized_normal', lambda key, n, s: random.generalized_normal(key, 0.5, shape=(n,), out_sharding=s)),
    ('geometric', lambda key, n, s: random.geometric(key, p=0.5, shape=(n,), out_sharding=s)),
    ('gumbel', lambda key, n, s: random.gumbel(key, shape=(n,), out_sharding=s)),
    ('gumbel_bf16', lambda key, n, s: random.gumbel(key, shape=(n,), dtype=jnp.bfloat16, out_sharding=s)),
    ('gumbel_highest', lambda key, n, s: random.gumbel(key, shape=(n,), dtype=np.float32, mode='highest', out_sharding=s)),
    ('maxwell', lambda key, n, s: random.maxwell(key, shape=(n,), out_sharding=s)),
    ('multivariate_normal', lambda key, n, s: random.multivariate_normal(key, mean=jnp.zeros((n,)), cov=jnp.eye(n), shape=(n,), out_sharding=s)),
    ('laplace', lambda key, n, s: random.laplace(key, shape=(n,), out_sharding=s)),
    ('loggamma', lambda key, n, s: random.loggamma(key, a=2.0, shape=(n,), out_sharding=s)),
    ('logistic', lambda key, n, s: random.logistic(key, shape=(n,), out_sharding=s)),
    ('lognormal', lambda key, n, s: random.lognormal(key, sigma=1.0, shape=(n,), out_sharding=s)),
    ('normal', lambda key, n, s: random.normal(key, shape=(n,), out_sharding=s)),
    ('orthogonal', lambda key, n, s: random.orthogonal(key, n=3, shape=(n,), out_sharding=s)),
    ('permutation', lambda key, n, s: random.permutation(key, n, out_sharding=s)),
    ('pareto', lambda key, n, s: random.pareto(key, b=3.0, shape=(n,), out_sharding=s)),
    ('poisson', lambda key, n, s: random.poisson(key, lam=3.0, shape=(n,), out_sharding=s)),
    ('rademacher', lambda key, n, s: random.rademacher(key, shape=(n,), out_sharding=s)),
    ('randint', lambda key, n, s: random.randint(key, shape=(n,), minval=0, maxval=10, out_sharding=s)),
    ('rayleigh', lambda key, n, s: random.rayleigh(key, shape=(n,), scale=0.5, out_sharding=s)),
    ('t', lambda key, n, s: random.t(key, df=10.0, shape=(n,), out_sharding=s)),
    ('truncated_normal', lambda key, n, s: random.truncated_normal(key, lower=-2., upper=2., shape=(n,), out_sharding=s)),
    ('triangular', lambda key, n, s: random.triangular(key, left=0., mode=0.5, right=1., shape=(n,), out_sharding=s)),
    ('uniform', lambda key, n, s: random.uniform(key, shape=(n,), out_sharding=s)),
    ('gamma', lambda key, n, s: random.gamma(key, a=2.0, shape=(n,), out_sharding=s)),
    ('wald', lambda key, n, s: random.wald(key, mean=1.0, shape=(n,), out_sharding=s)),
]


class RandomOutShardingTest(RandomTestBase):
  """Tests that out_sharding arguments are obeyed for jax.random functions."""

  def _make_sharding(self):
    n = min(jax.device_count(), 4)
    mesh = jtu.create_mesh((n,), ('x',),
                           axis_types=(jax.sharding.AxisType.Explicit,))
    return jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec('x'))

  @parameterized.named_parameters(_OUT_SHARDING_CASES)
  def test_out_sharding(self, fn):
    key = random.key(0)
    sharding = self._make_sharding()
    n = sharding.mesh.shape['x']
    with jax.set_mesh(sharding.mesh):
      result = fn(key, n, sharding)
      jit_result = jax.jit(fn, static_argnums=(1, 2))(key, n, sharding)
    self.assertTrue(result.sharding.is_equivalent_to(sharding, result.ndim))
    self.assertTrue(result.sharding.is_equivalent_to(sharding, jit_result.ndim))

_DTYPE_CASES = [
    ('beta', float, lambda key, dtype: random.beta(key, np.float16(0.5), np.float16(0.5), shape=(10,), dtype=dtype)),
    ('binomial', float, lambda key, dtype: random.binomial(key, np.float16(10.), np.float16(0.5), shape=(10,), dtype=dtype)),
    ('chisquare', float, lambda key, dtype: random.chisquare(key, np.float16(2.0), shape=(10,), dtype=dtype)),
    ('dirichlet', float, lambda key, dtype: random.dirichlet(key, np.ones(3, np.float16), shape=(10,), dtype=dtype)),
    ('double_sided_maxwell', float, lambda key, dtype: random.double_sided_maxwell(key, loc=np.float16(0.), scale=np.float16(1.), shape=(10,), dtype=dtype)),
    ('f', float, lambda key, dtype: random.f(key, np.float16(2.0), np.float16(2.0), shape=(10,), dtype=dtype)),
    ('gamma', float, lambda key, dtype: random.gamma(key, np.float16(2.0), shape=(10,), dtype=dtype)),
    ('geometric', int, lambda key, dtype: random.geometric(key, np.float16(0.5), shape=(10,), dtype=dtype)),
    ('loggamma', float, lambda key, dtype: random.loggamma(key, np.float16(2.0), shape=(10,), dtype=dtype)),
    ('lognormal', float, lambda key, dtype: random.lognormal(key, np.float16(1.0), shape=(10,), dtype=dtype)),
    ('pareto', float, lambda key, dtype: random.pareto(key, np.float16(3.0), shape=(10,), dtype=dtype)),
    ('poisson', int, lambda key, dtype: random.poisson(key, np.float16(3.0), shape=(10,), dtype=dtype)),
    ('randint', int, lambda key, dtype: random.randint(key, shape=(10,), minval=np.int32(0), maxval=np.int32(10), dtype=dtype)),
    ('rayleigh', float, lambda key, dtype: random.rayleigh(key, np.float16(0.5), shape=(10,), dtype=dtype)),
    ('t', float, lambda key, dtype: random.t(key, np.float16(10.0), shape=(10,), dtype=dtype)),
    ('triangular', float, lambda key, dtype: random.triangular(key, np.float16(0.), np.float16(0.5), np.float16(1.), shape=(10,), dtype=dtype)),
    ('truncated_normal', float, lambda key, dtype: random.truncated_normal(key, lower=np.float16(-2.), upper=np.float16(2.), shape=(10,), dtype=dtype)),
    ('uniform', float, lambda key, dtype: random.uniform(key, shape=(10,), minval=np.float16(0.), maxval=np.float16(1.), dtype=dtype)),
    ('wald', float, lambda key, dtype: random.wald(key, np.float16(1.0), shape=(10,), dtype=dtype)),
    ('weibull_min', float, lambda key, dtype: random.weibull_min(key, np.float16(1.0), np.float16(1.0), shape=(10,), dtype=dtype)),
]

def expand_dtype_cases(cases):
  for (name, abstract_type, func) in cases:
    to_test = {int: int_dtypes + uint_dtypes, float: float_dtypes}
    sampled_types = jtu.sample_product_testcases(dtype=to_test[abstract_type])
    for dtype_dict in sampled_types:
      dtype = dtype_dict['dtype']
      yield (f"{name}_{dtype}", abstract_type, dtype, func)

class RandomDtypeTest(RandomTestBase):
  """Tests that dtype arguments are obeyed for jax.random functions."""

  @parameterized.named_parameters(expand_dtype_cases(_DTYPE_CASES))
  @jax.numpy_dtype_promotion('standard')
  def test_dtype(self, abstract_type, dtype, fn):
    key = random.key(0)
    jitted = jax.jit(fn, static_argnums=(1,))
    if dtypes.safe_to_cast(np.float16, dtype):
      result = fn(key, dtype)
      self.assertEqual(result.dtype, dtype)
      jit_result = jitted(key, dtype)
      self.assertEqual(jit_result.dtype, dtype)
    elif abstract_type is float:
      pass
      # No samplers currently do this, but they should!
      # self.assertRaises(dtypes.TypePromotionError, fn, key, dtype)
      # self.assertRaises(dtypes.TypePromotionError, jitted, key, dtype)


_SHAPE_CASES = [
    ('beta', lambda key, shape: random.beta(key, jnp.ones(shape), jnp.ones(shape), shape=shape)),
    ('binomial', lambda key, shape: random.binomial(key, jnp.full(shape, 10.), jnp.full(shape, 0.5), shape=shape)),
    ('chisquare', lambda key, shape: random.chisquare(key, jnp.ones(shape), shape=shape)),
    ('chisquare_approx', lambda key, shape: random.chisquare(key, jnp.ones(shape), shape=shape, method='approximate')),
    # ('double_sided_maxwell', lambda key, shape: random.double_sided_maxwell(key, loc=jnp.zeros(shape), scale=jnp.ones(shape), shape=shape)),
    ('f', lambda key, shape: random.f(key, jnp.ones(shape), jnp.ones(shape), shape=shape)),
    ('gamma', lambda key, shape: random.gamma(key, jnp.ones(shape), shape=shape)),
    ('gamma_approx', lambda key, shape: random.gamma(key, jnp.ones(shape), shape=shape, method='approximate')),
    ('geometric', lambda key, shape: random.geometric(key, jnp.full(shape, 0.5), shape=shape)),
    ('loggamma', lambda key, shape: random.loggamma(key, jnp.ones(shape), shape=shape)),
    ('loggamma_approx', lambda key, shape: random.loggamma(key, jnp.ones(shape), shape=shape, method='approximate')),
    ('lognormal', lambda key, shape: random.lognormal(key, jnp.ones(shape), shape=shape)),
    ('pareto', lambda key, shape: random.pareto(key, jnp.ones(shape), shape=shape)),
    ('poisson', lambda key, shape: random.poisson(key, jnp.ones(shape), shape=shape)),
    ('poisson_approx', lambda key, shape: random.poisson(key, jnp.ones(shape), shape=shape, method='approximate')),
    ('randint', lambda key, shape: random.randint(key, shape=shape, minval=jnp.zeros(shape, jnp.int32), maxval=jnp.full(shape, 10, jnp.int32))),
    ('rayleigh', lambda key, shape: random.rayleigh(key, jnp.ones(shape), shape=shape)),
    ('t', lambda key, shape: random.t(key, jnp.ones(shape), shape=shape)),
    ('triangular', lambda key, shape: random.triangular(key, jnp.zeros(shape), jnp.full(shape, 0.5), jnp.ones(shape), shape=shape)),
    ('truncated_normal', lambda key, shape: random.truncated_normal(key, lower=jnp.full(shape, -2.), upper=jnp.full(shape, 2.), shape=shape)),
    ('uniform', lambda key, shape: random.uniform(key, shape=shape, minval=jnp.zeros(shape), maxval=jnp.ones(shape))),
    ('wald', lambda key, shape: random.wald(key, jnp.ones(shape), shape=shape)),
    ('weibull_min', lambda key, shape: random.weibull_min(key, jnp.ones(shape), jnp.ones(shape), shape=shape)),
]


class RandomShapeTest(RandomTestBase):
  """Tests that shape arguments are obeyed for jax.random functions."""

  @parameterized.named_parameters(_SHAPE_CASES)
  def test_shape(self, fn):
    key = random.key(0)
    shape = (3, 4)
    result = fn(key, shape)
    self.assertEqual(result.shape, shape)
    jit_result = jax.jit(fn, static_argnums=(1,))(key, shape)
    self.assertEqual(jit_result.shape, shape)

  def test_f_broadcasted_parameters(self):
    key = random.key(0)
    shape = (3, 4)
    dfnum = jnp.ones(shape[-1:])
    f_jit = jax.jit(random.f, static_argnames=['shape'])

    with jax.numpy_rank_promotion('allow'):
      self.assertEqual(random.f(key, dfnum, 1., shape=shape).shape, shape)
      self.assertEqual(f_jit(key, dfnum, 1., shape=shape).shape, shape)


class DistributionsTest(RandomTestBase):
  """
  Tests of distribution statistics that need only be run with the default PRNG.

  We limit this to the default PRNG to avoid repeated execution of very costly
  tests. So long as the input bits are valid (as tested in BasicRandomTest) then
  the distribution logic tested here will apply correctly.
  """
  @jtu.sample_product(
      dtype=float_dtypes,
      use_jit=[False, True],
      legacy=[False, True],
  )
  def testUniformExactBits(self, dtype, use_jit, legacy):
    expected_bits = {
        (jnp.bfloat16, True): np.array(
            [0x3F26, 0x3F12, 0x3E20, 0x3E50, 0x3F36,
             0x3E84, 0x3EF8, 0x3F7E, 0x3EC4, 0x3F56],
            dtype=np.uint16,
        ),
        (jnp.bfloat16, False): np.array(
            [0x3F27, 0x3F12, 0x3E20, 0x3E54, 0x3F37,
             0x3E86, 0x3EFA, 0x3F7E, 0x3EC6, 0x3F56],
            dtype=np.uint16,
        ),
        (np.float16, True): np.array(
            [0x34F8, 0x32D0, 0x2B00, 0x3940, 0x3370,
             0x3694, 0x3B52, 0x3A66, 0x2E50, 0x38EE],
            dtype=np.uint16,
        ),
        (np.float16, False): np.array(
            [0x34FA, 0x32D0, 0x2B10, 0x3941, 0x3374,
             0x3694, 0x3B53, 0x3A67, 0x2E58, 0x38EE],
            dtype=np.uint16,
        ),
        (np.float32, True): np.array(
            [0x3F729A4E, 0x3F7A8436, 0x3EAA221C, 0x3EEFF550, 0x3F11E43A,
             0x3E2979A0, 0x3E9ED1D4, 0x3F3081CC, 0x3F3F2C18, 0x3E2F1E70],
            dtype=np.uint32,
        ),
        (np.float32, False): np.array(
            [0x3F729A4F, 0x3F7A8436, 0x3EAA221C, 0x3EEFF550, 0x3F11E43B,
             0x3E2979A4, 0x3E9ED1D4, 0x3F3081CC, 0x3F3F2C19, 0x3E2F1E74],
            dtype=np.uint32,
        ),
        (np.float64, True): np.array(
            [0x3FDAC80056666E90, 0x3FCBAF91C7E6ED88,
             0x3FEEE3E9D53441C8, 0x3FE2624EF17C9D1A,
             0x3FE107FFD8233B78, 0x3FD6B6C4379C215C,
             0x3FEC419C0A55AC80, 0x3FE43DEF49A22DD6,
             0x3FE114E3E606F160, 0x3FC8881D488D6BD0],
            dtype=np.uint64,
        ),
        (np.float64, False): np.array(
            [0x3FDAC80056666E92, 0x3FCBAF91C7E6ED88,
             0x3FEEE3E9D53441C8, 0x3FE2624EF17C9D1B,
             0x3FE107FFD8233B78, 0x3FD6B6C4379C215E,
             0x3FEC419C0A55AC81, 0x3FE43DEF49A22DD6,
             0x3FE114E3E606F160, 0x3FC8881D488D6BD0],
            dtype=np.uint64,
        ),
    }[(dtype, legacy)]
    key = self.make_key(0)
    rand = (
        random.uniform
        if not use_jit
        else jax.jit(random.uniform, static_argnames=['shape', 'dtype'])
    )
    with config.threefry_partitionable(True), config.legacy_random_uniform(legacy):
      samples = rand(key, shape=(10,), dtype=dtype)
    actual_bits = lax.bitcast_convert_type(samples, expected_bits.dtype)
    self.assertArraysEqual(actual_bits, expected_bits)

  @jtu.sample_product(dtype=float_dtypes, use_jit=[False, True], mode=['low', 'high', 'highest'])
  def testNormal(self, dtype, use_jit, mode):
    key = self.make_key(0)
    rand = random.normal if not use_jit else jax.jit(
        random.normal, static_argnames=['shape', 'dtype', 'mode'])
    samples = rand(key, shape=(10000,), dtype=dtype, mode=mode)
    self._CheckKolmogorovSmirnovCDF(samples, scipy.stats.norm().cdf)

  def testNormalBfloat16(self):
    # Passing bfloat16 as dtype string.
    # https://github.com/jax-ml/jax/issues/6813
    res_bfloat16_str = random.normal(self.make_key(0), dtype='bfloat16')
    res_bfloat16 = random.normal(self.make_key(0), dtype=jnp.bfloat16)
    self.assertAllClose(res_bfloat16, res_bfloat16_str)

  @jtu.sample_product(dtype=complex_dtypes, use_jit=[False, True], mode=['low', 'high', 'highest'])
  def testNormalComplex(self, dtype, use_jit, mode):
    key = self.make_key(0)
    rand = random.normal if not use_jit else jax.jit(
        random.normal, static_argnames=['shape', 'dtype', 'mode'])
    samples = rand(key, shape=(10000,), dtype=dtype, mode=mode)
    self._CheckKolmogorovSmirnovCDF(jnp.real(samples), scipy.stats.norm(scale=1/np.sqrt(2)).cdf)
    self._CheckKolmogorovSmirnovCDF(jnp.imag(samples), scipy.stats.norm(scale=1/np.sqrt(2)).cdf)
    self.assertEqual(dtype, samples.dtype)

  def testSamplingModeConfigFlags(self):
    key = self.make_key(42)
    n_low = random.normal(key, shape=(128,), dtype=np.float32, mode='low')
    n_high = random.normal(key, shape=(128,), dtype=np.float32, mode='high')
    n_highest = random.normal(key, shape=(128,), dtype=np.float32, mode='highest')

    # Default mode preserves the existing `uniform` + `erf_inv` behavior.
    lo = np.nextafter(np.float32(-1.0), np.float32(0.0))
    expected_default = np.float32(np.sqrt(2.0)) * lax.erf_inv(
        random.uniform(key, shape=(128,), dtype=np.float32, minval=lo, maxval=np.float32(1.0))
    )
    self.assertArraysEqual(random.normal(key, shape=(128,), dtype=np.float32), n_low)
    self.assertArraysEqual(n_low, expected_default)

    # `mode="highest"` draws two bit streams via `num_streams=2`.
    streams = random.bits(key, shape=(128,), dtype=np.uint32, num_streams=2)
    self.assertArraysEqual(
        n_highest, _bits_to_normal(streams, np.float32, mode='highest')
    )

    normal_jit = jax.jit(
        lambda k: random.normal(k, shape=(128,), dtype=np.float32)
    )
    self.assertArraysEqual(normal_jit(key), n_low)

    for mode, expected_n in [('high', n_high), ('highest', n_highest)]:
      with config.random_normal_mode(mode):
        self.assertArraysEqual(
            random.normal(key, shape=(128,), dtype=np.float32), expected_n
        )
        self.assertArraysEqual(normal_jit(key), expected_n)

  def testBitsToNormalHighAndHighestTails(self):
    # TPU < v5 and TPU v5e use a lower-precision hardware `log` approximation.
    rtol = (
        2e-5
        if (
            jtu.is_device_tpu()
            and (not jtu.is_device_tpu_at_least(5) or jtu.is_device_tpu(5, 'e'))
        )
        else 5e-7
    )
    # `mode="high"` keeps all 4096 tail inputs distinct, strictly ordered,
    # symmetric between positive and negative tails, and close to the exact
    # normal quantiles.
    pos_tail_high = jnp.uint32(0x7FFFFFFF) - jnp.arange(4096, dtype=jnp.uint32)
    neg_tail_high = jnp.uint32(0xFFFFFFFF) - jnp.arange(4096, dtype=jnp.uint32)
    z_pos_high = np.asarray(_bits_to_normal(pos_tail_high, np.float32, mode='high'))
    z_neg_high = np.asarray(_bits_to_normal(neg_tail_high, np.float32, mode='high'))

    self.assertEqual(len(np.unique(z_pos_high)), 4096)
    self.assertTrue(np.all(np.diff(z_pos_high) < 0))
    self.assertArraysEqual(z_neg_high, -z_pos_high)
    expected_tail = scipy.stats.norm.isf((2 * np.arange(4096) + 1) * 2.0 ** -33)
    self.assertAllClose(z_pos_high, expected_tail.astype(np.float32), rtol=rtol)

    # `mode="highest"` uses 64 random bits to extend tail reach past +/-9.0 in
    # pure 32-bit floating-point arithmetic.
    hi_pos_ext = jnp.full((4096,), 0x7FFFFFFF, dtype=jnp.uint32)
    hi_neg_ext = jnp.full((4096,), 0xFFFFFFFF, dtype=jnp.uint32)
    lo_ext = jnp.uint32(0xFFFFFFFF) - jnp.arange(4096, dtype=jnp.uint32)
    z_pos_highest = np.asarray(
        _bits_to_normal((hi_pos_ext, lo_ext), np.float32, mode='highest')
    )
    z_neg_highest = np.asarray(
        _bits_to_normal((hi_neg_ext, lo_ext), np.float32, mode='highest')
    )
    self.assertArraysEqual(z_neg_highest, -z_pos_highest)
    self.assertTrue(np.all(np.diff(z_pos_highest) <= 0))
    expected_tail_highest = scipy.stats.norm.isf(
        (2 * np.arange(4096, dtype=np.float64) + 1) * 2.0 ** -65
    )
    self.assertAllClose(z_pos_highest, expected_tail_highest.astype(np.float32), rtol=rtol)
    self.assertGreater(float(z_pos_highest[0]), 9.09)

  def testSignedMidpointRoundingToOne(self):
    # TPU < v5 and TPU v5e use a lower-precision hardware `log` approximation.
    rtol = (
        2e-5
        if (
            jtu.is_device_tpu()
            and (not jtu.is_device_tpu_at_least(5) or jtu.is_device_tpu(5, 'e'))
        )
        else 5e-7
    )
    # For the top 64 values of `k` (`2^31 - 64 .. 2^31 - 1`), `2 * k + 1`
    # rounds up to `2^32` in float32, so `abs_x == 1.0`. Because `q_int` is in
    # `1 .. 127`, `q` has zero rounding error and `_bits_to_normal` still maps
    # all 64 inputs to distinct, finite, symmetric tail values.
    pos_round_to_one = jnp.uint32(0x7FFFFFFF) - jnp.arange(64, dtype=jnp.uint32)
    neg_round_to_one = jnp.uint32(0xFFFFFFFF) - jnp.arange(64, dtype=jnp.uint32)
    x_pos, abs_x_pos, q_pos = _signed_midpoint_and_complement(
        pos_round_to_one, np.float32, mode='high'
    )
    x_neg, abs_x_neg, q_neg = _signed_midpoint_and_complement(
        neg_round_to_one, np.float32, mode='high'
    )
    self.assertArraysEqual(np.asarray(abs_x_pos), np.ones(64, dtype=np.float32))
    self.assertArraysEqual(np.asarray(abs_x_neg), np.ones(64, dtype=np.float32))
    self.assertArraysEqual(np.asarray(x_pos), np.ones(64, dtype=np.float32))
    self.assertArraysEqual(np.asarray(x_neg), -np.ones(64, dtype=np.float32))
    expected_q = ((2 * np.arange(64) + 1) * 2.0 ** -32).astype(np.float32)
    self.assertArraysEqual(np.asarray(q_pos), expected_q)
    self.assertArraysEqual(np.asarray(q_neg), expected_q)

    z_pos = np.asarray(_bits_to_normal(pos_round_to_one, np.float32, mode='high'))
    z_neg = np.asarray(_bits_to_normal(neg_round_to_one, np.float32, mode='high'))
    self.assertTrue(np.all(np.isfinite(z_pos)))
    self.assertEqual(len(np.unique(z_pos)), 64)
    self.assertTrue(np.all(np.diff(z_pos) < 0))
    self.assertArraysEqual(z_neg, -z_pos)
    expected_z = scipy.stats.norm.isf((2 * np.arange(64) + 1) * 2.0 ** -33)
    self.assertAllClose(z_pos, expected_z.astype(np.float32), rtol=rtol)

    # Symmetrically, for `k` in `0 .. 63` near `x = 0`, `q_int` rounds up to
    # `2^32` so `q == 1.0`, while `x` has zero rounding error.
    center_pos = jnp.arange(64, dtype=jnp.uint32)
    center_neg = jnp.uint32(0x80000000) + jnp.arange(64, dtype=jnp.uint32)
    x_cpos, _, q_cpos = _signed_midpoint_and_complement(
        center_pos, np.float32, mode='high'
    )
    x_cneg, _, q_cneg = _signed_midpoint_and_complement(
        center_neg, np.float32, mode='high'
    )
    self.assertArraysEqual(np.asarray(q_cpos), np.ones(64, dtype=np.float32))
    self.assertArraysEqual(np.asarray(q_cneg), np.ones(64, dtype=np.float32))
    self.assertArraysEqual(np.asarray(x_cpos), expected_q)
    self.assertArraysEqual(np.asarray(x_cneg), -expected_q)

    z_cpos = np.asarray(_bits_to_normal(center_pos, np.float32, mode='high'))
    z_cneg = np.asarray(_bits_to_normal(center_neg, np.float32, mode='high'))
    self.assertEqual(len(np.unique(z_cpos)), 64)
    self.assertTrue(np.all(np.diff(z_cpos) > 0))
    self.assertArraysEqual(z_cneg, -z_cpos)
    self.assertAllClose(
        z_cpos[0], np.float32(np.sqrt(np.pi / 2.0) * 2.0 ** -32), rtol=1e-5
    )

  @jtu.skip_on_devices('tpu')
  def testBitsToNormalFloat64(self):
    with jax.enable_x64():
      pos64 = jnp.uint64(0x7FFFFFFFFFFFFFFF) - jnp.arange(4096, dtype=jnp.uint64)
      neg64 = jnp.uint64(0xFFFFFFFFFFFFFFFF) - jnp.arange(4096, dtype=jnp.uint64)
      z64_pos = np.asarray(_bits_to_normal(pos64, np.float64, mode='high'))
      z64_neg = np.asarray(_bits_to_normal(neg64, np.float64, mode='high'))
      self.assertEqual(len(np.unique(z64_pos)), 4096)
      self.assertTrue(np.all(np.diff(z64_pos) < 0))
      self.assertArraysEqual(z64_neg, -z64_pos)
      expected_tail64 = scipy.stats.norm.isf(
          (2 * np.arange(4096, dtype=np.float64) + 1) * 2.0 ** -65
      )
      self.assertAllClose(z64_pos, expected_tail64, rtol=1e-14)

      hi64_pos = jnp.full((4096,), 0x7FFFFFFFFFFFFFFF, dtype=jnp.uint64)
      hi64_neg = jnp.full((4096,), 0xFFFFFFFFFFFFFFFF, dtype=jnp.uint64)
      lo64_ext = jnp.uint64(0xFFFFFFFFFFFFFFFF) - jnp.arange(4096, dtype=jnp.uint64)
      z128_pos = np.asarray(
          _bits_to_normal((hi64_pos, lo64_ext), np.float64, mode='highest')
      )
      z128_neg = np.asarray(
          _bits_to_normal((hi64_neg, lo64_ext), np.float64, mode='highest')
      )
      self.assertArraysEqual(z128_neg, -z128_pos)
      self.assertTrue(np.all(np.diff(z128_pos) < 0))
      self.assertGreater(float(z128_pos[0]), 13.10)

  def testBitsToNormalBfloat16Tails(self):
    # In bfloat16, `mode="low"` never samples past +/-2.63; `mode="high"`
    # matches the expected two-tail probability above 3.0.
    key = jax.random.key(0)
    num_chunks, chunk_size = 64, 4096
    threshold = jnp.bfloat16(3.0)
    low_hits = int(
        jax.lax.map(
            lambda k: (
                jnp.abs(random.normal(k, (chunk_size,), dtype=jnp.bfloat16, mode='low'))
                > threshold
            ).sum(),
            random.split(key, num_chunks),
        ).sum()
    )
    high_hits = int(
        jax.lax.map(
            lambda k: (
                jnp.abs(random.normal(k, (chunk_size,), dtype=jnp.bfloat16, mode='high'))
                > threshold
            ).sum(),
            random.split(key, num_chunks),
        ).sum()
    )
    self.assertEqual(low_hits, 0)
    expected_prob = 2.0 * scipy.stats.norm.sf(float(threshold))
    empirical_prob = high_hits / (num_chunks * chunk_size)
    self.assertAllClose(empirical_prob, expected_prob, rtol=0.15)

  @jtu.sample_product(
      dtype=float_dtypes,
      use_jit=[False, True],
      mode=['low', 'high'],
  )
  def testTruncatedNormal(self, dtype, use_jit, mode):
    key = self.make_key(0)
    rand = random.truncated_normal if not use_jit else jax.jit(
        random.truncated_normal, static_argnames=['shape', 'dtype', 'mode'])
    samples = rand(
        key, lower=-0.3, upper=0.3, shape=(10000,), dtype=dtype, mode=mode
    )
    self.assertTrue(np.min(samples) > -0.3)
    self.assertTrue(np.max(samples) < 0.3)
    self._CheckKolmogorovSmirnovCDF(samples, scipy.stats.truncnorm(-0.3, 0.3).cdf)

  def testLowProbabilityTruncatedNormal(self):
    # Sensitive to fixed-point grid quantization and `floats == 0` clamping in
    # `uniform(minval=a, maxval=b)` when sampling into the tails.
    dtype = jnp.bfloat16
    nmant = jnp.finfo(dtype).nmant
    probs = [x * 2**-nmant for x in [0.125, 0.75, 1.25, 2.125]]
    num_samples = 1024 * 128
    num_groups = 64
    key = self.make_key(0)
    lower, upper = -10.0, 10.0
    dist = scipy.stats.truncnorm(lower, upper)
    upper_thresholds = np.array([[dist.isf(p) for p in probs]], dtype=dtype)
    lower_thresholds = np.array([[dist.ppf(p) for p in probs]], dtype=dtype)

    def compute_counts(key):
      v = random.truncated_normal(
          key,
          lower=lower,
          upper=upper,
          shape=(num_samples, 1),
          dtype=dtype,
          mode='high',
      )
      return (v > upper_thresholds).sum(axis=0), (v < lower_thresholds).sum(
          axis=0
      )

    upper_pts, lower_pts = jax.lax.map(
        compute_counts, random.split(key, num_groups)
    )
    upper_probs = [
        float(x) / (num_samples * num_groups) for x in upper_pts.sum(axis=0)
    ]
    lower_probs = [
        float(x) / (num_samples * num_groups) for x in lower_pts.sum(axis=0)
    ]
    np.testing.assert_allclose(upper_probs, probs, rtol=0.25, atol=0)
    np.testing.assert_allclose(lower_probs, probs, rtol=0.25, atol=0)

  @jtu.sample_product(
      dtype=float_dtypes,
      sign=[-1, 1],
  )
  def testTruncatedNormalTailRounding(self, dtype, sign):
    # Sensitive to rounding in `floats * (b - a) + a` inside `uniform`:
    # When `a = erf(lower / sqrt(2))` is close to +/-1 (but not yet saturated),
    # adding `a` loses mantissa precision and rounds `u` to +/-1.0 with
    # probability ~ ulp(1.0) / (2 * (b - a)), which `erf_inv` maps to +/-inf and
    # `clip` clamps to a point-mass spike at the far boundary.
    key = self.make_key(0)
    abs_lo, abs_hi = {
        jnp.bfloat16: (2.0, 5.0),
        jnp.float16: (2.5, 5.0),
        jnp.float32: (4.5, 6.0),
        jnp.float64: (7.5, 9.0),
    }[dtype]
    lower, upper = (abs_lo, abs_hi) if sign > 0 else (-abs_hi, -abs_lo)
    n = 1000 if dtype == jnp.bfloat16 else 10000
    samples = random.truncated_normal(
        key, lower=lower, upper=upper, shape=(n,), dtype=dtype, mode='high'
    )
    far_bound = jnp.nextafter(
        jnp.array(upper if sign > 0 else lower, dtype=dtype),
        jnp.array(-jnp.inf if sign > 0 else jnp.inf, dtype=dtype),
    )
    # True probability of landing in the `far_bound` ULP is < 1e-5; samples
    # should not pile up at `far_bound`.
    self.assertEqual(int(jnp.sum(samples == far_bound)), 0)
    self._CheckKolmogorovSmirnovCDF(
        samples, scipy.stats.truncnorm(lower, upper).cdf
    )

  @jtu.sample_product(
      dtype=float_dtypes,
      sign=[-1, 1],
      semi_infinite=[False, True],
  )
  def testTruncatedNormalExtremeBounds(self, dtype, sign, semi_infinite):
    # Regression test for https://github.com/jax-ml/jax/issues/10951
    # Beyond the threshold where `erf(x / sqrt(2))` rounds to +/-1.0, `a == b == +/-1`,
    # causing `erf_inv(u)` to return +/-inf and clamping all samples to the
    # wrong boundary (`upper` when sign > 0, `lower` when sign < 0).
    key = self.make_key(0)
    abs_lo = {
        jnp.bfloat16: 3.5,
        jnp.float16: 4.0,
        jnp.float32: 5.5,
        jnp.float64: 8.5,
    }[dtype]
    abs_hi = np.inf if semi_infinite else 100.0
    lower, upper = (abs_lo, abs_hi) if sign > 0 else (-abs_hi, -abs_lo)
    samples = random.truncated_normal(
        key, lower=lower, upper=upper, shape=(1000,), dtype=dtype, mode='high'
    )
    # For a standard normal truncated to [abs_lo, abs_hi] in the far tail,
    # E[|X|] = abs_lo + 1 / abs_lo - O(1 / abs_lo^3), and >99.9% of mass lies
    # within [abs_lo, abs_lo + 2].
    expected_abs_mean = abs_lo + 1.0 / abs_lo
    self.assertAllClose(
        jnp.abs(samples).mean(),
        jnp.array(expected_abs_mean, dtype=dtype),
        rtol=0.05,
        atol=0.05,
    )
    self.assertTrue(jnp.all(jnp.abs(samples) < abs_lo + 3.0))

  @jtu.sample_product(
    [dict(shape=shape, replace=replace, axis=axis,
          input_range_or_shape=input_range_or_shape)
      for shape in [(), (5,), (4, 5), (0,), (2, 0)]
      for replace in [True, False]
      for input_range_or_shape in [100, (10, 10), (10, 5, 2), 1, (1, 5)]
      for is_range in [type(input_range_or_shape) is int]
      for ndim in [1 if is_range else len(input_range_or_shape)]
      for axis in range(-ndim, ndim or 1)
      for ninputs in [input_range_or_shape if is_range else input_range_or_shape[axis]]
      if replace or math.prod(shape) <= ninputs
    ],
    dtype=jtu.dtypes.floating + jtu.dtypes.integer,
    weighted=[True, False],
    mode=[None, 'low', 'high']
  )
  def testChoice(self, dtype, input_range_or_shape, shape, replace, weighted, axis, mode):
    # This is the function API that we test against (note that self.rng().choice differs)
    np_choice = np.random.default_rng(0).choice
    p_dtype = dtypes.to_inexact_dtype(dtype)

    key = lambda: self.make_key(0)
    is_range = type(input_range_or_shape) is int
    x = (input_range_or_shape if is_range else
         self.rng().permutation(np.arange(math.prod(
           input_range_or_shape), dtype=dtype)).reshape(input_range_or_shape))
    N = x if is_range else x.shape[axis]
    if weighted:
      p = np.arange(N, dtype=p_dtype) + 1
      p /= p.sum()
    else:
      p = None
    rand = lambda key, x: random.choice(key, x, shape, replace, p, axis, mode=mode)
    sample = rand(key(), x)
    if not is_range:
      self.assertEqual(dtype, sample.dtype)
    expected_shape = np.shape(np_choice(x, shape or None, replace, p, axis))
    self.assertEqual(expected_shape, sample.shape)
    expected_dtype = dtypes.result_type(int if is_range else x)
    self.assertEqual(expected_dtype, sample.dtype)
    if not replace and math.prod(shape) > 1:
      def lsort(x):
        if not math.prod(x.shape): return x
        ind = np.lexsort(np.swapaxes(x, axis, -1).reshape((-1, x.shape[axis])))
        return jnp.take(x, ind, axis)
      self.assertArraysEqual(lsort(sample), lsort(np.unique(sample, axis=axis)))
    self.assertArraysEqual(sample, rand(key(), np.array(x)))
    self.assertArraysEqual(sample, jax.jit(rand, static_argnames=
      'x' if is_range else None)(key(), x))

  @jtu.sample_product(
    [dict(range_or_shape=range_or_shape, axis=axis)
      for range_or_shape in [0, 1, 100, (0,), (1,), (100,),
                             (10, 10), (10, 5, 2), (0, 5), (1, 5)]
      for ndim in [1 if type(range_or_shape) is int else len(range_or_shape)]
      for axis in range(-ndim, ndim or 1)
    ],
    dtype=jtu.dtypes.floating + jtu.dtypes.integer,
    independent=[True, False],
  )
  def testPermutation(self, dtype, range_or_shape, axis, independent):
    key = lambda: self.make_key(0)
    is_range = type(range_or_shape) is int
    x = (range_or_shape if is_range else
         self.rng().permutation(np.arange(
           math.prod(range_or_shape), dtype=dtype)).reshape(range_or_shape))
    shape = ((range_or_shape,) if is_range else range_or_shape)
    x_ = np.copy(x)
    rand = lambda key, x: random.permutation(key, x, axis, independent=independent)
    perm = rand(key(), x)
    if shape[axis] >= 10:
      self.assertFalse(np.all(perm == x))  # seems unlikely!
    arr = np.arange(x) if is_range else x
    def lsort(x):
      if not math.prod(x.shape): return x
      ind = np.lexsort(np.swapaxes(x, axis, -1).reshape((-1, x.shape[axis])))
      return jnp.take(x, ind, axis)
    if not independent:
      self.assertArraysEqual(lsort(arr), lsort(perm), check_dtypes=not is_range)
    if independent and (arr.shape[axis] > 4) and (arr.size // arr.shape[axis] > 4):
      # Check for independent shuffling if there are >4 vectors of size >4.
      # Chance of false positive is 1 in (5!)^4
      with self.assertRaises(AssertionError):
        self.assertArraysEqual(lsort(arr), lsort(perm), check_dtypes=not is_range)
    self.assertArraysEqual(x_, x)
    self.assertArraysEqual(perm, rand(key(), np.array(x)))
    self.assertArraysEqual(perm, jax.jit(rand, static_argnames=
      'x' if is_range else None)(key(), x))

  def testPermutationErrors(self):
    key = self.make_key(0)
    with self.assertRaises(ValueError):
      random.permutation(key, 10, axis=3)
    with self.assertRaises(TypeError):
      random.permutation(key, 10.)
    with self.assertRaises(core.ConcretizationTypeError):
      jax.jit(random.permutation)(key, 10)

  @jtu.sample_product(
    p=[0.1, 0.5, 0.9],
    dtype=jtu.dtypes.floating,
    mode=[None, 'low', 'high'],
    use_jit=[False, True],
    legacy=[False, True],
  )
  def testBernoulli(self, p, dtype, mode, use_jit, legacy):
    with config.legacy_random_uniform(legacy):
      key = self.make_key(0)
      p = np.array(p, dtype=dtype)
      kwds = {} if mode is None else {'mode': mode}
      rand = random.bernoulli if not use_jit else jax.jit(
          random.bernoulli, static_argnames=['shape', 'mode'])
      samples = rand(key, p, shape=(10000,), **kwds)
      self._CheckChiSquared(samples, scipy.stats.bernoulli(p).pmf)

  @jtu.sample_product(
    [dict(p=p, axis=axis)
      for (p, axis) in [
        ([.25] * 4, -1),
        ([.1, .2, .3, .4], -1),
        ([[.5, .5], [.1, .9]], 1),
        ([[.5, .1], [.5, .9]], 0),
      ]
    ],
    sample_shape=[(10000,), (5000, 2)],
    mode=[None, 'low', 'high', 'highest'],
    dtype=jtu.dtypes.floating,
    use_jit=[False, True],
  )
  def testCategorical(self, p, axis, dtype, sample_shape, mode, use_jit):
    key = self.make_key(0)
    p = np.array(p, dtype=dtype)
    logits = np.log(p) - 42 # test unnormalized
    out_shape = tuple(np.delete(logits.shape, axis))
    shape = sample_shape + out_shape
    rand = random.categorical if not use_jit else jax.jit(
        random.categorical, static_argnames=['shape', 'axis', 'mode'])
    samples = rand(key, logits, shape=shape, axis=axis, mode=mode)

    if axis < 0:
      axis += len(logits.shape)

    assert samples.shape == shape
    samples = jnp.reshape(samples, (10000,) + out_shape)
    if len(p.shape[:-1]) > 0:
      ps = np.transpose(p, (1, 0)) if axis == 0 else p
      for cat_samples, cat_p in zip(samples.transpose(), ps):
        pmf = lambda x: np.where(x < len(cat_p), cat_p[np.minimum(len(cat_p) - 1, x)], 0.0)
        self._CheckChiSquared(cat_samples, pmf=pmf)
    else:
      pmf = lambda x: np.where(x < len(p), p[np.minimum(len(p) - 1, x)], 0.0)
      self._CheckChiSquared(samples, pmf=pmf)

  @jtu.sample_product(
    logits_shape=[(7,), (8, 9), (10, 11, 12)],
    prefix_shape=[(2,), (3, 4), (5, 6)],
  )
  def testCategoricalWithoutReplacement(self, logits_shape, prefix_shape):
    key = random.key(0)

    key, subkey = random.split(key)
    logits = random.normal(subkey, logits_shape)

    key, subkey = random.split(key)
    axis = random.randint(subkey, (), -len(logits_shape), len(logits_shape))

    dists_shape = tuple(np.delete(logits_shape, axis))
    n_categories = logits_shape[axis]
    shape = prefix_shape + dists_shape
    prefix_size = math.prod(prefix_shape)

    if n_categories < prefix_size:
      with self.assertRaisesRegex(ValueError, "Number of samples without replacement"):
        random.categorical(key, logits, axis=axis, shape=shape, replace=False)

    else:
      output = random.categorical(key, logits, axis=axis, shape=shape, replace=False)
      self.assertEqual(output.shape, shape)
      assert (0 <= output).all()
      assert (output < n_categories).all()
      flat = output.reshape((prefix_size, math.prod(dists_shape)))
      counts = jax.vmap(partial(jnp.bincount, length=n_categories), 1)(flat)
      assert (counts <= 1).all()

  def testBernoulliShape(self):
    key = self.make_key(0)
    with jax.numpy_rank_promotion('allow'):
      x = random.bernoulli(key, np.array([0.2, 0.3]), shape=(3, 2))
    assert x.shape == (3, 2)

  def testBernoulliSmallProbabilty(self):
    # Regression test for https://github.com/jax-ml/jax/issues/28017
    key = jax.random.key(0)

    # Choose such that N * p is much less than 1.
    p = jnp.float32(1E-10)
    N = int(1E8)

    # mode='low' fails for p<~1E-7 in float32
    samples = jax.random.bernoulli(key, p=p, shape=N, mode='low')
    self.assertNotEqual(samples.sum(), 0)

    # mode='high' is good up to p<~1E-14 in float32
    samples = jax.random.bernoulli(key, p=p, shape=N, mode='high')
    self.assertEqual(samples.sum(), 0)


  @jtu.sample_product(
    a=[0.2, 5.],
    b=[0.2, 5.],
    dtype=[np.float64],  # NOTE: KS test fails with float32
    use_jit=[False, True],
    method=['approximate', 'exact'],
  )
  def testBeta(self, a, b, dtype, use_jit, method):
    if not config.enable_x64.value:
      raise SkipTest("skip test except on X64")
    key = self.make_key(0)
    rand = random.beta if not use_jit else jax.jit(
        random.beta, static_argnames=['shape', 'dtype', 'method'])
    samples = rand(key, a, b, shape=(10000,), dtype=dtype, method=method)
    self._CheckKolmogorovSmirnovCDF(samples, scipy.stats.beta(a, b).cdf)

  def testBetaInvalidMethod(self):
    key = self.make_key(0)
    with self.assertRaisesRegex(ValueError, "method argument to `beta`"):
      random.beta(key, 1.0, 1.0, method='nonsense')

  @jtu.sample_product(method=['approximate', 'exact'])
  @jtu.skip_on_devices("tpu")  # TPU precision causes issues.
  def testBetaSmallParameters(self, method, dtype=np.float32):
    # Regression test for beta version of https://github.com/jax-ml/jax/issues/9896
    key = self.make_key(0)
    a, b = 0.0001, 0.0002
    samples = random.beta(key, a, b, shape=(100,), dtype=dtype, method=method)

    # With such small parameters, all samples should be exactly zero or one.
    tol = 5E-2 if jtu.test_device_matches(["tpu"]) else 1E-3

    zeros = samples[samples < 0.5]
    self.assertAllClose(zeros, jnp.zeros_like(zeros), atol=tol)

    ones = samples[samples >= 0.5]
    self.assertAllClose(ones, jnp.ones_like(ones), atol=tol)

  @jtu.sample_product(dtype=float_dtypes, use_jit=[False, True])
  def testCauchy(self, dtype, use_jit):
    key = self.make_key(0)
    rand = random.cauchy if not use_jit else jax.jit(
        random.cauchy, static_argnames=['shape', 'dtype'])
    samples = rand(key, shape=(10000,), dtype=dtype)
    self._CheckKolmogorovSmirnovCDF(samples, scipy.stats.cauchy().cdf)

  @jtu.sample_product(
    alpha=[np.array([0.2, 1., 5.]),],
    dtype=jtu.dtypes.floating,
    use_jit=[False, True],
  )
  @jtu.skip_on_devices("tpu")  # TODO(mattjj): slow compilation times
  def testDirichlet(self, alpha, dtype, use_jit):
    key = self.make_key(0)
    num_samples = 10000
    rand = random.dirichlet if not use_jit else jax.jit(
        random.dirichlet, static_argnames=['shape', 'dtype'])
    samples = rand(key, alpha, shape=(num_samples,), dtype=dtype)
    self.assertAllClose(samples.sum(-1), np.ones(num_samples, dtype=dtype))
    alpha_sum = sum(alpha)
    for i, a in enumerate(alpha):
      self._CheckKolmogorovSmirnovCDF(samples[..., i],
                                      scipy.stats.beta(a, alpha_sum - a).cdf,
                                      pval=0.003)

  @jtu.skip_on_devices("tpu")  # lower accuracy leads to failures.
  def testDirichletSmallAlpha(self, dtype=np.float32):
    # Regression test for https://github.com/jax-ml/jax/issues/9896
    key = self.make_key(0)
    alpha = 0.00001 * jnp.ones(3)
    samples = random.dirichlet(key, alpha, shape=(100,), dtype=dtype)

    # Check that results lie on the simplex.
    self.assertAllClose(samples.sum(1), jnp.ones(samples.shape[0]),
                        check_dtypes=False, rtol=1E-5)

    # Check that results contain 1 in one of the dimensions:
    # this is highly likely to be true when alpha is small.
    self.assertAllClose(samples.max(1), jnp.ones(samples.shape[0]),
                        check_dtypes=False, rtol=1E-4)

  @jtu.sample_product(dtype=float_dtypes, use_jit=[False, True])
  def testExponential(self, dtype, use_jit):
    key = self.make_key(0)
    rand = random.exponential if not use_jit else jax.jit(
        random.exponential, static_argnames=['shape', 'dtype'])
    samples = rand(key, shape=(10000,), dtype=dtype)
    self._CheckKolmogorovSmirnovCDF(samples, scipy.stats.expon().cdf)

  @jtu.sample_product(
    a=[0.1, 1., 10.],
    dtype=jtu.dtypes.floating,
    method=['exact', 'approximate'],
  )
  @jtu.skip_on_devices("tpu")  # low accuracy leads to failures.
  def testGammaVsLogGamma(self, a, dtype, method):
    # Test that gamma() and loggamma() produce equivalent samples.
    rand_gamma = lambda key, a: random.gamma(key, a, (100,), dtype, method=method)
    rand_loggamma = lambda key, a: random.loggamma(key, a, (100,), dtype, method=method)
    tol = {np.float32: 1E-6, np.float64: 1E-12}

    key = lambda: self.make_key(0)
    self.assertAllClose(rand_gamma(key(), a), jnp.exp(rand_loggamma(key(), a)),
                        atol=tol, rtol=tol)

  def testGammaInvalidMethod(self):
    key = self.make_key(0)
    with self.assertRaisesRegex(ValueError, "method argument to `gamma`"):
      random.gamma(key, 1.0, method='nonsense')
    with self.assertRaisesRegex(ValueError, "method argument to `loggamma`"):
      random.loggamma(key, 1.0, method='nonsense')

  @jtu.sample_product(
    a=[0.1, 1., 10.],
    dtype=jtu.dtypes.floating,
    use_jit=[False, True],
    method=['exact', 'approximate']
  )
  def testGamma(self, a, dtype, use_jit, method):
    key = self.make_key(1)
    rand = random.gamma if not use_jit else jax.jit(
        random.gamma, static_argnames=['shape', 'dtype', 'method'])
    samples = rand(key, a, shape=(10000,), dtype=dtype, method=method)
    self._CheckKolmogorovSmirnovCDF(samples, scipy.stats.gamma(a).cdf)

  @jtu.sample_product(
    log_space=[True, False],
    alpha=[1e-4, 1e-3, 1e-2, 1e-1, 1e0, 1e1, 1e2, 1e3, 1e4],
  )
  def testGammaGrad(self, log_space, alpha):
    rng = lambda: self.make_key(0)
    alphas = np.full((100,), alpha)
    z = random.gamma(rng(), alphas, method='exact')
    # use 'exact' because 'approximate' has a different gradient altogether,
    # it's not just a different approximation
    if log_space:
      actual_grad = jax.grad(
          lambda x: lax.exp(random.loggamma(rng(), x, method='exact')).sum()
      )(alphas)
    else:
      actual_grad = jax.grad(
          lambda x: random.gamma(rng(), x, method='exact').sum())(alphas)

    eps = 0.01 * alpha / (1.0 + np.sqrt(alpha))
    cdf_dot = (scipy.stats.gamma.cdf(z, alpha + eps)
               - scipy.stats.gamma.cdf(z, alpha - eps)) / (2 * eps)
    with np.errstate(over='ignore'):
      pdf = scipy.stats.gamma.pdf(z, alpha)
    expected_grad = -cdf_dot / pdf

    rtol = 2e-2 if jtu.test_device_matches(["tpu"]) else 7e-4
    self.assertAllClose(actual_grad, expected_grad, check_dtypes=True,
                        rtol=rtol)

  @jtu.sample_product(
    log_space=[True, False],
    alpha=[0.1, 1.0, 10.0],
  )
  def testGammaGradApproximate(self, log_space, alpha):
    key = self.make_key(0)
    a = jnp.full((100,), alpha)
    if log_space:
      sampler = lambda x: lax.exp(
          random.loggamma(key, x, method='approximate'))
    else:
      sampler = lambda x: random.gamma(key, x, method='approximate')

    # the 'approximate' gamma sampler is a derivable expression w.r.t. `alpha`
    # so we compare the gradient against finite differences
    if jtu.test_device_matches(["tpu"]):
      rtol, atol = 2e-2, 1e-3  # to check, made up without a tpu
    else:
      rtol, atol = 2e-3, 1e-4  # on cpu, to check on gpu
    jtu.check_grads(sampler, (a,), order=1, modes=["fwd", "rev"],
                    rtol=rtol, atol=atol, eps=1e-2 * alpha)

  def testGammaGradType(self):
    # Regression test for https://github.com/jax-ml/jax/issues/2130
    key = self.make_key(0)
    a = jnp.array(1., dtype=jnp.float32)
    b = jnp.array(3., dtype=jnp.float32)
    f = lambda x, y: random.gamma(key=key, a=x, dtype=jnp.float32) / y
    # Should not crash with a type error.
    jax.vjp(f, a, b)

  @jtu.sample_product(
    lam=[0.5, 3, 9, 11, 50, 500],
    dtype=jtu.dtypes.supported([np.int16, np.int32, np.int64]),
    use_jit=[False, True],
    method=['exact', 'approximate'],
  )
  def testPoisson(self, lam, dtype, use_jit, method):
    # The approximate method should still follow the Poisson distribution; its
    # total variation error < 1e-4 is undetectable at this sample size.
    key = self.make_key(0)
    rand = random.poisson if not use_jit else jax.jit(
        random.poisson, static_argnames=['shape', 'dtype', 'method'])
    samples = rand(key, lam, shape=(10000,), dtype=dtype, method=method)
    self._CheckChiSquared(samples, scipy.stats.poisson(lam).pmf)
    # TODO(shoyer): determine error bounds for moments more rigorously (e.g.,
    # based on the central limit theorem).
    self.assertAllClose(samples.mean(), lam, rtol=0.02, check_dtypes=False)
    self.assertAllClose(samples.var(), lam, rtol=0.03, check_dtypes=False)

  def testPoissonBatched(self):
    key = self.make_key(1)
    lam = jnp.concatenate([2 * jnp.ones(10000), 20 * jnp.ones(10000)])
    samples = random.poisson(key, lam, shape=(20000,))
    self._CheckChiSquared(samples[:10000], scipy.stats.poisson(2.0).pmf)
    self._CheckChiSquared(samples[10000:], scipy.stats.poisson(20.0).pmf)

  def testPoissonWithoutShape(self):
    key = self.make_key(1)
    lam = 2 * jnp.ones(10000)
    samples = random.poisson(key, lam)
    self._CheckChiSquared(samples, scipy.stats.poisson(2.0).pmf)

  def testPoissonShape(self):
    key = self.make_key(0)
    x = random.poisson(key, np.array([2.0, 20.0]), shape=(3, 2))
    assert x.shape == (3, 2)

  @jtu.sample_product(method=['exact', 'approximate'])
  def testPoissonZeros(self, method):
    key = self.make_key(0)
    lam = jnp.concatenate([jnp.zeros(10), 20 * jnp.ones(10)])
    samples = random.poisson(key, lam, shape=(2, 20), method=method)
    self.assertArraysEqual(samples[:, :10], jnp.zeros_like(samples[:, :10]))

  @jtu.sample_product(
    method=['exact', 'approximate'],
    dtype=jtu.dtypes.integer,
  )
  def testPoissonCornerCases(self, method, dtype):
    key = self.make_key(0)
    lam = jnp.array([-1, 0, jnp.nan, jnp.inf, -jnp.inf])
    samples = random.poisson(key, lam, shape=(2, 5), dtype=dtype, method=method)
    self.assertArraysEqual(
        samples,
        jnp.broadcast_to(jnp.array([-1, 0, -1, -1, -1], dtype=dtype), (2, 5)),
    )
    with jax.debug_nans(True):
      lam_non_nan = jnp.array([-1.0, 0.0, jnp.inf, -jnp.inf])
      samples_non_nan = random.poisson(
          key, lam_non_nan, shape=(2, 4), dtype=dtype, method=method)
      self.assertArraysEqual(
          samples_non_nan,
          jnp.broadcast_to(jnp.array([-1, 0, -1, -1], dtype=dtype), (2, 4)),
      )

  def testPoissonInvalidMethod(self):
    key = self.make_key(0)
    with self.assertRaisesRegex(ValueError, "method argument to `poisson`"):
      random.poisson(key, 1.0, method='nonsense')

  def testPoissonApproximateRngImpl(self):
    # Unlike 'exact', the 'approximate' method only draws normal variates, so
    # it works with any RNG implementation.
    key = jax.random.key(0, impl='rbg')
    with self.assertRaises(NotImplementedError):
      random.poisson(key, 3.0, (100,))
    samples = random.poisson(key, 3.0, (100,), method='approximate')
    self.assertTrue(jnp.all(samples >= 0))

  @jtu.sample_product([
    dict(lam=1.0, bound=1e-5),
    dict(lam=6.9, bound=1e-3),
    dict(lam=7.0, bound=1e-3),
    dict(lam=20.0, bound=1e-3),
    dict(lam=1e6, bound=1e-4),
  ])
  def testPoissonApproximateTotalVariation(self, lam, bound):
    # The approximate sampler maps a normal variate monotonically to an
    # integer, so its implied pmf can be computed exactly (no sampling) by
    # locating the jumps of the map with bisection. The total variation
    # distance to the true Poisson pmf is dominated by float roundoff below
    # the branch split at lam = 7 and by the Peizer-Pratt approximation error
    # just above it; the bounds are the observed values rounded up to a power
    # of ten.
    dist = scipy.stats.poisson(lam)

    # enumerate a window covering all but ~1e-12 of both pmfs; k0 - 1 is
    # included as the base of the cdf differences (never sampled, so its
    # implied cdf bisects to ~0 when k0 = 0)
    k0 = max(int(dist.ppf(1e-12)) - 2, 0)
    k1 = int(dist.isf(1e-12)) + 2
    k = k0 - 1 + jnp.arange(k1 - k0 + 2, dtype=jnp.float32)

    # invariant: sampler(lo) <= k < sampler(hi), z jump locations in between
    lo = jnp.full(k.shape, -8.0, jnp.float32)
    hi = jnp.full(k.shape, 8.0, jnp.float32)
    for _ in range(60):
      mid = (lo + hi) / 2
      below = _poisson_from_normal(mid, jnp.float32(lam)) <= k
      lo = jnp.where(below, mid, lo)
      hi = jnp.where(below, hi, mid)

    implied_cdf = scipy.stats.norm.cdf(np.asarray(lo, np.float64))
    implied_pmf = np.diff(implied_cdf)
    exact_pmf = dist.pmf(np.arange(k0, k1 + 1))

    tv = 0.5 * np.abs(implied_pmf - exact_pmf).sum()
    # out-of-window mass of both pmfs bounds its TV contribution
    tv += 0.5 * (implied_cdf[0] + dist.cdf(k0 - 1))
    tv += 0.5 * ((1 - implied_cdf[-1]) + dist.sf(k1))
    self.assertLess(tv, bound)

  @jtu.sample_product(
      dtype=jtu.dtypes.floating,
      use_jit=[False, True],
      mode=[None, "low", "high", "highest"],
  )
  def testGumbel(self, dtype, use_jit, mode):
    key = self.make_key(0)
    rand = random.gumbel if not use_jit else jax.jit(
        random.gumbel, static_argnames=['shape', 'dtype', 'mode'])
    samples = rand(key, shape=(10000,), dtype=dtype, mode=mode)
    self._CheckKolmogorovSmirnovCDF(samples, scipy.stats.gumbel_r().cdf)

  @jtu.sample_product(legacy=[False, True])
  def testLowProbabilityGumbel(self, legacy):
    with config.legacy_random_uniform(legacy):
      dtype = jnp.bfloat16

      nmant = jnp.finfo(dtype).nmant
      probs = [x * 2 ** -nmant for x in [0.125, 0.75, 1.25, 2.125]]
      num_samples = 1024 * 128
      num_groups = 128
      key = jax.random.key(0)

      def compute_counts(key):
        v = jax.random.gumbel(key, (num_samples, 1), dtype=dtype, mode="high")
        thresholds = np.array([[-np.log(-np.log(1 - x)) for x in probs]],
                              dtype=dtype)
        return (v > thresholds).sum(axis=0)
      pts = [float(x) for x in jax.lax.map(
          compute_counts, jax.random.split(key, num_groups)).sum(axis=0)]
      cdf_probs = [x / (num_samples * num_groups) for x in pts]
      np.testing.assert_allclose(cdf_probs, probs, rtol=0.25, atol=0)

  def testGumbelHighestBoundaries(self):
    # Deterministically test for boundary cases that Kolmo CDF can miss.

    # TPU < v5 and TPU v5e use a lower-precision hardware 'log' approximation.
    is_tpu_old = jtu.is_device_tpu() and (
      not jtu.is_device_tpu_at_least(5) or jtu.is_device_tpu(5, 'e')
    )
    atol = 5e-4 if is_tpu_old else None
    rtol = 2e-5 if is_tpu_old else 5e-7

    # Covers 0, 0.5, and 1 boundaries
    bits = jnp.array([[0, 0, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF, 0xFFFFFFFF],
                      [0, 1, 0xFFFFFFFF, 0, 0, 0xFFFFFFFF]], dtype=jnp.uint32)

    def unused(*_):
      raise NotImplementedError
    impl = prng_internal.PRNGImpl(
        key_shape=bits.shape,
        seed=unused,
        split=unused,
        random_bits=lambda k, bit_width, shape: k,
        fold_in=unused,
    )
    key = random.wrap_key_data(bits, impl=impl)
    expected = np.array([
        -np.log(2.0**-65), -np.log(2.0**-64), -np.log(-np.log1p(-(0.5 - 2.0**-25))),
        -np.log(-np.log(0.5)), -np.log(-np.log(2.0**-32)), -np.log(-np.log(2.0**-64)),
    ], dtype=np.float32)
    self.assertAllClose(
        random.gumbel(key, (6,), np.float32, mode='highest'), expected, atol=atol, rtol=rtol)

    with config.threefry_partitionable(True):
      samples_partitionable = random.gumbel(
          jax.random.key(0, impl='threefry2x32'), (8,), np.float32,
          mode='highest')
    with config.threefry_partitionable(False):
      samples_legacy = random.gumbel(
          jax.random.key(0, impl='threefry2x32'), (8,), np.float32,
          mode='highest')

    expected_partitionable = np.array(
        [0.61235917, 1.4117222, -1.2124273, 0.15724854,
         0.27473807, 0.8247195, -0.7634463, -0.001195669],
        dtype=np.float32)
    expected_legacy = np.array(
        [0.27031282, -1.2733037, 0.04318403, -0.70871335,
         0.00323012, 1.4756193, -0.30236042, -0.64611065],
        dtype=np.float32)

    with self.subTest(name='threefry_partitionable=True'):
      self.assertAllClose(
          samples_partitionable, expected_partitionable, atol=atol, rtol=rtol)
    with self.subTest(name='threefry_partitionable=False'):
      self.assertAllClose(
          samples_legacy, expected_legacy, atol=atol, rtol=rtol)

  @parameterized.parameters(
      ('threefry2x32', False, 2, (8,)),
      ('threefry2x32', True, 2, (8,)),
      ('threefry4x32', False, 2, (8,)),
      ('philox2x32', False, 2, (8,)),
      ('philox4x32', False, 2, (8,)),
      ('rbg', False, 1, (2, 8)),
      ('rbg', True, 1, (2, 8)),
  )
  def testGumbelHighestNumStreamsGating(
      self, impl_name, partitionable, expected_streams, expected_shape):
    f = lambda k: random.gumbel(k, (8,), np.float32, mode='highest')
    with config.threefry_partitionable(partitionable):
      key = jax.random.key(0, impl=impl_name)
      jaxpr = jax.make_jaxpr(f)(key).jaxpr
      eqns = [
          e for j in (jaxpr, *core.subjaxprs(jaxpr)) for e in j.eqns
          if e.primitive == prng_internal.random_bits_p
      ]
      self.assertLen(eqns, 1)
      self.assertEqual(
          (eqns[0].params['num_streams'], eqns[0].params['shape']),
          (expected_streams, expected_shape))
      samples = vmap(f)(random.split(key, 4))
      self.assertEqual(samples.shape, (4, 8))
      self.assertTrue(np.all(np.isfinite(samples)))

  @jtu.sample_product(dtype=[jnp.bfloat16, np.float16])
  def testGumbel16BitBoundaries(self, dtype):
    # Deterministically test 0, splice (lz=11/12), 0.5, and 1 boundaries.
    bits = jnp.array(
        [0x00000000, 0x00000001, 0x00040000, 0x00080000,
         0x7FFFFFFF, 0x80000000, 0x80080000, 0xFFFFFFFF],
        dtype=jnp.uint32,
    )

    def unused(*_):
      raise NotImplementedError

    impl = prng_internal.PRNGImpl(
        key_shape=bits.shape,
        seed=unused,
        split=unused,
        random_bits=lambda k, bit_width, shape: k,
        fold_in=unused,
    )
    key = random.wrap_key_data(bits, impl=impl)
    samples = random.gumbel(key, bits.shape, dtype=dtype, mode='low')
    self.assertEqual(samples.dtype, dtype)
    self.assertTrue(np.all(np.isfinite(samples)))

    # Reference values in float64 from V = ((bits << 1) | 1) * 2^-33.
    bits_np = np.asarray(bits, dtype=np.uint64)
    half = bits_np >> 31
    u = ((bits_np << 1) & 0xFFFFFFFF) | 1
    v = u.astype(np.float64) * (2.0 ** -33)
    expected = np.where(
        half == 0,
        -np.log(-np.log1p(-v)),
        -np.log(-np.log(v)),
    ).astype(dtype)
    self.assertAllClose(samples, expected, rtol=2e-2, atol=2e-2)

  @jtu.sample_product(dtype=[jnp.bfloat16, np.float16])
  def testCategoricalLowPrecisionTails(self, dtype):
    # Regression test for https://github.com/jax-ml/jax/issues/42209.
    key = random.key(0)

    # Gap 6: exact P(token 1) = 1 / (1 + exp(6)) ~= 0.002473.
    s6 = random.categorical(
        key, jnp.array([6.0, 0.0], dtype=dtype), shape=(200_000,))
    p6 = float(jnp.mean(s6 == 1))
    self.assertAllClose(p6, 1.0 / (1.0 + np.exp(6.0)), rtol=0.15)

    # Gap 10: exact P(token 1) = 1 / (1 + exp(10)) ~= 4.54e-5 (~45 hits in 1M).
    s10 = random.categorical(
        key, jnp.array([10.0, 0.0], dtype=dtype), shape=(1_000_000,))
    hits10 = int(jnp.sum(s10 == 1))
    self.assertBetween(hits10, 20, 80)

    # Uniform over a large vocabulary should not collapse onto low indices.
    vocab = 4096
    su = random.categorical(key, jnp.zeros((vocab,), dtype=dtype), shape=(2000,))
    self.assertBetween(float(jnp.mean(su)), vocab * 0.4, vocab * 0.6)
    self.assertGreater(int(jnp.max(su)), int(vocab * 0.9))

  def testSafeIntToFloat(self):
    dtype = np.float32
    finfo = dtypes.finfo(dtype)
    mask = (1 << (finfo.nmant + 1)) - 1
    for shift in range(64 - (finfo.nmant + 1)):
      i = mask << shift
      hi, lo = np.uint32(i // (1 << 32)), np.uint32(i & ((1 << 32) - 1))
      f = _safe_int_to_float(np.array([hi, lo], dtype=np.uint32), dtype=dtype)
      self.assertEqual(i, int(float(np.ldexp(f, 64))))
      self.assertArraysEqual(f, _safe_int_to_float((hi, lo), dtype=dtype))

  @jtu.sample_product(dtype=float_dtypes, use_jit=[False, True])
  def testLaplace(self, dtype, use_jit):
    key = self.make_key(0)
    rand = random.laplace if not use_jit else jax.jit(
        random.laplace, static_argnames=['shape', 'dtype'])
    samples = rand(key, shape=(10000,), dtype=dtype)
    self._CheckKolmogorovSmirnovCDF(samples, scipy.stats.laplace().cdf)

  @jtu.sample_product(dtype=float_dtypes, use_jit=[False, True])
  def testLogistic(self, dtype, use_jit):
    key = self.make_key(0)
    rand = random.logistic if not use_jit else jax.jit(
        random.logistic, static_argnames=['shape', 'dtype'])
    samples = rand(key, shape=(10000,), dtype=dtype)
    self._CheckKolmogorovSmirnovCDF(samples, scipy.stats.logistic().cdf)

  @jtu.sample_product(
    n=range(5),
    shape=[(), (5,), (10, 5)],
    dtype=jtu.dtypes.floating + jtu.dtypes.complex,
    m=list(range(5)) + [None],
  )
  @jax.default_matmul_precision("float32")
  def testOrthogonal(self, n, shape, dtype, m):
    if m is None:
      m = n

    key = self.make_key(0)

    q = random.orthogonal(key, n, shape, dtype, m)
    self.assertEqual(q.shape, (*shape, n, m))
    self.assertEqual(q.dtype, dtype)

    qT = jnp.conj(q).mT

    if n <= m:
      I_n = jnp.broadcast_to(jnp.eye(n, dtype=dtype), (*shape, n, n))
      self.assertAllClose(jnp.linalg.matmul(q, qT), I_n, atol={jnp.complex128: 1e-14})

    if n >= m:
      I_m = jnp.broadcast_to(jnp.eye(m, dtype=dtype), (*shape, m, m))
      self.assertAllClose(jnp.linalg.matmul(qT, q), I_m, atol={jnp.complex128: 1e-14})

  @jtu.sample_product(
    p=[.5, 1., 1.5, 2., 2.5],
    shape=[(), (5,), (10, 5)],
    dtype=jtu.dtypes.floating,
    use_jit=[False, True],
  )
  def testGeneralizedNormal(self, p, shape, dtype, use_jit):
    key = self.make_key(2)
    rand = random.generalized_normal if not use_jit else jax.jit(
        random.generalized_normal, static_argnames=['shape', 'dtype'])
    samples = rand(key, p, shape=shape, dtype=dtype)
    self.assertEqual(samples.shape, shape)
    self.assertEqual(samples.dtype, dtype)

  @jtu.sample_product(
    p=[.5, 1., 1.5, 2., 2.5],
    shape=[(), (5,), (10, 5)],
    dtype=jtu.dtypes.floating,
    use_jit=[False, True],
  )
  def testGeneralizedNormalKS(self, p, shape, dtype, use_jit):
    self.skipTest(  # test is also sometimes slow, with (300, ...)-shape draws
        "sensitive to random key - https://github.com/jax-ml/jax/issues/18941")
    key = self.make_key(2)
    rand = random.generalized_normal if not use_jit else jax.jit(
        random.generalized_normal, static_argnames=['shape', 'dtype'])
    samples = rand(key, p, shape=(300, *shape), dtype=dtype)
    self._CheckKolmogorovSmirnovCDF(samples.ravel(), scipy.stats.gennorm(p).cdf)

  @jtu.sample_product(p=[10., 100.], dtype=jtu.dtypes.floating)
  def testGeneralizedNormalLargeP(self, p, dtype):
    # Regression test for https://github.com/jax-ml/jax/issues/43694
    samples = random.generalized_normal(
        self.make_key(0), p, shape=(10000,), dtype=dtype)
    self.assertEqual(jnp.count_nonzero(samples), samples.size)
    self._CheckKolmogorovSmirnovCDF(samples, scipy.stats.gennorm(p).cdf)

  def testGeneralizedNormalLargePGrad(self):
    def mean_abs(p):
      return jnp.abs(random.generalized_normal(
          self.make_key(0), p, shape=(10000,), dtype=jnp.float32)).mean()
    # E|x| = gamma(2 / p) / gamma(1 / p). The previous implementation gave nan
    # gradients here.
    p = 20.
    moment = lambda p: np.exp(
        scipy.special.gammaln(2 / p) - scipy.special.gammaln(1 / p))
    expected = (moment(p + 0.1) - moment(p - 0.1)) / 0.2
    self.assertAllClose(jax.grad(mean_abs)(p), expected, rtol=0.1,
                        check_dtypes=False)

  @jtu.sample_product(p=[10., 100.], dtype=jtu.dtypes.floating)
  @jtu.skip_on_devices("tpu")  # TPU precision causes issues.
  def testBallLargeP(self, p, dtype):
    samples = random.ball(self.make_key(0), d=3, p=p, shape=(10000,),
                          dtype=dtype)
    self.assertEqual(jnp.count_nonzero(samples), samples.size)

  @jtu.sample_product(
    d=range(1, 5),
    p=[.5, 1., 1.5, 2., 2.5],
    shape=[(), (5,), (10, 5)],
    dtype=jtu.dtypes.floating,
    use_jit=[False, True],
  )
  @jtu.skip_on_devices("tpu")  # TPU precision causes issues.
  def testBall(self, d, p, shape, dtype, use_jit):
    key = self.make_key(123)
    rand = random.ball if not use_jit else jax.jit(
        random.ball, static_argnames=['d', 'shape', 'dtype'])
    samples = rand(key, d=d, p=p, shape=shape, dtype=dtype)
    self.assertEqual(samples.shape, (*shape, d))
    self.assertEqual(samples.dtype, dtype)
    self.assertTrue(((jnp.abs(samples) ** p).sum(-1) <= 1).all())

  @jtu.sample_product(
    d=range(1, 5),
    p=[.5, 1., 1.5, 2., 2.5],
    shape=[(), (5,), (10, 5)],
    dtype=jtu.dtypes.floating,
    use_jit=[False, True],
  )
  @jtu.skip_on_devices("tpu")  # TPU precision causes issues.
  def testBallKS(self, d, p, shape, dtype, use_jit):
    self.skipTest(
        "sensitive to random key - https://github.com/jax-ml/jax/issues/18932")
    key = self.make_key(123)
    rand = random.ball if not use_jit else jax.jit(
        random.ball, static_argnames=['d', 'shape', 'dtype'])
    samples = rand(key, d=d, p=p, shape=(100, *shape), dtype=dtype)
    norms = (jnp.abs(samples) ** p).sum(-1) ** (d / p)
    self._CheckKolmogorovSmirnovCDF(norms.ravel(), scipy.stats.uniform().cdf)

  @jtu.sample_product(
    b=[0.1, 1., 10.],
    dtype=jtu.dtypes.floating,
    use_jit=[False, True],
  )
  def testPareto(self, b, dtype, use_jit):
    key = self.make_key(0)
    rand = random.pareto if not use_jit else jax.jit(
        random.pareto, static_argnames=['shape', 'dtype'])
    samples = rand(key, b, shape=(10000,), dtype=dtype)
    self._CheckKolmogorovSmirnovCDF(samples, scipy.stats.pareto(b).cdf)

  def testParetoShape(self):
    key = self.make_key(0)
    with jax.numpy_rank_promotion('allow'):
      x = random.pareto(key, np.array([0.2, 0.3]), shape=(3, 2))
    assert x.shape == (3, 2)

  @jtu.sample_product(
    df=[0.1, 1., 10.],
    dtype=jtu.dtypes.floating,
    use_jit=[False, True],
  )
  @jtu.skip_on_devices("cpu", "tpu")  # TODO(phawkins): slow compilation times
  def testT(self, df, dtype, use_jit):
    key = self.make_key(1)
    rand = random.t if not use_jit else jax.jit(
        random.t, static_argnames=['shape', 'dtype'])
    samples = rand(key, df, shape=(10000,), dtype=dtype)
    self._CheckKolmogorovSmirnovCDF(samples, scipy.stats.t(df).cdf)

  @jtu.sample_product(
    dim=[1, 3, 5],
    dtype=float_dtypes,
    method=['svd', 'eigh', 'cholesky'],
    use_jit=[False, True],
  )
  def testMultivariateNormal(self, dim, dtype, method, use_jit):
    r = self.rng()
    mean = r.randn(dim)
    cov_factor = r.randn(dim, dim)
    cov = np.dot(cov_factor, cov_factor.T) + dim * np.eye(dim)

    key = self.make_key(0)
    rand = random.multivariate_normal if not use_jit else jax.jit(
        random.multivariate_normal, static_argnames=['shape', 'method'])
    with jax.numpy_rank_promotion('allow'):
      samples = np.asarray(
          rand(key, mean=mean, cov=cov, shape=(10000,), method=method),
          np.float64)

    inv_scale = scipy.linalg.lapack.dtrtri(np.linalg.cholesky(cov), lower=True)[0]
    centered = samples - mean
    whitened = np.einsum('nj,ij->ni', centered, inv_scale)

    # This is a quick-and-dirty multivariate normality check that tests that a
    # uniform mixture of the marginals along the covariance matrix's
    # eigenvectors follow a standard normal distribution.
    self._CheckKolmogorovSmirnovCDF(whitened.ravel(), scipy.stats.norm().cdf, pval=0.002)

  @jtu.sample_product(
    dim=[1, 2, 4],
    mean_batch_size=[(), (3,), (2, 3)],
    cov_batch_size=[(), (3,), (2, 3)],
    shape=[(), (1,), (5,)],
    method=['cholesky', 'svd', 'eigh'],
  )
  def testMultivariateNormalShapes(self, dim, mean_batch_size, cov_batch_size,
                                   shape, method):
    r = self.rng()
    key = self.make_key(0)
    eff_batch_size = mean_batch_size \
      if len(mean_batch_size) > len(cov_batch_size) else cov_batch_size
    mean = r.randn(*(mean_batch_size + (dim,)))
    cov_factor = r.randn(*(cov_batch_size + (dim, dim)))
    cov = np.einsum('...ij,...kj->...ik', cov_factor, cov_factor)
    cov += 1e-3 * np.eye(dim)
    shape = shape + eff_batch_size
    with jax.numpy_rank_promotion('allow'):
      samples = random.multivariate_normal(key, mean, cov, shape=shape, method=method)
    assert samples.shape == shape + (dim,)

  def testMultivariateNormalCovariance(self):
    # test code based on https://github.com/jax-ml/jax/issues/1869
    N = 100000
    mean = jnp.zeros(4)
    cov = jnp.array([[  0.19,  0.00, -0.13,  0.00],
                     [  0.00,  0.29,  0.00, -0.23],
                     [ -0.13,  0.00,  0.39,  0.00],
                     [  0.00, -0.23,  0.00,  0.49]], dtype=mean.dtype)

    out_np = self.rng().multivariate_normal(mean, cov, N)

    key = self.make_key(0)
    with jax.numpy_rank_promotion('allow'):
      out_jnp = random.multivariate_normal(key, mean=mean, cov=cov, shape=(N,))

    var_np = out_np.var(axis=0)
    var_jnp = out_jnp.var(axis=0)
    self.assertAllClose(var_np, var_jnp, rtol=1e-2, atol=1e-2,
                        check_dtypes=False)

    var_np = np.cov(out_np, rowvar=False)
    var_jnp = np.cov(out_jnp, rowvar=False)
    self.assertAllClose(var_np, var_jnp, rtol=1e-2, atol=1e-2,
                        check_dtypes=False)

  @jtu.sample_product(method=['cholesky', 'eigh', 'svd'])
  @jtu.skip_on_devices('cuda', 'tpu')  # Some NaNs on accelerators.
  def testMultivariateNormalSingularCovariance(self, method):
    # Singular covariance matrix https://github.com/jax-ml/jax/discussions/13293
    mu = jnp.zeros((2,))
    sigma = jnp.ones((2, 2))
    key = self.make_key(0)
    result = random.multivariate_normal(key, mean=mu, cov=sigma, shape=(10,), method=method)
    self.assertAllClose(result[:, 0], result[:, 1], atol=1e-3, rtol=1e-3)

    # Cholesky fails for singular inputs.
    if method == 'cholesky':
      self.assertTrue(np.all(np.isnan(result)))
    else:
      self.assertFalse(np.any(np.isnan(result)))

  @jtu.sample_product(method=['eigh', 'svd'], dtype=jtu.dtypes.floating)
  def testMultivariateNormalSingularRank1(self, method, dtype):
    u = jnp.array([1.0, 2.0, 3.0], dtype=dtype)
    samples = random.multivariate_normal(
        self.make_key(0), jnp.zeros(3, dtype=dtype), jnp.outer(u, u),
        shape=(10,), method=method)
    self.assertFalse(np.any(np.isnan(samples)))
    tol = 2e-2 if dtype == np.float32 else 1e-5
    self.assertAllClose(samples, samples[:, :1] * u[None, :], atol=tol, rtol=tol)

  def testIssue222(self):
    x = random.randint(self.make_key(10003), (), 0, 0)
    assert x == 0

  def testFoldIn(self):
    key = self.make_key(0)
    keys = [random.key_data(random.fold_in(key, i)) for i in range(10)]
    assert np.unique(keys, axis=0).shape[0] == 10

  def testFoldInBig(self):
    key = self.make_key(0)
    seeds = [2 ** 32 - 2, 2 ** 32 - 1]
    keys = [random.key_data(random.fold_in(key, seed)) for seed in seeds]
    assert np.unique(keys, axis=0).shape[0] == 2

  def testStaticShapeErrors(self):
    if config.disable_jit.value:
      raise SkipTest("test only relevant when jit enabled")

    @jax.jit
    def feature_map(n, d, sigma=1.0, seed=123):
      key = self.make_key(seed)
      W = random.normal(key, (d, n)) / sigma
      w = random.normal(key, (d, )) / sigma
      b = 2 * jnp.pi * random.uniform(key, (d, ))

      phi = lambda x, t: jnp.sqrt(2.0 / d) * jnp.cos(jnp.matmul(W, x) + w*t + b)
      return phi

    self.assertRaisesRegex(TypeError, 'Shapes must be 1D.*',
                           lambda: feature_map(5, 3))

  def testIssue756(self):
    key = self.make_key(0)
    w = random.normal(key, ())
    self.assertEqual(w.dtype, dtypes.default_float_dtype())

  def testIssue1789(self):
    def f(x):
      return random.gamma(self.make_key(0), x)

    grad(lambda x: jnp.sum(vmap(f)(x)))(jnp.ones(2))

  def testDtypeErrorMessage(self):
    with self.assertRaisesRegex(ValueError, r"dtype argument to.*"):
      random.normal(self.make_key(0), (), dtype=jnp.int32)

  def testRandomBroadcast(self):
    """Issue 4033"""
    # test for broadcast issue in https://github.com/jax-ml/jax/issues/4033
    key = lambda: self.make_key(0)
    shape = (10, 2)
    with jax.numpy_rank_promotion('allow'):
      x1 = random.uniform(key(), shape, minval=jnp.zeros(2), maxval=jnp.ones(2))
      x2 = random.randint(key(), shape, jnp.array([0, 1]), jnp.array([1, 2]))
    assert x1.shape == shape
    assert x2.shape == shape

  @jtu.sample_product(use_jit=[False, True])
  def testMaxwellSample(self, use_jit):
    num_samples = 10**5
    key = self.make_key(0)

    rand = random.maxwell if not use_jit else jax.jit(
        random.maxwell, static_argnames=['shape'])

    loc = jtu.to_default_dtype(scipy.stats.maxwell.mean())
    std = jtu.to_default_dtype(scipy.stats.maxwell.std())

    samples = rand(key, shape=(num_samples,))
    # Check first and second moments.
    self.assertEqual((num_samples,), samples.shape)
    self.assertAllClose(np.mean(samples), loc, atol=0., rtol=0.1)
    self.assertAllClose(np.std(samples), std, atol=0., rtol=0.1)
    self._CheckKolmogorovSmirnovCDF(samples, scipy.stats.maxwell().cdf)

  @jtu.sample_product(
    [dict(concentration=4.0, scale=1.0),
     dict(concentration=2.0, scale=3.0)],
    use_jit=[False, True],
  )
  def testWeibullSample(self, concentration, scale, use_jit):
    num_samples = 10**5
    key = self.make_key(0)

    rand = random.weibull_min if not use_jit else jax.jit(
        random.weibull_min, static_argnames=['shape'])

    loc = jtu.to_default_dtype(scipy.stats.weibull_min.mean(c=concentration, scale=scale))
    std = jtu.to_default_dtype(scipy.stats.weibull_min.std(c=concentration, scale=scale))

    samples = rand(key, scale, concentration, shape=(num_samples,))
    # Check first and second moments.
    self.assertEqual((num_samples,), samples.shape)
    self.assertAllClose(np.mean(samples), loc, atol=0., rtol=0.1)
    self.assertAllClose(np.std(samples), std, atol=0., rtol=0.1)
    self._CheckKolmogorovSmirnovCDF(samples, scipy.stats.weibull_min(
        c=concentration, scale=scale).cdf)

  @jtu.sample_product(
    [dict(loc=4.0, scale=1.0),
     dict(loc=2.0, scale=3.0)],
    use_jit=[False, True],
  )
  def testDoublesidedMaxwellSample(self, loc, scale, use_jit):
    num_samples = 10**4
    key = self.make_key(0)

    rand = random.double_sided_maxwell if not use_jit else jax.jit(
        random.double_sided_maxwell, static_argnames=['shape'])

    mean = loc
    std = np.sqrt(3.) * scale

    samples = rand(key, loc, scale, shape=(num_samples,))

    # Compute the double sided maxwell CDF through the one sided maxwell cdf.
    # This is done as follows:
    # P(DSM <= x) = P (loc + scale * radamacher_sample * one_sided_sample <=x) =
    # P (radamacher_sample * one_sided_sample <= (x - loc) / scale) =
    # 1/2 P(one_sided_sample <= (x - loc) / scale)
    #    + 1/2 P( - one_sided_sample <= (x - loc) / scale) =
    #  1/2 P(one_sided_sample <= (x - loc) / scale)
    #    + 1/2 P(one_sided_sample >= - (x - loc) / scale) =
    # 1/2 CDF_one_maxwell((x - loc) / scale))
    #   + 1/2 (1 - CDF_one_maxwell(- (x - loc) / scale)))
    def double_sided_maxwell_cdf(x, loc, scale):
      pos = scipy.stats.maxwell().cdf((x - loc) / scale)
      neg = (1 - scipy.stats.maxwell().cdf((-x + loc) / scale))
      return (pos + neg) / 2

    # Check first and second moments.
    self.assertEqual((num_samples,), samples.shape)
    self.assertAllClose(samples.mean(), jtu.to_default_dtype(mean), atol=0., rtol=0.1)
    self.assertAllClose(samples.std(), jtu.to_default_dtype(std), atol=0., rtol=0.1)

    self._CheckKolmogorovSmirnovCDF(
        samples, lambda x: double_sided_maxwell_cdf(x, loc, scale))

  @jtu.sample_product(use_jit=[False, True])
  def testRadamacher(self, use_jit):
    key = self.make_key(0)
    num_samples = 10**5

    rand = random.rademacher if not use_jit else jax.jit(
        random.rademacher, static_argnames=['shape'])
    samples = rand(key, shape=(num_samples,))
    unique_values, counts = np.unique(samples, return_counts=True)
    assert len(unique_values) == 2
    assert len(counts) == 2

    self.assertAllClose(
        counts[0] / num_samples, 0.5, rtol=1e-02, atol=1e-02)
    self.assertAllClose(
        counts[1] / num_samples, 0.5, rtol=1e-02, atol=1e-02)

  def testChoiceShapeIsNotSequenceError(self):
    key = self.make_key(0)
    with self.assertRaises(TypeError):
      random.choice(key, 5, 2, replace=False)
    with self.assertRaises(TypeError):
      random.choice(key, 5, 2, replace=True)

  @jtu.sample_product(dtype=int_dtypes + uint_dtypes)
  def test_randint_bounds(self, dtype):
    min = np.iinfo(dtype).min
    max = np.iinfo(dtype).max
    key = lambda: self.make_key(1701)
    shape = (10,)
    if np.iinfo(dtype).bits < np.iinfo(dtypes.default_int_dtype()).bits:
      expected = random.randint(key(), shape, min, max + 1, dtype)
      self.assertArraysEqual(expected, random.randint(key(), shape, min - 12345, max + 12345, dtype))
    else:
      self.assertRaises(OverflowError, random.randint, key(), shape, min - 12345, max + 12345, dtype)

  def test_randint_out_of_range(self):
    key = self.make_key(0)
    r = random.randint(key, (10,), 255, 256, np.uint8)
    self.assertAllClose(r, jnp.full_like(r, 255))

    key = self.make_key(0)
    r = random.randint(key, (1000,), -128, 128, np.int8)
    self.assertGreater((r == -128).sum(), 0)
    self.assertGreater((r == 127).sum(), 0)

    key = self.make_key(0)
    r = random.randint(key, (1000,), -1000, 1000, np.uint8)
    self.assertGreater((r == 0).sum(), 0)
    self.assertGreater((r == 255).sum(), 0)

  @jtu.sample_product(shape=[(3, 4)],
                      logits_shape_base=[(3, 4), (3, 1), (1, 4)],
                      axis=[-3, -2, -1, 0, 1, 2])
  def test_categorical_shape_argument(self, shape, logits_shape_base, axis):
    # https://github.com/jax-ml/jax/issues/13124
    logits_shape = list(logits_shape_base)
    logits_shape.insert(axis % (len(logits_shape_base) + 1), 10)
    assert logits_shape[axis] == 10
    logits = jnp.ones(logits_shape)
    samples = random.categorical(self.make_key(0), logits=logits,
                                 axis=axis, shape=shape)
    self.assertEqual(samples.shape, shape)

  @jtu.sample_product(
      df = [0.2, 1., 10., 100.],
      dtype=jtu.dtypes.floating,
      use_jit=[False, True],
      method=['approximate', 'exact'])
  def testChisquare(self, df, dtype, use_jit, method):
    if not config.enable_x64.value:
      raise SkipTest("skip test except on X64")
    key = self.make_key(1)

    rand = random.chisquare if not use_jit else jax.jit(
        random.chisquare, static_argnames=['shape', 'dtype', 'method'])
    samples = rand(key, df, shape=(10000,), dtype=dtype, method=method)
    self._CheckKolmogorovSmirnovCDF(samples, scipy.stats.chi2(df).cdf)

  def testChisquareInvalidMethod(self):
    key = self.make_key(0)
    with self.assertRaisesRegex(ValueError, "method argument to `chisquare`"):
      random.chisquare(key, 1.0, method='nonsense')

  @jtu.sample_product(
      dfnum = [1., 2., 10. ,100.],
      dfden = [1. ,2., 10., 100.],
      dtype=jtu.dtypes.floating,
      use_jit=[False, True])
  def testF(self, dfnum, dfden, dtype, use_jit):
    key = self.make_key(9)
    rand = random.f if not use_jit else jax.jit(
        random.f, static_argnames=['shape', 'dtype'])
    samples = rand(key, dfnum, dfden, shape=(10000,), dtype=dtype)
    self._CheckKolmogorovSmirnovCDF(samples, scipy.stats.f(dfnum, dfden).cdf)

  @jtu.sample_product(
      scale= [0.2, 1., 2., 10. ,100.],
      dtype=jtu.dtypes.floating,
      use_jit=[False, True])
  def testRayleigh(self, scale, dtype, use_jit):
    key = self.make_key(0)
    rand = random.rayleigh if not use_jit else jax.jit(
        random.rayleigh, static_argnames=['shape', 'dtype'])
    samples = rand(key, scale, shape=(10000,), dtype=dtype)
    self._CheckKolmogorovSmirnovCDF(samples, scipy.stats.rayleigh(scale=scale).cdf)

  @jtu.sample_product(
      mean= [0.2, 1., 2., 10. ,100.],
      dtype=jtu.dtypes.floating,
      use_jit=[False, True])
  def testWald(self, mean, dtype, use_jit):
    key = self.make_key(0)
    rand = random.wald if not use_jit else jax.jit(
        random.wald, static_argnames=['shape', 'dtype'])
    samples = rand(key, mean, shape=(10000,), dtype=dtype)
    self._CheckKolmogorovSmirnovCDF(samples, scipy.stats.invgauss(mu=mean).cdf)

  @jtu.sample_product(
      p=[0.2, 0.3, 0.4, 0.5 ,0.6],
      dtype=jtu.dtypes.supported([np.int16, np.int32, np.int64]),
      use_jit=[False, True])
  def testGeometric(self, p, dtype, use_jit):
    key = self.make_key(1)
    rand = random.geometric if not use_jit else jax.jit(
        random.geometric, static_argnames=['shape', 'dtype'])
    samples = rand(key, p, shape=(10000,), dtype=dtype)
    self._CheckChiSquared(samples, scipy.stats.geom(p).pmf)
    self.assertAllClose(samples.mean(), 1 / p, rtol=0.02, check_dtypes=False)
    self.assertAllClose(samples.var(), (1 - p) / (p * p) , rtol=0.05,
                        check_dtypes=False)

  @jtu.sample_product(
      left = [0.2, 0.5, 1., 2.],
      mode = [3., 5., 8., 9.],
      right= [10., 20., 30., 40.],
      dtype= jtu.dtypes.floating,
      use_jit=[False, True])
  def testTriangular(self, left, mode, right, dtype, use_jit):
    key = self.make_key(1)
    rand = random.triangular if not use_jit else jax.jit(
        random.triangular, static_argnames=['shape', 'dtype'])
    samples = rand(key, left, mode, right, shape=(10000,), dtype=dtype)
    self._CheckKolmogorovSmirnovCDF(samples, scipy.stats.triang(
        (mode - left) / (right - left), loc=left, scale=right - left).cdf)

  @jtu.sample_product(
    sigma = [0.2, 0.5, 1., 2.],
    dtype=jtu.dtypes.floating,
    use_jit=[False, True])
  def testLogNormal(self, sigma, dtype, use_jit):
    key = self.make_key(0)
    rand = random.lognormal if not use_jit else jax.jit(
        random.lognormal, static_argnames=['shape', 'dtype'])
    samples = rand(key, sigma, shape=(10000,), dtype=dtype)
    self._CheckKolmogorovSmirnovCDF(samples, scipy.stats.lognorm(s=sigma).cdf)

  @jtu.sample_product(
      n= [5, 13, 21, 53, 500],
      p= [0.1, 0.3, 0.5, 0.7, 0.9],
      dtype= jtu.dtypes.floating,
      use_jit=[False, True])
  def testBinomialSample(self, n, p, dtype, use_jit):
    key = self.make_key(12)
    rand = random.binomial if not use_jit else jax.jit(
        random.binomial, static_argnames=['shape', 'dtype'])
    samples = rand(key, n, p, shape=(12000,), dtype=dtype)
    pmf = lambda x: scipy.stats.binom(n, p).pmf(x)
    self._CheckChiSquared(samples.astype(int), pmf, pval=1e-3)
    self.assertAllClose(samples.mean(), n * p, rtol=0.025, check_dtypes=False)
    self.assertAllClose(samples.var(), n * p * (1 - p) , rtol=0.036,
                        check_dtypes=False)

  def testBinomialCornerCases(self):
    key = lambda: self.make_key(0)

    # corner case n
    n = jnp.array([-1, 0, jnp.nan, jnp.inf])
    samples1 = random.binomial(key(), n, 0.5, shape=(4,))

    # corner case p
    p = jnp.array([jnp.nan, 0, -0.1, 1.1])
    samples2 = random.binomial(key(), 5, p, shape=(4,))

    # corner case n and p
    # expect nan or illegal will lead to nan
    n_cc = jnp.array([jnp.inf, -1, jnp.inf])
    p_cc = jnp.array([jnp.nan, jnp.nan, -0.1])
    samples3 = random.binomial(key(), n_cc, p_cc, shape=(3,))

    self.assertArraysAllClose(samples1, jnp.array([jnp.nan, 0., jnp.nan, jnp.inf]), check_dtypes=False)
    self.assertArraysAllClose(samples2, jnp.array([jnp.nan, 0., jnp.nan, jnp.nan]), check_dtypes=False)
    self.assertArraysAllClose(samples3, jnp.array([jnp.nan, jnp.nan, jnp.nan]), check_dtypes=False)

  def test_binomial_dtypes(self):
    # Regression test for https://github.com/jax-ml/jax/pull/25688#discussion_r1938010569
    key = jax.random.key(0)
    n = jax.numpy.float16(100)
    p = jax.numpy.float16(0.5)
    jax.random.binomial(key, n, p)  # doesn't error

  def testMultinomialExample(self):
    key = random.key(0)
    probs = jnp.array([
      [0.5, 0.2, 0.3],
      [0.1, 0.2, 0.7],
      [1.0, 0.0, 0.0],
      [0.0, 1.0, 0.0],
      [0.0, 0.0, 1.0],
      [0.5, 0.0, 0.5],
    ])
    trials = 1e5
    counts = random.multinomial(key, trials, probs)
    freqs = counts / trials
    self.assertAllClose(freqs, probs, atol=1e-2)

  @jtu.sample_product(
    categories=[1, 2, 3, 5, 7, 11],
    trials=[1, 2, 3, 5, 7, 11],
    dtype=[jnp.float32],
  )
  def testMultinomialNumpy(
    self,
    categories,
    trials,
    dtype,
    test_samples=10**6,
    tolerance=1e-1,
  ):
    probs = jnp.linspace(-1, 2, categories)[::-1] ** 2
    probs /= probs.sum(-1, keepdims=True)

    rng = np.random.default_rng(0)
    counts_numpy = jnp.array(rng.multinomial(trials, probs, size=test_samples), dtype)

    key = random.key(0)
    counts_jax = random.multinomial(
        key, trials, probs, shape=(test_samples,), dtype=dtype)
    assert counts_jax.shape == (test_samples, *probs.shape)

    energy_distance = get_energy_distance(counts_numpy, counts_jax)
    assert energy_distance < tolerance

  @jtu.sample_product([
      dict(shape=shape, outcomes=outcomes)
      for shape in [(5,), (2, 3), (2, 3, 5)]
      for outcomes in [2, 3, 4]
  ])
  def testMultinomialShape(self, shape, outcomes):
    key = random.key(0)

    key, subkey = random.split(key)
    probs = random.dirichlet(subkey, jnp.ones(outcomes))

    trials = 1e5
    counts = random.multinomial(key, trials, probs, shape=shape)
    self.assertEqual(counts.shape, (*shape, probs.shape[-1]))
    freqs = counts / trials

    self.assertAllClose(freqs, jnp.broadcast_to(probs, freqs.shape), atol=1e-2)

  def testMultinomialBatchShape(self):
    # `shape` is the batch shape, as in numpy: the outcome axis is appended.
    key = random.key(0)
    p = jnp.array([[0.2, 0.8], [0.5, 0.5], [1.0, 0.0]])
    n = jnp.array([10., 20., 30.])
    counts = random.multinomial(key, n, p, shape=(4, 3))
    self.assertEqual(counts.shape, (4, 3, 2))
    self.assertArraysEqual(counts.sum(-1), jnp.broadcast_to(n, (4, 3)))
    self.assertEqual(random.multinomial(key, 5, p[0], shape=()).shape, (2,))
    with self.assertRaisesRegex(
        ValueError, "multinomial parameter shapes must be broadcast-compatible"):
      random.multinomial(key, n, p, shape=(1,))

  @jtu.sample_product([
      dict(n_dtype=n_dtype, p_dtype=p_dtype, dtype=dtype)
      for n_dtype in jtu.dtypes.all_floating
      for p_dtype in jtu.dtypes.all_floating
      for dtype in jtu.dtypes.all_floating
  ])
  @jax.numpy_dtype_promotion('standard')
  def testMultinomialDtype(self, n_dtype, p_dtype, dtype):
    key = random.key(0)
    n = jnp.astype(10, n_dtype)
    p = jnp.astype(jnp.ones(3) / 3, p_dtype)
    random.multinomial(key, n, p)

  def test_batched_key_errors(self):
    keys = lambda: jax.random.split(self.make_key(0))
    msg = "{} accepts a single key, but was given a key array of shape.*"

    # Check a handful of functions that are expected to error.
    with self.assertRaisesRegex(ValueError, msg.format('bits')):
      jax.random.bits(keys(), shape=(2,))
    with self.assertRaisesRegex(ValueError, msg.format('chisquare')):
      jax.random.chisquare(keys(), 1.0, shape=(2,))
    with self.assertRaisesRegex(ValueError, msg.format('dirichlet')):
      jax.random.dirichlet(keys(), jnp.arange(2.0), shape=(2,))
    with self.assertRaisesRegex(ValueError, msg.format('gamma')):
      jax.random.gamma(keys(), 1.0, shape=(2,))
    with self.assertRaisesRegex(ValueError, msg.format('loggamma')):
      jax.random.loggamma(keys(), 1.0, shape=(2,))
    with self.assertRaisesRegex(ValueError, msg.format('fold_in')):
      jax.random.fold_in(keys(), 0)
    with self.assertRaisesRegex(ValueError, msg.format('split')):
      jax.random.split(keys())

    # Shouldn't error or warn:
    with self.assertNoWarnings():
      jax.random.key_data(keys())
      keys().dtype

  @jtu.sample_product(
    dtype=['int8', 'uint8', 'int16', 'uint16']
  )
  def test_randint_narrow_int_bias(self, dtype):
    # Regression test for https://github.com/jax-ml/jax/issues/27702
    key = self.make_key(7534892)
    n_samples = 100_000
    n_bins = 100
    data = jax.random.randint(key, (n_samples,), 0, n_bins, dtype=dtype)

    # Check that counts within each bin are consistent with a uniform distribution:
    # i.e. counts are poisson-distributed about the average count per bin.
    counts = jnp.bincount(data, length=n_bins).astype(float)
    self._CheckKolmogorovSmirnovCDF(counts, scipy.stats.poisson(n_samples / n_bins).cdf)

  def test_geometric_avoids_infs(self):
    # Regression test for https://github.com/jax-ml/jax/issues/38007
    key = random.key(0)
    # Sample at bfloat16 so that there are only 2^7 distinct values,
    # and sample 2^8 points so we are likely to cover the whole space.
    p = jnp.bfloat16(0.1)
    vals = random.geometric(key, p, shape=(256,))
    self.assertFalse(np.any(vals == jnp.iinfo(vals.dtype).max),
                     "geometric sampler produced an infinity.")


def get_energy_distance(samples_1, samples_2):
  """
  Estimates the energy distance between two distributions, given
  batches of independent samples from each.
  For more information, see https://en.wikipedia.org/wiki/Energy_distance.
  """
  x, xp = jnp.split(samples_1, 2)
  y, yp = jnp.split(samples_2, 2)
  return (
      2 * jnp.linalg.norm(x - y, axis=-1)
      - jnp.linalg.norm(x - xp, axis=-1)
      - jnp.linalg.norm(y - yp, axis=-1)
  ).mean(0)


threefry_seed = threefry2x32_internal.threefry_seed
threefry_split = threefry2x32_internal.threefry_split
threefry_random_bits = threefry2x32_internal.threefry_random_bits
threefry_fold_in = threefry2x32_internal.threefry_fold_in

def _double_threefry_seed(seed):
  int_t = seed.dtype.type if hasattr(seed, 'dtype') else type(seed)
  s1, s2 = seed, seed ^ int_t(3)
  return jnp.vstack([threefry_seed(s1),
                     threefry_seed(s2)])

def _double_threefry_split(key, shape):
  return vmap(
      threefry_split, (0, None), len(shape))(key, shape)

def _double_threefry_random_bits(key, bit_width, shape):
  bits0 = threefry_random_bits(key[0], bit_width, shape)
  bits1 = threefry_random_bits(key[1], bit_width, shape)
  del bits1
  # TODO(frostig): Currently this behaves like normal threefry, to
  # avoid a few probabilistic test failures. Ideally we might want to
  # test different generation behavior here (e.g. `bits0 ^ bits1`).
  return bits0

def _double_threefry_fold_in(key, data):
  return jnp.vstack([threefry_fold_in(key[0], data),
                     threefry_fold_in(key[1], data)])

double_threefry_prng_impl = prng_internal.PRNGImpl(
    key_shape=(2, 2),
    seed=_double_threefry_seed,
    split=_double_threefry_split,
    random_bits=_double_threefry_random_bits,
    fold_in=_double_threefry_fold_in,
    tag='fry2')

@jtu.with_config(jax_default_prng_impl='threefry2x32')
class CustomPRNGTest(CommonRandomTest):
  def make_key(self, seed):
    return prng_internal.random_seed(seed, impl=double_threefry_prng_impl)

  def test_split_shape(self):
    key = self.make_key(73)
    keys = random.split(key, 10)
    self.assertEqual(keys.shape, (10,))

  def test_vmap_fold_in_shape(self):
    # broadcast with scalar
    keys = lambda: random.split(self.make_key(73), 2)
    msgs = jnp.arange(3)
    out = vmap(lambda i: random.fold_in(keys()[0], i))(msgs)
    self.assertEqual(out.shape, (3,))
    out = vmap(lambda k: random.fold_in(k, msgs[0]))(keys())
    self.assertEqual(out.shape, (2,))
    out = vmap(random.fold_in, in_axes=(None, 0))(keys()[0], msgs)
    self.assertEqual(out.shape, (3,))
    out = vmap(random.fold_in, in_axes=(0, None))(keys(), msgs[0])
    self.assertEqual(out.shape, (2,))

    # vmap all
    msgs = jnp.arange(2)
    out = vmap(random.fold_in)(keys(), msgs)
    self.assertEqual(out.shape, (2,))

    # nested vmap
    keys = lambda: random.split(self.make_key(73), 2 * 3).reshape((2, 3))
    msgs = jnp.arange(2 * 3).reshape((2, 3))
    out = vmap(vmap(random.fold_in), in_axes=(0, 1))(keys(), msgs.T)
    self.assertEqual(out.shape, (2, 3))
    out = vmap(vmap(random.fold_in), in_axes=(1, 0))(keys(), msgs.T)
    self.assertEqual(out.shape, (3, 2))

  @jax.debug_key_reuse(False)
  def test_vmap_split_mapped_key(self):
    key = self.make_key(73)
    mapped_keys = random.split(key, num=3)
    forloop_keys = [random.split(k) for k in mapped_keys]
    vmapped_keys = vmap(random.split)(mapped_keys)
    self.assertEqual(vmapped_keys.shape, (3, 2))
    for fk, vk in zip(forloop_keys, vmapped_keys):
      self.assertArraysEqual(random.key_data(fk),
                             random.key_data(vk))

  def test_cannot_add(self):
    key = self.make_key(73)
    self.assertRaisesRegex(
        TypeError, r'add does not accept dtypes key<.*>, int.*',
        lambda: key + 47)

  def test_grad_of_prng_key(self):
    key = self.make_key(73)
    with self.assertRaisesRegex(TypeError, 'grad requires real- or complex-valued inputs'):
      jax.grad(lambda x: 1.)(key)
    out = jax.grad(lambda x: 1., allow_int=True)(key)
    self.assertArraysEqual(out, np.zeros(key.shape, jax.dtypes.float0))


@jtu.with_config(jax_default_prng_impl='rbg')
class RBGPRNGTest(CommonRandomTest):
  def make_key(self, seed):
    return random.PRNGKey(seed, impl='rbg')

  def test_split_shape(self):
    key = self.make_key(73)
    keys = random.split(key, 10)
    self.assertEqual(keys.shape, (10, *key.shape))

  @jax.debug_key_reuse(False)
  def test_vmap_fold_in_shape(self):
    # broadcast with scalar
    keys = random.split(self.make_key(73), 2)
    msgs = jnp.arange(3)

    out = vmap(lambda i: random.fold_in(keys[0], i))(msgs)
    self.assertEqual(out.shape, (3, *keys[0].shape))
    out = vmap(random.fold_in, in_axes=(None, 0))(keys[0], msgs)
    self.assertEqual(out.shape, (3, *keys[0].shape))

    out = vmap(lambda k: random.fold_in(k, msgs[0]))(keys)
    self.assertEqual(out.shape, keys.shape)
    out = vmap(random.fold_in, in_axes=(0, None))(keys, msgs[0])
    self.assertEqual(out.shape, keys.shape)

  @jax.debug_key_reuse(False)
  def test_vmap_split_unmapped_key(self):
    key = self.make_key(73)
    single_split_key = random.split(key)
    vmapped_keys = vmap(lambda _: random.split(key))(jnp.zeros(3,))
    self.assertEqual(vmapped_keys.shape, (3, 2, *key.shape))
    for vk in vmapped_keys:
      self.assertArraysEqual(random.key_data(vk),
                             random.key_data(single_split_key))

  @jax.debug_key_reuse(False)
  def test_vmap_split_mapped_key_shape(self):
    key = self.make_key(73)
    mapped_keys = random.split(key, num=3)
    vmapped_keys = vmap(random.split)(mapped_keys)
    self.assertEqual(vmapped_keys.shape, (3, 2, *key.shape))

  @jax.debug_key_reuse(False)
  def test_vmap_split_mapped_key_values(self):
    key = self.make_key(73)
    mapped_keys = random.split(key, num=3)
    vmapped_keys = vmap(random.split)(mapped_keys)
    ref_keys = [random.split(k) for k in mapped_keys]
    for rk, vk in zip(ref_keys, vmapped_keys):
      self.assertArraysEqual(random.key_data(rk),
                             random.key_data(vk))

  @jax.debug_key_reuse(False)
  def test_vmap_random_bits_shape(self):
    rand_fun = lambda key, shape=(): random.randint(key, shape, 0, 100)
    key = self.make_key(73)
    mapped_keys = random.split(key, num=3)
    rand_nums = vmap(rand_fun)(mapped_keys)
    self.assertEqual(rand_nums.shape, (3,))

  @jtu.skip_on_devices("tpu")
  @jax.debug_key_reuse(False)
  def test_vmap_random_bits_value(self):
    rand_fun = lambda key, shape=(): random.randint(key, shape, 0, 100)
    key = self.make_key(73)
    mapped_keys = random.split(key, num=3)
    rand_nums = vmap(rand_fun)(mapped_keys)
    ref_nums = rand_fun(mapped_keys[0], shape=(3,))
    self.assertArraysEqual(rand_nums, ref_nums)

  @jtu.sample_product(legacy=[False, True])
  def test_vmap_random_bits_distribution(self, legacy):
    with config.legacy_random_uniform(legacy):
      dtype = jnp.float32
      keys = lambda: jax.random.split(self.make_key(0), 10)

      def rand(key):
        nums = jax.vmap(lambda key: random.uniform(key, (1000,), dtype))(key)
        return nums.flatten()

      crand = jax.jit(rand)

      uncompiled_samples = rand(keys())
      compiled_samples = crand(keys())

      n_bits = jnp.finfo(dtype).nmant + (0 if legacy else 1)
      for samples in [uncompiled_samples, compiled_samples]:
        self._CheckCollisions(samples, n_bits)
        self._CheckKolmogorovSmirnovCDF(samples, scipy.stats.uniform().cdf,
                                        pval=0.005)

  def test_cannot_add(self):
    key = self.make_key(73)
    if not jnp.issubdtype(key.dtype, dtypes.prng_key):
      raise SkipTest('relies on typed key arrays')
    self.assertRaisesRegex(
        TypeError, r'add does not accept dtypes key<.*>, int.*',
        lambda: key + 47)

  def test_grad_of_prng_key(self):
    key = self.make_key(73)
    with self.assertRaisesRegex(TypeError, 'grad requires real- or complex-valued inputs'):
      jax.grad(lambda x: 1.)(key)
    out = jax.grad(lambda x: 1., allow_int=True)(key)
    self.assertArraysEqual(out, np.zeros(key.shape, jax.dtypes.float0))

  def test_random_split_doesnt_device_put_during_tracing(self):
    return  # this test doesn't apply to the RBG PRNG

  def test_randint_out_of_range(self):
    # TODO(mattjj): enable this test if/when RngBitGenerator supports it
    raise SkipTest('8-bit types not supported with RBG PRNG')


@jtu.with_config(jax_default_prng_impl='unsafe_rbg')
class UnsafeRBGPRNGTest(RBGPRNGTest):
  def make_key(self, seed):
    return random.PRNGKey(seed, impl="unsafe_rbg")

  @jtu.skip_on_devices("tpu")
  @jax.debug_key_reuse(False)
  def test_vmap_split_mapped_key_values(self):
    key = self.make_key(73)
    mapped_keys = random.split(key, num=3)
    vmapped_keys = vmap(random.split)(mapped_keys)
    ref_keys = random.split(mapped_keys[0], (3, 2))
    self.assertArraysEqual(random.key_data(vmapped_keys),
                           random.key_data(ref_keys))


class RandomUtilTest(RandomTestBase):
  def test_check_broadcast_shapes_empty(self):
    self.assertEqual(_check_broadcast_shapes("empty_test", (2,3)), (2,3))
    self.assertEqual(_check_broadcast_shapes("empty_test", None), ())

if __name__ == "__main__":
  absltest.main(testLoader=jtu.JaxTestLoader())
