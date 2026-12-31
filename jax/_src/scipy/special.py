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
import math
import operator
from typing import Any

import numpy as np

from jax._src import api_util
from jax._src import config
from jax._src import core
from jax._src import custom_derivatives
from jax._src import dispatch
from jax._src import dtypes
from jax._src import lax
from jax._src import numpy as jnp
from jax._src.numpy.ufuncs import isposinf, isneginf, sinc
from jax._src.api import Inline, jit, jvp, vmap
from jax._src.lax.double_word import two_sum
from jax._src.lax.erf import (
    _erfcx_from_grad_large,
    _split_square,
    erf_inv_core,
    erfcx_grad_impl as _erfcx_grad_impl,
    erfcx_grad_large,
    erfcx_impl as _erfcx_impl,
    erfcx_large,
    log_ndtr as _log_ndtr,
    ndtr as _ndtr,
    ndtri_exp_core,
)
from jax._src.lax.lax import AccuracyMode, _const as _lax_const
from jax._src.lax.special import random_gamma_grad
from jax._src.numpy import einsum as jnp_einsum
from jax._src.numpy import lax_numpy
from jax._src.numpy import vectorize as jnp_vectorize
from jax._src.numpy.util import promote_args_complex, promote_args_inexact, promote_dtypes_inexact
from jax._src.ops import special as ops_special
from jax._src.scipy.bessel import iv as iv, jn as jn, kn as kn, yn as yn
from jax._src.scipy.betaln import _betaln
from jax._src.scipy.gamma import gamma_real
from jax._src.typing import Array, ArrayLike
from jax._src.nn.functions import softmax as nn_softmax
from jax._src.nn.functions import log_softmax as nn_log_softmax

def gammaln(x: ArrayLike) -> Array:
  r"""Natural log of the absolute value of the gamma function.

  JAX implementation of :obj:`scipy.special.gammaln`.

  .. math::

     \mathrm{gammaln}(x) = \log(|\Gamma(x)|)

  Where :math:`\Gamma` is the :func:`~jax.scipy.special.gamma` function.

  Args:
    x: arraylike, real valued.

  Returns:
    array containing the values of the log-gamma function

  See Also:
    - :func:`jax.scipy.special.gammaln`: the natural log of the gamma function
    - :func:`jax.scipy.special.gammasgn`: the sign of the gamma function
    - :func:`jax.scipy.special.loggamma`: the principal branch of the log-gamma function

  Notes:
    ``gammaln`` does not support complex-valued inputs.
  """
  x, = promote_args_inexact("gammaln", x)
  return lax.lgamma(x)


@jit
def gammasgn(x: ArrayLike) -> Array:
  r"""Sign of the gamma function.

  JAX implementation of :obj:`scipy.special.gammasgn`.

  .. math::

    \mathrm{gammasgn}(x) = \begin{cases}
      +1 & \Gamma(x) > 0 \\
      -1 & \Gamma(x) < 0
    \end{cases}

  Where :math:`\Gamma` is the :func:`~jax.scipy.special.gamma` function.
  Because :math:`\Gamma(x)` is never zero, no condition is required for this case.

  * if :math:`x = -\infty`, NaN is returned.
  * if :math:`x = \pm 0`, :math:`\pm 1` is returned.
  * if :math:`x` is a negative integer, NaN is returned. The sign of gamma
    at a negative integer depends on from which side the pole is approached.
  * if :math:`x = \infty`, :math:`1` is returned.
  * if :math:`x` is NaN, NaN is returned.

  Args:
    x: arraylike, real valued.

  Returns:
    array containing the sign of the gamma function

  See Also:
    - :func:`jax.scipy.special.gamma`: the gamma function
    - :func:`jax.scipy.special.gammaln`: the natural log of the gamma function
  """
  x, = promote_args_inexact("gammasgn", x)
  if dtypes.issubdtype(x.dtype, np.complexfloating):
    raise ValueError("gammasgn does not support complex-valued inputs.")
  typ = x.dtype.type
  floor_x = lax.floor(x)
  x_negative = x < 0
  return jnp.select(
    [(x_negative & (x == floor_x)) | jnp.isnan(x),
     (x_negative & (floor_x % 2 != 0)) | ((x == 0) & jnp.signbit(x))],
    [typ(np.nan), typ(-1.0)],
    typ(1.0))


# Lanczos coefficients for g=7, N=9.
# Method: C. Lanczos, "A Precision Approximation of the Gamma Function",
#   SIAM J. Numer. Anal. Ser. B, 1, 1964. https://doi.org/10.1137/0701008
# Coefficients: GSL (specfunc/gamma.c), lanczos_7_c[9].
#   https://git.savannah.gnu.org/cgit/gsl.git/plain/specfunc/gamma.c
# See also: https://en.wikipedia.org/wiki/Lanczos_approximation
_LANCZOS_G = 7.0
_LANCZOS_COEFFS = np.array([
    0.99999999999980993,
    676.5203681218851,
    -1259.1392167224028,
    771.32342877765313,
    -176.61502916214059,
    12.507343278686905,
    -0.13857109526572012,
    9.9843695780195716e-6,
    1.5056327351493116e-7,
])


def _complex_loggamma(z: Array) -> Array:
  """Principal-branch log-gamma for complex arguments via Lanczos approximation.

  Uses the reflection formula for Re(z) < 0.5.
  """
  assert dtypes.issubdtype(z.dtype, np.complexfloating)

  # Reflection: for Re(z) < 0.5, use Gamma(z) = pi / (sin(pi*z) * Gamma(1-z))
  needs_reflection = jnp.real(z) < 0.5
  z_lanczos = jnp.where(needs_reflection, 1.0 - z, z)

  # Lanczos approximation: Ag(z) = c[0] + sum(c[k] / (z + k - 1), k=1..N-1)
  zz = z_lanczos - 1.0
  coeffs = jnp.asarray(_LANCZOS_COEFFS, dtype=z.dtype)
  ks = lax.expand_dims(jnp.arange(1, 9, dtype=z.dtype), tuple(range(zz.ndim)))
  ag = coeffs[0] + jnp.sum(
      lax.expand_dims(coeffs[1:], tuple(range(zz.ndim)))
      / (lax.expand_dims(zz, (zz.ndim,)) + ks), axis=-1)

  t = zz + _LANCZOS_G + 0.5
  half_log2pi = jnp.asarray(0.5 * np.log(2.0 * np.pi), dtype=z.dtype)
  log_gamma_lanczos = (
      half_log2pi
      + (zz + 0.5) * jnp.log(t)
      - t
      + jnp.log(ag)
  )

  # Mask z to a safe value in the reflection branch so the unselected
  # path never produces NaN (which would contaminate gradients via
  # jnp.where's VJP: 0 * NaN = NaN in IEEE 754).
  z_safe = jnp.where(needs_reflection, z, jnp.full_like(z, 0.5))
  reflected = (
      jnp.log(jnp.asarray(np.pi, dtype=z.dtype))
      - jnp.log(jnp.sin(np.pi * z_safe))
      - log_gamma_lanczos
  )

  return jnp.where(needs_reflection, reflected, log_gamma_lanczos)


def _complex_gamma(z: Array) -> Array:
  """Gamma function for complex arguments via exp(loggamma(z))."""
  is_nan = jnp.isnan(z)
  is_pole = (jnp.imag(z) == 0) & (jnp.real(z) == jnp.floor(jnp.real(z))) & (jnp.real(z) <= 0)
  nan_val = jnp.array(complex(jnp.nan, jnp.nan), dtype=z.dtype)
  # Mask poles/NaN to a safe value before calling loggamma, so the
  # unselected path doesn't produce NaN that contaminates gradients
  # via jnp.where's VJP (0 * NaN = NaN).
  safe = is_pole | is_nan
  z_safe = jnp.where(safe, jnp.ones_like(z), z)
  return jnp.where(safe, nan_val, jnp.exp(_complex_loggamma(z_safe)))


@jit
def _complex_loggamma_scipy(z: Array) -> Array:
  """Principal branch of the logarithm of the gamma function for complex arguments.

  Matches SciPy's branch cuts (single cut on the negative real axis).
  """
  is_nan = jnp.isnan(z)
  is_pole = (jnp.imag(z) == 0) & (jnp.real(z) == jnp.floor(jnp.real(z))) & (jnp.real(z) <= 0)
  nan_val = jnp.array(complex(jnp.nan, jnp.nan), dtype=z.dtype)

  safe = is_pole | is_nan
  z_safe = jnp.where(safe, jnp.ones_like(z), z)

  n = jnp.maximum(0, jnp.ceil(0.5 - jnp.real(z_safe)).astype(int))

  def cond_fun(state):
    k, _ = state
    return jnp.any(k < n)

  def body_fun(state):
    k, sum_log = state
    mask = k < n
    zk = jnp.where(mask, z_safe + k, jnp.ones_like(z_safe))
    return k + 1, sum_log + jnp.where(mask, jnp.log(zk), jnp.zeros_like(sum_log))

  # Shift z into the right half-plane using loggamma(z) = loggamma(z+n) - sum_{k=0}^{n-1} log(z+k)
  # to match SciPy's branch cuts along the negative real axis.
  _, sum_log = lax.while_loop(cond_fun, body_fun, (0, jnp.zeros_like(z_safe)))

  res = _complex_loggamma(z_safe + n) - sum_log
  return jnp.where(safe, nan_val, res)


def loggamma(x: ArrayLike) -> Array:
  r"""Principal branch of the logarithm of the gamma function.

  JAX implementation of :obj:`scipy.special.loggamma`.

  Defined to be :math:`\log(\Gamma(x))` for :math:`x > 0` and
  extended to the complex plane by analytic continuation. The
  function has a single branch cut on the negative real axis.

  Args:
    x: arraylike, real or complex valued.

  Returns:
    array containing the values of the loggamma function. For complex inputs,
    the output is complex-valued.

  See Also:
    - :func:`jax.scipy.special.gamma`: the gamma function.
    - :func:`jax.scipy.special.gammaln`: the natural log of the absolute value of the gamma function.
  """
  x, = promote_args_inexact("loggamma", x)
  if dtypes.issubdtype(x.dtype, np.complexfloating):
    return _complex_loggamma_scipy(x)
  res = lax.lgamma(x)
  return jnp.where(x >= 0, res, jnp.nan)


def gamma(x: ArrayLike) -> Array:
  r"""The gamma function.

  JAX implementation of :obj:`scipy.special.gamma`.

  The gamma function is defined for :math:`\Re(z)>0` as

  .. math::

     \mathrm{gamma}(z) = \Gamma(z) = \int_0^\infty t^{z-1}e^{-t}\mathrm{d}t

  and is extended by analytic continuation to arbitrary complex values `z`.
  For positive integers `n`, the gamma function is related to the
  :func:`~jax.scipy.special.factorial` function via the following identity:

  .. math::

     \Gamma(n) = (n - 1)!

  For real inputs:

  * if :math:`x = -\infty`, NaN is returned.
  * if :math:`x = \pm 0`, :math:`\pm \infty` is returned.
  * if :math:`x` is a negative integer, NaN is returned. The sign of gamma
    at a negative integer depends on from which side the pole is approached.
  * if :math:`x = \infty`, :math:`\infty` is returned.
  * if :math:`x` is NaN, NaN is returned.

  For complex inputs:

  * at non-positive integers (poles), ``nan+nanj`` is returned, matching SciPy.
  * if either real or imaginary component is NaN, ``nan+nanj`` is returned.

  Args:
    x: arraylike, real or complex valued. Complex inputs use a Lanczos
       approximation with reflection formula.

  Returns:
    array containing the values of the gamma function. For complex inputs,
    the output is complex-valued.

  See Also:
    - :func:`jax.scipy.special.factorial`: the factorial function.
    - :func:`jax.scipy.special.gammaln`: the natural log of the gamma function
    - :func:`jax.scipy.special.gammasgn`: the sign of the gamma function

  Notes:
    For complex inputs, the implementation uses the Lanczos approximation
    (g=7, N=9 coefficients) with the reflection formula for Re(z) < 0.5.
  """
  x, = promote_args_inexact("gamma", x)
  if dtypes.issubdtype(x.dtype, np.complexfloating):
    return _complex_gamma(x)
  if x.dtype == np.float64:
    return gamma_real(x)
  return gamma_real(x.astype(np.float32)).astype(x.dtype)


def betaln(a: ArrayLike, b: ArrayLike) -> Array:
  r"""Natural log of the absolute value of the beta function

  JAX implementation of :obj:`scipy.special.betaln`.

  .. math::

     \mathrm{betaln}(a, b) = \log |B(a, b)|

  where :math:`B` is the :func:`~jax.scipy.special.beta` function.

  Args:
    a: arraylike, real-valued.  Parameter *a* of the beta distribution.
    b: arraylike, real-valued.  Parameter *b* of the beta distribution.

  Returns:
    array containing the logarithm of the absolute value of the beta function

  See Also:
    :func:`jax.scipy.special.beta`
  """
  a, b = promote_args_inexact("betaln", a, b)
  if dtypes.issubdtype(a.dtype, np.complexfloating):
    raise ValueError("betaln does not support complex-valued inputs.")
  return _betaln(a, b)


def factorial(n: ArrayLike, exact: bool = False) -> Array:
  r"""Factorial function

  JAX implementation of :obj:`scipy.special.factorial`

  .. math::

     \mathrm{factorial}(n) = n! = \prod_{k=1}^n k

  Args:
    n: arraylike, values for which factorial will be computed elementwise
    exact: bool, only ``exact=False`` is supported.

  Returns:
    array containing values of the factorial.

  Notes:
    This computes the float-valued factorial via the :func:`~jax.scipy.special.gamma`
    function. JAX does not support exact factorials, because it is not particularly
    useful: above ``n=20``, the exact result cannot be represented by 64-bit integers,
    which are the largest integers available to JAX.

  See Also:
    :func:`jax.scipy.special.gamma`
  """
  if exact:
    raise NotImplementedError("factorial with exact=True")
  n, = promote_args_inexact("factorial", n)
  is_neg = n < 0
  return jnp.where(is_neg, 0, gamma(jnp.where(is_neg, 0, n) + 1))


def comb(N: ArrayLike, k: ArrayLike, *, repetition: bool = False) -> Array:
  r"""The number of combinations of N things taken k at a time ("N choose k").

  JAX implementation of :func:`scipy.special.comb`.

  .. math::

    \mathrm{comb}(N, k) = \binom{N}{k} = \frac{N!}{k!\,(N - k)!}

  Args:
    N: arraylike, number of things.
    k: arraylike, number of elements taken.
    repetition: bool, compute the number of combinations with repetition.

  Returns:
    array containing the total number of combinations.

  Notes:
    This computes the float-valued binomial coefficient via the
    :func:`~jax.scipy.special.gammaln` function. The ``exact`` argument
    from :func:`scipy.special.comb` is not supported because JAX does not
    support arbitrary-precision integers. If ``N < 0``, ``k < 0``, or
    ``k > N`` and ``repetition=False``, then 0 is returned.

  See Also:
    - :func:`jax.scipy.special.factorial`
    - :func:`jax.scipy.special.gammaln`
  """
  N, k = promote_args_inexact("comb", N, k)

  if repetition:
    cond = (k == 0) & (N >= 0)
    result = comb(N + k - 1, k, repetition=False)
    return jnp.where(cond, 1.0, result)

  cond = (k <= N) & (N >= 0) & (k >= 0)
  safe_N = jnp.where(cond, N, 0.0)
  safe_k = jnp.where(cond, k, 0.0)
  result = lax.exp(gammaln(safe_N + 1) - gammaln(safe_k + 1) - gammaln(safe_N + 1 - safe_k))
  return jnp.where(cond, result, 0.0)


def beta(a: ArrayLike, b: ArrayLike) -> Array:
  r"""The beta function

  JAX implementation of :obj:`scipy.special.beta`.

  .. math::

     \mathrm{beta}(a, b) = B(a, b) = \frac{\Gamma(a)\Gamma(b)}{\Gamma(a + b)}

  where :math:`\Gamma` is the :func:`~jax.scipy.special.gamma` function.

  Args:
    a: arraylike, real-valued. Parameter *a* of the beta distribution.
    b: arraylike, real-valued. Parameter *b* of the beta distribution.

  Returns:
    array containing the values of the beta function.

  See Also:
    - :func:`jax.scipy.special.gamma`
    - :func:`jax.scipy.special.betaln`
  """
  a, b = promote_args_inexact("beta", a, b)
  if dtypes.issubdtype(a.dtype, np.complexfloating):
    raise ValueError("beta does not support complex-valued inputs.")
  sign = gammasgn(a) * gammasgn(b) * gammasgn(a + b)
  return sign * lax.exp(betaln(a, b))


def betainc(a: ArrayLike, b: ArrayLike, x: ArrayLike) -> Array:
  r"""The regularized incomplete beta function.

  JAX implementation of :obj:`scipy.special.betainc`.

  .. math::

     \mathrm{betainc}(a, b, x) = \frac{1}{B(a, b)}\int_0^x t^{a-1}(1-t)^{b-1}\mathrm{d}t

  where :math:`B(a, b)` is the :func:`~jax.scipy.special.beta` function.

  Args:
    a: arraylike, real-valued. Parameter *a* of the beta distribution.
    b: arraylike, real-valued. Parameter *b* of the beta distribution.
    x: arraylike, real-valued. Upper limit of the integration.

  Returns:
    array containing values of the betainc function

  See Also:
    - :func:`jax.scipy.special.beta`
    - :func:`jax.scipy.special.betaln`
  """
  a, b, x = promote_args_inexact("betainc", a, b, x)
  if dtypes.issubdtype(x.dtype, np.complexfloating):
    raise ValueError("betainc does not support complex-valued inputs.")
  return lax.betainc(a, b, x)


def betaincinv(a: ArrayLike, b: ArrayLike, y: ArrayLike) -> Array:
  r"""The inverse of the regularized incomplete beta function in ``x``.

  JAX implementation of :obj:`scipy.special.betaincinv`.

  Returns :math:`x \in [0, 1]` such that :math:`\mathrm{betainc}(a, b, x) = y`.
  Equivalently, ``betaincinv(a, b, y)`` is the quantile function of the beta
  distribution with shape parameters ``a`` and ``b``.

  Args:
    a: arraylike, real-valued. Positive parameter *a* of the beta distribution.
    b: arraylike, real-valued. Positive parameter *b* of the beta distribution.
    y: arraylike, real-valued. Probability in the interval :math:`[0, 1]`.

  Returns:
    array containing values of the betaincinv function. Returns ``0`` for
    ``y == 0`` and ``1`` for ``y == 1``, and ``nan`` for ``y`` outside
    :math:`[0, 1]`, ``a <= 0``, ``b <= 0``, or ``a`` or ``b`` infinite with
    ``0 < y < 1``.

  Notes:
    The result is accurate to about the accuracy of :func:`jax.scipy.special.betainc`,
    which decreases for large ``a`` and ``b``. Results smaller than the smallest
    positive normal number of the output dtype are returned as ``0``.

    Gradients are only supported with respect to ``y``, as for
    :func:`jax.scipy.special.betainc`, which does not support gradients with
    respect to ``a`` and ``b``.

  Examples:
    >>> y = jnp.array([0.0, 0.25, 0.5, 0.75, 1.0])
    >>> with jnp.printoptions(precision=4):
    ...   print(jax.scipy.special.betaincinv(2.0, 3.0, y))
    [0.     0.243  0.3857 0.5437 1.    ]

  See Also:
    - :func:`jax.scipy.special.betainc`
    - :func:`jax.scipy.special.betaln`
  """
  a, b, y = promote_args_inexact("betaincinv", a, b, y)
  if dtypes.issubdtype(a.dtype, np.complexfloating):
    raise ValueError("betaincinv does not support complex-valued inputs.")
  a, b, y = jnp.broadcast_arrays(a, b, y)
  if dtypes.finfo(a.dtype).bits < 32:
    return _betaincinv(
        a.astype(np.float32), b.astype(np.float32), y.astype(np.float32)
    ).astype(a.dtype)
  return _betaincinv(a, b, y)


# The solver below follows the structure of `incbi` in Cephes (Stephen L.
# Moshier, http://www.netlib.org/cephes/): the initial approximation of
# Majumder and Bhattacharjee (AS 109, Applied Statistics 22, 411-414, 1973) for
# a, b > 1, followed by Newton's method safeguarded by an interval that is
# bisected whenever a step leaves it. It differs from `incbi` in iterating on
# log(betainc) as a function of log(x) rather than on betainc as a function of
# x, which makes the iteration converge in a few steps even when the result is
# many orders of magnitude below 1, and in being vectorized: each element has
# its own interval and stops iterating once it has converged.

def _betaincinv_initial_guess(a: Array, b: Array, log_p: Array,
                              lbeta: Array) -> tuple[Array, Array]:
  # Returns an approximation of the solution x of betainc(a, b, x) = p for
  # x < 1/2, and log(a B(a, b) p), the log of the x^a term of betainc.
  p = lax.exp(log_p)
  log_small = log_p + lax.log(a) + lbeta  # betainc(a, b, x) ~= x^a / (a B(a, b))
  x_small = lax.exp(log_small / a)

  # AS 109, for a, b > 1: x = a / (a + b exp(2 d)) with d chosen to match the
  # normal quantile of p.
  use_normal = (a > 1.0) & (b > 1.0)
  a_n = jnp.where(use_normal, a, 2.0)
  b_n = jnp.where(use_normal, b, 2.0)
  # ndtri(0) and ndtri(1) are infinite, which would give NaNs below.
  fi = dtypes.finfo(p.dtype)
  p_n = jnp.where(use_normal, jnp.clip(p, fi.tiny, 1.0 - fi.epsneg), 0.5)
  yp = -ndtri(p_n)
  r = 1.0 / (2.0 * a_n - 1.0)
  s = 1.0 / (2.0 * b_n - 1.0)
  lgm = (yp * yp - 3.0) / 6.0
  h = 2.0 / (r + s)
  d = 2.0 * (yp * lax.sqrt(h + lgm) / h
             - (s - r) * (lgm + 5.0 / 6.0 - 2.0 / (3.0 * h)))
  x_normal = jnp.exp(-jnp.logaddexp(0.0, lax.log(b_n / a_n) + d))
  return jnp.where(use_normal, x_normal, x_small), log_small


_BETAINCINV_UPPER_TAIL_MIN_X = 1e-3


@custom_derivatives.custom_jvp
def _betaincinv(a: Array, b: Array, y: Array) -> Array:
  return _betaincinv_impl(a, b, y)


@jit
def _betaincinv_impl(a: Array, b: Array, y: Array) -> Array:
  dtype = a.dtype
  finfo = dtypes.finfo(dtype)
  tiny = float(finfo.tiny)
  tol = 4.0 * float(finfo.eps)

  is_nan = (jnp.isnan(a) | jnp.isnan(b) | jnp.isnan(y) | (a <= 0.0)
            | (b <= 0.0) | (y < 0.0) | (y > 1.0))
  is_zero = ~is_nan & (y == 0.0)
  is_one = ~is_nan & (y == 1.0)
  # Like scipy, which returns nan for 0 < y < 1 if a or b is infinite, except
  # for the distributions that are a point mass at 1 (a = inf, b = 1) or 0.
  is_inf_one = ~is_nan & (a == np.inf) & (b == 1.0)
  is_inf_zero = ~is_nan & (a == 1.0) & (b == np.inf)
  is_nan = is_nan | (~(is_zero | is_one | is_inf_one | is_inf_zero)
                     & (jnp.isinf(a) | jnp.isinf(b)))
  safe = ~(is_nan | is_zero | is_one | is_inf_one | is_inf_zero)
  # Keep a + b finite, for which lax.betainc is nan, for huge a or b.
  big = float(finfo.max) ** 0.75
  a = jnp.where(safe, jnp.minimum(a, big), 1.0)
  b = jnp.where(safe, jnp.minimum(b, big), 1.0)
  y = jnp.where(safe, y, 0.5)

  # Solve for the root in the half of [0, 1] that contains it, reflecting
  # (betainc(a, b, x) = 1 - betainc(b, a, 1 - x)) if it is in the upper half.
  # So the root xi is at most about 1/2. The lower and upper tail probabilities
  # of xi are pl and pu = 1 - pl, and one of them is y itself. The iteration
  # below works with whichever is smaller (when xi is not tiny), since 1 - y is
  # exact only for y >= 1/2 and the other tail would lose all precision when y
  # is within a few ulps of 1.
  half = jnp.full_like(a, 0.5)
  y_gt_half = y > 0.5
  p_half = lax.betainc(jnp.where(y_gt_half, b, a), jnp.where(y_gt_half, a, b),
                       half)
  reflect = jnp.where(y_gt_half, (1.0 - y) < p_half, y > p_half)
  a_r = jnp.where(reflect, b, a)
  b_r = jnp.where(reflect, a, b)
  log_y = lax.log(y)
  log_1my = lax.log1p(-y)
  log_pl = jnp.where(reflect, log_1my, log_y)
  log_pu = jnp.where(reflect, log_y, log_1my)
  lbeta = _betaln(a, b)

  x0, log_small = _betaincinv_initial_guess(a_r, b_r, log_pl, lbeta)
  # The root is below the smallest normal number if betainc(a, b, tiny) > p.
  is_underflow = safe & (log_small < a_r * math.log(tiny))
  safe = safe & ~is_underflow
  # xi in (lo, hi) throughout.
  hi_0 = 0.75
  x = jnp.clip(jnp.where(jnp.isfinite(x0), x0, 0.5), tiny, hi_0)
  lo = jnp.full_like(x, tiny)
  hi = jnp.full_like(x, hi_0)
  log_pl = jnp.where(safe, log_pl, 0.0)
  log_pu = jnp.where(safe, log_pu, 0.0)

  def cond_fn(carry):
    return (carry["i"] < 60) & jnp.any(~carry["done"])

  def body_fn(carry):
    x, lo, hi, done = carry["x"], carry["lo"], carry["hi"], carry["done"]
    active = ~done
    x_a = jnp.where(active, x, 0.5)
    # If xi is tiny, 1 - xi is rounded, which loses relative precision in xi
    # but not in the result if it is reflected, 1 - xi.
    use_upper = (log_pu < log_pl) & ((x_a > _BETAINCINV_UPPER_TAIL_MIN_X) | reflect)
    # Evaluate the tail by lax.betainc, at x = 0 where the element is done,
    # which skips the iterations of its continued fraction.
    f = lax.betainc(jnp.where(use_upper, b_r, a_r), jnp.where(use_upper, a_r, b_r),
                    jnp.where(active, jnp.where(use_upper, 1.0 - x_a, x_a), 0.0))
    log_x_pdf = a_r * lax.log(x_a) + (b_r - 1.0) * lax.log1p(-x_a) - lbeta
    # Where the tail underflows, use its leading term, x pdf(x) / a for the
    # lower tail (as x -> 0) and (1 - x) pdf(x) / b for the upper tail (as
    # x -> 1), so that the residual still points to the root.
    log_f_asymp = log_x_pdf - jnp.where(
        use_upper, lax.log(b_r) + lax.log(x_a) - lax.log1p(-x_a), lax.log(a_r))
    log_f = jnp.where(f >= tiny, lax.log(jnp.maximum(f, tiny)), log_f_asymp)
    sign = jnp.where(use_upper, -1.0, 1.0)
    # residual > 0 iff x is above the root.
    residual = sign * (log_f - jnp.where(use_upper, log_pu, log_pl))
    residual = jnp.where(active, residual, 0.0)
    lo = jnp.where(active & (residual < 0.0), x, lo)
    hi = jnp.where(active & (residual >= 0.0), x, hi)
    # Newton step in log(x), with d/dlog(x) of log(tail) = +-x pdf(x) / tail.
    d_residual = lax.exp(log_x_pdf - log_f)
    step = residual / jnp.maximum(d_residual, tiny)
    x_new = x * lax.exp(-step)
    # Bisect (in log(x)) where Newton's method leaves the interval.
    x_mid = lax.exp(0.5 * (lax.log(lo) + lax.log(hi)))
    converged = ((jnp.abs(step) <= tol) | (jnp.abs(residual) <= tol)
                 | (reflect & use_upper & (jnp.abs(x_new - x) <= finfo.eps)))
    # A converged step may stay at x, which is now an end of (lo, hi), so
    # accept it anywhere in [lo, hi], but not outside it: where the tail is
    # flat in x, the residual is small everywhere and the step is meaningless.
    # Stop once the interval can't be bisected any further.
    converged = converged & (x_new >= lo) & (x_new <= hi)
    in_interval = (x_new > lo) & (x_new < hi)
    x_new = jnp.where(in_interval | converged, x_new, x_mid)
    bracket_closed = (x_mid <= lo) | (x_mid >= hi)
    x_new = jnp.where(active, x_new, x)
    return {"x": x_new, "lo": lo, "hi": hi,
            "done": done | converged | bracket_closed, "i": carry["i"] + 1}

  carry = lax.while_loop(cond_fn, body_fn, {
      "x": x, "lo": lo, "hi": hi, "done": ~safe, "i": jnp.zeros((), np.int32)})
  x = carry["x"]
  x = jnp.where(is_underflow, 0.0, x)
  x = jnp.where(reflect, 1.0 - x, x)
  x = jnp.where(is_inf_zero, 0.0, x)
  x = jnp.where(is_inf_one, 1.0, x)
  x = jnp.where(is_zero, 0.0, x)
  x = jnp.where(is_one, 1.0, x)
  # Like jnp.where(is_nan, np.nan, x), but without a NaN constant, so that
  # with jit disabled, debug_nans only raises for inputs with a NaN result.
  inf_if_nan = jnp.where(is_nan, np.inf, 0.0)
  return jnp.where(is_nan, inf_if_nan - inf_if_nan, x)


@partial(_betaincinv.defjvp, symbolic_zeros=True)
def _betaincinv_jvp(primals, tangents):
  (a, b, y), (a_dot, b_dot, y_dot) = primals, tangents
  x = _betaincinv(a, b, y)
  if (type(a_dot) is not custom_derivatives.SymbolicZero
      or type(b_dot) is not custom_derivatives.SymbolicZero):
    raise ValueError(
        "Betaincinv gradient with respect to a and b not supported.")
  if type(y_dot) is custom_derivatives.SymbolicZero:
    return x, jnp.zeros_like(x)
  return x, _betaincinv_grad_y(a, b, x) * y_dot


@jit
def _betaincinv_grad_y(a: Array, b: Array, x: Array) -> Array:
  # Implicit differentiation of betainc(a, b, x) = y: dx/dy = 1 / pdf(x), where
  # pdf(x) = x^(a - 1) (1 - x)^(b - 1) / B(a, b).
  is_interior = (x > 0.0) & (x < 1.0)
  x_i = jnp.where(is_interior, x, 0.5)
  # Keep a + b finite, as in _betaincinv_impl.
  big = float(dtypes.finfo(x.dtype).max) ** 0.75
  a_c, b_c = jnp.minimum(a, big), jnp.minimum(b, big)
  dx_dy = lax.exp(_betaln(a_c, b_c) - xlogy(a_c - 1.0, x_i)
                  - xlog1py(b_c - 1.0, -x_i))
  # At x = 0 (y = 0), 1 / pdf is inf for a > 1, 1 / b for a = 1 and 0 for
  # a < 1. At x = 1 (y = 1) it is the same with a and b swapped.
  dx_dy = jnp.where(x == 0.0,
                    jnp.where(a > 1.0, np.inf, jnp.where(a == 1.0, 1.0 / b, 0.0)),
                    dx_dy)
  dx_dy = jnp.where(x == 1.0,
                    jnp.where(b > 1.0, np.inf, jnp.where(b == 1.0, 1.0 / a, 0.0)),
                    dx_dy)
  return jnp.where(jnp.isnan(x), x, dx_dy)


def digamma(x: ArrayLike) -> Array:
  r"""The digamma function

  JAX implementation of :obj:`scipy.special.digamma`.

  .. math::

     \mathrm{digamma}(x) = \psi(x) = \frac{\mathrm{d}}{\mathrm{d}x}\log \Gamma(x)

  where :math:`\Gamma(x)` is the :func:`~jax.scipy.special.gamma` function.

  Args:
    x: arraylike, real-valued.

  Returns:
    array containing values of the digamma function.

  Notes:
    The JAX version of `digamma` accepts real-valued inputs.

  See also:
    - :func:`jax.scipy.special.gamma`
    - :func:`jax.scipy.special.polygamma`
  """
  x, = promote_args_inexact("digamma", x)
  return lax.digamma(x)


def gammainc(a: ArrayLike, x: ArrayLike) -> Array:
  r"""The regularized lower incomplete gamma function.

  JAX implementation of :obj:`scipy.special.gammainc`.

  .. math::

     \mathrm{gammainc}(a, x) = \frac{1}{\Gamma(a)}\int_0^x t^{a-1}e^{-t}\mathrm{d}t

  where :math:`\Gamma(a)` is the :func:`~jax.scipy.special.gamma` function.

  Args:
    a: arraylike, real-valued. Positive shape parameter of the gamma distribution.
    x: arraylike, real-valued. Non-negative upper limit of integration

  Returns:
    array containing values of the gammainc function.

  See Also:
    - :func:`jax.scipy.special.gamma`
    - :func:`jax.scipy.special.gammaincc`
  """
  a, x = promote_args_inexact("gammainc", a, x)
  return lax.igamma(a, x)


def gammaincc(a: ArrayLike, x: ArrayLike) -> Array:
  r"""The regularized upper incomplete gamma function.

  JAX implementation of :obj:`scipy.special.gammaincc`.

  .. math::

     \mathrm{gammaincc}(a, x) = \frac{1}{\Gamma(a)}\int_x^\infty t^{a-1}e^{-t}\mathrm{d}t

  where :math:`\Gamma(a)` is the :func:`~jax.scipy.special.gamma` function.

  Args:
    a: arraylike, real-valued. Positive shape parameter of the gamma distribution.
    x: arraylike, real-valued. Non-negative lower limit of integration

  Returns:
    array containing values of the gammaincc function.

  See Also:
    - :func:`jax.scipy.special.gamma`
    - :func:`jax.scipy.special.gammainc`
  """
  a, x = promote_args_inexact("gammaincc", a, x)
  return lax.igammac(a, x)


def gammaincinv(a: ArrayLike, y: ArrayLike) -> Array:
  r"""The inverse of the regularized lower incomplete gamma function.

  JAX implementation of :obj:`scipy.special.gammaincinv`.

  Returns :math:`x \ge 0` such that :math:`\mathrm{gammainc}(a, x) = y`.
  Equivalently, ``gammaincinv(a, y)`` is the quantile function of the
  standard gamma distribution with shape parameter ``a``.

  Args:
    a: arraylike, real-valued. Positive shape parameter of the gamma distribution.
    y: arraylike, real-valued. Probability in the interval :math:`[0, 1]`.

  Returns:
    array containing values of the gammaincinv function. Returns ``0`` for
    ``y == 0`` and ``inf`` for ``y == 1``, and ``nan`` for ``y`` outside
    :math:`[0, 1]`, ``a < 0``, or ``a`` in ``{0, inf}`` with ``0 < y < 1``.

  Notes:
    Gradients with respect to both ``a`` and ``y`` are supported.

  Examples:
    >>> y = jnp.array([0.0, 0.25, 0.5, 0.75, 1.0])
    >>> with jnp.printoptions(precision=4):
    ...   print(jax.scipy.special.gammaincinv(2.0, y))
    [0.     0.9613 1.6783 2.6926    inf]

  See Also:
    - :func:`jax.scipy.special.gammainc`
    - :func:`jax.scipy.special.gammainccinv`
  """
  a, y = promote_args_inexact("gammaincinv", a, y)
  return _gammaincinv_dispatch("gammaincinv", a, y, False)


def gammainccinv(a: ArrayLike, y: ArrayLike) -> Array:
  r"""The inverse of the regularized upper incomplete gamma function.

  JAX implementation of :obj:`scipy.special.gammainccinv`.

  Returns :math:`x \ge 0` such that :math:`\mathrm{gammaincc}(a, x) = y`.
  This is more accurate than ``gammaincinv(a, 1 - y)`` when ``y`` is small.

  Args:
    a: arraylike, real-valued. Positive shape parameter of the gamma distribution.
    y: arraylike, real-valued. Probability in the interval :math:`[0, 1]`.

  Returns:
    array containing values of the gammainccinv function. Returns ``inf`` for
    ``y == 0`` and ``0`` for ``y == 1``, and ``nan`` for ``y`` outside
    :math:`[0, 1]`, ``a < 0``, or ``a`` in ``{0, inf}`` with ``0 < y < 1``.

  Notes:
    Gradients with respect to both ``a`` and ``y`` are supported.

  Examples:
    >>> y = jnp.array([0.0, 0.25, 0.5, 0.75, 1.0])
    >>> with jnp.printoptions(precision=4):
    ...   print(jax.scipy.special.gammainccinv(2.0, y))
    [   inf 2.6926 1.6783 0.9613 0.    ]

  See Also:
    - :func:`jax.scipy.special.gammaincc`
    - :func:`jax.scipy.special.gammaincinv`
  """
  a, y = promote_args_inexact("gammainccinv", a, y)
  return _gammaincinv_dispatch("gammainccinv", a, y, True)


def _gammaincinv_dispatch(name: str, a: Array, y: Array,
                          complement: bool) -> Array:
  if dtypes.issubdtype(a.dtype, np.complexfloating):
    raise ValueError(f"{name} does not support complex-valued inputs.")
  a, y = jnp.broadcast_arrays(a, y)
  if dtypes.finfo(a.dtype).bits < 32:
    return _gammaincinv(
        a.astype(np.float32), y.astype(np.float32), complement
    ).astype(a.dtype)
  return _gammaincinv(a, y, complement)


# The initial approximation below follows A. R. DiDonato and A. H. Morris,
# "Computation of the Incomplete Gamma Function Ratios and their Inverse",
# ACM Trans. Math. Softw. 12(4), 377-393 (1986),
# https://doi.org/10.1145/22721.23109, and is adapted from the TensorFlow
# Probability implementation of `tfp.math.igammainv` (Apache 2.0 license),
# https://github.com/tensorflow/probability/blob/main/tensorflow_probability/python/math/special.py
# Equation numbers refer to the paper.

def _gammaincinv_eq23(log_b: Array, v: Array, a: Array) -> Array:
  return -log_b + xlogy(a - 1.0, v) - lax.log1p((1.0 - a) / (1.0 + v))


def _gammaincinv_eq25(a: Array, y: Array) -> Array:
  # x = y + c1 + c2 / y + c3 / y^2 + c4 / y^3 + c5 / y^4, where c1 is
  # (a - 1) log(y) and, for k >= 2, c_k is (a - 1) times a polynomial in c1
  # whose coefficients are polynomials in a.
  poly = lax.polynomial
  c1 = xlogy(a - 1.0, y)
  c2 = poly(c1, [1.0, 1.0])
  c3 = poly(c1, [poly(a, [-5 / 2, 3 / 2]), a - 2.0, -1 / 2])
  c4 = poly(c1, [poly(a, [47 / 6, -46 / 6, 11 / 6]), poly(a, [7.0, -6.0, 1.0]),
                 poly(a, [5 / 2, -3 / 2]), 1 / 3])
  c5 = poly(c1, [poly(a, [-379 / 12, 477 / 12, -195 / 12, 25 / 12]),
                 poly(a, [-61 / 2, 36.0, -25 / 2, 1.0]),
                 poly(a, [-13.0, 13.0, -3.0]), poly(a, [-17 / 6, 11 / 6]),
                 -1 / 4])
  return y + c1 + (a - 1.0) * poly(1.0 / y, [0.0, c2, c3, c4, c5])


def _gammaincinv_eq32(p: Array, q: Array) -> Array:
  # Rational approximation to the standard normal quantile of p.
  t = lax.sqrt(-2.0 * lax.log(jnp.minimum(p, q)))
  num = lax.polynomial(t, [3.31125922108741, 11.6616720288968,
                           4.28342155967104, 0.213623493715853])
  den = lax.polynomial(t, [1.0, 6.61053765625462, 6.40691597760039,
                           1.27364489782223, 0.36117081018842e-1])
  s = t - num / den
  return jnp.where(p < 0.5, -s, s)


def _lgamma1p(a: Array) -> Array:
  # lgamma(1 + a), also for small a, where 1 + a rounds. For a < 0.01 this is
  # the Taylor series a (-euler_gamma + sum_k (-1)^k zeta(k) / k a^(k - 1)).
  # log(a) + lgamma(a) is no alternative there: both terms are about -log(a)
  # in magnitude while their sum is about -euler_gamma a, so it cancels.
  zeta = [1.6449340668482264, 1.2020569031595942, 1.0823232337111382,
          1.0369277551433699, 1.0173430619844491, 1.0083492773819228,
          1.0040773561979443, 1.0020083928260822]
  is_small = a < 0.01
  a_small = jnp.where(is_small, a, 0.0)
  series = a_small * lax.polynomial(a_small, [-np.euler_gamma] + [
      (-1) ** k * z / k for k, z in enumerate(zeta, start=2)], unroll=9)
  return jnp.where(is_small, series, lax.lgamma(1.0 + a))


def _gammaincc_small_x(a: Array, x: Array, lgamma1p_a: Array) -> Array:
  # gammaincc(a, x) for 0 < x < 1.1 as
  #   1 - x^a / Gamma(a + 1) - x^a / Gamma(a) sum_{n>=1} (-x)^n / (n! (a + n))
  #   = -expm1(u) - a x e^u sum_{n>=1} (-1)^n x^(n - 1) / (n! (a + n)),
  # with u = log(x^a / Gamma(a + 1)). Unlike 1 - gammainc(a, x), this stays
  # accurate when the result is small (for small a). This follows igamc_series
  # in Cephes.
  terms = [(-1) ** n / math.factorial(n) / (a + n) for n in range(1, 21)]
  u = a * lax.log(x) - lgamma1p_a
  return (-lax.expm1(u)
          - a * x * lax.exp(u) * lax.polynomial(x, terms, unroll=20))


def _gammaincinv_eq34(a: Array, x: Array, enabled: Array) -> Array:
  # Partial sum of 1 + x / (a + 1) + x^2 / ((a + 1) (a + 2)) + ... up to the
  # first term below 1e-4. Where enabled, x <= 0.7 (a + 1), so that each term
  # is at most 0.7 times the previous one and the 26th term is below 1e-4
  # (0.7^26 < 1e-4).
  def cond_fn(carry):
    return (carry["n"] <= 26) & ~jnp.all(carry["done"])

  def body_fn(carry):
    term = carry["term"] * x / (a + carry["n"])
    return {
        "n": carry["n"] + 1,
        "done": carry["done"] | (term < 1e-4),
        "term": term,
        "total": jnp.where(carry["done"], carry["total"],
                           carry["total"] + term),
    }

  one = jnp.ones_like(x)
  init = {"n": lax.full((), 1, x.dtype), "done": ~enabled, "term": one,
          "total": one}
  return lax.while_loop(cond_fn, body_fn, init)["total"]


def _gammaincinv_initial_guess(
    a: Array,
    p: Array,
    q: Array,
    complement: bool,
    lgamma_a: Array,
    lgamma1p_a: Array,
) -> Array:
  # Each approximation below is used in part of the domain but evaluated for
  # all elements. Its inputs are clamped, or replaced by placeholder values,
  # outside of that part, so that the approximations that are not selected
  # don't produce NaNs or overflow.
  log_p = lax.log1p(-q) if complement else lax.log(p)
  log_q = lax.log(q) if complement else lax.log1p(-p)
  is_small_a = a < 1.0
  # |s| < 40 below even for subnormal p or q, so for a > 1e5,
  # 0.7 (a + 1) < w < 3 a and w is used as is. Elsewhere, a <= 1e5, so the
  # precomputed lgamma(a) is finite.
  is_large_a = a > 1e5
  log_b = log_q + jnp.where(is_large_a, 0.0, lgamma_a)  # log(q Gamma(a))

  # a < 1.
  a_lo = jnp.where(is_small_a, a, 0.5)
  # Eqs. 23-25 and the approximation for a < 0.3 are only used for b <= 0.6.
  log_b_lo = jnp.minimum(log_b, math.log(0.6))
  v = -log_b_lo - (1.0 - a_lo) * lax.log(-log_b_lo)
  v_sq = v * v
  x_small_a = jnp.where(
      log_b_lo >= math.log(0.15),
      _gammaincinv_eq23(log_b_lo, v, a_lo),
      jnp.where(
          log_b_lo > math.log(0.01),
          -log_b_lo - (1.0 - a_lo) * lax.log(v) - lax.log(
              (v_sq + 2.0 * (3.0 - a_lo) * v + (2.0 - a_lo) * (3.0 - a_lo))
              / (v_sq + (5.0 - a_lo) * v + 2.0)),  # Eq. 24
          _gammaincinv_eq25(a_lo, -log_b_lo)))
  t = lax.exp(-np.euler_gamma - lax.exp(log_b_lo))
  x_small_a = jnp.where(
      (a_lo < 0.3) & (log_b >= math.log(0.35)), t * lax.exp(t * lax.exp(t)),
      x_small_a)
  # Eq. 21: (p * Gamma(a + 1)) ** (1 / a), Taylor expanded for small q. For
  # small a, this divides log(p * Gamma(a + 1)) by a, so avoid the rounding of
  # 1 - q and of 1 + a.
  u = jnp.where(
      (log_b + log_q > math.log(1e-8)) & (q > 1e-5),
      lax.exp((log_p + jnp.where(is_small_a, lgamma1p_a, 0.0)) / a_lo),
      lax.exp(-q / a_lo - np.euler_gamma))
  x_small_a = jnp.where(
      (log_b > math.log(0.6)) | ((log_b >= math.log(0.45)) & (a_lo >= 0.3)),
      u / (1.0 - u / (a_lo + 1.0)), x_small_a)

  # a >= 1. Eq. 31: Cornish-Fisher expansion around the normal quantile.
  # w = a + s sqrt(a) + d0 + d1 / sqrt(a) + d2 / a + d3 / a^(3/2), a polynomial
  # in 1 / sqrt(a) whose coefficients d_k are polynomials in s.
  poly = lax.polynomial
  a_hi = jnp.where(is_small_a, 1.0, a)
  sqrt_a = lax.sqrt(a_hi)
  s = _gammaincinv_eq32(p, q)
  w = a_hi + sqrt_a * poly(1.0 / sqrt_a, [
      s,
      poly(s, [-1 / 3, 0.0, 1 / 3]),
      poly(s, [0.0, -7 / 36, 0.0, 1 / 36]),
      poly(s, [16 / 810, 0.0, -7 / 810, 0.0, -3 / 810]),
      poly(s, [0.0, -433 / 38880, 0.0, 256 / 38880, 0.0, 9 / 38880]),
  ])
  a_hi = jnp.minimum(a_hi, 1e5)
  log_pg = log_p + jnp.where(is_small_a | is_large_a, 0.0, lgamma1p_a)

  # a >= 1 and p > 0.5.
  use_w = (is_large_a | (w < 3.0 * a_hi)
           | ((a_hi >= 500.0) & (lax.abs(1.0 - w / a_hi) < 1e-6)))
  d = jnp.maximum(2.0, a_hi * (a_hi - 1.0))
  use_eq25 = (~is_small_a & (p > 0.5) & ~use_w
              & (log_b <= -d * math.log(10.0)))
  use_eq23 = ~is_small_a & (p > 0.5) & ~use_w & ~use_eq25
  x_eq25 = _gammaincinv_eq25(jnp.where(use_eq25, a_hi, 1.0),
                             jnp.where(use_eq25, -log_b, 1.0))
  a_23 = jnp.where(use_eq23, a_hi, 1.0)
  log_b_23 = jnp.where(use_eq23, log_b, -1.0)
  x_eq23 = _gammaincinv_eq23(
      log_b_23,
      _gammaincinv_eq23(log_b_23, jnp.where(use_eq23, w, 1.0), a_23), a_23)
  x_large_p = jnp.where(use_w, w, jnp.where(use_eq25, x_eq25, x_eq23))

  # a >= 1 and p <= 0.5. Eq. 35.
  use_eq35 = (~is_small_a & ~is_large_a & (p <= 0.5)
              & (w <= 0.15 * (a_hi + 1.0)))
  a_35 = jnp.where(use_eq35, a_hi, 1.0)
  log_pg_35 = jnp.where(use_eq35, log_pg, 0.0)
  z = lax.exp((log_pg_35 + jnp.where(use_eq35, w, 0.0)) / a_35)
  for _ in range(2):
    z = lax.exp((log_pg_35 + z - lax.log1p(
        z / (a_35 + 1.0) * (1.0 + z / (a_35 + 2.0)))) / a_35)
  z = lax.exp((log_pg_35 + z - lax.log1p(
      z / (a_35 + 1.0) * (1.0 + z / (a_35 + 2.0) * (1.0 + z / (a_35 + 3.0)))))
      / a_35)
  z = jnp.where(use_eq35, z, w)
  use_series = (~is_small_a & ~is_large_a & (p <= 0.5)
                & (z > 0.01 * (a_hi + 1.0)) & (z <= 0.7 * (a_hi + 1.0)))
  a_s = jnp.where(use_series, a_hi, 2.0)
  log_pg_s = jnp.where(use_series, log_pg, 0.0)
  z_s = jnp.where(use_series, z, 0.0)
  ls = lax.log(_gammaincinv_eq34(a_s, z_s, use_series))
  z_mid = lax.exp((log_pg_s + z_s - ls) / a_s)
  x_small_p = jnp.where(
      use_series,
      z_mid * (1.0 - (a_s * lax.log(z_mid) - z_mid - log_pg_s + ls)
               / (a_s - z_mid)),
      z)

  x = jnp.where(is_small_a, x_small_a,
                jnp.where(p <= 0.5, x_small_p, x_large_p))
  return jnp.where(a == 1.0, -log_q, x)


@partial(custom_derivatives.custom_jvp, nondiff_argnums=(2,))
def _gammaincinv(a: Array, y: Array, complement: bool) -> Array:
  return _gammaincinv_impl(a, y, complement)


@jit(static_argnums=(2,))
def _gammaincinv_impl(a: Array, y: Array, complement: bool) -> Array:
  if complement:
    q = y
    p = 1.0 - q
  else:
    p = y
    q = 1.0 - p
  is_lower_edge = (q == 1.0) if complement else (p == 0.0)
  is_upper_edge = (q == 0.0) if complement else (p == 1.0)
  is_nan = jnp.isnan(a) | jnp.isnan(y) | (a < 0.0) | (y < 0.0) | (y > 1.0)
  is_edge = ~is_nan & (is_lower_edge | is_upper_edge)
  is_nan = is_nan | (~is_edge & ((a == 0.0) | jnp.isinf(a)))
  safe = ~(is_nan | is_edge)
  a = jnp.where(safe, a, 1.0)
  p = jnp.where(safe, p, 0.5)
  q = jnp.where(safe, q, 0.5)

  a_clamped = jnp.minimum(a, 1e6)
  lgamma_a = lax.lgamma(a_clamped)
  lgamma1p_a = _lgamma1p(a_clamped)

  x0 = _gammaincinv_initial_guess(a, p, q, complement, lgamma_a, lgamma1p_a)
  x0 = jnp.where(x0 > 0.0, x0, 0.0)  # The guess may underflow for tiny p.

  # Refine with Halley's method on f(x) = gammainc(a, x) - p. The residual uses
  # gammainc when p <= 0.5 and gammaincc otherwise, so that the target
  # probability it is compared against is exact.
  #
  # For large a the initial guess, an asymptotic expansion in 1 / a, is kept
  # as is. In float32, gammainc loses accuracy for large a (the terms of
  # a * log(x) - x - lgamma(a) cancel), and for a >= 200 the guess is more
  # accurate than its refinement. In float64, the series in gammainc needs
  # O(sqrt(a)) terms near x = a (and never terminates once a + 1 == a), and
  # the relative error of the guess is at most about 1e-6 for a >= 1e6.
  refine = a < (200.0 if dtypes.finfo(a.dtype).bits <= 32 else 1e6)
  use_lower = p <= 0.5
  # The elements that are not refined use a = x = 1 in the refinement.
  a_r = jnp.where(refine, a, 1.0)
  lgamma_a_r = jnp.where(refine, lgamma_a, 0.0)
  lgamma1p_a_r = jnp.where(refine, lgamma1p_a, 0.0)

  def halley_step(_, x):
    is_positive = x > 0.0
    x_pos = jnp.where(is_positive, x, 1.0)
    x_pdf = lax.exp(xlogy(a_r, x_pos) - x_pos - lgamma_a_r)  # x d/dx gammainc
    # Evaluating igamma and igammac at x = 0 for the elements that use another
    # function (or are not refined) skips their iterations there.
    use_series = ~use_lower & (x < 1.1)
    upper = jnp.where(
        use_series,
        _gammaincc_small_x(
            a_r, jnp.where(use_series, x_pos, 1.0), lgamma1p_a_r
        ),
        lax.igammac(a_r, jnp.where(refine & ~use_lower & ~use_series, x, 0.0)))
    residual = jnp.where(
        use_lower,
        lax.igamma(a_r, jnp.where(refine & use_lower, x, 0.0)) - p,
        q - upper)
    # residual / x_pdf is about the relative error of x, whereas residual * x
    # can underflow.
    f_over_df = residual / jnp.where(x_pdf > 0.0, x_pdf, 1.0) * x
    d2f_over_df = (a_r - 1.0) / x_pos - 1.0
    # Fall back to a Newton step when the Halley correction is unusable. Mask
    # the factors rather than the product: one can be 0 where the other is
    # infinite (e.g. on GPU, where subnormals are flushed to zero), and
    # 0 * inf would create a NaN even where it is not selected.
    use_halley = jnp.isfinite(f_over_df) & jnp.isfinite(d2f_over_df)
    denom = (1.0 - 0.5 * jnp.where(use_halley, f_over_df, 0.0)
             * jnp.where(use_halley, d2f_over_df, 0.0))
    use_halley &= denom > 0.0
    step = f_over_df / jnp.where(use_halley, denom, 1.0)
    x_new = x - step
    x_new = jnp.where(x_new > 0.0, x_new, 0.5 * x)  # Never step past zero.
    return jnp.where(is_positive & (x_pdf > 0.0) & jnp.isfinite(x_new),
                     x_new, x)

  # Two steps from the initial guess already reach the accuracy of gammainc
  # itself in float32 and float64 for a in [1e-3, 1e4]; the third is a margin.
  x = lax.fori_loop(0, 3, halley_step, jnp.where(refine, x0, 1.0))
  x = jnp.where(refine, x, x0)

  x = jnp.where(is_lower_edge, 0.0, x)
  x = jnp.where(is_upper_edge, np.inf, x)
  # Like jnp.where(is_nan, np.nan, x), but without a NaN constant, so that
  # with jit disabled, debug_nans only raises for inputs with a NaN result.
  inf_if_nan = jnp.where(is_nan, np.inf, 0.0)
  return jnp.where(is_nan, inf_if_nan - inf_if_nan, x)


@partial(_gammaincinv.defjvp, symbolic_zeros=True)
def _gammaincinv_jvp(complement, primals, tangents):
  (a, y), (a_dot, y_dot) = primals, tangents
  x = _gammaincinv(a, y, complement)
  x_dot = jnp.zeros_like(x)
  if type(y_dot) is not custom_derivatives.SymbolicZero:
    dx_dy = _gammaincinv_grad_y(a, y, x, complement)
    x_dot = x_dot + (-dx_dy if complement else dx_dy) * y_dot
  if type(a_dot) is not custom_derivatives.SymbolicZero:
    x_dot = x_dot + _gammaincinv_grad_a(a, y, x, complement) * a_dot
  return x, x_dot


# Implicit differentiation of gammainc(a, x) = y (or gammaincc(a, x) = y):
#   dx/dy = 1 / d/dx gammainc(a, x) = Gamma(a) x^(1 - a) e^x
#           (negated for gammainccinv),
#   dx/da = -(d/da gammainc(a, x)) / (d/dx gammainc(a, x)).
#
# For large a (a >= 1e4 in float32, a >= 1e6 in float64), these are instead
# the derivatives of the Wilson-Hilferty approximation x = a c^3 with
# c = 1 - 1 / (9 a) + s / (3 sqrt(a)), where s is the standard normal quantile
# of p:
#   dx/dp = sqrt(2 pi a) c^2 exp(s^2 / 2),
#   dx/da = c^2 (c + 1 / (3 a) - s / (2 sqrt(a))).
# Their relative error is at most about 40 / a in the far tails (3e-2 / a at
# the median). There, the terms of log(dx/dy) above cancel, x is not refined
# (or, for huge a, does not resolve the distribution), and random_gamma_grad
# needs O(sqrt(a)) iterations.

def _gammaincinv_grad_masks(a: Array, x: Array) -> tuple[Array, Array]:
  # x is constant (0 or inf) at the endpoints y in {0, 1}.
  is_interior = (x > 0.0) & (x < np.inf)
  is_large_a = a >= (1e4 if dtypes.finfo(a.dtype).bits <= 32 else 1e6)
  return is_interior & ~is_large_a, is_interior & is_large_a


def _gammaincinv_wilson_hilferty(a: Array, y: Array, complement: bool,
                                 enabled: Array) -> tuple[Array, Array]:
  # Wilson-Hilferty is only accurate for large a: the relative error of these
  # derivatives is about 1e-4 at a = 1e4 and 1e-6 at a = 1e6, but 1e-2 at
  # a = 10 and off by orders of magnitude in the tails for a <= 1. So it is
  # only used where `enabled` (a >= 1e4 in float32, a >= 1e6 in float64, with
  # 0 < x < inf). jnp.where evaluates both branches, so elsewhere a and y are
  # replaced by placeholders: at y = 0 or 1 (s = -inf or inf) or a = 0
  # (1 / a = inf) the expressions below would produce inf and NaN, which trip
  # debug_nans even though they are not selected.
  a = jnp.where(enabled, a, 1.0)
  y = jnp.where(enabled, y, 0.5)
  s = -ndtri(y) if complement else ndtri(y)
  sqrt_a = lax.sqrt(a)
  c = 1.0 - (1.0 / 9.0) / a + s / (3.0 * sqrt_a)
  dx_dp = math.sqrt(2.0 * math.pi) * sqrt_a * c * c * lax.exp(0.5 * s * s)
  dx_da = c * c * (c + (1.0 / 3.0) / a - s / (2.0 * sqrt_a))
  return dx_dp, dx_da


@jit(static_argnums=(3,))
def _gammaincinv_grad_y(a: Array, y: Array, x: Array,
                        complement: bool) -> Array:
  use_exact, use_wh = _gammaincinv_grad_masks(a, x)
  a_exact = jnp.where(use_exact, a, 1.0)
  x_exact = jnp.where(use_exact, x, 1.0)
  dx_dy = lax.exp(x_exact - xlogy(a_exact - 1.0, x_exact)
                  + lax.lgamma(a_exact))
  dx_dy_wh, _ = _gammaincinv_wilson_hilferty(a, y, complement, use_wh)
  dx_dy = jnp.where(use_wh, dx_dy_wh, dx_dy)
  # At x = 0, dx/dy is inf for a > 1, 1 for a = 1 and 0 for a < 1.
  dx_dy = jnp.where(x == 0.0,
                    jnp.where(a > 1.0, np.inf, jnp.where(a == 1.0, 1.0, 0.0)),
                    dx_dy)
  dx_dy = jnp.where(isposinf(x), np.inf, dx_dy)
  return jnp.where(jnp.isnan(x), x, dx_dy)


@jit(static_argnums=(3,))
def _gammaincinv_grad_a(a: Array, y: Array, x: Array,
                        complement: bool) -> Array:
  # dx/da is the reparameterization gradient of gamma samples, which
  # random_gamma_grad (used by jax.random.gamma) evaluates directly from the
  # igamma series and continued fraction instead of as a quotient of
  # igamma_grad_a and the density, both of which are tiny in the tails.
  use_exact, use_wh = _gammaincinv_grad_masks(a, x)
  dx_da = random_gamma_grad(jnp.where(use_exact, a, 1.0),
                            jnp.where(use_exact, x, 1.0))
  _, dx_da_wh = _gammaincinv_wilson_hilferty(a, y, complement, use_wh)
  dx_da = jnp.where(use_exact, dx_da, jnp.where(use_wh, dx_da_wh, 0.0))
  return jnp.where(jnp.isnan(x), x, dx_da)


def erf(x: ArrayLike) -> Array:
  r"""The error function

  JAX implementation of :obj:`scipy.special.erf`.

  .. math::

     \mathrm{erf}(x) = \frac{2}{\sqrt\pi} \int_{0}^x e^{-t^2} \mathrm{d}t

  Args:
    x: arraylike, real-valued.

  Returns:
    array containing values of the error function.

  Notes:
     The JAX version only supports real-valued inputs.

  Numerical Precision:
    For accuracy bounds, see :ref:`numerical-accuracy`.

  See also:
    - :func:`jax.scipy.special.erfc`
    - :func:`jax.scipy.special.erfcx`
    - :func:`jax.scipy.special.erfinv`
  """
  x, = promote_args_inexact("erf", x)
  return lax.erf(x)


def erfc(x: ArrayLike) -> Array:
  r"""The complement of the error function

  JAX implementation of :obj:`scipy.special.erfc`.

  .. math::

     \mathrm{erfc}(x) = \frac{2}{\sqrt\pi} \int_{x}^\infty e^{-t^2} \mathrm{d}t

  This is the complement of the error function :func:`~jax.scipy.special.erf`,
  ``erfc(x) = 1 - erf(x)``.

  Args:
    x: arraylike, real-valued.

  Returns:
    array containing values of the complement of the error function.

  Notes:
     The JAX version only supports real-valued inputs.

  Numerical Precision:
    For accuracy bounds, see :ref:`numerical-accuracy`.

  See also:
    - :func:`jax.scipy.special.erf`
    - :func:`jax.scipy.special.erfcx`
    - :func:`jax.scipy.special.erfinv`
  """
  x, = promote_args_inexact("erfc", x)
  return lax.erfc(x)


def erfinv(x: ArrayLike) -> Array:
  """The inverse of the error function

  JAX implementation of :obj:`scipy.special.erfinv`.

  Returns the inverse of :func:`~jax.scipy.special.erf`.

  Args:
    x: arraylike, real-valued.

  Returns:
    array containing values of the inverse error function.

  Notes:
     The JAX version only supports real-valued inputs.

  See also:
    - :func:`jax.scipy.special.erf`
    - :func:`jax.scipy.special.erfc`
    - :func:`jax.scipy.special.erfcinv`
  """
  x, = promote_args_inexact("erfinv", x)
  return lax.erf_inv(x)


def erfcinv(y: ArrayLike) -> Array:
  r"""The inverse of the complementary error function.

  JAX implementation of :obj:`scipy.special.erfcinv`.

  Returns the inverse of :func:`~jax.scipy.special.erfc` on ``(0, 2)``.

  Args:
    y: arraylike, real-valued.

  Returns:
    array containing values of the inverse complementary error function.

  Notes:
    The JAX version only supports real-valued inputs.

  Numerical Precision:
    For accuracy bounds, see :ref:`numerical-accuracy`.

  Examples:
    >>> y = jnp.array([0.0, 0.5, 1.0, 1.5, 2.0])
    >>> jax.scipy.special.erfcinv(y)
    Array([        inf,  0.47693628,  0.        , -0.47693628,        -inf], dtype=float32)

  See also:
    - :func:`jax.scipy.special.erfc`
    - :func:`jax.scipy.special.erf`
    - :func:`jax.scipy.special.erfinv`
  """
  y, = promote_args_inexact("erfcinv", y)
  if dtypes.issubdtype(y.dtype, np.complexfloating):
    raise ValueError("erfcinv does not support complex-valued inputs.")
  if dtypes.finfo(y.dtype).bits < 32:
    return _erfcinv(y.astype(np.float32)).astype(y.dtype)
  return _erfcinv(y)


@custom_derivatives.custom_jvp
def _erfcinv(y: Array) -> Array:
  return _erfcinv_impl(y)


@jit
def _erfcinv_impl(y: Array) -> Array:
  out_of_bounds = (y < 0.0) | (y > 2.0) | jnp.isnan(y)
  is_edge = (y == 0.0) | (y == 2.0)
  y_safe = jnp.where(out_of_bounds | is_edge, 1.0, y)
  q_safe = jnp.where(y_safe > 1.0, 2.0 - y_safe, y_safe)
  x_safe = 1.0 - y_safe
  z = erf_inv_core(x_safe, q_safe, has_far_tail=True)
  return jnp.where(
      out_of_bounds,
      jnp.nan,
      jnp.where(y == 0.0, jnp.inf, jnp.where(y == 2.0, -jnp.inf, z)),
  )


@_erfcinv.defjvp
def _erfcinv_jvp(primals, tangents):
  (y,), (y_dot,) = primals, tangents
  z = _erfcinv(y)
  return z, y_dot * _erfcinv_grad(y, z)


@custom_derivatives.custom_jvp
def _erfcinv_grad(y: Array, z: Array) -> Array:
  # Evaluates `erfcinv'(y) = -sqrt(pi) / 2 * exp(z^2)` where `z = erfcinv(y)`:
  # - For `|z| <= 1`, `z^2 <= 1`, so `-sqrt(pi) / 2 * exp(z^2)` has condition
  #   number `<= 2` with respect to `z` and no `O(z^2)` rounding amplification.
  # - For `|z| > 1`, computing `exp(z^2)` from `z` alone would amplify any 1 ULP
  #   error in `z` by `~2 * z^2` ULPs (up to ~200 ULP in `float32` and ~1500 ULP
  #   in `float64`). Using `min(y, 2 - y) = erfc(|z|) = exp(-z^2) * erfcx(|z|)`
  #   gives the exact identity
  #     `erfcinv'(y) = -sqrt(pi) / 2 * erfcx(|z|) / min(y, 2 - y)`,
  #   where `min(y, 2 - y)` is exact by Sterbenz's lemma and `erfcx(|z|)` has
  #   condition number `< 1` with respect to `z`.
  q = jnp.where(y > 1.0, 2.0 - y, y)
  u = lax.abs(z)
  is_tail = u > 1.0

  z_central = jnp.where(is_tail, 0.0, z)
  central = -0.5 * math.sqrt(math.pi) * lax.exp(
      lax.square(z_central), accuracy=AccuracyMode.HIGHEST
  )

  is_finite_tail = is_tail & (q > 0.0)
  u_tail = jnp.where(is_finite_tail, u, 1.0)
  q_safe = jnp.where(is_finite_tail, q, 1.0)
  with config.debug_infs(False):
    tail_num = -0.5 * math.sqrt(math.pi) * erfcx_large(u_tail)
    tail = jnp.where(q == 0.0, -np.inf, tail_num / q_safe)

  return jnp.where(is_tail, tail, central)


@_erfcinv_grad.defjvp
def _erfcinv_grad_jvp(primals, tangents):
  # `z` is the cached primal `_erfcinv(y)`, not an independent input, so the
  # total derivative with respect to `y` only depends on `y_dot`:
  #   d/dy (-sqrt(pi) / 2 * exp(z^2)) = 2 * z * (erfcinv'(y))^2.
  (y, z), (y_dot, _) = primals, tangents
  g = _erfcinv_grad(y, z)
  return g, y_dot * ((2.0 * z * g) * g)


# Weideman (1994) N=32 rational approximation constants for the Faddeeva function.
# Descending-degree polynomial coefficients for jnp.polyval: polyval(c, Z) = sum_n c[n]*Z^(N-n).
# Algorithm: w(z) = 2*polyval(c, Z)/(L-iz)^2 + 1/(sqrt(pi)*(L-iz))
# where Z = (L+iz)/(L-iz), valid for Im(z) >= 0.
_WOFZ_L = 4.7568284600108841
_WOFZ_C = np.array([
    -1.3034426067909105e-12, 3.7411838373738471e-12, 8.030427700497756e-12, -2.1543593557490879e-11,
    -5.5442449963237932e-11, 1.165824698850374e-10, 4.1537441121999766e-10, -5.2310202114920615e-10,
    -3.2080151339721323e-09, 8.1248864216535907e-10, 2.3797556530014025e-08, 2.2930438438915445e-08,
    -1.4813078929137642e-07, -4.1840763750512053e-07, 4.2558331397138446e-07, 4.4015317312832251e-06,
    6.8210319443575151e-06, -2.1409619201999998e-05, -0.00013075449254579421, -0.00024532980270038237,
    0.00039259136070109705, 0.0045195411053493093, 0.019006155784845501, 0.057304403529837282,
    0.14060716226893755, 0.29544451071508743, 0.54601397206393376, 0.9019254893648001,
    1.3455441692345449, 1.8256696296324815, 2.2635372999002676, 2.5722534081245696,
])


def _wofz_upper(z: Array) -> Array:
  re = lax.real(z)
  L = lax.complex(_lax_const(re, _WOFZ_L), _lax_const(re, 0.))
  iz = lax.complex(lax.neg(lax.imag(z)), re)
  denom = L - iz
  Z = (L + iz) / denom
  p = jnp.polyval(jnp.asarray(_WOFZ_C, dtype=Z.dtype), Z)
  one_over_sqrtpi = lax.complex(_lax_const(re, 1. / np.sqrt(np.pi)), _lax_const(re, 0.))
  return 2 * p / (denom * denom) + one_over_sqrtpi / denom


@custom_derivatives.custom_jvp
def _wofz(z: Array) -> Array:
  sign = lax.ge(lax.imag(z), _lax_const(lax.real(z), 0.))
  z_upper = lax.select(sign, z, lax.neg(z))
  w_upper = _wofz_upper(z_upper)
  correction = 2 * lax.exp(lax.neg(z * z)) - w_upper
  return lax.select(sign, w_upper, correction)

_wofz.defjvps(
    lambda g, ans, z: g * (
        lax.neg(2 * z * ans) + lax.complex(
            _lax_const(lax.real(z), 0.),
            _lax_const(lax.real(z), 2. / np.sqrt(np.pi)),
        )
    )
)


def erfcx(x: ArrayLike) -> Array:
  r"""Scaled complementary error function.

  JAX implementation of :obj:`scipy.special.erfcx`.

  .. math::

     \mathrm{erfcx}(x) = e^{x^2} \mathrm{erfc}(x)

  This is numerically stable for large positive ``x``, unlike the naive
  formula which overflows.

  Args:
    x: arraylike, real or complex.

  Returns:
    array containing values of the scaled complementary error function.

  Numerical Precision:
    For accuracy bounds, see :ref:`numerical-accuracy`.

  See also:
    - :func:`jax.scipy.special.erfc`
    - :func:`jax.scipy.special.erf`
    - :func:`jax.scipy.special.wofz`
  """
  x, = promote_args_inexact("erfcx", x)
  if dtypes.issubdtype(x.dtype, np.complexfloating):
    iz = lax.complex(lax.neg(lax.imag(x)), lax.real(x))
    return _wofz(iz)
  if dtypes.finfo(x.dtype).bits < 32:
    return _erfcx(x.astype(np.float32)).astype(x.dtype)
  return _erfcx(x)


@custom_derivatives.custom_jvp
def _erfcx(x: Array) -> Array:
  return _erfcx_impl(x)


@_erfcx.defjvp
def _erfcx_jvp(primals, tangents):
  (x,), (x_dot,) = primals, tangents
  ans = _erfcx(x)
  return ans, x_dot * _erfcx_grad(x, ans)


# `_erfcx` has a custom JVP because letting AD differentiate `_erfcx_impl`
# means differentiating its polynomial approximations. A polynomial can match a
# function to within an ULP and still have a noticeably wrong slope. Also,
# wherever `_erfcx_impl` switches from one polynomial to the next, the two
# pieces agree in value but not exactly in slope, so the derivative would jump.
#
# The obvious JVP rule is the identity
#   erfcx'(x) = 2 * x * erfcx(x) - 2 / sqrt(pi)
# (`_wofz` uses the complex version of this rule). For `x < 0` both terms are
# negative, so this is accurate. For `x > 0`, though, `2 * x * erfcx(x)` gets
# closer to `2 / sqrt(pi)` as `x` grows, so the subtraction cancels more and
# more bits. `_erfcx_grad_impl` therefore uses the identity only for `x < 0`,
# and for `x >= 0` it evaluates polynomials fit directly to `erfcx'(x)`.
@custom_derivatives.custom_jvp
def _erfcx_grad(x: Array, ans: Array) -> Array:
  return _erfcx_grad_impl(x, ans)


# `_erfcx_grad` needs its own custom JVP for the same reason `_erfcx` does: for
# `x >= 0`, `_erfcx_grad_impl` is made of polynomials, and AD would compute
# `erfcx''` as the slope of those polynomials. Worse, exactly at `x = 0` and
# `x = 1`, the `clamp` and `max` calls that pick the polynomial piece drop part
# of the gradient, so plain AD there is not just slightly off but completely
# wrong.
#
# Differentiating the identity above gives
#   erfcx''(x) = 2 * erfcx(x) + 2 * x * erfcx'(x).
# The constant is gone, and for `x <= 2.25` the cancellation between the two
# terms is mild, so we use this formula there. For larger `x` the two terms
# cancel badly, so instead we let AD differentiate `erfcx_grad_large`. That
# brings back the slope-of-a-polynomial error described above, but for
# `x > 2.25` that error is smaller than the cancellation error of the formula
# (`test_erfcx_grad2_method_choice` in `tests/numerics/erf_test.py` checks
# this).
#
# A third level of custom JVP is not needed. For `x <= 2.25` the rule is built
# from `_erfcx` and `_erfcx_grad` using `+` and `*`, so differentiating it again
# just calls their custom JVPs again. For `x > 2.25` we already use plain AD
# through `erfcx_grad_large`, which works at any order.
@_erfcx_grad.defjvp
def _erfcx_grad_jvp(primals, tangents):
  # `ans` is the cached primal `_erfcx(x)`, not an independent input, so the
  # total derivative with respect to `x` only depends on `x_dot`.
  (x, ans), (x_dot, _) = primals, tangents
  grad_ans = _erfcx_grad(x, ans)
  threshold = lax.full_like(x, 2.25)
  is_large = x > threshold
  zeros = lax.full_like(x, 0.0)
  x_small = lax.select(is_large, zeros, x)
  ans_small = lax.select(is_large, zeros, ans)
  grad_small = lax.select(is_large, zeros, grad_ans)
  small_dot = x_dot * (2.0 * ans_small + 2.0 * x_small * grad_small)
  _, large_dot = jvp(
      erfcx_grad_large, (lax.select(is_large, x, threshold),), (x_dot,)
  )
  return grad_ans, lax.select(is_large, large_dot, small_dot)


# Rational approximation coefficients for dawsn (Cody, Paciorek, Thacher 1970).
# Region 1: [0, 3.25)  —  y = ax * P(ax^2) / Q(ax^2)
_DAWSN_AN = np.array([
    1.13681498971755972054e-11,
    8.49262267667473811108e-10,
    1.94434204175553054283e-8,
    9.53151741254484363489e-7,
    3.07828309874913200438e-6,
    3.52513368520288738649e-4,
    -8.50149846724410912031e-4,
    4.22618223005546594270e-2,
    -9.17480371773452345351e-2,
    9.99999999999999994612e-1,
])
_DAWSN_AD = np.array([
    2.40372073066762605484e-11,
    1.48864681368493396752e-9,
    5.21265281010541664570e-8,
    1.27258478273186970203e-6,
    2.32490249820789513991e-5,
    3.25524741826057911661e-4,
    3.48805814657162590916e-3,
    2.79448531198828973716e-2,
    1.58874241960120565368e-1,
    5.74918629489320327824e-1,
    1.00000000000000000539e0,
])
# Region 2: [3.25, 6.25)  —  y = 0.5/ax * (1 + (1/ax^2)*P(1/ax^2)/Q(1/ax^2))
_DAWSN_BN = np.array([
    5.08955156417900903354e-1,
    -2.44754418142697847934e-1,
    9.41512335303534411857e-2,
    -2.18711255142039025206e-2,
    3.66207612329569181322e-3,
    -4.23209114460388756528e-4,
    3.59641304793896631888e-5,
    -2.14640351719968974225e-6,
    9.10010780076391431042e-8,
    -2.40274520828250956942e-9,
    3.59233385440928410398e-11,
])
_DAWSN_BD = np.array([
    1.00000000000000000000e0,
    -6.31839869873368190192e-1,
    2.36706788228248691528e-1,
    -5.31806367003223277662e-2,
    8.48041718586295374409e-3,
    -9.47996768486665330168e-4,
    7.81025592944552338085e-5,
    -4.55875153252442634831e-6,
    1.89100358111421846170e-7,
    -4.91324691331920606875e-9,
    7.18466403235734541950e-11,
])
# Region 3: [6.25, inf)  —  y = 0.5/ax * (1 + (1/ax^2)*P(1/ax^2)/Q(1/ax^2))
_DAWSN_CN = np.array([
    -5.90592860534773254987e-1,
    6.29235242724368800674e-1,
    -1.72858975380388136411e-1,
    1.64837047825189632310e-2,
    -4.86827613020462700845e-4,
])
_DAWSN_CD = np.array([
    1.00000000000000000000e0,
    -2.69820057197544900361e0,
    1.73270799045947845857e0,
    -3.93708582281939493482e-1,
    3.44278924041233391079e-2,
    -9.73655226040941223894e-4,
])


def dawsn(x: ArrayLike) -> Array:
  r"""Dawson's integral.

  JAX implementation of :obj:`scipy.special.dawsn`.

  .. math::

     \mathrm{dawsn}(x) = e^{-x^2} \int_0^x e^{t^2} \, dt

  Args:
    x: arraylike, real-valued.

  Returns:
    array containing values of Dawson's integral.

  See also:
    - :func:`jax.scipy.special.erfcx`
  """
  x, = promote_args_inexact("dawsn", x)
  if dtypes.issubdtype(x.dtype, np.complexfloating):
    raise ValueError("dawsn does not support complex-valued inputs.")
  return _dawsn(x)


@custom_derivatives.custom_jvp
def _dawsn(x: Array) -> Array:
  if x.dtype in [np.float32, np.float64]:
    return _dawsn_impl(x)
  else:  # float16, bfloat16 — upcast to float32
    return _dawsn_impl(x.astype(np.float32)).astype(x.dtype)

_dawsn.defjvps(
    lambda g, ans, x: g * (_lax_const(x, 1.) - _lax_const(x, 2.) * x * ans))


def _dawsn_impl(x: Array) -> Array:
  # Rational approximations from Cody, Paciorek, Thacher (1970).
  # All approximations work on |x|; odd symmetry restores the sign.
  sign = jnp.sign(x)
  # sign(0) == 0, but dawsn(0) == 0 so the product is correct.
  ax = lax.abs(x)

  AN = _lax_const(x, _DAWSN_AN)
  AD = _lax_const(x, _DAWSN_AD)
  BN = _lax_const(x, _DAWSN_BN)
  BD = _lax_const(x, _DAWSN_BD)
  CN = _lax_const(x, _DAWSN_CN)
  CD = _lax_const(x, _DAWSN_CD)

  ax2 = lax.square(ax)
  t = _lax_const(x, 1.) / ax2

  # Compute each region using safe dummy inputs to avoid NaN in unused branches.
  # (Without safe inputs, polyval at extreme ax values overflows to inf, and
  # inf/inf = NaN which lax.select does not suppress on all backends.)
  # Region 1
  safe_ax_r1 = lax.select(ax < _lax_const(x, 3.25), ax, lax.full_like(ax, 1.))
  safe_ax2_r1 = lax.square(safe_ax_r1)
  val_r1 = safe_ax_r1 * jnp.polyval(AN, safe_ax2_r1) / jnp.polyval(AD, safe_ax2_r1)

  # Region 2
  safe_t_r2 = lax.select(
      (ax >= _lax_const(x, 3.25)) & (ax < _lax_const(x, 6.25)),
      t, lax.full_like(t, 1.))
  safe_ax_r2 = lax.select(
      (ax >= _lax_const(x, 3.25)) & (ax < _lax_const(x, 6.25)),
      ax, lax.full_like(ax, 1.))
  val_r2 = (_lax_const(x, 0.5) / safe_ax_r2) * (
      _lax_const(x, 1.)
      + safe_t_r2 * jnp.polyval(BN, safe_t_r2) / jnp.polyval(BD, safe_t_r2))

  # Region 3
  safe_t_r3 = lax.select(ax >= _lax_const(x, 6.25), t, lax.full_like(t, 1.))
  safe_ax_r3 = lax.select(ax >= _lax_const(x, 6.25), ax, lax.full_like(ax, 1.))
  val_r3 = (_lax_const(x, 0.5) / safe_ax_r3) * (
      _lax_const(x, 1.)
      + safe_t_r3 * jnp.polyval(CN, safe_t_r3) / jnp.polyval(CD, safe_t_r3))

  result = lax.select(ax < _lax_const(x, 3.25), val_r1,
                      lax.select(ax < _lax_const(x, 6.25), val_r2, val_r3))
  return sign * result


@jit
def logit(x: ArrayLike) -> Array:
  r"""The logit function

  JAX implementation of :obj:`scipy.special.logit`.

  .. math::

     \mathrm{logit}(x) = \log\frac{x}{1 - x}

  Args:
    x: arraylike, real-valued.

  Returns:
    array containing values of the logit function.
  """
  x, = promote_args_inexact("logit", x)
  return _logit(x)


@custom_derivatives.custom_jvp
def _logit(x: Array) -> Array:
  # Computing log(x / (1 - x)) directly loses precision in two places:
  # - Near x = 0.5, x / (1 - x) is close to 1, so rounding the quotient to
  #   floating-point before calling log throws away low bits (and just below
  #   0.5, 1 - x rounds to 0.5, cutting the result in half).
  # - Near x = 1, 1 - x rounds away low bits before the division.
  #
  # Use symmetry around 0.5 (logit(1 - x) = -logit(x)) to fold x onto
  # p = min(x, 1 - x) in [0, 0.5], compute logit(p) <= 0, and flip the sign at
  # the end when x >= 0.5.
  lt_half = x < 0.5
  p = jnp.where(lt_half, x, 1 - x)
  d = jnp.where(lt_half, 0.5 - x, x - 0.5)

  # Split into two regions that share a single log1p call:
  # - Near 0.5 (0.25 <= x <= 0.75, so d <= 0.25): both d = |x - 0.5| and
  #   p = min(x, 1 - x) subtract numbers within a factor of 2 of each other,
  #   so both are exact without rounding error, and 1 - p = 0.5 + d = p + 2 * d.
  #   Thus:
  #     logit(p) = -log((1 - p) / p) = -log1p(2 * d / p).
  # - Away from 0.5 (p < 0.25): write logit(p) = log(p) - log1p(-p).
  #   Here |log(p)| > 1.38 while |log1p(-p)| < 0.29, so the two terms do not
  #   cancel (and p <= 0 naturally gives -inf at 0 and NaN for < 0).
  near_half = d <= 0.25
  l1p = jnp.log1p(jnp.where(near_half, 2 * d / p, -p))
  res = jnp.where(near_half, -l1p, jnp.log(p) - l1p)
  return jnp.where(lt_half, res, -res)
_logit.defjvps(lambda g, ans, x: g / (x * (1 - x)))


def expit(x: ArrayLike) -> Array:
  r"""The logistic sigmoid (expit) function

  JAX implementation of :obj:`scipy.special.expit`.

  .. math::

     \mathrm{expit}(x) = \frac{1}{1 + e^{-x}}

  Args:
    x: arraylike, real-valued.

  Returns:
    array containing values of the expit function.
  """
  x, = promote_args_inexact("expit", x)
  return lax.logistic(x)


logsumexp = ops_special.logsumexp


def xlogy(x: ArrayLike, y: ArrayLike) -> Array:
  """Compute x*log(y), returning 0 for x=0.

  JAX implementation of :obj:`scipy.special.xlogy`.

  This is defined to return zero when :math:`(x, y) = (0, 0)`, with a custom
  derivative rule so that automatic differentiation is well-defined at this point.

  Args:
    x: arraylike, real-valued.
    y: arraylike, real-valued.

  Returns:
    array containing xlogy values.

  See also:
    :func:`jax.scipy.special.xlog1py`
  """
  x, y = promote_args_inexact("xlogy", x, y)
  return _xlogy(x, y)


@custom_derivatives.custom_jvp
def _xlogy(x: Array, y: Array) -> Array:
  # Note: xlogy(0, 0) should return 0 according to the function documentation.
  # NaN in y is propagated even when x == 0, to match scipy.special.xlogy.
  x_ok = x != 0.
  return jnp.where(x_ok | jnp.isnan(y), lax.mul(x, lax.log(y)), jnp.zeros_like(x))

def _xlogy_jvp(primals, tangents):
  (x, y) = primals
  (x_dot, y_dot) = tangents
  result = _xlogy(x, y)
  # Note: the parentheses around x / y are load-bearing. Transposition reverses
  # the order of the linear operations, so `y_dot * x / y` pulls back as
  # `(cotangent / y) * x`, which overflows whenever cotangent / y does even when
  # the pullback itself is representable. Dividing the primals keeps a single
  # multiplication to transpose, so the pullback agrees with the tangent.
  return result, (x_dot * lax.log(y) + y_dot * (x / y)).astype(result.dtype)
_xlogy.defjvp(_xlogy_jvp)


def xlog1py(x: ArrayLike, y: ArrayLike) -> Array:
  """Compute x*log(1 + y), returning 0 for x=0.

  JAX implementation of :obj:`scipy.special.xlog1py`.

  This is defined to return 0 when :math:`(x, y) = (0, -1)`, with a custom
  derivative rule so that automatic differentiation is well-defined at this point.

  Args:
    x: arraylike, real-valued.
    y: arraylike, real-valued.

  Returns:
    array containing xlog1py values.

  See also:
    :func:`jax.scipy.special.xlogy`
  """
  x, y = promote_args_inexact("xlog1py", x, y)
  return _xlog1py(x, y)


@custom_derivatives.custom_jvp
def _xlog1py(x: Array, y: Array) -> Array:
  # Note: xlog1py(0, -1) should return 0 according to the function documentation.
  # NaN in y is propagated even when x == 0, to match scipy.special.xlog1py.
  x_ok = x != 0.
  return jnp.where(x_ok | jnp.isnan(y), lax.mul(x, lax.log1p(y)), jnp.zeros_like(x))

def _xlog1py_jvp(primals, tangents):
  (x, y) = primals
  (x_dot, y_dot) = tangents
  result = _xlog1py(x, y)
  # See the note in _xlogy_jvp: x / (1 + y) is grouped so that the transpose
  # scales the cotangent once instead of dividing it first.
  tangent = x_dot * lax.log1p(y) + y_dot * (x / (1 + y))
  return result, tangent.astype(result.dtype)
_xlog1py.defjvp(_xlog1py_jvp)

@custom_derivatives.custom_jvp
def _xlogx(x):
  """Compute x log(x) with well-defined derivatives."""
  return xlogy(x, x)

def _xlogx_jvp(primals, tangents):
  x, = primals
  x_dot, = tangents
  return  _xlogx(x), x_dot * (lax.log(x) + 1)
_xlogx.defjvp(_xlogx_jvp)


def entr(x: ArrayLike) -> Array:
  r"""The entropy function

  JAX implementation of :obj:`scipy.special.entr`.

  .. math::

     \mathrm{entr}(x) = \begin{cases}
       -x\log(x) & x > 0 \\
       0 & x = 0\\
       -\infty & \mathrm{otherwise}
     \end{cases}

  Args:
    x: arraylike, real-valued.

  Returns:
    array containing entropy values.

  See also:
    - :func:`jax.scipy.special.kl_div`
    - :func:`jax.scipy.special.rel_entr`
  """
  x, = promote_args_inexact("entr", x)
  if dtypes.issubdtype(x.dtype, np.complexfloating):
    raise ValueError("entr does not support complex-valued inputs.")
  return lax.select(lax.lt(x, _lax_const(x, 0)),
                    lax.full_like(x, -np.inf),
                    lax.neg(_xlogx(x)))


def boxcox(x: ArrayLike, lmbda: ArrayLike) -> Array:
  r"""Box-Cox power transformation.

  JAX implementation of :obj:`scipy.special.boxcox`.

  .. math::

     \mathrm{boxcox}(x, \lambda) = \begin{cases}
       (x^\lambda - 1) / \lambda & \lambda \ne 0 \\
       \log(x) & \lambda = 0
     \end{cases}

  Defined for :math:`x > 0`; returns ``nan`` for non-positive ``x``.

  Args:
    x: arraylike, positive real-valued.
    lmbda: arraylike, real-valued.

  Returns:
    array containing Box-Cox transformed values.

  See also:
    :func:`jax.scipy.special.boxcox1p`
  """
  x, lmbda = promote_args_inexact("boxcox", x, lmbda)
  lmbda_is_zero = lmbda == 0
  safe_lmbda = jnp.where(lmbda_is_zero, jnp.ones_like(lmbda), lmbda)
  log_x = jnp.log(x)
  power_branch = jnp.expm1(safe_lmbda * log_x) / safe_lmbda
  return jnp.where(lmbda_is_zero, log_x, power_branch)


def boxcox1p(x: ArrayLike, lmbda: ArrayLike) -> Array:
  r"""Box-Cox transformation of ``1 + x``.

  JAX implementation of :obj:`scipy.special.boxcox1p`.

  .. math::

     \mathrm{boxcox1p}(x, \lambda) = \begin{cases}
       ((1 + x)^\lambda - 1) / \lambda & \lambda \ne 0 \\
       \log(1 + x) & \lambda = 0
     \end{cases}

  Defined for :math:`x > -1`; returns ``nan`` for ``x <= -1``.

  Args:
    x: arraylike, real-valued, greater than ``-1``.
    lmbda: arraylike, real-valued.

  Returns:
    array containing values of the shifted Box-Cox transform.

  See also:
    :func:`jax.scipy.special.boxcox`
  """
  x, lmbda = promote_args_inexact("boxcox1p", x, lmbda)
  lmbda_is_zero = lmbda == 0
  safe_lmbda = jnp.where(lmbda_is_zero, jnp.ones_like(lmbda), lmbda)
  log1p_x = jnp.log1p(x)
  power_branch = jnp.expm1(safe_lmbda * log1p_x) / safe_lmbda
  return jnp.where(lmbda_is_zero, log1p_x, power_branch)


def multigammaln(a: ArrayLike, d: ArrayLike) -> Array:
  r"""The natural log of the multivariate gamma function.

  JAX implementation of :func:`scipy.special.multigammaln`.

  .. math::

     \mathrm{multigammaln}(a, d) = \log\Gamma_d(a)

  where

  .. math::

     \Gamma_d(a) = \pi^{d(d-1)/4}\prod_{i=1}^d\Gamma(a-(i-1)/2)

  and :math:`\Gamma(x)` is the :func:`~jax.scipy.special.gamma` function.

  Args:
    a: arraylike, real-valued.
    d: int, the dimension of the integration space.

  Returns:
    array containing values of the log-multigamma function.

  See also:
    - :func:`jax.scipy.special.gamma`
  """
  d = core.concrete_or_error(int, d, "d argument of multigammaln")
  a, d_ = promote_args_inexact("multigammaln", a, d)

  constant = lax.mul(lax.mul(lax.mul(_lax_const(a, 0.25), d_),
                             lax.sub(d_, _lax_const(a, 1))),
                     lax.log(_lax_const(a, np.pi)))
  b = lax.div(jnp.arange(d, dtype=d_.dtype), _lax_const(a, 2))
  res = jnp.sum(gammaln(jnp.expand_dims(a, axis=-1) -
                        jnp.expand_dims(b, axis=tuple(range(a.ndim)))),
                axis=-1)
  return res + constant


def kl_div(
    p: ArrayLike,
    q: ArrayLike,
) -> Array:
  r"""The Kullback-Leibler divergence.

  JAX implementation of :obj:`scipy.special.kl_div`.

  .. math::

     \mathrm{kl\_div}(p, q) = \begin{cases}
       p\log(p/q)-p+q & p>0,q>0\\
       q & p=0,q\ge 0\\
       \infty & \mathrm{otherwise}
    \end{cases}

  Args:
    p: arraylike, real-valued.
    q: arraylike, real-valued.

  Returns:
    array of KL-divergence values

  See also:
    - :func:`jax.scipy.special.entr`
    - :func:`jax.scipy.special.rel_entr`
  """
  p, q = promote_args_inexact("kl_div", p, q)
  if dtypes.issubdtype(p.dtype, np.complexfloating):
    raise ValueError("kl_div does not support complex-valued inputs.")
  return _rel_entr(p, q, True)


def rel_entr(
    p: ArrayLike,
    q: ArrayLike,
) -> Array:
  r"""The relative entropy function.

  JAX implementation of :obj:`scipy.special.rel_entr`.

  .. math::

     \mathrm{rel\_entr}(p, q) = \begin{cases}
       p\log(p/q) & p>0,q>0\\
       0 & p=0,q\ge 0\\
       \infty & \mathrm{otherwise}
    \end{cases}

  Args:
    p: arraylike, real-valued.
    q: arraylike, real-valued.

  Returns:
    array of relative entropy values.

  See also:
    - :func:`jax.scipy.special.entr`
    - :func:`jax.scipy.special.kl_div`
  """
  p, q = promote_args_inexact("rel_entr", p, q)
  if dtypes.issubdtype(p.dtype, np.complexfloating):
    raise ValueError("rel_entr does not support complex-valued inputs.")
  return _rel_entr(p, q, False)


def _log_p_over_q(
    safe_p: Array, safe_q: Array, *, use_log1p: bool = True
) -> tuple[Array, Array, Array, Array, Array]:
  # Following scipy: compute log(p/q) via log1p((p - q) / q) when 0.5 < p/q < 2
  # to avoid cancellation near 1, log(p/q) when tiny < p/q < inf, and
  # log(p) - log(q) otherwise to avoid overflow/underflow in p/q.
  ratio = lax.div(safe_p, safe_q)
  near_one = lax.bitwise_and(
      lax.gt(ratio, _lax_const(safe_p, 0.5)),
      lax.lt(ratio, _lax_const(safe_p, 2.0)),
  )
  tiny = _lax_const(safe_p, dtypes.finfo(safe_p.dtype).tiny)
  normal_ratio = lax.bitwise_and(
      lax.gt(ratio, tiny), lax.lt(ratio, _lax_const(safe_p, np.inf))
  )
  near_one_p = jnp.where(near_one, safe_p, 1)
  near_one_q = jnp.where(near_one, safe_q, 1)
  safe_ratio = jnp.where(normal_ratio, ratio, 1)
  log_p_over_q = jnp.where(
      normal_ratio,
      lax.log(safe_ratio, accuracy=AccuracyMode.HIGHEST),
      lax.sub(
          lax.log(safe_p, accuracy=AccuracyMode.HIGHEST),
          lax.log(safe_q, accuracy=AccuracyMode.HIGHEST),
      ),
  )
  if use_log1p:
    safe_rel_diff = lax.div(lax.sub(near_one_p, near_one_q), near_one_q)
    log_p_over_q = jnp.where(
        near_one,
        lax.log1p(safe_rel_diff, accuracy=AccuracyMode.HIGHEST),
        log_p_over_q,
    )
  return log_p_over_q, ratio, near_one, near_one_p, near_one_q


# Sollya `fpminimax` polynomial coefficients for
# Q(x) = (atanh(sqrt(x)) - sqrt(x)) / (x * sqrt(x)) on x = s^2 in [0, 1/9]
# (|s| <= 1/3), in ascending degree order for `lax.polynomial`. Each degree is
# the smallest whose relative error reaches the 1/3-ULP constant-term rounding
# floor (<= 2^-b for a b-bit significand, < 0.012 ULP in 1 + (1 + s)*s*Q(s^2)).
#
# Generated with Sollya 8.0:
#   prec = 350!;
#   display = hexadecimal!;
#   Q = (atanh(sqrt(x)) - sqrt(x)) / (x * sqrt(x));
#   /* x = 0 is a removable 0/0, so stop just short of it. */
#   I = [1b-120; 1/9];
#   p_bf16 = fpminimax(Q, 2, [|8, 8, 8|], I, floating, relative);
#   p_f16 = fpminimax(Q, 2, [|HP...|], I, floating, relative);
#   p_f32 = fpminimax(Q, 4, [|SG...|], I, floating, relative);
#   p_f64 = fpminimax(Q, 10, [|D...|], I, floating, relative);
_KL_DIV_Q_BF16 = (
    float.fromhex("0x1.56p-2"),
    float.fromhex("0x1.68p-3"),
    float.fromhex("0x1.54p-2"),
)

_KL_DIV_Q_F16 = (
    float.fromhex("0x1.554p-2"),
    float.fromhex("0x1.9e4p-3"),
    float.fromhex("0x1.2p-3"),
)

_KL_DIV_Q_F32 = (
    float.fromhex("0x1.555556p-2"),
    float.fromhex("0x1.999866p-3"),
    float.fromhex("0x1.24d764p-3"),
    float.fromhex("0x1.bb3304p-4"),
    float.fromhex("0x1.e116a4p-4"),
)

_KL_DIV_Q_F64 = (
    float.fromhex("0x1.5555555555555p-2"),
    float.fromhex("0x1.9999999999b17p-3"),
    float.fromhex("0x1.249249248395bp-3"),
    float.fromhex("0x1.c71c71ce663dap-4"),
    float.fromhex("0x1.745d1698e8599p-4"),
    float.fromhex("0x1.3b13a946cc7b7p-4"),
    float.fromhex("0x1.11146441c4c89p-4"),
    float.fromhex("0x1.e137174b4d149p-5"),
    float.fromhex("0x1.b812f1428ba2bp-5"),
    float.fromhex("0x1.4379d208b57b9p-5"),
    float.fromhex("0x1.31df5b31aad14p-4"),
)


@partial(custom_derivatives.custom_jvp, nondiff_argnums=(2,))
@jit(static_argnums=(2,))
def _rel_entr(p: Array, q: Array, kl: bool) -> Array:
  """Shared implementation of rel_entr and kl_div, matching scipy."""
  zero = _lax_const(p, 0.0)
  nan_mask = lax.bitwise_or(jnp.isnan(p), jnp.isnan(q))
  both_gt_zero_mask = lax.bitwise_and(lax.gt(p, zero), lax.gt(q, zero))
  one_zero_mask = lax.bitwise_and(lax.eq(p, zero), lax.ge(q, zero))

  safe_p = jnp.where(both_gt_zero_mask, p, 1)
  safe_q = jnp.where(both_gt_zero_mask, q, 1)
  log_p_over_q, _, near_one, near_one_p, near_one_q = _log_p_over_q(
      safe_p, safe_q, use_log1p=not kl
  )
  log_val = lax.mul(safe_p, log_p_over_q)
  if kl:
    # For 0.5 < p / q < 2 (|s| < 1/3 where s = (p - q) / (p + q)),
    # use the exact identity log(p / q) = 2 * atanh(s) to write:
    #   p * log(p / q) - (p - q) = (p - q) * s * (1 + (1 + s) * s * Q(s^2))
    # where Q(x) = (atanh(sqrt(x)) - sqrt(x)) / (x * sqrt(x)) is approximated
    # on [0, 1/9] with per-dtype Sollya fpminimax polynomials. Since
    # (p - q) * s >= 0 and (1 + s) * s * Q(s^2) > -0.08 on |s| < 1/3, this
    # avoids catastrophic cancellation and negative values across all
    # floating-point precisions, including bfloat16/float16 near the boundary
    # and full float64 precision.
    # Scale large near-one inputs by an exact power of 2 before forming
    # sp + sq so s = (sp - sq) / (sp + sq) neither overflows finfo.max nor
    # triggers TPU vrcp.f32 subnormal FTZ when p + q > 2^126.
    finfo = dtypes.finfo(p.dtype)
    scale = jnp.where(
        lax.gt(near_one_q, _lax_const(p, finfo.max / 16)),
        _lax_const(p, 0.0625),
        _lax_const(p, 1.0),
    )
    sp = lax.mul(near_one_p, scale)
    sq = lax.mul(near_one_q, scale)
    s = lax.div(lax.sub(sp, sq), lax.add(sp, sq))
    z = lax.mul(s, s)
    nmant = finfo.nmant
    if nmant <= 7:
      coeffs = _KL_DIV_Q_BF16
    elif nmant <= 10:
      coeffs = _KL_DIV_Q_F16
    elif nmant <= 23:
      coeffs = _KL_DIV_Q_F32
    else:
      coeffs = _KL_DIV_Q_F64
    q_poly = lax.polynomial(z, coeffs, unroll=len(coeffs))
    one_plus_s = lax.add(_lax_const(p, 1.0), s)
    factor = lax.fmuladd(lax.mul(one_plus_s, s), q_poly, _lax_const(p, 1.0))
    near_one_delta = lax.sub(near_one_p, near_one_q)
    series_val = lax.mul(near_one_delta, lax.mul(s, factor))
    pos_val = jnp.where(
        near_one, series_val, lax.sub(log_val, lax.sub(safe_p, safe_q))
    )
  else:
    pos_val = log_val
  return jnp.where(
      nan_mask,
      _lax_const(p, np.nan),
      jnp.where(
          both_gt_zero_mask,
          pos_val,
          jnp.where(one_zero_mask, q if kl else zero, _lax_const(p, np.inf)),
      ),
  )


@_rel_entr.defjvp
@jit(static_argnums=(0,))
def _rel_entr_jvp(kl: bool, primals, tangents):
  (p, q), (p_dot, q_dot) = primals, tangents
  ans = _rel_entr(p, q, kl)
  zero = _lax_const(p, 0.0)
  nan_mask = lax.bitwise_or(jnp.isnan(p), jnp.isnan(q))
  both_gt_zero_mask = lax.bitwise_and(lax.gt(p, zero), lax.gt(q, zero))
  one_zero_mask = lax.bitwise_and(lax.eq(p, zero), lax.ge(q, zero))

  safe_p = jnp.where(both_gt_zero_mask, p, 1)
  safe_q = jnp.where(both_gt_zero_mask, q, 1)
  log_p_over_q, ratio, _, _, _ = _log_p_over_q(safe_p, safe_q)
  if kl:
    not_posinf_q = lax.lt(safe_q, _lax_const(p, np.inf))
    finite_p = jnp.where(not_posinf_q, safe_p, 1)
    finite_q = jnp.where(not_posinf_q, safe_q, 1)
    rel_diff = jnp.where(
        not_posinf_q,
        lax.div(lax.sub(finite_p, finite_q), finite_q),
        _lax_const(p, -1.0),
    )
    dp_pos = log_p_over_q
    dq_pos = lax.neg(rel_diff)
  else:
    dp_pos = lax.add(log_p_over_q, _lax_const(p, 1.0))
    dq_pos = lax.neg(ratio)
  dp = jnp.where(
      nan_mask,
      _lax_const(p, np.nan),
      jnp.where(both_gt_zero_mask, dp_pos, zero),
  )
  dq = jnp.where(
      nan_mask,
      _lax_const(p, np.nan),
      jnp.where(
          both_gt_zero_mask,
          dq_pos,
          jnp.where(one_zero_mask, _lax_const(p, 1.0 if kl else 0.0), zero),
      ),
  )
  ans_dot = lax.add(lax.mul(p_dot, dp), lax.mul(q_dot, dq))
  return ans, ans_dot.astype(ans.dtype)

# coefs of (2k)! / B_{2k} where B are bernoulli numbers
# those numbers are obtained using https://www.wolframalpha.com
_BERNOULLI_COEFS = np.array([
    12,
    -720,
    30240,
    -1209600,
    47900160,
    -1307674368000 / 691,
    74724249600,
    -10670622842880000 / 3617,
    5109094217170944000 / 43867,
    -802857662698291200000 / 174611,
    14101100039391805440000 / 77683,
    -1693824136731743669452800000 / 236364091,
    186134520519971831808000000 / 657931,
    -37893265687455865519472640000000 / 3392780147,
    759790291646040068357842010112000000 / 1723168255201,
    -134196726836183700385281186201600000000 / 7709321041217,
])


def wofz(z: ArrayLike) -> Array:
  r"""Faddeeva function.

  JAX implementation of :obj:`scipy.special.wofz`.

  .. math::

     \mathrm{wofz}(z) = e^{-z^2} \mathrm{erfc}(-iz)

  Args:
    z: arraylike, real or complex.

  Returns:
    array of complex values of the Faddeeva function.

  See also:
    - :func:`jax.scipy.special.erfcx`
  """
  z, = promote_args_complex("wofz", z)
  return _wofz(z)


@custom_derivatives.custom_jvp
def zeta(x: ArrayLike, q: ArrayLike | None = None) -> Array:
  r"""The Hurwitz zeta function.

  JAX implementation of :func:`scipy.special.zeta`. JAX does not implement
  the Riemann zeta function (i.e. ``q = None``).

  .. math::

     \zeta(x, q) = \sum_{n=0}^\infty \frac{1}{(n + q)^x}

  Args:
    x: arraylike, real-valued
    q: arraylike, real-valued

  Returns:
    array of zeta function values
  """
  if q is None:
    raise NotImplementedError(
      "Riemann zeta function not implemented; pass q != None to compute the Hurwitz Zeta function.")
  x, q = promote_args_inexact("zeta", x, q)
  return lax.zeta(x, q)


# There is no general closed-form derivative for the zeta function, so we compute
# derivatives via a series expansion
def _zeta_series_expansion(x: ArrayLike, q: ArrayLike | None = None) -> Array:
  if q is None:
    raise NotImplementedError(
      "Riemann zeta function not implemented; pass q != None to compute the Hurwitz Zeta function.")
  # Reference: Johansson, Fredrik.
  # "Rigorous high-precision computation of the Hurwitz zeta function and its derivatives."
  # Numerical Algorithms 69.2 (2015): 253-270.
  # https://arxiv.org/abs/1309.2877 - formula (5)
  # here we keep the same notation as in reference
  s, a = promote_args_inexact("zeta", x, q)
  dtype = lax.dtype(a)
  s_, a_ = jnp.expand_dims(s, -1), jnp.expand_dims(a, -1)
  # precision ~ N, M
  N = M = 8 if dtype == np.float32 else 16
  assert M <= len(_BERNOULLI_COEFS)
  N_val = _lax_const(a, N)
  k = jnp.expand_dims(
      _lax_const(a, np.arange(N, dtype=dtype)), tuple(range(a.ndim))
  )
  S = jnp.sum((a_ + k) ** -s_, -1)
  I = lax.div((a + N_val) ** (_lax_const(a, 1) - s), s - _lax_const(a, 1))
  T0 = (a + N_val) ** -s
  m = jnp.expand_dims(
      _lax_const(a, np.arange(2 * M, dtype=dtype)), tuple(range(s.ndim))
  )
  s_over_a = (s_ + m) / (a_ + N_val)
  T1 = jnp.cumprod(s_over_a, -1)[..., ::2]
  T1 = jnp.clip(T1, max=_lax_const(a, dtypes.finfo(dtype).max))
  coefs = _lax_const(
      a,
      np.expand_dims(
          np.array(_BERNOULLI_COEFS[:T1.shape[-1]], dtype=dtype),
          tuple(range(a.ndim)),
      ),
  )
  T1 = T1 / coefs
  T = T0 * (_lax_const(a, 0.5) + T1.sum(-1))
  return S + I + T


@zeta.defjvp
def _zeta_jvp(primals, tangents):
  x, q = primals
  # The primal output must come from the function itself: the series expansion
  # is an analytic continuation that returns finite values where lax.zeta (and
  # scipy.special.zeta) return nan, e.g. for x < 1.
  primal_out = zeta(x, q)
  _, tangent_out = jvp(_zeta_series_expansion, primals, tangents)
  # Outside the domain of the function the derivative is not defined either.
  # (A multiplicative mask, rather than jnp.where, keeps the rule linear in the
  # tangent so that reverse mode also yields nan.)
  tangent_out = tangent_out * jnp.where(jnp.isnan(primal_out), np.nan, 1.0)
  return primal_out, tangent_out


def polygamma(n: ArrayLike, x: ArrayLike) -> Array:
  r"""The polygamma function.

  JAX implementation of :func:`scipy.special.polygamma`.

  .. math::

     \mathrm{polygamma}(n, x) = \psi^{(n)}(x) = \frac{\mathrm{d}^{n+1}}{\mathrm{d}x^{n+1}} \log \Gamma(x)

  where :math:`\psi` is the :func:`~jax.scipy.special.digamma` function and
  :math:`\Gamma` is the :func:`~jax.scipy.special.gamma` function.

  Args:
    n: arraylike, integer-valued. The order of the derivative.
    x: arraylike, real-valued. The value at which to evaluate the function.

  Returns:
    array

  See also:
    - :func:`jax.scipy.special.gamma`
    - :func:`jax.scipy.special.digamma`
  """
  if not dtypes.issubdtype(lax.dtype(n), np.integer):
    raise ValueError(
        f"Argument `n` to polygamma must be of integer type. Got dtype {lax.dtype(n)}."
    )
  n_arr, x_arr = promote_args_inexact("polygamma", n, x)
  if dtypes.issubdtype(x_arr.dtype, np.complexfloating):
    raise ValueError("polygamma does not support complex-valued inputs.")
  return lax.polygamma(n_arr, x_arr)


# Normal distributions

# Functions "ndtr" and "ndtri" are derived from calculations made in:
# https://root.cern.ch/doc/v608/SpecFuncCephesInv_8cxx_source.html
# The "spence" function is also based on the Cephes library with
# the corresponding spence.c file located in the tarball:
# https://netlib.org/cephes/misc.tgz
# In the following email exchange, the author gives his consent to redistribute
# derived works under an Apache 2.0 license.
#
# From: Stephen Moshier <steve@moshier.net>
# Date: Sat, Jun 9, 2018 at 2:36 PM
# Subject: Re: Licensing cephes under Apache (BSD-like) license.
# To: rif <rif@google.com>
#
#
#
# Hello Rif,
#
# Yes, Google may distribute Cephes files under the Apache 2 license.
#
# If clarification is needed, I do not favor BSD over other free licenses.
# I would agree that Apache 2 seems to cover the concern you mentioned
# about sublicensees.
#
# Best wishes for good luck with your projects!
# Steve Moshier
#
#
#
# On Thu, 31 May 2018, rif wrote:
#
# > Hello Steve.
# > My name is Rif. I work on machine learning software at Google.
# >
# > Your cephes software continues to be incredibly useful and widely used. I
# > was wondering whether it would be permissible for us to use the Cephes code
# > under the Apache 2.0 license, which is extremely similar in permissions to
# > the BSD license (Wikipedia comparisons). This would be quite helpful to us
# > in terms of avoiding multiple licenses on software.
# >
# > I'm sorry to bother you with this (I can imagine you're sick of hearing
# > about this by now), but I want to be absolutely clear we're on the level and
# > not misusing your important software. In former conversation with Eugene
# > Brevdo (ebrevdo@google.com), you wrote "If your licensing is similar to BSD,
# > the formal way that has been handled is simply to add a statement to the
# > effect that you are incorporating the Cephes software by permission of the
# > author." I wanted to confirm that (a) we could use the Apache license, (b)
# > that we don't need to (and probably you don't want to) keep getting
# > contacted about individual uses, because your intent is generally to allow
# > this software to be reused under "BSD-like" license, and (c) you're OK
# > letting incorporators decide whether a license is sufficiently BSD-like?
# >
# > Best,
# >
# > rif
# >
# >
# >


def ndtr(x: ArrayLike) -> Array:
  r"""Normal distribution function.

  JAX implementation of :obj:`scipy.special.ndtr`.

  Returns the area under the Gaussian probability density function, integrated
  from minus infinity to x:

  .. math::
    \begin{align}
    \mathrm{ndtr}(x) =&
      \ \frac{1}{\sqrt{2 \pi}}\int_{-\infty}^{x} e^{-\frac{1}{2}t^2} \mathrm{d}t \\
    =&\ \frac{1}{2} (1 + \mathrm{erf}(\frac{x}{\sqrt{2}})) \\
    =&\ \frac{1}{2} \mathrm{erfc}(-\frac{x}{\sqrt{2}})
    \end{align}

  Args:
    x: An array of type `float32`, `float64`.

  Returns:
    An array with `dtype=x.dtype`.

  Raises:
    TypeError: if `x` is not floating-type.
  """
  x = jnp.asarray(x)
  dtype = lax.dtype(x)
  if dtype not in (np.float32, np.float64):
    raise TypeError(
        "x.dtype={} is not supported, see docstring for supported types."
        .format(dtype))
  return _ndtr(x)


def ndtri(p: ArrayLike) -> Array:
  r"""The inverse of the CDF of the Normal distribution function.

  JAX implementation of :obj:`scipy.special.ndtri`.

  Returns `x` such that the area under the PDF from :math:`-\infty` to `x` is equal
  to `p`.

  Args:
    p: an array of type `float32`, `float64`.

  Returns:
    an array with `dtype=p.dtype`.

  Raises:
    TypeError: if `p` is not floating-type.
  """
  dtype = lax.dtype(p)
  if dtype not in (np.float32, np.float64):
    raise TypeError(
        "x.dtype={} is not supported, see docstring for supported types."
        .format(dtype))
  return _ndtri(p)


@custom_derivatives.custom_jvp
def _ndtri(p: ArrayLike) -> Array:
  """Implements ndtri core logic."""
  p_arr = jnp.asarray(p)

  out_of_bounds = (p_arr < 0) | (p_arr > 1) | jnp.isnan(p_arr)
  is_edge = (p_arr == 0) | (p_arr == 1)
  p_safe = jnp.where(out_of_bounds | is_edge, 0.5, p_arr)
  a_safe = jnp.where(p_safe > 0.5, 1 - p_safe, p_safe)
  x_safe = 2 * (p_safe - 0.5)
  q_safe = 2 * a_safe
  x = erf_inv_core(x_safe, q_safe, has_far_tail=True, is_ndtri=True)

  with config.debug_nans(False), config.debug_infs(False):
    x = jnp.where(
        out_of_bounds,
        jnp.nan,
        jnp.where(
            p_arr == 0,
            -jnp.inf,
            jnp.where(p_arr == 1, jnp.inf, x),
        ),
    )
  if not isinstance(x, core.Tracer):
    try:
      dispatch.check_special("ndtri", [x])
    except api_util.InternalFloatingPointError as e:
      raise FloatingPointError(
          f"invalid value ({e.ty}) encountered in ndtri.") from None
  return x


@_ndtri.defjvp
def _ndtri_jvp(primals, tangents):
  (p,), (p_dot,) = primals, tangents
  x = _ndtri(p)
  return x, p_dot * _ndtri_grad(p, x)


@custom_derivatives.custom_jvp
def _ndtri_grad(p: ArrayLike, x: Array) -> Array:
  # Evaluates `ndtri'(p) = sqrt(2*pi) * exp(0.5 * x^2)` where `x = ndtri(p)`:
  # - For `|x| <= sqrt(2)` (`u = |x| / sqrt(2) <= 1`), `0.5 * x^2 <= 1`, so
  #   `sqrt(2*pi) * exp(0.5 * x^2)` has condition number `<= 2` with respect to
  #   `x` and no `O(x^2)` rounding amplification.
  # - For `|x| > sqrt(2)` (`u > 1`), computing `exp(0.5 * x^2)` from `x` alone
  #   would amplify any 1 ULP error in `x` by `~x^2` ULPs (up to ~200 ULP in
  #   `float32` and ~2200 ULP in `float64`). Using `min(p, 1 - p) = 0.5 *
  #   erfc(u) = 0.5 * exp(-0.5 * x^2) * erfcx(u)` gives the exact identity
  #     `ndtri'(p) = sqrt(pi / 2) * erfcx(|x| / sqrt(2)) / min(p, 1 - p)`,
  #   where `min(p, 1 - p)` is exact by Sterbenz's lemma and `erfcx(u)` has
  #   condition number `< 1` with respect to `x`.
  p_arr = jnp.asarray(p, dtype=x.dtype)
  a = jnp.where(p_arr > 0.5, 1.0 - p_arr, p_arr)
  u = lax.abs(x) * math.sqrt(0.5)
  is_tail = u > 1.0

  x_central = jnp.where(is_tail, 0.0, x)
  central = math.sqrt(2.0 * math.pi) * lax.exp(
      0.5 * lax.square(x_central), accuracy=AccuracyMode.HIGHEST
  )

  is_finite_tail = is_tail & (a > 0.0)
  u_tail = jnp.where(is_finite_tail, u, 1.0)
  a_safe = jnp.where(is_finite_tail, a, 0.5)
  with config.debug_infs(False):
    tail_num = math.sqrt(0.5 * math.pi) * erfcx_large(u_tail)
    tail = jnp.where(a == 0.0, np.inf, tail_num / a_safe)

  return jnp.where(is_tail, tail, central)


@_ndtri_grad.defjvp
def _ndtri_grad_jvp(primals, tangents):
  # `x` is the cached primal `_ndtri(p)`, not an independent input, so the
  # total derivative with respect to `p` only depends on `p_dot`:
  #   d/dp (sqrt(2*pi) * exp(0.5 * x^2)) = x * (ndtri'(p))^2.
  (p, x), (p_dot, _) = primals, tangents
  g = _ndtri_grad(p, x)
  return g, p_dot * ((x * g) * g)


def ndtri_exp(y: ArrayLike) -> Array:
  r"""The inverse of :func:`~jax.scipy.special.log_ndtr`.

  JAX implementation of :obj:`scipy.special.ndtri_exp`.

  Computes :math:`\Phi^{-1}(\exp(y))` for :math:`y \le 0` without underflow in
  the left tail (:math:`y \ll 0`) or catastrophic cancellation near
  :math:`y = -\ln 2` and :math:`y = 0`.

  Args:
    y: arraylike, real-valued. Log-probability in :math:`(-\infty, 0]`.

  Returns:
    array containing values of ``ndtri(exp(y))``. Returns ``-inf`` for
    ``y == -inf``, ``inf`` for ``y == 0``, and ``nan`` for ``y > 0``.

  Notes:
    ``ndtri_exp`` does not support complex-valued inputs.

  Numerical Precision:
    For accuracy bounds, see :ref:`numerical-accuracy`.

  Examples:
    >>> y = jnp.array([-100.0, -1.0, -1e-6, 0.0])
    >>> with jnp.printoptions(precision=4):
    ...   print(jax.scipy.special.ndtri_exp(y))
    [-13.8885  -0.3375   4.7534      inf]

  See also:
    - :func:`jax.scipy.special.log_ndtr`
    - :func:`jax.scipy.special.ndtri`
    - :func:`jax.scipy.special.ndtr`
  """
  (y,) = promote_args_inexact("ndtri_exp", y)
  if dtypes.issubdtype(y.dtype, np.complexfloating):
    raise ValueError("ndtri_exp does not support complex-valued inputs.")
  if dtypes.finfo(y.dtype).bits < 32:
    return _ndtri_exp(y.astype(np.float32)).astype(y.dtype)
  return _ndtri_exp(y)


_NDTRI_EXP_SAFE_Y = -0.5
_NDTRI_EXP_GRAD_CUTOFF = math.sqrt(2.0)


@custom_derivatives.custom_jvp
@jit
def _ndtri_exp(y: Array) -> Array:
  """Evaluates `ndtri_exp(y)` with domain and infinity handling."""
  out_of_bounds = (y > 0.0) | jnp.isnan(y)
  is_neg_inf = ~jnp.isfinite(y) & (y < 0.0)
  y_safe = jnp.where(
      out_of_bounds | (y == 0.0) | is_neg_inf, _NDTRI_EXP_SAFE_Y, y
  )
  x = ndtri_exp_core(y_safe)
  edge = jnp.where(y == 0.0, jnp.inf, jnp.where(is_neg_inf, -jnp.inf, x))
  return jnp.where(out_of_bounds, jnp.nan, edge)


@_ndtri_exp.defjvp
def _ndtri_exp_jvp(primals, tangents):
  (y,), (y_dot,) = primals, tangents
  x = _ndtri_exp(y)
  g, _ = _ndtri_exp_grad_and_shift(y, x)
  return x, y_dot * g


@custom_derivatives.custom_jvp
def _ndtri_exp_grad_and_shift(y: Array, x: Array) -> tuple[Array, Array]:
  """Returns `(g, h)` where `g = d/dy ndtri_exp(y)` and `h = 1 + x * g`.

  Implicitly differentiating `ndtr(x) = exp(y)` (using `ndtr'(x) =
  exp(-x^2/2) / sqrt(2*pi)`) gives the base derivative
    `g(y) = exp(y) / ndtr'(x) = sqrt(2*pi) * exp(y) * exp(x^2/2)`.

  - For `|x| <= sqrt(2)`: `x^2 / 2 <= 1`, so `exp(y + x^2/2)` neither overflows
    nor amplifies 1-ULP errors in `x` by `O(x^2)`. Sum `y + x^2/2` as a
    `(hi, lo)` float pair (avoiding cancellation near `y + x^2/2 = 0`) and
    exponentiate.
  - For `|x| > sqrt(2)`: evaluating `exp(x^2/2)` from `x` alone would amplify
    any 1-ULP rounding error in `x` by `~x^2` ULPs (and overflow for large
    `|x|`), while adding `y + x^2/2` cancels `-x^2/2` against `+x^2/2` in the
    left tail. Instead, cancel `exp(x^2/2)` analytically in each tail using
    `ndtr(-|x|) = 0.5 * exp(-x^2/2) * erfcx(|x| / sqrt(2))` (where `erfcx`
    varies slowly with `x` instead of growing exponentially):
    * Left tail (`x < -sqrt(2)`): substituting
      `exp(y) = ndtr(x) = 0.5 * exp(-x^2/2) * erfcx(-x/sqrt(2))` into
      `sqrt(2*pi) * exp(y) * exp(x^2/2)` cancels `exp(-x^2/2)` against
      `exp(x^2/2)`, leaving `g(y) = sqrt(pi/2) * erfcx(-x/sqrt(2))`, which
      stays finite and accurate down to `y = -fmax`.
    * Right tail (`x > sqrt(2)`): here `exp(y)` is near `1`, and the small tail
      probability is `1 - exp(y) = ndtr(-x) = 0.5 * exp(-x^2/2) *
      erfcx(x/sqrt(2))`. Rewriting `exp(y) * exp(x^2/2)` as
      `(exp(y) / (1 - exp(y))) * ((1 - exp(y)) * exp(x^2/2))` cancels
      `exp(x^2/2)` analytically in the second factor and leaves
      `exp(y) / (1 - exp(y)) = 1 / (exp(-y) - 1) = 1 / expm1(-y)` in the first,
      giving `g(y) = sqrt(pi/2) * erfcx(x/sqrt(2)) / expm1(-y)`.

  For `h(y) = 1 + x * g(y)` (used for higher-order derivatives in
  `_ndtri_exp_grad_and_shift_jvp`):
  - On `x < -sqrt(2)` (`u = -x / sqrt(2) > 1`), `1 + x * g(y)` cancels as
    `O(1/x^2)`. Using `erfcx'(u) = 2*u*erfcx(u) - 2/sqrt(pi)` rewrites
    `1 + x * g(y) = 1 - sqrt(pi)*u*erfcx(u) = -0.5 * sqrt(pi) * erfcx'(u)`,
    reusing `grad_large = erfcx_grad_large(u)` already computed for `g(y)`.
  - On `x >= -sqrt(2)`, `x * g(y) > -0.76`, so `1 + x * g(y) > 0.24` has no
    cancellation.
  """
  y_arr = jnp.asarray(y, dtype=x.dtype)
  out_of_bounds = (y_arr > 0.0) | jnp.isnan(y_arr)
  is_neg_inf = ~jnp.isfinite(y_arr) & (y_arr < 0.0)
  is_neg = x < -_NDTRI_EXP_GRAD_CUTOFF
  is_pos = x > _NDTRI_EXP_GRAD_CUTOFF

  # Shared `erfcx` evaluation on `u_tail = |x| / sqrt(2) >= 1` for both tails;
  # `grad_large = erfcx'(u_tail)` also gives `h` in the left tail directly.
  is_finite_tail = (is_neg | is_pos) & jnp.isfinite(x)
  u_raw = jnp.where(is_finite_tail, lax.abs(x) * math.sqrt(0.5), 1.0)
  u_tail = lax.max(u_raw, _lax_const(u_raw, 1.0))
  grad_large = erfcx_grad_large(u_tail)
  tail_num = math.sqrt(0.5 * math.pi) * _erfcx_from_grad_large(
      u_tail, grad_large
  )
  g_neg = jnp.where(is_neg_inf, 0.0, tail_num)
  h_neg = jnp.where(is_neg_inf, 0.0, (-0.5 * math.sqrt(math.pi)) * grad_large)

  # Central region (`|x| <= sqrt(2)`): `(hi, lo)` float pair for `y + x^2 / 2`.
  is_mid = ~(is_neg | is_pos) & jnp.isfinite(x)
  x_mid = jnp.where(is_mid, x, 0.0)
  y_mid = jnp.where(is_mid, y_arr, _NDTRI_EXP_SAFE_Y)
  x2_hi, x2_lo = _split_square(x_mid)
  arg_hi, arg_err = two_sum(y_mid, 0.5 * x2_hi)
  arg_lo = arg_err + 0.5 * x2_lo
  exp_hi = lax.exp(arg_hi, accuracy=AccuracyMode.HIGHEST)
  exp_corr = arg_lo * (1.0 + 0.5 * arg_lo)
  g_mid = math.sqrt(2.0 * math.pi) * (exp_hi + exp_hi * exp_corr)

  # Right tail (`x > sqrt(2)`): for `-y < eps/4`, `expm1(-y)` equals `-y` to
  # machine precision. Scaling both numerator and denominator by `2^bits` lifts
  # subnormal `-y` into the normal float range so dividing by `denom` avoids
  # reciprocal overflow or subnormal flush.
  finfo = np.finfo(x.dtype)
  tiny_cut = 0.25 * float(finfo.eps)
  tiny_scale = math.ldexp(1.0, finfo.bits)
  is_finite_pos = is_pos & (y_arr < 0.0) & jnp.isfinite(x)
  neg_y = jnp.where(is_finite_pos, -y_arr, 1.0)
  is_tiny = is_finite_pos & (neg_y < tiny_cut)
  scale = jnp.where(is_tiny, _lax_const(x, tiny_scale), _lax_const(x, 1.0))
  expm1_val = lax.expm1(neg_y, accuracy=AccuracyMode.HIGHEST)
  denom = jnp.where(is_tiny, neg_y * scale, expm1_val)
  g_pos = jnp.where(y_arr == 0.0, np.inf, (tail_num * scale) / denom)

  g = jnp.where(is_neg, g_neg, jnp.where(is_pos, g_pos, g_mid))
  # Mask out the `is_neg` branch with `0.0` before multiplying so `y = -inf`
  # (`x = -inf`, `g = 0`) cannot produce `(-inf) * 0 = NaN` in `h_pos`.
  x_nonneg = jnp.where(is_neg, 0.0, x)
  g_nonneg = jnp.where(is_neg, 0.0, g)
  h_pos = 1.0 + x_nonneg * g_nonneg
  h = jnp.where(is_neg, h_neg, h_pos)
  return jnp.where(out_of_bounds, jnp.nan, g), jnp.where(
      out_of_bounds, jnp.nan, h
  )


@_ndtri_exp_grad_and_shift.defjvp
def _ndtri_exp_grad_and_shift_jvp(primals, tangents):
  """JVP for `_ndtri_exp_grad_and_shift` via a closed polynomial system.

  `x = _ndtri_exp(y)` is a function of `y` cached from the primal pass rather
  than an independent input, so its incoming tangent is ignored in
  `(y_dot, _) = tangents` and total derivatives with respect to `y` satisfy:
  - Differentiating `g(y) = sqrt(2*pi) * exp(y + x(y)^2 / 2)` with `dx/dy = g`
    gives `g'(y) = g * (1 + x * g) = g * h`.
  - Differentiating `h(y) = 1 + x(y) * g(y)` gives
    `h'(y) = x'(y) * g + x * g'(y) = g^2 + x * g * h = g^2 + h * (h - 1)`.
  """
  (y, x), (y_dot, _) = primals, tangents
  g, h = _ndtri_exp_grad_and_shift(y, x)
  return (g, h), (y_dot * (g * h), y_dot * (g * g + h * (h - 1.0)))


def log_ndtr(x: ArrayLike, series_order: int = 3) -> Array:
  r"""Log Normal distribution function.

  JAX implementation of :obj:`scipy.special.log_ndtr`.

  For details of the Normal distribution function see `ndtr`.

  Args:
    x: an array of type `float32`, `float64`.
    series_order: Deprecated; ignored. Kept for backwards compatibility.

  Returns:
    an array with `dtype=x.dtype`.

  Raises:
    TypeError: if `x.dtype` is not handled.
    TypeError: if `series_order` is not a Python `integer`.
    ValueError: if `series_order` is not in `[0, 30]`.
  """
  if not isinstance(series_order, int):
    raise TypeError("series_order must be a Python integer.")
  if series_order < 0:
    raise ValueError("series_order must be non-negative.")
  if series_order > 30:
    raise ValueError("series_order must be <= 30.")

  x_arr = jnp.asarray(x)
  dtype = lax.dtype(x_arr)
  if dtype not in (np.float32, np.float64):
    raise TypeError(f"x.dtype={np.dtype(dtype)} is not supported.")

  return _log_ndtr(x_arr)


def i0e(x: ArrayLike) -> Array:
  r"""Exponentially scaled modified bessel function of zeroth order.

  JAX implementation of :obj:`scipy.special.i0e`.

  .. math::

     \mathrm{i0e}(x) = e^{-|x|} I_0(x)

  where :math:`I_0(x)` is the modified Bessel function :func:`~jax.scipy.special.i0`.

  Args:
    x: array, real-valued

  Returns:
    array of bessel function values.

  Numerical Precision:
    For accuracy bounds, see :ref:`numerical-accuracy`.

  See also:
    - :func:`jax.scipy.special.i0`
    - :func:`jax.scipy.special.i1`
    - :func:`jax.scipy.special.i1e`
  """
  x, = promote_args_inexact("i0e", x)
  return lax.bessel_i0e(x)


def i0(x: ArrayLike) -> Array:
  r"""Modified bessel function of zeroth order.

  JAX implementation of :obj:`scipy.special.i0`.

  .. math::

     \mathrm{i0}(x) = I_0(x) = \sum_{k=0}^\infty \frac{(x^2/4)^k}{(k!)^2}

  Args:
    x: array, real-valued

  Returns:
    array of bessel function values.

  See also:
    - :func:`jax.scipy.special.i0e`
    - :func:`jax.scipy.special.i1`
    - :func:`jax.scipy.special.i1e`
  """
  x, = promote_args_inexact("i0", x)
  if not jnp.issubdtype(x.dtype, np.floating):
    raise ValueError(f"Unsupported input type to jax.scipy.special.i0: {x.dtype}")
  return lax_numpy.i0_impl(x)


def i1e(x: ArrayLike) -> Array:
  r"""Exponentially scaled modified bessel function of first order.

  JAX implementation of :obj:`scipy.special.i1e`.

  .. math::

     \mathrm{i1e}(x) = e^{-|x|} I_1(x)

  where :math:`I_1(x)` is the modified Bessel function :func:`~jax.scipy.special.i1`.

  Args:
    x: array, real-valued

  Returns:
    array of bessel function values

  Numerical Precision:
    For accuracy bounds, see :ref:`numerical-accuracy`.

  See also:
    - :func:`jax.scipy.special.i0`
    - :func:`jax.scipy.special.i0e`
    - :func:`jax.scipy.special.i1`
  """
  x, = promote_args_inexact("i1e", x)
  return lax.bessel_i1e(x)


def i1(x: ArrayLike) -> Array:
  r"""Modified bessel function of first order.

  JAX implementation of :obj:`scipy.special.i1`.

  .. math::

     \mathrm{i1}(x) = I_1(x) = \frac{1}{2}x\sum_{k=0}^\infty\frac{(x^2/4)^k}{k!(k+1)!}

  Args:
    x: array, real-valued

  Returns:
    array of bessel function values

  See also:
    - :func:`jax.scipy.special.i0`
    - :func:`jax.scipy.special.i0e`
    - :func:`jax.scipy.special.i1e`
  """
  x, = promote_args_inexact("i1", x)
  if not jnp.issubdtype(x.dtype, np.floating):
    raise ValueError(f"Unsupported input type to jax.scipy.special.i1: {x.dtype}")
  return lax_numpy.i1_impl(x)

def _bessel_jn_scan_body_fun(carry, k):
  f0, f1, bs, z = carry
  f = 2.0 * (k + 1.0) * f1 / z - f0

  def true_fn_update_bs(u):
    bs, f = u
    return bs + 2.0 * f

  def false_fn_update_bs(u):
    bs, _ = u
    return bs

  bs = lax.cond(jnp.mod(k, 2) == 0, true_fn_update_bs,
                false_fn_update_bs, operand=(bs, f))

  f0 = f1
  f1 = f
  return (f0, f1, bs, z), f


def _bessel_jn(z: ArrayLike, *, v: int, n_iter: int=50) -> Array:
  f0 = _lax_const(z, 0.0)
  f1 = _lax_const(z, 1E-16)
  f = _lax_const(z, 0.0)
  bs = _lax_const(z, 0.0)

  (_, _, bs, _), j_vals = lax.scan(
      f=_bessel_jn_scan_body_fun, init=(f0, f1, bs, z),
      xs=lax.iota(lax.dtype(z), n_iter+1), reverse=True)

  f = j_vals[0]  # Use the value at the last iteration.
  j_vals = j_vals[:v+1]
  j_vals = j_vals / (bs - f)

  return j_vals


@jit(static_argnames=["v", "n_iter"])
def bessel_jn(z: ArrayLike, *, v: int, n_iter: int=50) -> Array:
  """Bessel function of the first kind of integer order and real argument.

  .. note::

     This function is deprecated as of JAX v0.12.1; use the replacement
     :func:`jax.scipy.special.jn` instead, but note its different API.

  Reference:
  Shanjie Zhang and Jian-Ming Jin. Computation of special functions.
  Wiley-Interscience, 1996.

  Args:
    z: The sampling point(s) at which the Bessel function of the first kind are
      computed.
    v: The order (int) of the Bessel function.
    n_iter: The number of iterations required for updating the function
      values. As a rule of thumb, `n_iter` is the smallest nonnegative integer
      that satisfies the condition
      `int(0.5 * log10(6.28 + n_iter) - n_iter *  log10(1.36 + abs(z) / n_iter)) > 20`.
      Details in `BJNDD` (https://people.sc.fsu.edu/~jburkardt/f77_src/special_functions/special_functions.f)

  Returns:
    An array of shape `(v+1, *z.shape)` containing the values of the Bessel
    function of orders 0, 1, ..., v. The return type matches the type of `z`.

  Raises:
    TypeError if `v` is not integer.
    ValueError if elements of array `z` are not float.
  """
  z = jnp.asarray(z)
  z, = promote_dtypes_inexact(z)
  z_dtype = lax.dtype(z)
  if dtypes.issubdtype(z_dtype, complex):
    raise ValueError("complex input not supported.")

  v = core.concrete_or_error(operator.index, v, 'Argument v of bessel_jn.')
  n_iter = core.concrete_or_error(int, n_iter, 'Argument n_iter of bessel_jn.')

  bessel_jn_fun = partial(_bessel_jn, v=v, n_iter=n_iter)
  for _ in range(z.ndim):
    bessel_jn_fun = vmap(bessel_jn_fun)
  return jnp.moveaxis(bessel_jn_fun(z), -1, 0)


def _gen_recurrence_mask(
    l_max: int, is_normalized: bool, dtype: Any
) -> tuple[Array, Array]:
  """Generates a mask for recurrence relation on the remaining entries.

  The remaining entries are with respect to the diagonal and offdiagonal
  entries.

  Args:
    l_max: see `gen_normalized_legendre`.
    is_normalized: True if the recurrence mask is used by normalized associated
      Legendre functions.

  Returns:
    Arrays representing the mask used by the recurrence relations.
  """

  # Computes all coefficients.
  m_mat, l_mat = jnp.meshgrid(
    jnp.arange(l_max + 1, dtype=dtype),
    jnp.arange(l_max + 1, dtype=dtype),
    indexing='ij')
  if is_normalized:
    c0 = l_mat * l_mat
    c1 = m_mat * m_mat
    c2 = 2.0 * l_mat
    c3 = (l_mat - 1.0) * (l_mat - 1.0)
    d0 = jnp.sqrt((4.0 * c0 - 1.0) / (c0 - c1))
    d1 = jnp.sqrt(((c2 + 1.0) * (c3 - c1)) / ((c2 - 3.0) * (c0 - c1)))
  else:
    d0 = (2.0 * l_mat - 1.0) / (l_mat - m_mat)
    d1 = (l_mat + m_mat - 1.0) / (l_mat - m_mat)

  d0_mask_indices = jnp.triu_indices(l_max + 1, 1)
  d1_mask_indices = jnp.triu_indices(l_max + 1, 2)
  d_zeros = jnp.zeros((l_max + 1, l_max + 1), dtype=dtype)
  d0_mask = d_zeros.at[d0_mask_indices].set(d0[d0_mask_indices])
  d1_mask = d_zeros.at[d1_mask_indices].set(d1[d1_mask_indices])

  # Creates a 3D mask that contains 1s on the diagonal plane and 0s elsewhere.
  # i = jnp.arange(l_max + 1)[:, None, None]
  # j = jnp.arange(l_max + 1)[None, :, None]
  # k = jnp.arange(l_max + 1)[None, None, :]
  i, j, k = jnp.ogrid[:l_max + 1, :l_max + 1, :l_max + 1]
  mask = (i + j - k == 0).astype(dtype)

  d0_mask_3d = jnp_einsum.einsum('jk,ijk->ijk', d0_mask, mask)
  d1_mask_3d = jnp_einsum.einsum('jk,ijk->ijk', d1_mask, mask)

  return (d0_mask_3d, d1_mask_3d)


@jit(static_argnums=(2))
def _gen_derivatives(p: Array,
                     x: Array,
                     is_normalized: bool) -> Array:
  """Generates derivatives of associated Legendre functions of the first kind.

  Args:
    p: The 3D array containing the values of associated Legendre functions; the
      dimensions are in the sequence of order (m), degree (l), and evaluation
      points.
    x: A vector of type `float32` or `float64` containing the sampled points.
    is_normalized: True if the associated Legendre functions are normalized.
  Returns:
    The 3D array representing the derivatives of associated Legendre functions
    of the first kind.
  """

  num_m, num_l, num_x = p.shape

  # p_{l-1}^m.
  p_m_lm1 = jnp.pad(p, ((0, 0), (1, 0), (0, 0)))[:, :num_l, :]

  # p_{l-1}^{m+2}.
  p_mp2_lm1 = jnp.pad(p_m_lm1, ((0, 2), (0, 0), (0, 0)))[2:num_m + 2, :, :]

  # p_{l-1}^{m-2}.
  p_mm2_lm1 = jnp.pad(p_m_lm1, ((2, 0), (0, 0), (0, 0)))[:num_m, :, :]

  # Derivative computation requires negative orders.
  if is_normalized:
    raise NotImplementedError(
        'Negative orders for normalization is not implemented yet.')
  else:
    if num_l > 1:
      l_vec = jnp.arange(1, num_l - 1, dtype=x.dtype)
      p_p1 = p[1, 1:num_l - 1, :]
      coeff = -1.0 / ((l_vec + 1) * l_vec)
      update_p_p1 = jnp_einsum.einsum('i,ij->ij', coeff, p_p1)
      p_mm2_lm1 = p_mm2_lm1.at[1, 2:num_l, :].set(update_p_p1)

    if num_l > 2:
      l_vec = jnp.arange(2, num_l - 1, dtype=x.dtype)
      p_p2 = p[2, 2:num_l - 1, :]
      coeff = 1.0 / ((l_vec + 2) * (l_vec + 1) * l_vec * (l_vec - 1))
      update_p_p2 = jnp_einsum.einsum('i,ij->ij', coeff, p_p2)
      p_mm2_lm1 = p_mm2_lm1.at[0, 3:num_l, :].set(update_p_p2)

  m_mat, l_mat = jnp.meshgrid(
    jnp.arange(num_m, dtype=x.dtype),
    jnp.arange(num_l, dtype=x.dtype),
    indexing='ij')

  coeff_zeros = jnp.zeros((num_m, num_l), dtype=x.dtype)
  upper_0_indices = jnp.triu_indices(num_m, 0, num_l)
  zero_vec = jnp.zeros((num_l,), dtype=x.dtype)

  a0 = -0.5 / (m_mat - 1.0)
  a0_masked = coeff_zeros.at[upper_0_indices].set(a0[upper_0_indices])
  a0_masked = a0_masked.at[1, :].set(zero_vec)

  b0 = l_mat + m_mat
  c0 = a0 * (b0 - 2.0) * (b0 - 1.0)
  c0_masked = coeff_zeros.at[upper_0_indices].set(c0[upper_0_indices])
  c0_masked = c0_masked.at[1, :].set(zero_vec)

  # p_l^{m-1}.
  p_mm1_l = (jnp_einsum.einsum('ij,ijk->ijk', a0_masked, p_m_lm1) +
             jnp_einsum.einsum('ij,ijk->ijk', c0_masked, p_mm2_lm1))

  d0 = -0.5 / (m_mat + 1.0)
  d0_masked = coeff_zeros.at[upper_0_indices].set(d0[upper_0_indices])
  e0 = d0 * b0 * (b0 + 1.0)
  e0_masked = coeff_zeros.at[upper_0_indices].set(e0[upper_0_indices])

  # p_l^{m+1}.
  p_mp1_l = (jnp_einsum.einsum('ij,ijk->ijk', d0_masked, p_mp2_lm1) +
             jnp_einsum.einsum('ij,ijk->ijk', e0_masked, p_m_lm1))

  f0 = b0 * (l_mat - m_mat + 1.0) / 2.0
  f0_masked = coeff_zeros.at[upper_0_indices].set(f0[upper_0_indices])
  p_derivative = jnp_einsum.einsum('ij,ijk->ijk', f0_masked, p_mm1_l) - 0.5 * p_mp1_l

  # Special treatment of the singularity at m = 1.
  if num_m > 1:
    l_vec = jnp.arange(num_l, dtype=p.dtype)
    g0 = jnp_einsum.einsum('i,ij->ij', (l_vec + 1) * l_vec, p[0, :, :])
    if num_l > 2:
      g0 = g0 -  p[2, :, :]
    p_derivative_m0 = jnp_einsum.einsum('j,ij->ij', 0.5 / jnp.sqrt(1 - x * x), g0)
    p_derivative = p_derivative.at[1, :, :].set(p_derivative_m0)
    p_derivative = p_derivative.at[1, 0, :].set(0)

  return p_derivative


@jit(static_argnums=(0, 2))
def _gen_associated_legendre(l_max: int,
                             x: Array,
                             is_normalized: bool) -> Array:
  r"""Computes associated Legendre functions (ALFs) of the first kind.

  The ALFs of the first kind are used in spherical harmonics. The spherical
  harmonic of degree `l` and order `m` can be written as
  `Y_l^m(θ, φ) = N_l^m * P_l^m(cos(θ)) * exp(i m φ)`, where `N_l^m` is the
  normalization factor and θ and φ are the colatitude and longitude,
  respectively. `N_l^m` is chosen in the way that the spherical harmonics form
  a set of orthonormal basis functions of L^2(S^2). For the computational
  efficiency of spherical harmonics transform, the normalization factor is
  used in the computation of the ALFs. In addition, normalizing `P_l^m`
  avoids overflow/underflow and achieves better numerical stability. Three
  recurrence relations are used in the computation.

  Args:
    l_max: The maximum degree of the associated Legendre function. Both the
      degrees and orders are `[0, 1, 2, ..., l_max]`.
    x: A vector of type `float32`, `float64` containing the sampled points in
      spherical coordinates, at which the ALFs are computed; `x` is essentially
      `cos(θ)`. For the numerical integration used by the spherical harmonics
      transforms, `x` contains the quadrature points in the interval of
      `[-1, 1]`. There are several approaches to provide the quadrature points:
      Gauss-Legendre method (`scipy.special.roots_legendre`), Gauss-Chebyshev
      method (`scipy.special.roots_chebyu`), and Driscoll & Healy
      method (Driscoll, James R., and Dennis M. Healy. "Computing Fourier
      transforms and convolutions on the 2-sphere." Advances in applied
      mathematics 15, no. 2 (1994): 202-250.). The Gauss-Legendre quadrature
      points are nearly equal-spaced along θ and provide exact discrete
      orthogonality, (P^m)^T W P_m = I, where `T` represents the transpose
      operation, `W` is a diagonal matrix containing the quadrature weights,
      and `I` is the identity matrix. The Gauss-Chebyshev points are equally
      spaced, which only provide approximate discrete orthogonality. The
      Driscoll & Healy quadrature points are equally spaced and provide the
      exact discrete orthogonality. The number of sampling points is required to
      be twice as the number of frequency points (modes) in the Driscoll & Healy
      approach, which enables FFT and achieves a fast spherical harmonics
      transform.
    is_normalized: True if the associated Legendre functions are normalized.
      With normalization, `N_l^m` is applied such that the spherical harmonics
      form a set of orthonormal basis functions of L^2(S^2).

  Returns:
    The 3D array of shape `(l_max + 1, l_max + 1, len(x))` containing the values
    of the ALFs at `x`; the dimensions in the sequence of order, degree, and
    evaluation points.
  """
  p = jnp.zeros((l_max + 1, l_max + 1, x.shape[0]), dtype=x.dtype)

  a_idx = jnp.arange(1, l_max + 1, dtype=x.dtype)
  b_idx = jnp.arange(l_max, dtype=x.dtype)
  if is_normalized:
    initial_value: ArrayLike = 0.5 / jnp.sqrt(np.pi)  # The initial value p(0,0).
    f_a = jnp.cumprod(-1 * jnp.sqrt(1.0 + 0.5 / a_idx))
    f_b = jnp.sqrt(2.0 * b_idx + 3.0)
  else:
    initial_value = 1.0  # The initial value p(0,0).
    f_a = jnp.cumprod(1.0 - 2.0 * a_idx)
    f_b = 2.0 * b_idx + 1.0

  p = p.at[(0, 0)].set(initial_value)

  # Compute the diagonal entries p(l,l) with recurrence.
  y = jnp.cumprod(
      jnp.broadcast_to(jnp.sqrt(1.0 - x * x), (l_max, x.shape[0])),
      axis=0)
  p_diag = initial_value * jnp_einsum.einsum('i,ij->ij', f_a, y)
  diag_indices = jnp.diag_indices(l_max + 1)
  p = p.at[(diag_indices[0][1:], diag_indices[1][1:])].set(p_diag)

  # Compute the off-diagonal entries with recurrence.
  p_offdiag = jnp_einsum.einsum('ij,ij->ij',
                         jnp_einsum.einsum('i,j->ij', f_b, x),
                         p[jnp.diag_indices(l_max)])
  offdiag_indices = (diag_indices[0][:l_max], diag_indices[1][:l_max] + 1)
  p = p.at[offdiag_indices].set(p_offdiag)

  # Compute the remaining entries with recurrence.
  d0_mask_3d, d1_mask_3d = _gen_recurrence_mask(
      l_max, is_normalized=is_normalized, dtype=x.dtype)

  def body_fun(i, p_val):
    coeff_0 = d0_mask_3d[i]
    coeff_1 = d1_mask_3d[i]
    h = (jnp_einsum.einsum('ij,ijk->ijk',
                    coeff_0,
                    jnp_einsum.einsum(
                        'ijk,k->ijk', jnp.roll(p_val, shift=1, axis=1), x)) -
         jnp_einsum.einsum('ij,ijk->ijk', coeff_1, jnp.roll(p_val, shift=2, axis=1)))
    p_val = p_val + h
    return p_val

  # TODO(jakevdp): use some sort of fixed-point procedure here instead?
  p = p.astype(dtypes.result_type(p, x, d0_mask_3d))
  if l_max > 1:
    p = lax.fori_loop(lower=2, upper=l_max+1, body_fun=body_fun, init_val=p)

  return p


def lpmn(m: int, n: int, z: Array) -> tuple[Array, Array]:
  """The associated Legendre functions (ALFs) of the first kind.

  Args:
    m: The maximum order of the associated Legendre functions.
    n: The maximum degree of the associated Legendre function, often called
      `l` in describing ALFs. Both the degrees and orders are
      `[0, 1, 2, ..., l_max]`, where `l_max` denotes the maximum degree.
    z: A vector of type `float32` or `float64` containing the sampling
      points at which the ALFs are computed.

  Returns:
    A 2-tuple of 3D arrays of shape `(l_max + 1, l_max + 1, len(z))` containing
    the values and derivatives of the associated Legendre functions of the
    first kind. The return type matches the type of `z`.

  Raises:
    TypeError if elements of array `z` are not in (float32, float64).
    ValueError if array `z` is not 1D.
    NotImplementedError if `m!=n`.
  """
  dtype = lax.dtype(z)
  if dtype not in (np.float32, np.float64):
    raise TypeError(
        'z.dtype={} is not supported, see docstring for supported types.'
        .format(dtype))

  if z.ndim != 1:
    raise ValueError('z must be a 1D array.')

  m = core.concrete_or_error(int, m, 'Argument m of lpmn.')
  n = core.concrete_or_error(int, n, 'Argument n of lpmn.')

  if m != n:
    raise NotImplementedError('Computations for m!=n are not yet supported.')

  l_max = n
  is_normalized = False
  p_vals = _gen_associated_legendre(l_max, z, is_normalized)
  p_derivatives = _gen_derivatives(p_vals, z, is_normalized)

  return (p_vals, p_derivatives)


def lpmn_values(m: int, n: int, z: Array, is_normalized: bool) -> Array:
  r"""The associated Legendre functions (ALFs) of the first kind.

  Unlike `lpmn`, this function only computes the values of ALFs.
  The ALFs of the first kind can be used in spherical harmonics. The
  spherical harmonic of degree `l` and order `m` can be written as
  :math:`Y_l^m(\theta, \phi) = N_l^m * P_l^m(\cos \theta) * \exp(i m \phi)`,
  where :math:`N_l^m` is the normalization factor and θ and φ are the
  colatitude and longitude, respectively. :math:`N_l^m` is chosen in the
  way that the spherical harmonics form a set of orthonormal basis function
  of :math:`L^2(S^2)`. Normalizing :math:`P_l^m` avoids overflow/underflow
  and achieves better numerical stability.

  Args:
    m: The maximum order of the associated Legendre functions.
    n: The maximum degree of the associated Legendre function, often called
      `l` in describing ALFs. Both the degrees and orders are
      `[0, 1, 2, ..., l_max]`, where `l_max` denotes the maximum degree.
    z: A vector of type `float32` or `float64` containing the sampling
      points at which the ALFs are computed.
    is_normalized: True if the associated Legendre functions are normalized.
      With normalization, :math:`N_l^m` is applied such that the spherical
      harmonics form a set of orthonormal basis functions of :math:`L^2(S^2)`.

  Returns:
    A 3D array of shape `(l_max + 1, l_max + 1, len(z))` containing
    the values of the associated Legendre functions of the first kind. The
    return type matches the type of `z`.

  Raises:
    TypeError if elements of array `z` are not in (float32, float64).
    ValueError if array `z` is not 1D.
    NotImplementedError if `m!=n`.
  """
  dtype = lax.dtype(z)
  if dtype not in (np.float32, np.float64):
    raise TypeError(
        'z.dtype={} is not supported, see docstring for supported types.'
        .format(dtype))

  if z.ndim != 1:
    raise ValueError('z must be a 1D array.')

  m = core.concrete_or_error(int, m, 'Argument m of lpmn.')
  n = core.concrete_or_error(int, n, 'Argument n of lpmn.')

  if m != n:
    raise NotImplementedError('Computations for m!=n are not yet supported.')

  l_max = n

  return _gen_associated_legendre(l_max, z, is_normalized)


@jit(static_argnums=(4,))
def _sph_harm(n: Array,
              m: Array,
              theta: Array,
              phi: Array,
              n_max: int) -> Array:
  """Computes the spherical harmonics."""

  cos_colatitude = jnp.cos(theta)

  legendre = _gen_associated_legendre(n_max, cos_colatitude, True)
  legendre_val = legendre.at[abs(m), n, jnp.arange(len(n))].get(mode="clip")

  angle = abs(m) * phi
  vandermonde = lax.complex(jnp.cos(angle), jnp.sin(angle))
  harmonics = lax.complex(legendre_val * jnp.real(vandermonde),
                          legendre_val * jnp.imag(vandermonde))

  # Negative order.
  harmonics = jnp.where(m < 0,
                        (-1.0)**abs(m) * jnp.conjugate(harmonics),
                        harmonics)

  return harmonics


def sph_harm_y(n: Array,
               m: Array,
               theta: Array,
               phi: Array,
               diff_n: int | None = None,
               n_max: int | None = None) -> Array:
  r"""Computes the spherical harmonics.

  The JAX version has one extra argument `n_max`, the maximum value in `n`.

  The spherical harmonic of degree `n` and order `m` can be written as
  :math:`Y_n^m(\theta, \phi) = N_n^m * P_n^m(\cos \theta) * \exp(i m \phi)`,
  where :math:`N_n^m = \sqrt{\frac{\left(2n+1\right) \left(n-m\right)!}
  {4 \pi \left(n+m\right)!}}` is the normalization factor and :math:`\theta` and
  :math:`\phi` are the colatitude and longitude, respectively. :math:`N_n^m` is
  chosen in the way that the spherical harmonics form a set of orthonormal basis
  functions of :math:`L^2(S^2)`.

  Args:
    n: The degree of the harmonic; must have `n >= 0`. The standard notation for
      degree in descriptions of spherical harmonics is `l (lower case L)`. We
      use `n` here to be consistent with `scipy.special.sph_harm_y`. Return
      values for `n < 0` are undefined.
    m: The order of the harmonic; must have `|m| <= n`. Return values for
      `|m| > n` are undefined.
    theta: The polar (colatitudinal) coordinate; must be in [0, pi].
    phi: The azimuthal (longitudinal) coordinate; must be in [0, 2*pi].
    diff_n: Unsupported by JAX.
    n_max: The maximum degree `max(n)`. If the supplied `n_max` is not the true
      maximum value of `n`, the results are clipped to `n_max`. For example,
      `sph_harm_y(n=jnp.array([10]), m=jnp.array([2]), theta=theta, phi=phi, n_max=6)`
      actually returns
      `sph_harm_y(n=jnp.array([6]), m=jnp.array([2]), theta=theta, phi=phi, n_max=6)`.
  Returns:
    A 1D array containing the spherical harmonics at (n, m, theta, phi).
  """
  if diff_n is not None:
    raise NotImplementedError(
        "The 'diff_n' argument to jax.scipy.special.sph_harm_y is not supported.")

  if jnp.isscalar(theta):
    theta = jnp.array([theta])

  if n_max is None:
    n_max = np.max(n)
  n_max = core.concrete_or_error(
      int, n_max, 'The `n_max` argument of `jax.scipy.special.sph_harm_y` must '
      'be statically specified to use `sph_harm_y` within JAX transformations.')

  return _sph_harm(n, m, theta, phi, n_max)


# exponential integrals
# these algorithms are ported over from the files ei.c and expn.c in the Cephes mathematical library.
# https://fossies.org/dox/cephes-math-28/ei_8c_source.html
# https://fossies.org/dox/cephes-math-28/expn_8c_source.html


def _expint1(x: Array) -> Array:
  # 0 < x <= 2
  # jnp.piecewise evaluates every branch, so bound x to a safe domain.
  x = jnp.where(
      (x < _lax_const(x, 0.0)) | jnp.isinf(x), _lax_const(x, 1.0), x
  )
  A = np.array([
    -5.350447357812542947283e0,
    2.185049168816613393830e2,
    -4.176572384826693777058e3,
    5.541176756393557601232e4,
    -3.313381331178144034309e5,
    1.592627163384945414220e6,
  ], dtype=x.dtype)
  B = np.array([
    1.0,
    -5.250547959112862969197e1,
    1.259616186786790571525e3,
    -1.756549581973534652631e4,
    1.493062117002725991967e5,
    -7.294949239640527645655e5,
    1.592627163384945429726e6,
  ], dtype=x.dtype)
  f = jnp.polyval(A, x) / jnp.polyval(B, x)
  return x * f + np.euler_gamma + jnp.log(x)


def _eval_expint_k(A: ArrayLike, B: ArrayLike, x: Array) -> Array:
  # helper function for all subsequent intervals
  # jnp.piecewise evaluates every branch, so bound x to a safe domain.
  one = _lax_const(x, 1.0)
  x = jnp.where((x <= _lax_const(x, 0.0)) | jnp.isinf(x), one, x)
  w = one / x
  f = jnp.polyval(A, w) / jnp.polyval(B, w)
  f = w * f + one
  return jnp.exp(x) * w * f


def _expint2(x: Array) -> Array:
  # 2 <= x < 4
  A = np.array([
    1.981808503259689673238e-2,
    -1.271645625984917501326e0,
    -2.088160335681228318920e0,
    2.755544509187936721172e0,
    -4.409507048701600257171e-1,
    4.665623805935891391017e-2,
    -1.545042679673485262580e-3,
    7.059980605299617478514e-5,
  ], dtype=x.dtype)
  B = np.array([
    1.0,
    1.476498670914921440652e0,
    5.629177174822436244827e-1,
    1.699017897879307263248e-1,
    2.291647179034212017463e-2,
    4.450150439728752875043e-3,
    1.727439612206521482874e-4,
    3.953167195549672482304e-5,
  ], dtype=x.dtype)
  return _eval_expint_k(A, B, x)


def _expint3(x: Array) -> Array:
  # 4 <= x <= 8
  A = np.array([
    -1.373215375871208729803e0,
    -7.084559133740838761406e-1,
    1.580806855547941010501e0,
    -2.601500427425622944234e-1,
    2.994674694113713763365e-2,
    -1.038086040188744005513e-3,
    4.371064420753005429514e-5,
    2.141783679522602903795e-6,
  ], dtype=x.dtype)
  B = np.array([
    1.0,
    8.585231423622028380768e-1,
    4.483285822873995129957e-1,
    7.687932158124475434091e-2,
    2.449868241021887685904e-2,
    8.832165941927796567926e-4,
    4.590952299511353531215e-4,
    -4.729848351866523044863e-6,
    2.665195537390710170105e-6,
  ], dtype=x.dtype)
  return _eval_expint_k(A, B, x)


def _expint4(x: Array) -> Array:
  # 8 <= x <= 16
  A = np.array([
    -2.106934601691916512584e0,
    1.732733869664688041885e0,
    -2.423619178935841904839e-1,
    2.322724180937565842585e-2,
    2.372880440493179832059e-4,
    -8.343219561192552752335e-5,
    1.363408795605250394881e-5,
    -3.655412321999253963714e-7,
    1.464941733975961318456e-8,
    6.176407863710360207074e-10,
  ], dtype=x.dtype)
  B = np.array([
    1.0,
    -2.298062239901678075778e-1,
    1.105077041474037862347e-1,
    -1.566542966630792353556e-2,
    2.761106850817352773874e-3,
    -2.089148012284048449115e-4,
    1.708528938807675304186e-5,
    -4.459311796356686423199e-7,
    1.394634930353847498145e-8,
    6.150865933977338354138e-10,
  ], dtype=x.dtype)
  return _eval_expint_k(A, B, x)


def _expint5(x):
  # 16 <= x <= 32
  A = np.array([
    -2.458119367674020323359e-1,
    -1.483382253322077687183e-1,
    7.248291795735551591813e-2,
    -1.348315687380940523823e-2,
    1.342775069788636972294e-3,
    -7.942465637159712264564e-5,
    2.644179518984235952241e-6,
    -4.239473659313765177195e-8,
  ], dtype=x.dtype)
  B = np.array([
    1.0,
    -1.044225908443871106315e-1,
    -2.676453128101402655055e-1,
    9.695000254621984627876e-2,
    -1.601745692712991078208e-2,
    1.496414899205908021882e-3,
    -8.462452563778485013756e-5,
    2.728938403476726394024e-6,
    -4.239462431819542051337e-8,
  ], dtype=x.dtype)
  return _eval_expint_k(A, B, x)


def _expint6(x):
  # 32 <= x <= 64
  A = np.array([
    1.212561118105456670844e-1,
    -5.823133179043894485122e-1,
    2.348887314557016779211e-1,
    -3.040034318113248237280e-2,
    1.510082146865190661777e-3,
    -2.523137095499571377122e-5,
  ], dtype=x.dtype)
  B = np.array([
    1.0,
    -1.002252150365854016662e0,
    2.928709694872224144953e-1,
    -3.337004338674007801307e-2,
    1.560544881127388842819e-3,
    -2.523137093603234562648e-5,
  ], dtype=x.dtype)
  return _eval_expint_k(A, B, x)


def _expint7(x):
  # x > 64
  A = np.array([
    -7.657847078286127362028e-1,
    6.886192415566705051750e-1,
    -2.132598113545206124553e-1,
    3.346107552384193813594e-2,
    -3.076541477344756050249e-3,
    1.747119316454907477380e-4,
    -6.103711682274170530369e-6,
    1.218032765428652199087e-7,
    -1.086076102793290233007e-9,
  ], dtype=x.dtype)
  B = np.array([
    1.0,
    -1.888802868662308731041e0,
    1.066691687211408896850e0,
    -2.751915982306380647738e-1,
    3.930852688233823569726e-2,
    -3.414684558602365085394e-3,
    1.866844370703555398195e-4,
    -6.345146083130515357861e-6,
    1.239754287483206878024e-7,
    -1.086076102793126632978e-9,
  ], dtype=x.dtype)
  return _eval_expint_k(A, B, x)


def _expi_pos(x: Array) -> Array:
  # x >= 0
  _c = _lax_const
  conds = (
      [(_c(x, 0) <= x) & (x <= _c(x, 2))]
      + [(_c(x, 2**i) < x) & (x <= _c(x, 2 ** (i + 1))) for i in range(1, 6)]
      + [jnp.isposinf(x)]
  )
  return jnp.piecewise(
      x,
      conds,
      [
          _expint1,
          _expint2,
          _expint3,
          _expint4,
          _expint5,
          _expint6,
          np.inf,
          _expint7,
      ],
  )

def _expi_neg(x: Array) -> Array:
  # x < 0
  # jnp.piecewise evaluates every branch, so bound x to a safe domain.
  return -exp1(jnp.where(x >= _lax_const(x, 0.0), _lax_const(x, 1.0), -x))

@custom_derivatives.custom_jvp
@jit
def expi(x: ArrayLike) -> Array:
  r"""Exponential integral function.

  JAX implementation of :obj:`scipy.special.expi`

  .. math::

     \mathrm{expi}(x) = \int_{-\infty}^x \frac{e^t}{t} \mathrm{d}t

  Args:
    x: arraylike, real-valued

  Returns:
    array of expi values

  See also:
    - :func:`jax.scipy.special.expn`
    - :func:`jax.scipy.special.exp1`
  """
  x_arr, = promote_args_inexact("expi", x)
  if dtypes.issubdtype(x_arr.dtype, np.complexfloating):
    raise ValueError("expi does not support complex-valued inputs.")
  return jnp.piecewise(x_arr, [x_arr < 0], [_expi_neg, _expi_pos])

@expi.defjvp
@jit
def expi_jvp(primals, tangents):
  (x,) = primals
  (x_dot,) = tangents
  return expi(x), jnp.exp(x) / x * x_dot


@custom_derivatives.custom_jvp
@jit
def sici(x: ArrayLike) -> tuple[Array, Array]:
  r"""Sine and cosine integrals.

  JAX implementation of :obj:`scipy.special.sici`.

  .. math::

    \mathrm{Si}(x) = \int_0^x \frac{\sin t}{t} \, dt

  .. math::

    \mathrm{Ci}(x) = \gamma + \ln(x) + \int_0^x \frac{\cos t - 1}{t} \, dt

  where :math:`\gamma` is the Euler–Mascheroni constant.

  Args:
    x: array-like, real-valued input.

  Returns:
    A tuple of two arrays, each with the same shape as `x`:
      - The first array contains the sine integral values `Si(x)`.
      - The second array contains the cosine integral values `Ci(x)`.

  See also:
    - :func:`jax.numpy.sinc`
  """

  x, = promote_args_inexact("sici", x)

  if dtypes.issubdtype(x.dtype, np.complexfloating):
    raise ValueError(
      f"Argument `x` to sici must be real-valued. Got dtype {x.dtype}."
    )

  x_abs = jnp.abs(x)

  si_series, ci_series = _sici_series(x_abs)
  si_asymp,  ci_asymp  = _sici_asympt(x_abs)
  si_approx, ci_approx  = _sici_approx(x_abs)

  cond1 = x_abs <= 4
  cond2 = (x_abs > 4) & (x_abs <= 1e9)

  si = jnp.select([cond1, cond2], [si_series, si_asymp], si_approx)
  ci = jnp.select([cond1, cond2], [ci_series, ci_asymp], ci_approx)

  si = jnp.sign(x) * si
  ci = jnp.where(isneginf(x), np.nan, ci)

  return si, ci

def _sici_approx(x: Array):
  # sici approximation valid for x >= 1E9
  si = (np.pi / 2) - jnp.cos(x) / x
  ci = jnp.sin(x) / x

  si = jnp.where(isposinf(x), np.pi / 2, si)
  ci = jnp.where(isposinf(x), 0.0, ci)

  return si, ci

def _sici_series(x: Array):
  # sici series valid for x >= 0 and x <= 4
  def si_series(x):
    # Values come from Cephes Implementation used by Scipy https://github.com/jeremybarnes/cephes/blob/60f27df395b8322c2da22c83751a2366b82d50d1/misc/sici.c
    SN = np.array([-8.39167827910303881427E-11,
      4.62591714427012837309E-8,
      -9.75759303843632795789E-6,
      9.76945438170435310816E-4,
      -4.13470316229406538752E-2,
      1.00000000000000000302E0], dtype=x.dtype)
    SD = np.array([ 2.03269266195951942049E-12,
      1.27997891179943299903E-9,
      4.41827842801218905784E-7,
      9.96412122043875552487E-5,
      1.42085239326149893930E-2,
      9.99999999999999996984E-1], dtype=x.dtype)
    t = x * x
    return (x * jnp.polyval(SN, t)) / jnp.polyval(SD, t)

  def ci_series(x):
    # Values come from Cephes Implementation used by Scipy https://github.com/jeremybarnes/cephes/blob/60f27df395b8322c2da22c83751a2366b82d50d1/misc/sici.c
    CN = np.array([ 2.02524002389102268789E-11,
      -1.35249504915790756375E-8,
      3.59325051419993077021E-6,
      -4.74007206873407909465E-4,
      2.89159652607555242092E-2,
      -1.00000000000000000080E0], dtype=x.dtype)
    CD = np.array([ 4.07746040061880559506E-12,
      3.06780997581887812692E-9,
      1.23210355685883423679E-6,
      3.17442024775032769882E-4,
      5.10028056236446052392E-2,
      4.00000000000000000080E0], dtype=x.dtype)
    t = x * x
    return np.euler_gamma + jnp.log(x) + t * jnp.polyval(CN, t) / jnp.polyval(CD, t)

  si = jnp.where(
    x == 0,
    0.0,
    si_series(x)
  )

  ci = jnp.where(
    x == 0,
    -np.inf,
    ci_series(x)
  )

  return si, ci

def _sici_asympt(x: Array):
  # sici asympt valid for x > 4 & x <= 1E9
  s = jnp.sin(x)
  c = jnp.cos(x)
  z = 1.0 / (x * x)

  # Values come from Cephes Implementation used by Scipy https://github.com/jeremybarnes/cephes/blob/60f27df395b8322c2da22c83751a2366b82d50d1/misc/sici.c
  FN4 = np.array([
    4.23612862892216586994E0,
    5.45937717161812843388E0,
    1.62083287701538329132E0,
    1.67006611831323023771E-1,
    6.81020132472518137426E-3,
    1.08936580650328664411E-4,
    5.48900223421373614008E-7,
  ], dtype=x.dtype)
  FD4 = np.array([
    1,
    8.16496634205391016773E0,
    7.30828822505564552187E0,
    1.86792257950184183883E0,
    1.78792052963149907262E-1,
    7.01710668322789753610E-3,
    1.10034357153915731354E-4,
    5.48900252756255700982E-7,
  ], dtype=x.dtype)
  GN4 = np.array([
    8.71001698973114191777E-2,
    6.11379109952219284151E-1,
    3.97180296392337498885E-1,
    7.48527737628469092119E-2,
    5.38868681462177273157E-3,
    1.61999794598934024525E-4,
    1.97963874140963632189E-6,
    7.82579040744090311069E-9,
  ], dtype=x.dtype)
  GD4 = np.array([
    1,
    1.64402202413355338886E0,
    6.66296701268987968381E-1,
    9.88771761277688796203E-2,
    6.22396345441768420760E-3,
    1.73221081474177119497E-4,
    2.02659182086343991969E-6,
    7.82579218933534490868E-9,
  ], dtype=x.dtype)

  FN8 = np.array([
    4.55880873470465315206E-1,
    7.13715274100146711374E-1,
    1.60300158222319456320E-1,
    1.16064229408124407915E-2,
    3.49556442447859055605E-4,
    4.86215430826454749482E-6,
    3.20092790091004902806E-8,
    9.41779576128512936592E-11,
    9.70507110881952024631E-14,
  ], dtype=x.dtype)
  FD8 = np.array([
    1.0,
    9.17463611873684053703E-1,
    1.78685545332074536321E-1,
    1.22253594771971293032E-2,
    3.58696481881851580297E-4,
    4.92435064317881464393E-6,
    3.21956939101046018377E-8,
    9.43720590350276732376E-11,
    9.70507110881952025725E-14,
  ], dtype=x.dtype)
  GN8 = np.array([
    6.97359953443276214934E-1,
    3.30410979305632063225E-1,
    3.84878767649974295920E-2,
    1.71718239052347903558E-3,
    3.48941165502279436777E-5,
    3.47131167084116673800E-7,
    1.70404452782044526189E-9,
    3.85945925430276600453E-12,
    3.14040098946363334640E-15,
  ], dtype=x.dtype)
  GD8 = np.array([
    1.0,
    1.68548898811011640017E0,
    4.87852258695304967486E-1,
    4.67913194259625806320E-2,
    1.90284426674399523638E-3,
    3.68475504442561108162E-5,
    3.57043223443740838771E-7,
    1.72693748966316146736E-9,
    3.87830166023954706752E-12,
    3.14040098946363335242E-15,
  ], dtype=x.dtype)

  f4 = jnp.polyval(FN4, z) / (x * jnp.polyval(FD4, z))
  g4 = z * jnp.polyval(GN4, z) / jnp.polyval(GD4, z)

  f8 = jnp.polyval(FN8, z) / (x * jnp.polyval(FD8, z))
  g8 = z * jnp.polyval(GN8, z) / jnp.polyval(GD8, z)

  mask = x < 8.0
  f = jnp.where(mask, f4, f8)
  g = jnp.where(mask, g4, g8)

  si = (np.pi / 2) - f * c - g * s
  ci = f * s - g * c

  return si, ci

@sici.defjvp
@jit
def sici_jvp(primals, tangents):
  (p,), (t,) = primals, tangents
  primal_out = sici(p)

  sin_term = sinc(p / np.pi)
  cos_term = jnp.cos(p) / p

  tangent_out = (sin_term * t, cos_term * t)
  return primal_out, tangent_out


@jit(inline=Inline.JAX_EARLY)
def cosm1(x: ArrayLike) -> Array:
  r"""Compute ``cos(x) - 1`` accurately for small ``x``.

  JAX implementation of :obj:`scipy.special.cosm1`.

  .. math::

     \mathrm{cosm1}(x) = \cos(x) - 1 = -2 \sin^2\!\left(\frac{x}{2}\right)

  Using the half-angle identity avoids catastrophic cancellation when ``x`` is
  close to zero or near non-zero multiples of :math:`2\pi`.

  Args:
    x: arraylike, real-valued.

  Returns:
    array containing the values of ``cos(x) - 1``.

  Notes:
    ``cosm1`` does not support complex-valued inputs.

  Numerical Precision:
    For accuracy bounds, see :ref:`numerical-accuracy`.

  Examples:
    >>> x = jnp.array([0.0, 1e-4, 1e-8, jnp.pi])
    >>> with jnp.printoptions(precision=4):
    ...   print(jax.scipy.special.cosm1(x))
    [ 0.e+00 -5.e-09 -5.e-17 -2.e+00]

  See also:
    - :func:`jax.numpy.cos`: cosine function
    - :func:`jax.numpy.expm1`: accurate computation of ``exp(x) - 1``
  """
  (x,) = promote_args_inexact("cosm1", x)
  if dtypes.issubdtype(x.dtype, np.complexfloating):
    raise ValueError("cosm1 does not support complex-valued inputs.")
  if dtypes.finfo(x.dtype).bits < 32:
    return _cosm1(x.astype(np.float32)).astype(x.dtype)
  return _cosm1(x)


@custom_derivatives.custom_jvp
def _cosm1(x: Array) -> Array:
  s = lax.sin(lax.mul(_lax_const(x, 0.5), x))
  # Compute (-2 * s) * s rather than -2 * (s * s) so that for |x| near
  # sqrt(2 * tiny), s * s does not flush to zero under FTZ before the factor of
  # 2 brings the result back into the normal range, and to avoid double
  # rounding in the subnormal range when FTZ is disabled.
  res = lax.mul(lax.mul(_lax_const(x, -2.0), s), s)
  # (-2 * s) * s evaluates to -0.0 at x = +-0.0; select +0.0 at exact zero to
  # match cos(+-0.0) - 1 and scipy.special.cosm1 while preserving IEEE-754 -0.0
  # on negative underflow from tiny non-zero x.
  return lax.select(lax.eq(x, _lax_const(x, 0.0)), lax.full_like(x, 0.0), res)


@_cosm1.defjvp
def _cosm1_jvp(primals, tangents):
  (x,), (x_dot,) = primals, tangents
  return _cosm1(x), lax.mul(x_dot, lax.neg(lax.sin(x)))


def _expn1(x: Array, n: Array) -> Array:
  # 0 < x <= 1 and 1 <= n < 5000 (power series expansion, DLMF 8.19.8)
  _c = _lax_const
  MACHEP = dtypes.finfo(x.dtype).eps

  zero = _c(x, 0.0)
  one = _c(x, 1.0)
  in_domain = (x > zero) & (x <= one) & (n >= one) & (n < _c(n, 5000))
  x_safe = jnp.where(in_domain, x, one)
  n_safe = jnp.where(in_domain, n, one)
  psi = -np.euler_gamma - jnp.log(x_safe)
  psi = lax.fori_loop(_c(n, 1), n_safe, lambda i, psi: psi + one / i, psi)
  n1 = jnp.where(n_safe == _c(n, 1), one + one, n_safe)
  init = dict(
    x=x,
    n=n,
    z=-x_safe,
    xk=zero,
    yk=one,
    pk=one - n_safe,
    ans=jnp.where(n_safe == _c(n, 1), zero, one / (one - n1)),
    t=_c(x, np.inf),
  )

  def body(d):
    d["xk"] += one
    d["yk"] *= d["z"] / d["xk"]
    d["pk"] += one
    d["ans"] += jnp.where(d["pk"] != zero, d["yk"] / d["pk"], zero)
    d["t"] = jnp.where(d["ans"] != zero, abs(d["yk"] / d["ans"]), one)
    return d

  def cond(d):
    # jnp.piecewise evaluates every branch, so bound this one to its domain.
    return (
      (d["x"] > zero)
      & (d["x"] <= one)
      & (d["n"] >= one)
      & (d["n"] < _c(d["n"], 5000))
      & (d["t"] > MACHEP)
    )

  d = lax.while_loop(cond, body, init)
  r = n_safe - one
  sign = jnp.where(r % _c(r, 2) == zero, one, -one)
  log_term = sign * jnp.exp(r * jnp.log(x_safe) - gammaln(n_safe)) * psi
  return log_term - d["ans"]


def _expn2(x: Array, n: Array) -> Array:
  # x > 1 and 1 <= n < 5000 (continued fraction, DLMF 8.19.17)
  _c = _lax_const
  BIG = _c(x, 1.44115188075855872e17)
  MACHEP = dtypes.finfo(x.dtype).eps
  MAXLOG = _c(x, np.log(dtypes.finfo(x.dtype).max))
  zero = _c(x, 0.0)
  one = _c(x, 1.0)
  in_domain = (x > one) & (x <= MAXLOG) & (n >= one) & (n < _c(n, 5000))
  x_safe = jnp.where(in_domain, x, one + one)
  n_safe = jnp.where(in_domain, n, one)

  init = dict(
    k=_c(n, 1),
    pkm2=one,
    qkm2=x_safe,
    pkm1=one,
    qkm1=x_safe + n_safe,
    ans=one / (x_safe + n_safe),
    t=_c(x, np.inf),
    r=zero,
    x=x,
    n=n,
  )

  def body(d):
    x = d["x"]
    n = d["n"]
    d["k"] += _c(d["k"], 1)
    k = d["k"]
    odd = k % _c(k, 2) == _c(k, 1)
    yk = jnp.where(odd, one, x)
    xk = jnp.where(odd, n + (k - _c(k, 1)) / _c(k, 2), k / _c(k, 2))
    pk = d["pkm1"] * yk + d["pkm2"] * xk
    qk = d["qkm1"] * yk + d["qkm2"] * xk
    nz = qk != zero
    d["r"] = r = jnp.where(nz, pk / qk, d["r"])
    d["t"] = jnp.where(nz, abs((d["ans"] - r) / r), one)
    d["ans"] = jnp.where(nz, r, d["ans"])
    d["pkm2"] = d["pkm1"]
    d["pkm1"] = pk
    d["qkm2"] = d["qkm1"]
    d["qkm1"] = qk
    is_big = abs(pk) > BIG
    for s in "pq":
      for i in "12":
        key = s + "km" + i
        d[key] = jnp.where(is_big, d[key] / BIG, d[key])
    return d

  def cond(d):
    # jnp.piecewise evaluates every branch, so bound this one to its domain.
    return (
      (d["x"] > one)
      & (d["x"] <= MAXLOG)
      & (d["n"] >= one)
      & (d["n"] < _c(d["n"], 5000))
      & (d["t"] > MACHEP)
    )

  d = lax.while_loop(cond, body, init)
  return d["ans"] * jnp.exp(-x_safe)


def _expn3(x: Array, n: Array) -> Array:
  # n >= 5000 and 0 < x <= MAXLOG
  _c = _lax_const
  zero = _c(x, 0.0)
  one = _c(x, 1.0)
  MAXLOG = _c(x, np.log(dtypes.finfo(x.dtype).max))
  in_domain = (x > zero) & (x <= MAXLOG) & (n >= _c(n, 5000))
  x_safe = jnp.where(in_domain, x, one)
  n_safe = jnp.where(in_domain, n, _c(n, 5000))
  xk = x_safe + n_safe
  lam = x_safe / n_safe
  m = (n_safe / xk) / xk
  ans = lax.polynomial(
      m, [1.0, 1.0, 1.0 - _c(x, 2) * lam, lax.polynomial(lam, [1.0, -8.0, 6.0])]
  )
  return ans * jnp.exp(-x_safe) / xk


def expn(n: ArrayLike, x: ArrayLike) -> Array:
  r"""Generalized exponential integral function.

  JAX implementation of :obj:`scipy.special.expn`.

  .. math::

     \mathrm{expn}(n, x) = E_n(x) = \int_1^\infty\frac{e^{-xt}}{t^n}\mathrm{d}t = x^{n-1}\int_x^\infty\frac{e^{-t}}{t^n}\mathrm{d}t

  Args:
    n: arraylike, non-negative integer-valued (floating-point inputs are
      truncated to integers)
    x: arraylike, real-valued

  Returns:
    array of expn values

  See also:
    - :func:`jax.scipy.special.expi`
    - :func:`jax.scipy.special.exp1`
  """
  n, x = promote_args_inexact("expn", n, x)
  if dtypes.issubdtype(x.dtype, np.complexfloating):
    raise ValueError("expn does not support complex-valued inputs.")
  return _expn(n, x)


@custom_derivatives.custom_jvp
@jnp_vectorize.vectorize
@jit
def _expn(n: Array, x: Array) -> Array:
  _c = _lax_const
  zero = _c(x, 0)
  one = _c(x, 1)
  MAXLOG = _c(x, np.log(dtypes.finfo(x.dtype).max))
  # TODO(jakevdp): mark non-integers as invalid rather than truncating
  n = jnp.floor(n)
  invalid = (
    (n < _c(n, 0)) | (x < zero) | jnp.isnan(n) | jnp.isnan(x) | jnp.isinf(n)
  )
  valid = ~invalid
  conds = [
    invalid,
    valid & (x == zero) & (n < _c(n, 2)),
    valid & (x == zero) & (n >= _c(n, 2)),
    valid & (n == _c(n, 0)) & (x > zero),
    valid & (n > _c(n, 0)) & (x > MAXLOG),
    valid & (n >= _c(n, 5000)) & (x > zero) & (x <= MAXLOG),
    valid & (n > _c(n, 0)) & (n < _c(n, 5000)) & (x > one) & (x <= MAXLOG),
  ]
  n_minus_one = jnp.where(valid & (n >= _c(n, 2)), n - one, one)
  x_safe = jnp.where(valid & (x > zero), x, one)
  vals = [
    np.nan,
    np.inf,
    one / n_minus_one,  # safe denominator for n >= 2; guarded for n < 2
    jnp.exp(-x_safe) / x_safe,
    zero,
    _expn3,
    _expn2,
    _expn1,
  ]
  ret = jnp.piecewise(x, conds, vals, n=n)
  return ret


@_expn.defjvp
@jit
def _expn_jvp(primals, tangents):
  (n, x), (_, x_dot) = primals, tangents
  _c = _lax_const
  zero = _c(x, 0)
  one = _c(x, 1)
  MAXLOG = _c(x, np.log(dtypes.finfo(x.dtype).max))
  n_trunc = jnp.floor(n)
  primal_out = _expn(n_trunc, x)
  invalid = (
    (n_trunc < _c(n_trunc, 0))
    | (x < zero)
    | jnp.isnan(n_trunc)
    | jnp.isnan(x)
    | jnp.isinf(n_trunc)
  )
  x_safe = jnp.where((x > zero) & (x <= MAXLOG), x, one)
  deriv_n0 = jnp.where(
    x == zero,
    _c(x, -np.inf),
    jnp.where(
      x > MAXLOG,
      zero,
      -(x_safe + one) * jnp.exp(-x_safe) / (x_safe * x_safe),
    ),
  )
  n_prev = jnp.where(
    n_trunc >= _c(n_trunc, 1), n_trunc - _c(n_trunc, 1), _c(n_trunc, 0)
  )
  deriv_n_pos = -_expn(n_prev, x)
  deriv = jnp.where(
    invalid,
    _c(x, np.nan),
    jnp.where(n_trunc == _c(n_trunc, 0), deriv_n0, deriv_n_pos),
  )
  return primal_out, lax.mul(x_dot, deriv)


def exp1(x: ArrayLike) -> Array:
  r"""Exponential integral function.

  JAX implementation of :obj:`scipy.special.exp1`

  .. math::

     \mathrm{exp1}(x) = E_1(x) = \int_x^\infty\frac{e^{-t}}{t}\mathrm{d}t


  Args:
    x: arraylike, real-valued

  Returns:
    array of exp1 values

  See also:
    - :func:`jax.scipy.special.expi`
    - :func:`jax.scipy.special.expn`
  """
  x, = promote_args_inexact("exp1", x)
  if dtypes.issubdtype(x.dtype, np.complexfloating):
    raise ValueError("exp1 does not support complex-valued inputs.")
  return expn(1, x)


def _spence_poly(w: Array) -> Array:
  A = jnp.array([4.65128586073990045278E-5,
                  7.31589045238094711071E-3,
                  1.33847639578309018650E-1,
                  8.79691311754530315341E-1,
                  2.71149851196553469920E0,
                  4.25697156008121755724E0,
                  3.29771340985225106936E0,
                  1.00000000000000000126E0,
                  ], dtype=w.dtype)

  B = jnp.array([6.90990488912553276999E-4,
                  2.54043763932544379113E-2,
                  2.82974860602568089943E-1,
                  1.41172597751831069617E0,
                  3.63800533345137075418E0,
                  5.03278880143316990390E0,
                  3.54771340985225096217E0,
                  9.99999999999999998740E-1,
                  ],dtype=w.dtype)

  return -w * jnp.polyval(A, w) / jnp.polyval(B, w)


def _spence_calc(x: Array) -> Array:
  x2_bool = x > 2.0
  x = jnp.piecewise(x, [x2_bool],
                    [lambda x: 1.0 / x, lambda x: x])

  x1_5_bool = x > 1.5
  x_5_bool = x < 0.5
  x2_bool = x2_bool | x1_5_bool

  w = jnp.piecewise(x,
                    [x1_5_bool, x_5_bool],
                    [lambda x: 1.0 / x - 1.0,
                      lambda x: -x,
                      lambda x: x - 1.0])

  y = _spence_poly(w)
  # Guard the logarithm arguments so that branches not selected by the
  # where() calls below do not produce NaNs that poison gradients
  # (e.g. log(1 - x) for 1 < x <= 2).
  x_flag_one = jnp.where(x_5_bool, x, 0.5)
  y_flag_one = (np.pi ** 2 / 6.0
                - jnp.log(x_flag_one) * jnp.log(1.0 - x_flag_one) - y)
  y = jnp.where(x_5_bool, y_flag_one, y)
  x_flag_two = jnp.where(x2_bool, x, 1.0)
  y_flag_two = -0.5 * jnp.log(x_flag_two) ** 2 - y
  return jnp.where(x2_bool, y_flag_two, y)


def _spence(x: Array) -> Array:
  # x == 1 needs no special case: _spence_calc(1) is 0, and routing it
  # through the calculation gives the correct gradient of -1 there.
  return jnp.piecewise(x,
                       [x < 0.0, x == 0.0],
                       [np.nan, np.pi ** 2 / 6, _spence_calc])


def spence(x: Array) -> Array:
  r"""Spence's function, also known as the dilogarithm for real values.

  JAX implementation of :obj:`scipy.special.spence`.

  It is defined to be:

  .. math::

    \mathrm{spence}(x) = \int_1^x \frac{\log(t)}{1 - t}\,\mathrm{d}t

  Unlike the SciPy implementation, this is only defined for non-negative
  real values of `x`. For negative values, `NaN` is returned.

  Args:
    x: An array of type `float32`, `float64`.

  Returns:
    An array with `dtype=x.dtype` containing the computed values of Spence's
    function.

  Raises:
    TypeError: if elements of array `x` are not in (float32, float64).

  Notes:
    There is a different convention which defines Spence's function by the
    integral:

    .. math::

       -\int_0^x \frac{\log(1 - t)}{t}\mathrm{d}t

    This is our spence(1 - x).
  """
  x = jnp.asarray(x)
  dtype = lax.dtype(x)
  if dtype not in (np.float32, np.float64):
    raise TypeError(
      f"x.dtype={dtype} is not supported, see docstring for supported types.")
  return _spence(x)


def bernoulli(n: int) -> Array:
  r"""Generate the Bernoulli numbers :math:`B_0` through :math:`B_n`, inclusive.

  JAX implementation of :func:`scipy.special.bernoulli`.

  Args:
    n: integer, the index of the last Bernoulli number to generate.

  Returns:
    Array containing the Bernoulli numbers :math:`B_0` through :math:`B_n`, inclusive.

  Notes:
    ``bernoulli`` generates numbers using the :math:`B_n^-` convention,
    such that :math:`B_1=-1/2`.
  """
  # Generate Bernoulli numbers using the Chowla and Hartung algorithm.
  n = core.concrete_or_error(operator.index, n, "Argument n of bernoulli")
  if n < 0:
    raise ValueError("n must be a non-negative integer.")
  b10 = jnp.array([1, -1/2, 1/6, 0, -1/30, 0, 1/42, 0, -1/30, 0])
  if n < len(b10):
    return b10[:n + 1]
  bn = jnp.zeros(n + 1).at[:len(b10)].set(b10)
  m = jnp.arange(10, n + 1, 2, dtype=bn.dtype)
  # Starting factor is -2 * 8! / (2 * pi) ** 8 = -315 / pi ** 8.
  q1 = (-315. / np.pi ** 8) * jnp.cumprod(-(m - 1) * m / 4 / np.pi ** 2)
  # For m >= 10, the omitted tail sum_{k=50}^inf k^-m < 49^-9 / 9 < 1e-16.
  k = jnp.arange(2, 50, dtype=bn.dtype)
  q2 = jnp.sum(k[:, None] ** -m[None, :], axis=0)
  return bn.at[10::2].set(q1 * (1 + q2))


@custom_derivatives.custom_jvp
def poch(z: ArrayLike, m: ArrayLike) -> Array:
  r"""The Pochhammer symbol.

  JAX implementation of :obj:`scipy.special.poch`.

  .. math::

     \mathrm{poch}(z, m) = (z)_m = \frac{\Gamma(z + m)}{\Gamma(z)}

  where :math:`\Gamma(z)` is the :func:`~jax.scipy.special.gamma` function.

  Args:
    z: arraylike, real-valued
    m: arraylike, real-valued

  Returns:
    array of Pochhammer values.

  Notes:
    The JAX version supports only real-valued inputs.
  """
  z, m = promote_args_inexact("poch", z, m)
  if dtypes.issubdtype(z.dtype, np.complexfloating):
    raise ValueError("jnp.poch does not support complex-valued inputs.")

  ratio = gamma(z + m) / gamma(z)
  # gamma(z + m) and gamma(z) overflow long before their ratio does (z > 171
  # in float64, z > 35 in float32). When both arguments are positive, use
  # log(gamma(w + k) / gamma(w)) = gammaln(k) - betaln(w, k) with k = |m| and
  # w = min(z, z + m) instead, which keeps full precision for large w.
  k = jnp.abs(m)
  w = jnp.minimum(z, z + m)
  use_log = ~(jnp.isfinite(ratio) & (ratio != 0)) & (w > 0)
  log_ratio = jnp.sign(m) * (gammaln(k) - betaln(w, k))
  ratio = jnp.where(use_log, jnp.exp(log_ratio), ratio)
  return jnp.where(m == 0., jnp.array(1, dtype=z.dtype), ratio)


def _poch_z_derivative(z, m):
  """
  Defined in :
  https://functions.wolfram.com/GammaBetaErf/Pochhammer/20/01/01/
  """

  return (digamma(z + m) - digamma(z)) * poch(z, m)


def _poch_m_derivative(z, m):
  """
  Defined in :
  https://functions.wolfram.com/GammaBetaErf/Pochhammer/20/01/02/
  """

  return digamma(z + m) * poch(z, m)


poch.defjvps(
  lambda z_dot, primal_out, z, m:  _poch_z_derivative(z, m) * z_dot,
  lambda m_dot, primal_out, z, m: _poch_m_derivative(z, m) * m_dot,
)


def _hyp1f1_serie(a, b, x, scale=1):
  """
  Compute the 1F1 hypergeometric function using the taylor expansion
  See Eq. 3.2 and associated method (a) from PEARSON, OLVER & PORTER 2014
  https://doi.org/10.48550/arXiv.1407.7786
  """

  precision = dtypes.finfo(x.dtype).eps

  def body(state):
    serie, k, term = state
    serie += term
    term *= (a + k) / (b + k) * x / (k + 1)
    k += 1

    return serie, k, term

  def cond(state):
    serie, k, term = state

    # The terms may be negligible at first and grow until k ~ |x| - min(b, 0),
    # e.g. when a is close to zero or to a negative integer, unless the series
    # terminates. Multiplying by precision instead of dividing by the sum keeps
    # this false when scale underflows to 0.
    return (k < 250) & ((lax.abs(term) > precision * lax.abs(serie)) |
                        ((term != 0) & (k <= lax.abs(x) - jnp.minimum(b, 0))))

  init = scale, 1, scale * (a / b * x)

  return lax.while_loop(cond, body, init)[0]


def _hyp1f1_asymptotic_serie(p, q, z):
  """
  Compute the series sum_k (p)_k (q)_k / (k! z^k) of the asymptotic expansions
  of 1F1 for large |x|, with z = |x|
  See Eq. 3.8 and simplification for real inputs from PEARSON, OLVER & PORTER 2014
  https://doi.org/10.48550/arXiv.1407.7786
  """

  precision = dtypes.finfo(z.dtype).eps
  # The terms decrease after k_min until k ~ z, and then grow factorially
  k_min = jnp.maximum(lax.abs(p), lax.abs(q))

  def body(state):
    serie, k, term, _ = state
    next_term = term * (p + k) * (q + k) / (k + 1) / z

    return serie + term, k + 1, next_term, term

  def cond(state):
    serie, k, term, last = state

    # The series diverges, so it is truncated at its smallest term
    return ((k < 250) & (lax.abs(term) > precision * lax.abs(serie)) &
            ((k <= k_min) | (lax.abs(term) <= lax.abs(last))))

  term = p * q / z
  one = jnp.ones_like(term)
  init = one, 1, term, one

  return lax.while_loop(cond, body, init)[0]


def _hyp1f1_asymptotic_serie_derivatives(p, q, z):
  """
  Compute the series of _hyp1f1_asymptotic_serie and its derivatives with
  respect to p and q, by differentiating the recurrence between its terms
  """

  precision = dtypes.finfo(z.dtype).eps
  k_min = jnp.maximum(lax.abs(p), lax.abs(q))

  def body(state):
    serie, serie_p, serie_q, k, term, term_p, term_q, _ = state
    ratio = (p + k) * (q + k) / (k + 1) / z
    next_p = term_p * ratio + term * (q + k) / (k + 1) / z
    next_q = term_q * ratio + term * (p + k) / (k + 1) / z
    size = lax.abs(term) + lax.abs(term_p) + lax.abs(term_q)

    return (serie + term, serie_p + term_p, serie_q + term_q, k + 1,
            term * ratio, next_p, next_q, size)

  def cond(state):
    serie, serie_p, serie_q, k, term, term_p, term_q, last = state
    size = lax.abs(term) + lax.abs(term_p) + lax.abs(term_q)
    converging = ((lax.abs(term) > precision * lax.abs(serie)) |
                  (lax.abs(term_p) > precision * lax.abs(serie_p)) |
                  (lax.abs(term_q) > precision * lax.abs(serie_q)))

    # Truncated where the terms of the three series together are smallest.
    # The derivatives do not vanish where the series terminates.
    return (k < 250) & converging & ((k <= k_min) | (size <= last))

  term = p * q / z
  zero = jnp.zeros_like(term)
  init = 1 + zero, zero, zero, 1, term, q / z, p / z, 1 + zero
  serie, serie_p, serie_q = lax.while_loop(cond, body, init)[:3]

  return serie, serie_p, serie_q


def _hyp1f1_exp(x, log_rest):
  """
  Compute exp(x + log_rest) for large x, as exp(x) exp(log_rest) while exp(x) is
  finite, so that x is not rounded, and otherwise as exp(x - s) exp(s + log_rest),
  which does not overflow unless the result does
  """

  log_max = _lax_const(x, math.log(dtypes.finfo(x.dtype).max) - 1)
  s = jnp.maximum(x - log_max, 0)

  return lax.exp(x - s) * lax.exp(s + log_rest)


def _hyp1f1_asymptotic(a, b, x):
  """
  Compute the 1F1 hypergeometric function using asymptotic expansion
  Gamma(b) / Gamma(a) exp(x) x^(a - b) sum_k (b - a)_k (1 - a)_k / (k! x^k),
  with the gamma functions and the power combined in log space
  See Eq. 3.8 and simplification for real inputs from PEARSON, OLVER & PORTER 2014
  https://doi.org/10.48550/arXiv.1407.7786
  """

  serie = _hyp1f1_asymptotic_serie(b - a, 1 - a, x)
  log_rest = gammaln(b) - gammaln(a) + (a - b) * lax.log(x)

  return gammasgn(b) * gammasgn(a) * _hyp1f1_exp(x, log_rest) * serie


def _hyp1f1_negative(a, b, x):
  """
  Compute the 1F1 hypergeometric function for x < 0 using Kummer's
  transformation 1F1(a, b, x) = exp(x) 1F1(b - a, b, -x)
  https://dlmf.nist.gov/13.2.E39
  """

  def serie(a, b, x):
    # exp(x) is applied in two halves, so that the series does not overflow
    scale = lax.exp(x / 2)
    return scale * _hyp1f1_serie(b - a, b, -x, scale)

  def asymptotic(a, b, x):
    # exp(x) cancels with the exp(-x) of the expansion of 1F1(b - a, b, -x),
    # which leaves Gamma(b) / Gamma(b - a) (-x)^(-a) times the series
    serie = _hyp1f1_asymptotic_serie(a, 1 + a - b, -x)
    log_prefactor = gammaln(b) - gammaln(b - a) - a * lax.log(-x)
    return gammasgn(b) * gammasgn(b - a) * lax.exp(log_prefactor) * serie

  # The series of 1F1(b - a, b, -x) terminates if b - a is a non-positive
  # integer, while the asymptotic expansion vanishes.
  terminates = (b - a <= 0) & (b - a == lax.floor(b - a))

  return lax.cond((x > -100) | terminates, serie, asymptotic, a, b, x)


def _hyp1f1_serie_derivatives(a, b, x, scale=1):
  """
  Compute the derivatives of the taylor expansion of 1F1 with respect to a and
  b, by differentiating the recurrence between its terms
  """

  precision = dtypes.finfo(x.dtype).eps

  def body(state):
    serie_a, serie_b, k, term, term_a, term_b = state
    ratio = (a + k) / (b + k) * x / (k + 1)
    # Once the terms vanish, possibly before b + k reaches 0 for a negative
    # integer b, so do their derivatives with respect to b, but not those with
    # respect to a.
    vanishes = term == 0
    term_a = term_a * ratio + jnp.where(vanishes, 0, term / (b + k) * x / (k + 1))
    term_b = jnp.where(vanishes, 0, (term_b - term / (b + k)) * ratio)
    term = jnp.where(vanishes, 0, term * ratio)
    k += 1

    return serie_a + term_a, serie_b + term_b, k, term, term_a, term_b

  def cond(state):
    serie_a, serie_b, k, term, term_a, term_b = state

    return (k < 250) & ((lax.abs(term_a) > precision * lax.abs(serie_a)) |
                        (lax.abs(term_b) > precision * lax.abs(serie_b)) |
                        (((term != 0) | (term_a != 0)) &
                         (k <= lax.abs(x) - jnp.minimum(b, 0))))

  term_a = scale * x / b
  term_b = -term_a * (a / b)
  init = term_a, term_b, 1, scale * (a / b * x), term_a, term_b

  return lax.while_loop(cond, body, init)[:2]


def _hyp1f1_kummer_serie_derivatives(a, b, x, scale):
  """
  Compute the derivatives of the taylor expansion of 1F1(b - a, b, -x) with
  respect to a and b, for x < 0. Differentiating the recurrence between its
  terms for a fixed a, rather than adding the derivatives with respect to its
  two parameters, avoids their cancellation when a is small.
  """

  precision = dtypes.finfo(x.dtype).eps
  z = -x

  def body(state):
    serie_a, serie_b, k, term, term_a, term_b = state
    ratio = (b - a + k) / (b + k) * z / (k + 1)
    step = term / (b + k) * z / (k + 1)
    term_a = term_a * ratio - step
    term_b = term_b * ratio + step * a / (b + k)
    term *= ratio
    k += 1

    return serie_a + term_a, serie_b + term_b, k, term, term_a, term_b

  def cond(state):
    serie_a, serie_b, k, term, term_a, term_b = state

    return (k < 250) & ((lax.abs(term_a) > precision * lax.abs(serie_a)) |
                        (lax.abs(term_b) > precision * lax.abs(serie_b)) |
                        (((term != 0) | (term_a != 0)) &
                         (k <= z - jnp.minimum(b, 0))))

  term_a = -scale * z / b
  term_b = -term_a * (a / b)
  init = term_a, term_b, 1, scale * ((b - a) / b * z), term_a, term_b

  return lax.while_loop(cond, body, init)[:2]


def _gamma_pole_sign(z):
  """
  Compute (-1)^n for z = -n, the sign of the derivative (-1)^n n! of 1 / Gamma(z)
  at its zeros
  """

  return jnp.where(lax.rem(z, _lax_const(z, 2)) == 0, _lax_const(z, 1),
                   _lax_const(z, -1))


def _hyp1f1_asymptotic_derivatives(a, b, x):
  """
  Compute the derivatives of 1F1 with respect to a and b for large positive x,
  from the asymptotic expansion of _hyp1f1_asymptotic. If a is a non-positive
  integer, 1 / Gamma(a) vanishes and the derivative with respect to b is that
  of the polynomial 1F1(a, b, x), which the expansion does not include.
  """

  serie, serie_p, serie_q = _hyp1f1_asymptotic_serie_derivatives(
      b - a, 1 - a, x)
  serie_a = -serie_p - serie_q
  serie_b = serie_p
  log_x = lax.log(x)
  log_rest = gammaln(b) + (a - b) * log_x

  pole = (a <= 0) & (a == lax.floor(a))
  safe_a = jnp.where(pole, _lax_const(a, 0.5), a)
  scale = gammasgn(b) * gammasgn(safe_a) * _hyp1f1_exp(
      x, log_rest - gammaln(safe_a))
  derivative_a = scale * ((log_x - digamma(safe_a)) * serie + serie_a)
  derivative_b = scale * ((digamma(b) - log_x) * serie + serie_b)

  # At a = -n, d/da 1 / Gamma(a) = (-1)^n n!
  pole_derivative_a = gammasgn(b) * _gamma_pole_sign(a) * _hyp1f1_exp(
      x, log_rest + gammaln(1 - a)) * serie

  return (jnp.where(pole, pole_derivative_a, derivative_a),
          jnp.where(pole, _lax_const(b, 0), derivative_b))


def _digamma_difference(b, a):
  """
  Compute digamma(b) - digamma(b - a), from its Taylor series in a if a is small
  compared to b, where the difference cancels
  """

  eps = dtypes.finfo(b.dtype).eps
  small = (b > 0) & (lax.abs(a) < eps ** (1 / 3) * b)
  safe_a = jnp.where(small, a, _lax_const(a, 0))
  safe_b = jnp.where(small, b, _lax_const(b, 1))
  # The terms decrease like (a / b)^n, so the remainder is below eps
  serie = safe_a * (polygamma(1, safe_b) - safe_a / 2 * (
      polygamma(2, safe_b) - safe_a / 3 * polygamma(3, safe_b)))

  return jnp.where(small, serie, digamma(b) - digamma(b - a))


def _hyp1f1_negative_asymptotic_derivatives(a, b, x):
  """
  Compute the derivatives of 1F1 with respect to a and b for large negative x,
  from the asymptotic expansion of _hyp1f1_negative,
  Gamma(b) / Gamma(b - a) (-x)^(-a) sum_k (a)_k (1 + a - b)_k / (k! (-x)^k).
  Differentiating it with respect to a and b directly, rather than through
  Kummer's transformation, avoids the cancellation of log(-x) in d/db.
  """

  z = -x
  serie, serie_p, serie_q = _hyp1f1_asymptotic_serie_derivatives(
      a, 1 + a - b, z)
  serie_a = serie_p + serie_q
  serie_b = -serie_q
  log_z = lax.log(z)
  log_prefactor = gammaln(b) - a * log_z

  c = b - a
  pole = (c <= 0) & (c == lax.floor(c))
  safe_c = jnp.where(pole, _lax_const(c, 0.5), c)
  scale = gammasgn(b) * gammasgn(safe_c) * lax.exp(
      log_prefactor - gammaln(safe_c))
  derivative_a = scale * ((digamma(safe_c) - log_z) * serie + serie_a)
  derivative_b = scale * (_digamma_difference(b, a) * serie + serie_b)

  # At b - a = -n, d/dc 1 / Gamma(c) = (-1)^n n!
  pole_derivative = gammasgn(b) * _gamma_pole_sign(c) * lax.exp(
      log_prefactor + gammaln(1 - c)) * serie

  return (jnp.where(pole, -pole_derivative, derivative_a),
          jnp.where(pole, pole_derivative, derivative_b))


@jit
@jnp_vectorize.vectorize
def _hyp1f1_derivatives(a, b, x):
  """
  Compute the derivatives of 1F1 with respect to a and b, following the same
  branches as hyp1f1. For x < 0, they are the derivatives of Kummer's
  transformation exp(x) 1F1(b - a, b, -x) for a fixed x.
  """

  def positive(a, b, x):
    return lax.cond(x < 100, _hyp1f1_serie_derivatives,
                    _hyp1f1_asymptotic_derivatives, a, b, x)

  def negative(a, b, x):
    def serie(a, b, x):
      scale = lax.exp(x / 2)
      derivative_a, derivative_b = _hyp1f1_kummer_serie_derivatives(
          a, b, x, scale)
      return scale * derivative_a, scale * derivative_b

    return lax.cond(x > -100, serie, _hyp1f1_negative_asymptotic_derivatives,
                    a, b, x)

  derivative_a, derivative_b = lax.cond(x < 0, negative, positive, a, b, x)

  # If a is a non-positive integer, 1F1(a, b, x) is a polynomial for any x, and
  # its derivative with respect to b is that of the terminating series.
  terminates = (a <= 0) & (a == lax.floor(a))
  polynomial_derivative_b = lambda a, b, x: _hyp1f1_serie_derivatives(a, b, x)[1]
  derivative_b = lax.cond(terminates & ((x < 0) | (x >= 100)),
                          polynomial_derivative_b,
                          lambda a, b, x: derivative_b, a, b, x)

  return derivative_a, derivative_b


def _hyp1f1_x_derivative(a, b, x):
  """
  Define it as a series using:
  https://functions.wolfram.com/HypergeometricFunctions/Hypergeometric1F1/20/01/04/
  """

  return a / b * _hyp1f1(a + 1, b + 1, x)


@custom_derivatives.custom_jvp
@jit
@jnp_vectorize.vectorize
def _hyp1f1(a: Array, b: Array, x: Array) -> Array:
  # This is backed by https://doi.org/10.48550/arXiv.1407.7786
  # There is room for improvement in the implementation using recursion to
  # evaluate lower values of hyp1f1 when a or b or both are > 60-80
  def positive(a, b, x):
    return lax.cond(x < 100, _hyp1f1_serie, _hyp1f1_asymptotic, a, b, x)

  def nonterminating(a, b, x):
    return lax.cond(x < 0, _hyp1f1_negative, positive, a, b, x)

  # If a is a non-positive integer, the series terminates for any x, while the
  # asymptotic expansion for x >= 100 divides by gamma(a), which has a pole
  # there, and Kummer's transformation for x < 0 does not hold if b is also a
  # negative integer.
  terminates = (a <= 0) & (a == lax.floor(a))
  result = lax.cond(terminates, _hyp1f1_serie, nonterminating, a, b, x)
  index = ((a == 0).astype(np.int32)
           + ((a == b) & (a != 0)).astype(np.int32) * 2
           + ((b == 0) & (a != 0)).astype(np.int32) * 3)

  return lax.select_n(index,
                      result,
                      jnp.array(1, dtype=x.dtype),
                      jnp.exp(x),
                      jnp.array(np.inf, dtype=x.dtype))


@partial(_hyp1f1.defjvp, symbolic_zeros=True)
def _hyp1f1_jvp(primals, tangents):
  (a, b, x), (a_dot, b_dot, x_dot) = primals, tangents
  primal_out = _hyp1f1(a, b, x)
  a_zero = type(a_dot) is custom_derivatives.SymbolicZero
  b_zero = type(b_dot) is custom_derivatives.SymbolicZero
  terms = []
  # The derivatives with respect to a and b come from the same series, so they
  # are computed together.
  if not (a_zero and b_zero):
    derivative_a, derivative_b = _hyp1f1_derivatives(a, b, x)
    if not a_zero:
      terms.append(derivative_a * a_dot)
    if not b_zero:
      terms.append(derivative_b * b_dot)
  if type(x_dot) is not custom_derivatives.SymbolicZero:
    terms.append(_hyp1f1_x_derivative(a, b, x) * x_dot)
  if not terms:
    return primal_out, jnp.zeros_like(primal_out)
  tangent_out = terms[0]
  for term in terms[1:]:
    tangent_out = tangent_out + term
  return primal_out, tangent_out


def hyp1f1(a: ArrayLike, b: ArrayLike, x: ArrayLike) -> Array:
  r"""The 1F1 hypergeometric function.

  JAX implementation of :obj:`scipy.special.hyp1f1`.

  .. math::

     \mathrm{hyp1f1}(a, b, x) = {}_1F_1(a; b; x) = \sum_{k=0}^\infty \frac{(a)_k}{(b)_k}\frac{x^k}{k!}

  where :math:`(\cdot)_k` is the Pochhammer symbol (refer to :func:`~jax.scipy.special.poch`).

  The JAX version only accepts real inputs. Negative values of ``x`` are
  evaluated through Kummer's transformation
  :math:`{}_1F_1(a; b; x) = e^x {}_1F_1(b - a; b; -x)`, unless ``a`` is a
  non-positive integer and the series terminates. Values of ``a``, ``b``,
  and ``x``, leading to high values of 1F1 may lead to erroneous results;
  consider enabling double precision in this case. The convention for
  ``a = b = 0`` is ``1``, unlike in scipy's implementation.

  Args:
    a: arraylike, real-valued
    b: arraylike, real-valued
    x: arraylike, real-valued

  Returns:
    array of 1F1 values.
  """
  a, b, x = promote_args_inexact('hyp1f1', a, b, x)
  if dtypes.issubdtype(x.dtype, np.complexfloating):
    raise ValueError("hyp1f1 does not support complex-valued inputs.")
  return _hyp1f1(a, b, x)


def _hyp2f1_terminal(a, b, c, x, enabled=True):
  """
  The Taylor series representation of the 2F1 hypergeometric function
  terminates when either a or b is a non-positive integer. See Eq. 4.1 and
  Taylor Series Method (a) from PEARSON, OLVER & PORTER 2014
  https://doi.org/10.48550/arXiv.1407.7786

  ``enabled`` says whether this branch is the one actually selected. The caller
  evaluates every branch, so the loop runs zero iterations when it is False.
  """
  # Ensure that between a and b, the negative integer parameter with the greater
  # absolute value - that still has a magnitude less than the absolute value of
  # c if c is non-positive - is used for the upper limit in the loop.
  eps = dtypes.finfo(x.dtype).eps * 50
  ib = jnp.round(b)
  mask = jnp.logical_and(
      b < a,
      jnp.logical_and(
        jnp.abs(b - ib) < eps,
        jnp.logical_not(
          jnp.logical_and(
            c % 1 == 0,
            jnp.logical_and(
              c <= 0,
              c > b
            )
          )
        )
      )
    )
  orig_a = a
  a = jnp.where(mask, b, a)
  b = jnp.where(mask, orig_a, b)

  a = jnp.abs(a)

  def body(i, state):
    serie, term = state
    # The loop index is an integer: a floating-point index stops advancing
    # once it exceeds the largest integer the dtype counts exactly.
    i = i.astype(x.dtype)

    term *= -(a - i + 1) / (c + i - 1) * (b + i - 1) / i * x
    serie += term

    return serie, term

  init = (jnp.array(1, dtype=x.dtype), jnp.array(1, dtype=x.dtype))

  # The trip count must fit in int32 with room for the +1 below; a longer
  # series is not computed (NaN) rather than wrapping around to zero terms.
  # The comparison is False for a NaN or infinite a as well. It is done in
  # float32, which holds 2**31 exactly and every float16/bfloat16 value.
  fits = a.astype(np.float32) < 2.0 ** 31
  upper = jnp.where(enabled & fits, jnp.round(a), 0).astype(jnp.int32)
  serie = lax.fori_loop(jnp.array(1, dtype=jnp.int32),
                        upper + 1,
                        body,
                        init)[0]
  return jnp.where(enabled & ~fits, np.nan, serie)


def _hyp2f1_serie(a, b, c, x):
  """
  Compute the 2F1 hypergeometric function using the Taylor expansion.
  See Eq. 4.1 from PEARSON, OLVER & PORTER 2014
  https://doi.org/10.48550/arXiv.1407.7786
  """
  rtol = dtypes.finfo(x.dtype).eps

  def body(state):
    serie, k, term = state

    serie += term
    term *= (a + k - 1) * (b + k - 1) / (c + k - 1) / k * x
    k += 1

    return serie, k, term

  def cond(state):
    serie, k, term = state

    return (k < 250) & (lax.abs(term) > rtol * lax.abs(serie))

  init = (jnp.array(0, dtype=x.dtype),
          jnp.array(1, dtype=x.dtype),
          jnp.array(1, dtype=x.dtype))

  return lax.while_loop(cond, body, init)[0]


def _hyp2f1_terminal_or_serie(a, b, c, x, log_gamma_ratio, sgn_gamma_ratio,
                              enabled=True):
  """
  Check for recurrence relations along with whether or not the series
  terminates. True recursion is not possible; however, the recurrence
  relation may still be approximated.
  See 4.6.1. Recurrence Relations from PEARSON, OLVER & PORTER 2014
  https://doi.org/10.48550/arXiv.1407.7786

  ``enabled`` says whether the caller actually uses this result; when it is
  False the finite loops of the selected branch run zero iterations.
  """
  eps = dtypes.finfo(x.dtype).eps * 50

  d = c - a - b

  ia = jnp.round(a)
  ib = jnp.round(b)
  id = jnp.round(d)

  neg_int_a = jnp.logical_and(a <= 0, jnp.abs(a - ia) < eps)
  neg_int_b = jnp.logical_and(b <= 0, jnp.abs(b - ib) < eps)
  neg_int_a_or_b = jnp.logical_or(neg_int_a, neg_int_b)
  not_neg_int_a_or_b = jnp.logical_not(neg_int_a_or_b)

  index = jnp.where(jnp.logical_and(x > 0.9, not_neg_int_a_or_b),
        jnp.where(jnp.abs(d - id) >= eps, 0, 1),
        jnp.where(neg_int_a_or_b, 2, 0))

  return lax.select_n(index,
                      _hyp2f1_serie(a, b, c, x),
                      _hyp2f1_digamma_transform(
                          a, b, c, x, log_gamma_ratio, sgn_gamma_ratio,
                          enabled=enabled & (index == 1)
                      ),
                      _hyp2f1_terminal(a, b, c, x,
                                       enabled=enabled & (index == 2)))


def _hyp2f1_digamma_transform(a, b, c, x, log_gamma_ratio, sgn_gamma_ratio,
                              enabled=True):
  """
  Digamma transformation of the 2F1 hypergeometric function.
  See AMS55 #15.3.10, #15.3.11, #15.3.12

  ``enabled`` says whether this branch is the one actually selected. The caller
  evaluates every branch, so the finite sum runs zero iterations when it is
  False (its length is |round(c - a - b)|, about 2**31 for an infinite ``a``).
  """
  rtol = dtypes.finfo(x.dtype).eps

  d = c - a - b
  s = 1 - x
  rd = jnp.round(d)

  zero = _lax_const(x, 0)
  one = _lax_const(x, 1)
  e = jnp.where(rd >= 0, d, -d)
  d1 = jnp.where(rd >= 0, d, zero)
  d2 = jnp.where(rd >= 0, zero, d)
  ard = jnp.where(rd >= 0, rd, -rd).astype('int32')

  s_safe = jnp.where(s > 0, s, one)
  ax = jnp.log(s_safe)
  psi_1 = _lax_const(x, -np.euler_gamma)

  # Accumulate the finite sum in 15.3.11/15.3.12 along with the integer
  # Pochhammer shifts (a + d2)_m * (b + d2)_m, m! = Gamma(e + 1) in log-space,
  # and the harmonic shift sum_{t=0}^{m-1} 1 / (e - t) for digamma(1 + e).
  def for_body(i, state):
    t, p, y1, log_poch_ab, sgn_poch_ab, log_fact_e, harm_e = state
    y1 = y1 + p
    at = a + d2 + t
    bt = b + d2 + t
    ab_t = at * bt
    log_poch_ab = log_poch_ab + jnp.log(jnp.where(ab_t == 0, one, jnp.abs(ab_t)))
    sgn_poch_ab = jnp.where(
        ab_t == 0, zero, jnp.where(ab_t < 0, -sgn_poch_ab, sgn_poch_ab)
    )
    et = e - t
    log_fact_e = log_fact_e + jnp.log(et)
    harm_e = harm_e + 1.0 / et
    r = 1.0 - e + t
    t_next = t + 1.0
    keep_going = i + 1 < ard
    denom = jnp.where(keep_going, r * t_next, one)
    p = jnp.where(keep_going, p * s * ab_t / denom, p)
    return t_next, p, y1, log_poch_ab, sgn_poch_ab, log_fact_e, harm_e

  _, _, y1, log_poch_ab, sgn_poch_ab, log_fact_e, harm_e = lax.fori_loop(
      0, jnp.where(enabled, ard, 0), for_body,
      (zero, one, zero, zero, one, zero, zero)
  )

  def _digamma_and_next(z):
    need_shift = (z > -0.5) & (z < 1.0)
    psi_eval = digamma(jnp.where(need_shift, z + 1.0, z))
    inv_z = 1.0 / jnp.where(z == 0, one, z)
    return (
        jnp.where(need_shift, psi_eval - inv_z, psi_eval),
        jnp.where(need_shift, psi_eval, psi_eval + inv_z),
    )

  de = e - jnp.abs(rd)
  psi_a1, psi_a1_next = _digamma_and_next(a + d1)
  psi_b1, psi_b1_next = _digamma_and_next(b + d1)
  psi_1pe = psi_1 + _lax_const(x, (np.pi ** 2) / 6) * de + harm_e
  y = psi_1 + psi_1pe - psi_a1 - psi_b1 - ax
  p = (a + d1) * (b + d1) * s / (e + 1.0)

  def cond(state):
    t, _, q, y, _, _, _, _ = state
    return jnp.logical_and(t < 250, jnp.abs(q) >= rtol * jnp.abs(y))

  def body(state):
    t, p, _, y, psi_1t, psi_et, psi_at, psi_bt = state
    r = psi_1t + psi_et - psi_at - psi_bt - ax
    q = p * r
    y = y + q
    at = a + d1 + t
    bt = b + d1 + t
    t1 = t + 1.0
    t1e = t1 + e
    p = p * (s * at / t1)
    p = p * (bt / t1e)
    psi_1t = psi_1t + 1.0 / t1
    psi_et = psi_et + 1.0 / t1e
    psi_at = psi_at + 1.0 / jnp.where(at == 0, one, at)
    psi_bt = psi_bt + 1.0 / jnp.where(bt == 0, one, bt)
    return t1, p, q, y, psi_1t, psi_et, psi_at, psi_bt

  init = (
      one,
      p,
      y,
      y,
      psi_1 + 1.0,
      psi_1pe + 1.0 / (1.0 + e),
      psi_a1_next,
      psi_b1_next,
  )
  _, _, _, y, _, _, _, _ = lax.while_loop(cond, body, init)

  log_ge1 = log_fact_e + psi_1 * de
  log_poch_corr = (psi_a1 + psi_b1) * (d - rd)

  log_y_scale = (
      log_gamma_ratio - log_ge1
      + jnp.where(rd < 0, log_poch_ab - log_poch_corr, zero)
  )
  sgn_y = jnp.where(rd < 0, sgn_gamma_ratio * sgn_poch_ab, sgn_gamma_ratio)
  sgn_y = jnp.where((ard & 1) != 0, -sgn_y, sgn_y)
  y = y * sgn_y * jnp.exp(log_y_scale)

  log_ge = log_ge1 - jnp.log(jnp.where(rd == 0, one, e))
  log_y1_scale = (
      log_gamma_ratio + log_ge
      - jnp.where(rd > 0, log_poch_ab + log_poch_corr, zero)
  )
  sgn_y1 = jnp.where(rd > 0, sgn_gamma_ratio * sgn_poch_ab, sgn_gamma_ratio)
  y1 = y1 * sgn_y1 * jnp.exp(log_y1_scale)

  q = s_safe ** rd
  res_nonzero_rd = jnp.where(rd > 0, y * q + y1, y + y1 * q)

  return jnp.where(rd == 0, y, res_nonzero_rd)


@jit
@jnp_vectorize.vectorize
def _hyp2f1_param_derivative(a, b, c, x, which):
  """Computes the parameter-derivative series for 2F1 at parameter ``which``.

  Evaluates ``sum_{k=1}^inf ((a)_k (b)_k / (c)_k) (x^k / k!) H_k(p)`` where
  ``H_k(p) = sum_{j=0}^{k-1} 1 / (p + j) = digamma(p + k) - digamma(p)`` and
  ``p`` is ``a``, ``b``, or ``c`` for ``which`` in ``{0, 1, 2}``. Selecting
  ``p`` inside a single ``@jit`` helper keeps the input signature identical
  across ``a``, ``b``, and ``c`` even when arguments have mixed broadcast
  shapes.
  """
  p = lax.select_n(which, a, b, c)
  precision = dtypes.finfo(x.dtype).eps

  def body(state):
    serie, k, term, h = state
    serie += term * h
    term *= (a + k) * (b + k) / (c + k) / (k + 1) * x
    h += 1 / (p + k)
    k += 1

    return serie, k, term, h

  def cond(state):
    serie, k, term, _ = state

    return (k < 250) & (lax.abs(term) / lax.abs(serie) > precision)

  term = a * b / c * x
  h = 1 / p
  serie = jnp.zeros((), dtype=dtypes.result_type(term, h))
  init = serie, 1, term, h

  return lax.while_loop(cond, body, init)[0]


def _hyp2f1_a_derivative(a, b, c, x):
  """
  Define it as a series using:
  https://functions.wolfram.com/HypergeometricFunctions/Hypergeometric2F1/20/01/01/
  """

  return _hyp2f1_param_derivative(a, b, c, x, jnp.int32(0))


def _hyp2f1_b_derivative(a, b, c, x):
  """
  Define it as a series using:
  https://functions.wolfram.com/HypergeometricFunctions/Hypergeometric2F1/20/01/02/
  """

  return _hyp2f1_param_derivative(a, b, c, x, jnp.int32(1))


def _hyp2f1_c_derivative(a, b, c, x):
  """
  Define it as a series using:
  https://functions.wolfram.com/HypergeometricFunctions/Hypergeometric2F1/20/01/03/
  """

  return -_hyp2f1_param_derivative(a, b, c, x, jnp.int32(2))


def _hyp2f1_x_derivative(a, b, c, x):
  """
  Define the derivative with respect to ``x``:
  https://functions.wolfram.com/HypergeometricFunctions/Hypergeometric2F1/20/01/05/
  """

  return a * b / c * _hyp2f1(a + 1, b + 1, c + 1, x)


@custom_derivatives.custom_jvp
@jit
@jnp_vectorize.vectorize
def _hyp2f1(a: Array, b: Array, c: Array, x: Array) -> Array:
  # This is backed by https://doi.org/10.48550/arXiv.1407.7786
  eps = dtypes.finfo(x.dtype).eps * 50

  d = c - a - b
  s = 1 - x
  ca = c - a
  cb = c - b

  id = jnp.round(d)

  index = jnp.where(jnp.logical_or(x == 0, jnp.logical_and(jnp.logical_or(a == 0, b == 0), c != 0)), 0,
            jnp.where(jnp.logical_or(c == 0, jnp.logical_and(c < 0, c % 1 == 0)), 1,
              jnp.where(jnp.logical_and(d <= -1, jnp.logical_not(jnp.logical_and(jnp.abs(d - id) >= eps, s < 0))), 2,
                jnp.where(jnp.logical_and(d <= 0, x == 1), 1,
                  jnp.where(jnp.logical_and(x < 1, b == c), 3,
                    jnp.where(jnp.logical_and(x < 1, a == c), 4,
                      jnp.where(x > 1, 1,
                        jnp.where(x == 1, 5, 6))))))))

  use_euler = index == 2
  use_gauss = index == 5
  a_eff = jnp.where(use_euler, ca, a)
  b_eff = jnp.where(use_euler, cb, b)
  ga_arg = jnp.where(use_euler | use_gauss, ca, a)
  gb_arg = jnp.where(use_euler | use_gauss, cb, b)
  log_gamma_ratio = lax.lgamma(c) - lax.lgamma(ga_arg) - lax.lgamma(gb_arg)
  sgn_gamma_ratio = gammasgn(c) * gammasgn(ga_arg) * gammasgn(gb_arg)
  term_or_serie = _hyp2f1_terminal_or_serie(
      a_eff, b_eff, c, x, log_gamma_ratio, sgn_gamma_ratio,
      enabled=(index == 2) | (index == 6)
  )
  gauss_val = (
      sgn_gamma_ratio * gammasgn(d) * lax.exp(log_gamma_ratio + lax.lgamma(d))
  )

  return lax.select_n(index,
                      jnp.array(1, dtype=x.dtype),
                      jnp.array(np.inf, dtype=x.dtype),
                      s ** d * term_or_serie,
                      s ** (-a),
                      s ** (-b),
                      gauss_val,
                      term_or_serie)


_hyp2f1.defjvps(
  lambda a_dot, primal_out, a, b, c, x: _hyp2f1_a_derivative(a, b, c, x) * a_dot,
  lambda b_dot, primal_out, a, b, c, x: _hyp2f1_b_derivative(a, b, c, x) * b_dot,
  lambda c_dot, primal_out, a, b, c, x: _hyp2f1_c_derivative(a, b, c, x) * c_dot,
  lambda x_dot, primal_out, a, b, c, x: _hyp2f1_x_derivative(a, b, c, x) * x_dot
)


def hyp2f1(a: ArrayLike, b: ArrayLike, c: ArrayLike, x: ArrayLike) -> Array:
  r"""The 2F1 hypergeometric function.

  JAX implementation of :obj:`scipy.special.hyp2f1`.

  .. math::

     \mathrm{hyp2f1}(a, b, c, x) = {}_2F_1(a, b; c; x) = \sum_{k=0}^\infty \frac{(a)_k(b)_k}{(c)_k}\frac{x^k}{k!}

  where :math:`(\cdot)_k` is the Pochhammer symbol.

  The JAX version only accepts positive and real inputs. Values of
  ``a``, ``b``, ``c``, and ``x`` leading to high values of 2F1 may
  lead to erroneous results; consider enabling double precision in this case.

  Args:
    a: arraylike, real-valued
    b: arraylike, real-valued
    c: arraylike, real-valued
    x: arraylike, real-valued

  Returns:
    array of 2F1 values.
  """
  a, b, c, x = promote_args_inexact('hyp2f1', a, b, c, x)
  return _hyp2f1(a, b, c, x)


# 13-point Gauss-type quadrature on the canonical Owen's T integral
#   T(h, a) = (1/2π) ∫_0^a exp(-h²(1+u²)/2) / (1+u²) du,
# under the substitution u² = a²·t, which absorbs the 1/(2π) factor and
# the Jacobian into the tabulated weights so that
#   T(h, a) ≈ a · Σ_i w_i · exp(-h²(1+a²·t_i)/2) / (1+a²·t_i).
# Patefield & Tandy (2000) Method T5: https://www.jstatsoft.org/v05/i05/paper
_OWENS_T_QUAD_PTS = np.array([
    0.0035082039676451715, 0.031279042338030754,
    0.085266826283219451,  0.16245071730812277,
    0.25851196049125435,   0.36807553840697534,
    0.48501092905604697,   0.60277514152618577,
    0.71477884217753227,   0.81475510988760099,
    0.89711029755948966,   0.95723808085944262,
    0.99178832974629704,
])

_OWENS_T_QUAD_WTS = np.array([
    0.018831438115323503, 0.018567086243977649,
    0.018042093461223386, 0.017263829606398753,
    0.016243219975989857, 0.014994592034116705,
    0.013535474469662088, 0.011886351605820165,
    0.010070377242777432, 0.0081130545742299587,
    0.0060419009528470239, 0.0038862217010742058,
    0.0016793031084546090,
])


def _owens_t_quadrature(h, a):
  quad_pts = jnp.expand_dims(_OWENS_T_QUAD_PTS, tuple(range(a.ndim)))
  r = jnp.square(a)[..., None] * quad_pts
  integrand = jnp.exp(-0.5 * jnp.square(h)[..., None] * (1. + r)) / (1. + r)
  return a * (integrand @ _OWENS_T_QUAD_WTS)


@custom_derivatives.custom_jvp
def _owens_t_impl(h, a):
  h = jnp.abs(h)
  abs_a = jnp.abs(a)
  root_2 = _lax_const(h, np.sqrt(2))
  h_normed = h / root_2

  modified_a = jnp.where(abs_a <= 1., abs_a, jnp.reciprocal(abs_a))
  modified_h = jnp.where(abs_a <= 1., h, abs_a * h)

  result = _owens_t_quadrature(modified_h, modified_a)

  # Exact values for a=1 and h=0
  result = jnp.where(
      modified_a == 1.,
      0.125 * lax.erfc(-modified_h / root_2) * lax.erfc(modified_h / root_2),
      result)
  result = jnp.where(modified_h == 0., 0.5 * lax.atanpi(modified_a), result)

  # Reciprocal correction for |a| > 1
  normh = lax.erfc(h_normed)
  normah = lax.erfc(abs_a * h_normed)
  result = jnp.where(
      abs_a > 1.,
      jnp.where(
          abs_a * h <= 0.67,
          (0.25 - 0.25 * lax.erf(h_normed) * lax.erf(abs_a * h_normed)
           - result),
          0.25 * (normh + normah - normh * normah) - result),
      result)

  result = lax.sign(a) * result
  return jnp.where(jnp.isnan(a) | jnp.isnan(h), jnp.full_like(result, jnp.nan), result)


def _owens_t_jvp(primals, tangents):
  (h, a) = primals
  (dh, da) = tangents
  result = _owens_t_impl(h, a)
  root_2 = _lax_const(h, np.sqrt(2))
  # ∂T/∂h = -exp(-h²/2) · erf(ah/√2) / (2√(2π))
  dout_dh = (-lax.exp(-0.5 * lax.square(h)) * lax.erf(a * h / root_2)
             / (2. * _lax_const(h, np.sqrt(2. * np.pi))))
  # ∂T/∂a = exp(-½(a²+1)h²) / (2π(a²+1))
  dout_da = (lax.exp(-0.5 * (lax.square(a) + 1.) * lax.square(h))
             / (2. * np.pi * (lax.square(a) + 1.)))
  return result, (dout_dh * dh + dout_da * da).astype(result.dtype)

_owens_t_impl.defjvp(_owens_t_jvp)


def owens_t(h: ArrayLike, a: ArrayLike) -> Array:
  r"""Owen's T function.

  JAX implementation of :obj:`scipy.special.owens_t`.

  Computes Owen's T function:

  .. math::

     T(h, a) = \frac{1}{2\pi} \int_0^a
         \frac{\exp\!\left(-\tfrac{1}{2}h^2(1+x^2)\right)}{1+x^2} \, dx

  Computed via 13-point Gauss-type quadrature on the canonical integral
  form (Patefield & Tandy 2000 method T5).
  The full 18-region dispatch from Patefield & Tandy is
  intentionally avoided because XLA evaluates every branch of a
  ``where`` / ``select`` unconditionally, which turns per-region
  dispatch into added cost rather than savings.

  Args:
    h: array_like, real-valued.
    a: array_like, real-valued.

  Returns:
    Array of Owen's T values with dtype matching the promoted inputs.

  See also:
    :func:`jax.scipy.special.ndtr`
  """
  h, a = promote_args_inexact("owens_t", h, a)
  return _owens_t_impl(h, a)


def softmax(x: ArrayLike,
            /,
            *,
            axis: int | tuple[int, ...] | None = None,
            ) -> Array:
  r"""Softmax function.

  JAX implementation of :func:`scipy.special.softmax`.

  Computes the function which rescales elements to the range :math:`[0, 1]`
  such that the elements along :code:`axis` sum to :math:`1`.

  .. math ::
    \mathrm{softmax}(x)_i = \frac{\exp(x_i)}{\sum_j \exp(x_j)}

  Args:
    x : input array
    axis: the axis or axes along which the softmax should be computed. The
      softmax output summed across these dimensions should sum to :math:`1`.
      ``None`` means all axes.

  Returns:
    An array of the same shape as ``x``.

  Note:
    If any input values are ``+inf``, the result will be all ``NaN``: this
    reflects the fact that ``inf / inf`` is not well-defined in the context of
    floating-point math.

  See also:
    :func:`log_softmax`
  """
  return nn_softmax(x, axis=axis)


def log_softmax(x: ArrayLike,
                /,
                *,
                axis: int | tuple[int, ...] | None = None,
                ) -> Array:
  r"""Log-Softmax function.

  JAX implementation of :func:`scipy.special.log_softmax`

  Computes the logarithm of the :code:`softmax` function, which rescales
  elements to the range :math:`(-\infty, 0]`.

  .. math ::
    \mathrm{log\_softmax}(x)_i = \log \left( \frac{\exp(x_i)}{\sum_j \exp(x_j)}
    \right)

  Args:
    x : input array
    axis: the axis or axes along which the :code:`log_softmax` should be
      computed. ``None`` means all axes.

  Returns:
    An array of the same shape as ``x``

  Note:
    If any input values are ``+inf``, the result will be all ``NaN``: this
    reflects the fact that ``inf / inf`` is not well-defined in the context of
    floating-point math.

  See also:
    :func:`softmax`
  """
  return nn_log_softmax(x, axis=axis)
