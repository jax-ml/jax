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

"""Principal matrix logarithm (``jax.scipy.linalg.logm``).

``logm`` maps each matrix in ``A`` (shape ``(..., N, N)``) to its principal
logarithm: the unique ``X`` with ``exp(X) = A`` whose eigenvalues have imaginary
parts in ``(-pi, pi)``. Matrices with an eigenvalue on ``(-inf, 0]``, or that
fail to converge, become ``NaN`` without affecting the rest of the batch. JAX's
``schur`` is CPU-only, so everything here is matmuls, LU solves, and bounded
loops, which run on CPU, GPU, and TPU.

Every matrix is first prescaled by an exact power of two, ``A_0 = 2^{-e} A``,
which is undone at the end by adding ``e log(2) I``. Depending on ``N`` and how
close ``A_0`` is to ``I``, ``log(A_0)`` takes one of three paths:

- Scalar path (``N == 1``): uses the scalar ``log``.
- Fast path (``N >= 2``, ``A_0`` within 0.5 of ``I``): computes
  ``log(A_0) = 2 atanh((A_0 - I)(A_0 + I)^{-1})`` without linear solves, using
  an Euler product and a truncated Taylor series for ``atanh``.
- General path (``N >= 2``, all other matrices), in two steps:
  - Initial square root (``_first_sqrt``) computes ``A_1 = A_0^{1/2}`` and its
    inverse. Every eigenvalue of ``A_1`` has a positive real part.
  - Half-angle reduction (``_half_angle_reduce``) forms ``cosh`` and ``sinh`` of
    ``log(A_1)`` from that pair, then halves the angle with
    ``cosh(x/2) = sqrt((I + cosh(x)) / 2)`` until ``tanh`` is small enough for
    the same ``atanh`` Taylor series.

Both steps compute their square roots with ``_inv_sqrt_scan``, which starts with
Denman-Beavers steps (using LU solves), switches to matmul-only quartic
Newton-Schulz (NS) steps when they are certified safe, and finishes with a
degree-6 Taylor refinement. ``_Logm`` and ``_LogmFrechet`` are HiJAX primitives
with their own ``vmap`` rules. Reverse mode transposes the Fréchet derivative,
so it does not store the iteration's intermediate values.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
import math
from typing import Any, NamedTuple, TypeVar

from jax._src import ad_util
from jax._src import config
from jax._src import core
from jax._src import dtypes
from jax._src import hijax
from jax._src import lax
from jax._src import numpy as jnp
from jax._src import pjit
from jax._src import tree_util
from jax._src.api import jit, jvp
from jax._src.custom_derivatives import custom_jvp
from jax._src.interpreters import ad
from jax._src.lax import lax as lax_internal
from jax._src.lax import linalg as lax_linalg
from jax._src.lax import utils as lax_utils
from jax._src.numpy.util import ensure_arraylike, promote_dtypes_inexact
from jax._src.typing import Array, ArrayLike, DTypeLike
import numpy as np

# The constants below are checked in testLogmConstantsAndBounds.

# Throughout this file, ub(X) is a cheap upper bound on the spectral norm
# ||X||_2 (see _ub_and_frob). Matrices with ub(A_0 - I) <= _FAST_THRESH take the
# fast path, which needs no linear solves. Every diagonal entry of such an A_0
# is within 0.5 of 1, so A_0 - I is computed exactly, and the Cayley factor
# (A_0 - I)(A_0 + I)^{-1} has a norm of at most 1/3.
_FAST_THRESH = 0.5

# Quartic Newton-Schulz (NS) steps on a residual matrix E (see _inv_sqrt_scan)
# are taken only when ub(E), or a rounding-aware bound on ||E^m|| for some
# m in {2, 4, 8, 16}, is at most _NS_RADIUS. Either test puts the spectral
# radius of E below 1 (the second relies on a probabilistic rounding-error
# bound), which keeps NS on the principal branch. One step maps a scalar
# residual e to e^4 r(e), where |r(e)| <= 1 (see _NS_RESID_COEFFS), so a
# residual with |e| <= _NS_RADIUS = 0.9 shrinks to at most 0.61.
_NS_RADIUS = 0.9

# The ||E^m|| check above (see _is_ns_certified) lets non-normal matrices with
# ub(E) > _NS_RADIUS but a spectral radius below 1 take NS steps. It is only
# tried for the first _MAX_NS_CERT_STEPS NS steps in a row. After that, NS needs
# ub(E) <= _NS_RADIUS, and otherwise the scan takes Denman-Beavers steps.
_MAX_NS_CERT_STEPS = 8

# Taylor coefficients of (1 - e)^{-1/2} = sum_k c_k e^k for 0 <= k <= 6, where
# c_k = binom(2k, k) / 4^k. The truncations p_3 (k <= 3) and p_6 (k <= 6) drive
# the NS steps and the final refinement.
_INV_SQRT_COEFFS = (
    1.0,
    1.0 / 2.0,
    3.0 / 8.0,
    5.0 / 16.0,
    35.0 / 128.0,
    63.0 / 256.0,
    231.0 / 1024.0,
)

# One NS step maps a scalar residual e to 1 - p_3(e)^2 (1 - e) = e^4 r(e), where
# r(e) = r_0 + r_1 e + r_2 e^2 + r_3 e^3 has the coefficients below. They are
# positive and sum to 1, so |e^4 r(e)| <= |e|^4 whenever |e| <= 1.
_NS_RESID_COEFFS = (140.0 / 256.0, 56.0 / 256.0, 35.0 / 256.0, 25.0 / 256.0)

_T = TypeVar("_T")


class _Params(NamedTuple):
  """Accuracy parameters derived from machine epsilon by ``_params``."""

  # Number of squarings in the fast path's Euler product (see _cayley_euler).
  euler_squarings: int
  # (n_blocks, block_len) for the Paterson-Stockmeyer atanh Taylor series.
  atanh_blocks: tuple[int, int]
  # When ub(cosh(phi) - I) <= c_thresh, _half_angle_reduce stops halving.
  c_thresh: float
  # When ub(E) <= refine_tol, _inv_sqrt_scan runs the final degree-6 refinement.
  refine_tol: float


def _params(real_dtype: DTypeLike, *, for_ad: bool = False) -> _Params:
  """Derives polynomial degrees and convergence tolerances from ``finfo``.

  When ``for_ad=True``, as in the Fréchet derivative, ``refine_tol`` is
  tightened so that the final refinement is accurate for derivatives as well as
  for values.
  """
  fi = dtypes.finfo(real_dtype)
  eps = float(fi.eps)
  bits = int(fi.nmant) + 8  # Use 8 guard bits beyond the mantissa precision.
  poly_target = 2.0 ** (-bits)
  # Euler's product with m squarings sums the first 2^(m+1) terms of the
  # geometric series for (I + X)^{-1}. With ||X|| <= 1/4, the rest is about
  # 2^(-2^(m+2)), so take the smallest m >= 1 with 2^(m+2) >= bits.
  euler_squarings = max(1, (bits - 1).bit_length() - 2)
  # For ||W|| <= 1/2, the first k_terms >= bits/2 odd terms of
  # atanh(W) = W + W^3/3 + W^5/5 + ... are enough (degree 31 in float32 and 59
  # in float64). Paterson-Stockmeyer evaluates them in n_blocks blocks of
  # block_len powers of W^2.
  k_terms = (bits + 1) // 2
  block_len = math.isqrt(k_terms)
  n_blocks = (k_terms + block_len - 1) // block_len
  atanh_deg = 2 * n_blocks * block_len - 1

  # The final refinement truncates the Taylor series of (1 - e)^{-1/2} after
  # e^6. c7 = c_6 * 13/14 = 429/2048 is the first omitted coefficient, so for
  # |e| <= t the tail is at most c7 t^7 / (1 - t) and its derivative at most
  # 7 c7 t^6 / (1 - t)^2. refine_tol is the t that keeps the value (or, for AD,
  # the derivative) below eps / 4. tol_est is a first estimate that ignores the
  # (1 - t) factors, and one fixed-point step puts them back.
  c7 = _INV_SQRT_COEFFS[-1] * 13.0 / 14.0
  if for_ad:
    tol_est = (0.25 * eps / (7.0 * c7)) ** (1.0 / 6.0)
    refine_tol = (0.25 * eps * (1.0 - tol_est) ** 2 / (7.0 * c7)) ** (1.0 / 6.0)
  else:
    tol_est = (0.25 * eps / c7) ** (1.0 / 7.0)
    refine_tol = (0.25 * eps * (1.0 - tol_est) / c7) ** (1.0 / 7.0)

  # w_max is the largest ||W|| at which the atanh polynomial's relative
  # truncation error, about w^(deg + 1) / (deg + 2), meets poly_target.
  # _half_angle_reduce stops when Delta = cosh(phi) - I satisfies
  # ub(Delta) <= c_thresh. For a scalar with |Delta| <= c,
  # |tanh(phi)|^2 = |1 - cosh(phi)^-2| is at most (2c - c^2) / (1 - c)^2, and
  # this bound equals w_max^2 at c = 1 - (1 + w_max^2)^(-1/2).
  w_max = (poly_target * (atanh_deg + 2)) ** (1.0 / (atanh_deg + 1))
  c_thresh = 1.0 - 1.0 / math.sqrt(1.0 + w_max * w_max)
  return _Params(
      euler_squarings=euler_squarings,
      atanh_blocks=(n_blocks, block_len),
      c_thresh=c_thresh,
      refine_tol=refine_tol,
  )


def _max_exp_half(dtype: DTypeLike) -> float:
  """Largest ``e`` with ``2^(+-2e)`` normal (63 for f32, 511 for f64)."""
  return float(-int(dtypes.finfo(dtype).minexp) // 2)


def _all_finite(x: Array) -> Array:
  return jnp.all(jnp.isfinite(x), axis=(-2, -1))


def _matrix_size(a: Array) -> Array:
  """Returns ``max(1, N)`` in the real dtype, even for a symbolic ``N``."""
  # jnp.maximum, unlike Python's max, handles symbolic dims from jax.export.
  n_val = core.dimension_as_value(a.shape[-1])
  return jnp.maximum(1.0, jnp.asarray(n_val, dtype=dtypes.finfo(a.dtype).dtype))


def _broadcastable_eye(a: Array) -> Array:
  """Identity matrix with leading size-1 batch dims matching ``a.ndim``."""
  n = a.shape[-1]
  return jnp.eye(n, dtype=a.dtype).reshape((1,) * (a.ndim - 2) + (n, n))


def _batched_eye_like(a: Array) -> Array:
  """Identity matrix broadcast to ``a.shape`` preserving ``a``'s sharding."""
  return jnp.zeros_like(a) + _broadcastable_eye(a)


def _max_abs_comp(a: Array) -> Array:
  """Returns ``max(|Re a|, |Im a|)``, an overflow-free stand-in for ``|a|``.

  It equals ``|a|`` for real inputs and is within a factor of ``sqrt(2)`` of
  ``|a|`` for complex ones.
  """
  if dtypes.issubdtype(a.dtype, np.complexfloating):
    return jnp.maximum(jnp.abs(jnp.real(a)), jnp.abs(jnp.imag(a)))
  return jnp.abs(a)


def _abs_sq(a: Array) -> Array:
  """Elementwise squared modulus ``|a|^2`` in real dtype."""
  if dtypes.issubdtype(a.dtype, np.complexfloating):
    return jnp.real(a) ** 2 + jnp.imag(a) ** 2
  return a**2


def _bwhere(condition: Array, x: _T, y: _T) -> _T:
  """Pytree ``jnp.where`` that broadcasts a per-matrix ``condition``."""

  def _leaf_bwhere(a: Array, b: Array) -> Array:
    c = condition.reshape(condition.shape + (1,) * (a.ndim - condition.ndim))
    return jnp.where(c, a, b)

  return tree_util.tree_map(_leaf_bwhere, x, y)


def _pow2_int(e: Array) -> Array:
  """Computes ``2**e`` exactly for normal integer exponents ``e``.

  Because ``lax.exp2`` can be inexact under ``jax.export`` forward-compat
  lowering, and ``jnp.ldexp`` flushes subnormals to signed zero and rejects
  complex inputs, we write the IEEE-754 exponent bits directly.
  """
  fi = dtypes.finfo(e.dtype)
  int_dtype = np.int64 if int(fi.bits) >= 64 else np.int32
  e_i = jnp.clip(e, float(fi.minexp), float(fi.maxexp - 1)).astype(int_dtype)
  bits = (e_i + (int(fi.maxexp) - 1)) << int(fi.nmant)
  return lax_internal.bitcast_convert_type(bits, fi.dtype)


def _scale_by_pow2(a: Array, e: Array, *, factors: int = 2) -> Array:
  """Multiplies ``a`` by ``2**e`` without rounding the mantissa.

  Splitting ``2**e`` into ``factors`` normal powers of two lets ``|e|`` exceed
  the normal exponent range without any factor overflowing or underflowing.
  """
  out, rem = a, e.reshape(e.shape + (1,) * (a.ndim - e.ndim))
  for k in range(factors, 1, -1):
    ek = jnp.floor(rem / float(k))
    out = out * _pow2_int(ek)
    rem = rem - ek
  return out * _pow2_int(rem)


def _max_exp(a: Array) -> tuple[Array, Array]:
  """Returns ``(floor(log2(max_abs(stop_gradient(a)))), is_valid)``."""
  amax = jnp.max(_max_abs_comp(lax.stop_gradient(a)), axis=(-2, -1))
  is_valid = (amax > 0.0) & jnp.isfinite(amax)
  safe_amax = jnp.where(is_valid, amax, jnp.ones_like(amax))
  e = jnp.where(is_valid, jnp.floor(jnp.log2(safe_amax)), jnp.zeros_like(amax))
  return e, is_valid


def _split_scale(a: Array) -> tuple[Array, Array, Array]:
  """Scales ``a`` by an exact ``2^{-e}`` and returns ``(a_s, e, is_valid)``."""
  e, is_valid = _max_exp(a)
  return _scale_by_pow2(a, -e), e, is_valid


def _ub_and_frob(a: Array) -> tuple[Array, Array]:
  """Returns ``(ub(A), ||A||_F)`` without overflow protection.

  ``ub(A) = min(||A||_F, sqrt(||A||_1 ||A||_inf))`` is a cheap,
  submultiplicative upper bound on the spectral norm ``||A||_2``.
  """
  abs_a = jnp.abs(a)
  frob = jnp.sqrt(jnp.sum(_abs_sq(a), axis=(-2, -1)))
  n1 = jnp.max(jnp.sum(abs_a, axis=-2), axis=-1)
  ninf = jnp.max(jnp.sum(abs_a, axis=-1), axis=-1)
  return jnp.minimum(frob, jnp.sqrt(n1 * ninf)), frob


def _safe_ub_and_frob(a: Array) -> tuple[Array, Array]:
  """Overflow-free ``(ub(A), ||A||_F)``, with gradients stopped."""
  a_s, e, _ = _split_scale(lax.stop_gradient(a))
  ub_s, frob_s = _ub_and_frob(a_s)
  return _scale_by_pow2(ub_s, e), _scale_by_pow2(frob_s, e)


def _log2_frob(a: Array) -> Array:
  """Overflow-free ``log2(max(||A||_F, tiny))``, with gradients stopped."""
  a_s, e, is_valid = _split_scale(lax.stop_gradient(a))
  frob2_s = jnp.sum(_abs_sq(a_s), axis=(-2, -1))
  tiny_log2 = float(dtypes.finfo(a.dtype).minexp)
  log2_f = 0.5 * jnp.log2(jnp.maximum(frob2_s, 1.0)) + e
  return jnp.where(is_valid, log2_f, jnp.full_like(e, tiny_log2))


def _log2_frob_prod(a: Array, b: Array, max_e: float) -> tuple[Array, Array]:
  """Returns ``log2(max(||A @ B||_F, tiny))`` without overflow or underflow.

  ``max_e`` is the largest exponent treated as safe (``2 * _max_exp_half``). The
  second return value is the larger ``_max_exp`` exponent, ``max(ea, eb)``.
  """
  a_sg, b_sg = lax.stop_gradient(a), lax.stop_gradient(b)
  # Shift A and B by powers of two only when their combined exponent risks
  # overflow or underflow, so that wide-range matrices keep their small entries.
  # Every entry has max(|Re|, |Im|) < 2^(e + 1), so each entry of A @ B is at
  # most 8 * N * 2^(ea + eb), even for complex inputs, and hi_cap leaves
  # ceil(log2(N)) + 3 bits of headroom for that. Setting lo_cap = -max_e / 2
  # keeps products well above the subnormal range without overflowing either
  # factor when it is shifted up.
  hi_cap = max_e - (jnp.ceil(jnp.log2(_matrix_size(a_sg))) + 3.0)
  lo_cap = -0.5 * max_e
  ea, is_valid_a = _max_exp(a_sg)
  eb, is_valid_b = _max_exp(b_sg)
  e_sum = ea + eb
  excess = jnp.maximum(0.0, e_sum - hi_cap) - jnp.maximum(0.0, lo_cap - e_sum)
  are_both_valid = is_valid_a & is_valid_b
  s_a = jnp.where(are_both_valid, jnp.ceil(0.5 * excess), jnp.zeros_like(ea))
  s_b = jnp.where(are_both_valid, excess - s_a, jnp.zeros_like(eb))
  prod = _scale_by_pow2(a_sg, -s_a) @ _scale_by_pow2(b_sg, -s_b)
  return _log2_frob(prod) + (s_a + s_b), jnp.maximum(ea, eb)


@custom_jvp
def _inv_with_lu(m: Array, lu: Array, perm: Array) -> tuple[Array, Array]:
  """Inverts ``m`` from its LU factors and returns ``(inv, is_finite)``.

  Non-finite inverses are replaced by ``I`` and their tangents by zero, so a
  singular slice cannot leak NaN into gradients. ``m`` itself is only read by
  the JVP, which differentiates through ``m`` rather than through its factors.
  """
  del m  # Used only in the JVP.
  eye_m = _batched_eye_like(lu)
  inv_m = lax_linalg.lu_solve(lu, perm, eye_m)
  is_finite = _all_finite(inv_m)
  return _bwhere(is_finite, inv_m, eye_m), is_finite


@_inv_with_lu.defjvp
def _inv_with_lu_jvp(primals, tangents):
  """Uses ``d(M^{-1}) = -M^{-1} dM M^{-1}``, or zero if the inverse failed."""
  m, lu, perm = primals
  dm, _, _ = tangents
  inv_safe, is_finite = _inv_with_lu(m, lu, perm)
  # Higher-order AD can trace this rule after _logm_frechet_impl's
  # highest-precision context has exited, so set the precision here too (as
  # _lu_jvp_inner does).
  with config.default_matmul_precision("highest"):
    d_inv = _bwhere(is_finite, -(inv_safe @ dm @ inv_safe), jnp.zeros_like(dm))
  d_finite = jnp.zeros_like(is_finite, dtype=dtypes.float0)
  return (inv_safe, is_finite), (d_inv, d_finite)


def _safe_inv(m: Array) -> tuple[Array, Array]:
  """Inverts ``m`` like ``_inv_with_lu``, computing the LU factors itself."""
  lu, _, perm = lax_linalg.lu(lax.stop_gradient(m))
  return _inv_with_lu(m, lu, perm)


def _cayley_euler(z: Array, euler_squarings: int) -> Array:
  """Returns ``Z (2I + Z)^{-1}`` for ``ub(Z) <= 0.5``, using only matmuls.

  With ``Z = A_0 - I`` this is the fast path's Cayley factor
  ``(A_0 - I)(A_0 + I)^{-1}``, whose ``atanh`` is ``log(A_0) / 2``. Writing
  ``X = Z / 2`` turns it into ``X (I + X)^{-1}``, and since ``ub(X) <= 1/4``,
  the inverse is the quickly converging series ``I - X + X^2 - X^3 + ...``. With
  ``m = euler_squarings``, Euler's product sums its first ``K = 2^(m+1)`` terms:

      (I - X)(I + X^2)(I + X^4)...(I + X^(2^m)) = I - X + X^2 - ... - X^(K-1)

  Multiplying the left side by ``I + X`` telescopes to ``I - X^K``, so the
  dropped tail is ``X^K (I + X)^{-1}``, about ``ub(X)^K <= 2^(-2K)`` relative to
  the result.
  """
  x = 0.5 * z
  xp = x @ x
  # W = X (I - X) = X - X^2 has two terms and reuses X^2 instead of a matmul.
  w = x - xp
  # Multiplying by (I + X^2) as W + W X^2 gives four terms without a matmul by I
  # (see _atanh_poly).
  w = w + w @ xp
  # Each pass squares xp (to X^4, X^8, ...) and multiplies W by (I + xp), which
  # doubles the number of terms. After m squarings in all, W has 2^(m+1) terms.
  for _ in range(euler_squarings - 1):
    xp = xp @ xp
    w = w + w @ xp
  return w


def _atanh_poly(w: Array, atanh_blocks: tuple[int, int]) -> Array:
  """Evaluates the truncated ``atanh(W)`` series by Paterson-Stockmeyer.

  It computes ``W + W @ (U/3 + U^2/5 + ...)`` with ``U = W @ W``, grouping the
  powers of ``U`` into ``n_blocks`` blocks of ``block_len``.
  """
  n_blocks, block_len = atanh_blocks
  u = w @ w
  powers = [_broadcastable_eye(w), u]
  for _ in range(2, block_len + 1):
    powers.append(powers[-1] @ u)
  u_step = powers[block_len]

  def _eval_block(block_idx: int) -> Array:
    base = 2 * block_idx * block_len + 1
    # In block 0, skip the leading I and add W outside (W + W @ acc). The matmul
    # count is the same, tiny W keeps full accuracy, and the JVP never pushes
    # dW @ I through a 3M complex matmul (three real products instead of four),
    # which is inexact even against the identity.
    first = 1 if block_idx == 0 else 0
    out = (1.0 / float(base + 2 * first)) * powers[first]
    for j in range(first + 1, block_len):
      out = out + (1.0 / float(base + 2 * j)) * powers[j]
    return out

  acc = _eval_block(n_blocks - 1)
  for block_idx in range(n_blocks - 2, -1, -1):
    acc = _eval_block(block_idx) + u_step @ acc
  return w + w @ acc


def _center_for_ns(
    m_cur: Array, skip_center: Array
) -> tuple[Array, Array, Array, Array]:
  """Centers ``M`` for Newton-Schulz: returns ``(alpha, E, ub(E), ||E||_F)``.

  Here ``E = I - alpha * M``, where ``alpha = Re tr(M) / ||M||_F^2`` is the
  positive scalar that minimizes ``||I - alpha * M||_F``. ``alpha`` falls back
  to 1 where ``skip_center`` is set, where ``Re tr(M) <= 0``, or where ``alpha``
  would leave the normal floating-point range.
  """
  m_sg = lax.stop_gradient(m_cur)
  fi = dtypes.finfo(m_sg.dtype)
  ms, e, is_valid = _split_scale(m_sg)
  tr_re = jnp.real(jnp.trace(ms, axis1=-2, axis2=-1))
  frob2 = jnp.sum(_abs_sq(ms), axis=(-2, -1))
  has_pos_tr = is_valid & (tr_re > 0.0) & (frob2 > 0.0)
  safe_tr = jnp.where(has_pos_tr, tr_re, jnp.ones_like(tr_re))
  safe_frob2 = jnp.where(has_pos_tr, frob2, jnp.ones_like(frob2))
  log2_a = jnp.log2(safe_tr) - jnp.log2(safe_frob2) - e
  use_alpha = (
      has_pos_tr
      & (~skip_center)
      & (log2_a >= float(fi.minexp + 1))
      & (log2_a <= float(fi.maxexp - 2))
  )
  alpha = lax.exp2(jnp.where(use_alpha, log2_a, jnp.zeros_like(log2_a)))
  e0 = _broadcastable_eye(m_cur) - alpha[..., None, None] * m_cur
  ub0, f0 = _safe_ub_and_frob(e0)
  return alpha, e0, ub0, f0


class _CertState(NamedTuple):
  """Loop carry for the repeated squaring in ``_is_ns_certified``."""

  step: Array  # Number of times E has been squared.
  power: Array  # Computed power fl(E^(2^step)).
  power_ub: Array  # ub(power).
  round_err: Array  # Bound on ||power - E^(2^step)||_2 from rounding.
  is_certified: Array  # Slices whose rho(E) < 1 check has passed.
  is_active: Array  # Slices that are still squaring (see _keep_squaring).


def _is_ns_certified(e: Array, ub: Array, try_powers: Array) -> Array:
  """Returns whether ``E`` is certified to have spectral radius below 1.

  Quartic Newton-Schulz stays on the principal branch when ``rho(E) < 1`` (see
  ``_quartic_ns_step``). A slice passes right away if ``ub <= _NS_RADIUS``. For
  non-normal ``E``, ``ub(E)`` can be far above ``rho(E)``, so slices with
  ``try_powers`` set also check the powers ``E^m`` for m = 2, 4, 8, 16 by
  squaring ``E`` up to four times.

  For each ``m``, ``fl(E^m)`` is the computed power and ``err_m`` bounds its
  rounding error, so ``rho(E)^m <= ||E^m||_2 <= ub(fl(E^m)) + err_m``. A slice
  passes when this bound is at most ``_NS_RADIUS``, which means ``rho(E) < 1``.
  ``err_m`` keeps cancellation in the squarings from passing a matrix with
  ``rho(E) >= 1``. It uses the probabilistic Higham-Mary model, so this is a
  high-confidence check rather than a proof.

  A slice stops squaring when it passes, when its next square could overflow, or
  when ``err_m`` alone exceeds ``_NS_RADIUS``. The result only picks which
  update to take, so no gradient flows through it.
  """
  # The result only picks a branch, so stopping gradients keeps the while_loop
  # out of AD.
  e, ub = lax.stop_gradient((e, ub))
  fi = dtypes.finfo(e.dtype)
  u_round = 0.5 * float(fi.eps)
  # Entries of P @ P are at most ub(P)^2, so ub(P) <= sq_cap prevents overflow.
  sq_cap = 0.25 * math.sqrt(float(fi.max))
  is_complex = dtypes.issubdtype(e.dtype, np.complexfloating)
  # gemm_err is the relative rounding error of one n-term matmul. It uses the
  # probabilistic (Higham-Mary) sqrt(n) growth instead of the worst-case n.
  # Complex arithmetic doubles the unit roundoff (eps / 2), and the floor of 4
  # is a safety margin.
  unit_err = (2.0 if is_complex else 1.0) * u_round
  gemm_err = jnp.maximum(4.0, jnp.sqrt(_matrix_size(e))) * unit_err

  def _keep_squaring(bound: Array, power_ub: Array, round_err: Array) -> Array:
    return (
        (bound > _NS_RADIUS) & (power_ub <= sq_cap) & (round_err <= _NS_RADIUS)
    )

  def _cond(st: _CertState) -> Array:
    # Square at most four times (m = 2, 4, 8, 16) while any slice is active.
    return (st.step < 4) & jnp.any(st.is_active)

  def _body(st: _CertState) -> _CertState:
    prev = _bwhere(st.is_active, st.power, jnp.zeros_like(st.power))
    ub_prev = jnp.where(st.is_active, st.power_ub, jnp.zeros_like(st.power_ub))
    err_prev = jnp.where(
        st.is_active, st.round_err, jnp.zeros_like(st.round_err)
    )
    next_power = prev @ prev
    next_ub = _safe_ub_and_frob(next_power)[0]
    # With P the computed power (||P|| <= ub_prev) and P + dP the exact one
    # (||dP|| <= err_prev), the next power's rounding error is at most
    # (2 ||P|| + ||dP||) ||dP|| + gemm_err ||P||^2.
    next_err = (2.0 * ub_prev + err_prev) * err_prev + gemm_err * (ub_prev**2)
    bound = next_ub + next_err
    return _CertState(
        step=st.step + 1,
        power=next_power,
        power_ub=next_ub,
        round_err=next_err,
        is_certified=st.is_certified | (st.is_active & (bound <= _NS_RADIUS)),
        is_active=st.is_active & _keep_squaring(bound, next_ub, next_err),
    )

  zeros = jnp.zeros_like(ub)
  init = _CertState(
      step=jnp.int32(0),
      power=e,
      power_ub=ub,
      round_err=zeros,
      is_certified=ub <= _NS_RADIUS,
      is_active=try_powers & _keep_squaring(ub, ub, zeros),
  )
  return lax.while_loop(_cond, _body, init).is_certified


def _quartic_ns_step(e: Array) -> tuple[Array, Array]:
  """Performs one quartic Newton-Schulz step toward ``(I - E)^{-1/2}``.

  Returns ``(p_3(E), E^4 r(E))``, where ``p_3`` is the cubic Taylor polynomial
  of ``(1 - e)^{-1/2}`` and ``I - p_3(E)^2 (I - E) = E^4 r(E)`` holds exactly.
  Taking the new residual from the right-hand side avoids the cancellation in
  subtracting ``p_3(E)^2 (I - E)`` from ``I``.

  ``r`` has positive coefficients that sum to 1, so for ``|e| < 1`` the scalar
  map gives ``|e^4 r(e)| <= |e|^4 < 1`` and ``p_3(e) != 0``. Applied to each
  eigenvalue, this means a step with ``rho(E) < 1`` contracts the residual and
  stays on the principal branch. ``_inv_sqrt_scan`` admits a step only when
  ``_is_ns_certified`` returns true.
  """
  eye = _broadcastable_eye(e)
  e2 = e @ e
  e3 = e2 @ e
  c0, c1, c2, c3 = _INV_SQRT_COEFFS[:4]
  r0, r1, r2, r3 = _NS_RESID_COEFFS
  h_step = c0 * eye + c1 * e + c2 * e2 + c3 * e3
  inner = r0 * e + r1 * e2 + e2 @ (r2 * e + r3 * e2)
  return h_step, e3 @ inner


def _ns_refine(h: Array, e: Array) -> Array:
  """Approximates ``H (I - E)^{-1/2}`` with a degree-6 Taylor polynomial."""
  eye = _broadcastable_eye(e)
  e2 = e @ e
  e3 = e2 @ e
  c0, c1, c2, c3, c4, c5, c6 = _INV_SQRT_COEFFS
  lo = c0 * eye + c1 * e + c2 * e2 + c3 * e3
  hi = c4 * e + c5 * e2 + c6 * e3
  return h @ (lo + e3 @ hi)


class _SqrtState(NamedTuple):
  """Loop carry for ``_inv_sqrt_scan``."""

  m: Array  # Iterate driven toward I.
  h: Array  # Accumulated inverse-square-root factor.
  stage: Any  # Caller-specific state owned by the callbacks.
  db_steps: Array  # Denman-Beavers steps taken in the current round.
  ns_steps: Array  # Consecutive NS steps since the last Denman-Beavers step.
  is_done: Array  # Slices that have converged.
  is_failed: Array  # Slices that hit non-finite values or the step cap.


# Callback signatures for _inv_sqrt_scan (see its docstring).
_DbStepFn = Callable[[_SqrtState, Array], tuple[Array, Array, Any, Array]]
_FinishRoundFn = Callable[[Any, Array, Array], tuple[Array, Any, Array, Array]]


def _inv_sqrt_scan(
    m_init: Array,
    stage_init: Any,
    is_failed: Array,
    *,
    refine_tol: float,
    max_steps: int,
    max_db_per_round: int,
    step_db: _DbStepFn,
    finish_round: _FinishRoundFn | None = None,
) -> _SqrtState:
  """Inverse square root iteration shared by _first_sqrt and _half_angle_reduce.

  Each step centers the iterate with ``_center_for_ns``, which gives the
  residual ``E = I - alpha * M``, and then applies one of three updates:
  - a Denman-Beavers step (``step_db``), which needs a matrix inverse,
  - a quartic Newton-Schulz (NS) step, which uses only matmuls and runs when
    ``_is_ns_certified`` shows that ``E`` has spectral radius below 1, or
  - the final degree-6 Taylor refinement (``_ns_refine``), which runs when
    ``ub(E) <= refine_tol``.

  A step applies the same kind of update to the whole batch, preferring
  Denman-Beavers, then NS, then refinement. Slices that need a different update
  wait for a later step. The scan handles masking, step counters, restarts, and
  failure status.

  Callbacks:
    ``step_db(state, is_active)`` takes one Denman-Beavers step on the
    ``is_active`` slices and returns ``(next_m, next_h, next_stage, is_ok)``.

    ``finish_round(stage, h_full, is_ready)``, if given, returns
    ``(next_m, next_stage, is_finished, is_ok)``. Without it, converged slices
    store ``h_full`` in ``state.h`` and stop. With it, only finished slices stop
    that way, and unfinished slices reset ``h`` to ``I`` and start another round
    from ``next_m``.

  The loop is a fixed-length ``lax.scan`` that skips its steps with ``lax.cond``
  when every slice is done or has failed. Reverse-over-reverse AD such as
  ``grad(grad)`` must transpose this loop, which rules out ``lax.while_loop``.
  """
  inv_sqrt_n = lax.rsqrt(_matrix_size(m_init))
  eye = _batched_eye_like(m_init)
  zeros_i = jnp.zeros_like(is_failed, dtype=jnp.int32)
  init_state = _SqrtState(
      m=m_init,
      h=eye,
      stage=stage_init,
      db_steps=zeros_i,
      ns_steps=zeros_i,
      is_done=is_failed,
      is_failed=is_failed,
  )

  def _step(carry: _SqrtState, _) -> tuple[_SqrtState, None]:
    def _run(st: _SqrtState) -> _SqrtState:
      is_active = (~st.is_done) & (~st.is_failed)
      # After an NS step (ns_steps > 0), m = I - E is already centered.
      skip_center = (st.ns_steps > 0) | (~is_active)
      alpha, e0, ub0, f0 = _center_for_ns(st.m, skip_center)
      is_finite_e = jnp.isfinite(ub0)
      can_refine = is_active & is_finite_e & (ub0 <= refine_tol)
      is_pending = is_active & is_finite_e & (~can_refine)
      # Checking ||E^m|| for m = 2, 4, 8, 16 costs up to four extra matmuls, so
      # only try it when NS is already running or when E looks small, meaning
      # that rms0 = ||E||_F / sqrt(n), the root-mean-square singular value, is
      # at most _NS_RADIUS. Stop after _MAX_NS_CERT_STEPS NS steps in a row.
      rms0 = f0 * inv_sqrt_n
      try_powers = (
          is_pending
          & ((st.ns_steps > 0) | (rms0 <= _NS_RADIUS))
          & (st.ns_steps < _MAX_NS_CERT_STEPS)
      )
      can_ns = is_pending & _is_ns_certified(e0, ub0, try_powers)
      needs_db = is_pending & (~can_ns) & (st.db_steps < max_db_per_round)
      is_failed_now = (
          st.is_failed
          | (is_active & (~is_finite_e))
          | (is_pending & (~can_ns) & (st.db_steps >= max_db_per_round))
      )
      refine_or_noop = jnp.where(jnp.any(can_refine), 2, 3)
      ns_or_refine = jnp.where(jnp.any(can_ns), 1, refine_or_noop)
      branch = jnp.where(jnp.any(needs_db), 0, ns_or_refine)

      def _do_db(s: _SqrtState) -> _SqrtState:
        next_m, next_h, next_stage, is_ok_db = step_db(s, needs_db)
        proposed = s._replace(
            m=next_m,
            h=next_h,
            stage=next_stage,
            db_steps=s.db_steps + 1,
            ns_steps=zeros_i,
        )
        return _bwhere(needs_db & is_ok_db, proposed, s)._replace(
            is_failed=s.is_failed | (needs_db & (~is_ok_db))
        )

      def _do_ns(s: _SqrtState) -> _SqrtState:
        e_s = _bwhere(can_ns, e0, jnp.zeros_like(e0))
        h_s = _bwhere(can_ns, s.h, eye)
        alpha_s = jnp.where(can_ns, alpha, jnp.ones_like(alpha))
        h_step, e_next = _quartic_ns_step(e_s)
        h_n = jnp.sqrt(alpha_s)[..., None, None] * (h_s @ h_step)
        is_finite_n = _all_finite(e_next) & _all_finite(h_n)
        proposed = s._replace(m=eye - e_next, h=h_n, ns_steps=s.ns_steps + 1)
        return _bwhere(can_ns & is_finite_n, proposed, s)._replace(
            is_failed=s.is_failed | (can_ns & (~is_finite_n))
        )

      def _do_refine(s: _SqrtState) -> _SqrtState:
        alpha_r = jnp.where(can_refine, alpha, jnp.ones_like(alpha))
        h_in = _bwhere(can_refine, s.h, eye)
        h_scaled = jnp.sqrt(alpha_r)[..., None, None] * h_in
        is_finite_hs = _all_finite(h_scaled)
        h_full = _ns_refine(
            _bwhere(is_finite_hs, h_scaled, eye),
            _bwhere(can_refine & is_finite_hs, e0, jnp.zeros_like(e0)),
        )
        is_finite_h = is_finite_hs & _all_finite(h_full)
        if finish_round is None:
          accept = can_refine & is_finite_h
          return s._replace(
              h=_bwhere(accept, h_full, s.h),
              is_done=s.is_done | accept,
              is_failed=s.is_failed | (can_refine & (~is_finite_h)),
          )
        h_safe = _bwhere(can_refine & is_finite_h, h_full, eye)
        next_m, next_stage, is_finished, is_ok_round = finish_round(
            s.stage, h_safe, can_refine & is_finite_h
        )
        is_ok = is_finite_h & is_ok_round
        accept = can_refine & is_ok
        is_done_now = accept & is_finished
        start_next_round = accept & (~is_finished)
        h_kept = _bwhere(is_done_now, h_full, s.h)
        next_h = _bwhere(start_next_round, eye, h_kept)
        return s._replace(
            m=_bwhere(start_next_round, next_m, s.m),
            h=next_h,
            stage=_bwhere(accept, next_stage, s.stage),
            db_steps=jnp.where(start_next_round, zeros_i, s.db_steps),
            ns_steps=jnp.where(start_next_round, zeros_i, s.ns_steps),
            is_done=s.is_done | is_done_now,
            is_failed=s.is_failed | (can_refine & (~is_ok)),
        )

      return lax.switch(
          branch,
          (_do_db, _do_ns, _do_refine, lambda s: s),
          st._replace(is_failed=is_failed_now),
      )

    any_active = jnp.any((~carry.is_done) & (~carry.is_failed))
    return lax.cond(any_active, _run, lambda s: s, carry), None

  final_state, _ = lax.scan(_step, init_state, None, length=max_steps)
  return final_state


def _row_col_residual_ok(res: Array, ref: Array, tol: float) -> Array:
  """Checks ``max |res| <= tol * max |ref|`` on every row and every column."""
  r_abs = _max_abs_comp(lax.stop_gradient(res))
  f_abs = _max_abs_comp(lax.stop_gradient(ref))

  def _axis_ok(axis: int) -> Array:
    r_m = jnp.max(r_abs, axis=axis)
    f_m = jnp.max(f_abs, axis=axis)
    return jnp.all((f_m > 0.0) & jnp.isfinite(f_m) & (r_m <= tol * f_m), -1)

  return _axis_ok(-1) & _axis_ok(-2)


class _FirstSqrtState(NamedTuple):
  """State carried in ``_SqrtState.stage`` by ``_first_sqrt``."""

  y: Array  # Iterate converging to A_0^{1/2}.
  z: Array  # Iterate converging to A_0^{-1/2}.
  log2_yz_norm: Array  # Cached log2(||Y Z||_F) from the last inverse step.


def _first_sqrt(
    a0: Array, refine_tol: float, is_failed: Array
) -> tuple[Array, Array, Array]:
  """Computes ``A_1 = A_0^{1/2}`` and ``A_1^{-1} = A_0^{-1/2}``.

  Returns ``(A_1, A_1^{-1}, is_failed)``. Scaled Denman-Beavers steps on
  ``(Y, Z)``, which tend to ``(A_0^{1/2}, A_0^{-1/2})``, do most of the work,
  and ``_inv_sqrt_scan`` then finishes with Newton-Schulz steps and a degree-6
  Taylor refinement.

  The square root halves the angle of every eigenvalue, so every eigenvalue of
  ``A_1`` has a positive real part. The first halving in ``_half_angle_reduce``
  then runs on ``(I + cosh(L/2)) / 2`` with ``L = log(A_0)``, whose eigenvalues
  all have a real part above 1/2. Starting ``_half_angle_reduce`` directly from
  ``(A_0, A_0^{-1})`` would instead use ``(I + cosh(L)) / 2 = cosh^2(L/2)``,
  which is about ``delta^2 / 4`` for a unit eigenvalue of ``A_0`` at angle
  ``pi - delta``. That squares the distance to the branch cut and loses half the
  digits near it.
  """
  eye = _batched_eye_like(a0)
  max_e = 2.0 * _max_exp_half(a0.dtype)
  fi = dtypes.finfo(a0.dtype)
  # Empirical caps on Denman-Beavers steps per slice and on the scan length.
  max_db, max_steps = (14, 24) if int(fi.bits) >= 64 else (12, 22)
  # A_0 @ A_1^{-1} must match A_1 to about a third of the mantissa bits in every
  # row and column, which is about 5e-3 in float32 and 6e-6 in float64. This
  # empirical tolerance stays above the ~1e-3 cancellation error seen on stiff
  # float32 inputs, where a tolerance of sqrt(eps) can reject valid roots, and
  # still catches the order-one errors that appear when Denman-Beavers breaks
  # down on negative real eigenvalues.
  sqrt_res_tol = float(fi.eps) ** (1.0 / 3.0)

  def _step_db(
      st: _SqrtState, needs_db: Array
  ) -> tuple[Array, Array, Any, Array]:
    y, z, log2_yz_norm = st.stage
    y_s = _bwhere(needs_db, y, eye)
    z_s = _bwhere(needs_db, z, eye)
    is_first = st.db_steps == 0

    # The Denman-Beavers scale g = (||M^{-1}||_F / ||M||_F)^(1/4), with M = Y Z,
    # balances g^2 M against its inverse. The clamp keeps g, g * Y, and g^{-1}
    # times the inverses at least 2 bits below overflow (max_e).
    def _db_scales(
        lm: Array, lmi: Array, e_yz: Array, e_inv: Array
    ) -> tuple[Array, Array]:
      lo = jnp.maximum(-max_e, e_inv - (max_e - 2.0))
      hi = jnp.minimum(max_e, (max_e - 2.0) - e_yz)
      clipped = jnp.clip(0.25 * (lmi - lm), lo, hi)
      log2_g = jnp.where(lo <= hi, clipped, jnp.zeros_like(lm))[..., None, None]
      return lax.exp2(log2_g), lax.exp2(-log2_g)

    # The first Denman-Beavers step starts from (Y_0, Z_0) = (A_0, I), so it
    # factors A_0 once and forms Y_1 = (g A_0 + g^{-1} I) / 2 and the standard
    # Z_1 = (g I + g^{-1} A_0^{-1}) / 2.
    def _step_first(yz: tuple[Array, Array]) -> tuple[Array, Array, Array]:
      y_in, _ = yz
      lu, _, perm = lax_linalg.lu(lax.stop_gradient(y_in))
      y_inv, is_finite_lu = _inv_with_lu(y_in, lu, perm)
      ey, _ = _max_exp(y_in)
      eyi, _ = _max_exp(y_inv)
      lmi = _log2_frob(y_inv)
      lm = jnp.where(needs_db, log2_yz_norm, lmi)
      z0 = jnp.zeros_like(ey)
      g, g_inv = _db_scales(lm, lmi, jnp.maximum(ey, z0), jnp.maximum(eyi, z0))
      y_new = 0.5 * (g * y_in) + 0.5 * (g_inv * eye)
      z_std = 0.5 * (g * eye) + 0.5 * (g_inv * y_inv)
      # Near -I, g I and g^{-1} A_0^{-1} nearly cancel on the diagonal of Z_1,
      # leaving mostly the rounding error of A_0^{-1}. Where that happens, take
      # the value from the coupled solve A_0^{-1} Y_1, which equals Z_1 in exact
      # arithmetic but does its cancelling in Y_1, which is built from A_0
      # itself. Derivatives still follow the standard formula through z_std.
      eye_r = jnp.real(eye)
      z_std_sg = lax.stop_gradient(z_std)
      z_abs = _max_abs_comp(z_std_sg)
      yi_abs = _max_abs_comp(lax.stop_gradient(y_inv))
      scale_abs = 0.5 * g * eye_r + 0.5 * g_inv * yi_abs
      has_diag_cancel = (eye_r != 0.0) & (z_abs < 0.5 * scale_abs)
      needs_couple = is_finite_lu & jnp.any(has_diag_cancel, axis=(-2, -1))
      z_coupled = lax.cond(
          jnp.any(needs_couple),
          lambda yz_sg: lax_linalg.lu_solve(lu, perm, yz_sg[0]),
          lambda yz_sg: yz_sg[1],
          (lax.stop_gradient(y_new), z_std_sg),
      )
      z_prim = _bwhere(needs_couple, z_coupled, z_std_sg)
      is_finite_z = is_finite_lu & _all_finite(z_prim) & _all_finite(z_std)
      z_std_s = _bwhere(is_finite_z, z_std, eye)
      z_new = _bwhere(is_finite_z, z_prim, eye) + (
          z_std_s - lax.stop_gradient(z_std_s)
      )
      return y_new, z_new, is_finite_z

    # Later Denman-Beavers steps: Y_{k+1} = (g Y_k + g^{-1} Z_k^{-1}) / 2 and
    # Z_{k+1} = (g Z_k + g^{-1} Y_k^{-1}) / 2.
    def _step_later(yz: tuple[Array, Array]) -> tuple[Array, Array, Array]:
      y_in, z_in = yz
      inv_st, is_finite_st = _safe_inv(jnp.stack([y_in, z_in], axis=0))
      y_inv, z_inv = inv_st[0], inv_st[1]
      ey, _ = _max_exp(y_in)
      ez, _ = _max_exp(z_in)
      lmi, einv = _log2_frob_prod(z_inv, y_inv, max_e)
      g, g_inv = _db_scales(log2_yz_norm, lmi, jnp.maximum(ey, ez), einv)
      y_new = 0.5 * (g * y_in) + 0.5 * (g_inv * z_inv)
      z_new = 0.5 * (g * z_in) + 0.5 * (g_inv * y_inv)
      return y_new, z_new, is_finite_st[0] & is_finite_st[1]

    y_new, z_new, is_finite_inv = lax.cond(
        jnp.all((~needs_db) | is_first), _step_first, _step_later, (y_s, z_s)
    )
    is_finite_yz = is_finite_inv & _all_finite(y_new) & _all_finite(z_new)
    y_safe = _bwhere(is_finite_yz, y_new, eye)
    z_safe = _bwhere(is_finite_yz, z_new, eye)
    m_new = y_safe @ z_safe
    is_ok = is_finite_yz & _all_finite(m_new)
    lm_new = _log2_frob(_bwhere(is_ok, m_new, eye))
    return m_new, eye, _FirstSqrtState(y_safe, z_safe, lm_new), is_ok

  final = _inv_sqrt_scan(
      a0,
      _FirstSqrtState(a0, eye, _log2_frob(a0)),
      is_failed,
      refine_tol=refine_tol,
      max_steps=max_steps,
      max_db_per_round=max_db,
      step_db=_step_db,
  )
  stage = final.stage
  is_sqrt_failed = final.is_failed | (~final.is_done)
  # With H = (Y Z)^{-1/2}, setting A_1 = H Y and A_1^{-1} = Z H keeps
  # A_1 A_1^{-1} = H (Y Z) H = I even if rounding keeps Y and Z from commuting.
  h_safe = _bwhere(is_sqrt_failed, eye, final.h)
  a1 = h_safe @ _bwhere(is_sqrt_failed, eye, stage.y)
  a1i = _bwhere(is_sqrt_failed, eye, stage.z) @ h_safe
  is_sqrt_failed = is_sqrt_failed | (~_all_finite(a1)) | (~_all_finite(a1i))
  # When Denman-Beavers ran, check A_0 @ A_1^{-1} == A_1 in every row and
  # column. This catches negative real eigenvalues that the first Denman-Beavers
  # step cancels down to rounding error.
  needs_check = (~is_sqrt_failed) & (final.db_steps > 0)

  def _verify_sqrt(args: tuple[Array, Array, Array]) -> Array:
    a0_c, a1_c, a1i_c = (_bwhere(needs_check, x, eye) for x in args)
    return _row_col_residual_ok(a0_c @ a1i_c - a1_c, a1_c, sqrt_res_tol)

  is_sqrt_ok = lax.cond(
      jnp.any(needs_check),
      _verify_sqrt,
      lambda _: jnp.ones_like(is_sqrt_failed),
      (lax.stop_gradient(a0), lax.stop_gradient(a1), lax.stop_gradient(a1i)),
  )
  return a1, a1i, is_sqrt_failed | (needs_check & (~is_sqrt_ok))


class _HalfAngleState(NamedTuple):
  """State carried in ``_SqrtState.stage`` by ``_half_angle_reduce``."""

  m_orig: Array  # M = (I + C) / 2, whose inverse square root this round needs.
  d: Array  # sc * sinh(phi), where sc = 2^(halvings so far).
  scale: Array  # sc = 2^(halvings so far).


def _half_angle_reduce(
    a1_raw: Array,
    a1i_raw: Array,
    exp1: Array,
    refine_tol: float,
    c_thresh: float,
    is_failed: Array,
) -> tuple[Array, Array, Array, Array]:
  """Reduces ``(A_1, A_1^{-1})`` by repeated hyperbolic half-angle steps.

  Every eigenvalue of ``A_1`` has a positive real part (see ``_first_sqrt``).
  After Frobenius balancing, the pair is ``(exp(L/2), exp(-L/2))``. The scan
  starts from ``M = (I + cosh(L/2)) / 2 = cosh^2(L/4)`` and ``D = sinh(L/2)``,
  and each converged inverse square root ``H = M^{-1/2}`` halves the angle.
  After ``m`` halvings, with ``sc = 2^m`` and ``phi = L / (2 * sc)``, it carries
  ``C_m = cosh(phi)``, ``D_m = sc * sinh(phi)``, and ``H_last = sech(phi)``. The
  next ``M`` is ``(I + C_m) / 2 = cosh^2(phi / 2)``. When ``C_m`` is within
  ``c_thresh`` of ``I``, ``W = (1 / sc) D_m H_last = tanh(phi)`` and
  ``L = 2 * sc * atanh(W)``.

  Returns ``(W, scale, total_shift, is_failed)`` such that
  ``log(A) = scale * atanh(W) + total_shift * I``.
  """
  fi = dtypes.finfo(a1_raw.dtype)
  real_dtype = fi.dtype
  eye = _broadcastable_eye(a1_raw)
  max_exp_half = _max_exp_half(a1_raw.dtype)
  # Clamp the scaling exponent so g^2 and g^-2 stay within 2^(+-max_exp_half/2).
  max_log2_g = 0.25 * max_exp_half
  # Empirical caps on Denman-Beavers steps per halving and on the total scan
  # length across all halvings, which is sized for wide mixed-scale batches.
  max_db, max_steps = (10, 84) if int(fi.bits) >= 64 else (8, 48)

  # Rescale (A_1, A_1^{-1}) to equal Frobenius norms. The scale is continuous
  # because a power of two can leave a sqrt(2) mismatch on shears and Jordan
  # blocks. total_shift and the invariant H^2 M_0 = M (which needs g and g^-1 to
  # be reciprocals) rely on accurate exp2 values, which is why every exp2 call
  # here passes AccuracyMode.HIGHEST.
  acc = lax_internal.AccuracyMode.HIGHEST
  needs_reduce = ~is_failed
  log2_a1 = _log2_frob(_bwhere(needs_reduce, a1_raw, eye))
  log2_a1i = _log2_frob(_bwhere(needs_reduce, a1i_raw, eye))
  clipped_exp = jnp.clip(
      0.5 * (log2_a1 - log2_a1i), -max_exp_half, max_exp_half
  )
  balance_exp = jnp.where(needs_reduce, clipped_exp, jnp.zeros_like(log2_a1))
  a1 = a1_raw * lax.exp2(-balance_exp, accuracy=acc)[..., None, None]
  a1i = a1i_raw * lax.exp2(balance_exp, accuracy=acc)[..., None, None]
  total_shift = (exp1 + 2.0 * balance_exp) * math.log(2.0)

  m_cand = 0.5 * eye + (0.25 * a1 + 0.25 * a1i)
  d_cand = 0.5 * a1 - 0.5 * a1i
  is_finite_init = needs_reduce & _all_finite(m_cand) & _all_finite(d_cand)
  m_init = _bwhere(is_finite_init, m_cand, eye)
  d_init = _bwhere(is_finite_init, d_cand, jnp.zeros_like(a1))
  is_failed_init = ~is_finite_init

  # Product-form Denman-Beavers step: M_new = I/2 + (g^2 M + g^-2 M^{-1}) / 4
  # and H_new = H (g I + g^{-1} M^{-1}) / 2. This keeps H^2 M_0 = M for the
  # current halving round's starting M_0, so H -> M_0^{-1/2} as M -> I.
  def _step_db(
      st: _SqrtState, needs_db: Array
  ) -> tuple[Array, Array, Any, Array]:
    m_s = _bwhere(needs_db, st.m, eye)
    h_s = _bwhere(needs_db, st.h, eye)
    m_inv, is_finite = _safe_inv(m_s)
    log2_g = jnp.clip(
        0.25 * (_log2_frob(m_inv) - _log2_frob(m_s)), -max_log2_g, max_log2_g
    )
    g = lax.exp2(log2_g, accuracy=acc)[..., None, None]
    g_inv = lax.exp2(-log2_g, accuracy=acc)[..., None, None]
    m_new = 0.5 * eye + (0.25 * (g * g) * m_s + 0.25 * (g_inv * g_inv) * m_inv)
    h_factor = (0.5 * g) * eye + (0.5 * g_inv) * m_inv
    is_finite_hf = is_finite & _all_finite(h_factor)
    h_new = h_s @ _bwhere(is_finite_hf, h_factor, eye)
    is_ok = is_finite_hf & _all_finite(m_new) & _all_finite(h_new)
    return m_new, h_new, st.stage, is_ok

  # Each halving round ends when _inv_sqrt_scan finds h_k = M^{-1/2} = sech(phi)
  # for M = cosh^2(phi). Then C = M h_k = cosh(phi), and D h_k is sc * sinh(phi)
  # for the doubled sc. The reduction stops when ub(C - I) <= c_thresh.
  # Otherwise, the next halving round starts from
  # M = (I + C) / 2 = cosh^2(phi / 2).
  def _finish_round(
      stage: _HalfAngleState, h_k: Array, is_ready: Array
  ) -> tuple[Array, _HalfAngleState, Array, Array]:
    c_new = _bwhere(is_ready, stage.m_orig, eye) @ h_k
    d_new = _bwhere(is_ready, stage.d, jnp.zeros_like(stage.d)) @ h_k
    c_err = _safe_ub_and_frob(c_new - eye)[0]
    is_ok = jnp.isfinite(c_err) & _all_finite(d_new)
    is_finished = c_err <= c_thresh
    m_next = 0.5 * eye + 0.5 * c_new
    next_stage = _HalfAngleState(
        m_orig=m_next, d=d_new, scale=2.0 * stage.scale
    )
    return m_next, next_stage, is_finished, is_ok

  init_scale = jnp.ones_like(is_failed_init, dtype=real_dtype)
  init_stage = _HalfAngleState(m_orig=m_init, d=d_init, scale=init_scale)
  final = _inv_sqrt_scan(
      m_init,
      init_stage,
      is_failed_init,
      refine_tol=refine_tol,
      max_steps=max_steps,
      max_db_per_round=max_db,
      step_db=_step_db,
      finish_round=_finish_round,
  )
  stage = final.stage
  is_reduce_failed = final.is_failed | (~final.is_done)
  # W = (1 / sc) D_m H_last = tanh(phi) for the final angle (H_last = final.h).
  d_safe = _bwhere(is_reduce_failed, jnp.zeros_like(stage.d), stage.d)
  h_safe = _bwhere(is_reduce_failed, eye, final.h)
  w = ((1.0 / stage.scale)[..., None, None] * d_safe) @ h_safe
  return w, 2.0 * stage.scale, total_shift, is_reduce_failed | (~_all_finite(w))


def _nan_like(is_failed: Array, dtype: DTypeLike) -> Array:
  """Returns ``NaN`` where ``is_failed`` is true and ``1`` elsewhere.

  Complex dtypes get ``nan+nanj``. A ``jnp.nan`` literal or ``0.0 / 0.0`` that
  is masked out afterwards would not work: ``jax_debug_nans`` fires as soon as a
  ``NaN`` is created, even in a healthy slice that is later masked out, and
  ``checkify`` flags ``0.0 / 0.0`` as a division by zero. Taking ``sqrt(-1)``
  only where ``is_failed`` is true avoids both problems.
  """
  real_dtype = dtypes.finfo(dtype).dtype
  one_r = jnp.ones_like(is_failed, dtype=real_dtype)[..., None, None]
  nan_r = lax.sqrt(jnp.where(is_failed[..., None, None], -one_r, one_r))
  if dtypes.issubdtype(dtype, np.complexfloating):
    return lax.complex(nan_r, nan_r)
  return nan_r


def _prescale_1x1(a: Array) -> tuple[Array, Array, Array]:
  """Prescales ``(..., 1, 1)`` inputs and returns ``(a_s, e, is_failed)``."""
  a0 = a[..., 0, 0]
  if dtypes.issubdtype(a.dtype, np.complexfloating):
    re, im = jnp.real(a0), jnp.imag(a0)
    is_valid = jnp.isfinite(re) & jnp.isfinite(im) & ((re > 0.0) | (im != 0.0))
  else:
    is_valid = jnp.isfinite(a0) & (a0 > 0.0)
  safe_a = _bwhere(is_valid, a, jnp.ones_like(a))
  e_raw, _ = _max_exp(safe_a)
  # Inputs whose largest component is in [2^-4, 2^5) stay unscaled, so log(a)
  # near 1 keeps full accuracy. Only extreme values are rescaled, which keeps
  # complex |a|^2 from overflowing or underflowing.
  e = jnp.where(jnp.abs(e_raw) > 4.0, e_raw, jnp.zeros_like(e_raw))
  return _scale_by_pow2(safe_a, -e), e, ~is_valid


def _da_scale_exp(da: Array) -> Array:
  """Returns a power-of-two exponent that recenters the tangent ``da``.

  When the largest exponent among the real and imaginary parts of ``da`` exceeds
  ``_max_exp_half`` in magnitude, the result is the midpoint of the largest and
  smallest nonzero exponents. Otherwise it is zero.
  """
  da_sg = lax.stop_gradient(da)
  if dtypes.issubdtype(da_sg.dtype, np.complexfloating):
    comps = jnp.concatenate(
        [jnp.abs(jnp.real(da_sg)), jnp.abs(jnp.imag(da_sg))], axis=-1
    )
  else:
    comps = jnp.abs(da_sg)
  amax = jnp.max(comps, axis=(-2, -1))
  is_valid = (amax > 0.0) & jnp.isfinite(amax)
  safe_amax = jnp.where(is_valid, amax, jnp.ones_like(amax))
  e_max = jnp.floor(jnp.log2(safe_amax))
  is_nonzero = (comps > 0.0) & jnp.isfinite(comps)
  nz_comps = jnp.where(is_nonzero, comps, safe_amax[..., None, None])
  amin = jnp.min(nz_comps, axis=(-2, -1))
  tiny = float(dtypes.finfo(da.dtype).tiny)
  e_min = jnp.floor(jnp.log2(jnp.maximum(amin, tiny)))
  needs_scale = is_valid & (jnp.abs(e_max) > _max_exp_half(da.dtype))
  mid_exp = jnp.floor(0.5 * (e_max + e_min))
  return jnp.where(needs_scale, mid_exp, jnp.zeros_like(e_max))


def _prescale_for_logm(a: Array) -> tuple[Array, Array, Array]:
  """Prescales ``A`` by an exact power of two, ``A_0 = 2^{-exp1} A``.

  ``2^{exp1}`` is the geometric midpoint, rounded to a power of two, of the
  largest entry and the smallest row or column maximum. Inputs that are already
  near ``I`` keep ``exp1 = 0``, so ``A - I`` stays exact. Returns
  ``(A_0, exp1, is_failed)``.
  """
  eye = _broadcastable_eye(a)
  is_finite_a = _all_finite(a)
  a_clean = _bwhere(is_finite_a, a, eye)
  abs_c = _max_abs_comp(lax.stop_gradient(a_clean))
  row_max, col_max = jnp.max(abs_c, axis=-1), jnp.max(abs_c, axis=-2)
  r_hi = jnp.max(row_max, axis=-1)
  r_lo = jnp.minimum(jnp.min(row_max, axis=-1), jnp.min(col_max, axis=-1))

  # Slices with a non-finite entry or a zero row or column (so A is singular)
  # fail. Slices already near I keep exp1 = 0, so A - I stays exact.
  is_failed = (~is_finite_a) | (r_lo == 0.0)
  is_near_unit = (r_lo >= 0.5) & (r_hi <= 1.5)
  skip_scale = is_failed | is_near_unit

  tiny = float(dtypes.finfo(a.dtype).tiny)
  max_e1 = 2.0 * _max_exp_half(a.dtype)
  log2_hi = jnp.log2(jnp.maximum(r_hi, tiny))
  log2_lo = jnp.log2(jnp.maximum(r_lo, tiny))
  raw_exp1 = jnp.clip(jnp.round(0.5 * (log2_hi + log2_lo)), -max_e1, max_e1)
  exp1 = jnp.where(skip_scale, jnp.zeros_like(raw_exp1), raw_exp1)
  a0 = _bwhere(is_failed, eye, _scale_by_pow2(a_clean, -exp1))
  return a0, exp1, is_failed


def _logm_from_a0(
    a0: Array,
    exp1: Array,
    is_failed: Array,
    *,
    for_ad: bool = False,
) -> Array:
  """Evaluates ``log(A)`` from the prescaled ``A_0 = 2^{-exp1} A``.

  Each slice takes the fast path (``ub(A_0 - I) <= _FAST_THRESH``) or the
  general path, and a path's ``lax.cond`` is skipped when no slice needs it.
  Both paths end in ``log(A) = scale * atanh(W) + shift * I``.
  """
  real_dtype = dtypes.finfo(a0.dtype).dtype
  p = _params(real_dtype, for_ad=for_ad)
  eye = _broadcastable_eye(a0)
  # Slices take the fast path when ub(A_0 - I) <= _FAST_THRESH, after a cheaper
  # check on the largest entry of A_0 - I.
  z_sg = lax.stop_gradient(a0 - eye)
  z_max = jnp.max(_max_abs_comp(z_sg), axis=(-2, -1))
  is_fast_candidate = (~is_failed) & (z_max <= _FAST_THRESH)
  z_candidate = _bwhere(is_fast_candidate, z_sg, jnp.zeros_like(z_sg))
  use_fast = is_fast_candidate & (_ub_and_frob(z_candidate)[0] <= _FAST_THRESH)
  skip_general = is_failed | use_fast
  has_general = jnp.any(~skip_general)
  has_fast = jnp.any(use_fast)

  # The fast path uses log(A_0) = 2 atanh(W), so its scale is 2 and its shift is
  # the prescale's exp1 * log(2). They also stand in for the general path when
  # it is skipped.
  zeros_w = jnp.zeros_like(a0)
  twos = jnp.full_like(is_failed, 2.0, dtype=real_dtype)
  prescale_shift = exp1 * math.log(2.0)

  def _general_reduce(a_op: Array) -> tuple[Array, Array, Array, Array]:
    # Fast and failed slices enter _first_sqrt as I, marked as failed.
    a_s = _bwhere(skip_general, eye, a_op)
    a1, a1i, is_sqrt_failed = _first_sqrt(a_s, p.refine_tol, skip_general)
    return _half_angle_reduce(
        a1, a1i, exp1, p.refine_tol, p.c_thresh, is_sqrt_failed
    )

  def _fast_reduce(a_op: Array) -> Array:
    z_s = _bwhere(use_fast, a_op - eye, zeros_w)
    return _cayley_euler(z_s, p.euler_squarings)

  # Run each path only if some slice needs it, then select per slice.
  w_gen, scale_gen, shift_gen, is_failed_gen = lax.cond(
      has_general,
      _general_reduce,
      lambda _: (zeros_w, twos, prescale_shift, is_failed),
      a0,
  )
  w_fast = lax.cond(has_fast, _fast_reduce, lambda _: zeros_w, a0)
  w = _bwhere(use_fast, w_fast, w_gen)
  scale = jnp.where(use_fast, twos, scale_gen)
  shift = jnp.where(use_fast, prescale_shift, shift_gen)
  is_path_failed = jnp.where(use_fast, is_failed, is_failed_gen)
  w_safe = _bwhere(is_path_failed, zeros_w, w)
  l_mat = (
      scale[..., None, None] * _atanh_poly(w_safe, p.atanh_blocks)
      + shift[..., None, None] * eye
  )
  is_failed_out = is_path_failed | (~_all_finite(l_mat))
  return _bwhere(is_failed_out, _nan_like(is_failed_out, w.dtype), l_mat)


def _scalar_log(a_s: Array) -> Array:
  """High-accuracy scalar ``log`` for prescaled ``1x1`` inputs.

  Prescaling guarantees ``|a_s| >= 2^-4``, so ``log`` and ``log1p`` stay
  strictly inside their domains, and near ``|a_s| = 1`` the ``log1p`` argument
  has no cancellation error (``a_s - 1`` is exact there).
  ``AccuracyMode.HIGHEST`` keeps that accuracy on TPU v4, whose default ``log``
  (also used by XLA inside complex ``stablehlo.log``) is less precise.
  """
  acc = lax_internal.AccuracyMode.HIGHEST
  if dtypes.issubdtype(a_s.dtype, np.complexfloating):
    re, im = jnp.real(a_s), jnp.imag(a_s)
    a_hi = jnp.maximum(jnp.abs(re), jnp.abs(im))
    a_lo = jnp.minimum(jnp.abs(re), jnp.abs(im))
    r2 = a_hi * a_hi + a_lo * a_lo
    is_near_unit = (r2 >= 0.5) & (r2 <= 2.0)
    log_r = 0.5 * jnp.where(
        is_near_unit,
        lax.log1p((a_hi - 1.0) * (a_hi + 1.0) + a_lo * a_lo, accuracy=acc),
        lax.log(r2, accuracy=acc),
    )
    return lax.complex(log_r, jnp.arctan2(im, re))
  is_near_unit = (a_s >= 0.5) & (a_s <= 1.5)
  return jnp.where(
      is_near_unit,
      lax.log1p(a_s - 1.0, accuracy=acc),
      lax.log(a_s, accuracy=acc),
  )


@jit
@config.default_matmul_precision("highest")
def _logm_impl(a: Array) -> Array:
  """Computes ``log(A)`` for empty, ``1x1``, and ``N >= 2`` inputs."""
  if core.is_empty_shape(a.shape):
    return jnp.empty_like(a)
  if core.definitely_equal(a.shape[-1], 1):
    a_s, e, is_failed = _prescale_1x1(a)
    shift = (e[..., None, None] * math.log(2.0)).astype(a.dtype)
    nan_out = _nan_like(is_failed, a.dtype)
    return _bwhere(is_failed, nan_out, _scalar_log(a_s) + shift)
  return _logm_from_a0(*_prescale_for_logm(a))


def _logm_sharding_rule(name: str, *avals: core.ShapedArray):
  """Output sharding rule for ``_Logm`` and ``_LogmFrechet``.

  Only batch dimensions may be sharded, not the two matrix dimensions.
  """
  if any(a.sharding.spec.unreduced or a.sharding.spec.reduced for a in avals):
    # Work around linalg_sharding_rule, which slices `spec[:...]` instead of
    # `spec.partitions[:...]` and so raises a ValueError before call_ur_rule can
    # raise the standard NotImplementedError for unreduced or reduced axes.
    return avals[0].sharding
  return lax_linalg.linalg_sharding_rule(
      False, lambda *xs: xs[0].shape, (2,) * len(avals), name, *avals
  )


def _align_frechet(*xs: Array) -> tuple[Array, ...]:
  """Aligns explicit batch sharding and varying manual axes of operands.

  Under ``shard_map``, the Fréchet derivative's operands can have different
  varying manual axes (VMA), e.g. ``A`` replicated over a mesh axis and ``dA``
  varying along it. Aligning them here, outside ``_LogmFrechet``, keeps any
  inserted ``pvary`` visible to ``jax.linear_transpose`` (which transposes it to
  ``psum_invariant``) and respects ``jax_auto_pcast``.
  """
  avals = tuple(core.typeof(x) for x in xs)
  sharding = lax_utils.call_sharding_rule(
      _LogmFrechet,
      partial(lax_internal.broadcasting_sharding_rule, _LogmFrechet.name),
      None,
      None,
      *avals,
  )
  if sharding.mesh.explicit_axes:
    mat_spec = sharding.spec.partitions[avals[0].ndim - 2 :]
    if any(s is not None for s in mat_spec):
      _logm_sharding_rule(_LogmFrechet.name, *avals)
    xs = tuple(
        pjit.reshard(x, sharding) if a.sharding != sharding else x
        for x, a in zip(xs, avals)
    )
  return tuple(core.auto_insert_reshard(*xs))


@jit
@config.default_matmul_precision("highest")
def _logm_frechet_impl(a: Array, da: Array) -> Array:
  """Computes ``D logm(A)[dA]`` by forward-mode AD on the prescaled problem.

  ``A`` and ``dA`` are scaled by independent exact powers of two to keep both in
  range. Linearity in ``dA`` and ``log(2^e A) = log(A) + e log(2) I`` undo the
  scaling exactly.
  """
  if core.is_empty_shape(a.shape):
    return jnp.empty_like(da, dtype=a.dtype)
  e_d = _da_scale_exp(da)
  is_1x1 = core.definitely_equal(a.shape[-1], 1)
  prescale = _prescale_1x1 if is_1x1 else _prescale_for_logm
  a0, exp1, is_failed = prescale(a)
  da_s = _scale_by_pow2(_bwhere(is_failed, jnp.zeros_like(da), da), -e_d)
  if is_1x1:
    d_out_s = da_s / a0
  else:
    logm_a0 = lambda x: _logm_from_a0(x, exp1, is_failed, for_ad=True)
    _, d_out_s = jvp(logm_a0, (a0,), (da_s,))
  return _scale_by_pow2(d_out_s, e_d - exp1, factors=3)


def _logm_frechet(a: Array, da: Array) -> Array:
  """Computes ``D logm(a)[da]`` through the ``_LogmFrechet`` primitive."""
  a, da = _align_frechet(a, da)
  return _LogmFrechet(core.typeof(a), core.typeof(da))(a, da)


def _logm_out_aval(prim: _Logm | _LogmFrechet, *avals: core.ShapedArray):
  """Builds the output abstract value for ``_Logm`` and ``_LogmFrechet``.

  The result has the shape and dtype of ``avals[0]``, with ``weak_type=False``.
  Its sharding comes from ``_logm_sharding_rule`` and its varying manual axes
  from ``core.standard_vma_rule``.
  """
  sharding = lax_utils.call_sharding_rule(
      prim, partial(_logm_sharding_rule, prim.name), None, None, *avals
  )
  mat = lax_utils.manual_rule(
      prim, partial(core.standard_vma_rule, prim.name), None, False, *avals
  )
  return avals[0].update(
      weak_type=False, sharding=sharding, manual_axis_type=mat
  )


class _LogmFrechet(hijax.HiPrim):
  """HiJAX primitive for ``D logm(A)[dA]`` supporting batching and transpose."""

  name = "logm_frechet"
  skip_linearization_on_zero_tangents = True

  def __init__(self, a_aval: core.ShapedArray, da_aval: core.ShapedArray):
    self.in_avals = (a_aval, da_aval)
    self.out_aval = _logm_out_aval(self, a_aval, da_aval)
    self.params = {}
    super().__init__()

  def expand(self, a, da):  # pyrefly: ignore[bad-override]
    return _logm_frechet_impl(a, da)

  def transpose(self, out_ct, *maybe_accums):
    a, da_accum = maybe_accums
    assert not isinstance(a, ad.GradAccum)
    if not isinstance(da_accum, ad.GradAccum):
      return
    if isinstance(out_ct, ad_util.Zero):
      return
    # Use D logm(A)[G^T]^T (via tr(G^T D logm(A)[E]) == tr(D logm(A)[G^T] E))
    # rather than D logm(A^T)[G] so forward and reverse mode evaluate LU
    # pivots and failure masks on the same orientation of A.
    da_accum.accum(_logm_frechet(a, out_ct.mT).mT)

  def jvp(self, primals, tangents):
    (a, da), (ta, tda) = primals, tangents
    if isinstance(ta, ad_util.Zero) and isinstance(tda, ad_util.Zero):
      return self(a, da), ad_util.Zero(self.out_aval.to_tangent_aval())
    if isinstance(ta, ad_util.Zero):
      # The output is linear in da, so its tangent is D logm(A)[tda], which
      # scales tda on its own.
      return self(a, da), _logm_frechet(a, tda)
    a_aval, ta_aval = core.typeof(a), core.typeof(ta)
    if a_aval.sharding == ta_aval.sharding and a_aval.mat == ta_aval.mat:
      out, d2_out = jvp(lambda x: _logm_frechet_impl(x, da), (a,), (ta,))
    else:
      # Compute the primal with self so it keeps `self.out_aval`, and align only
      # the operands of the second-order term.
      out = self(a, da)
      a_al, da_al, ta_al = _align_frechet(a, da, ta)
      _, d2_out = jvp(lambda x: _logm_frechet_impl(x, da_al), (a_al,), (ta_al,))
    if not isinstance(tda, ad_util.Zero):
      d2_out, tda_term = _align_frechet(d2_out, _logm_frechet(a, tda))
      d2_out = d2_out + tda_term
    return out, d2_out

  lin, linearized = hijax.linearize_from_jvp
  vjp_fwd, vjp_bwd_retval = hijax.vjp_from_lin

  def batch(self, axis_data, args, dims):
    """``vmap`` rule: the mapped axis becomes the leading batch axis."""
    if all(d is None for d in dims):
      return self(*args), None
    a, da = hijax.bdims_at_front(axis_data, args, dims)
    return _logm_frechet(a, da), 0


class _Logm(hijax.HiPrim):
  """HiJAX primitive for ``logm`` that keeps batching native under vmap and AD.

  As with ``jax._src.numpy.ufuncs.Ldexp``, a primitive lets ``vmap(logm)``,
  ``vmap(jvp(logm))``, and ``vmap(grad(logm))`` lower like a direct batched call
  instead of turning each ``lax.cond`` and ``lax.switch`` into a select over all
  branches. Reverse mode goes through ``_LogmFrechet.transpose`` and saves
  nothing from the scan.
  """

  name = "logm"
  skip_linearization_on_zero_tangents = True

  def __init__(self, a_aval: core.ShapedArray):
    self.in_avals = (a_aval,)
    self.out_aval = _logm_out_aval(self, a_aval)
    self.params = {}
    super().__init__()

  def expand(self, a):  # pyrefly: ignore[bad-override]
    return _logm_impl(a)

  def lin(self, nzs_in, /, *args):  # pyrefly: ignore[bad-override]
    del nzs_in
    (a,) = args
    return self(a), (a,)

  def linearized(self, res, /, *tangents):  # pyrefly: ignore[bad-override]
    (a,) = res
    (da,) = tangents
    if isinstance(da, ad_util.Zero):
      return ad_util.Zero(self.out_aval.to_tangent_aval())
    return _logm_frechet(a, da)

  jvp = hijax.jvp_from_lin
  vjp_fwd, vjp_bwd_retval = hijax.vjp_from_lin

  def batch(self, axis_data, args, dims):
    """``vmap`` rule: the mapped axis becomes the leading batch axis."""
    if all(d is None for d in dims):
      return self(*args), None
    (a,) = hijax.bdims_at_front(axis_data, args, dims)
    return _Logm(core.typeof(a))(a), 0


# `_logm_impl` and `_logm_frechet_impl` carry `@jit` themselves, rather than
# this wrapper, so that eager JVP and VJP calls, which enter through
# `linearized` and `transpose`, still compile as one program.
def logm(A: ArrayLike) -> Array:
  r"""Compute the principal matrix logarithm.

  JAX implementation of :func:`scipy.linalg.logm`.

  The principal matrix logarithm is the unique matrix :math:`L` satisfying
  :math:`\exp(L) = A` whose eigenvalues have imaginary parts strictly in
  :math:`(-\pi, \pi)`.

  Args:
    A: array of shape ``(..., N, N)`` representing a (batched) square matrix.

  Returns:
    An array of shape ``(..., N, N)`` containing the principal matrix logarithm
    of ``A``, with the same floating-point or complex dtype as ``A``. Integer
    inputs are promoted to floating point, and ``float16``/``bfloat16`` inputs
    are computed in ``float32`` and cast back.

  Notes:
    - Unlike :func:`scipy.linalg.logm`, which may return a complex result for a
      real input, ``logm`` keeps the input's floating or complex dtype. SciPy's
      deprecated ``disp`` argument is not supported.
    - Matrices with an eigenvalue on :math:`(-\infty, 0]` return ``NaN``, even
      for complex inputs, so ``logm([[-1. + 0.j]])`` is ``NaN``, not ``i * pi``.
      Eigenvalues within rounding error of that half-line may instead give
      finite results with imaginary parts near :math:`\pm\pi`. Severely
      ill-conditioned or non-normal matrices may also return ``NaN`` rather than
      an inaccurate result.
    - Instead of a Schur decomposition, ``logm`` uses Denman-Beavers square
      roots [1]_ [2]_, Newton-Schulz iterations, and a Paterson-Stockmeyer [3]_
      polynomial for ``atanh`` (see [4]_), so it runs on CPU, GPU, and TPU.
    - ``jax.jvp(jax.scipy.linalg.logm, (A,), (E,))`` computes the Fréchet
      derivative of the matrix logarithm at ``A`` in direction ``E``.

  References:
    .. [1] E. D. Denman and A. N. Beavers Jr. (1976),
           "The matrix sign function and computations in systems",
           Applied Mathematics and Computation.
    .. [2] S. H. Cheng, N. J. Higham, C. S. Kenney, and A. J. Laub (2001),
           "Approximating the logarithm of a matrix to specified accuracy",
           SIAM Journal on Matrix Analysis and Applications.
    .. [3] M. S. Paterson and L. J. Stockmeyer (1973),
           "On the number of nonscalar multiplications necessary to evaluate
           polynomials", SIAM Journal on Computing.
    .. [4] N. J. Higham (2008),
           "Functions of Matrices: Theory and Computation", SIAM.

  See Also:
    - :func:`jax.scipy.linalg.expm`: Matrix exponential (inverse of ``logm``).
    - :func:`jax.scipy.linalg.sqrtm`: Matrix square root.

  Examples:
    The logarithm of a positive matrix, checked by round-tripping through
    :func:`~jax.scipy.linalg.expm`:

    >>> A = jnp.array([[1.0, 3.0],
    ...                [1.0, 4.0]])
    >>> L = jax.scipy.linalg.logm(A)
    >>> with jnp.printoptions(precision=4, suppress=True):
    ...   print(L)
    [[-1.0257  2.0514]
     [ 0.6838  1.0257]]
    >>> jnp.allclose(jax.scipy.linalg.expm(L), A, atol=1e-5)
    Array(True, dtype=bool)

    A real 2D rotation matrix has a real skew-symmetric logarithm:

    >>> theta = 0.75
    >>> R = jnp.array([[jnp.cos(theta), -jnp.sin(theta)],
    ...                [jnp.sin(theta),  jnp.cos(theta)]])
    >>> with jnp.printoptions(precision=4, suppress=True):
    ...   print(jax.scipy.linalg.logm(R))
    [[ 0.   -0.75]
     [ 0.75  0.  ]]

    Inputs with negative real eigenvalues return ``NaN`` without affecting
    other slices in a batch:

    >>> bad = jnp.array([[-1.0, 0.0], [0.0, 2.0]])
    >>> with jnp.printoptions(precision=4, suppress=True):
    ...   print(jax.scipy.linalg.logm(jnp.stack([A, bad])))
    [[[-1.0257  2.0514]
      [ 0.6838  1.0257]]
    <BLANKLINE>
     [[    nan     nan]
      [    nan     nan]]]

    Complex inputs support eigenvalues anywhere off :math:`(-\infty, 0]`:

    >>> z = 2.0 * jnp.exp(1j * 2.5)
    >>> with jnp.printoptions(precision=4, suppress=True):
    ...   print(jax.scipy.linalg.logm(jnp.array([[z, 0.0], [0.0, 2.0]])))
    [[0.6931+2.5j 0.    +0.j ]
     [0.    +0.j  0.6931+0.j ]]
  """
  A = ensure_arraylike("scipy.linalg.logm", A)
  (A,) = promote_dtypes_inexact(A)
  if A.ndim < 2 or A.shape[-1] != A.shape[-2]:
    raise ValueError(
        f"Expected A to be a (batched) square matrix, got {A.shape=}."
    )
  orig_dtype = A.dtype
  # lax.linalg.lu requires at least float32, so float16 and bfloat16 inputs are
  # computed in float32 and cast back, as in jax.scipy.special. This keeps the
  # float16 support that scipy.linalg.logm has.
  if orig_dtype in (jnp.float16, jnp.bfloat16):
    work_dtype = jnp.float32
  elif orig_dtype in (jnp.float32, jnp.float64, jnp.complex64, jnp.complex128):
    work_dtype = orig_dtype
  else:
    raise TypeError(f"Unsupported dtype for logm: {orig_dtype}.")
  a = A.astype(work_dtype)
  return _Logm(core.typeof(a))(a).astype(orig_dtype)
