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

import fractions
import functools
import math

from absl.testing import absltest
import jax
from jax import export as jexport
from jax import grad, jit, jvp, vmap
from jax import numpy as jnp
from jax import scipy as jsp
from jax._src import config
from jax._src import core
from jax._src import test_util as jtu
from jax._src.scipy import logm as logm_internal
from jax.experimental import checkify
import numpy as np
import scipy.linalg as osp_linalg

config.parse_flags_with_absl()

float_types = jtu.dtypes.floating
complex_types = jtu.dtypes.complex
int_types = jtu.dtypes.all_integer
inexact_types = float_types + complex_types

P = jax.sharding.PartitionSpec
_LOGM_JIT = jit(jsp.linalg.logm)
_VMAP_LOGM_JIT = jit(vmap(jsp.linalg.logm))
_EXPM_JIT = jit(jsp.linalg.expm)
_EXPM_TRI_JIT = jit(lambda m: jsp.linalg.expm(m, upper_triangular=True))
_JVP_LOGM = jit(lambda a, e: jvp(jsp.linalg.logm, (a,), (e,))[1])
_VJP_LOGM = jit(lambda a, ct: jax.vjp(jsp.linalg.logm, a)[1](ct)[0])
_TINY64 = float(np.finfo(np.float64).tiny)


@jit
def _logm_fwd_and_ad(x):
  eye = jnp.eye(x.shape[-1], dtype=x.dtype)
  out, tangent = jvp(jsp.linalg.logm, (x,), (eye,))
  cotangent = grad(lambda z: jnp.real(jnp.sum(jsp.linalg.logm(z))))(x)
  return out, tangent, cotangent


def _fd_step_and_tol(dtype, *, scale: float = 1.0) -> tuple[float, float]:
  """Returns centered-difference step ``scale * eps^(1/3)`` and error tol.

  A step of order ``eps^(1/3)`` minimizes the ``O(h^2 + eps / h)`` centered
  finite-difference error.
  """
  eps = _eps(dtype)
  step = scale * (eps ** (1.0 / 3.0))
  return step, 128.0 * (step * step + eps / step)


def _is_f64(dtype) -> bool:
  return np.finfo(dtype).dtype == np.float64


def _is_complex(dtype) -> bool:
  return np.issubdtype(dtype, np.complexfloating)


def _eps(dtype) -> float:
  return float(np.finfo(dtype).eps)


def _ref_dtype(dtype):
  return np.complex128 if _is_complex(dtype) else np.float64


def _roundoff(n: int, dtype, factor: float = 64.0) -> float:
  """Rounding-error tolerance ``factor * max(n, 1) * eps``."""
  return factor * max(n, 1) * _eps(dtype)


def _scaled_frob(x: np.ndarray) -> float:
  """Overflow-safe Frobenius norm in float64/complex128."""
  x64 = np.asarray(x, dtype=_ref_dtype(x.dtype))
  if x64.size == 0:
    return 0.0
  s = float(np.max(np.abs(x64)))
  if s == 0.0 or not math.isfinite(s):
    return s
  return s * float(np.linalg.norm(x64 / s))


def _frechet_norm_normal(eigs: np.ndarray) -> float:
  """Operator norm of ``D logm`` given a normal matrix's eigenvalues.

  Returns the largest value of ``|(log(e_i) - log(e_j)) / (e_i - e_j)|`` over
  all pairs ``(i, j)`` in ``eigs``, using the limit ``|1 / e_i|`` when
  ``e_i == e_j``. This is the exact Frobenius-norm sensitivity of ``logm`` at
  any normal matrix with those eigenvalues.
  """
  eigs = np.asarray(eigs, dtype=np.complex128)
  logs = np.log(eigs)
  de = eigs[:, None] - eigs[None, :]
  dl = logs[:, None] - logs[None, :]
  mag = np.maximum(np.abs(eigs[:, None]), np.abs(eigs[None, :]))
  # Crossover where O(|de/e|) truncation of 1/e equals O(eps/|de/e|) rounding in
  # dl/de. |dl.imag| < pi avoids merging pairs that straddle (-inf, 0].
  tol = math.sqrt(_eps(np.float64)) * mag
  is_same = (np.abs(de) <= tol) & (np.abs(dl.imag) < np.pi)
  safe_de = np.where(is_same, 1.0, de)
  div = np.where(is_same, 1.0 / eigs[:, None], dl / safe_de)
  return float(np.max(np.abs(div)))


def _normal_kappa_log(
    a64: np.ndarray, eigs: np.ndarray, ref: np.ndarray
) -> float:
  """Exact Frobenius-norm condition number of ``logm`` at a normal matrix."""
  denom = max(_scaled_frob(ref), _TINY64)
  return _scaled_frob(a64) * _frechet_norm_normal(eigs) / denom


def _rot2x2(theta: float, dtype=np.float64) -> np.ndarray:
  c, s = math.cos(theta), math.sin(theta)
  return np.array([[c, -s], [s, c]], dtype=dtype)


def _reflect2x2(theta: float, dtype=np.float64) -> np.ndarray:
  """2x2 reflection across the line at angle ``theta / 2``."""
  c, s = math.cos(theta), math.sin(theta)
  return np.array([[c, s], [s, -c]], dtype=dtype)


def _randn(rng, shape, dtype, *, unit_norm: bool = False) -> np.ndarray:
  m = rng.standard_normal(shape)
  if _is_complex(dtype):
    m = m + 1j * rng.standard_normal(shape)
  if unit_norm:
    smax = np.linalg.norm(m, ord=2, axis=(-2, -1), keepdims=True)
    m = m / np.maximum(smax, 1.0)
  return m


def _rand_unitary(rng, n: int, dtype) -> np.ndarray:
  q, _ = np.linalg.qr(_randn(rng, (n, n), dtype))
  return q


def _spd(rng, n: int, kappa: float, dtype) -> np.ndarray:
  q = _rand_unitary(rng, n, dtype)
  kh = math.sqrt(kappa)
  eigs = np.geomspace(1.0 / kh, kh, n)
  return (q * eigs[None, :]) @ q.conj().T


def _ref_logm(a, dtype) -> np.ndarray:
  """Double-precision SciPy ``logm``; asserts a real result for real dtypes."""
  a64 = np.asarray(a, dtype=_ref_dtype(dtype))
  n = a64.shape[-1]
  with jtu.ignore_warning(category=Warning):
    if a64.ndim > 2:
      flat = a64.reshape((-1, n, n))
      out = np.stack([osp_linalg.logm(m) for m in flat]).reshape(a64.shape)
    else:
      out = osp_linalg.logm(a64)
  if _is_complex(dtype):
    return out
  if np.iscomplexobj(out):
    im_max = float(np.max(np.abs(out.imag)))
    re_max = max(float(np.max(np.abs(out.real))), 1.0)
    assert im_max <= 1e-10 * re_max, f"Unexpected complex logm: im={im_max}"
    out = out.real
  return np.asarray(out, dtype=np.float64)


def _ref_frechet(a, e, dtype) -> np.ndarray:
  """Reference ``D logm(A)[E]`` from SciPy, via a 2n x 2n block matrix.

  ``logm([[A, E], [0, A]])`` has ``D logm(A)[E]`` as its top-right block.
  """
  ref_dt = _ref_dtype(dtype)
  a64 = np.asarray(a, dtype=ref_dt)
  e64 = np.asarray(e, dtype=ref_dt)
  n = a64.shape[-1]
  block = np.block([[a64, e64], [np.zeros_like(a64), a64]])
  return _ref_logm(block, dtype)[:n, n:]


class LogmTest(jtu.JaxTestCase):

  def _assert_all_nan(self, arr, dtype):
    arr = np.asarray(arr)
    self.assertEqual(arr.dtype, dtype)
    self.assertTrue(np.all(np.isnan(arr.real)))
    if _is_complex(dtype):
      self.assertTrue(np.all(np.isnan(arr.imag)))

  def _assert_norm_close(self, got, ref, tol: float, *, msg: str = ""):
    """Per-slice Frobenius norm check ``||got - ref||_F <= tol * ||ref||_F``."""
    g_arr, r_arr = np.asarray(got), np.asarray(ref)
    is_cplx = _is_complex(g_arr.dtype) or _is_complex(r_arr.dtype)
    ref_dt = np.complex128 if is_cplx else np.float64
    g64, r64 = g_arr.astype(ref_dt), r_arr.astype(ref_dt)
    self.assertEqual(g64.shape, r64.shape)
    suffix = f": {msg}" if msg else ""
    self.assertTrue(np.all(np.isfinite(g64)), f"Non-finite output{suffix}")
    self.assertTrue(np.all(np.isfinite(r64)), f"Non-finite reference{suffix}")
    if g64.ndim > 2:
      n = g64.shape[-1]
      g_flat, r_flat = g64.reshape((-1, n, n)), r64.reshape((-1, n, n))
      for idx in range(g_flat.shape[0]):
        self._assert_norm_close(
            g_flat[idx], r_flat[idx], tol, msg=f"{msg}[{idx}]"
        )
      return
    err, denom = _scaled_frob(g64 - r64), _scaled_frob(r64)
    limit = tol * max(denom, _TINY64)
    self.assertTrue(math.isfinite(err) and math.isfinite(limit), msg or None)
    self.assertLessEqual(err, limit, msg or None)

  def _assert_rel_close(self, got, ref, rtol: float):
    self.assertAllClose(got, ref, rtol=rtol, atol=0.0)

  def _assert_abs_close(self, got, ref, atol: float):
    self.assertAllClose(got, ref, rtol=0.0, atol=atol)

  def _assert_within_budget(self, diff, budget, label: str):
    max_excess = float(np.max(diff - budget))
    self.assertTrue(
        np.all(diff <= budget), f"{label} max violation={max_excess:.3e}"
    )

  def _assert_entrywise_close(self, got, ref, *, rtol: float, atol: float):
    """Uses ``rtol`` on nonzero ``ref`` entries and ``atol`` on zero entries."""
    g64, r64 = np.asarray(got), np.asarray(ref)
    is_nonzero = r64 != 0.0
    if np.any(is_nonzero):
      self._assert_rel_close(g64[is_nonzero], r64[is_nonzero], rtol)
    is_zero = ~is_nonzero
    if np.any(is_zero):
      self._assert_abs_close(g64[is_zero], r64[is_zero], atol)

  def _assert_backward_ok(
      self,
      l_got,
      a_mat,
      dtype,
      *,
      tol: float | None = None,
      strip_margin: float = 0.0,
  ):
    """Checks that ``L`` is a principal logarithm of ``A``.

    SciPy's ``expm(L)`` must match ``A``, and every eigenvalue of ``L`` must
    have ``|imag| < pi + strip_margin``.
    """
    ref_dt = _ref_dtype(dtype)
    l64 = np.asarray(l_got, dtype=ref_dt)
    a64 = np.asarray(a_mat, dtype=ref_dt)
    self.assertTrue(np.all(np.isfinite(l64)))
    eigs = np.linalg.eigvals(l64.astype(np.complex128))
    self.assertTrue(np.all(np.abs(eigs.imag) < np.pi + strip_margin))
    base = _roundoff(a64.shape[-1], dtype) if tol is None else tol
    # Heuristic expm sensitivity: a relative error rel in L changes expm(L) by
    # about ||L||_F * rel * ||A||_F (exact for normal L).
    bw_tol = base * max(1.0, _scaled_frob(l64))
    self._assert_norm_close(osp_linalg.expm(l64), a64, bw_tol)

  def _assert_adjoint_close(self, a, e, ct, dtype):
    """Checks that the VJP is the transpose of the JVP at ``A``.

    Compares ``sum(G * J[E])`` with ``sum(J^T[G] * E)`` relative to
    ``||G|| ||J[E]|| + ||J^T[G]|| ||E||``.
    """
    ref_dt = _ref_dtype(dtype)
    je = np.asarray(_JVP_LOGM(a, e), dtype=ref_dt)
    jtg = np.asarray(_VJP_LOGM(a, ct), dtype=ref_dt)
    e64, ct64 = np.asarray(e, dtype=ref_dt), np.asarray(ct, dtype=ref_dt)
    self.assertTrue(np.all(np.isfinite(je)) and np.all(np.isfinite(jtg)))
    lhs, rhs = complex(np.sum(ct64 * je)), complex(np.sum(jtg * e64))
    scale = (
        _scaled_frob(ct64) * _scaled_frob(je)
        + _scaled_frob(jtg) * _scaled_frob(e64)
    )
    err = abs(lhs - rhs)
    tol = _roundoff(a.shape[-1], dtype)
    self.assertLessEqual(
        err, tol * max(scale, _TINY64), f"adjoint: err={err:.3e}, s={scale:.3e}"
    )

  def _assert_same_conditionals(self, hlo_vmap: str, hlo_batch: str):
    """Checks that vmap keeps cond/switch instead of collapsing to select."""
    count = lambda s: s.count("stablehlo.if") + s.count("stablehlo.case")
    batch_count = count(hlo_batch)
    self.assertGreater(batch_count, 0)
    self.assertEqual(count(hlo_vmap), batch_count)

  def _assert_accurate_or_nan(self, a_mat, dtype):
    """For hard non-normal inputs: accurate and principal, or all NaN."""
    got = np.asarray(_LOGM_JIT(a_mat))
    if np.all(np.isfinite(got)):
      ref = _ref_logm(a_mat, dtype)
      # These inputs can have condition numbers up to 1e6, hence the loose cap.
      # It stays well below 1 so an all-zero or wrong-branch result still fails.
      cap = 1e-4 if _is_f64(dtype) else 2e-2
      self._assert_norm_close(got, ref, cap)
      eigs = np.linalg.eigvals(got.astype(np.complex128))
      self.assertTrue(np.all(np.abs(eigs.imag) < np.pi))
    else:
      self._assert_all_nan(got, dtype)

  @jtu.sample_product(
      shape=[
          (1, 1),
          (2, 2),
          (4, 4),
          (16, 16),
          (50, 50),
          (2, 4, 4),
          (2, 3, 5, 5),
      ],
      dtype=inexact_types,
  )
  def testLogm(self, shape, dtype):
    rng = jtu.rand_default(self.rng())
    n = shape[-1]

    def _make_well_posed():
      # Normalize by the spectral norm so that large n still takes the general
      # path; normalizing by the 1-norm would shrink ||G||_2 by O(1/sqrt(n)).
      g = rng(shape, dtype)
      smax = np.linalg.norm(g, ord=2, axis=(-2, -1), keepdims=True)
      g = g / np.maximum(smax, 1.0) * 1.5
      if g.ndim > 2:
        flat = g.reshape((-1, n, n))
        a = np.stack([osp_linalg.expm(m) for m in flat]).reshape(g.shape)
      else:
        a = osp_linalg.expm(g)
      return [a.astype(dtype)]

    # Compare with SciPy entrywise, and check that jit and eager results agree.
    # Allow 2x the default tolerance for entrywise comparison on expm(1.5 G),
    # whose condition number can reach ~exp(3) ~= 20.
    tol = 2.0 * _roundoff(n, dtype)
    osp_fun = lambda a: _ref_logm(a, dtype).astype(dtype)
    self._CheckAgainstNumpy(osp_fun, jsp.linalg.logm, _make_well_posed, tol=tol)
    self._CompileAndCheck(jsp.linalg.logm, _make_well_posed, tol=tol)

  @jtu.sample_product(n=[1, 2, 4, 32], dtype=inexact_types)
  def testLogmExpmRoundTripAndIdentities(self, n, dtype):
    rng = self.rng()
    tol = _roundoff(n, dtype)
    # JAX's expm (Padé scaling-and-squaring) adds its own error, so allow 2x.
    interop_tol = 2.0 * tol
    g_unit = _randn(rng, (n, n), dtype, unit_norm=True)

    with self.subTest("expm_logm_roundtrip"):
      # Sample near I, near the 0.5 fast-path cutoff (exp(0.4) - 1 ~= 0.49),
      # and farther out. Keeping ||X||_2 < pi ensures X is the principal log.
      for target_norm in (0.05, 0.4, 1.2, 2.4):
        x = (target_norm * g_unit).astype(dtype)
        a = _EXPM_JIT(x)
        l_a = _LOGM_JIT(a)
        self._assert_norm_close(l_a, x, interop_tol)
        self._assert_backward_ok(l_a, a, dtype, tol=tol)
        self._assert_norm_close(_EXPM_JIT(l_a), a, interop_tol)

    with self.subTest("triangular_and_skew"):
      # Upper-triangular and skew-Hermitian rotation round-trips.
      x_tri = np.triu(0.6 * g_unit).astype(dtype)
      a_tri = _EXPM_TRI_JIT(x_tri)
      l_tri = _LOGM_JIT(a_tri)
      self._assert_norm_close(l_tri, x_tri, interop_tol)
      self._assert_backward_ok(l_tri, a_tri, dtype, tol=tol)

      if n >= 2:
        skew = g_unit - g_unit.conj().T
        skew_norm = float(np.linalg.norm(skew, 2))
        self.assertGreater(skew_norm, 0.0)
        x_skew = (0.9 * np.pi * skew / skew_norm).astype(dtype)
        a_rot = _EXPM_JIT(x_skew)
        l_rot = _LOGM_JIT(a_rot)
        # Extra allowance near the branch cut (angles reach 0.9 pi).
        self._assert_norm_close(l_rot, x_skew, 4.0 * interop_tol)
        self._assert_backward_ok(l_rot, a_rot, dtype, tol=2.0 * tol)

    with self.subTest("direct_roundtrip"):
      # Round trips starting from A: moderate SPD, near I, and a 2x2 rotation
      # in the left half-plane (2.5 rad > pi / 2).
      direct_cases = [
          _spd(rng, n, 1e2, dtype).astype(dtype),
          (np.eye(n) + 0.3 * g_unit).astype(dtype),
      ]
      if n == 2:
        direct_cases.append(_rot2x2(2.5, dtype))
      for a_dir in direct_cases:
        l_dir = _LOGM_JIT(a_dir)
        self._assert_backward_ok(l_dir, a_dir, dtype, tol=tol)
        e_dir = _EXPM_JIT(l_dir)
        self._assert_norm_close(e_dir, a_dir, interop_tol)
        self._assert_norm_close(_LOGM_JIT(e_dir), l_dir, 2.0 * interop_tol)

    with self.subTest("identities"):
      # Algebraic identities on a general non-symmetric matrix A = expm(1.2 G).
      a = osp_linalg.expm(1.2 * g_unit).astype(dtype)
      l_a = _LOGM_JIT(a)
      a_inv = np.linalg.inv(a.astype(_ref_dtype(dtype))).astype(dtype)
      self._assert_norm_close(_LOGM_JIT(a_inv), -l_a, tol)
      self._assert_norm_close(_LOGM_JIT(a.T), l_a.T, tol)
      self._assert_norm_close(_LOGM_JIT(a.conj().T), l_a.conj().T, tol)
      eye = np.eye(n, dtype=dtype)
      for c in (1e-8, 1e8):
        a_c = (c * a).astype(dtype)
        shifted = l_a + np.log(c).astype(dtype) * eye
        self._assert_norm_close(_LOGM_JIT(a_c), shifted, tol)
      q = _rand_unitary(rng, n, dtype).astype(dtype)
      a_sim = q @ a @ q.conj().T
      expected_sim = q @ np.asarray(l_a) @ q.conj().T
      self._assert_norm_close(_LOGM_JIT(a_sim), expected_sim, tol)
      if n == 2:
        b = osp_linalg.expm(0.8 * _randn(rng, (n, n), dtype) / n).astype(dtype)
        ab = osp_linalg.block_diag(a, b).astype(dtype)
        l_b = np.asarray(_LOGM_JIT(b))
        expected_bd = osp_linalg.block_diag(np.asarray(l_a), l_b)
        self._assert_norm_close(_LOGM_JIT(ab), expected_bd, tol)

  @jtu.sample_product(n=[2, 4, 32], dtype=inexact_types)
  def testLogmConditionedAccuracy(self, n, dtype):
    rng = self.rng()
    is_f64 = _is_f64(dtype)
    is_cplx = _is_complex(dtype)
    ref_dt = _ref_dtype(dtype)
    base_tol = _roundoff(n, dtype)

    def _check(a_mat, *, is_normal: bool, msg: str = ""):
      a_d = np.asarray(a_mat, dtype=dtype)
      a64 = a_d.astype(ref_dt)
      r64 = _ref_logm(a64, dtype)
      got = np.asarray(_LOGM_JIT(jnp.asarray(a_d)))
      self.assertEqual(got.dtype, dtype)
      if is_normal:
        eigs_d = np.linalg.eigvals(a64.astype(np.complex128))
        sens = _normal_kappa_log(a64, eigs_d, r64)
      else:
        sens = 2.0 * float(np.linalg.cond(a64))
      # Cap at 0.05 so a zero or degenerate result always fails.
      fwd_tol = min(0.05, base_tol * max(sens, 1.0))
      self._assert_norm_close(got, r64, fwd_tol, msg=msg)
      bw_tol = _roundoff(n + 4, dtype, factor=256.0)
      self._assert_backward_ok(got, a64, dtype, tol=bw_tol)

    for kappa in ((1e2, 1e6, 1e10) if is_f64 else (1e2, 1e4, 1e6)):
      _check(_spd(rng, n, kappa, dtype), is_normal=True, msg=f"spd({kappa:g})")

    for scale in (2.0, 6.0):
      a_exp = osp_linalg.expm(scale * _randn(rng, (n, n), dtype) / math.sqrt(n))
      eigs_a = np.linalg.eigvals(a_exp)
      has_neg_real = np.any((eigs_a.real <= 0) & (np.abs(eigs_a.imag) < 1e-6))
      if not is_cplx and has_neg_real:
        continue
      _check(a_exp, is_normal=False, msg=f"expm({scale})")

    # I + 0.3 G puts the eigenvalues near 1, in the right half-plane.
    g_rhp = _randn(rng, (n, n), dtype) / math.sqrt(n)
    _check(np.eye(n) + 0.3 * g_rhp, is_normal=False)
    g_u = _randn(rng, (n, n), dtype)
    skew = g_u - g_u.conj().T
    unitary = osp_linalg.expm(3.0 * skew / np.linalg.norm(skew, 2))
    _check(unitary, is_normal=True)

    # Extreme positive scalings, against the spectral log Q log(sc D) Q^H.
    q = _rand_unitary(rng, n, dtype)
    eigs_base = np.geomspace(0.1, 10.0, n)
    base_spd = (q * eigs_base[None, :]) @ q.conj().T
    for sc in (1e-20, 1e20):
      a_sc = (sc * base_spd).astype(dtype)
      log_eigs = np.log(sc * eigs_base)[None, :]
      expected = (q * log_eigs) @ q.conj().T
      self._assert_norm_close(_LOGM_JIT(a_sc), expected, base_tol)

    # Large unit upper triangular (n = 32): match reference or return clean NaN.
    if n == 32:
      a_tri32 = np.eye(32) + 10.0 * np.triu(rng.standard_normal((32, 32)), 1)
      self._assert_accurate_or_nan(a_tri32.astype(dtype), dtype)

    # Extreme diagonal / scalar dynamic ranges (reuses the n=4 compile).
    if n == 4:
      diags = [
          np.diag([1e-8, 0.5, 2.0, 1e8]),
          np.diag([1e-30, 0.5, 2.0, 4.0]),
          np.diag([1e30, 1.0, 0.5, 1e-30]),
          2e-38 * np.eye(4),
          1e38 * np.eye(4),
      ]
      if is_f64:
        diags.extend([
            1e-250 * np.eye(4),
            1e250 * np.eye(4),
            np.diag([1e-300, 1e-100, 1e100, 1e300]),
            np.diag([1e-150, 1e-75, 1e75, 1e150]),
        ])
      diag_tol = _roundoff(4, dtype)
      is_off_diag = ~np.eye(4, dtype=bool)
      for dmat in diags:
        d_in = dmat.astype(dtype)
        diag_in = np.diag(d_in).astype(ref_dt)
        exp_diag = np.log(diag_in)
        got = np.asarray(_LOGM_JIT(d_in))
        self._assert_entrywise_close(
            np.diag(got).astype(ref_dt), exp_diag, rtol=diag_tol, atol=diag_tol
        )
        off_tol = diag_tol * float(np.max(np.abs(exp_diag)))
        zeros = np.zeros(12, dtype=dtype)
        self.assertAllClose(got[is_off_diag], zeros, rtol=0.0, atol=off_tol)

  @jtu.sample_product(dtype=inexact_types)
  def testLogmNonNormalAndScipyCases(self, dtype):
    rng = self.rng()
    tol4 = _roundoff(4, dtype)
    ref_dt = _ref_dtype(dtype)

    with self.subTest("jordan_and_shear"):
      # Jordan blocks: check each nonzero upper-triangular entry relative to
      # itself, so small entries (e.g. -5e-7 at lam = 1e3) are not hidden.
      for lam in (1e-3, 1.0, 2.0, 1e3):
        j3 = np.array([[lam, 1, 0], [0, lam, 1], [0, 0, lam]], dtype=dtype)
        d0, d1, d2 = math.log(lam), 1.0 / lam, -0.5 / (lam * lam)
        expected = np.array([[d0, d1, d2], [0, d0, d1], [0, 0, d0]], ref_dt)
        got = np.asarray(_LOGM_JIT(j3), dtype=ref_dt)
        self._assert_entrywise_close(got, expected, rtol=2.0 * tol4, atol=tol4)

      # A huge shear: logm([[1, b], [0, 1]]) = [[0, b], [0, 0]].
      shear = np.array([[1.0, 1e8], [0.0, 1.0]], dtype=dtype)
      got_sh = np.asarray(_LOGM_JIT(shear), dtype=ref_dt)
      self.assertAllClose(got_sh[0, 1], ref_dt(1e8), rtol=tol4, atol=0.0)
      self.assertAllClose(
          np.array([got_sh[0, 0], got_sh[1, 1], got_sh[1, 0]], dtype=ref_dt),
          np.zeros(3, dtype=ref_dt),
          rtol=0.0,
          atol=tol4,
      )

    with self.subTest("similarity_and_triangular"):
      # Diagonal similarity D^{-1} S D of a symmetric S: undo D, then compare.
      q4 = _rand_unitary(rng, 4, np.float64)
      s4 = q4 @ np.diag([0.5, 1.0, 2.0, 3.0]) @ q4.T
      d_scale = 1e4 if _is_f64(dtype) else 1e2
      d_vec = np.geomspace(1.0, d_scale, 4)
      d_inv, d_mat = np.diag(1.0 / d_vec), np.diag(d_vec)
      a_dsd = (d_inv @ s4 @ d_mat).astype(dtype)
      log_s4 = q4 @ np.diag(np.log([0.5, 1.0, 2.0, 3.0])) @ q4.T
      got_dsd = np.asarray(_LOGM_JIT(a_dsd), dtype=ref_dt)
      # Undoing D can amplify errors by cond(D) = d_scale.
      unscaled = d_mat @ got_dsd @ d_inv
      self._assert_norm_close(unscaled, log_s4, tol4 * d_scale)

      u4 = (np.eye(4) + np.triu(rng.standard_normal((4, 4)), 1)).astype(dtype)
      ref_u4 = _ref_logm(u4, dtype)
      self._assert_norm_close(_LOGM_JIT(u4), ref_u4, tol4)
      self._assert_norm_close(_LOGM_JIT(u4.T), ref_u4.T, tol4)

    with self.subTest("severely_non_normal"):
      # Severely non-normal inputs (the first is Experiment 1 of Al-Mohy and
      # Higham, 2012): match SciPy or cleanly return all NaN.
      ah2012 = np.array(
          [
              [3.2346e-1, 3e4, 3e4, 3e4],
              [0.0, 3.0089e-1, 3e4, 3e4],
              [0.0, 0.0, 3.2210e-1, 3e4],
              [0.0, 0.0, 0.0, 3.0744e-1],
          ],
          dtype=dtype,
      )
      q16 = _rand_unitary(rng, 16, dtype)
      t16 = np.triu(rng.standard_normal((16, 16)), 1)
      pert16 = np.eye(16) + 10.0 * t16 + 1e-10 * rng.standard_normal((16, 16))
      for a_nn in (
          ah2012,
          (np.eye(16) + 10.0 * t16).astype(dtype),
          (q16 @ (np.eye(16) + t16) @ q16.conj().T).astype(dtype),
          pert16.astype(dtype),
      ):
        self._assert_accurate_or_nan(a_nn, dtype)

    with self.subTest("scipy_cases"):
      # Cases from SciPy's TestLogM (rot90, gh-6113, Hilbert, Pascal).
      rot90 = np.array([[0.0, 1.0], [-1.0, 0.0]], dtype=dtype)
      exp_rot90 = np.array([[0.0, np.pi / 2], [-np.pi / 2, 0.0]])
      tol2 = _roundoff(2, dtype)
      self._assert_norm_close(_LOGM_JIT(rot90), exp_rot90, tol2)
      if _is_complex(dtype):
        for m_gh in (
            np.array([[1j, 4.0], [0.0, -1j]], dtype=dtype),
            np.array([[1j, 0.0], [0.0, -1j]], dtype=dtype),
        ):
          got_gh = _LOGM_JIT(m_gh)
          ref_gh = _ref_logm(m_gh, dtype)
          self._assert_norm_close(got_gh, ref_gh, 2.0 * tol2)
      for m_sp in (osp_linalg.hilbert(4), osp_linalg.pascal(4)):
        m_d = m_sp.astype(dtype)
        m64 = m_d.astype(ref_dt)
        ref_sp = _ref_logm(m64, dtype)
        got_sp = np.asarray(_LOGM_JIT(m_d))
        eigs_sp = np.linalg.eigvals(m64.astype(np.complex128))
        kappa_sp = _normal_kappa_log(m64, eigs_sp, ref_sp)
        self._assert_norm_close(got_sp, ref_sp, tol4 * kappa_sp)
        self._assert_backward_ok(got_sp, m64, dtype, tol=2.0 * tol4)

  @jtu.sample_product(dtype=inexact_types)
  def testLogmBranchCutProximityAndStrip(self, dtype):
    rng = self.rng()
    is_cplx = _is_complex(dtype)
    eps = _eps(dtype)
    tol2 = _roundoff(2, dtype)

    with self.subTest("rotations_near_pi"):
      # Real 2D rotations approaching pi (angle sensitivity scales as 1/delta).
      for delta in (1.0, 0.3, 0.1, 0.03, 0.01, 1e-3):
        theta = np.pi - delta
        got = np.asarray(_LOGM_JIT(_rot2x2(theta, dtype)))
        expected = np.array([[0.0, -theta], [theta, 0.0]])
        self.assertEqual(got.dtype, dtype)
        rot_tol = max(50.0 * eps / delta, tol2)
        self._assert_norm_close(got, expected, rot_tol)
        eigs = np.linalg.eigvals(got.astype(np.complex128))
        self.assertTrue(np.all(np.abs(eigs.imag) < np.pi))

    with self.subTest("embedded_rotation"):
      # A 2x2 rotation by nearly pi beside a well-conditioned 14x14 block:
      # check both diagonal blocks and that the off-diagonal blocks stay zero.
      delta_m = 1e-3
      theta = np.pi - delta_m
      rot = _rot2x2(theta)
      a_mix = osp_linalg.block_diag(2.0 * np.eye(14), rot).astype(dtype)
      skew_th = np.array([[0.0, -theta], [theta, 0.0]])
      got_mix = np.asarray(_LOGM_JIT(a_mix))
      tol16 = _roundoff(16, dtype)
      ref_bulk = math.log(2.0) * np.eye(14)
      self._assert_norm_close(got_mix[:14, :14], ref_bulk, tol16)
      emb_tol = max(50.0 * eps / delta_m, tol2)
      got_emb = got_mix[14:, 14:]
      self._assert_norm_close(got_emb, skew_th, emb_tol)
      for cross in (got_mix[:14, 14:], got_mix[14:, :14]):
        zeros_cross = np.zeros_like(cross)
        self.assertAllClose(cross, zeros_cross, rtol=0.0, atol=tol16 * math.pi)

    with self.subTest("near_neg_identity"):
      # Very close to -I: compare with the exact log, whose real part is
      # 0.5 * log1p(d^2) and whose angle is atan2(d, -1).
      d_ni = 1e-6
      near_neg_i = -np.eye(2) + d_ni * np.array([[0.0, 1.0], [-1.0, 0.0]])
      got_neg_i = np.asarray(_LOGM_JIT(near_neg_i.astype(dtype)))
      rad_ni = 0.5 * math.log1p(d_ni * d_ni)
      ang_ni = math.atan2(d_ni, -1.0)
      expected_ni = np.array([[rad_ni, ang_ni], [-ang_ni, rad_ni]])
      # Heuristic tolerance: pi - 1e-6 is about 4 float32 ULPs below pi.
      tol_ni = 32.0 * eps / math.sqrt(d_ni)
      self._assert_norm_close(got_neg_i, expected_ni, tol_ni)
      eigs_ni = np.linalg.eigvals(got_neg_i.astype(np.complex128))
      self.assertTrue(np.all(np.abs(eigs_ni.imag) < np.pi + tol_ni))

    if is_cplx:
      with self.subTest("complex_near_cut"):
        # Complex 1x1 and 16x16 inputs near the branch cut stay in (-pi, pi).
        for sign in (1.0, -1.0):
          z = np.array([[-1.0 + sign * 1e-3j]], dtype=dtype)
          got_z = np.asarray(_LOGM_JIT(z))
          self.assertTrue(np.all(np.isfinite(got_z)))
          self.assertEqual(math.copysign(1.0, float(got_z[0, 0].imag)), sign)
          self.assertLess(abs(float(got_z[0, 0].imag)), np.pi)
          expected_z = np.log(z.astype(np.complex128))
          self._assert_norm_close(got_z, expected_z, _roundoff(1, dtype))

        q = _rand_unitary(rng, 16, dtype)
        angles = np.linspace(-0.99, 0.99, 16) * np.pi
        lams = np.geomspace(0.1, 10.0, 16) * np.exp(1j * angles)
        a_lhp = ((q * lams[None, :]) @ q.conj().T).astype(dtype)
        a_lhp64 = a_lhp.astype(np.complex128)
        expected_lhp = (q * np.log(lams)[None, :]) @ q.conj().T
        got_lhp = np.asarray(_LOGM_JIT(a_lhp))
        eigs_lhp = np.linalg.eigvals(got_lhp.astype(np.complex128))
        self.assertTrue(np.all(np.abs(eigs_lhp.imag) < np.pi))
        kappa_lhp = _normal_kappa_log(a_lhp64, lams, expected_lhp)
        lhp_tol = _roundoff(16, dtype) * kappa_lhp
        self._assert_norm_close(got_lhp, expected_lhp, lhp_tol)

    with self.subTest("outlier_eigenvalue"):
      # Outlier-eigenvalue principal-branch regression (n=32).
      tol32 = _roundoff(32, dtype)
      if is_cplx:
        for spread in (0.0, 0.3, 0.5):
          bulk = np.linspace(1.0 - spread, 1.0 + spread, 31)
          d_out = np.concatenate([bulk, [0.869 + 1.5695j]]).astype(dtype)
          exp_out = np.diag(np.log(d_out.astype(np.complex128)))
          self._assert_norm_close(_LOGM_JIT(np.diag(d_out)), exp_out, tol32)
      else:
        block_out = np.array([[0.869, -1.5695], [1.5695, 0.869]])
        a_out = osp_linalg.block_diag(np.eye(30), block_out).astype(dtype)
        r_out = abs(0.869 + 1.5695j)
        ang_out = math.atan2(1.5695, 0.869)
        expected_block = np.array(
            [[math.log(r_out), -ang_out], [ang_out, math.log(r_out)]]
        )
        exp_out = osp_linalg.block_diag(np.zeros((30, 30)), expected_block)
        self._assert_norm_close(_LOGM_JIT(a_out), exp_out, tol32)

  @jtu.sample_product(dtype=inexact_types)
  def testLogmBranchCutAndEdgeCases(self, dtype):
    rng = self.rng()
    is_f64 = _is_f64(dtype)
    is_cplx = _is_complex(dtype)
    eps = _eps(dtype)
    q4 = _rand_unitary(rng, 4, np.float64)
    with self.subTest("nan_on_branch_cut"):
      bad_cases = [
          np.zeros((1, 1), dtype=dtype),
          np.array([[-2.0]], dtype=dtype),
          np.full((1, 1), np.inf, dtype=dtype),
          np.ones((2, 2), dtype=dtype),
          np.diag(np.array([1.0, 0.0], dtype=dtype)),
          np.diag(np.array([2.0, -1.0], dtype=dtype)),
          np.array([[0.0, 1.0], [1.0, 0.0]], dtype=dtype),
          np.array([[-2.0, 1.0], [0.0, -2.0]], dtype=dtype),
          np.array([[np.nan, 0.0], [0.0, 1.0]], dtype=dtype),
          np.array([[np.inf, 0.0], [0.0, 1.0]], dtype=dtype),
          np.zeros((4, 4), dtype=dtype),
          -np.eye(4, dtype=dtype),
          (q4 @ np.diag([-1.0, -1.0, 2.0, 3.0]) @ q4.T).astype(dtype),
      ]
      if is_cplx:
        bad_cases.extend([
            np.array([[complex(-1.0, 0.0)]], dtype=dtype),
            np.array([[complex(-1.0, -0.0)]], dtype=dtype),
            np.array([[-1.0 + 0.0j, 1.0], [0.0, -1.0 + 0.0j]], dtype=dtype),
        ])
      else:
        bad_cases.extend(_reflect2x2(th, dtype) for th in (0.3, 0.5, 1.0))
        bad_cases.extend([
            np.array([[1.0, 0.0], [1e8, -1.0]], dtype=dtype),
            np.array([[1.0, 1e8], [0.0, -1.0]], dtype=dtype),
        ])
        if is_f64:
          q3 = _rand_unitary(rng, 3, np.float64)
          bad3 = q3 @ np.diag([1e5, -1.0, 1e-5]) @ q3.T
          bad_cases.append(bad3.astype(dtype))
        v_hh = rng.standard_normal(4)
        v_hh = v_hh / np.linalg.norm(v_hh)
        bad_cases.append((np.eye(4) - 2.0 * np.outer(v_hh, v_hh)).astype(dtype))
        multi_ref = osp_linalg.block_diag([[1e8]], [[1e-8]], _reflect2x2(0.5))
        bad_cases.append(multi_ref.astype(dtype))

      for mat in bad_cases:
        self._assert_all_nan(_LOGM_JIT(mat), dtype)

    if is_cplx:
      with self.subTest("complex_edge_cases"):
        if is_f64:
          d_j = 1e-8
          z_j = -1.0 + d_j * 1j
          a_j = np.array([[z_j, 1.0], [0.0, z_j]], dtype=dtype)
          out_j = np.asarray(_LOGM_JIT(a_j))
          exact_j = np.array(
              [[np.log(z_j), 1.0 / z_j], [0.0, np.log(z_j)]], np.complex128
          )
          # A Jordan block at distance d_j from -1 has sensitivity O(eps / d_j),
          # here about 2e-8.
          j_tol = 64.0 * eps / d_j
          self._assert_norm_close(out_j, exact_j, j_tol)
        # A complex Householder reflector has eigenvalue -1. If rounding moves
        # it off the cut and logm returns a finite result, expm(L) must match A;
        # otherwise the result must be all NaN (never Inf or a partial NaN).
        v_c = rng.standard_normal(4) + 1j * rng.standard_normal(4)
        v_c = v_c / np.linalg.norm(v_c)
        hh_c = (np.eye(4) - 2.0 * np.outer(v_c, v_c.conj())).astype(dtype)
        hh_c = (0.5 * (hh_c + hh_c.conj().T)).astype(dtype)
        out_hh = np.asarray(_LOGM_JIT(hh_c))
        if np.all(np.isfinite(out_hh)):
          self._assert_backward_ok(
              out_hh,
              hh_c,
              dtype,
              tol=_roundoff(4, dtype, factor=256.0),
              strip_margin=_roundoff(4, dtype),
          )
        else:
          self._assert_all_nan(out_hh, dtype)

        # Complex entries near the largest float, where |z| = hypot(re, im)
        # overflows: check the log of the magnitude and the phase separately.
        big = 1.5e308 if is_f64 else 3e38
        c_huge = np.diag(np.array([big + 1j * big, 1.0 + 0.0j], dtype=dtype))
        got_huge = np.asarray(_LOGM_JIT(c_huge), dtype=np.complex128)
        tol2 = _roundoff(2, dtype)
        ref_re = math.log(big) + 0.5 * math.log(2.0)
        self.assertAllClose(got_huge[0, 0].real, ref_re, rtol=tol2, atol=0.0)
        ref_im = 0.25 * math.pi
        self.assertAllClose(got_huge[0, 0].imag, ref_im, rtol=tol2, atol=0.0)
        # Entry [1, 1] = log(1) = 0 is the prescale shift (about 0.5 * log(big))
        # minus a nearly equal term, so its error scales with log(big).
        zero_c = np.complex128(0.0)
        huge_atol = tol2 * math.log(big)
        self.assertAllClose(got_huge[1, 1], zero_c, rtol=0.0, atol=huge_atol)
        self.assertAllClose(
            np.array([got_huge[0, 1], got_huge[1, 0]], dtype=np.complex128),
            np.zeros(2, dtype=np.complex128),
            rtol=0.0,
            atol=tol2,
        )

    with self.subTest("empty_shapes"):
      # Empty shapes preserve shape and dtype (including under vmap and AD).
      for empty_shape in ((0, 0), (0, 4, 4), (2, 0, 0)):
        empty_arr = jnp.empty(empty_shape, dtype=dtype)
        out_e = jsp.linalg.logm(empty_arr)
        self.assertEqual((out_e.shape, out_e.dtype), (empty_shape, dtype))
        p_e, t_e = jvp(jsp.linalg.logm, (empty_arr,), (empty_arr,))
        self.assertEqual((p_e.shape, t_e.shape), (empty_shape, empty_shape))
      empty_b = jnp.empty((0, 4, 4), dtype=dtype)
      self.assertEqual(_VMAP_LOGM_JIT(empty_b).shape, (0, 4, 4))
      vmap_loss = lambda x: jnp.real(jnp.sum(vmap(jsp.linalg.logm)(x)))
      self.assertEqual(jit(grad(vmap_loss))(empty_b).shape, (0, 4, 4))

    with self.subTest("debug_nans_and_infs"):
      # Healthy inputs must not trigger jax_debug_nans or jax_debug_infs.
      a_fast = (np.eye(2) + np.array([[0.05, -0.02], [0.01, 0.03]])).astype(
          dtype
      )
      a_gen = np.array([[1.0, 3.0], [1.0, 4.0]], dtype=dtype)
      fmax = float(np.finfo(dtype).max)
      debug_cases = [
          a_fast,
          a_gen,
          np.diag(np.array([3e38, 3e38], dtype=dtype)),
          (0.8 * fmax * np.array([[1.0, 1.0], [0.0, 1.0]])).astype(dtype),
      ]
      if is_cplx:
        debug_cases.append(np.array([[-1.0 + 1e-19j]], dtype=dtype))
      with jax.debug_nans(True), jax.debug_infs(True):
        for a_dbg in debug_cases:
          self.assertTrue(np.all(np.isfinite(_LOGM_JIT(a_dbg))))
        with jax.disable_jit():
          for a_dbg in (a_fast, a_gen):
            self.assertTrue(np.all(np.isfinite(jsp.linalg.logm(a_dbg))))

    with self.subTest("checkify_div_checks"):
      # checkify's div_checks must not fire on failed slices (their NaN comes
      # from sqrt(-1), not 0/0). Test _logm_impl directly, because checkify
      # does not look inside _Logm.
      checked = jit(
          checkify.checkify(
              logm_internal._logm_impl, errors=checkify.div_checks
          )
      )
      bad_div = jnp.array([[-1.0, 0.0], [0.0, 2.0]], dtype=dtype)
      err_div, out_div = checked(bad_div)
      self.assertIsNone(err_div.get())
      self._assert_all_nan(out_div, dtype)

  @jtu.sample_product(dtype=inexact_types)
  def testLogmBatchIndependence(self, dtype):
    rng = self.rng()
    is_f64 = _is_f64(dtype)
    eps = _eps(dtype)
    n = 4
    k_stiff = 1e10 if is_f64 else 1e4
    raw_cases = {
        "fast": np.eye(n) + 0.01 * rng.standard_normal((n, n)),
        "spd_1e6": _spd(rng, n, 1e6, np.float64),
        "expm": osp_linalg.expm(
            3.0 * rng.standard_normal((n, n)) / math.sqrt(n)
        ),
        "rot": np.kron(np.eye(n // 2), _rot2x2(np.pi - 0.05)),
        "spd_stiff": _spd(rng, n, k_stiff, np.float64),
        "neg_eig": np.diag([-1.0] + [1.0] * (n - 1)),
        "shear_30": np.eye(n) + 30.0 * np.triu(rng.standard_normal((n, n)), 1),
        "scaled": 1e12 * np.eye(n) + rng.standard_normal((n, n)),
    }
    cases = {name: mat.astype(dtype) for name, mat in raw_cases.items()}
    names = list(cases)
    must_fail = {"neg_eig"}
    # shear_30 may converge or return all NaN, depending on precision.
    optional = {"shear_30"}
    base_tol = _roundoff(n, dtype)

    with self.subTest("full_batch"):
      stacked = np.stack(list(cases.values()))
      batched = np.asarray(_LOGM_JIT(stacked))
      # Compare against same-shape homogeneous batches at the same position so
      # we test neighbor cross-talk rather than single-vs-batched LU rounding
      # (e.g. cuSOLVER's batched vs unbatched kernels on stiff SPD).
      for idx, name in enumerate(names):
        mat = cases[name]
        single = np.asarray(_LOGM_JIT(mat))
        ref = np.asarray(_LOGM_JIT(np.broadcast_to(mat, stacked.shape)))[idx]
        if name in must_fail:
          self._assert_all_nan(single, dtype)
          self._assert_all_nan(batched[idx], dtype)
          continue
        if name in optional:
          if np.all(np.isfinite(ref)):
            self.assertTrue(np.all(np.isfinite(single)), name)
            self._assert_norm_close(batched[idx], ref, base_tol, msg=name)
          else:
            self._assert_all_nan(ref, dtype)
            self._assert_all_nan(single, dtype)
            self._assert_all_nan(batched[idx], dtype)
          continue
        self.assertTrue(np.all(np.isfinite(single)), name)
        self.assertTrue(np.all(np.isfinite(batched[idx])), name)
        self._assert_norm_close(batched[idx], ref, base_tol, msg=name)

    with self.subTest("cross_slice_pairs"):
      pairs = (
          ("fast", "spd_1e6"),
          ("fast", "neg_eig"),
          ("spd_1e6", "neg_eig"),
          ("expm", "shear_30"),
          ("spd_stiff", "neg_eig"),
      )
      pair_refs = {}
      for a_name, b_name in pairs:
        if a_name not in pair_refs:
          dup = np.stack([cases[a_name], cases[a_name]])
          pair_refs[a_name] = np.asarray(_LOGM_JIT(dup))[0]
        pair = np.stack([cases[a_name], cases[b_name]])
        pair_out = np.asarray(_LOGM_JIT(pair))[0]
        self._assert_norm_close(
            pair_out, pair_refs[a_name], base_tol, msg=f"{a_name}+{b_name}"
        )

    with self.subTest("starvation"):
      # Slices share one scan, so none may run out of steps: wide-range
      # diagonals and stiff nilpotent shears batched together must all succeed,
      # forward and in AD (D logm(A)[A] = I), against exact references.
      is_tpu = jtu.test_device_matches(["tpu"])
      ref_dt = _ref_dtype(dtype)
      if is_f64:
        exps = (150, 120, 90, 60, 40, 20)
        diags = [[10.0 ** (-e), 1.0, 10.0**e] for e in exps]
        shear_scales = ()
      else:
        diags = [
            [1.0, 1.0, 1.0, 1.0],
            [1e-37, 1e-10, 1e10, 1e37],
            [1e-30, 1e-5, 1e5, 1e30],
            [1e-20, 1.0, 1.0, 1e20],
            [1e-10, 1.0, 1.0, 1e10],
        ]
        shear_scales = (100.0, 50.0, 80.0)
      shift4 = np.diag([1.0, 1.0, 1.0], 1)
      starve = np.stack(
          [np.diag(v) for v in diags]
          + [np.eye(4) - s * shift4 for s in shear_scales]
      ).astype(dtype)

      l_starve = np.asarray(_LOGM_JIT(starve))
      d_starve = np.asarray(_JVP_LOGM(starve, starve))
      self.assertTrue(np.all(np.isfinite(l_starve)))
      self.assertTrue(np.all(np.isfinite(d_starve)))

      m_sz = starve.shape[-1]
      eye_s = np.eye(m_sz, dtype=ref_dt)
      tol_s = _roundoff(m_sz, dtype)
      for idx, v in enumerate(diags):
        v_in = np.asarray(v, dtype=dtype).astype(ref_dt)
        l_ref = np.diag(np.log(v_in))
        self._assert_norm_close(l_starve[idx], l_ref, tol_s, msg=f"diag[{idx}]")
        jvp_diff = np.abs(np.asarray(d_starve[idx], dtype=ref_dt) - eye_s)
        jvp_budget = np.full((m_sz, m_sz), tol_s, dtype=np.float64)
        # On TPU (float32/complex64), Denman-Beavers step 1 multiplies
        # dm_00 = 2e-37 (0x02881cea). TPU matmuls split float32 into bfloat16
        # pieces; the low piece (1.66e-40) is subnormal and flushes to zero,
        # costing one bfloat16 rounding unit (2^-8) in entry [0, 0].
        if is_tpu and not is_f64 and v[0] == 1e-37:
          jvp_budget[0, 0] += 2.0**-8
        self._assert_within_budget(jvp_diff, jvp_budget, f"diag_jvp[{idx}]")

      if shear_scales:
        shift4_2 = shift4 @ shift4
        shift4_3 = shift4_2 @ shift4
        for idx, s in enumerate(shear_scales, len(diags)):
          # Exact logm(I - s J) = -s J - s^2 J^2 / 2 - s^3 J^3 / 3.
          l_star = -(
              s * shift4 + s**2 * shift4_2 / 2 + s**3 * shift4_3 / 3
          ).astype(ref_dt)
          got_l = np.asarray(l_starve[idx], dtype=ref_dt)
          self._assert_entrywise_close(
              got_l, l_star, rtol=2.0 * tol_s, atol=tol_s
          )
          # Base the JVP tolerance on the exact |L*|, not on the computed got_l.
          jvp_diff = np.abs(np.asarray(d_starve[idx], dtype=ref_dt) - eye_s)
          jvp_budget = tol_s + 8.0 * eps * np.abs(l_star)
          self._assert_within_budget(jvp_diff, jvp_budget, f"shear_jvp[{idx}]")

  @jtu.sample_product(dtype=inexact_types)
  def testLogmVmapParity(self, dtype):
    rng = self.rng()
    n = 4
    tol = _roundoff(n, dtype)
    mixed = np.stack([
        np.eye(n) + 0.01 * rng.standard_normal((n, n)),
        _spd(rng, n, 1e2, np.float64),
        osp_linalg.expm(2.0 * rng.standard_normal((n, n)) / math.sqrt(n)),
        np.diag([-1.0] + [1.0] * (n - 1)),
    ]).astype(dtype)
    healthy = np.stack([
        mixed[0],
        mixed[1],
        mixed[2],
        np.kron(np.eye(n // 2), _rot2x2(np.pi - 0.05)).astype(dtype),
    ])

    with self.subTest("mixed_batch"):
      ref = np.asarray(_LOGM_JIT(mixed))
      got_vmap = np.asarray(_VMAP_LOGM_JIT(mixed))
      for i in range(3):
        self._assert_norm_close(got_vmap[i], ref[i], tol, msg=f"slice[{i}]")
      self._assert_all_nan(ref[3], dtype)
      self._assert_all_nan(got_vmap[3], dtype)

    with self.subTest("in_axes_and_nested"):
      ref_healthy = np.asarray(_LOGM_JIT(healthy))
      moved = np.moveaxis(healthy, 0, 1)
      got_ax1 = jit(vmap(jsp.linalg.logm, in_axes=1, out_axes=0))(moved)
      self._assert_norm_close(got_ax1, ref_healthy, tol)
      nested = healthy.reshape((2, 2, n, n))
      got_nested = jit(vmap(vmap(jsp.linalg.logm)))(nested)
      self._assert_norm_close(got_nested, _LOGM_JIT(nested), tol)

    with self.subTest("keeps_conditionals"):
      # vmap(logm) keeps the same cond/switch ops as batched logm (no select).
      hlo_direct = _LOGM_JIT.lower(healthy).as_text()
      hlo_vmap = _VMAP_LOGM_JIT.lower(healthy).as_text()
      self._assert_same_conditionals(hlo_vmap, hlo_direct)

  def testLogmShardMap(self):
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ("b",))
    shard = functools.partial(jax.shard_map, mesh=mesh, check_vma=True)
    batched, replicated = P("b", None, None), P(None, None)
    tol = _roundoff(2, np.float32)
    base = jnp.array([[1.0, 3.0], [1.0, 4.0]], dtype=jnp.float32)
    e_rep = jnp.array([[1.0, 2.0], [3.0, 4.0]], dtype=jnp.float32)
    e_var = e_rep[None].copy()
    ref_base = _LOGM_JIT(base)
    ref_grad = _VJP_LOGM(base, jnp.ones((2, 2), dtype=jnp.float32))
    ref_jvp = _JVP_LOGM(base, e_rep)[None]

    shard_logm = shard(jsp.linalg.logm, in_specs=batched, out_specs=batched)

    def _loss_and_out(a):
      out = shard_logm(a)
      return jnp.sum(out), out

    val_and_grad_fn = jit(jax.value_and_grad(_loss_and_out, has_aux=True))

    with self.subTest("forward_and_grad"):
      for bsz in (1, 4):
        x_in = jnp.broadcast_to(base, (bsz, 2, 2)).copy()
        (_, out_sm), grad_sm = val_and_grad_fn(x_in)
        exp_out = jnp.broadcast_to(ref_base, x_in.shape)
        exp_grad = jnp.broadcast_to(ref_grad, x_in.shape)
        self._assert_norm_close(out_sm, exp_out, tol)
        self._assert_norm_close(grad_sm, exp_grad, tol)

    def _jvp_varying_e(a_in, e_in):
      _, tangent = jvp(jsp.linalg.logm, (a_in,), (e_in[0],))
      return tangent[None]

    def _jvp_varying_a(a_in, e_in):
      _, tangent = jvp(jsp.linalg.logm, (a_in[0],), (e_in,))
      return tangent[None]

    jvp_varying_e = shard(
        _jvp_varying_e, in_specs=(replicated, batched), out_specs=batched
    )
    jvp_varying_a = shard(
        _jvp_varying_a, in_specs=(batched, replicated), out_specs=batched
    )

    with self.subTest("mixed_vma_jvp"):
      self._assert_norm_close(jit(jvp_varying_e)(base, e_var), ref_jvp, tol)
      got_a = jit(jvp_varying_a)(base[None], e_rep)
      self._assert_norm_close(got_a, ref_jvp, tol)

    with self.subTest("auto_pcast_off"):
      # Disabling auto_pcast must reject mismatched VMA in _LogmFrechet.
      with self.assertRaisesRegex(
          ValueError, "requires varying manual axes to match"
      ):
        with config.auto_pcast(False):
          jax.eval_shape(jvp_varying_e, base, e_var)

    with self.subTest("second_order"):
      # eval_shape runs full VMA checks for second-order JVP with mixed VMA.
      def _jvp2_varying_a(a_in, e2_in):
        frechet = lambda x: jvp(jsp.linalg.logm, (x,), (e_rep,))[1]
        _, tangent = jvp(frechet, (a_in,), (e2_in[0],))
        return tangent[None]

      shard_jvp2 = shard(
          _jvp2_varying_a, in_specs=(replicated, batched), out_specs=batched
      )
      self.assertEqual(jax.eval_shape(shard_jvp2, base, e_var).shape, (1, 2, 2))

    with self.subTest("linear_transpose"):
      def _vjp_by_transpose(a_in, e_in, ct_in):
        frechet = lambda e: jvp(jsp.linalg.logm, (a_in[0],), (e,))[1]
        (out,) = jax.linear_transpose(frechet, e_in)(ct_in[0])
        return out

      shard_lt = jit(
          shard(
              _vjp_by_transpose,
              in_specs=(batched, replicated, batched),
              out_specs=replicated,
          )
      )
      # Test both the 1x1 path and the n >= 2 path.
      for n_lt in (1, 2):
        eye_lt = jnp.eye(n_lt, dtype=jnp.float32)
        a_lt = jnp.broadcast_to(2.0 * eye_lt, (1, n_lt, n_lt))
        ct_lt = jnp.broadcast_to(eye_lt, (1, n_lt, n_lt))
        got_lt = shard_lt(a_lt, eye_lt, ct_lt)
        self._assert_norm_close(got_lt, 0.5 * eye_lt, tol)

      if len(jax.devices()) >= 2:
        # Check psum reduction across two shards: I^{-1} + (2I)^{-1} = 1.5 I.
        mesh2 = jax.sharding.Mesh(np.array(jax.devices()[:2]), ("b",))
        shard_lt2 = jit(
            jax.shard_map(
                _vjp_by_transpose,
                mesh=mesh2,
                in_specs=(batched, replicated, batched),
                out_specs=replicated,
                check_vma=True,
            )
        )
        eye2 = jnp.eye(2, dtype=jnp.float32)
        a_pair = jnp.stack([eye2, 2.0 * eye2])
        ct_pair = jnp.stack([eye2, eye2])
        got_pair = shard_lt2(a_pair, eye2, ct_pair)
        self._assert_norm_close(got_pair, 1.5 * eye2, tol)

  def testLogmExportAndTangentVmap(self):
    tol = _roundoff(2, np.float32)
    base = np.array([[1.0, 3.0], [1.0, 4.0]], dtype=np.float32)

    with self.subTest("tangent_vmap"):
      e_batch = np.stack([
          np.eye(2, dtype=np.float32),
          np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32),
      ])
      frechet = lambda e: jvp(jsp.linalg.logm, (base,), (e,))
      vmap_tan = jit(vmap(frechet, out_axes=(None, 0)))
      y_unb, dy_batch = vmap_tan(e_batch)
      self.assertEqual((y_unb.shape, dy_batch.shape), ((2, 2), (2, 2, 2)))
      self._assert_norm_close(y_unb, _LOGM_JIT(base), tol)
      for i in range(2):
        self._assert_norm_close(dy_batch[i], _JVP_LOGM(base, e_batch[i]), tol)

    with self.subTest("symbolic_dims"):
      b_sym, n_sym = jexport.symbolic_shape("b, n")
      b_spec = jax.ShapeDtypeStruct((b_sym, 4, 4), jnp.float32)
      jexport.export(_LOGM_JIT)(b_spec)
      sym_spec = jax.ShapeDtypeStruct((2, n_sym, n_sym), jnp.float32)
      exp_sym_n = jexport.export(_LOGM_JIT)(sym_spec)
      a_sym1 = np.array([[[2.0]], [[3.0]]], dtype=np.float32)
      self._assert_norm_close(exp_sym_n.call(a_sym1), np.log(a_sym1), tol)

    with self.subTest("power_of_two_scale"):
      mat2_spec = jax.ShapeDtypeStruct((2, 2), jnp.float32)
      exp_fn = jexport.export(_LOGM_JIT)(mat2_spec)
      eye2 = np.eye(2, dtype=np.float32)
      a_big = eye2 * np.float32(2.0**120)
      expected = eye2 * np.float32(120.0 * math.log(2.0))
      self._assert_norm_close(exp_fn.call(a_big), expected, tol)

    with self.subTest("static_1x1"):
      # Static (..., 1, 1) export tests `_scalar_log` (AccuracyMode.HIGHEST).
      c1_spec = jax.ShapeDtypeStruct((5, 1, 1), jnp.complex64)
      exp_c1 = jexport.export(_LOGM_JIT)(c1_spec)
      just_above_one = np.nextafter(np.float32(1.0), np.float32(2.0))
      pts = np.array(
          [
              [[just_above_one + 0j]],
              [[1j]],
              [[-1j]],
              [[-1.0 + 1e-3j]],
              [[-1.0 - 1e-3j]],
          ],
          dtype=np.complex64,
      )
      ref = np.log(pts.astype(np.complex128))
      self._assert_norm_close(exp_c1.call(pts), ref, _roundoff(1, np.complex64))

  def testLogmExplicitSharding(self):
    tol = _roundoff(2, np.float32)
    base = jnp.array([[1.0, 3.0], [1.0, 4.0]], dtype=jnp.float32)
    e_var = jnp.array([[[1.0, 2.0], [3.0, 4.0]]], dtype=jnp.float32)
    ref_out = _LOGM_JIT(base)
    ref_dy = _JVP_LOGM(base, e_var[0])
    ref_grad = _VJP_LOGM(base, jnp.ones((2, 2), dtype=jnp.float32))
    ref_grad_e = _VJP_LOGM(base, e_var[0])
    mesh = jax.sharding.Mesh(
        np.array(jax.devices()[:1]),
        ("b",),
        axis_types=(jax.sharding.AxisType.Explicit,),
    )
    with jax.set_mesh(mesh):
      sh_batched = jax.sharding.NamedSharding(mesh, P("b", None, None))
      sh_rep = jax.sharding.NamedSharding(mesh, P(None, None, None))
      jvp_fn = jit(lambda x, e: jvp(jsp.linalg.logm, (x,), (e,)))
      grad_fn = jit(grad(lambda z: jnp.sum(jsp.linalg.logm(z))))

      with self.subTest("sharded_batch"):
        for bsz in (1, 4):
          shape = (bsz, 2, 2)
          x_b = jnp.broadcast_to(base, shape).copy()
          e_b = jnp.broadcast_to(e_var[0], shape).copy()
          x_in = jax.device_put(x_b, sh_batched)
          e_in = jax.device_put(e_b, sh_batched)
          out, dy = jvp_fn(x_in, e_in)
          grad_x = grad_fn(x_in)
          for arr, ref in ((out, ref_out), (dy, ref_dy), (grad_x, ref_grad)):
            self.assertEqual(arr.sharding, sh_batched)
            self._assert_norm_close(arr, jnp.broadcast_to(ref, shape), tol)

      with self.subTest("replicated_primal"):
        a_rep = jax.device_put(base[None], sh_rep)
        e_sharded = jax.device_put(e_var, sh_batched)
        grad_rep = jit(grad(lambda x: jnp.sum(jsp.linalg.logm(x) * e_sharded)))(
            a_rep
        )
        self.assertEqual(grad_rep.sharding, sh_rep)
        self._assert_norm_close(grad_rep, ref_grad_e[None], tol)

      def _sds(shape, spec):
        ns = jax.sharding.NamedSharding(mesh, spec)
        return jax.ShapeDtypeStruct(shape, jnp.float32, sharding=ns)

      ok_sds = _sds((2, 2), P(None, None))
      with self.subTest("sharded_matrix_dims"):
        bad_calls = (
            (jsp.linalg.logm, (_sds((4, 4), P("b", None)),)),
            (jsp.linalg.logm, (_sds((0, 4, 4), P(None, "b", None)),)),
            (logm_internal._logm_frechet, (ok_sds, _sds((2, 2), P("b", None)))),
        )
        for fn, args in bad_calls:
          with self.assertRaisesRegex(
              core.ShardingTypeError, "unsharded on non-batch dimensions"
          ):
            jax.eval_shape(fn, *args)

      with self.subTest("unreduced"):
        unred_sds = _sds((2, 2), P(None, None, unreduced={"b"}))
        for fn, args in (
            (jsp.linalg.logm, (unred_sds,)),
            (logm_internal._logm_frechet, (ok_sds, unred_sds)),
        ):
          with self.assertRaisesRegex(NotImplementedError, "unreduced/reduced"):
            jax.eval_shape(fn, *args)

  def testLogmDtypesAndValidation(self):
    with self.subTest("integer"):
      # Integer inputs promote to floating point before entering `_logm_impl`.
      expected = np.array([[0.0, 2.0], [0.0, 0.0]])
      for int_dtype in int_types:
        out_int = jsp.linalg.logm(jnp.array([[1, 2], [0, 1]], dtype=int_dtype))
        self.assertTrue(jnp.issubdtype(out_int.dtype, jnp.floating))
        self._assert_norm_close(out_int, expected, _roundoff(2, out_int.dtype))

    with self.subTest("low_precision"):
      # Low-precision inputs preserve dtype and match float32 logm of the
      # rounded input within 4 * eps in Frobenius norm.
      a_ref = np.array([[1.0, 3.0], [1.0, 4.0]], dtype=np.float64)
      for lp_dtype in (jnp.float16, jnp.bfloat16):
        x_lp = a_ref.astype(lp_dtype)
        refs = _logm_fwd_and_ad(x_lp.astype(np.float32))
        gots = _logm_fwd_and_ad(x_lp)
        lp_tol = 4.0 * float(jnp.finfo(lp_dtype).eps)
        for arr, ref in zip(gots, refs, strict=True):
          self.assertEqual(arr.dtype, lp_dtype)
          self._assert_norm_close(arr.astype(jnp.float32), ref, lp_tol)

    with self.subTest("weak_type"):
      is_diag = jnp.eye(2, dtype=bool)
      x_weak = jnp.where(is_diag, jnp.asarray(2.0), jnp.asarray(0.0))
      self.assertTrue(x_weak.aval.weak_type)
      self.assertFalse(_LOGM_JIT(x_weak).aval.weak_type)

    with self.subTest("errors"):
      with self.assertRaisesRegex(TypeError, "Unsupported dtype"):
        jsp.linalg.logm(jnp.zeros((2, 2), dtype=jnp.float8_e4m3fn))
      for bad_shape in ((3,), (2, 3)):
        with self.assertRaisesRegex(ValueError, "square matrix"):
          jsp.linalg.logm(jnp.ones(bad_shape))

  @jtu.sample_product(dtype=inexact_types)
  def testLogmStrictDtypePromotion(self, dtype):
    # Lowering checks that forward, JVP, and grad all trace under strict dtype
    # promotion, on both the 1x1 (`_scalar_log`) and N >= 2 paths.
    with jax.numpy_dtype_promotion("strict"):
      for mat in (
          jnp.array([[2.0]], dtype=dtype),
          jnp.array([[1.0, 3.0], [1.0, 4.0]], dtype=dtype),
      ):
        for out_info in _logm_fwd_and_ad.lower(mat).out_info:
          self.assertEqual(out_info.dtype, dtype)

  @jtu.sample_product(n=[1, 4, 8], dtype=inexact_types)
  def testLogmGrad(self, n, dtype):
    rng = self.rng()
    eps = _eps(dtype)
    tol = _roundoff(n, dtype)
    rand = _randn(rng, (n, n), dtype, unit_norm=True)
    # Independent non-commuting tangent and cotangent directions.
    e = _randn(rng, (n, n), dtype, unit_norm=True).astype(dtype)
    ct = _randn(rng, (n, n), dtype, unit_norm=True).astype(dtype)
    a_fast = (np.eye(n) + 0.15 * rand / math.sqrt(n)).astype(dtype)
    a_rhp = osp_linalg.expm(0.8 * rand).astype(dtype)
    a_gen = osp_linalg.expm(1.8 * rand).astype(dtype)

    with self.subTest("scipy_reference"):
      cases = [a_fast, a_gen] if n == 8 else [a_fast, a_rhp, a_gen]
      if n == 4:
        cases.append((np.eye(n) + 3.0 * np.triu(rand, 1)).astype(dtype))
        rot_block = osp_linalg.block_diag(
            _rot2x2(np.pi - 0.2), np.diag([0.5, 2.0])
        )
        cases.append(rot_block.astype(dtype))
      # Compare JVP with the SciPy block reference instead of finite
      # differences, and check that the VJP is its transpose.
      for a in cases:
        ref = _ref_frechet(a, e, dtype)
        self._assert_norm_close(_JVP_LOGM(a, e), ref, 4.0 * tol)
        self._assert_adjoint_close(a, e, ct, dtype)

    if n == 1:
      with self.subTest("check_grads_1x1"):
        # Smoke test where matrix size cannot inflate check_grads' error.
        fd_step, fd_tol = _fd_step_and_tol(dtype)
        jtu.check_grads(
            _LOGM_JIT,
            (a_gen,),
            modes=["fwd", "rev"],
            order=1,
            eps=fd_step,
            atol=fd_tol,
            rtol=fd_tol,
        )

    with self.subTest("at_identity"):
      # Exact derivative at A = I: D(logm)(I)[E] == E.
      eye = jnp.eye(n, dtype=dtype)
      primal, tangent = jvp(_LOGM_JIT, (eye,), (e,))
      self._assert_abs_close(primal, jnp.zeros_like(eye), 10.0 * eps)
      self._assert_norm_close(tangent, e, tol)

  @jtu.sample_product(dtype=inexact_types)
  def testLogmLinearizeAndTranspose(self, dtype):
    rng = self.rng()
    n = 4
    tol = _roundoff(n, dtype)
    rand = _randn(rng, (n, n), dtype, unit_norm=True)
    e = (0.3 * _randn(rng, (n, n), dtype, unit_norm=True)).astype(dtype)
    a = osp_linalg.expm(1.5 * rand).astype(dtype)

    @jit
    def _lin_vjp_check(a_in, e_in):
      y_lin, f_lin = jax.linearize(jsp.linalg.logm, a_in)
      dy_lin = f_lin(e_in)
      (ct_lt,) = jax.linear_transpose(f_lin, e_in)(e_in)
      y_vjp, vjp_fn = jax.vjp(jsp.linalg.logm, a_in)
      (ct_vjp,) = vjp_fn(e_in)
      return y_lin, dy_lin, ct_lt, y_vjp, ct_vjp

    y_lin, dy_lin, ct_lt, y_vjp, ct_vjp = _lin_vjp_check(a, e)
    self._assert_norm_close(y_lin, y_vjp, tol)
    self._assert_norm_close(dy_lin, _JVP_LOGM(a, e), tol)
    self._assert_norm_close(ct_lt, ct_vjp, tol)

  @jtu.sample_product(dtype=inexact_types)
  def testLogmSecondOrderJvp(self, dtype):
    rng = self.rng()
    is_f64 = _is_f64(dtype)
    is_cplx = _is_complex(dtype)
    ref_dt = _ref_dtype(dtype)

    @jit
    def _jvp2(a, e1, e2):
      frechet = lambda x: jvp(jsp.linalg.logm, (x,), (e1,))[1]
      return jvp(frechet, (a,), (e2,))[1]

    with self.subTest("finite_difference"):
      rand = 1.2 * _randn(rng, (2, 2), dtype, unit_norm=True)
      a = osp_linalg.expm(rand).astype(dtype)
      e1 = _randn(rng, (2, 2), dtype, unit_norm=True).astype(dtype)
      e2 = _randn(rng, (2, 2), dtype, unit_norm=True).astype(dtype)
      d2_got = _jvp2(a, e1, e2)
      step, fd_tol = _fd_step_and_tol(dtype)
      jvp_plus = np.asarray(_JVP_LOGM(a + step * e2, e1), dtype=ref_dt)
      jvp_minus = np.asarray(_JVP_LOGM(a - step * e2, e1), dtype=ref_dt)
      d2_fd = (jvp_plus - jvp_minus) / (2.0 * step)
      self._assert_norm_close(d2_got, d2_fd, fd_tol)

    with self.subTest("huge_1x1"):
      # Naive 1 / a^2 would overflow in |a|^2 at this scale.
      scale_big = 2.0 ** (600 if is_f64 else 80)
      entry = scale_big * (1.0 + 1j) if is_cplx else scale_big
      a_big = np.array([[entry]], dtype=dtype)
      e_big = np.array([[scale_big]], dtype=dtype)
      expected = np.array([[0.5j if is_cplx else -1.0]], dtype=dtype)
      tol1 = _roundoff(1, dtype)
      self._assert_rel_close(_jvp2(a_big, e_big, e_big), expected, tol1)

    if not is_cplx:
      with self.subTest("grad_grad_1x1"):
        def _scalar_log_at_2(t):
          return jnp.sum(jsp.linalg.logm(jnp.array([[2.0 + t]], dtype=dtype)))

        got = jit(grad(grad(_scalar_log_at_2)))(jnp.array(0.0, dtype=dtype))
        expected = np.array(-0.25, dtype=dtype)
        self._assert_rel_close(got, expected, _roundoff(1, dtype))

  @jtu.sample_product(dtype=float_types)
  def testLogmHessian(self, dtype):
    rng = self.rng()
    tol2 = _roundoff(2, dtype)
    loss_fn = lambda x, tgt: 0.5 * jnp.sum((jsp.linalg.logm(x) - tgt) ** 2)
    hess_fn = jit(jax.hessian(loss_fn))
    grad_fn = jit(grad(loss_fn))
    zeros = np.zeros((2, 2), dtype=dtype)

    with self.subTest("finite_difference"):
      rand = 1.2 * _randn(rng, (2, 2), dtype, unit_norm=True)
      a = osp_linalg.expm(rand).astype(dtype)
      hess = hess_fn(a, zeros)
      self.assertTrue(jnp.all(jnp.isfinite(hess)))
      hess_flat = hess.reshape((4, 4))
      self._assert_norm_close(hess_flat, hess_flat.T, tol2)

      # scale=0.25 keeps a +/- step well inside the domain of logm.
      step, fd_tol = _fd_step_and_tol(dtype, scale=0.25)
      hess_fd = np.zeros((4, 4), dtype=np.float64)
      for idx in range(4):
        e = np.zeros((2, 2), dtype=dtype)
        e[idx // 2, idx % 2] = step
        grad_plus = np.asarray(grad_fn(a + e, zeros), dtype=np.float64)
        grad_minus = np.asarray(grad_fn(a - e, zeros), dtype=np.float64)
        hess_fd[:, idx] = ((grad_plus - grad_minus) / (2.0 * step)).ravel()
      self._assert_norm_close(hess_flat, hess_fd, fd_tol)

    with self.subTest("tiny_residual"):
      # Near a minimum with a tiny residual (1e-37), tangent scaling must not
      # corrupt second-order derivatives (diagonal Hessian is 1 / d^2).
      diag_vals = np.array([0.05, 20.0], dtype=dtype)
      a_min = jnp.diag(diag_vals)
      pert = jnp.array([[0.0, 1e-37], [0.0, 0.0]], dtype=dtype)
      hess_min = hess_fn(a_min, _LOGM_JIT(a_min) + pert)
      self.assertTrue(jnp.all(jnp.isfinite(hess_min)))
      diag_h = jnp.array([hess_min[0, 0, 0, 0], hess_min[1, 1, 1, 1]], dtype)
      expected_diag = (1.0 / (diag_vals**2)).astype(dtype)
      self._assert_rel_close(diag_h, expected_diag, 4.0 * tol2)

    with self.subTest("bfloat16_matmul"):
      # Second-order AD through `_inv_with_lu_jvp` must stay at highest matmul
      # precision even under a `bfloat16` default precision.
      a_rot = _rot2x2(np.pi - 0.2, dtype)
      hess_ref = hess_fn(a_rot, zeros).reshape((4, 4))
      with jax.default_matmul_precision("bfloat16"):
        hess_bf16 = hess_fn(a_rot, zeros).reshape((4, 4))
      self._assert_norm_close(hess_bf16, hess_ref, 4.0 * tol2)
      self._assert_norm_close(hess_bf16, hess_bf16.T, 4.0 * tol2)
      # log((1 + t) R) = log(R) + log1p(t) I with tr(log(R)) = 0 -> f''(0) = 2.
      v_rot = a_rot.ravel().astype(np.float64)
      quad = float(v_rot @ np.asarray(hess_bf16, dtype=np.float64) @ v_rot)
      self._assert_rel_close(quad, 2.0, 4.0 * tol2)

  @jtu.sample_product(dtype=float_types)
  def testLogmRevOverRev(self, dtype):
    rng = self.rng()
    rand = _randn(rng, (2, 2), dtype, unit_norm=True)
    # Use an independent non-commuting direction e (not rand).
    e = _randn(rng, (2, 2), dtype, unit_norm=True).astype(dtype)
    a = osp_linalg.expm(1.2 * rand).astype(dtype)
    f_t = lambda t: 0.5 * jnp.sum(jsp.linalg.logm(a + t * e) ** 2)
    d2_rr = float(jit(grad(grad(f_t)))(dtype(0.0)))
    d1_fn = jit(grad(f_t))
    step, fd_tol = _fd_step_and_tol(dtype, scale=0.25)
    d1_plus = float(d1_fn(dtype(step)))
    d1_minus = float(d1_fn(dtype(-step)))
    d2_fd = (d1_plus - d1_minus) / (2.0 * step)
    self.assertLessEqual(abs(d2_rr - d2_fd), fd_tol * max(abs(d2_fd), 1.0))

  @jtu.sample_product(dtype=inexact_types)
  def testLogmBranchCutAd(self, dtype):
    rng = self.rng()
    is_f64 = _is_f64(dtype)
    is_cplx = _is_complex(dtype)
    eps = _eps(dtype)
    tol2 = _roundoff(2, dtype)
    delta = 2.0 ** (-32 if is_f64 else -14)
    cut_tol = 64.0 * eps / delta
    rot_close = _rot2x2(np.pi - delta, dtype)

    with self.subTest("rotation"):
      # Compare the Fréchet derivative with the SciPy block reference and check
      # that the VJP is its transpose.
      a_rot = _rot2x2(np.pi - 0.2, dtype)
      e_rot = _randn(rng, (2, 2), dtype, unit_norm=True).astype(dtype)
      ct_rot = _randn(rng, (2, 2), dtype, unit_norm=True).astype(dtype)
      ref_rot = _ref_frechet(a_rot, e_rot, dtype)
      self._assert_norm_close(_JVP_LOGM(a_rot, e_rot), ref_rot, 20.0 * tol2)
      self._assert_adjoint_close(a_rot, e_rot, ct_rot, dtype)

    with self.subTest("near_neg_identity"):
      # D logm(R)[I] = R^T tests step-1 coupling. At delta = 2^-14 (f32) or
      # 2^-32 (f64), 1 + cos(pi - delta) rounds to 0, so an uncoupled step 1
      # would be off by ~1.0, while coupling stays within 64 * eps / delta.
      d_rot = _JVP_LOGM(rot_close, np.eye(2, dtype=dtype))
      self._assert_abs_close(d_rot, rot_close.T, cut_tol)

    with self.subTest("spectators"):
      # Unit bulk, reciprocal pair 2^{+/-k}, and sheared blocks must not stop
      # step-1 coupling on the one near-cut eigenvalue.
      if is_cplx:
        lead = np.array([[-1.0 + 1j * delta]], dtype=dtype)
        expected_lead = 1.0 / lead
      else:
        lead = rot_close
        expected_lead = rot_close.T
      lead_n = lead.shape[0]
      rec_exp = 10 if is_f64 else 5
      spectator_diags = (
          [1.0] * (8 - lead_n),
          [1.0] * (2 - lead_n) + [2.0**rec_exp, 2.0 ** (-rec_exp)],
      )
      mats = [
          osp_linalg.block_diag(lead, np.diag(rest)).astype(dtype)
          for rest in spectator_diags
      ]
      if is_cplx:
        a_shear = np.array(
            [
                [-1.0 + 1j * delta, 0.0, 0.0, 0.0],
                [0.0, 1.0, 10.0, -10.0],
                [1.0, 0.0, 1.0, 0.0],
                [1.0, 0.0, 0.0, 1.0],
            ],
            dtype=dtype,
        )
        mats.extend((a_shear, a_shear.T))
      for mat in mats:
        mask = np.array([1] * lead_n + [0] * (mat.shape[0] - lead_n), dtype)
        got = _JVP_LOGM(mat, np.diag(mask))[:lead_n, :lead_n]
        self._assert_abs_close(got, expected_lead, cut_tol)

    with self.subTest("scalar_1x1"):
      # Failed slices get zero gradient next to a healthy one; complex JVPs
      # near the branch cut and near the largest float stay accurate.
      tol1 = _roundoff(1, dtype)
      a_batch = np.array([[[2.0]], [[0.0]], [[-1.0]]], dtype=dtype)
      grad_first = jit(grad(lambda x: jnp.real(jnp.sum(jsp.linalg.logm(x)[0]))))
      grad_1x1 = grad_first(a_batch)
      self._assert_rel_close(grad_1x1[0], np.array([[0.5]], dtype=dtype), tol1)
      self._assert_abs_close(grad_1x1[1:], np.zeros((2, 1, 1), dtype), 0.0)
      if is_cplx:
        a_nc = np.array([[-1.0 + 1j * delta]], dtype=dtype)
        d_nc = _JVP_LOGM(a_nc, np.array([[1.0 + 0j]], dtype=dtype))
        self._assert_rel_close(d_nc, 1.0 / a_nc, tol1)
        v_big = float(np.finfo(dtype).max) * 0.8
        a_big = np.array([[v_big + 1j * v_big]], dtype=dtype)
        e_big = np.array([[v_big + 0j]], dtype=dtype)
        expected_big = np.array([[0.5 - 0.5j]], dtype=dtype)
        self._assert_rel_close(_JVP_LOGM(a_big, e_big), expected_big, tol1)

  @jtu.sample_product(dtype=inexact_types)
  def testLogmVmapGrad(self, dtype):
    rng = self.rng()
    tol = _roundoff(2, dtype)
    rand = _randn(rng, (2, 2), dtype, unit_norm=True)
    mix = np.stack([
        np.eye(2) + 0.15 * rand,
        osp_linalg.expm(1.2 * rand),
        _rot2x2(np.pi - 0.2),
    ]).astype(dtype)
    loss = lambda m: jnp.real(jnp.sum(jsp.linalg.logm(m) ** 2))
    grad_fn = jit(grad(loss))
    vmap_grad_fn = jit(vmap(grad(loss)))
    vmap_jvp_fn = jit(vmap(lambda x, e: jvp(jsp.linalg.logm, (x,), (e,))[1]))

    with self.subTest("parity"):
      grad_vmap = vmap_grad_fn(mix)
      grad_loop = jnp.stack([grad_fn(mix[i]) for i in range(3)])
      self._assert_norm_close(grad_vmap, grad_loop, tol)

    with self.subTest("keeps_conditionals"):
      # vmap(grad) and vmap(jvp) keep the same cond/switch ops as batched calls.
      self._assert_same_conditionals(
          vmap_grad_fn.lower(mix).as_text(), grad_fn.lower(mix).as_text()
      )
      self._assert_same_conditionals(
          vmap_jvp_fn.lower(mix, mix).as_text(),
          _JVP_LOGM.lower(mix, mix).as_text(),
      )

  @jtu.sample_product(dtype=inexact_types)
  def testLogmGradNoNanLeak(self, dtype):
    rng = self.rng()
    is_f64 = _is_f64(dtype)
    is_cplx = _is_complex(dtype)
    tol2 = _roundoff(2, dtype)
    eye2 = np.eye(2, dtype=dtype)
    ones2 = np.ones((2, 2), dtype=dtype)
    zeros2 = np.zeros((2, 2), dtype=dtype)

    with self.subTest("failed_slices"):
      rand = _randn(rng, (2, 2), dtype, unit_norm=True)
      # near_neg_i has eigenvalues -1 +/- 1e-19j, so it may round onto or off
      # the branch cut and is excluded from must_fail.
      raw_cases = {
          "healthy_expm": osp_linalg.expm(0.8 * rand),
          "neg_eig": np.diag([-1.0, 2.0]),
          "healthy_fast": np.eye(2) + 0.15 * rand,
          "zeros": np.zeros((2, 2)),
          "rank1": np.array([[1.0, 2.0], [2.0, 4.0]]),
          "has_nan": np.array([[np.nan, 0.0], [0.0, 1.0]]),
          "has_inf": np.array([[np.inf, 0.0], [0.0, 1.0]]),
          "near_neg_i": np.array([[-1.0, 1e-19], [-1e-19, -1.0]]),
      }
      cases = {name: mat.astype(dtype) for name, mat in raw_cases.items()}
      names = list(cases)
      must_fail = {"neg_eig", "zeros", "rank1", "has_nan", "has_inf"}
      batch = np.stack(list(cases.values()))

      nansum_loss = lambda x: jnp.nansum(jnp.real(jsp.linalg.logm(x)))
      nansum_grad_fn = jit(grad(nansum_loss))
      vmap_nansum_grad_fn = jit(vmap(grad(nansum_loss)))
      first_loss = lambda x: jnp.sum(jnp.real(jsp.linalg.logm(x)[0]))
      grad_nansum = np.asarray(nansum_grad_fn(batch))
      grad_vmap = np.asarray(vmap_nansum_grad_fn(batch))
      grad_first = np.asarray(jit(grad(first_loss))(batch))
      self.assertTrue(np.all(np.isfinite(grad_nansum)))
      self.assertTrue(np.all(np.isfinite(grad_vmap)))
      self.assertTrue(np.all(np.isfinite(grad_first)))

      # Match non-zero singleton gradients on healthy slices so an all-zero
      # backward pass cannot pass this leak check.
      for name in ("healthy_expm", "healthy_fast"):
        idx = names.index(name)
        ref_grad = np.asarray(nansum_grad_fn(cases[name]))
        self.assertGreater(float(np.linalg.norm(ref_grad)), 0.1, name)
        self._assert_norm_close(grad_nansum[idx], ref_grad, tol2, msg=name)
        self._assert_norm_close(grad_vmap[idx], ref_grad, tol2, msg=f"v_{name}")
        if idx == 0:
          self._assert_norm_close(grad_first[0], ref_grad, tol2, msg=name)

      fail_idx = [i for i, name in enumerate(names) if name in must_fail]
      fail_zeros = np.zeros((len(fail_idx), 2, 2), dtype=dtype)
      self._assert_abs_close(grad_nansum[fail_idx], fail_zeros, 0.0)
      rest_zeros = np.zeros((len(names) - 1, 2, 2), dtype=dtype)
      self._assert_abs_close(grad_first[1:], rest_zeros, 0.0)

    with self.subTest("extreme_scales"):
      a_tiny = np.diag(np.array([1e-35, 2e-35], dtype=dtype))
      grad_tiny = jnp.diag(_VJP_LOGM(a_tiny, ones2))
      exp_tiny = np.array([1e35, 5e34], dtype=dtype)
      self._assert_rel_close(grad_tiny, exp_tiny, tol2)

      t_scale = 1e-300 if is_f64 else 2e-38
      e_ratio = 1e-25 if is_f64 else 1e-10
      a_scaled = dtype(t_scale) * eye2
      e_nu = np.diag(np.array([1.0, e_ratio], dtype=dtype))
      d_nu = jnp.diag(_JVP_LOGM(a_scaled, e_nu))
      exp_nu = np.array([1.0 / t_scale, e_ratio / t_scale], dtype=dtype)
      self._assert_rel_close(d_nu, exp_nu, 2.0 * tol2)

      wide_s = 1e150 if is_f64 else 1e13
      a_wide = np.diag(np.array([1.0 / wide_s, wide_s], dtype=dtype))
      grad_wide = jnp.diag(_VJP_LOGM(a_wide, ones2))
      exp_wide = np.array([wide_s, 1.0 / wide_s], dtype=dtype)
      self._assert_rel_close(grad_wide, exp_wide, 2.0 * tol2)

    with self.subTest("wide_range_tangent"):
      # Wide-range tangent directions at A = I must not underflow small entries.
      scale_wr = 2.0 ** (600 if is_f64 else 80)
      e_wr = np.diag(np.array([scale_wr, 1.0 / scale_wr], dtype=dtype))
      ct_wr = np.diag(np.array([0.0, scale_wr], dtype=dtype))
      one = np.array(1.0, dtype=dtype)
      self._assert_rel_close(jnp.sum(ct_wr * _JVP_LOGM(eye2, e_wr)), one, tol2)
      self._assert_rel_close(jnp.sum(_VJP_LOGM(eye2, ct_wr) * e_wr), one, tol2)
      if is_cplx:
        one_r = np.array(1.0, dtype=np.finfo(dtype).dtype)
        e_c1 = np.array([[scale_wr + 1j / scale_wr]], dtype)
        e_sep = np.diag(np.array([scale_wr, 1j / scale_wr], dtype))
        e_same = np.array([[scale_wr + 1j / scale_wr, 0.0], [0.0, 0.0]], dtype)
        cplx_cases = (
            (np.ones((1, 1), dtype=dtype), e_c1, (0, 0)),
            (eye2, e_sep, (1, 1)),
            (eye2, e_same, (0, 0)),
        )
        for a_c, e_c, pos in cplx_cases:
          val = jnp.imag(_JVP_LOGM(a_c, e_c)[pos]) * scale_wr
          self._assert_rel_close(val, one_r, tol2)

    with self.subTest("adjoint_and_singular"):
      im = 1j if is_cplx else 0.0
      a_ns = np.array([[1.5 + 0.25 * im, 0.0], [1.25 + im, 0.75]], dtype=dtype)
      e_ns = np.array([[1.0 + 0.3 * im, 0.5], [-0.3, 0.7 - 0.4 * im]], dtype)
      ct_ns = np.array([[0.2 - 0.5 * im, -0.4], [0.8, 0.1 + 0.6 * im]], dtype)
      self._assert_adjoint_close(a_ns, e_ns, ct_ns, dtype)

      # Singular input must yield either all-finite output/grad or all-NaN
      # output with an exactly zero gradient (never Inf or partial NaN).
      a_sing = np.array([[7.0, 7.0], [13.0, 13.0]], dtype=dtype)
      sing_out = np.asarray(_LOGM_JIT(a_sing))
      if np.all(np.isfinite(sing_out)):
        self.assertTrue(np.all(np.isfinite(_VJP_LOGM(a_sing, ones2))))
      else:
        self._assert_all_nan(sing_out, dtype)
        self._assert_abs_close(_VJP_LOGM(a_sing, ones2), zeros2, 0.0)

  @jtu.sample_product(dtype=inexact_types)
  def testLogmNearIdentitySterbenz(self, dtype):
    rng = self.rng()
    is_f64 = _is_f64(dtype)
    ref_dt = _ref_dtype(dtype)
    base = _randn(rng, (4, 4), dtype, unit_norm=True)
    eye4 = np.eye(4, dtype=dtype)
    rel_tol = _roundoff(4, dtype)

    def _log1p_cubic(a_mat):
      z = (a_mat - eye4).astype(ref_dt)
      return z - 0.5 * (z @ z) + (z @ z @ z) / 3.0

    with self.subTest("alone"):
      # A - I is exact in floating point; check relative to small ||ref||_F.
      a = eye4 + ((1e-8 if is_f64 else 1e-4) * base).astype(dtype)
      self._assert_norm_close(jsp.linalg.logm(a), _log1p_cubic(a), rel_tol)

    with self.subTest("mixed_batch"):
      # A near-identity slice batched with a general one keeps that accuracy.
      a_near = eye4 + ((1e-12 if is_f64 else 1e-6) * base).astype(dtype)
      a_gen = osp_linalg.expm(1.2 * base).astype(dtype)
      got = np.asarray(_LOGM_JIT(np.stack([a_near, a_gen])))[0]
      self._assert_norm_close(got, _log1p_cubic(a_near), rel_tol)

  def testLogmConstantsAndBounds(self):
    """Cross-checks logm constants and derived _params against theory."""
    M = logm_internal
    F = fractions.Fraction
    p32 = M._params(np.float32)
    p64 = M._params(np.float64)
    exact_binom = [F(1)]
    for deg_k in range(1, 16):
      exact_binom.append(exact_binom[-1] * F(2 * deg_k - 1, 2 * deg_k))
    binom_f = [float(c) for c in exact_binom]
    psi = np.linspace(0.0, 2.0 * np.pi, 256, endpoint=False)
    r0, r1, r2, r3 = M._NS_RESID_COEFFS

    with self.subTest("taylor_coefficients"):
      expected_coeffs = tuple(binom_f[:7])
      self.assertEqual(M._INV_SQRT_COEFFS, expected_coeffs)
      # Residual polynomial 1 - p_3(e)^2 * (1 - e) must vanish through e^3.
      p3 = np.array(exact_binom[:4], dtype=object)
      one_minus_e = np.array([F(1), F(-1)], dtype=object)
      prod = np.convolve(np.convolve(p3, p3), one_minus_e)
      resid = [F(1) - prod[0]] + [-c for c in prod[1:]]
      self.assertEqual(resid[:4], [F(0)] * 4)
      self.assertEqual(M._NS_RESID_COEFFS, tuple(float(c) for c in resid[4:]))
      self.assertTrue(all(c > 0 for c in resid[4:]))
      self.assertEqual(sum(resid[4:]), F(1))

      # Principal branch: Re(p_3(z)) >= 9/16 on |z| <= 1. One NS step contracts
      # from _NS_RADIUS, and two from _FAST_THRESH reach refine_tol.
      unit = np.exp(1j * psi)
      p3_unit = sum(c * (unit**k) for k, c in enumerate(binom_f[:4]))
      self.assertGreaterEqual(float(np.min(p3_unit.real)), 9.0 / 16.0 - 1e-15)
      eval_r = lambda x: (x**4) * (r0 + x * (r1 + x * (r2 + x * r3)))
      self.assertLess(eval_r(M._NS_RADIUS), 0.65)
      self.assertLess(eval_r(eval_r(M._FAST_THRESH)), p64.refine_tol)

    with self.subTest("tail_bounds"):
      c7 = binom_f[7]
      for params, dt in ((p32, np.float32), (p64, np.float64)):
        eps_dt = _eps(dt)
        t = params.refine_tol
        t_ad = M._params(dt, for_ad=True).refine_tol
        self.assertLessEqual(c7 * (t**7) / (1.0 - t), 0.25 * eps_dt)
        deriv_ub = 7.0 * c7 * (t_ad**6) / ((1.0 - t_ad) ** 2)
        self.assertLessEqual(deriv_ub, 0.25 * eps_dt)
        e_circ = t * np.exp(1j * psi)
        exact_is = (1.0 - e_circ) ** (-0.5)
        tail_val = sum(binom_f[k] * (e_circ**k) for k in range(7, 16))
        max_rel = float(np.max(np.abs(tail_val / exact_is)))
        self.assertLess(max_rel, 0.3 * eps_dt)
      cayley_bound = M._FAST_THRESH / (2.0 - M._FAST_THRESH)
      self.assertAlmostEqual(cayley_bound, 1.0 / 3.0, places=15)

    with self.subTest("params"):
      for params, dt in ((p32, np.float32), (p64, np.float64)):
        fi = np.finfo(dt)
        eps_dt = float(fi.eps)
        n_euler = 1 << (params.euler_squarings + 1)
        self.assertLess((0.5 * M._FAST_THRESH) ** n_euler, 0.01 * eps_dt)
        n_blocks, block_len = params.atanh_blocks
        deg = 2 * n_blocks * block_len - 1
        c_th = params.c_thresh
        w_max = math.sqrt(2.0 * c_th - c_th * c_th) / (1.0 - c_th)
        w_tail = (w_max ** (deg + 1)) / ((deg + 2) * (1.0 - w_max**2))
        self.assertLess(w_tail, 0.05 * eps_dt)

        max_eh = M._max_exp_half(dt)
        self.assertLessEqual(2.0 * max_eh, -int(fi.minexp))
        self.assertGreaterEqual(2.0 ** (-2.0 * max_eh), float(fi.tiny))
        self.assertLess(2.0 * max_eh, int(fi.maxexp))
        self.assertLess(2.0 ** (0.5 * max_eh), math.sqrt(float(fi.max)))

    dt_cur = np.float64 if config.enable_x64.value else np.float32
    eps_cur = _eps(dt_cur)
    no_pow, yes_pow = jnp.array(False), jnp.array(True)
    rng = self.rng()

    with jax.default_matmul_precision("highest"):
      with self.subTest("certification"):
        tol5 = _roundoff(5, dt_cur)
        e_rand = jnp.asarray((0.3 * rng.standard_normal((5, 5))).astype(dt_cur))
        ub1, f1 = (float(v) for v in M._safe_ub_and_frob(e_rand))
        ub2, f2 = (float(v) for v in M._safe_ub_and_frob(e_rand @ e_rand))
        self.assertLessEqual(ub2, ub1 * ub1 + tol5)
        _, e_next = M._quartic_ns_step(e_rand)
        _, f_next = (float(v) for v in M._safe_ub_and_frob(e_next))
        f_cert = (f2**2) * (r0 + r1 * f1 + r2 * f2 + r3 * f1 * f2)
        self.assertLessEqual(f_next, f_cert + tol5)
        # Reject rho > 1 even with power checks enabled.
        rho = float(np.max(np.abs(np.linalg.eigvals(np.asarray(e_rand)))))
        e_big = jnp.asarray((1.2 / rho) * np.asarray(e_rand), dtype=dt_cur)
        ub_big = M._safe_ub_and_frob(e_big)[0]
        self.assertFalse(bool(M._is_ns_certified(e_big, ub_big, yes_pow)))
        # Deterministic 16x16 nilpotent shift: ub(E^m) = 1 for m <= 8, E^16 = 0.
        shift = jnp.asarray(np.diag(np.ones(15, dtype=dt_cur), 1))
        ub_shift = M._safe_ub_and_frob(shift)[0]
        self.assertFalse(bool(M._is_ns_certified(shift, ub_shift, no_pow)))
        self.assertTrue(bool(M._is_ns_certified(shift, ub_shift, yes_pow)))

      with self.subTest("rounding_guard"):
        # A 16x16 float32 block cycle with rho(E) > 1.05 whose computed E^16 can
        # cancel must not be certified <= _NS_RADIUS. Six 4s and one 2 multiply
        # to b = 2^13, so E^8 = I_8 (x) closing, closing^2 = d^2 I, and
        # rho(E) = d^(1/8) ~= 1.071.
        b = np.float32(2**13)
        d = np.float32(1.732421875)
        two = np.float32(2.0)
        closing = np.array([[b + d, b], [-b - two * d, -b - d]], np.float32)
        closing64 = closing.astype(np.float64)
        self.assertGreater(float(d) ** (1.0 / 8.0), 1.05)
        exp_sq = float(d) ** 2 * np.eye(2)
        self._assert_abs_close(closing64 @ closing64, exp_sq, 1e-6)
        cycle = np.kron(np.diag([4, 4, 4, 4, 4, 4, 2], 1), np.eye(2))
        e_adv = cycle.astype(np.float32)
        e_adv[14:, :2] = closing / b
        e_adv_arr = jnp.asarray(e_adv)
        ub_adv = M._safe_ub_and_frob(e_adv_arr)[0]
        self.assertFalse(bool(M._is_ns_certified(e_adv_arr, ub_adv, yes_pow)))

      with self.subTest("polynomial_helpers"):
        ring = np.exp(1j * psi[::8])

        def _to_ring(radius, c_dt):
          pts = (radius * ring).astype(c_dt)
          return jnp.asarray(pts[:, None, None]), pts.astype(np.complex128)

        jax_cases = [(p32, np.float32, np.complex64)]
        if config.enable_x64.value:
          jax_cases.append((p64, np.float64, np.complex128))
        for params, dt, c_dt in jax_cases:
          fi = np.finfo(dt)
          tol = 10.0 * float(fi.eps)
          for exp_val in (int(fi.minexp), -1, 0, 1, int(fi.maxexp) - 1):
            got_p2 = float(M._pow2_int(jnp.array(exp_val, dtype=dt)))
            self.assertEqual(got_p2, math.ldexp(1.0, exp_val))

          c_th = params.c_thresh
          w_max = math.sqrt(2.0 * c_th - c_th * c_th) / (1.0 - c_th)
          w_in, w64 = _to_ring(w_max, c_dt)
          got_at = np.asarray(M._atanh_poly(w_in, params.atanh_blocks))[:, 0, 0]
          ref_at = np.arctanh(w64)
          got_at64 = got_at.astype(np.complex128)
          err_at = np.abs(got_at64 - ref_at) / np.abs(ref_at)
          self.assertLess(float(np.max(err_at)), tol)

          z_in, z64 = _to_ring(M._FAST_THRESH, c_dt)
          cayley = M._cayley_euler(z_in, params.euler_squarings)
          got_c = np.asarray(cayley)[:, 0, 0]
          ref_c = z64 / (2.0 + z64)
          err_c = np.abs(got_c.astype(np.complex128) - ref_c) / np.abs(ref_c)
          self.assertLess(float(np.max(err_c)), tol)

          e_in, e64 = _to_ring(0.45, c_dt)
          h_step, r_step = M._quartic_ns_step(e_in)
          got_h = np.asarray(h_step)[:, 0, 0]
          got_r = np.asarray(r_step)[:, 0, 0]
          p3_ref = sum(c * (e64**k) for k, c in enumerate(binom_f[:4]))
          r_ref = 1.0 - (p3_ref**2) * (1.0 - e64)
          self.assertAllClose(got_h, p3_ref.astype(c_dt), atol=tol, rtol=tol)
          self.assertAllClose(got_r, r_ref.astype(c_dt), atol=tol, rtol=tol)
          eye1 = jnp.ones((1, 1, 1), dtype=c_dt)
          got_ref = np.asarray(M._ns_refine(eye1, e_in))[:, 0, 0]
          p6_ref = sum(c * (e64**k) for k, c in enumerate(binom_f[:7]))
          self.assertAllClose(got_ref, p6_ref.astype(c_dt), atol=tol, rtol=tol)

      with self.subTest("centering"):
        # Optimality of _center_for_ns: alpha * ||M||_F^2 == Re tr(M).
        a_rand = (np.eye(3) + 0.3 * rng.standard_normal((3, 3))).astype(dt_cur)
        m_mat = a_rand.T @ a_rand + 0.5 * np.eye(3, dtype=dt_cur)
        alpha = float(M._center_for_ns(jnp.asarray(m_mat), jnp.array(False))[0])
        # TPU v4's default log2 has ~2e-4 f32 error; keep CPU/GPU at 20 * eps.
        is_tpu_f32 = jtu.test_device_matches(["tpu"]) and dt_cur == np.float32
        alpha_tol = 2e-4 if is_tpu_f32 else 20.0 * eps_cur
        lhs = alpha * float(np.sum(m_mat * m_mat))
        self._assert_rel_close(lhs, float(np.trace(m_mat)), alpha_tol)


if __name__ == "__main__":
  absltest.main(testLoader=jtu.JaxTestLoader())
