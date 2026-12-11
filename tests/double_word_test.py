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

"""Tests for double-word arithmetic (`jax._src.lax.double_word`).

Covers functions that return a result plus its exact rounding error (`two_sum`,
`two_prod`, and their variants), arithmetic on `(hi, lo)` pairs (`f2_add`,
`f2_add_ordered`, `f2_sum`, `f2_mul`, `f2_mul_big`, `f2_mul_exact_high`,
`f2_square`, `f2_recip`, `f2_div`), `mul_ln2`, and scalar/array broadcasting.
Higher-level functions (`log_f2`, `exp_f2_mant_exp`, `scale_f2_pow2`,
`poly_hybrid`) are tested through the special-function numerics tests.
"""

import fractions
import math

from absl.testing import absltest
import jax
from jax._src import config
from jax._src import test_util as jtu
from jax._src.lax import double_word as dw
import jax.numpy as jnp
import numpy as np

config.parse_flags_with_absl()

# ln(2) to ~133 bits of precision, more than enough for float64 double-word.
_LN2_EXACT = fractions.Fraction("0.6931471805599453094172321214581765680755")


def _to_fractions(*words) -> np.ndarray:
  """Returns the exact elementwise sum of `words` as a `Fraction` array."""

  def to_frac_array(w):
    vals = np.asarray(w, dtype=np.float64).ravel()
    return np.array([fractions.Fraction(float(v)) for v in vals], dtype=object)

  arrays = [to_frac_array(w) for w in words]
  return sum(arrays[1:], arrays[0])


class DoubleWordTest(jtu.JaxTestCase):

  def _rand_floats(self, dtype, n: int, exp_range: float) -> np.ndarray:
    """Returns `n` signed floats spanning +/-`exp_range` powers of 10."""
    rng = self.rng()
    exps = rng.uniform(-exp_range, exp_range, size=n)
    return (rng.normal(size=n) * 10.0**exps).astype(dtype)

  def _assert_normalized(self, hi, lo):
    """Asserts `|lo| <= 0.5 * ulp(hi)` (and `lo == 0` when `hi == 0`)."""
    hi_np, lo_np = np.asarray(hi), np.asarray(lo)
    half_ulp = np.where(hi_np == 0, 0.0, 0.5 * np.spacing(np.abs(hi_np)))
    bad = ~(np.abs(lo_np) <= half_ulp)
    self.assertFalse(
        np.any(bad),
        msg=f"unnormalized pair: hi={hi_np[bad][:3]}, lo={lo_np[bad][:3]}",
    )

  def _assert_pair_rel_err_le(self, hi, lo, expected, tol: float):
    """Asserts `hi + lo` matches `expected` within relative error `tol`."""

    def rel_err(actual, ref):
      if ref == 0:
        return 0.0 if actual == 0 else math.inf
      return float(abs(actual - ref) / abs(ref))

    actuals = _to_fractions(hi, lo)
    errs = [rel_err(a, e) for a, e in zip(actuals, expected, strict=True)]
    worst = max(range(len(errs)), key=errs.__getitem__)
    msg = f"index {worst}: actual={actuals[worst]}, expected={expected[worst]}"
    self.assertLessEqual(errs[worst], tol, msg=msg)

  @jtu.sample_product(dtype=jtu.dtypes.floating)
  def test_two_sum_and_fast_two_sum(self, dtype):
    a_np = self._rand_floats(dtype, n=128, exp_range=6.0)
    b_np = self._rand_floats(dtype, n=128, exp_range=6.0)
    # Indices 0-3: exact cancellation, a zero, near-cancellation, equal inputs.
    a_np[:4] = np.array([1.0, 0.0, 1e5, math.pi], dtype=dtype)
    b_np[:4] = np.array([-1.0, 2.5, -1e5 + 1e-2, math.pi], dtype=dtype)
    a, b = jnp.asarray(a_np), jnp.asarray(b_np)
    expected = _to_fractions(a_np) + _to_fractions(b_np)

    s, e = jax.jit(dw.two_sum)(a, b)
    self.assertArraysEqual(s, a + b)
    self._assert_pair_rel_err_le(s, e, expected, tol=0.0)

    # fast_two_sum requires |big| >= |small| (or big == 0, tested at index 1).
    swap = np.abs(a_np) < np.abs(b_np)
    big_np = np.where(swap, b_np, a_np)
    small_np = np.where(swap, a_np, b_np)
    big_np[1], small_np[1] = 0.0, 2.5
    big, small = jnp.asarray(big_np), jnp.asarray(small_np)

    s, e = jax.jit(dw.fast_two_sum)(big, small)
    self.assertArraysEqual(s, big + small)
    self._assert_pair_rel_err_le(s, e, expected, tol=0.0)

  @jtu.sample_product(dtype=jtu.dtypes.floating)
  def test_two_prod_and_two_prod_big(self, dtype):
    a_np = self._rand_floats(dtype, n=128, exp_range=6.0)
    b_np = self._rand_floats(dtype, n=128, exp_range=6.0)
    a_np[:3] = np.array([0.0, 1.0, -math.pi], dtype=dtype)
    b_np[:3] = np.array([2.5, -1.0, math.pi], dtype=dtype)
    a, b = jnp.asarray(a_np), jnp.asarray(b_np)
    expected = _to_fractions(a_np) * _to_fractions(b_np)

    p, e = jax.jit(dw.two_prod)(a, b)
    self.assertArraysEqual(p, a * b)
    self._assert_pair_rel_err_le(p, e, expected, tol=0.0)

    # two_prod_big splits operands with a bitmask. In float32 that gives
    # 12+12 bits and an exact result. In float64 the 26+27 split means the
    # product of the two low halves can round: allow <= 2^-104 relative error.
    pb, eb = jax.jit(dw.two_prod_big)(a, b)
    self.assertArraysEqual(pb, a * b)
    tol = 0.0 if dtype == np.float32 else 2.0**-104
    self._assert_pair_rel_err_le(pb, eb, expected, tol)

  @jtu.sample_product(dtype=jtu.dtypes.floating)
  def test_two_prod_big_and_f2_mul_big_near_max(self, dtype):
    # In float64, two_prod splits operands by multiplying by 2^27 + 1
    # (split26_f64), which overflows above 2^996. two_prod_big and f2_mul_big
    # use a bitmask instead and must stay finite and accurate near finfo.max.
    # In float32 both variants already use the bitmask, so this only checks
    # near-fmax behavior.
    fmax = float(np.finfo(dtype).max)
    eps = float(np.finfo(dtype).eps)

    # Operands near fmax with products that stay finite. Index 3 puts the large
    # operand in `b0` to test both positions. Low words are +/-0.25 ulp(hi).
    a0_np = np.array([0.5 * fmax, -0.75 * fmax, 0.9 * fmax, 1.125], dtype=dtype)
    b0_np = np.array([1.25, 1.125, 1.0 - 1e-3, -0.75 * fmax], dtype=dtype)
    ulp_a, ulp_b = np.spacing(np.abs(a0_np)), np.spacing(np.abs(b0_np))
    a1_np = np.array([0.25, -0.25, 0.0, 0.25], dtype=dtype) * ulp_a
    b1_np = np.array([0.25, -0.25, 0.25, -0.25], dtype=dtype) * ulp_b
    a0, a1 = jnp.asarray(a0_np), jnp.asarray(a1_np)
    b0, b1 = jnp.asarray(b0_np), jnp.asarray(b1_np)

    p0, p1 = jax.jit(dw.two_prod_big)(a0, b0)
    self.assertTrue(bool(jnp.all(jnp.isfinite(p0) & jnp.isfinite(p1))))
    prod_expected = _to_fractions(a0_np) * _to_fractions(b0_np)
    prod_tol = 0.0 if dtype == np.float32 else 2.0**-104
    self._assert_pair_rel_err_le(p0, p1, prod_expected, prod_tol)

    m0, m1 = jax.jit(dw.f2_mul_big)(a0, a1, b0, b1)
    self.assertTrue(bool(jnp.all(jnp.isfinite(m0) & jnp.isfinite(m1))))
    pair_expected = _to_fractions(a0, a1) * _to_fractions(b0, b1)
    self._assert_pair_rel_err_le(m0, m1, pair_expected, 4.0 * eps**2)

  @jtu.sample_product(dtype=jtu.dtypes.floating)
  def test_f2_arithmetic_accuracy(self, dtype):
    eps = float(np.finfo(dtype).eps)

    def rand_pair(n=64):
      # Keep |lo| < 0.5 * ulp(hi) so the pair is normalized.
      hi = self._rand_floats(dtype, n=n, exp_range=3.0)
      hi = np.where(hi == 0, 1.0, hi).astype(dtype)
      scale = self.rng().uniform(-0.4, 0.4, size=n)
      lo = (scale * np.spacing(np.abs(hi))).astype(dtype)
      return jnp.asarray(hi), jnp.asarray(lo)

    a0, a1 = rand_pair()
    b0, b1 = rand_pair()
    # Include zero at index 0 and exact cancellation (b == -a) at index 1.
    a0, a1 = a0.at[0].set(0.0), a1.at[0].set(0.0)
    b0, b1 = b0.at[1].set(-a0[1]), b1.at[1].set(-a1[1])

    a_exact, b_exact = _to_fractions(a0, a1), _to_fractions(b0, b1)
    sum_expected = a_exact + b_exact
    prod_expected = a_exact * b_exact
    sq_expected = a_exact * a_exact

    # f2_add and f2_add_ordered round when adding the low words, so when `a`
    # and `b` nearly cancel the error is relative to |a| + |b|, not |a + b|:
    # |actual - (a + b)| <= 4 * eps^2 * (|a| + |b|).
    swap = jnp.abs(a0) < jnp.abs(b0)
    ord_a0, ord_a1 = jnp.where(swap, b0, a0), jnp.where(swap, b1, a1)
    ord_b0, ord_b1 = jnp.where(swap, a0, b0), jnp.where(swap, a1, b1)
    add_cases = (
        (dw.f2_add, (a0, a1, b0, b1)),
        (dw.f2_add_ordered, (ord_a0, ord_a1, ord_b0, ord_b1)),
    )
    magnitudes = [float(m) for m in np.abs(a_exact) + np.abs(b_exact)]
    for fn, args in add_cases:
      with self.subTest(fn=fn.__name__):
        r0, r1 = jax.jit(fn)(*args)
        self._assert_normalized(r0, r1)
        diffs = np.abs(_to_fractions(r0, r1) - sum_expected)
        for i, (diff, mag) in enumerate(zip(diffs, magnitudes, strict=True)):
          self.assertLessEqual(
              float(diff), 4.0 * eps**2 * mag, msg=f"index {i}"
          )

    # f2_sum returns one float, so also allow its final rounding (eps * |sum|).
    total = jax.jit(dw.f2_sum)(a0, a1, b0, b1)
    diffs = np.abs(_to_fractions(total) - sum_expected)
    for i, (diff, ref, mag) in enumerate(
        zip(diffs, sum_expected, magnitudes, strict=True)
    ):
      tol = eps * float(abs(ref)) + 4.0 * eps**2 * mag
      self.assertLessEqual(float(diff), tol, msg=f"index {i}")

    for fn in (dw.f2_mul, dw.f2_mul_big):
      with self.subTest(fn=fn.__name__):
        r0, r1 = jax.jit(fn)(a0, a1, b0, b1)
        self._assert_normalized(r0, r1)
        self._assert_pair_rel_err_le(r0, r1, prod_expected, 4.0 * eps**2)

    # Half-width masked high words have 12 (f32) or 26 (f64) significand bits,
    # so `eh_a0 * eh_b0` is exact as f2_mul_exact_high requires.
    eh_a0, _ = dw.split_half_mask(a0)
    eh_b0, _ = dw.split_half_mask(b0)
    eh_expected = _to_fractions(eh_a0, a1) * _to_fractions(eh_b0, b1)
    with self.subTest(fn="f2_mul_exact_high"):
      r0, r1 = jax.jit(dw.f2_mul_exact_high)(eh_a0, a1, eh_b0, b1)
      self._assert_normalized(r0, r1)
      self._assert_pair_rel_err_le(r0, r1, eh_expected, 4.0 * eps**2)

    # Regression: on CPU under jit, f2_square used to lose its low word to
    # FMA contraction, dropping from ~eps^2 to ~eps error. See f2_square.
    with self.subTest(fn="f2_square"):
      sq0, sq1 = jax.jit(dw.f2_square)(a0, a1)
      self._assert_normalized(sq0, sq1)
      self._assert_pair_rel_err_le(sq0, sq1, sq_expected, 4.0 * eps**2)

    # b is nonzero everywhere, so test 1 / b and a / b (including 0 / b at
    # index 0 and a / -a == -1 at index 1).
    recip_expected = fractions.Fraction(1) / b_exact
    with self.subTest(fn="f2_recip"):
      r0, r1 = jax.jit(dw.f2_recip)(b0, b1)
      self._assert_normalized(r0, r1)
      self._assert_pair_rel_err_le(r0, r1, recip_expected, 4.0 * eps**2)

    div_expected = a_exact / b_exact
    with self.subTest(fn="f2_div"):
      q0, q1 = jax.jit(dw.f2_div)(a0, a1, b0, b1)
      self._assert_normalized(q0, q1)
      self._assert_pair_rel_err_le(q0, q1, div_expected, 4.0 * eps**2)

  @jtu.sample_product(dtype=jtu.dtypes.floating)
  def test_mul_ln2_accuracy(self, dtype):
    # k * ln2_hi and k * ln2_mid are exact (no rounding) for |k| up to
    # 256 (float32) or 2048 (float64). Test every integer in that range.
    eps = float(np.finfo(dtype).eps)
    k_lim = 256 if dtype == np.float32 else 2048
    ks = jnp.arange(-k_lim, k_lim + 1, dtype=dtype)

    hi, lo = jax.jit(dw.mul_ln2)(ks)
    self._assert_normalized(hi, lo)
    expected = _to_fractions(ks) * _LN2_EXACT
    self._assert_pair_rel_err_le(hi, lo, expected, eps**2)

  @jtu.sample_product(dtype=jtu.dtypes.floating)
  def test_broadcasting(self, dtype):
    # Every |v| lies between 0.1 and 10.1 so fast_two_sum's |a| >= |b|
    # precondition holds with c_small on the right and c_large on the left.
    v = jnp.array([[1.25, -2.5, 3.75], [0.5, 4.0, -1.5]], dtype=dtype)
    c_small = jnp.array(0.1, dtype=dtype)
    c_large = jnp.array(10.1, dtype=dtype)
    c_small_full = jnp.broadcast_to(c_small, v.shape)
    c_large_full = jnp.broadcast_to(c_large, v.shape)
    zero = jnp.zeros((), dtype=dtype)
    zero_full = jnp.zeros_like(v)

    def assert_matches(actual, expected):
      self.assertEqual((actual[0].shape, actual[1].shape), (v.shape, v.shape))
      self.assertEqual((actual[0].dtype, actual[1].dtype), (dtype, dtype))
      self.assertArraysEqual(actual[0], expected[0])
      self.assertArraysEqual(actual[1], expected[1])

    for fn in (dw.two_sum, dw.fast_two_sum, dw.two_prod, dw.two_prod_big):
      with self.subTest(fn=fn.__name__):
        assert_matches(jax.jit(fn)(v, c_small), jax.jit(fn)(v, c_small_full))
        assert_matches(jax.jit(fn)(c_large, v), jax.jit(fn)(c_large_full, v))

    # Scalar operands must give the same bits as operands broadcast by hand.
    assert_matches(
        jax.jit(dw.f2_add)(v, zero, c_small, zero),
        jax.jit(dw.f2_add)(v, zero_full, c_small_full, zero_full),
    )

    # Known XLA CPU limitation: f2_mul and f2_mul_big lose the low word when
    # `a0 * b0` broadcasts (XLA duplicates the multiply across fusions,
    # letting LLVM contract it into FMAs), leaving ~eps instead of ~eps^2
    # error. Require a bitwise match on GPU/TPU; only check `hi` on CPU.
    eps = float(np.finfo(dtype).eps)
    for fn in (dw.f2_mul, dw.f2_mul_big):
      with self.subTest(fn=fn.__name__):
        actual = jax.jit(fn)(v, zero, c_small, zero)
        expected = jax.jit(fn)(v, zero_full, c_small_full, zero_full)
        if jtu.test_device_matches(["cpu"]):
          self.assertEqual(
              (actual[0].shape, actual[1].shape), (v.shape, v.shape)
          )
          self.assertEqual((actual[0].dtype, actual[1].dtype), (dtype, dtype))
          self.assertAllClose(actual[0], expected[0], rtol=2.0 * eps, atol=0.0)
        else:
          assert_matches(actual, expected)


if __name__ == "__main__":
  absltest.main(testLoader=jtu.JaxTestLoader())
