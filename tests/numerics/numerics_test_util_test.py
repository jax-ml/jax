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

"""Unit tests for numerics precision testing utilities."""

import itertools

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax._src import config
from jax._src import test_util as jtu
import jax.numpy as jnp
from jax.tests.numerics import numerics_test_util as util
import mpmath
import numpy as np

config.parse_flags_with_absl()
config.update("jax_enable_x64", True)

bf16, f16, f32, f64 = jnp.bfloat16, jnp.float16, jnp.float32, jnp.float64


class UlpDiffTest(jtu.JaxTestCase):

  @parameterized.parameters(bf16, f16, f32, f64)
  def test_ulp_diff_ftz_and_sub_ulp(self, dtype):
    dt = np.dtype(dtype).type
    tiny = float(np.finfo(dtype).tiny)
    min_subnormal = float(np.nextafter(dt(0.0), dt(1.0)))
    max_subnormal = float(np.nextafter(dt(tiny), dt(0.0)))
    one = dt(1.0)
    next_one = np.nextafter(one, dt(2.0))
    ulp_one = mpmath.mpf(float(next_one)) - mpmath.mpf(1.0)
    mant_bits = np.finfo(dtype).nmant
    max_float = dt(np.finfo(dtype).max)
    ulp_max = mpmath.ldexp(1, np.finfo(dtype).maxexp - 1 - mant_bits)

    def ref_val(v):
      return v if dtype == f64 else float(v)

    base_cases = [
        # (x_dtype, ref, expected_ulp_ftz_true, expected_ulp_ftz_false)
        (dt(0.0), ref_val(min_subnormal), 0.0, 1.0),
        (dt(0.0), ref_val(max_subnormal), 0.0, float((1 << mant_bits) - 1)),
        (dt(min_subnormal), ref_val(max_subnormal), 0.0,
         float((1 << mant_bits) - 2)),
        (dt(0.0), ref_val(-0.0), 0.0, 0.0),
        (dt(tiny), ref_val(0.0), 1.0, float(1 << mant_bits)),
        (dt(tiny), ref_val(min_subnormal), 1.0, float((1 << mant_bits) - 1)),
        (dt(tiny), ref_val(max_subnormal), 1.0, 1.0),
        (dt(tiny), ref_val(-tiny), 2.0, float(1 << (mant_bits + 1))),
        (one, ref_val(float(next_one)), 1.0, 1.0),
        # Fractional / real ULP cases in [1.0, 2.0)
        (one, ref_val(mpmath.mpf(1.0) + 0.25 * ulp_one), 0.25, 0.25),
        (one, ref_val(mpmath.mpf(1.0) + 0.5 * ulp_one), 0.5, 0.5),
        (next_one, ref_val(mpmath.mpf(1.0) + 0.25 * ulp_one), 0.75, 0.75),
        # Continuous ULP distance across the max_float / infinity boundary
        (max_float, ref_val(mpmath.mpf(float(max_float)) + 0.5 * ulp_max),
         0.5, 0.5),
        (max_float, ref_val(mpmath.mpf(float(max_float)) + 0.75 * ulp_max),
         0.75, 0.75),
        (dt(np.inf), ref_val(mpmath.mpf(float(max_float)) + 0.5 * ulp_max),
         0.0, 0.0),
        (dt(np.inf), ref_val(mpmath.mpf(float(max_float)) + 0.25 * ulp_max),
         0.75, 0.75),
        (dt(np.inf), ref_val(float(max_float)), 1.0, 1.0),
    ]
    cases = base_cases + [
        (dt(-x), -y, exp_ftz, exp_no_ftz)
        for x, y, exp_ftz, exp_no_ftz in base_cases
    ]

    x_arr = np.array([x for x, _, _, _ in cases], dtype=dtype)
    y_arr = np.array(
        [y for _, y, _, _ in cases],
        dtype=object if dtype == f64 else np.float64,
    )
    expected_ftz = np.array([e for _, _, e, _ in cases], dtype=np.float64)
    expected_no_ftz = np.array([e for _, _, _, e in cases], dtype=np.float64)

    np.testing.assert_allclose(
        np.abs(util.ulp_diff(x_arr, y_arr, dtype, ftz=True)),
        expected_ftz,
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        np.abs(util.ulp_diff(x_arr, y_arr, dtype, ftz=False)),
        expected_no_ftz,
        rtol=1e-12,
    )

    for ftz, expected in [(True, expected_ftz), (False, expected_no_ftz)]:
      signed_ulps = util.ulp_diff(x_arr, y_arr, dtype, ftz=ftz)
      _, top_k = util.ulp_stats_from_signed_ulps(
          (x_arr,), x_arr, signed_ulps, k=len(cases)
      )
      self.assertAlmostEqual(top_k[0][0], float(np.max(expected)))

  @parameterized.parameters(bf16, f16, f32, f64)
  def test_signed_histogram_counts(self, dtype):
    dt = np.dtype(dtype).type
    center = dt(1.5)
    plus_one_ulp = np.nextafter(center, dt(2.0))
    minus_one_ulp = np.nextafter(center, dt(0.0))

    # 20 elements at +1 ULP, 15 elements at -1 ULP, 29 elements at 0 ULP.
    comp = np.array(
        [plus_one_ulp] * 20 + [minus_one_ulp] * 15 + [center] * 29, dtype=dtype
    )
    ref = np.full(64, 1.5, dtype=np.float64)

    signed_ulps = util.ulp_diff(comp, ref, dtype, ftz=False)
    counts_dict, top_k = util.ulp_stats_from_signed_ulps(
        (comp,), comp, signed_ulps, k=5
    )
    self.assertEqual(
        counts_dict,
        {"[-1, -0.5) ULP": 15, "0 ULP": 29, "(+0.5, +1] ULP": 20},
    )
    self.assertEqual(top_k[0][0], 1.0)

    hist_str = util.render_histogram_from_counts(counts_dict, 64)
    # Intermediate zero-count bins [-0.5, 0) and (0, +0.5] between [-1, -0.5)
    # and (+0.5, +1] must be included rather than skipped:
    expected_labels = [
        "[-1, -0.5) ULP:",
        "[-0.5, 0) ULP:",
        "0 ULP:",
        "(0, +0.5] ULP:",
        "(+0.5, +1] ULP:",
    ]
    hist_lines = hist_str.splitlines()
    self.assertLen(hist_lines, len(expected_labels))
    for line, expected_label in zip(hist_lines, expected_labels):
      self.assertIn(expected_label, line)

  def test_one_to_two_ulp_histogram_bins(self):
    signed_ulps = jnp.array(
        [-2.0, -1.75, -1.5, -1.25, 1.25, 1.5, 1.75, 2.0], dtype=jnp.float32
    )
    bins = np.asarray(util._map_to_bins(signed_ulps))
    labels = [util._BIN_LABELS[b] for b in bins]
    expected = [
        "[-2, -1.5) ULP",
        "[-2, -1.5) ULP",
        "[-1.5, -1) ULP",
        "[-1.5, -1) ULP",
        "(+1, +1.5] ULP",
        "(+1, +1.5] ULP",
        "(+1.5, +2] ULP",
        "(+1.5, +2] ULP",
    ]
    self.assertEqual(labels, expected)

  def test_ulp_stats_large_k(self):
    n = 16384 * 20
    x = np.ones(n, dtype=np.float32)
    signed_ulps = np.zeros(n, dtype=np.float64)
    counts_dict, top_k = util.ulp_stats_from_signed_ulps(
        (x,), x, signed_ulps, k=20000
    )
    self.assertEqual(counts_dict, {"0 ULP": n})
    self.assertLen(top_k, 20000)

  def test_signed_zero_check(self):
    # A function returning +0.0 where -0.0 is expected:
    @jax.jit
    def bad_neg_zero(x):
      return jnp.where(
          jnp.signbit(x) & (x == 0.0), jnp.asarray(0.0, dtype=x.dtype), x
      )

    identity_err = util.mpmath_reference(lambda x: x, lambda x: x)
    with self.assertRaises(AssertionError) as ctx:
      util.check_unary_precision(
          self,
          bad_neg_zero,
          identity_err,
          jnp.float16,
      )
    self.assertIn("Signed zero mismatch", str(ctx.exception))

    # Suppressing signed zero checks passes:
    util.check_unary_precision(
        self,
        bad_neg_zero,
        identity_err,
        jnp.float16,
        check_signed_zeros=False,
    )
    util.check_unary_precision(
        self,
        bad_neg_zero,
        identity_err,
        jnp.float16,
        check_signed_zeros=[(jtu.device_under_test(), {f16: False})],
    )

    # Under input_ftz=True on float64, flushing a negative subnormal input to
    # +0.0 instead of -0.0 must also be caught by the signed-zero check.
    tiny_f64 = np.finfo(np.float64).tiny

    @jax.jit
    def bad_f64_subnormal_ftz(x):
      return jnp.where(jnp.abs(x) < tiny_f64, jnp.float64(0.0), x)

    with self.assertRaises(AssertionError) as ctx_f64:
      util.check_unary_precision(
          self,
          bad_f64_subnormal_ftz,
          identity_err,
          jnp.float64,
          input_ftz=True,
      )
    self.assertIn("Signed zero mismatch", str(ctx_f64.exception))

    # Returning +0.0 when a negative nonzero reference underflows a narrow dtype
    # to -0.0 must also be caught (because ref has dtype, not float64).
    with self.assertRaises(AssertionError) as ctx_udf:
      util.check_unary_precision(
          self,
          jax.jit(lambda x: jnp.zeros_like(x)),
          util.float64_reference(lambda x: np.full_like(x, -1e-50)),
          jnp.float32,
          bounds=np.inf,
          max_samples=64,
      )
    self.assertIn("Signed zero mismatch", str(ctx_udf.exception))

    # Exact mpmath.mpf(0) has no sign bit, so _MpmathReference consults fast_fn
    # on float64 to enforce the expected zero sign.
    with self.assertRaises(AssertionError) as ctx_fast_z:
      util.check_unary_precision(
          self,
          jax.jit(lambda x: jnp.zeros_like(x)),
          util.mpmath_reference(
              lambda x: mpmath.mpf(0), lambda x: np.full_like(x, -0.0)
          ),
          jnp.float64,
          bounds=np.inf,
          max_samples=64,
      )
    self.assertIn("Signed zero mismatch", str(ctx_fast_z.exception))

    # If fast_fn returns a non-zero or NaN value where mpmath_fn returned exact
    # mpf(0), fast_fn's sign bit must not be enforced as a zero-sign mismatch.
    for bad_fast_val in (-1.0, -np.nan):
      util.check_unary_precision(
          self,
          jax.jit(lambda x: jnp.zeros_like(x)),
          util.mpmath_reference(
              lambda x: mpmath.mpf(0), lambda x, v=bad_fast_val: np.full_like(x, v)
          ),
          jnp.float64,
          bounds=np.inf,
          max_samples=64,
      )

    # A non-zero negative mpf that underflows float64 to -0.0 must also be
    # caught when computed returns +0.0 (without relying on fast_fn).
    with self.assertRaises(AssertionError) as ctx_mpf_udf:
      util.check_unary_precision(
          self,
          jax.jit(lambda x: jnp.zeros_like(x)),
          util.mpmath_reference(lambda x: -mpmath.mpf("1e-400")),
          jnp.float64,
          bounds=np.inf,
          max_samples=64,
      )
    self.assertIn("Signed zero mismatch", str(ctx_mpf_udf.exception))

  @parameterized.parameters(True, False)
  def test_ulp_diff_jax_vs_mpmath_cross_check(self, ftz: bool):
    rng = np.random.RandomState(42)
    dt = np.float32
    finfo = np.finfo(dt)
    tiny = float(finfo.tiny)
    min_sub = float(np.nextafter(dt(0.0), dt(1.0)))
    max_sub = float(np.nextafter(dt(tiny), dt(0.0)))
    emax = finfo.maxexp - 1
    p = finfo.nmant + 1
    overflow_thresh = float(
        np.ldexp(1.0, emax + 1) - np.ldexp(0.5, emax - (p - 1))
    )

    special_vals = [
        0.0,
        -0.0,
        min_sub,
        -min_sub,
        max_sub,
        -max_sub,
        tiny,
        -tiny,
        1.0,
        -1.0,
        float(finfo.max),
        -float(finfo.max),
        overflow_thresh,
        -overflow_thresh,
        overflow_thresh * (1.0 - 1e-7),
        overflow_thresh * (1.0 + 1e-7),
        float("inf"),
        float("-inf"),
        float("nan"),
    ]

    computed_list = []
    reference_list = []

    # All pairs of special values
    for c in special_vals:
      for r in special_vals:
        computed_list.append(c)
        reference_list.append(r)

    # Random full-range inputs and perturbations
    n_rand = 500
    rand_c = jtu.rand_fullrange(rng)((n_rand,), dt)
    for c in rand_c:
      c_val = float(c)
      computed_list.extend([c_val, c_val, c_val, c_val])
      reference_list.append(c_val)
      reference_list.append(float(np.nextafter(c, dt(np.inf))))
      reference_list.append(-c_val)
      reference_list.append(float(jtu.rand_fullrange(rng)((), dt)))

    c_arr = np.array(computed_list, dtype=np.float64)
    r_arr = np.array(reference_list, dtype=np.float64)

    cpu_dev = jax.devices("cpu")[0]
    with jax.enable_x64(True), jax.default_device(cpu_dev):
      ulp_jax = np.asarray(
          util._ulp_diff_jax(
              jnp.asarray(c_arr), jnp.asarray(r_arr), dt, ftz=ftz
          )
      )

    ulp_mp = util._ulp_diff_mpmath(c_arr, r_arr, dt, ftz=ftz)

    np.testing.assert_allclose(ulp_jax, ulp_mp, rtol=1e-12, atol=1e-12)

  def test_format_worst_cases_overflow(self):
    # Verify overflowing reference values formatted via Reference.format_ref
    # render cleanly in the worst-cases table for both float64 and mpmath refs.
    x_f32 = np.array([np.float32("3.4e38")], dtype=np.float32)
    f64_ref_strs = util.float64_reference(
        lambda x: np.full_like(x, 1e40)
    ).format_ref(x_f32)
    out_f32 = util._format_worst_cases(
        [(0.0, (x_f32[0],), np.float32("inf"), f64_ref_strs[0])],
        np.dtype("u4"),
        jnp.float32,
    )
    self.assertIn("inf (0x7f800000)", out_f32)
    self.assertIn("Expected y*", out_f32)
    self.assertIn("1e+40", out_f32)

    x_f64 = np.array([np.float64("1e308")], dtype=np.float64)
    mp_ref_strs = util.mpmath_reference(
        lambda x: mpmath.mpf("1e400")
    ).format_ref(x_f64)
    out_f64 = util._format_worst_cases(
        [(0.0, (x_f64[0],), np.float64("inf"), mp_ref_strs[0])],
        np.dtype("u8"),
        jnp.float64,
    )
    self.assertIn("inf (0x7ff0000000000000)", out_f64)
    self.assertIn("1.0e+400", out_f64)

  def test_class_sharded_test_loader(self):
    loader = util.ClassShardedTestLoader()

    # Shard 0 perspective
    iter_0 = itertools.cycle(range(2))
    self.assertEqual(
        loader.shardTestCaseNames(iter_0, ["test_a1", "test_a2"], 0),
        ["test_a1", "test_a2"],
    )
    self.assertEqual(
        loader.shardTestCaseNames(iter_0, ["test_b1"], 0),
        [],
    )
    self.assertEqual(
        loader.shardTestCaseNames(iter_0, [], 0),
        [],
    )
    self.assertEqual(
        loader.shardTestCaseNames(iter_0, ["test_c1"], 0),
        ["test_c1"],
    )

    # Shard 1 perspective
    iter_1 = itertools.cycle(range(2))
    self.assertEqual(
        loader.shardTestCaseNames(iter_1, ["test_a1", "test_a2"], 1),
        [],
    )
    self.assertEqual(
        loader.shardTestCaseNames(iter_1, ["test_b1"], 1),
        ["test_b1"],
    )
    self.assertEqual(
        loader.shardTestCaseNames(iter_1, [], 1),
        [],
    )
    self.assertEqual(
        loader.shardTestCaseNames(iter_1, ["test_c1"], 1),
        [],
    )

  def test_eval_mpmath_multi_arg(self):
    # Test multi-argument eval_mpmath evaluation, subnormal flushing, and
    # preservation of IEEE-754 signbit for -0.0 and signed NaN.
    self.assertEqual(
        util.eval_mpmath(lambda x, y: x + y, 1.0, 2.0), mpmath.mpf(3.0)
    )
    self.assertEqual(
        util.eval_mpmath(lambda a, b, c: a * b + c, 2.0, 3.0, 4.0),
        mpmath.mpf(10.0),
    )
    self.assertTrue(
        mpmath.isnan(util.eval_mpmath(lambda x, y: x + y, float("nan"), 1.0))
    )
    self.assertTrue(
        util.eval_mpmath(lambda x: bool(np.signbit(float(x))), -0.0)
    )
    pos_nan = np.uint64(0x7FF8000000000000).view(np.float64)
    neg_nan = np.uint64(0xFFF8000000000000).view(np.float64)
    self.assertFalse(
        util.eval_mpmath(lambda x: bool(np.signbit(float(x))), pos_nan)
    )
    self.assertTrue(
        util.eval_mpmath(lambda x: bool(np.signbit(float(x))), neg_nan)
    )
    bf16_sub = np.uint16(0x0001).view(jnp.bfloat16)
    self.assertEqual(
        util.eval_mpmath(lambda x: x, bf16_sub, dtype=jnp.bfloat16, input_ftz=True),
        mpmath.mpf(0.0),
    )
    self.assertNotEqual(
        util.eval_mpmath(lambda x: x, bf16_sub, dtype=jnp.bfloat16, input_ftz=False),
        mpmath.mpf(0.0),
    )

  def test_check_nary_precision_binary(self):
    # Verify check_nary_precision correctly evaluates an exact binary op.
    util.check_nary_precision(
        self,
        jnp.add,
        util.mpmath_reference(lambda x, y: x + y, np.add),
        jnp.float32,
        nargs=2,
        bounds=0.5,
        max_samples=1000,
    )

  def test_make_exhaustive_chunk_nary(self):
    # Unary (nargs=1): bit patterns [0, 1, 2, 3]
    (x1,) = util._make_exhaustive_chunk(0, 4, 1, jnp.float16)
    np.testing.assert_array_equal(
        x1.view(np.uint16), np.array([0, 1, 2, 3], dtype=np.uint16)
    )

    # Binary (nargs=2) on float16 across the 65536 rollover boundary:
    # flat indices [65534, 65535, 65536, 65537] map to:
    #   arg0 = [65534, 65535, 0, 1], arg1 = [0, 0, 1, 1]
    a0, a1 = util._make_exhaustive_chunk(65534, 4, 2, jnp.float16)
    np.testing.assert_array_equal(
        a0.view(np.uint16), np.array([65534, 65535, 0, 1], dtype=np.uint16)
    )
    np.testing.assert_array_equal(
        a1.view(np.uint16), np.array([0, 0, 1, 1], dtype=np.uint16)
    )

    # Aligned binary (nargs=2) fast-path on float16:
    c0, c1 = util._make_exhaustive_chunk(65536, 2 * 65536, 2, jnp.float16)
    self.assertEqual(c0.shape, (2 * 65536,))
    self.assertEqual(c1.shape, (2 * 65536,))
    np.testing.assert_array_equal(
        c0.view(np.uint16)[:4], np.array([0, 1, 2, 3], dtype=np.uint16)
    )
    np.testing.assert_array_equal(
        c1.view(np.uint16)[[0, 65535, 65536, 131071]],
        np.array([1, 1, 2, 2], dtype=np.uint16),
    )

    # Ternary (nargs=3) on bfloat16 at flat index (1) + (2 << 16) + (3 << 32):
    flat_idx = 1 + (2 << 16) + (3 << 32)
    b0, b1, b2 = util._make_exhaustive_chunk(flat_idx, 1, 3, jnp.bfloat16)
    self.assertEqual(int(b0.view(np.uint16)[0]), 1)
    self.assertEqual(int(b1.view(np.uint16)[0]), 2)
    self.assertEqual(int(b2.view(np.uint16)[0]), 3)

  def test_check_nary_precision_signed_zero_mismatch(self):
    # Verify that a signed-zero mismatch in a binary function is detected.
    @jax.jit
    def bad_binary_neg_zero(x, y):
      return jnp.zeros_like(x)

    with self.assertRaises(AssertionError) as ctx:
      util.check_nary_precision(
          self,
          bad_binary_neg_zero,
          util.float64_reference(lambda x, y: np.full_like(x, -0.0)),
          jnp.float16,
          nargs=2,
          max_samples=1000,
      )
    self.assertIn("Signed zero mismatch", str(ctx.exception))
    self.assertIn("inputs =", str(ctx.exception))

  def test_format_worst_cases_nary(self):
    top_k = [(1.5, (1.0, 2.0), 3.0, 3.0)]
    out = util._format_worst_cases(top_k, np.dtype("u4"), jnp.float32)
    self.assertIn("Inputs", out)
    self.assertIn("(1, 2)", out)

  def test_resolve_ignore_inputs_callable(self):
    pred = lambda x, y: x == y
    rule = [("cpu", {jnp.float32: pred})]
    resolved = util.resolve_ignore_inputs(rule, "cpu", jnp.float32)
    self.assertIs(resolved, pred)
    self.assertIsNone(util.resolve_ignore_inputs(None, "cpu", jnp.float32))

  def test_resolve_ignore_inputs_sequence(self):
    rule = [("cpu", {jnp.float32: [0x1234]})]
    pred = util.resolve_ignore_inputs(rule, "cpu", jnp.float32)
    self.assertTrue(callable(pred))
    self.assertTrue(pred(np.array([np.uint32(0x1234).view(np.float32)])))
    self.assertFalse(pred(np.array([np.uint32(0x5678).view(np.float32)])))

  def test_resolve_ignore_inputs_non_callable_error(self):
    rule = [("cpu", {jnp.float32: 1234})]
    with self.assertRaises(TypeError):
      util.resolve_ignore_inputs(rule, "cpu", jnp.float32)

  def test_check_nary_precision_with_ignore_inputs(self):
    # Test that an intentionally inaccurate input region is ignored via callable mask.
    @jax.jit
    def faulty_add(x, y):
      return jnp.where(x > 1.0, x + y + 10.0, x + y)

    add_err = util.mpmath_reference(lambda x, y: x + y, np.add)
    # Without ignore_inputs, it fails.
    with self.assertRaises(AssertionError):
      util.check_nary_precision(
          self,
          faulty_add,
          add_err,
          jnp.float32,
          nargs=2,
          bounds=0.5,
          max_samples=1000,
      )

    # With ignore_inputs callable predicate, it passes.
    util.check_nary_precision(
        self,
        faulty_add,
        add_err,
        jnp.float32,
        nargs=2,
        bounds=0.5,
        ignore_inputs=[
            (["cpu", "gpu", "tpu"], {jnp.float32: lambda x, y: x > 1.0})
        ],
        max_samples=1000,
    )

  def test_check_nary_precision_ignore_inputs_too_many_error(self):
    # An ignore_inputs predicate that discards over 50% of samples raises an
    # error.
    with self.assertRaisesRegex(
        ValueError, "ignore_predicate ignores too many inputs"
    ):
      util.check_nary_precision(
          self,
          jnp.add,
          util.mpmath_reference(lambda x, y: x + y, np.add),
          jnp.float32,
          nargs=2,
          bounds=0.5,
          ignore_inputs=[
              (["cpu", "gpu", "tpu"], {jnp.float32: lambda x, y: x > -1.0})
          ],
          max_samples=1000,
      )

  def test_ulp_diff_mismatch_signs(self):
    cases = [
        # (computed, ref_f32, ref_mpf, expected)
        (-1.0, np.nan, np.nan, np.nan),
        (np.nan, -1.0, -1.0, np.nan),
        (np.nan, np.nan, np.nan, 0.0),
        (1.0, np.inf, np.inf, -np.inf),
        (1.0, -np.inf, -np.inf, np.inf),
        (np.inf, 1.0, 1.0, np.inf),
        (-np.inf, 1.0, 1.0, -np.inf),
        (-np.inf, np.inf, np.inf, -np.inf),
        (np.inf, -np.inf, -np.inf, np.inf),
        (-1.0, 2.0**128, mpmath.mpf(2) ** 1024, -np.inf),
        (np.inf, -(2.0**128), -(mpmath.mpf(2) ** 1024), np.inf),
    ]
    c = np.array([row[0] for row in cases], dtype=np.float64)
    r_f32 = np.array([row[1] for row in cases], dtype=np.float64)
    r_mpf = np.array([row[2] for row in cases], dtype=object)
    expected = np.array([row[3] for row in cases], dtype=np.float64)
    jax_err = util.ulp_diff(c.astype(np.float32), r_f32, np.float32, ftz=False)
    mp_err = util.ulp_diff(c, r_mpf, np.float64, ftz=False)
    np.testing.assert_array_equal(jax_err, expected)
    np.testing.assert_array_equal(mp_err, expected)

  @parameterized.parameters(jnp.float32, jnp.float64)
  def test_mpmath_and_float64_reference_helpers(self, dt):
    # Verify mpmath_reference (with and without fast_fn) and float64_reference.
    util.check_unary_precision(
        self,
        jnp.negative,
        util.mpmath_reference(lambda x: -x, np.negative),
        dt,
        bounds=0.5,
        max_samples=100,
    )
    util.check_unary_precision(
        self,
        jnp.negative,
        util.mpmath_reference(lambda x: -float(x) if x == 0 else -x),
        dt,
        bounds=0.5,
        max_samples=100,
    )
    util.check_unary_precision(
        self,
        jnp.negative,
        util.float64_reference(np.negative),
        dt,
        bounds=0.5,
        max_samples=100,
    )
    util.check_nary_precision(
        self,
        jnp.add,
        util.mpmath_reference(
            lambda x, y: float(x) + float(y) if x == 0 and y == 0 else x + y
        ),
        dt,
        nargs=2,
        bounds=0.5,
        max_samples=100,
    )
    util.check_nary_precision(
        self,
        jnp.add,
        util.float64_reference(np.add),
        dt,
        nargs=2,
        bounds=0.5,
        max_samples=100,
    )

  def test_ulp_error_nan_mismatch(self):
    # Returning NaN in ulp_error signals a NaN mismatch and fails precision
    # unless masked by ignore_inputs.
    class _NanAtZeroRef:

      def ulp_error(self, comp, x, *, ftz=False):
        del ftz
        err = np.where(x == 0, np.nan, 0.0)
        return err, np.zeros(comp.shape, dtype=bool)

      def format_ref(self, x):
        return ["nan_ref" for _ in np.asarray(x).ravel()]

    nan_ref = _NanAtZeroRef()
    with self.assertRaises(AssertionError) as ctx:
      util.check_unary_precision(
          self, jax.jit(lambda x: x), nan_ref, jnp.float16
      )
    self.assertIn("nan_ref", str(ctx.exception))
    self.assertIn("nan", str(ctx.exception))

    # A NaN mismatch must still fail even when bounds=np.inf and earlier inputs
    # have infinite ULP errors.
    class _InfThenNanRef:

      def ulp_error(self, comp, x, *, ftz=False):
        del ftz
        err = np.full(comp.shape, np.inf, dtype=np.float64)
        err[x == 1.0] = np.nan
        return err, np.zeros(comp.shape, dtype=bool)

      def format_ref(self, x):
        return ["nan_ref" for _ in np.asarray(x).ravel()]

    with self.assertRaises(AssertionError) as ctx_inf:
      util.check_unary_precision(
          self,
          jax.jit(lambda x: x),
          _InfThenNanRef(),
          jnp.float16,
          bounds=np.inf,
      )
    self.assertIn("nan_ref", str(ctx_inf.exception))
    self.assertIn("nan", str(ctx_inf.exception))

    util.check_unary_precision(
        self,
        jax.jit(lambda x: x),
        nan_ref,
        jnp.float16,
        ignore_inputs=[(["cpu", "gpu", "tpu"], {jnp.float16: lambda x: x == 0})],
    )

  def test_nan_histogram_bin_and_top_k_ranking(self):
    # Small kernel: NaN must be counted in the "NaN" bin and ranked strictly
    # ahead of +/-inf and finite errors even when preceded by >= k inf entries.
    x_small = np.arange(10, dtype=np.float32)
    signed_small = np.array(
        [np.inf, -np.inf, np.inf, -np.inf, np.inf, 1.0, 0.0, np.nan, 0.0, np.nan],
        dtype=np.float64,
    )
    counts_small, top_k_small = util.ulp_stats_from_signed_ulps(
        (x_small,), x_small, signed_small, k=4
    )
    self.assertEqual(
        counts_small,
        {
            "<=-100000 ULP": 2,
            "0 ULP": 2,
            "(+0.5, +1] ULP": 1,
            ">=+100000 ULP": 3,
            "NaN": 2,
        },
    )
    self.assertTrue(np.isnan(top_k_small[0][0]))
    self.assertTrue(np.isnan(top_k_small[1][0]))
    self.assertEqual({top_k_small[0][1][0], top_k_small[1][1][0]}, {7.0, 9.0})
    self.assertEqual(top_k_small[2][0], np.inf)
    self.assertEqual(top_k_small[3][0], np.inf)

    # Pruned kernel: NaN in a late block must still beat > k earlier inf blocks.
    n = 16384 * 20
    x_large = np.arange(n, dtype=np.float32)
    signed_large = np.zeros(n, dtype=np.float64)
    for blk in range(10):
      signed_large[blk * 20] = np.inf
    nan_idx = n - 1
    signed_large[nan_idx] = np.nan
    counts_large, top_k_large = util.ulp_stats_from_signed_ulps(
        (x_large,), x_large, signed_large, k=5
    )
    self.assertEqual(counts_large["NaN"], 1)
    self.assertEqual(counts_large[">=+100000 ULP"], 10)
    self.assertTrue(np.isnan(top_k_large[0][0]))
    self.assertEqual(top_k_large[0][1][0], float(nan_idx))
    self.assertEqual(top_k_large[1][0], np.inf)

    # Rendering a histogram with "0 ULP" and "NaN" must omit the 17 empty
    # positive ULP bins between them.
    hist_lines = util.render_histogram_from_counts(
        {"0 ULP": 10, "NaN": 2}, 12
    ).splitlines()
    self.assertLen(hist_lines, 2)
    self.assertIn("0 ULP:", hist_lines[0])
    self.assertIn("NaN:", hist_lines[1])

    nan_only_lines = util.render_histogram_from_counts({"NaN": 3}, 3).splitlines()
    self.assertLen(nan_only_lines, 1)
    self.assertIn("NaN:", nan_only_lines[0])

  def test_check_precision_at_points_reports_nan_mismatch(self):
    # When both finite errors and a NaN mismatch are present, the failure
    # message must report the NaN-mismatched input rather than a finite error.
    xs = jnp.array([1.0, 2.0, 3.0], dtype=jnp.float32)

    def jax_fn(x):
      return jnp.where(x == 2.0, jnp.nan, x)

    with self.assertRaises(AssertionError) as ctx:
      util.check_precision_at_points(
          self, jax_fn, lambda x: x, xs, max_ulp=0.5
      )
    self.assertIn("at input 2.0", str(ctx.exception))
    self.assertIn("ULP error nan", str(ctx.exception))

  def test_register_benchmark_nary(self):
    util.register_benchmark(jnp.add, nargs=2, name="test_add_nary")

  @parameterized.parameters(bf16, f16, f32, f64)
  def test_with_ulp_neighbors(self, dtype):
    dt = np.dtype(dtype).type
    uint_dtype = np.dtype(f"u{np.dtype(dtype).itemsize}")
    finfo = np.finfo(dtype)
    min_sub = np.nextafter(dt(0.0), dt(1.0))
    max_float = dt(finfo.max)

    # Expanding around +0.0 and -0.0 with radius 2 must retain both signed
    # zeros and step into positive and negative subnormals.
    zeros_nb = util._with_ulp_neighbors([0.0, -0.0], dtype, radius=2)
    zeros_bits = set(zeros_nb.view(uint_dtype).tolist())
    self.assertIn(int(dt(0.0).view(uint_dtype)), zeros_bits)
    self.assertIn(int(dt(-0.0).view(uint_dtype)), zeros_bits)
    self.assertIn(int(min_sub.view(uint_dtype)), zeros_bits)
    self.assertIn(int((-min_sub).view(uint_dtype)), zeros_bits)

    # Expanding around max_float and inf must step across the max_float / inf
    # boundary without wrapping into NaN or negative values.
    edge_nb = util._with_ulp_neighbors(
        [max_float, float("inf"), float("-inf"), float("nan")], dtype, radius=2
    )
    self.assertTrue(np.any(np.isnan(edge_nb)))
    finite_or_inf = edge_nb[~np.isnan(edge_nb)]
    self.assertIn(float(max_float), finite_or_inf.astype(np.float64))
    self.assertIn(
        float(np.nextafter(max_float, dt(0.0))),
        finite_or_inf.astype(np.float64),
    )
    self.assertTrue(np.any(np.isposinf(finite_or_inf)))
    self.assertTrue(np.any(np.isneginf(finite_or_inf)))

    # Bit patterns (excluding NaN) must be unique.
    non_nan_bits = finite_or_inf.view(uint_dtype).tolist()
    self.assertLen(non_nan_bits, len(set(non_nan_bits)))

    # Expanding around +inf alone must step down into max_float without wrapping
    # into negative finite values.
    pos_inf_nb = util._with_ulp_neighbors([float("inf")], dtype, radius=2)
    finite_from_pos_inf = pos_inf_nb[np.isfinite(pos_inf_nb)]
    self.assertTrue(np.all(finite_from_pos_inf >= 0.0))
    self.assertIn(float(max_float), finite_from_pos_inf.astype(np.float64))

    # Under a small max_points budget, the highest-priority center must retain
    # its immediate +-1 ULP neighbors even when many centers follow.
    lead = dt(3.25)
    small_nb = util._with_ulp_neighbors(
        [float(lead)] + [float(i) for i in range(10, 100)],
        dtype,
        max_points=12,
        radius=2,
    )
    small_bits = set(small_nb.view(uint_dtype).tolist())
    self.assertIn(int(lead.view(uint_dtype)), small_bits)
    self.assertIn(
        int(np.nextafter(lead, dt(np.inf)).view(uint_dtype)), small_bits
    )
    self.assertIn(
        int(np.nextafter(lead, dt(-np.inf)).view(uint_dtype)), small_bits
    )

  def test_interesting_points_needle_detection_unary(self):
    # A defect at a single float64 ULP neighbor of pi (common interesting point)
    # and at a custom interesting point is caught even with a small sample budget.
    pi_next = np.nextafter(np.float64(np.pi), np.float64(np.inf))

    @jax.jit
    def buggy_at_pi_neighbor(x):
      return jnp.where(x == pi_next, x + 1e-12, x)

    identity_err = util.mpmath_reference(lambda x: x, lambda x: x)
    with self.assertRaises(AssertionError):
      util.check_unary_precision(
          self,
          buggy_at_pi_neighbor,
          identity_err,
          jnp.float64,
          bounds=0.5,
          max_samples=4096,
      )

    custom_pt = 12.3456789
    custom_next = np.nextafter(np.float64(custom_pt), np.float64(-np.inf))

    @jax.jit
    def buggy_at_custom_point(x):
      return jnp.where(x == custom_next, x + 1e-12, x)

    with self.assertRaises(AssertionError):
      util.check_unary_precision(
          self,
          buggy_at_custom_point,
          identity_err,
          jnp.float64,
          bounds=0.5,
          max_samples=4096,
          interesting_points=[custom_pt],
      )

  def test_interesting_points_needle_detection_binary(self):
    # A defect at a binary pair adjacent to a custom 2-tuple is
    # caught during non-exhaustive binary testing.
    x_bad = np.nextafter(np.float32(7.25), np.float32(np.inf))
    y_bad = np.nextafter(np.float32(-3.5), np.float32(-np.inf))

    @jax.jit
    def buggy_binary(x, y):
      return jnp.where((x == x_bad) & (y == y_bad), x + y + 1.0, x + y)

    with self.assertRaises(AssertionError):
      util.check_nary_precision(
          self,
          buggy_binary,
          util.mpmath_reference(lambda x, y: x + y, np.add),
          jnp.float32,
          nargs=2,
          bounds=0.5,
          max_samples=4096,
          interesting_points=[(7.25, -3.5)],
      )

  def test_f16_default_non_ftz(self):
    # float16 defaults to non-FTZ mode across all platforms, and GPU defaults to
    # non-FTZ mode across all floating-point dtypes.
    self.assertFalse(util.default_ftz(jnp.float16))
    self.assertFalse(util.default_ftz(np.float16))
    dut = jtu.device_under_test()
    expected_non_f16 = dut != "gpu" and (
        dut != "cpu" or jax.config.jax_cpu_flush_subnormals
    )
    self.assertEqual(util.default_ftz(jnp.bfloat16), expected_non_f16)
    self.assertEqual(util.default_ftz(jnp.float32), expected_non_f16)
    self.assertEqual(util.default_ftz(jnp.float64), expected_non_f16)

    # _resolve_override falls back to default_ftz for float16 when omitted.
    self.assertFalse(
        util._resolve_override(
            None, "tpu", jnp.float16, util.default_ftz(jnp.float16)
        )
    )
    self.assertFalse(
        util._resolve_override(
            [("gpu", {jnp.bfloat16: False})],
            "gpu",
            jnp.float16,
            util.default_ftz(jnp.float16),
        )
    )
    # Explicit scalar override is respected.
    self.assertTrue(
        util._resolve_override(
            True, "tpu", jnp.float16, util.default_ftz(jnp.float16)
        )
    )

  def test_domain_bounds(self):
    # Full interval unioned with infs_and_nans equals all bit patterns.
    for dt in (jnp.bfloat16, jnp.float16, jnp.float32, jnp.float64):
      full = util.Domain.interval(
          dt, -np.inf, np.inf
      ) | util.Domain.infs_and_nans(dt)
      self.assertEqual(full, util.Domain.all(dt))
    self.assertEqual(util.Domain.nans(jnp.bfloat16).size, 2 * 127)

    # Pure finite interval: zero non-finite values, covers -0.0 and +0.0.
    seen_finite = []
    util.check_unary_precision(
        self,
        lambda x: (seen_finite.append(np.asarray(x).copy()), jnp.negative(x))[1],
        util.float64_reference(lambda x: -x),
        dtype=jnp.bfloat16,
        bounds=0.5,
        domain=util.Domain.interval(jnp.bfloat16, -1.0, 1.0),
    )
    arr = np.concatenate(seen_finite)
    self.assertEqual(len(arr), 2 * (0x3F80 + 1))
    self.assertTrue(np.all((arr >= -1.0) & (arr <= 1.0)))
    self.assertTrue(np.any((arr == 0) & np.signbit(arr.astype(float))))
    self.assertTrue(np.any((arr == 0) & ~np.signbit(arr.astype(float))))

    # Union with infs_and_nans via callable (exhaustive bf16, sampled f32/f64).
    dom = lambda dt: (
        util.Domain.interval(dt, -1.0, 1.0) | util.Domain.infs_and_nans(dt)
    )
    cases = (
        (jnp.bfloat16, {}),
        (jnp.float32, {"max_samples": 2048}),
        (jnp.float64, {"max_samples": 2048}),
    )
    for dt, kwargs in cases:
      seen = []
      util.check_unary_precision(
          self,
          lambda x, s=seen: (s.append(np.asarray(x).copy()), jnp.negative(x))[1],
          util.float64_reference(lambda x: -x),
          dtype=dt,
          bounds=0.5,
          domain=dom,
          **kwargs,
      )
      vals = np.concatenate(seen)
      fin = vals[np.isfinite(vals)]
      self.assertTrue(np.all((fin >= -1.0) & (fin <= 1.0)))
      self.assertTrue(np.any(vals == -np.inf))
      self.assertTrue(np.any(vals == np.inf))
      self.assertTrue(np.any(np.isnan(vals)))
      if dt == jnp.bfloat16:
        self.assertEqual(int(np.isnan(vals).sum()), 2 * 127)

    # Binary domains (exhaustive).
    seen_xy = []
    util.check_nary_precision(
        self,
        lambda x, y: (
            seen_xy.append((np.asarray(x).copy(), np.asarray(y).copy())),
            jnp.add(x, y),
        )[1],
        util.float64_reference(lambda x, y: x + y),
        dtype=jnp.bfloat16,
        nargs=2,
        bounds=0.5,
        domains=[
            lambda dt: util.Domain.interval(dt, 0.0, 0.0),
            lambda dt: (
                util.Domain.interval(dt, -1.0, -1.0) | util.Domain.infs(dt)
            ),
        ],
    )
    xs = np.concatenate([x for x, _ in seen_xy])
    ys = np.concatenate([y for _, y in seen_xy])
    self.assertEqual(len(xs), 2 * (1 + 2))
    self.assertTrue(np.all(xs == 0.0))
    self.assertTrue(np.all((ys == -1.0) | np.isinf(ys)))

    with self.assertRaises(ValueError):
      util.Domain.interval(jnp.float32, 2.0, 1.0)
    with self.assertRaises(ValueError):
      util.check_nary_precision(
          self,
          jnp.add,
          util.float64_reference(np.add),
          dtype=jnp.bfloat16,
          nargs=2,
          domains=[dom],
      )

    # Negative float64 bit patterns (>= 1 << 63) and 2^64-sized Domain.at.
    d_neg_f64 = util.Domain.interval(jnp.float64, -1.0, -1.0)
    np.testing.assert_array_equal(
        d_neg_f64.at(np.array([0])), np.array([-1.0])
    )
    np.testing.assert_array_equal(
        util.Domain.all(jnp.float64).at(np.array([0])), np.array([0.0])
    )

    # Finite bounds exceeding fmax clamp rather than overflowing to ±inf.
    d_f16 = util.Domain.interval(jnp.float16, -1e5, 1e5)
    self.assertEqual(
        d_f16, util.Domain.interval(jnp.float16, -65504.0, 65504.0)
    )
    self.assertEqual(
        util.Domain.interval(jnp.float16, 1e5, np.inf),
        util.Domain.points(jnp.float16, np.inf),
    )
    with self.assertRaises(ValueError):
      util.Domain.interval(jnp.float16, 1e5, 2e5)
    with self.assertRaises(ValueError):
      util.Domain.interval(jnp.float16, -2e5, -1e5)

    # Inexact bounds round inward to [lo, hi].
    d_inexact = util.Domain.interval(jnp.bfloat16, -0.9999, 0.9999)
    v_in = d_inexact.at(np.arange(d_inexact.size)).astype(float)
    self.assertTrue(np.all((v_in >= -0.9999) & (v_in <= 0.9999)))
    d_neg = util.Domain.interval(jnp.bfloat16, -1.0, -1e-45)
    v_neg = d_neg.at(np.arange(d_neg.size)).astype(float)
    self.assertTrue(np.all((v_neg >= -1.0) & (v_neg <= -1e-45)))
    with self.assertRaises(ValueError):
      util.Domain.interval(jnp.bfloat16, 0.3, 0.3001)


if __name__ == "__main__":
  absltest.main(testLoader=util.ClassShardedTestLoader())
