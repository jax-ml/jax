# Copyright 2025 The JAX Authors.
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
import dataclasses
import functools
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import lax
from jax._src import config
from jax._src import core as jax_core
from jax._src import hijax
from jax._src import test_util as jtu
from jax._src.lax import lax as lax_internal
from jax._src.pallas.fuser import fusible_dtype
from jax._src.pallas.fuser.fusible import disable_nested_fuse
import jax.numpy as jnp
from jax.pallas import fuser
import numpy as np

jax.config.parse_flags_with_absl()


class FusionTest(jtu.JaxTestCase):

  def test_basic_fusion(self):

    @jax.jit
    @fuser.fuse
    @fuser.fusible
    def f(x_fn, y_fn):
      x = x_fn()
      if y_fn is None:
        y_fn = lambda x: x
      return y_fn(x)

    x = jax.random.normal(jax.random.key(0), (128, 128), dtype=jnp.float32)
    np.testing.assert_array_equal(f(x), x)

  def test_multiple_fusibles_error(self):
    def f(x_fn, y_fn):
      x = x_fn()
      return x if y_fn is None else y_fn(x)

    f1 = fuser.fusible(f)
    f2 = fuser.fusible(f)

    @fuser.fuse
    def g(x):
      y = f1(x)
      return f2(y)

    x = jnp.ones((4, 4), dtype=jnp.float32)
    with self.assertRaisesRegex(
        ValueError,
        "Only a single fusible is allowed in a fused function, but found 2"
        r" at:\n  .*_test\.py:\d+.*\n  .*_test\.py:\d+",
    ):
      g(x)

  def test_nested_fuse(self):
    @fuser.fusible
    def f(x_fn, y_fn):
      x = x_fn()
      if y_fn is None:
        y_fn = lambda x: x
      return y_fn(x)

    @fuser.fuse
    def inner(x):
      return f(x) + 1.0

    @jax.jit
    @fuser.fuse
    def outer(x):
      return inner(x) * 2.0

    x = jnp.ones((4, 4), dtype=jnp.float32)
    np.testing.assert_allclose(outer(x), (x + 1.0) * 2.0)
    np.testing.assert_allclose(inner(x), x + 1.0)

    @jax.jit
    @fuser.fuse
    @fuser.fuse
    def double_fused(x):
      return f(x) + 3.0

    np.testing.assert_allclose(double_fused(x), x + 3.0)

    # Pass fuse wrapper as an argument
    @functools.partial(fuser.fuse, static_argnums=0)
    def outer_with_fn_arg(fn, x):
      return fn(x) * 2.0

    np.testing.assert_allclose(
        jax.jit(outer_with_fn_arg, static_argnums=0)(inner, x), (x + 1.0) * 2.0
    )

  def test_nested_fuse_cache(self):
    @fuser.fusible
    def f(x_fn, y_fn):
      x = x_fn()
      if y_fn is None:
        y_fn = lambda x: x
      return y_fn(x)

    @fuser.fuse
    def inner(x):
      return f(x) + 1.0

    @fusible_dtype.physicalize
    def cached_inner(x):
      return inner(x)

    @jax.jit
    @fuser.fuse
    def outer_cached(x):
      return cached_inner(x) * 2.0

    x = jnp.ones((4, 4), dtype=jnp.float32)
    np.testing.assert_allclose(cached_inner(x), x + 1.0)
    np.testing.assert_allclose(outer_cached(x), (x + 1.0) * 2.0)

  def test_fuse_traces_jit_inside_fusible_once(self):
    num_traces = 0

    @jax.jit
    def scale(x):
      nonlocal num_traces
      num_traces += 1
      return x * 3.0

    @fuser.fusible
    def f(x_fn, y_fn):
      x = scale(x_fn())
      if y_fn is None:
        return x
      return y_fn(x)

    @fuser.fuse
    def g(x):
      return f(x) + 1.0

    x = jax.ShapeDtypeStruct((8, 128), jnp.float32)
    jaxpr = jax.make_jaxpr(g)(x)
    # `fuse` traces the kernel wrapper twice: once to find the fusible and once
    # to build the fused kernel. Both must share the jit trace cache.
    self.assertEqual(num_traces, 1)
    self.assertEqual([eqn.primitive.name for eqn in jaxpr.eqns], ['jit', 'add'])
    np.testing.assert_allclose(
        g(jnp.ones((8, 128), jnp.float32)), jnp.full((8, 128), 4.0)
    )

  def test_nested_fuse_disabled_only_while_finding_fusible(self):
    seen = []

    @fuser.fusible
    def f(x_fn, y_fn):
      seen.append(('f', disable_nested_fuse.value))
      x = x_fn()
      if y_fn is None:
        return x
      return y_fn(x)

    def body(x):
      seen.append(('body', disable_nested_fuse.value))
      return f(x) * 2.0

    x = jnp.ones((4, 4), dtype=jnp.float32)
    np.testing.assert_allclose(fuser.fuse(body)(x), x * 2.0)
    # The body is traced with nested fusion disabled, while both traces of the
    # kernel wrapper run with it enabled.
    self.assertEqual(seen, [('body', True), ('f', False), ('f', False)])

  def test_separate_output_fusions_trivial(self):

    @fuser.fusible(output_fusion_prefix=(True, True))
    def f(x_fn, y_fn, z_fns):
      x = x_fn()
      y = y_fn()
      z_fn1, z_fn2 = z_fns
      if z_fn1 is None:
        z_fn1 = lambda x: x
      if z_fn2 is None:
        z_fn2 = lambda x: x
      return z_fn1(x), z_fn2(y)

    @jax.jit
    @fuser.fuse
    def g(x, y):
      x, y = f(x, y)
      return x, y * 2

    x = jax.random.normal(jax.random.key(0), (128, 128), dtype=jnp.float32)
    y = jax.random.normal(jax.random.key(1), (1, 128), dtype=jnp.float32)
    x_out, y_out = g(x, y)
    np.testing.assert_array_equal(x_out, x)
    np.testing.assert_array_equal(y_out, y * 2)

  def test_output_fusions_are_actually_trivial(self):

    @fuser.fusible(output_fusion_prefix=(True, True))
    def f(x_fn, y_fn, z_fns):
      x = x_fn()
      y = y_fn()
      z_fn1, z_fn2 = z_fns
      self.assertIsNone(z_fn1)
      self.assertIsNone(z_fn2)
      if z_fn1 is None:
        z_fn1 = lambda x: x
      if z_fn2 is None:
        z_fn2 = lambda x: x
      return z_fn1(x), z_fn2(y)

    @jax.jit
    @fuser.fuse
    def g(x, y):
      x, y = f(x, y)
      return x, y

    x = jax.random.normal(jax.random.key(0), (128, 128), dtype=jnp.float32)
    y = jax.random.normal(jax.random.key(1), (1, 128), dtype=jnp.float32)
    x_out, y_out = g(x, y)
    np.testing.assert_array_equal(x_out, x)
    np.testing.assert_array_equal(y_out, y)

  def test_custom_fusion(self):
    const = jnp.array(1.0, dtype=jnp.float32)
    const2 = jnp.array(2.0, dtype=jnp.float32)
    const3 = jnp.array(3.0, dtype=jnp.float32)

    @fuser.custom_fusion
    def c(x, y):
      return x + y + const

    c.def_pull_block_spec(lambda bss: (bss[0], bss[0]))
    c.def_push_block_spec(lambda bss: (bss[0],))
    c.def_eval_rule(lambda _, x, y: (c(x, y),))
    c.def_pallas_impl(lambda x, y: x + y + const2 + const3)

    @fuser.fusible(output_fusion_prefix=(True, True))
    def f(x_fn, y_fn, z_fns):
      x = x_fn()
      y = y_fn()
      z_fn1, z_fn2 = z_fns
      if z_fn1 is None:
        z_fn1 = lambda x: x
      if z_fn2 is None:
        z_fn2 = lambda x: x
      return z_fn1(x), z_fn2(y)

    def g(x, y, z):
      x, y = f(x, c(y, z))
      return c(x, z), y * 2

    x = jax.random.normal(jax.random.key(0), (4, 4), dtype=jnp.float32)
    y = jax.random.normal(jax.random.key(1), (1, 4), dtype=jnp.float32)
    z = jax.random.normal(jax.random.key(2), (1, 4), dtype=jnp.float32)
    x_out, y_out = g(x, y, z)
    np.testing.assert_array_equal(x_out, (x + z + 1.0))
    np.testing.assert_array_equal(y_out, (y + z + 1.0) * 2)

    g_fused = jax.jit(fuser.fuse(g))
    x_out, y_out = g_fused(x, y, z)
    np.testing.assert_allclose(x_out, (x + z + 1.0))
    np.testing.assert_allclose(y_out, (y + z + 1.0) * 2)

  def test_custom_fusion_errors(self):
    x = jnp.ones((4, 4), dtype=jnp.float32)

    @fuser.custom_fusion
    def missing_eval(x):
      return x + 1.0

    with self.assertRaisesRegex(ValueError, "missing an evaluation rule"):
      missing_eval(x)

    missing_eval.def_eval_rule(lambda _, x: (missing_eval(x),))
    with self.assertRaisesRegex(ValueError, "missing a pull_block_spec rule"):
      missing_eval(x)

    missing_eval.def_pull_block_spec(lambda bss: (bss[0],))
    missing_eval.def_pallas_impl(lambda x: jnp.ones((2, 2), dtype=jnp.float32))
    with self.assertRaisesRegex(
        ValueError, "mismatched output abstract values"
    ):
      jax.jit(missing_eval)(x)

  def test_separate_output_fusions_should_error_if_not_disjoint(self):

    @fuser.fusible(output_fusion_prefix=(True, True))
    def f(x_fn, y_fn, z_fns):
      x = x_fn()
      y = y_fn()
      z_fn1, z_fn2 = z_fns
      if z_fn1 is None:
        z_fn1 = lambda x: x
      if z_fn2 is None:
        z_fn2 = lambda x: x
      return z_fn1(x), z_fn2(y)

    @jax.jit
    @fuser.fuse
    def g(x, y):
      x_res, y_res = f(x, y)
      return x_res + y_res

    x = jax.random.normal(jax.random.key(0), (128, 128), dtype=jnp.float32)
    y = jax.random.normal(jax.random.key(1), (128, 128), dtype=jnp.float32)

    with self.assertRaisesRegex(
        ValueError,
        "Outputs must be disjoint in order to use separate output fusions",
    ):
      g(x, y)

  def test_separate_output_fusions_allows_permute(self):

    @fuser.fusible(output_fusion_prefix=(True, True))
    def f(x_fn, y_fn, z_fns):
      x = x_fn()
      y = y_fn()
      z_fn1, z_fn2 = z_fns
      if z_fn1 is None:
        z_fn1 = lambda x: x
      if z_fn2 is None:
        z_fn2 = lambda x: x
      return z_fn1(x), z_fn2(y)

    @jax.jit
    @fuser.fuse
    def g(x, y):
      x_res, y_res = f(x, y)
      return y_res * 2, x_res

    x = jax.random.normal(jax.random.key(0), (128, 128), dtype=jnp.float32)
    y = jax.random.normal(jax.random.key(1), (1, 128), dtype=jnp.float32)
    y_out, x_out = g(x, y)
    np.testing.assert_array_equal(x_out, x)
    np.testing.assert_array_equal(y_out, y * 2)

  def test_separate_output_fusions_with_nesting(self):

    @fuser.fusible(output_fusion_prefix=(True, True))
    def f(x_fn, y_fn, z_fns):
      x = x_fn()
      y = y_fn()
      z_fn1, z_fn2 = z_fns
      if z_fn1 is None:
        z_fn1 = lambda x: x
      if z_fn2 is None:
        z_fn2 = lambda x: x
      return z_fn1(x), z_fn2(y)

    @jax.jit
    @fuser.fuse
    def g(x, y):
      x_res, y_res = f(x, y)
      return (x_res * 2, x_res + x_res), y_res

    x = jax.random.normal(jax.random.key(0), (128, 128), dtype=jnp.float32)
    y = jax.random.normal(jax.random.key(1), (1, 128), dtype=jnp.float32)
    (x1_out, x2_out), y_out = g(x, y)
    np.testing.assert_array_equal(x1_out, x * 2)
    np.testing.assert_array_equal(x2_out, x + x)
    np.testing.assert_array_equal(y_out, y)

  def test_separate_output_fusions_with_nesting_and_permutation(self):

    @fuser.fusible(output_fusion_prefix=(True, True))
    def f(x_fn, y_fn, z_fns):
      x = x_fn()
      y = y_fn()
      z_fn1, z_fn2 = z_fns
      if z_fn1 is None:
        z_fn1 = lambda x: x
      if z_fn2 is None:
        z_fn2 = lambda x: x
      return z_fn1(x), z_fn2(y)

    @jax.jit
    @fuser.fuse
    def g(x, y):
      x_res, y_res = f(x, y)
      return y_res, (x_res * 2, x_res + x_res)

    x = jax.random.normal(jax.random.key(0), (128, 128), dtype=jnp.float32)
    y = jax.random.normal(jax.random.key(1), (1, 128), dtype=jnp.float32)
    y_out, (x1_out, x2_out) = g(x, y)
    np.testing.assert_array_equal(x1_out, x * 2)
    np.testing.assert_array_equal(x2_out, x + x)
    np.testing.assert_array_equal(y_out, y)

  def test_separate_output_fusions_with_deep_output_mask(self):

    @fuser.fusible(output_fusion_prefix=(True, (True, True)))
    def f(x_fn, y_fn, z_fn, o_fns):
      x = x_fn()
      y = y_fn()
      z = z_fn()
      o_fn1, (o_fn2, o_fn3) = o_fns
      if o_fn1 is None:
        o_fn1 = lambda x: x
      if o_fn2 is None:
        o_fn2 = lambda x: x
      if o_fn3 is None:
        o_fn3 = lambda x: x
      return o_fn1(x), (o_fn2(y), o_fn3(z))

    @jax.jit
    @fuser.fuse
    def g(x, y, z):
      x_res, (y_res, z_res) = f(x, y, z)
      return (x_res * 2, (y_res, z_res + z_res))

    x = jax.random.normal(jax.random.key(0), (128, 128), dtype=jnp.float32)
    y = jax.random.normal(jax.random.key(1), (1, 128), dtype=jnp.float32)
    z = jax.random.normal(jax.random.key(1), (128, 1), dtype=jnp.float32)
    x_out, (y_out, z_out) = g(x, y, z)
    np.testing.assert_array_equal(x_out, x * 2)
    np.testing.assert_array_equal(y_out, y)
    np.testing.assert_array_equal(z_out, z + z)

  def test_separate_output_fusions_with_reused_value(self):

    @fuser.fusible(output_fusion_prefix=(True, True))
    def f(x_fn, y_fn, z_fns):
      x = x_fn()
      y = y_fn()
      z_fn1, z_fn2 = z_fns
      if z_fn1 is None:
        z_fn1 = lambda x: x
      if z_fn2 is None:
        z_fn2 = lambda x: x
      return z_fn1(x), z_fn2(y)

    @jax.jit
    @fuser.fuse
    def g(x, y, a):
      x_res, y_res = f(x, y)
      return y_res + a, (x_res * 2, x_res + x_res + a)

    x = jax.random.normal(jax.random.key(0), (128, 128), dtype=jnp.float32)
    y = jax.random.normal(jax.random.key(1), (1, 128), dtype=jnp.float32)
    a = jax.random.normal(jax.random.key(1), (1, 128), dtype=jnp.float32)
    y_out, (x1_out, x2_out) = g(x, y, a)
    np.testing.assert_array_equal(x1_out, x * 2)
    np.testing.assert_array_equal(x2_out, x + x + a)
    np.testing.assert_array_equal(y_out, y + a)

  def test_empty_fusion(self):

    @fuser.fusible
    def f(x_fn, y_fn):
      x = x_fn()
      if y_fn is None:
        y_fn = lambda x: x
      return y_fn(x)

    @jax.jit
    @fuser.fuse
    def g(x, a):
      _ = lax.dce_sink(f(x))
      return a

    x = jax.random.normal(jax.random.key(0), (128, 128), dtype=jnp.float32)
    a = jax.random.normal(jax.random.key(1), (128, 128), dtype=jnp.float32)
    y_out = g(x, a)
    np.testing.assert_array_equal(y_out, a)

  def test_vjp_support(self):
    @fuser.fusible
    def f(x_fn, y_fn, z_fn):
      x = x_fn()
      y = y_fn()
      z = x * y
      if z_fn is None:
        z_fn = lambda x: x
      return z_fn(z)

    x, y = jnp.array(2.0), jnp.array(3.0)
    val, vjp_fun = jax.vjp(f, x, y)
    np.testing.assert_allclose(val, 6.0)

    grads = vjp_fun(jnp.array(1.0))
    np.testing.assert_allclose(grads, (3.0, 2.0))

  def test_vmap_support(self):
    @fuser.fusible
    def f(x_fn, y_fn, out_fn):
      x = x_fn()
      y = y_fn()
      if out_fn is None:
        out_fn = lambda x: x
      return out_fn(x * y)

    x = jnp.array([2.0])
    y = jnp.array(4.0)

    val = jax.vmap(f, in_axes=(0, None))(x, y)
    np.testing.assert_allclose(val, jnp.array([8.0]))

  def test_effect_support(self):
    ref = jax.new_ref(jnp.array(0.0))

    @fuser.fusible
    def f(x_fn, y_fn, out_fn):
      x = x_fn()
      y = y_fn()
      ref[...] = x + y
      if out_fn is None:
        out_fn = lambda x: x
      return out_fn(x * y)

    x, y = jnp.array(2.0), jnp.array(3.0)
    closed_jaxpr = jax.make_jaxpr(f)(x, y)
    self.assertLen(closed_jaxpr.effects, 1)

    jax.core.eval_jaxpr(closed_jaxpr, closed_jaxpr.consts, x, y)

    np.testing.assert_allclose(ref[...], 5.0)

  def test_physicalize_fusible(self):

    @fuser.fusible
    def f(x_fn, out_fn):
      x = x_fn()
      if out_fn is None:
        out_fn = lambda x: x
      return out_fn(x + 1.0)

    x = jnp.array(1.0)
    with mock.patch.object(
        fusible_dtype, 'has_fusion_dtypes', return_value=True
    ):
      y = fusible_dtype.physicalize(f)(x)
    np.testing.assert_allclose(y, 2.0)

  @parameterized.named_parameters(
      {"testcase_name": f"cvjp3_{cvjp3}_remat3_{remat3}", "cvjp3": cvjp3, "remat3": remat3}
      for cvjp3 in (False, True)
      for remat3 in (False, True)
  )
  def test_fusible_physicalize_custom_vjp_and_remat(self, cvjp3, remat3):
    with (
        config.custom_vjp3(cvjp3),
        config.remat3(remat3),
        mock.patch.object(
            fusible_dtype, 'has_fusion_dtypes', return_value=True
        ),
    ):
      @jax.custom_vjp
      def custom_fn(x):
        return x * 2.0
      def custom_fn_fwd(x):
        return custom_fn(x), None
      def custom_fn_bwd(res, g):
        return (g * 2.0,)
      custom_fn.defvjp(custom_fn_fwd, custom_fn_bwd)

      def f(x):
        return jax.checkpoint(custom_fn)(x) + 1.0

      x = jnp.array(3.0)
      y = fusible_dtype.physicalize(f)(x)
      np.testing.assert_allclose(y, 7.0)

  @parameterized.named_parameters(
      {"testcase_name": f"cvjp3_{cvjp3}", "cvjp3": cvjp3}
      for cvjp3 in (False, True)
  )
  def test_fusible_physicalize_custom_vjp_grad(self, cvjp3):
    with (
        config.custom_vjp3(cvjp3),
        mock.patch.object(
            fusible_dtype, 'has_fusion_dtypes', return_value=True
        ),
    ):
      @functools.partial(jax.custom_vjp, nondiff_argnums=(1,))
      def custom_fn(x, scale):
        return x * scale
      def custom_fn_fwd(x, scale):
        return custom_fn(x, scale), None
      def custom_fn_bwd(scale, res, g):
        return (g * scale,)
      custom_fn.defvjp(custom_fn_fwd, custom_fn_bwd)

      def f(x):
        return custom_fn(x, 2.0) + 1.0

      x = jnp.array(3.0)
      gy = jax.grad(fusible_dtype.physicalize(f))(x)
      np.testing.assert_allclose(gy, 2.0)

  @parameterized.parameters([False, True])
  def test_fusible_physicalize_custom_vjp_grad_with_consts(self, cvjp3):
    with (
        config.custom_vjp3(cvjp3),
        mock.patch.object(
            fusible_dtype, 'has_fusion_dtypes', return_value=True
        ),
    ):
      scale = jnp.array(2.0)  # Closed over, so a const of the call_jaxpr.

      @jax.custom_vjp
      def custom_fn(x):
        return x * scale
      def custom_fn_fwd(x):
        return custom_fn(x), None
      def custom_fn_bwd(res, g):
        del res
        return (g * scale,)
      custom_fn.defvjp(custom_fn_fwd, custom_fn_bwd)

      def f(x):
        return custom_fn(x) + 1.0

      x = jnp.array(3.0)
      gy = jax.grad(fusible_dtype.physicalize(f))(x)
      np.testing.assert_allclose(gy, 2.0)

  def test_fusible_outside_fuse(self):
    @fuser.fusible
    def f(x_fn, out_fn):
      if out_fn is None:
        out_fn = lambda x: x
      return out_fn(x_fn() + 1.0)

    mesh = jax.sharding.Mesh(jax.devices()[:1], ('x',))
    P = jax.sharding.PartitionSpec

    @jax.custom_vjp
    def g(x):
      return f(x)

    def g_fwd(x):
      y = f(x)
      return y, x

    def g_bwd(_, grad):
      return (grad,)

    g.defvjp(g_fwd, g_bwd)

    def body(x):
      return g(x)

    @jax.jit
    def run(x):
      return jax.shard_map(body, mesh=mesh, in_specs=P(), out_specs=P())(x)

    x = jnp.ones((128, 128))
    y = run(x)
    np.testing.assert_allclose(y, jnp.full((128, 128), 2.0))

  def test_fusible_jit(self):
    @fuser.fusible
    def quantize(x_fn, out_fn):
      x = x_fn()
      return x * 2.0

    x = jnp.ones((128, 128))
    result = jax.jit(quantize)(x)
    np.testing.assert_allclose(result, x * 2.0)

  def test_fusible_jit_grad(self):
    @fuser.fusible
    def quantize(x_fn, out_fn):
      x = x_fn()
      return jnp.sum(x * 2.0)

    x = jnp.ones((128, 128))
    result = jax.jit(jax.grad(quantize))(x)
    np.testing.assert_allclose(result, jnp.full_like(x, 2.0))

  def test_fusible_ref_arg_grad(self):
    # A Ref passed as a fusible operand: its gradient is accumulated into the
    # Ref's gradient ref and reaches the array it was created from.
    @fuser.fusible
    def scale(x_fn, y_ref_fn, out_fn):
      del out_fn
      return x_fn() * y_ref_fn()[...]

    def loss(x, y):
      return jnp.sum(scale(x, jax.new_ref(y)))

    x = jnp.arange(16.0).reshape(4, 4)
    y = jnp.full((4, 4), 3.0)
    dx, dy = jax.jit(jax.grad(loss, argnums=(0, 1)))(x, y)
    np.testing.assert_allclose(dx, y)
    np.testing.assert_allclose(dy, x)

  def test_fusible_shard_map_jit(self):
    @fuser.fusible
    def quantize(x_fn, out_fn):
      x = x_fn()
      return x * 2.0

    mesh = jax.make_mesh((jax.device_count(),), ('data',))

    @jax.shard_map(
        in_specs=(jax.P('data'),), out_specs=jax.P('data'), mesh=mesh
    )
    def f(x):
      return quantize(x)

    sharding = jax.sharding.NamedSharding(mesh, jax.P('data'))
    x = jax.device_put(jnp.ones(jax.device_count() * 128), sharding)
    result = jax.jit(f)(x)
    np.testing.assert_allclose(result, x * 2.0)

  def test_fusible_shard_map_jit_grad(self):

    @fuser.fusible
    def quantize(x_fn, out_fn):
      x = x_fn()
      return jax.lax.psum(jnp.sum(x * 2.0), axis_name='data')

    mesh = jax.make_mesh((jax.device_count(),), ('data',))

    @jax.shard_map(
        in_specs=(jax.P('data'),), out_specs=jax.P(), mesh=mesh, check_vma=False
    )
    def f(x):
      return quantize(x)

    sharding = jax.sharding.NamedSharding(mesh, jax.P('data'))
    x = jax.device_put(jnp.ones(jax.device_count() * 128), sharding)
    result = jax.jit(jax.grad(f))(x)
    np.testing.assert_allclose(result, jnp.full_like(x, 2.0))

  def test_fusible_shard_map_mlir_compilation(self):
    @fuser.fusible
    def quantize(x_fn, out_fn):
      x = x_fn()
      return jnp.sum(x * 2.0)

    mesh = jax.make_mesh((jax.device_count(),), ('data',))

    @jax.shard_map(
        in_specs=(jax.P('data'),), out_specs=jax.P(), mesh=mesh, check_vma=False
    )
    def f(x):
      return quantize(x)

    sharding = jax.sharding.NamedSharding(mesh, jax.P('data'))
    x = jax.device_put(jnp.ones(jax.device_count() * 128), sharding)

    lowered = jax.jit(jax.grad(f)).lower(x)
    self.assertIsNotNone(lowered)

  def test_fusible_custom_vjp_shard_map_grad(self):
    @fuser.fusible
    def quantize(x_fn, out_fn):
      x = x_fn()
      if out_fn is None:
        out_fn = lambda x: x
      return out_fn(x * 2.0)

    @fuser.fuse
    def backward_fusion(grad):
      return quantize(grad) * 2.0

    @functools.partial(jax.custom_vjp, nondiff_argnums=())
    def wrapped_fun(x):
      return x * 2.0

    def wrapped_fun_fwd(x):
      return wrapped_fun(x), None

    def wrapped_fun_bwd(res, grad):
      del res
      return (backward_fusion(grad),)

    wrapped_fun.defvjp(wrapped_fun_fwd, wrapped_fun_bwd)

    mesh = jax.make_mesh((jax.device_count(),), ('data',))

    @jax.shard_map(
        in_specs=(jax.P('data'),),
        out_specs=jax.P('data'),
        mesh=mesh,
        check_vma=False,
    )
    def f(x):
      return wrapped_fun(x)

    sharding = jax.sharding.NamedSharding(mesh, jax.P('data'))
    x = jax.device_put(jnp.ones(jax.device_count() * 128), sharding)

    lowered = jax.jit(jax.grad(lambda x: jnp.sum(jax.checkpoint(f)(x)))).lower(
        x
    )
    self.assertIsNotNone(lowered)

  def test_fusible_remat_lower(self):
    @fuser.fusible
    def quantize(x_fn, out_fn):
      x = x_fn()
      return x * 2.0

    @jax.checkpoint
    def f(x):
      return quantize(x)

    x = jnp.ones(128)
    lowered = jax.jit(f).lower(x)
    self.assertIsNotNone(lowered)

  def test_fusible_shard_map_checkpoint_grad(self):
    @fuser.fusible
    def quantize(x_fn, out_fn):
      del out_fn
      x = x_fn()
      return x * 2.0

    mesh = jax.make_mesh((jax.device_count(),), ('data',))

    @jax.checkpoint
    @functools.partial(
        jax.shard_map,
        in_specs=(jax.P('data'),),
        out_specs=jax.P('data'),
        mesh=mesh,
        check_vma=False,
    )
    def f(x):
      return quantize(x)

    sharding = jax.sharding.NamedSharding(mesh, jax.P('data'))
    x = jax.device_put(jnp.ones(jax.device_count() * 128), sharding)

    def loss(x):
      return jnp.sum(f(x))

    lowered = jax.jit(jax.grad(loss)).lower(x)
    self.assertIsNotNone(lowered)

  def test_fusible_custom_gradient_shard_map_grad(self):
    @fuser.fusible
    def quantize(x_fn, out_fn):
      del out_fn
      x = x_fn()
      return x * 2.0

    @fuser.fuse
    def backward_fusion(grad):
      return quantize(grad) * 2.0

    @jax.custom_gradient
    def wrapped_fun(x):
      return x * 2.0, lambda grad: (backward_fusion(grad),)

    mesh = jax.make_mesh((jax.device_count(),), ('data',))

    @jax.shard_map(
        in_specs=(jax.P('data'),),
        out_specs=jax.P('data'),
        mesh=mesh,
        check_vma=False,
    )
    def f(x):
      return wrapped_fun(x)

    sharding = jax.sharding.NamedSharding(mesh, jax.P('data'))
    x = jax.device_put(jnp.ones(jax.device_count() * 128), sharding)

    lowered = jax.jit(jax.grad(lambda x: jnp.sum(jax.checkpoint(f)(x)))).lower(
        x
    )
    self.assertIsNotNone(lowered)

  def test_fusible_custom_gradient_shard_map_grad_no_fuse(self):
    @fuser.fusible
    def quantize(x_fn, out_fn):
      del out_fn
      x = x_fn()
      return x * 2.0

    def backward_fusion(grad):
      return quantize(grad) * 2.0

    @jax.custom_gradient
    def wrapped_fun(x):
      return x * 2.0, lambda grad: (backward_fusion(grad),)

    mesh = jax.make_mesh((jax.device_count(),), ('data',))

    @jax.shard_map(
        in_specs=(jax.P('data'),),
        out_specs=jax.P('data'),
        mesh=mesh,
        check_vma=False,
    )
    def f(x):
      return jax.checkpoint(wrapped_fun)(x)

    sharding = jax.sharding.NamedSharding(mesh, jax.P('data'))
    x = jax.device_put(jnp.ones(jax.device_count() * 128), sharding)

    lowered = jax.jit(jax.grad(lambda x: jnp.sum(f(x)))).lower(x)
    self.assertIsNotNone(lowered)

  def test_fusible_custom_gradient_forward_shard_map_grad(self):
    @fuser.fusible
    def quantize(x_fn, out_fn):
      del out_fn
      x = x_fn()
      return x * 2.0

    @jax.custom_gradient
    def wrapped_fun(x):
      res = quantize(x)
      return res, lambda grad: (grad * 2.0,)

    mesh = jax.make_mesh((jax.device_count(),), ('data',))

    @jax.shard_map(
        in_specs=(jax.P('data'),),
        out_specs=jax.P('data'),
        mesh=mesh,
        check_vma=False,
    )
    def f(x):
      return wrapped_fun(x)

    sharding = jax.sharding.NamedSharding(mesh, jax.P('data'))
    x = jax.device_put(jnp.ones(jax.device_count() * 128), sharding)

    lowered = jax.jit(jax.grad(lambda x: jnp.sum(jax.checkpoint(f)(x)))).lower(
        x
    )
    self.assertIsNotNone(lowered)

  def test_fusible_nested_custom_derivatives(self):
    @fuser.fusible
    def quantize(x_fn, out_fn):
      del out_fn
      x = x_fn()
      return x * 2.0

    @jax.custom_gradient
    def inner_fun(x):
      res = quantize(x)
      return res, lambda grad: (grad * 2.0,)

    @jax.custom_vjp
    def outer_fun(x):
      return inner_fun(x)

    def outer_fun_fwd(x):
      return inner_fun(x), None

    def outer_fun_bwd(res, grad):
      del res
      return (grad,)

    outer_fun.defvjp(outer_fun_fwd, outer_fun_bwd)

    mesh = jax.make_mesh((jax.device_count(),), ('data',))

    @jax.shard_map(
        in_specs=(jax.P('data'),),
        out_specs=jax.P('data'),
        mesh=mesh,
        check_vma=False,
    )
    def f(x):
      return outer_fun(x)

    sharding = jax.sharding.NamedSharding(mesh, jax.P('data'))
    x = jax.device_put(jnp.ones(jax.device_count() * 128), sharding)

    lowered = jax.jit(f).lower(x)
    self.assertIsNotNone(lowered)

  @parameterized.parameters(
      {"static_argnums": 1},
      {"static_argnames": "mode"},
  )
  def test_fuse_static_args(self, **kwargs):
    @fuser.fusible
    def f(x_fn, y_fn):
      x = x_fn()
      if y_fn is None:
        y_fn = lambda x: x
      return y_fn(x)

    @fuser.fuse(**kwargs)
    def g(x, mode="identity"):
      if mode == "double":
        return f(x * 2)
      elif mode == "negate":
        return f(-x)
      else:
        return f(x)

    x = jax.random.normal(jax.random.key(0), (4, 4), dtype=jnp.float32)
    np.testing.assert_array_equal(g(x, mode="double"), x * 2)
    np.testing.assert_array_equal(g(x, "negate"), -x)
    np.testing.assert_array_equal(g(x), x)

  def test_fusible_jvp_symbolic_zeros_jacfwd(self):
    @fuser.fusible
    def add_scaled(x_fn, y_fn, out_fn):
      x, y = x_fn(), y_fn()
      if out_fn is None:
        out_fn = lambda v: v
      return out_fn(x * 2.0 + y)

    x = jnp.ones((4, 4))
    y = jnp.ones((4, 4))

    # Partial forward-mode differentiation: differentiating w.r.t. x leaves y
    # with a symbolic zero tangent during JVP.
    jac_x = jax.jacfwd(add_scaled, argnums=0)(x, y)
    expected_jac = jnp.zeros((4, 4, 4, 4), dtype=x.dtype)
    for i in range(4):
      for j in range(4):
        expected_jac = expected_jac.at[i, j, i, j].set(2.0)
    np.testing.assert_allclose(jac_x, expected_jac)

  def test_fusible_jvp_symbolic_zeros_scan(self):
    @fuser.fusible
    def add_scaled(x_fn, y_fn, out_fn):
      x, y = x_fn(), y_fn()
      if out_fn is None:
        out_fn = lambda v: v
      return out_fn(x * 2.0 + y)

    x = jnp.ones((4, 4))
    y = jnp.ones((4, 4))

    # Forward-mode differentiation through jax.lax.scan:
    # scan pushes tangents through the body using JVP, passing ad.Zero for
    # constants like y.
    def scan_body(carry, _):
      return add_scaled(carry, y), None

    def scan_loss(init_x):
      final_carry, _ = jax.lax.scan(scan_body, init_x, None, length=2)
      return jnp.sum(final_carry)

    jac_x = jax.jacfwd(scan_loss)(x)
    np.testing.assert_allclose(jac_x, jnp.full_like(x, 4.0))

  def test_fusible_vjp_unused_output(self):
    @fuser.fusible
    def multi_out(x_fn, out_fn):
      x = x_fn()
      if out_fn is None:
        out_fn = lambda a, b: (a, b)
      return out_fn(x * 2.0, x * 3.0)

    def loss(x):
      y1, _ = multi_out(x)
      return jnp.sum(y1)

    x = jnp.ones((4, 4))
    grad_x = jax.grad(loss)(x)
    np.testing.assert_allclose(grad_x, jnp.full_like(x, 2.0))

  def test_fusible_closed_over_constants(self):
    c = jnp.array(3.0)

    @fuser.fuse
    def f(x):
      @fuser.fusible
      def inner(x_fn, out_fn):
        x = x_fn()
        if out_fn is None:
          out_fn = lambda v: v
        return out_fn(x * c)

      return inner(x)

    x = jnp.ones((4, 4), dtype=jnp.float32)
    y = f(x)
    np.testing.assert_allclose(y, x * 3.0)

  def test_fusion_dtype_op_registry_isolation(self):
    class DTypeA(fusible_dtype.FusionDType):
      abstract_unpack = None
      abstract_pack = None
      pull_block_spec_one_step = None
      unpack_push_block_spec = None
      unpack_pull_block_spec = None

    class DTypeB(fusible_dtype.FusionDType):
      abstract_unpack = None
      abstract_pack = None
      pull_block_spec_one_step = None
      unpack_push_block_spec = None
      unpack_pull_block_spec = None

    @DTypeA.register_op(lax.neg_p)
    def neg_rule(ctx, x):
      del ctx
      return x

    self.assertIsNotNone(neg_rule)
    self.assertIs(DTypeA.get_op_rule(lax.neg_p), neg_rule)
    self.assertIsNone(DTypeB.get_op_rule(lax.neg_p))
    self.assertIsNone(fusible_dtype.FusionDType.get_op_rule(lax.neg_p))

  def test_pack_unpack_dtype_abstract_eval_errors(self):
    x = jnp.ones((4, 4), dtype=jnp.float32)
    with self.assertRaisesRegex(
        ValueError, "Attempted to pack non-fusion dtype:.*float32"
    ):
      jax.jit(lambda x: fusible_dtype.pack(x, dtype=jnp.float32))(x)

    with self.assertRaisesRegex(
        ValueError, "Attempted to unpack non-fusion dtype: float32"
    ):
      jax.jit(fusible_dtype.unpack)(x)

  @parameterized.parameters(0, 1, 2)
  def test_fusible_vmap_batch_axis(self, in_axis):
    @fuser.fusible
    def scale(x_fn, out_fn):
      x = x_fn()
      if out_fn is None:
        out_fn = lambda v: v
      return out_fn(x * 2.0)

    shape = [1, 4, 8]
    shape.insert(in_axis, 1)
    x = jnp.arange(np.prod(shape), dtype=jnp.float32).reshape(shape)
    y = jax.vmap(scale, in_axes=in_axis)(x)
    expected = jnp.squeeze(x, axis=in_axis)[None] * 2.0
    np.testing.assert_allclose(y, expected)

  def test_fuse_and_physicalize_fusion_dtype_fastpath(self):
    @dataclasses.dataclass(frozen=True)
    class PairDType(fusible_dtype.FusionDType):
      pull_block_spec_one_step = None
      unpack_push_block_spec = None
      unpack_pull_block_spec = None
      abstract_pack = lambda self, x, y: x.update(dtype=self)
      abstract_unpack = lambda self, x: (
          x.update(dtype=jnp.float32),
          x.update(dtype=jnp.float32),
      )

    @fuser.fusible
    def kernel(x_fn, out_fn):
      x = x_fn()
      if isinstance(x.dtype, PairDType):
        a, b = fusible_dtype.unpack(x)
        x = a + b
      return (out_fn or (lambda v: v))(x + 1.0)

    x = jnp.ones((4, 4), dtype=jnp.float32)
    with mock.patch.object(
        fusible_dtype,
        "physicalize_closed_jaxpr",
        wraps=fusible_dtype.physicalize_closed_jaxpr,
    ) as mock_phys:
      y = jax.jit(fuser.fuse(lambda x: kernel(x * 2.0) * 3.0))(x)
      np.testing.assert_allclose(y, (x * 2.0 + 1.0) * 3.0)
      mock_phys.assert_not_called()

      fused_pair = jax.jit(
          fuser.fuse(
              lambda x, y: kernel(fusible_dtype.pack(x, y, dtype=PairDType()))
          )
      )
      np.testing.assert_allclose(fused_pair(x, x), 2.0 * x + 1.0)
      mock_phys.assert_called_once()

    no_fusion_fn = lambda x: lax.scan(
        lambda c, _: (c + 1.0, None), x, None, length=2
    )[0]
    no_fusion_jaxpr = jax.make_jaxpr(no_fusion_fn)(x)
    self.assertIs(
        fusible_dtype.physicalize_closed_jaxpr(no_fusion_jaxpr), no_fusion_jaxpr
    )

    mixed_jaxpr = jax.make_jaxpr(
        lambda x, y: no_fusion_fn(
            sum(
                fusible_dtype.unpack(
                    fusible_dtype.pack(x, y, dtype=PairDType())
                )
            )
        )
    )(x, x)
    phys_jaxpr = fusible_dtype.physicalize_closed_jaxpr(mixed_jaxpr)
    self.assertFalse(fusible_dtype.has_fusion_dtypes(phys_jaxpr))
    self.assertIs(
        phys_jaxpr.eqns[-1].params["jaxpr"],
        mixed_jaxpr.eqns[-1].params["jaxpr"],
    )

  def test_evaluate_kwargs(self):
    x = jnp.arange(4, dtype=jnp.float32)
    out = fuser.evaluate(lambda a, *, b: a + b)(x, b=x * 2)
    np.testing.assert_array_equal(out, x * 3)

  def test_evaluate_nested_subjaxprs(self):
    x = jnp.ones((2, 3), dtype=jnp.float32)
    with self.assertRaisesRegex(ValueError, "Transpose not allowed"):
      fuser.evaluate(jax.jit(lambda a: a.T), allow_transpose=False)(x)

    with self.assertRaisesRegex(
        NotImplementedError, r"Primitives \{.*cond.*\} not supported"
    ):
      fuser.evaluate(
          jax.jit(lambda a: lax.cond(a.sum() > 0, lambda y: y, lambda y: -y, a))
      )(x)

  def test_lazy_fusible_traces_once_in_fuse(self):
    x = jnp.arange(16, dtype=jnp.float32).reshape((4, 4))
    counts = {"eager": 0, "pytree": 0, "standalone": 0}
    seen_lazy = []

    @fuser.fusible
    def eager_fn(x_fn, out_fn):
      counts["eager"] += 1
      return (out_fn or (lambda v: v))(x_fn() * 2.0)

    y_eager = jax.jit(fuser.fuse(lambda a: eager_fn(a + 1.0) + 3.0))(x)
    self.assertEqual(counts["eager"], 2)

    def run_lazy(a, *, scale=1.0):
      def inner(x_fn, out_fn, *, scale=1.0):
        seen_lazy.append(disable_nested_fuse.value)
        return (out_fn or (lambda v: v))(x_fn() * scale)

      return fuser.fusible(
          inner, out_type=jax.ShapeDtypeStruct(a.shape, a.dtype)
      )(a, scale=scale)

    y_lazy = jax.jit(
        fuser.fuse(lambda a: run_lazy(a + 1.0, scale=2.0) + 3.0)
    )(x)
    self.assertEqual(seen_lazy, [False])
    np.testing.assert_allclose(y_lazy, y_eager)

    # AbstractValue leaves are also accepted directly.
    y_aval = jax.jit(
        fuser.fuse(
            lambda a: fuser.fusible(
                lambda x_fn, out_fn: (out_fn or (lambda v: v))(x_fn() * 2.0),
                out_type=jax.typeof(a),
            )(a + 1.0)
            + 3.0
        )
    )(x)
    np.testing.assert_allclose(y_aval, y_eager)

    # Callable out_type is not supported (matching pl.kernel).
    @fuser.fusible(out_type=lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype))
    def callable_out_type(x_fn, out_fn):
      return (out_fn or (lambda v: v))(x_fn())

    with self.assertRaises(TypeError):
      jax.jit(fuser.fuse(callable_out_type))(x)

    def run_inline(a):
      sds = jax.ShapeDtypeStruct(a.shape, a.dtype)

      def inner(x_fn, out_fns):
        counts["pytree"] += 1
        v, (o0, o1) = x_fn(), out_fns
        return (o0(v) if o0 else v), (o1(v * 2.0) if o1 else v * 2.0)

      return fuser.fusible(
          inner, output_fusion_prefix=(True, True), out_type=(sds, sds)
      )(a)

    o0, o1 = jax.jit(
        fuser.fuse(
            lambda a: ((r := run_inline(a + 1.0)), (r[0] + 3.0, r[1] - 1.0))[1]
        )
    )(x)
    self.assertEqual(counts["pytree"], 1)
    np.testing.assert_allclose(o0, x + 4.0)
    np.testing.assert_allclose(o1, (x + 1.0) * 2.0 - 1.0)

    # Standalone eager + jit calls outside fuser.fuse still work with consts.
    bias = jnp.full((4, 4), 5.0, dtype=jnp.float32)

    @fuser.fusible(out_type=jax.ShapeDtypeStruct(x.shape, x.dtype))
    def standalone(x_fn, out_fn):
      counts["standalone"] += 1
      return (out_fn or (lambda v: v))(x_fn() + bias)

    np.testing.assert_allclose(standalone(x), x + bias)
    np.testing.assert_allclose(jax.jit(standalone)(x), x + bias)
    self.assertEqual(counts["standalone"], 2)

  def test_lazy_fusible_shard_map_traces_once(self):
    mesh = jax.make_mesh((jax.device_count(),), ("data",))
    sharding = jax.sharding.NamedSharding(mesh, jax.P("data"))
    x = jax.device_put(
        jnp.ones(jax.device_count() * 8, dtype=jnp.float32), sharding
    )
    varying_mat = jax.sharding.ManualAxisType(varying=frozenset({"data"}))

    for check_vma, mat in (
        (True, varying_mat),
        (False, None),
        # manual_axis_type is dropped when check_vma=False.
        (False, varying_mat),
    ):
      traces = 0

      def kernel(a):
        def inner(x_fn, out_fn):
          nonlocal traces
          traces += 1
          return (out_fn or (lambda v: v))(x_fn() * 2.0)

        out_type = jax.ShapeDtypeStruct(
            a.shape, a.dtype, manual_axis_type=mat
        )
        return fuser.fusible(inner, out_type=out_type)(a)

      @jax.jit
      @fuser.fuse
      def f(x):
        z = jax.shard_map(
            kernel,
            mesh=mesh,
            in_specs=jax.P("data"),
            out_specs=jax.P("data"),
            check_vma=check_vma,
        )(x + 1.0)
        return z + 3.0

      np.testing.assert_allclose(f(x), (x + 1.0) * 2.0 + 3.0)
      self.assertEqual(traces, 1)

    def missing_mat_kernel(a):
      return fuser.fusible(
          lambda x_fn, out_fn: (out_fn or (lambda v: v))(x_fn() * 2.0),
          out_type=jax.ShapeDtypeStruct(a.shape, a.dtype),
      )(a)

    with self.assertRaisesRegex(ValueError, "manual_axis_type"):
      jax.jit(
          fuser.fuse(
              lambda a: jax.shard_map(
                  missing_mat_kernel,
                  mesh=mesh,
                  in_specs=jax.P("data"),
                  out_specs=jax.P("data"),
                  check_vma=True,
              )(a)
          )
      )(x)

  def test_lazy_fusible_out_type_validation(self):
    x = jnp.ones((4, 4), dtype=jnp.float32)

    @fuser.fusible(out_type=jax.ShapeDtypeStruct((4, 8), jnp.float32))
    def wrong_shape(x_fn, out_fn):
      return (out_fn or (lambda v: v))(x_fn())

    with self.assertRaisesRegex(TypeError, "out_type"):
      jax.jit(fuser.fuse(lambda a: wrong_shape(a)))(x)

    # Shape-reducing epilogue must not mask a wrong out_type.
    with self.assertRaisesRegex(TypeError, "out_type"):
      jax.jit(fuser.fuse(lambda a: wrong_shape(a).mean(axis=-1)))(x)

    with self.assertRaisesRegex(TypeError, "out_type"):
      with disable_nested_fuse(True):
        jax.jit(lambda a: wrong_shape(a))(x)

    @fuser.fusible(out_type=jax.ShapeDtypeStruct((4, 4), jnp.int32))
    def wrong_dtype(x_fn, out_fn):
      return (out_fn or (lambda v: v))(x_fn())

    with self.assertRaisesRegex(TypeError, "out_type"):
      jax.jit(fuser.fuse(lambda a: wrong_dtype(a)))(x)

    # Dtype-casting epilogue must not mask a wrong out_type.
    with self.assertRaisesRegex(TypeError, "out_type"):
      jax.jit(fuser.fuse(lambda a: wrong_dtype(a).astype(jnp.bfloat16)))(x)

    # Also caught when unpacking the output fusion via get_fusion_values.
    @fuser.fusible(out_type=jax.ShapeDtypeStruct((4, 4), jnp.int32))
    def wrong_dtype_via_get_values(x_fn, out_fn):
      v = x_fn()
      if out_fn is None:
        return v
      fn, vals, _ = fuser.get_fusion_values(
          out_fn, jax.ShapeDtypeStruct(v.shape, v.dtype)
      )
      return fn(vals, v)

    with self.assertRaisesRegex(TypeError, "out_type"):
      jax.jit(
          fuser.fuse(
              lambda a: wrong_dtype_via_get_values(a).astype(jnp.bfloat16)
          )
      )(x)

    @fuser.fusible(out_type=jax.ShapeDtypeStruct((4, 4), jnp.float32))
    def extra_leaf(x_fn, out_fn):
      v = x_fn()
      return (v, v * 2.0) if out_fn is None else out_fn((v, v * 2.0))

    with self.assertRaisesRegex(TypeError, "out_type"):
      jax.jit(fuser.fuse(lambda a: extra_leaf(a)))(x)

    with self.assertRaisesRegex(TypeError, "out_type"):
      jax.jit(fuser.fuse(lambda a: extra_leaf(a) + 1.0))(x)

    sds = jax.ShapeDtypeStruct((4, 4), jnp.float32)

    @fuser.fusible(out_type=(sds, sds))
    def wrong_pytree(x_fn, out_fn):
      v = x_fn()
      return [v, v] if out_fn is None else out_fn([v, v])

    with self.assertRaisesRegex(TypeError, "out_type"):
      jax.jit(fuser.fuse(lambda a: wrong_pytree(a)))(x)

    with self.assertRaisesRegex(TypeError, "out_type"):
      jax.jit(fuser.fuse(lambda a: (r := wrong_pytree(a))[0] + r[1]))(x)

    # Tuple output fusions accept both a single tuple arg and unpacked args.
    for unpack in (False, True):
      @fuser.fusible(out_type=(sds, sds))
      def tuple_out(x_fn, out_fn, *, _unpack=unpack):
        v = x_fn()
        if out_fn is None:
          return (v, v * 2.0)
        return out_fn(v, v * 2.0) if _unpack else out_fn((v, v * 2.0))

      res = jax.jit(fuser.fuse(lambda a: (r := tuple_out(a))[0] + r[1]))(x)
      np.testing.assert_allclose(res, x * 3.0)

    # Weak-typed Python scalars match declared ShapeDtypeStruct via typematch.
    scalar_dtype = jnp.asarray(1.0).dtype

    @fuser.fusible(out_type=jax.ShapeDtypeStruct((), scalar_dtype))
    def weak_scalar(x_fn, out_fn):
      _ = x_fn()
      return 1.0 if out_fn is None else out_fn(1.0)

    np.testing.assert_allclose(jax.jit(fuser.fuse(weak_scalar))(x), 1.0)
    np.testing.assert_allclose(
        jax.jit(fuser.fuse(lambda a: weak_scalar(a) + 2.0))(x), 3.0
    )
    with disable_nested_fuse(True):
      np.testing.assert_allclose(jax.jit(weak_scalar)(x), 1.0)

  def test_eager_fusible_skips_out_type_validation(self):
    x = jnp.ones((4, 4), dtype=jnp.float32)

    @fuser.fusible
    def eager_extra_leaf(x_fn, out_fn):
      v = x_fn()
      return v if out_fn is None else (out_fn(v)[0], v)

    # Eager fusibles have no out_type, so they must not raise an out_type
    # mismatch TypeError when fused outputs differ from the trivial trace.
    np.testing.assert_allclose(
        jax.jit(fuser.fuse(lambda a: eager_extra_leaf(a) + 1.0))(x), x + 1.0
    )

    @fuser.fusible
    def eager_cast_on_fuse(x_fn, out_fn):
      v = x_fn()
      return v if out_fn is None else out_fn(v)[0].astype(jnp.bfloat16)

    out = jax.jit(fuser.fuse(lambda a: eager_cast_on_fuse(a) + 1.0))(x)
    self.assertEqual(out.dtype, jnp.bfloat16)

  def test_lazy_fusible_ref_input_falls_back_to_eager(self):
    x = jnp.ones((4, 4), dtype=jnp.float32)
    traces = 0

    @fuser.fusible(out_type=jax.ShapeDtypeStruct(x.shape, x.dtype))
    def write_ref(x_fn, ref_fn, out_fn):
      nonlocal traces
      traces += 1
      v = x_fn()
      ref_fn()[...] = v * 2.0
      return (out_fn or (lambda y: y))(v)

    @jax.jit
    def f(a):
      r = jax.new_ref(jnp.zeros_like(a))
      with disable_nested_fuse(True):
        _ = write_ref(a, r)
      return r[...]

    np.testing.assert_allclose(f(x), x * 2.0)
    self.assertEqual(traces, 1)

  def test_lazy_fusible_closed_tracer_unfused_raises(self):
    x = jnp.ones((4, 4), dtype=jnp.float32)
    y = jnp.ones((4, 4), dtype=jnp.float32)

    def f(a, b):
      @fuser.fusible(out_type=jax.ShapeDtypeStruct(a.shape, a.dtype))
      def inner(x_fn, out_fn):
        return (out_fn or (lambda v: v))(x_fn() + b)

      with disable_nested_fuse(True):
        return inner(a).sum()

    with self.assertRaisesRegex(
        ValueError,
        "cannot capture traced JAX values.*explicit arguments.*omit `out_type`",
    ):
      jax.grad(f, argnums=1)(x, y)


@dataclasses.dataclass(frozen=True)
class ArrayTuple:
  x0: jax.Array
  x1: jax.Array


@dataclasses.dataclass(frozen=True)
class ArrayTupleTy(hijax.HiType):
  x0: jax_core.ShapedArray
  x1: jax_core.ShapedArray

  def lo_ty(self) -> list[jax_core.ShapedArray]:
    return [self.x0, self.x1]

  def lower_val(self, hi_val: ArrayTuple) -> list[jax.Array]:
    return [hi_val.x0, hi_val.x1]

  def raise_val(self, x0, x1) -> ArrayTuple:
    return ArrayTuple(x0, x1)


hijax.register_hitype(
    ArrayTuple, lambda t: ArrayTupleTy(jax.typeof(t.x0), jax.typeof(t.x1))
)


class FusionHijaxTest(jtu.JaxTestCase):

  def test_basic_fusion(self):

    @jax.jit
    @fuser.fuse
    @fuser.fusible
    def f(x_fn, y_fn):
      x = x_fn()
      if y_fn is None:
        y_fn = lambda x: x
      return y_fn(x)

    xt = ArrayTuple(x0=jnp.ones((8, 8)), x1=jnp.zeros(4))
    ot = f(xt)
    np.testing.assert_array_equal(ot.x0, xt.x0)
    np.testing.assert_array_equal(ot.x1, xt.x1)


@jtu.with_config(jax_custom_vjp3=True)
class FusibleCustomVJP3Test(jtu.JaxTestCase):

  def test_fusible_custom_vjp3_grad(self):
    @jax.custom_vjp
    def scale(x):
      return x * 2.0

    def scale_fwd(x):
      return scale(x), x

    def scale_bwd(x, g):
      # Intentionally different from fwd to verify custom vjp rule is preserved
      # during expand().
      return (g * 3.0,)

    scale.defvjp(scale_fwd, scale_bwd)

    @fuser.fusible
    def f(x_fn, out_fn):
      x = x_fn()
      y = scale(x)
      if out_fn is None:
        out_fn = lambda v: v
      return out_fn(y)

    x = jnp.ones((4, 4), dtype=jnp.float32)
    loss = lambda v: jnp.sum(f(v))
    grad_x = jax.grad(loss)(x)
    np.testing.assert_allclose(grad_x, jnp.full_like(x, 3.0))


class FusionEffectBoundaryTest(jtu.JaxTestCase):

  def _set(self, ref, val):
    ref[...] = val

  def _fusible(self, ref=None, write_val=None):
    @fuser.fusible
    def f(x_fn, out_fn):
      v = x_fn()
      if ref is not None:
        ref[...] = write_val(v)
      return v if out_fn is None else out_fn(v)
    return f

  def test_stateful_fusible_passthrough_and_inplace_rmw(self):
    x = jnp.array([1.0, 2.0, 3.0, 4.0], dtype=jnp.float32)
    z = jnp.array([10.0, 20.0, 30.0, 40.0], dtype=jnp.float32)
    f = self._fusible()

    # Unused return of a stateful fusible must not be dropped.
    ref = jax.new_ref(jnp.zeros(4, jnp.float32))
    write_only = self._fusible(ref, lambda v: v + 10.0)
    np.testing.assert_array_equal(
        fuser.fuse(lambda a: (write_only(a), a + 1.0)[1])(x), x + 1.0)
    np.testing.assert_array_equal(ref[...], x + 10.0)

    # Passthrough outputs (both orders) and shared pure post-op.
    o0, o1 = fuser.fuse(lambda a, b: (c := b + 1.0, f(a) + c))(x, z)
    np.testing.assert_array_equal(o0, z + 1.0)
    np.testing.assert_array_equal(o1, x + z + 1.0)
    p0, p1 = fuser.fuse(lambda a, b: (f(a) + 2.0, b + 1.0))(x, z)
    np.testing.assert_array_equal(p0, x + 2.0)
    np.testing.assert_array_equal(p1, z + 1.0)

    # In-place epilogue RMW and post-anchor read of a fusible-written Ref.
    ref2 = jax.new_ref(z)
    np.testing.assert_array_equal(
        fuser.fuse(
            lambda a: (s := ref2[...] * 2.0 + 1.0, y := f(a),
                       self._set(ref2, s + y), y)[3])(x), x)
    np.testing.assert_array_equal(ref2[...], z * 2.0 + 1.0 + x)

    write_ref2 = self._fusible(ref2, lambda v: v + 5.0)
    r0, r1 = fuser.fuse(lambda a: (write_ref2(a) + 1.0, ref2[...]))(x)
    np.testing.assert_array_equal(r0, x + 1.0)
    np.testing.assert_array_equal(r1, x + 5.0)

  def test_invalid_effects_and_ref_hazards_rejected(self):
    f = self._fusible()
    x = jnp.array([1.0, 2.0, 3.0, 4.0], dtype=jnp.float32)
    ref, r_freeze = jax.new_ref(x), jax.new_ref(x)
    view = ref.at[0:2]
    clear_ref = self._fusible(ref, lambda _: jnp.zeros(4, jnp.float32))
    sink = lax_internal.dce_sink_p.bind

    with self.assertRaisesRegex(NotImplementedError, "producing Refs"):
      fuser.fuse(lambda a: f(a) + jax.ref.freeze(jax.new_ref(a)))(x)

    def _scratch(v):
      return jax.ref.freeze(jax.new_ref(v + 1.0))

    cases = (
        (lambda a: (self._set(ref, ref[...] + 1.0), f(a))[1],
         "must depend on an output"),
        (lambda a: (s := ref[...], y := f(a), self._set(ref, y + 1.0),
                    (y, s))[3],
         "across an epilogue write"),
        (lambda a: view[...] + clear_ref(a)[:2], "before a fusible"),
        (lambda a: clear_ref(a) + (ref[...] + 1.0), "touched by the fusible"),
        (lambda a: (y := clear_ref(a), self._set(ref, y + 1.0), y)[2],
         "touched by the fusible"),
        (lambda a: (y := f(a), jax.debug.callback(lambda _: None, y), y)[2],
         "in the epilogue"),
        (lambda a: f(jax.jit(_scratch)(a)), "before the fusible"),
        (lambda a: jax.ref.freeze(r_freeze) + f(a), "before the fusible"),
        (lambda a: (sink(a), f(a) + 1.0)[1], "before the fusible"),
        (lambda a: (y := f(a), sink(a), y + 1.0)[2], "outside the epilogue"),
    )
    for fn, regex in cases:
      with self.assertRaisesRegex(ValueError, regex):
        fuser.fuse(fn)(x)

  def test_passthrough_read_effect_does_not_leak_into_fusions(self):
    ro_ref = jax.new_ref(jnp.array([7.0, 8.0, 9.0], jnp.float32))
    seen_effects = []

    @fuser.fusible
    def probe(a_fn, out_fn):
      seen_effects.append(jax.make_jaxpr(a_fn)().effects)
      if out_fn is not None:
        seen_effects.append(jax.make_jaxpr(out_fn)(a_fn.type).effects)
      v = a_fn()
      return v if out_fn is None else out_fn(v)

    x = jnp.array([1.0, 2.0, 3.0, 4.0], dtype=jnp.float32)
    with config.enable_checks(True):
      o0, o1 = fuser.fuse(
          lambda a: (s := ro_ref[...], (probe(a) + 1.0, s))[1])(x)
    np.testing.assert_array_equal(o0, x + 1.0)
    np.testing.assert_array_equal(o1, jnp.array([7.0, 8.0, 9.0]))
    self.assertGreaterEqual(len(seen_effects), 3)
    for e in seen_effects:
      self.assertEmpty(e)

    ra, rb = jax.new_ref(x), jax.new_ref(x * 10.0)
    f = self._fusible()
    d0, d1 = fuser.fuse(
        lambda a: (s := jax.jit(lambda: ra[...] + rb[...])(), y := f(a),
                   self._set(rb, y + s), (y, ra[...]))[3])(x)
    np.testing.assert_array_equal(d0, x)
    np.testing.assert_array_equal(d1, x)
    np.testing.assert_array_equal(rb[...], x * 12.0)

  def test_empty_prefix_group_and_dce_effects(self):
    x = jnp.ones(4, dtype=jnp.float32)
    out_ref = jax.new_ref(jnp.zeros(4, dtype=jnp.float32))
    sink = lax_internal.dce_sink_p.bind

    def make_two_out(second):
      @fuser.fusible(output_fusion_prefix=(True, True))
      def two_out(a_fn, out_fn):
        v, (o0, o1) = a_fn(), out_fn
        s = second(v)
        return (o0(v) if o0 else v), (o1(s) if o1 else s)
      return two_out

    two_empty = make_two_out(lambda _: ())
    np.testing.assert_array_equal(
        fuser.fuse(lambda a: (
            y := two_empty(a)[0], self._set(out_ref, y + 1.0), y)[2])(x), x)
    np.testing.assert_array_equal(out_ref[...], x + 1.0)

    seen_no_dce = []
    @fuser.fusible
    def probe_no_dce(a_fn, out_fn):
      v = a_fn()
      if out_fn is None:
        return v
      seen_no_dce.append(any(
          e.primitive is lax_internal.dce_sink_p
          for e in jax.make_jaxpr(out_fn)(a_fn.type).eqns))
      return out_fn(v)

    self.assertEqual(
        fuser.fuse(lambda a: (sink(probe_no_dce(a)), ())[1])(x), ())
    self.assertEqual(seen_no_dce, [True])

    two_arr = make_two_out(lambda v: v)
    with self.assertRaisesRegex(ValueError, "Multiple output fusions"):
      fuser.fuse(lambda a: (
          (y := two_arr(a)), sink(y[0]), (y[0] + 2.0, y[1] + 3.0))[2])(x)

    o0, o1 = fuser.fuse(
        lambda a: jax.jit(lambda u, v: (u + 2.0, v + 3.0))(*two_arr(a)))(x)
    np.testing.assert_array_equal(o0, x + 2.0)
    np.testing.assert_array_equal(o1, x + 3.0)

  def test_jit_unused_fusible_input_dce_before_split(self):
    x, b = jnp.ones(4, dtype=jnp.float32), jnp.full(4, 2.0, dtype=jnp.float32)
    f = self._fusible()
    w_ref = jax.new_ref(jnp.zeros(4, dtype=jnp.float32))
    pair = jax.jit(lambda u, v: (u + 1.0, v + 2.0))

    with jax.checking_leaks(), config.enable_checks(True):
      np.testing.assert_array_equal(
          fuser.fuse(lambda a, c: pair(f(a), c)[1])(x, b), b + 2.0)
      o1, o2 = fuser.fuse(lambda a, c: (pair(y := f(a), c)[1], y + 3.0))(x, b)
      np.testing.assert_array_equal(o1, b + 2.0)
      np.testing.assert_array_equal(o2, x + 3.0)
      with self.assertRaisesRegex(
          ValueError, "must depend on an output of the fusible"):
        fuser.fuse(lambda a, c: (
            y := f(a),
            jax.jit(lambda u, v: (self._set(w_ref, v), u + 1.0)[1])(y, c),
            y + 3.0)[2])(x, b)


if __name__ == "__main__":
  absltest.main(testLoader=jtu.JaxTestLoader())
