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

import collections
from collections.abc import Callable
import concurrent.futures
import copy
import dataclasses
import functools
from functools import partial
import itertools as it
import re
import unittest
import textwrap

from absl.testing import absltest, parameterized
import numpy as np

import jax
import jax.numpy as jnp
from jax import float0, grad, jit
from jax import lax
from jax import tree_util
import jax.custom_batching
import jax.custom_derivatives
from jax.errors import UnexpectedTracerError

from jax._src import api
from jax._src import api_util
from jax._src import config
from jax._src import core
from jax._src import hijax
from jax._src import jaxpr_util
from jax._src import literals
from jax._src import custom_derivatives
from jax._src import test_util as jtu
from jax._src.interpreters import ad
from jax._src.interpreters import partial_eval as pe

config.parse_flags_with_absl()


@tree_util.register_pytree_node_class
class CheckingNode:
  """A pytree node that, like TFP's LinearOperator, validates its leaves."""
  def __init__(self, a, b):
    for x in (a, b):
      if not isinstance(x, jax.Array):
        raise TypeError(f"Expected jax.Array, got {type(x).__name__}")
      _ = x.shape, x.dtype
    self.a, self.b = a, b

  def tree_flatten(self):
    return (self.a, self.b), None

  @classmethod
  def tree_unflatten(cls, _, children):
    return cls(*children)


@jtu.with_config(jax_custom_jvp3=False)
class CustomJVPTest(jtu.JaxTestCase):

  def test_basic(self):
    @jax.custom_jvp
    def f(x):
      return jnp.sin(x)
    def f_jvp(primals, tangents):
      x, = primals
      g, = tangents
      return f(x), 2 * jnp.cos(x) * g
    f.defjvp(f_jvp)

    x = 3.
    self.assertAllClose(f(x), jnp.sin(x))
    self.assertAllClose(api.jvp(f, (x,), (1.,)),
                        (jnp.sin(x), 2 * jnp.cos(x)))
    self.assertAllClose(api.grad(f)(x), 2 * jnp.cos(x))

  def test_fun_attribute(self):
    def f(x):
      return x
    g = jax.custom_jvp(f)
    self.assertIsInstance(g, jax.custom_jvp)
    self.assertIs(g.fun, f)

  def test_invariance(self):
    @jax.custom_jvp
    def f(x):
      return jnp.cos(2 * x) / 2.
    def f_jvp(primals, tangents):
      x, = primals
      g, = tangents
      return (f(x), 3 * g)
    f.defjvp(f_jvp)
    def f2(x):
      y, _ = api.jvp(f, (x,), (x,))
      return y
    def f3(x):
      y, _ = api.jvp(f2, (x,), (x,))
      return y
    x = 1.
    self.assertAllClose(api.jvp(f, (x,), (x,)),
                        api.jvp(f2, (x,), (x,)),
                        check_dtypes=False)
    self.assertAllClose(api.jvp(f, (x,), (x,)),
                        api.jvp(f3, (x,), (x,)),
                        check_dtypes=False)

  def test_deepcopy(self):
    f = copy.deepcopy(jax.nn.relu)  # doesn't crash
    self.assertAllClose(jax.grad(f)(1.), 1.)

  def test_python_control_flow(self):
    @jax.custom_jvp
    def f(x):
      if x > 0:
        return jnp.sin(x)
      else:
        return jnp.cos(x)
    def f_jvp(primals, tangents):
      x, = primals
      g, = tangents
      if x > 0:
        return f(x), 2 * g
      else:
        return f(x), 3 * g
    f.defjvp(f_jvp)
    x = 2.
    self.assertAllClose(f(x), jnp.sin(x))
    self.assertAllClose(f(-x), jnp.cos(-x))
    self.assertAllClose(api.jvp(f, (x,), (1.,)),
                        (jnp.sin(x), 2.),
                        check_dtypes=False)
    self.assertAllClose(api.jvp(f, (-x,), (1.,)),
                        (jnp.cos(-x), 3.),
                        check_dtypes=False)
    self.assertAllClose(api.grad(f)(x), 2., check_dtypes=False)
    self.assertAllClose(api.grad(f)(-x), 3., check_dtypes=False)

  def test_vmap(self):
    @jax.custom_jvp
    def f(x):
      assert jnp.ndim(x) == 0
      return jnp.sin(x)
    def f_jvp(primals, tangents):
      x, = primals
      g, = tangents
      assert jnp.ndim(x) == jnp.ndim(g) == 0
      return f(x), 2 * jnp.cos(x) * g
    f.defjvp(f_jvp)

    x = jnp.arange(3.)
    xx = jnp.arange(6.).reshape(2, 3)

    # vmap of f
    self.assertAllClose(api.vmap(f)(x), jnp.sin(x))
    self.assertAllClose(api.vmap(api.vmap(f))(xx), jnp.sin(xx))

    # vmap of jvp of f
    self.assertAllClose(api.vmap(lambda x: api.jvp(f, (x,), (x,)))(x),
                        (jnp.sin(x), 2 * jnp.cos(x) * x))
    self.assertAllClose(api.vmap(api.vmap(lambda x: api.jvp(f, (x,), (x,))))(xx),
                        (jnp.sin(xx), 2 * jnp.cos(xx) * xx))

    # jvp of vmap of f
    self.assertAllClose(api.jvp(api.vmap(f), (x,), (x,)),
                        (jnp.sin(x), 2 * jnp.cos(x) * x))
    self.assertAllClose(api.jvp(api.vmap(api.vmap(f)), (xx,), (xx,)),
                        (jnp.sin(xx), 2 * jnp.cos(xx) * xx))

    # vmap of jvp of vmap of f
    self.assertAllClose(api.vmap(lambda x: api.jvp(api.vmap(f), (x,), (x,)))(xx),
                        (jnp.sin(xx), 2 * jnp.cos(xx) * xx))

  def test_jit(self):
    @jax.custom_jvp
    def f(x):
      return jnp.sin(x)
    def f_jvp(primals, tangents):
      x, = primals
      g, = tangents
      return f(x), 2 * jnp.cos(x) * g
    f.defjvp(f_jvp)

    x = 3.

    # jit
    self.assertAllClose(api.jit(f)(x), jnp.sin(x))
    self.assertAllClose(api.jit(api.jit(f))(x), jnp.sin(x))

    # jit of jvp
    self.assertAllClose(api.jit(lambda x: api.jvp(f, (x,), (x,)))(x),
                        (jnp.sin(x), 2 * jnp.cos(x) * x),
                        check_dtypes=False)

    # jvp of jit
    self.assertAllClose(api.jvp(api.jit(f), (x,), (x,)),
                        (jnp.sin(x), 2 * jnp.cos(x) * x),
                        check_dtypes=False)

  def test_pytrees(self):
    @jax.custom_jvp
    def f(x):
      return {'b': jnp.sin(x['a'])}
    def f_jvp(primals, tangents):
      x, = primals
      g, = tangents
      return f(x), {'b': 2 * jnp.cos(x['a']) * g['a']}
    f.defjvp(f_jvp)
    x = {'a': 3.}
    self.assertAllClose(f(x)['b'], jnp.sin(x['a']))
    self.assertAllClose(api.jvp(f, (x,), (x,)),
                        ({'b': jnp.sin(x['a'])},
                         {'b': 2 * jnp.cos(x['a']) * x['a']}),
                        check_dtypes=False)

  def test_kwargs(self):
    # from https://github.com/jax-ml/jax/issues/1938
    @jax.custom_jvp
    def my_fun(x, y, c=1.):
      return c * (x + y)
    def my_jvp(primals, tangents):
      x, y, c = primals
      t_x, t_y, t_c = tangents
      return my_fun(x, y, c), t_c
    my_fun.defjvp(my_jvp)
    f = lambda x, y: jnp.square(my_fun(x, y, c=2.)).sum()
    f(10., 5.)  # doesn't crash
    api.jvp(f, (10., 5.), (1., 1.))  # doesn't crash

  def test_initial_style(self):
    @jax.custom_jvp
    def f(x):
      return 3 * x
    def f_jvp(primals, tangents):
      x, = primals
      g, = tangents
      return f(x), 2 * g
    f.defjvp(f_jvp)

    def foo(x):
      out, _  = lax.scan(lambda c, _: (f(c), None), x, None, length=1)
      return out

    ans = api.grad(foo)(3.)
    expected = 2.
    self.assertAllClose(ans, expected, check_dtypes=False)

    ans = api.grad(api.jit(foo))(3.)
    expected = 2.
    self.assertAllClose(ans, expected, check_dtypes=False)

    ans = api.jit(api.grad(foo))(3.)
    expected = 2.
    self.assertAllClose(ans, expected, check_dtypes=False)

    ans = api.grad(api.grad(foo))(3.)
    expected = 0.
    self.assertAllClose(ans, expected, check_dtypes=False)

    ans = api.grad(api.grad(api.jit(foo)))(3.)
    expected = 0.
    self.assertAllClose(ans, expected, check_dtypes=False)

    ans = api.grad(api.jit(api.grad(foo)))(3.)
    expected = 0.
    self.assertAllClose(ans, expected, check_dtypes=False)

    ans = api.jit(api.grad(api.grad(foo)))(3.)
    expected = 0.
    self.assertAllClose(ans, expected, check_dtypes=False)

  def test_initial_style_vmap(self):
    @jax.custom_jvp
    def f(x):
      assert jnp.ndim(x) == 0
      return 3 * x
    def f_jvp(primals, tangents):
      x, = primals
      g, = tangents
      return f(x), 2 * g
    f.defjvp(f_jvp)

    def foo(x):
      out, _  = lax.scan(lambda c, _: (f(c), None), x, None, length=1)
      return out

    ans = api.vmap(foo)(jnp.ones(3))
    expected = 3. * jnp.ones(3)
    self.assertAllClose(ans, expected, check_dtypes=False)

    ans = api.vmap(api.jit(foo))(jnp.ones(3))
    expected = 3. * jnp.ones(3)
    self.assertAllClose(ans, expected, check_dtypes=False)

    ans = api.jit(api.vmap(foo))(jnp.ones(3))
    expected = 3. * jnp.ones(3)
    self.assertAllClose(ans, expected, check_dtypes=False)

    ans = api.grad(lambda x: api.vmap(foo)(x).sum())(jnp.ones(3))
    expected = 2. * jnp.ones(3)
    self.assertAllClose(ans, expected, check_dtypes=False)

    ans = api.grad(lambda x: api.vmap(api.jit(foo))(x).sum())(jnp.ones(3))
    expected = 2. * jnp.ones(3)
    self.assertAllClose(ans, expected, check_dtypes=False)

    ans = api.grad(lambda x: api.jit(api.vmap(foo))(x).sum())(jnp.ones(3))
    expected = 2. * jnp.ones(3)
    self.assertAllClose(ans, expected, check_dtypes=False)

    ans = api.grad(api.jit(lambda x: api.vmap(foo)(x).sum()))(jnp.ones(3))
    expected = 2. * jnp.ones(3)
    self.assertAllClose(ans, expected, check_dtypes=False)

    ans = api.jit(api.grad(lambda x: api.vmap(foo)(x).sum()))(jnp.ones(3))
    expected = 2. * jnp.ones(3)
    self.assertAllClose(ans, expected, check_dtypes=False)

  def test_initial_style_vmap_with_collective(self):

    @jax.custom_jvp
    def f(x):
      return lax.psum(x, 'foo')

    @f.defjvp
    def f_jvp(xs, ts):
      x, = xs
      t, = ts
      return lax.psum(x, 'foo'), t

    def g(x):
      jaxpr = api.make_jaxpr(f)(x)
      return core.eval_jaxpr(jaxpr, [], x)[0]

    v = api.vmap(lambda _, x: g(x), axis_name='foo', in_axes=(0, None),
        out_axes=None)(jnp.arange(4.), 2.)
    self.assertAllClose(v, 8.)

  def test_closed_over_tracers_error_message(self):
    def f(x):
      @jax.custom_jvp
      def g(y):
        return x + y
      def g_jvp(primals, tangents):
        return g(x), 2 * primals[0]
      g.defjvp(g_jvp)
      return g(1.)

    self.assertRaises(UnexpectedTracerError, lambda: api.jvp(f, (3.,), (1.,)))
    self.assertRaises(UnexpectedTracerError, lambda: api.grad(f)(3.))

  def test_nondiff_argnums(self):
    @partial(jax.custom_jvp, nondiff_argnums=(0,))
    def app(f, x):
      return f(x)
    def app_jvp(f, primals, tangents):
      (x,), (t,) = primals, tangents
      return app(f, x), 3 * t
    app.defjvp(app_jvp)

    ans = app(lambda x: 2 * x, 1)
    expected = 2
    self.assertAllClose(ans, expected, check_dtypes=False)

    ans = api.jvp(lambda x: app(lambda y: 2 * y, x), (1.,), (1.,))
    expected = (2., 3.)
    self.assertAllClose(ans, expected, check_dtypes=False)

  def test_nondiff_argnames(self):
    @partial(jax.custom_jvp, nondiff_argnames=('f',))
    def app(f, x):
      return f(x)

    def app_jvp(f, primals, tangents):
      (x,), (t,) = primals, tangents
      return app(f, x), 3 * t

    app.defjvp(app_jvp)

    ans = app(lambda x: 2 * x, 1)
    expected = 2
    self.assertAllClose(ans, expected, check_dtypes=False)

  def test_nondiff_arg_jit_tracer(self):
    # This test would pass with "final-style" JIT tracing, but that was
    # misleading: it doesn't work with "initial-style" staging, i.e. control
    # flow primitives like jax.lax.scan or even pjit. The behavior isn't very
    # useful either: instead of using nondiff_argnums here, a user can just pass
    # such inputs as ordinary arguments, and ignore the corresponding tangents.
    # Then nondiff_argnums can be reserved for (1) non jaxtype data (like a
    # string- or callable-valued argument which parameterizes the function or
    # rule) or (2) static data (e.g. integers which parameterize shapes).
    raise unittest.SkipTest("behavior no longer supported")

    @partial(jax.custom_jvp, nondiff_argnums=(0,))
    def f(x, y):
      return x * y
    def f_jvp(x, primals, tangents):
      (y,), (t_y,) = primals, tangents
      return f(x, y), 5 * t_y
    f.defjvp(f_jvp)

    @jit
    def g(x, y):
      return f(x, y)

    ans = api.jvp(lambda y: g(2., y), (3.,), (1.,))
    expected = (6., 5.)
    self.assertAllClose(ans, expected, check_dtypes=False)

  def test_nondiff_arg_vmap_tracer(self):
    @partial(jax.custom_jvp, nondiff_argnums=(0,))
    def f(x, y):
      return x * y
    def f_jvp(x, primals, tangents):
      (y,), (t_y,) = primals, tangents
      return f(x, y), 5 * t_y
    f.defjvp(f_jvp)

    g = jax.vmap(f)

    ans = api.jvp(lambda y: g(jnp.array([2.]), y),
                  (jnp.array([3.]),), (jnp.array([1.]),))
    expected = (jnp.array([6.]), jnp.array([5.]))
    self.assertAllClose(ans, expected, check_dtypes=False)

  def test_nondiff_arg_hiding_jvp_tracer(self):
    def f(x):
      @partial(jax.custom_jvp, nondiff_argnums=(0,))
      def g(h, x):
        return h(x)
      @g.defjvp
      def g_jvp(h, primals, tangents):
        x, = primals
        t, = tangents
        return g(h, x), 2. * t
      h = lambda y: x + y  # capture x
      return g(h, x)

    with self.assertRaises(UnexpectedTracerError):
      api.jvp(f, (2.,), (1.,))

  def test_vmap_axes(self):
    raise unittest.SkipTest("TODO")  # TODO(mattjj): write test

  def test_pmap(self):
    raise unittest.SkipTest("TODO")  # TODO(mattjj): write test

  def test_missing_jvp_rule_error_message(self):
    @jax.custom_jvp
    def foo(x):
      return x ** 2

    self.assertRaisesRegex(
        AttributeError,
        r"No JVP defined for custom_jvp function foo using defjvp.",
        lambda: foo(2))
    self.assertRaisesRegex(
        AttributeError,
        r"No JVP defined for custom_jvp function foo using defjvp.",
        lambda: api.jvp(foo, (2.,), (1.,)))
    self.assertRaisesRegex(
        AttributeError,
        r"No JVP defined for custom_jvp function foo using defjvp.",
        lambda: api.grad(foo)(2.))

  def test_jvp_rule_inconsistent_pytree_structures_error_message(self):
    @jax.custom_jvp
    def f(x):
      return (x**2,)

    @f.defjvp
    def foo_jvp(primals, tangents):
      x, = primals
      t, = tangents
      return f(x), [2 * x * t, x]

    f(2.)  # doesn't crash
    self.assertRaisesRegex(
        TypeError,
        re.escape(
            "Custom JVP rule foo_jvp for function f "
            "must produce primal and tangent outputs "
            "with equal container (pytree) structures, but got "
            "{} and {} respectively.".format(
                jax.tree.structure((1,)),
                jax.tree.structure([1, 2]))
        ),
        lambda: api.jvp(f, (2.,), (1.,)))

  def test_primal_tangent_aval_disagreement_error_message(self):
    @jax.custom_jvp
    def f(x):
      return x ** 2

    @f.defjvp
    def foo_jvp(primals, tangents):
      x, = primals
      t, = tangents
      return f(x), jnp.reshape(t, (1,))

    f(2.)  # doesn't crash
    self.assertRaisesRegex(
        TypeError,
        re.escape(
            "Custom JVP rule must produce primal and tangent outputs "
            "with corresponding shapes and dtypes. "
            "Expected float32[] (tangent type of float32[]) but got float32[1]."),
        lambda: api.jvp(f, (jnp.float32(2.),), (jnp.float32(1.),)))


  def test_jvp_rule_doesnt_return_pair_error_message(self):
    # https://github.com/jax-ml/jax/issues/2516

    @jax.custom_jvp
    def f(x):
      return x ** 2

    @f.defjvp
    def foo_jvp(primals, tangents):
      x, = primals
      t, = tangents
      return t

    f(2.)  # doesn't crash
    self.assertRaisesRegex(
        TypeError,
        re.escape(
            "Custom JVP rule foo_jvp for function f "
            "must produce a pair (list or tuple of length two) "
            "representing primal and tangent outputs, but got 1.0"),
        lambda: api.jvp(f, (2.,), (1.,)))

  def test_jvp_rule_primal_out_type_doesnt_match_primal_error_message(self):
    # https://github.com/lucidrains/flash-attention-jax/issues/7

    def scan_apply(f, x):
      y, _ = jax.lax.scan(lambda x, _: (f(x), None), x, None, length=1)
      return y

    @jax.custom_jvp
    def f(x):
      return x

    @f.defjvp
    def f_jvp(primals, tangents):
      (x,), (xdot,) = primals, tangents
      return (x, x), (xdot, xdot)

    x = jnp.float32(1.)
    self.assertRaisesRegex(
        TypeError,
        re.escape(
            "Custom JVP rule f_jvp for function f must produce a pair "
            "(list or tuple of length two) where the first element represents "
            "the primal output (equal in value to the output of the "
            "custom_jvp-decorated function f, and in particular of the "
            "same container/pytree structure), but instead the JVP rule "
            "output's first element had container/pytree structure:\n"
            "    (float32[], float32[])\n"
            "while the custom_jvp-decorated function f had output "
            "container/pytree structure:\n"
            "    float32[]."
        ),
        lambda: jax.jvp(lambda x: scan_apply(f, x), (x,), (x,)))

    @f.defjvp
    def f_jvp2(primals, tangents):
      (x,), (xdot,) = primals, tangents
      return jnp.zeros((3, *x.shape), x.dtype), xdot

    self.assertRaisesRegex(
        TypeError,
        re.escape(
            "Custom JVP rule f_jvp2 for function f must produce a pair "
            "(list or tuple of length two) where the first element represents "
            "the primal output (equal in value to the output of the "
            "custom_jvp-decorated function f, and in particular "
            "with leaves of the same shape/dtype), but instead the JVP rule "
            "output's first element had shapes/dtypes of:\n"
            "    float32[3]\n"
            "while the custom_jvp-decorated function f had output shapes/dtypes"
            " of:\n"
            "    float32[]"
        ),
        lambda: jax.jvp(lambda x: scan_apply(f, x), (x,), (x,)))

  def test_multiple_rule_invocations(self):
    @jax.custom_jvp
    def expit(x):
      return 1 / (1 + lax.exp(-x))

    @expit.defjvp
    def _expit_jvp(primals, tangents):
      (x,), (t,) = primals, tangents
      ans = expit(x)
      t_out = t * ans * (1 - ans)
      return ans, t_out

    def scanned_fun(c, _):
      return [expit(c[0])] + [c[i-1] + c[i] for i in range(1, len(c))], None

    def foo(x):
      zero = jnp.zeros_like(x)
      c, _ = lax.scan(scanned_fun, [x, zero, zero, zero, zero], None, length=10)
      return c[-1]

    # just make sure these don't crash
    foo(3.)
    grad(foo)(3.)
    grad(lambda x: jax.vmap(foo)(x).sum())(jnp.arange(3.))

  def test_hard_stuff(self):
    arr = jnp.ones((5, 2, 2))
    api.jit(jax.vmap(jnp.linalg.det))(arr)  # doesn't crash

  def test_hard_stuff2(self):
    @jax.custom_jvp
    def f(x):
      return np.zeros(x.shape, x.dtype)

    @f.defjvp
    def f_jvp(primals, tangents):
      x, = primals
      t, = tangents
      return f(x), t

    # don't crash
    jax.jit(jax.vmap(f))(jnp.arange(3.))
    jax.jit(jax.vmap(jax.grad(f)))(jnp.arange(3.))
    jax.jit(jax.grad(lambda x: jax.vmap(f)(x).sum()))(jnp.arange(3.))
    jax.grad(lambda x: jax.vmap(f)(x).sum())(jnp.arange(3.))
    jax.jvp(jax.vmap(f), (jnp.arange(3.),), (jnp.ones(3),))

  def test_hard_stuff3(self):
    @jax.custom_jvp
    def relu(x):
      return jnp.maximum(x, 0)

    @relu.defjvp
    def _relu_jvp(primals, tangents):
      x, = primals
      t, = tangents
      return relu(x), lax.select(x > 0, t, lax.full_like(t, 0))

    def scanned_fun(c, _):
      return [relu(c[0])] + [c[i-1] + c[i] for i in range(1, len(c))], None

    def f(x):
      zero = jnp.zeros_like(x)
      c, _ = lax.scan(scanned_fun, [x, zero, zero, zero, zero], None, length=10)
      return c[-1]

    # don't crash
    jax.jit(jax.vmap(f))(jnp.arange(3.))
    jax.jit(jax.vmap(jax.grad(f)))(jnp.arange(3.))
    jax.jit(jax.grad(lambda x: jax.vmap(f)(x).sum()))(jnp.arange(3.))
    jax.grad(lambda x: jax.vmap(f)(x).sum())(jnp.arange(3.))
    jax.jvp(jax.jit(jax.vmap(f)), (jnp.arange(3.),), (jnp.ones(3),))

  def test_eval_shape(self):
    @jax.custom_jvp
    def expit(x):
      return 1 / (1 + lax.exp(-x))

    @expit.defjvp
    def _expit_jvp(primals, tangents):
      (x,), (t,) = primals, tangents
      ans = expit(x)
      t_out = t * ans * (1 - ans)
      return ans, t_out

    # don't crash
    api.eval_shape(expit, jnp.ones((2, 3)))
    api.eval_shape(api.grad(lambda x: expit(x).sum()), jnp.ones((2, 3)))

  def test_jaxpr_zeros(self):
    # from https://github.com/jax-ml/jax/issues/2657
    @jax.custom_jvp
    def f(A, b):
      return A @ b

    def f_jvp(primals, tangents):
      A, b = primals
      dA, db = tangents
      z = f(A, b)
      dz = A @ db + dA @ b
      return z, dz

    f.defjvp(f_jvp)

    def experiment(theta):
      def step(q, _):
        z = f(jnp.eye(3), jnp.ones(3) * theta)
        q += z[0]
        return q, q

      q = 0.
      q, _ = lax.scan(step, q, None, 4)
      return q

    grad(experiment)(1.)  # doesn't crash

  def test_linear_in_scan(self):
    @jax.custom_jvp
    def f(x):
      return -x

    @f.defjvp
    def f_jvp(primals, tangents):
      x, = primals
      x_dot, = tangents
      return f(x), f(x_dot)

    def foo(x):
      out, _  = lax.scan(lambda c, _: (f(c), None), x, None, length=1)
      return out

    ans = api.grad(foo)(3.)
    expected = -1.
    self.assertAllClose(ans, expected, check_dtypes=False)

  def test_custom_jvps_first_rule_is_none(self):
    # https://github.com/jax-ml/jax/issues/3389
    @jax.custom_jvp
    def f(x, y):
      return x ** 2 * y

    f.defjvps(None, lambda x_dot, primal_out, x, y: 2 * x * y * x_dot)
    ans = grad(f, 1)(2., 3.)  # doesn't crash
    expected = 12.
    self.assertAllClose(ans, expected, check_dtypes=False)

  def test_concurrent_initial_style(self):
    # https://github.com/jax-ml/jax/issues/3843
    def unroll(param, sequence):
      def scan_f(prev_state, inputs):
        return prev_state, jax.nn.sigmoid(param * inputs)
      return jnp.sum(jax.lax.scan(scan_f, None, sequence)[1])

    def run():
      return jax.grad(unroll)(jnp.array(1.0), jnp.array([1.0]))

    expected = run()

    # we just don't want this to crash
    n_workers = 2
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as e:
      futures = []
      for _ in range(n_workers):
        futures.append(e.submit(run))
      results = [f.result() for f in futures]
    for ans in results:
      self.assertAllClose(ans, expected)

  def test_nondiff_argnums_vmap_tracer(self):
    # https://github.com/jax-ml/jax/issues/3964
    @partial(jax.custom_jvp, nondiff_argnums=(0, 2))
    def sample(shape, param, seed):
      return jax.random.uniform(key=seed, shape=shape, minval=param)

    @sample.defjvp
    def sample_jvp(shape, seed, primals, tangents):
      param, = primals
      dparam, = tangents
      dparam = jnp.broadcast_to(dparam, shape)
      samples = sample(shape, param, seed)
      return samples, samples * dparam  # dummy jvp for proof of concept

    # check these don't crash
    jax.vmap(lambda seed: sample((2,3), 1., seed))(
        jax.random.split(jax.random.key(1), 10))
    jax.jvp(lambda x: sample((2, 3), x, jax.random.key(1)),
            (1.,), (1.,))

  def test_fun_with_nested_calls_2(self):
    def call(f, *args):
      f = jax.custom_jvp(f)
      f.defjvp(lambda primals, tangents: (f(*primals), sum(tangents)))
      return f(*args)

    def fun_with_nested_calls_2(x):
      def bar(y):
        def baz(w):
          q = call(lambda x: y, x)
          q = q + call(lambda: y)
          q = q + call(lambda y: w + y, y)
          q = call(lambda w: call(jnp.sin, x) * y, 1.0) + q
          return q
        return api.jit(baz)(x)
      return call(bar, x)

    # test these don't crash
    self.assertAllClose(api.jit(fun_with_nested_calls_2)(3.),
                        fun_with_nested_calls_2(3.))
    api.vmap(fun_with_nested_calls_2)(jnp.arange(3.))

  def test_closure_with_vmap(self):
    # https://github.com/jax-ml/jax/issues/3822
    alpha = np.float32(2.)

    def sample(seed):
      @jax.custom_jvp
      def f(alpha):
        return jax.random.gamma(seed, alpha, shape=[])

      @f.defjvp
      def f_jvp(primal, tangent):
        alpha = primal
        dalpha = tangent
        sample = f(alpha)
        partial_alpha = lax.random_gamma_grad(alpha, sample)
        return sample, partial_alpha * dalpha
      return f(alpha)

    api.vmap(sample)(jax.random.split(jax.random.key(1), 3))  # don't crash

  def test_closure_with_vmap2(self):
    # https://github.com/jax-ml/jax/issues/8783
    def h(z):
      def f(x):
        @jax.custom_jvp
        def g(y):
          return x * y

        # NOTE: rule closes over vmap tracer
        @g.defjvp
        def g_jvp(primals, tangents):
          (y,), (ydot,) = primals, tangents
          return x * y, x * ydot

        return g(z)  # NOTE: no vmapped arg

      return jax.vmap(f)(jnp.arange(3., dtype='float32'))

    primals, tangents = jax.jvp(h, (jnp.float32(1.),), (jnp.float32(2.),))
    self.assertAllClose(primals ,     jnp.arange(3., dtype='float32'))
    self.assertAllClose(tangents, 2 * jnp.arange(3., dtype='float32'))

  def test_closure_with_vmap_jit(self):
    # https://github.com/jax-ml/jax/issues/43780
    def h(z):
      def f(x):
        @jax.custom_jvp
        def g(y):
          return x * y

        @g.defjvp
        def g_jvp(primals, tangents):
          return x * primals[0], x * tangents[0]

        return g(z)

      return jax.vmap(f)(jnp.arange(3., dtype='float32')).sum()

    z = jnp.float32(1.)
    primals, tangents = jax.jvp(jax.jit(h), (z,), (jnp.float32(2.),))
    self.assertAllClose(primals, 3.)
    self.assertAllClose(tangents, 6.)
    self.assertAllClose(jax.grad(jax.jit(h))(z), 3.)

  def test_float0(self):
    scalar_float0 = jnp.zeros((), dtype=float0)
    @jax.custom_jvp
    def f(x, y):
      return x, y
    def f_jvp(primals, _):
      x, y = primals
      return (x, y), (2., jax.custom_derivatives.zero_from_primal(y))
    f.defjvp(f_jvp)

    primals = (2., 3)
    tangents = (np.ones(()), scalar_float0)
    expected_tangents = (2., scalar_float0)
    self.assertAllClose(api.jvp(f, primals, tangents),
                        (primals, expected_tangents))

  def test_float0_initial_style(self):
    scalar_float0 = jnp.zeros((), dtype=float0)
    @jax.custom_jvp
    def f(x, y):
      return x, y
    def f_jvp(primals, _):
      x, y = primals
      return (x, y), (2., jax.custom_derivatives.zero_from_primal(y))
    f.defjvp(f_jvp)

    def foo(x, y):
      out, _ = lax.scan(lambda c, _: (f(*c), None), (x, y), None, length=1)
      return out

    primals = (2., 3)
    tangents = (np.ones(()), scalar_float0)
    expected_tangents = (2., scalar_float0)

    self.assertAllClose(api.jvp(foo, primals, tangents),
                        (primals, expected_tangents))

  def test_remat(self):
    @jax.custom_jvp
    def f(x):
      return jnp.sin(x)
    def f_jvp(primals, tangents):
      x, = primals
      g, = tangents
      return f(x), 2 * jnp.cos(x) * g
    f.defjvp(f_jvp)

    @jax.remat
    def g(x):
      return f(f(x))

    ans = g(2.)
    expected = np.sin(np.sin(2.))
    self.assertAllClose(ans, expected, check_dtypes=False)

    ans = api.grad(g)(2.)
    expected = 4. * api.grad(lambda x: jnp.sin(jnp.sin(x)))(2.)
    self.assertAllClose(ans, expected, check_dtypes=False)

  def test_remat_higher_order(self):
    @jax.custom_jvp
    def f(x):
      return jnp.sin(x)
    def f_jvp(primals, tangents):
      x, = primals
      g, = tangents
      return f(x), 2 * jnp.cos(x) * g
    f.defjvp(f_jvp)

    def g(x):
      return f(f(x))

    ans = api.grad(api.grad(jax.checkpoint(g)))(2.)
    expected = api.grad(api.grad(g))(2.)
    self.assertAllClose(ans, expected, check_dtypes=False)

    ans = api.grad(jax.checkpoint(api.grad(g)))(2.)
    expected = api.grad(api.grad(g))(2.)
    self.assertAllClose(ans, expected, check_dtypes=False)

    ans = api.grad(api.grad(api.grad(jax.checkpoint(g))))(2.)
    expected = api.grad(api.grad(api.grad(g)))(2.)
    self.assertAllClose(ans, expected, check_dtypes=False)

  def test_initial_style_vmap_2(self):
    # This is like test_initial_style_vmap except the primal function closes
    # over an array constant.
    y = jnp.arange(1., 4.)

    @jax.custom_jvp
    def f(x):
      assert jnp.ndim(x) == 0
      return 3 * x * jnp.sum(y)
    def f_jvp(primals, tangents):
      x, = primals
      g, = tangents
      return f(x), 2 * g
    f.defjvp(f_jvp)

    def foo(x):
      out, _  = lax.scan(lambda c, _: (f(c), None), x, None, length=1)
      return out

    ans = api.grad(lambda x: api.vmap(foo)(x).sum())(jnp.ones(3))
    expected = 2. * jnp.ones(3)
    self.assertAllClose(ans, expected, check_dtypes=False)

    ans = api.grad(lambda x: api.vmap(api.jit(foo))(x).sum())(jnp.ones(3))
    expected = 2. * jnp.ones(3)
    self.assertAllClose(ans, expected, check_dtypes=False)

    ans = api.grad(lambda x: api.jit(api.vmap(foo))(x).sum())(jnp.ones(3))
    expected = 2. * jnp.ones(3)
    self.assertAllClose(ans, expected, check_dtypes=False)

    ans = api.grad(api.jit(lambda x: api.vmap(foo)(x).sum()))(jnp.ones(3))
    expected = 2. * jnp.ones(3)
    self.assertAllClose(ans, expected, check_dtypes=False)

    ans = api.jit(api.grad(lambda x: api.vmap(foo)(x).sum()))(jnp.ones(3))
    expected = 2. * jnp.ones(3)
    self.assertAllClose(ans, expected, check_dtypes=False)

  def test_custom_jvp_vmap_broadcasting_interaction(self):
    # https://github.com/jax-ml/jax/issues/6452
    def f2(y, z):
      v1 = z
      v2 = jnp.sum(y) + z
      return jnp.logaddexp(v1, v2)

    def f1(y, z):
      v = api.vmap(lambda _y: f2(_y, z))(y)
      return jnp.sum(v)

    y = jnp.ones((3, 2))
    f = lambda z: f1(y, z)
    z = 0.1
    val, g = api.value_and_grad(f)(z)
    self.assertEqual(val.shape, ())
    self.assertEqual(g.shape, ())

  def test_custom_jvp_vmap_broadcasting_interaction_2(self):
    # https://github.com/jax-ml/jax/issues/5849
    @jax.custom_jvp
    def transform(box, R):
      if jnp.isscalar(box) or box.size == 1:
        return R * box
      elif box.ndim == 2:
        return jnp.einsum('ij,j->i', box, R)
      raise ValueError()

    @transform.defjvp
    def transform_jvp(primals, tangents):
      box, R = primals
      dbox, dR = tangents
      return (transform(box, R), dR + transform(dbox, R))

    def periodic_general(box):
      def displacement_fn(Ra, Rb, **kwargs):
        _box = kwargs.get('box', box)
        return transform(_box, Ra - Rb)

      return displacement_fn

    N = 250

    scalar_box = 1.0
    displacement = periodic_general(scalar_box)

    key = jax.random.key(0)
    R = jax.random.uniform(key, (N, 2))

    def energy_fn(box):
      d = partial(displacement, box=box)
      d = api.vmap(api.vmap(d, (None, 0)), (0, None))
      return jnp.sum(d(R, R) ** 2)

    self.assertEqual(grad(energy_fn)(scalar_box).shape, ())

  def test_linear_transpose_of_vmap(self):
    @jax.custom_jvp
    def scale(x):
      return 2. * x
    scale.defjvp(lambda p, t: (scale(p[0]), scale(t[0])))

    xs = jnp.arange(3.)
    ct, = jax.linear_transpose(jax.vmap(scale), xs)(jnp.ones(3))
    self.assertAllClose(ct, 2. * jnp.ones(3))
    _, scale_lin = jax.linearize(jax.vmap(scale), xs)
    self.assertAllClose(scale_lin(jnp.ones(3)), 2. * jnp.ones(3))
    ct, = jax.linear_transpose(scale_lin, xs)(jnp.ones(3))
    self.assertAllClose(ct, 2. * jnp.ones(3))

  def test_custom_jvp_implicit_broadcasting(self):
    # https://github.com/jax-ml/jax/issues/6357
    if config.enable_x64.value:
      raise unittest.SkipTest("test only applies when x64 is disabled")

    @jax.custom_jvp
    def projection_unit_simplex(x: jax.Array) -> jax.Array:
      """Projection onto the unit simplex."""
      s = 1.0
      n_features = x.shape[0]
      u = jnp.sort(x)[::-1]
      cssv = jnp.cumsum(u) - s
      ind = jnp.arange(n_features, dtype=x.dtype) + 1
      cond = u - cssv / ind > 0
      idx = jnp.count_nonzero(cond)
      threshold = cssv[idx - 1] / idx.astype(x.dtype)
      return jax.nn.relu(x - threshold)


    @projection_unit_simplex.defjvp
    def projection_unit_simplex_jvp(primals, tangents):
      x, = primals
      x_dot, = tangents
      primal_out = projection_unit_simplex(x)
      supp = (primal_out > 0).astype(x_dot.dtype)
      card = jnp.count_nonzero(supp).astype(x_dot.dtype)
      tangent_out = supp * x_dot - (jnp.dot(supp, x_dot) / card) * supp
      return primal_out, tangent_out

    rng = self.rng()
    x = rng.rand(5).astype(np.float32)

    J_rev = jax.jacrev(projection_unit_simplex)(x)
    J_fwd = jax.jacfwd(projection_unit_simplex)(x)

    p = projection_unit_simplex(x)
    support = (p > 0).astype(jnp.float32)
    cardinality = jnp.count_nonzero(support).astype(support.dtype)
    J_true = jnp.diag(support) - jnp.outer(support, support) / cardinality
    self.assertAllClose(J_true, J_fwd)
    self.assertAllClose(J_true, J_rev)

    proj = jax.vmap(projection_unit_simplex)

    def fun(X):
      return jnp.sum(proj(X) ** 2)

    rng = self.rng()
    X = rng.rand(4, 5).astype(np.float32)
    U = rng.rand(4, 5)
    U /= np.sqrt(np.sum(U ** 2))
    U = U.astype(np.float32)

    eps = 1e-3
    dir_deriv_num = (fun(X + eps * U) - fun(X - eps * U)) / (2 * eps)
    dir_deriv = jnp.vdot(jax.grad(fun)(X), U)
    self.assertAllClose(dir_deriv, dir_deriv_num, atol=1e-3)

  def test_vmap_inside_defjvp(self):
    # https://github.com/jax-ml/jax/issues/3201
    seed = 47
    key = jax.random.key(seed)
    mat = jax.random.normal(key, (2, 3))

    @jax.custom_jvp
    def f(mat, aux):
      num_rows, num_cols = mat.shape
      return jnp.ones((num_rows, 1)) / num_cols

    @f.defjvp
    def f_jvp(primals, tangents):
      mat, aux = primals
      vec, _ = tangents
      output = f(*primals)
      num_rows, num_cols = mat.shape
      size = num_rows * num_cols
      # -----
      bd_mat = mat.reshape(1, 1, num_rows, num_cols)
      bd_mat = jnp.tile(bd_mat, reps=(num_rows, num_cols))
      bd_mat = bd_mat.reshape(size, num_rows, num_cols)
      # -----
      rowsum = jnp.sum(mat, axis=1, keepdims=True)
      colsum = jnp.sum(mat, axis=0, keepdims=True)
      bd_rowsum = jnp.tile(rowsum, reps=(1, num_rows))
      bd_colsum = jnp.tile(colsum, reps=(num_cols, 1))
      # -----
      bd_vec = vec.reshape(size, 1)
      # -----
      def operate(mx, val):
        buf = 0
        for i in range(2):
          buf = buf + jnp.matmul(mx, bd_colsum) / jnp.power(aux, i)
        buf = jnp.matmul(bd_rowsum, buf)
        return buf * val[None, :]
      # -----
      # Vertorizing will raise shape error
      bd_buf = jax.vmap(operate, in_axes=(0, 0), out_axes=0)(bd_mat, bd_vec)
      # -----
      bd_buf = bd_buf / aux
      jvp = jnp.sum(bd_buf, axis=0)
      jvp = jnp.mean(jvp, axis=1, keepdims=True)
      # -----
      # JVP ends successfully, but still raise an error
      return (output, jvp)

    jax.grad(lambda mat, aux: jnp.sum(f(mat, aux)))(mat, 0.5)  # doesn't crash

  def test_custom_jvp_unbroadcasting(self):
    # https://github.com/jax-ml/jax/issues/3056
    a = jnp.array([1., 1.])

    @jax.custom_jvp
    def f(x):
      return a * x

    @f.defjvp
    def f_jvp(primals, tangents):
      x, = primals
      dx, = tangents
      return a * x, a * dx

    shape = grad(lambda x: jnp.sum(f(x)))(jnp.array(1.)).shape
    self.assertEqual(shape, ())

  def test_maybe_perturbed_internal_helper_function(self):
    # This is a unit test for an internal API. We include it so as not to
    # regress https://github.com/jax-ml/jax/issues/9567. For an explanation of
    # this helper function, see https://github.com/jax-ml/jax/issues/6415.
    def f(x):
      def g(y, _):
        z = y * x
        self.assertTrue(custom_derivatives._maybe_perturbed(z))
        return y, None
      g(1, None)
      return lax.scan(g, 1, xs=None, length=1)[0]

    jax.jvp(f, (1.0,), (1.0,))  # assertions inside f

  def test_maybe_perturbed_int_regression(self):
    # see https://github.com/jax-ml/jax/discussions/9951

    @jax.jit
    def f():
      x = jnp.array(1)
      _, aux_args = custom_derivatives.closure_convert(lambda: x)
      self.assertEmpty(aux_args)
    f()

  def test_sinc_constant_function_batching(self):
    # https://github.com/jax-ml/jax/pull/10756
    batch_data = jnp.arange(15.).reshape(5, 3)

    @jax.vmap
    def f(x):
      return jax.lax.map(jnp.sinc, x)
    g = lambda param: f(param * batch_data).sum()

    @jax.vmap
    def f_ref(x):
      return jnp.stack([jnp.sinc(x_) for x_ in x])
    g_ref = lambda param: f_ref(param * batch_data).sum()

    grad     = jax.grad(g    )(0.1)  # doesn't crash
    grad_ref = jax.grad(g_ref)(0.1)
    self.assertAllClose(grad, grad_ref, check_dtypes=False)

  @parameterized.named_parameters(
      ('jit_vmap', True, True),
      ('jit', True, False),
      ('vmap', False, True),
      ('', False, False),
  )
  def test_symbolic_zero_custom_jvp(self, maybe_jit, maybe_vmap):
    def f(static_scalar, static_array, dyn_scalar, dyn_array):
      out1 = static_scalar + dyn_scalar
      out2 = static_array + dyn_array
      return out1, out2

    def _pack(x):
      return lax.broadcast(x, (1,))

    def _unpack(x):
      (x,) = x
      return x

    def _vmap(fun):
      def _fun(*args):
        args = jax.tree.map(_pack, args)
        out = jax.vmap(fun)(*args)
        out = jax.tree.map(_unpack, out)
        return out
      return _fun

    f = jax.custom_jvp(f)

    @partial(f.defjvp, symbolic_zeros=True)
    def f_jvp(primals, tangents):
      static_scalar, *_ = primals
      t_static, t_static_arr, t_dyn_scalar, t_dyn_array = tangents
      self.assertIs(type(t_static)    , jax.custom_derivatives.SymbolicZero)
      self.assertIs(type(t_static_arr), jax.custom_derivatives.SymbolicZero)
      self.assertEqual(t_static.shape, ())
      self.assertEqual(t_static_arr.shape, (2,))
      return f(*primals), (static_scalar + 90, t_dyn_array + 91)

    def g(dyn_scalar, dyn_array):
      if maybe_vmap:
        f_ = _vmap(f)
      else:
        f_ = f
      return f_(1., jnp.array([2., 3.]), dyn_scalar, dyn_array)

    def run(primal_ins, tangent_ins):
      return jax.jvp(g, primal_ins, tangent_ins)

    if maybe_jit:
      run = jax.jit(run)

    primal_ins = (4., jnp.array([5., 6.]))
    tangent_ins = (7., jnp.array([8., 9.]))
    primal_outs, tangent_outs = run(primal_ins, tangent_ins)
    primal_out1, primal_out2 = primal_outs
    tangent_out1, tangent_out2 = tangent_outs
    scalar_type = jax.Array if maybe_jit or maybe_vmap else float
    self.assertIsInstance(primal_out1, scalar_type)
    self.assertAllClose(primal_out1, 5.)
    self.assertIsInstance(tangent_out1, scalar_type)
    self.assertAllClose(tangent_out1, 91.)
    self.assertIsInstance(primal_out2, jax.Array)
    self.assertArraysAllClose(primal_out2, jnp.array([7., 9.]))
    self.assertIsInstance(tangent_out2, jax.Array)
    self.assertArraysAllClose(tangent_out2, jnp.array([99., 100.]))

  def test_symbolic_zero_custom_jvp_vmap_output(self):
    @jax.custom_jvp
    def f(x, y):
      return x * y

    @partial(f.defjvp, symbolic_zeros=True)
    def f_jvp(primals, tangents):
      x, y = primals
      x_dot, y_dot = tangents
      self.assertIs(type(y_dot), jax.custom_derivatives.SymbolicZero)
      return f(x, y), y_dot

    jax.grad(lambda x, y: jax.vmap(f)(x, y).sum())(jnp.ones(3), jnp.ones(3))

  def test_symbolic_zeros_memoization_caching(self):
    # Tests multiple zero patterns for partial_eval._memoize, and also tests
    # that we're okay with stores being occupied with equal values.

    @jax.custom_jvp
    def f(x, y):
      return x * y

    @partial(f.defjvp, symbolic_zeros=True)
    def f_jvp(primals, tangents):
      x, y = primals
      x_dot, y_dot = tangents
      return f(x, y), y_dot

    f_ = core.jaxpr_as_fun(jax.make_jaxpr(f)(2., 3.))
    _ = jax.linearize(f_, 2., 3.)
    _ = jax.linearize(lambda x: f_(x, 3.), 2.)  # don't crash!

  def test_symbolic_zeros_under_jit(self):
    # https://github.com/jax-ml/jax/issues/14833
    Zero = jax.custom_derivatives.SymbolicZero

    @jax.custom_jvp
    def f(x, y):
        return x * y

    @partial(f.defjvp, symbolic_zeros=True)
    def fjvp(primals, tangents):
        x, y = primals
        tx, ty = tangents
        assert type(tx) is not Zero or type(ty) is not Zero
        return f(x, y), (
            ty if type(tx) is Zero else
            tx if type(ty) is Zero else
            tx + ty)

    jax.jacfwd(jax.jit(f))(0.1, 0.2)  # don't crash

  def test_custom_jvp_functools_partial(self):
    def fun(x, y, a):
      return x + y * a

    fun_wrapped = functools.partial(fun, a = 0.1)

    def jvp_fn(primals, tangents):
      return jax.jvp(fun_wrapped, primals, tangents)

    fn = jax.custom_jvp(fun_wrapped)
    fn.defjvp(jvp_fn)

    self.assertEqual((1.0, 0.1), jax.grad(lambda args: fn(*args))((1.0, 2.0)))

  def test_run_rules_more_than_once(self):
    # https://github.com/jax-ml/jax/issues/16614

    @jax.custom_jvp
    def f(x, y):
      return x

    @partial(f.defjvp, symbolic_zeros=True)
    def f_jvp(primals, tangents):
      x, _ = primals
      x_dot, _ = tangents
      return x, x_dot

    def body(x_y, _):
      x, y = x_y
      return (f(x, y), x), None

    @jax.grad
    def g(x):
      (out, _), _ = lax.scan(body, (x, 1.), xs=None, length=2)
      return out

    g(1.)  # doesn't crash

  def test_dce(self):
    @jax.custom_jvp
    def f(x, y):
      return jnp.sin(x), x + jnp.cos(y)

    @f.defjvp
    def f_jvp(primals, tangents):
      x, y = primals
      dx, dy = tangents
      return f(x, y), (2.0 * jnp.cos(x) * dx, 1.5 * dx - 0.5 * jnp.sin(y) * dy)

    def check_jaxpr(jaxpr, used_outs, includes, excludes):
      dce_jaxpr, _ = pe.dce_jaxpr(jaxpr, used_outs)
      if not dce_jaxpr.eqns:
        assert not includes
        return
      call_jaxpr = dce_jaxpr.eqns[0].params["call_jaxpr"]
      for prim in includes:
        assert any(eqn.primitive == prim for eqn in call_jaxpr.eqns)
      for prim in excludes:
        assert all(eqn.primitive != prim for eqn in call_jaxpr.eqns)

    x, y = 0.1, -1.3
    jaxpr = jax.make_jaxpr(f)(x, y)
    check_jaxpr(jaxpr, [True, True], [lax.sin_p, lax.cos_p], [])
    check_jaxpr(jaxpr, [True, False], [lax.sin_p], [lax.cos_p])
    check_jaxpr(jaxpr, [False, True], [lax.cos_p], [lax.sin_p])
    check_jaxpr(jaxpr, [False, False], [], [lax.sin_p, lax.cos_p])

    def dce_jaxpr_as_fun(jaxpr, used_outs):
      jaxpr_, _ = pe.dce_jaxpr(jaxpr, used_outs)
      fun = core.jaxpr_as_fun(jaxpr_)
      return lambda *args: fun(*args)[0]

    f0 = dce_jaxpr_as_fun(jaxpr, [True, False])
    f1 = dce_jaxpr_as_fun(jaxpr, [False, True])
    self.assertAllClose(
        api.jvp(f0, (x, y), (1.0, 0.0)), (f0(x, y), 2.0 * jnp.cos(x)))
    self.assertAllClose(
        api.jvp(f0, (x, y), (0.0, 1.0)), (f0(x, y), 0.0))
    self.assertAllClose(
        api.jvp(f1, (x, y), (1.0, 0.0)), (f1(x, y), 1.5))
    self.assertAllClose(
        api.jvp(f1, (x, y), (0.0, 1.0)), (f1(x, y), -0.5 * jnp.sin(y)))

  def test_dce_symbolic_zeros(self):
    # https://github.com/jax-ml/jax/issues/31448
    @jax.custom_jvp
    def f(x):
      return x

    @partial(f.defjvp, symbolic_zeros=True)
    def f_jvp(primals, tangents):
      x, = primals
      tx, = tangents
      return f(x), tx

    @jax.jacfwd
    @jax.jacrev
    def f_wrapped(x):
        return jax.jit(f)((x, 3.))

    f_wrapped(jnp.zeros(2))  # doesn't crash

  def test_resolve_kwargs_error_message(self):
    @jax.custom_jvp
    def f(x, y, *, z=None):
      return jnp.sin(x), x + jnp.cos(y)

    @f.defjvp
    def f_jvp(primals, tangents):
      self.fail("should not be executed")

    with self.assertRaisesRegex(
        TypeError,
        r"The input arguments to the custom_jvp-decorated function f(.*)\n"
        r"missing a required argument: 'y'"
    ):
      f(0.5)

    with self.assertRaisesRegex(
        TypeError,
        r"The input arguments to the custom_jvp-decorated function f(.*)\n"
        "The following keyword arguments could not be resolved to positions: z"
    ):
      f(0.5, 0.1, z=1.0)

  def test_symbolic_zero_custom_jvp_vmap_doesnt_instantiate(self):
    @jax.custom_jvp
    def f(x, y):
      return y

    def f_jvp(primals, tangents):
      (_x, y), (_x_dot, y_dot) = primals, tangents
      assert type(y_dot) is jax.custom_derivatives.SymbolicZero
      return y, y_dot

    f.defjvp(f_jvp, symbolic_zeros=True)

    def g(x):
      return f(x, f(x, 1.))

    jax.jvp(jax.vmap(g), (jnp.ones(3),), (jnp.ones(3),))  # don't crash

  def test_symbolic_zero_under_vmap_of_jit(self):
    # https://github.com/jax-ml/jax/issues/28144
    @jax.custom_jvp
    def f(x):
        return x + 1

    @f.defjvp
    def f_jvp(x, t):
        (x,) = x
        (t,) = t
        z = jax.custom_derivatives.zero_from_primal(x, symbolic_zeros=True)
        return f(x), z

    x = jnp.arange(3.0)
    jax.jvp(jax.vmap(jax.jit(f)), (x,), (x,))  # doesn't crash

  def test_zero_cotangents_stay_symbolic(self):
    @jax.custom_jvp
    def f(x):
      return x, jnp.sqrt(x)
    f.defjvp(lambda p, t: (f(*p), (t[0], t[0] / (2 * jnp.sqrt(p[0])))))
    self.assertAllClose(jax.grad(lambda x: f(x)[0])(0.), 1.)

    @jax.custom_jvp
    def g(x, y):
      return x, y
    g.defjvp(lambda p, t: (g(*p), t))
    self.assertAllClose(jax.grad(lambda x: g(x, jnp.sqrt(x))[0])(0.), 1.)

    @jax.custom_jvp
    def h(x, y):
      return x, y
    h.defjvp(lambda p, t: (h(*p), h(*t)))
    self.assertAllClose(jax.grad(lambda x: h(x, jnp.sqrt(x))[0])(0.), 1.)

  def test_zero_cotangent_for_custom_pytree_input(self):
    @jax.tree_util.register_pytree_node_class
    class CheckingNode:
      def __init__(self, x):
        self.x = x
        _ = self.x.shape

      def tree_flatten(self):
        return (self.x,), None

      @classmethod
      def tree_unflatten(cls, _, children):
        return cls(*children)

    @jax.custom_jvp
    def f(node, y):
      return node.x * 2., y * 3.
    f.defjvp(lambda p, t: (f(*p), (t[0].x * 2., t[1] * 3.)))

    g_node, g_y = jax.grad(lambda n, y: f(n, y)[1], argnums=(0, 1))(
        CheckingNode(jnp.array(1.)), 1.)
    self.assertAllClose(g_node.x, 0.)
    self.assertAllClose(g_y, 3.)

  def test_pretty_print(self):
    @jax.custom_jvp
    def f(x):
      return x + 1

    @f.defjvp
    def f_jvp(primals, tangents):
      return f(*primals), tangents[0]

    x = jnp.array([4.2], dtype=jnp.float32)
    jaxpr = jax.make_jaxpr(f)(x)
    actual = jaxpr.pretty_print(use_color=False)
    expected = textwrap.dedent(
        """
        { lambda ; a:f32[1]. let
            b:f32[1] = custom_jvp_call[
              name=f
              call_jaxpr={ lambda ; c:f32[1]. let d:f32[1] = add c 1.0:f32[] in (d,) }
              jvp=f_jvp
              symbolic_zeros=False
            ] a
          in (b,) }
        """).strip()
    self.assertEqual(actual, expected)

  def test_custom_jvp_transpose_vjp3(self):
    @jax.custom_jvp
    def div(x, y):
      return x / y
    @div.defjvp
    def sin_jvp(primals, tangents):
      (x, y), (x_dot, y_dot) = primals, tangents
      del y_dot  # ignore lol
      return div(x, y), div(x_dot, y)
    _, f_vjp = api.vjp(lambda x: div(x, 2.), 1.)
    ans, = f_vjp(1.)
    self.assertAllClose(ans, 1./2, check_dtypes=False)

  def test_ensure_compile_time_eval(self):
    @jax.custom_jvp
    def f(x):
      assert x == 0.  # concrete!
      return x
    @f.defjvp
    def f_jvp(primals, tangents):
      (x,), (_x_dot,) = primals, tangents
      assert x == 0.  # concrete!

    @jax.jit
    def g():
      with jax.ensure_compile_time_eval():
        return f(0.)

    g()  # don't crash

    # TODO(mattjj): do we want to support autodiff here too?
    # def h(x):
    #   @jax.jit
    #   def hh():
    #     with jax.ensure_compile_time_eval():
    #       return f(x)
    #   return hh()

    # jax.grad(h)(0.)  # don't crash

  def test_higher_order_in_scan(self):
    @jax.custom_jvp
    def g(theta, c):
      return jnp.sin(theta * c)

    @g.defjvp
    def g_jvp(primals, tangents):
      (theta, c), (theta_dot, _) = primals, tangents
      y = g(theta, c)
      return y, 2 * c * y * theta_dot

    c = jnp.array([0.3, 0.7, 1.1, 1.5])

    def f(theta):
      _, y = lax.scan(lambda _, ci: (None, g(theta, ci)), None, c)
      return jnp.sum(y)

    theta = 0.9
    expected = jnp.sum(4 * c ** 2 * jnp.sin(theta * c))
    rev_over_fwd = lambda f: jax.grad(lambda t: jax.jvp(f, (t,), (1.,))[1])
    for d2 in [lambda f: jax.jacfwd(jax.grad(f)),
               lambda f: jax.grad(jax.grad(f)),
               rev_over_fwd,
               lambda f: jax.jacfwd(jax.jacfwd(f))]:
      self.assertAllClose(d2(f)(theta), expected, check_dtypes=False)
      self.assertAllClose(d2(jax.checkpoint(f))(theta), expected,
                          check_dtypes=False)

  def test_value_and_grad_runs_primal_once(self):
    @jax.custom_jvp
    def f(x):
      return jnp.sin(x)

    @f.defjvp
    def f_jvp(primals, tangents):
      (x,), (x_dot,) = primals, tangents
      return f(x), jnp.cos(x) * x_dot

    jaxpr = jax.make_jaxpr(jax.value_and_grad(f))(1.).jaxpr
    self.assertEqual(jaxpr_util.primitives(pe.lower_jaxpr2(jaxpr))['sin'], 1)
    value, grad = jax.jit(jax.value_and_grad(f))(1.)
    self.assertAllClose((value, grad), (jnp.sin(1.), jnp.cos(1.)))

  def test_grad_jit_reading_local_ref(self):
    @jax.custom_jvp
    def h(x):
      return x
    h.defjvp(lambda p, t: (h(p[0]), t[0]))

    @jax.jit
    def f(x):
      ref = jax.new_ref(0.)
      return h(ref[...])

    g = lambda x: f(x) + jnp.sin(x)
    self.assertAllClose(jax.grad(f)(1.), 0., check_dtypes=False)
    self.assertAllClose(jax.jit(jax.grad(f))(1.), 0., check_dtypes=False)
    self.assertAllClose(jax.grad(g)(1.), jnp.cos(1.), check_dtypes=False)
    self.assertAllClose(jax.jit(jax.grad(g))(1.), jnp.cos(1.),
                        check_dtypes=False)
    self.assertAllClose(jax.grad(jax.remat(g))(1.), jnp.cos(1.),
                        check_dtypes=False)

  def test_eager_custom_jvp_python_scalar_output(self):
    @partial(jax.custom_jvp, nondiff_argnums=(0,))
    def f(n, x):
      return n + 1
    f.defjvp(lambda n, p, t: (f(n, *p), t[0]))
    out = f(1, 2.)
    self.assertIs(type(out), int)
    self.assertEqual(out, 2)
    traced_out = jax.jit(lambda: 2).trace()()
    self.assertIs(type(traced_out), int)
    self.assertEqual(traced_out, 2)

  def test_validating_custom_pytree_node(self):
    c = jnp.float32(2.0)

    @jax.custom_jvp
    def f(node, y):
      return CheckingNode(node.a * y + c, jnp.sin(node.b))

    @f.defjvp
    def f_jvp(primals, tangents):
      node, y = primals
      node_dot, y_dot = tangents
      out = f(node, y)
      out_dot = CheckingNode(node_dot.a * y + node.a * y_dot,
                             jnp.cos(node.b) * node_dot.b)
      return out, out_dot

    node = CheckingNode(jnp.float32(3.0), jnp.float32(1.0))
    y = jnp.float32(4.0)
    ys = jnp.arange(3, dtype=jnp.float32)

    out = f(node, y)
    self.assertAllClose(out.a, 14.0, check_dtypes=False)
    self.assertAllClose(out.b, jnp.sin(1.0), check_dtypes=False)
    out_jit = jax.jit(f)(node, y)
    self.assertAllClose((out_jit.a, out_jit.b), (out.a, out.b))
    out_vmap = jax.vmap(f, in_axes=(None, 0))(node, ys)
    self.assertAllClose(out_vmap.a, 3.0 * ys + 2.0, check_dtypes=False)

    # jvp wrt y only (node gets zero tangent)
    _, t_out = jax.jvp(lambda y_: f(node, y_), (y,), (jnp.float32(1.0),))
    self.assertAllClose((t_out.a, t_out.b), (3.0, 0.0), check_dtypes=False)

    # grad wrt y of .a only (node gets zero tangent, .b gets zero cotangent)
    loss_y = lambda n, y_: f(n, y_).a
    self.assertAllClose(jax.grad(loss_y, argnums=1)(node, y), 3.0,
                        check_dtypes=False)
    self.assertAllClose(jax.jit(jax.grad(loss_y, argnums=1))(node, y), 3.0,
                        check_dtypes=False)
    g_node, g_y = jax.grad(loss_y, argnums=(0, 1))(node, y)
    self.assertAllClose((g_node.a, g_node.b, g_y), (4.0, 0.0, 3.0),
                        check_dtypes=False)
    self.assertAllClose(
        jax.vmap(jax.grad(loss_y, argnums=1), in_axes=(None, 0))(node, ys),
        3.0 * jnp.ones(3), check_dtypes=False)
    _, f_lin = jax.linearize(lambda y_: f(node, y_).a, y)
    self.assertAllClose(f_lin(jnp.float32(1.0)), 3.0, check_dtypes=False)

  def test_validating_custom_pytree_node_nondiff_symbolic_zeros(self):
    @partial(jax.custom_jvp, nondiff_argnums=(0, 2))
    def f(scale, node, unhashable, y):
      return CheckingNode(scale * node.a * y, unhashable[0] * node.b)

    @partial(f.defjvp, symbolic_zeros=True)
    def f_jvp(scale, unhashable, primals, tangents):
      node, y = primals
      node_dot, y_dot = tangents
      self.assertIsInstance(node_dot, CheckingNode)
      out = f(scale, node, unhashable, y)
      y_dot = 0. if type(y_dot) is custom_derivatives.SymbolicZero else y_dot
      out_dot = CheckingNode(scale * (node_dot.a * y + node.a * y_dot),
                             unhashable[0] * node_dot.b)
      return out, out_dot

    node = CheckingNode(jnp.float32(3.0), jnp.float32(1.0))
    y = jnp.float32(4.0)
    unhashable = [5.0]
    loss = lambda n, y_: f(2.0, n, unhashable, y_).a + f(
        2.0, n, unhashable, y_).b
    g_node, g_y = jax.grad(loss, argnums=(0, 1))(node, y)
    self.assertAllClose((g_node.a, g_node.b, g_y), (8.0, 5.0, 6.0),
                        check_dtypes=False)
    g_node = jax.grad(loss)(node, y)  # y gets a symbolic zero tangent
    self.assertAllClose((g_node.a, g_node.b), (8.0, 5.0), check_dtypes=False)
    g_node = jax.jit(jax.grad(loss))(node, y)
    self.assertAllClose((g_node.a, g_node.b), (8.0, 5.0), check_dtypes=False)


@jtu.with_config(jax_custom_vjp3=False)
class CustomVJPTest(jtu.JaxTestCase):

  def test_basic(self):
    @jax.custom_vjp
    def f(x):
      return jnp.sin(x)
    def f_fwd(x):
      return f(x), jnp.cos(x)
    def f_rev(cos_x, g):
      return (2 * cos_x * g,)
    f.defvjp(f_fwd, f_rev)

    x = 3.
    self.assertAllClose(f(x), jnp.sin(x))
    self.assertAllClose(api.grad(f)(x), 2 * jnp.cos(x))
    self.assertAllClose(api.value_and_grad(f)(x),
                        (jnp.sin(x), 2 * jnp.cos(x)))

  def test_fun_attribute(self):
    def f(x):
      return x
    g = jax.custom_vjp(f)
    self.assertIsInstance(g, jax.custom_vjp)
    self.assertIs(g.fun, f)

  def test_invariance(self):
    @jax.custom_vjp
    def f(x):
      return jnp.cos(2 * x) / 2.
    def f_fwd(x):
      return (f(x), x)
    def f_rev(x, g):
      return (g * 3,)
    f.defvjp(f_fwd, f_rev)
    def f2(x):
      y, _ = api.value_and_grad(f)(x)
      return y
    def f3(x):
      y, _ = api.value_and_grad(f2)(x)
      return y
    x = 1.
    self.assertAllClose(f(x), f2(x), check_dtypes=False)
    self.assertAllClose(f(x), f3(x), check_dtypes=False)
    self.assertAllClose(api.grad(f)(x), api.grad(f2)(x),
                        check_dtypes=False)
    self.assertAllClose(api.grad(f)(x), api.grad(f3)(x),
                        check_dtypes=False)

  def test_deepcopy(self):
    with config.custom_vjp3(False):
      @jax.custom_vjp
      def f(x):
        return jnp.sin(x)
      f.defvjp(lambda x: (jnp.sin(x), jnp.cos(x)),
               lambda cos_x, g: (cos_x * g,))
    g = copy.deepcopy(f)  # doesn't crash
    self.assertAllClose(jax.grad(g)(1.), jnp.cos(1.))

  def test_python_control_flow(self):
    @jax.custom_vjp
    def f(x):
      if x > 0:
        return jnp.sin(x)
      else:
        return jnp.cos(x)
    def f_fwd(x):
      if x > 0:
        return f(x), x
      else:
        return f(x), x
    def f_rev(x, g):
      if x > 0:
        return (2 * g,)
      else:
        return (3 * g,)
    f.defvjp(f_fwd, f_rev)
    x = 2.
    self.assertAllClose(f(x), jnp.sin(x))
    self.assertAllClose(f(-x), jnp.cos(-x))
    self.assertAllClose(api.value_and_grad(f)(x), (jnp.sin(x), 2.),
                        check_dtypes=False)
    self.assertAllClose(api.value_and_grad(f)(-x), (jnp.cos(-x), 3.),
                        check_dtypes=False)

  def test_python_control_flow_bwd(self):
    @jax.custom_vjp
    def f(x):
      return jax.lax.cond(x > 0, jnp.sin, jnp.cos, x)  # no primal control flow
    def f_fwd(x):
      if x > 0:
        return jnp.sin(x), x
      else:
        return jnp.cos(x), x
    def f_rev(x, g):
      if x > 0:
        return (2 * g,)
      else:
        return (3 * g,)
    f.defvjp(f_fwd, f_rev)
    x = 2.
    self.assertAllClose(f(x), jnp.sin(x))
    self.assertAllClose(f(-x), jnp.cos(-x))
    self.assertAllClose(api.value_and_grad(f)(x), (jnp.sin(x), 2.),
                        check_dtypes=False)
    self.assertAllClose(api.value_and_grad(f)(-x), (jnp.cos(-x), 3.),
                        check_dtypes=False)

  def test_vmap(self):
    @jax.custom_vjp
    def f(x):
      assert jnp.ndim(x) == 0
      return jnp.sin(x)
    def f_fwd(x):
      assert jnp.ndim(x) == 0
      return f(x), jnp.cos(x)
    def f_rev(cos_x, g):
      return (2 * cos_x * g,)
    f.defvjp(f_fwd, f_rev)

    x = jnp.arange(3.)
    xx = jnp.arange(6.).reshape(2, 3)

    # vmap of f
    self.assertAllClose(api.vmap(f)(x), jnp.sin(x))
    self.assertAllClose(api.vmap(api.vmap(f))(xx), jnp.sin(xx))

    # vmap of grad of f
    self.assertAllClose(api.vmap(api.grad(f))(x), 2 * jnp.cos(x))
    self.assertAllClose(api.vmap(api.value_and_grad(f))(x),
                        (jnp.sin(x), 2 * jnp.cos(x)))
    self.assertAllClose(api.vmap(api.vmap(api.grad(f)))(xx), 2 * jnp.cos(xx))
    self.assertAllClose(api.vmap(api.vmap(api.value_and_grad(f)))(xx),
                        (jnp.sin(xx), 2 * jnp.cos(xx)))

    # grad of vmap of f
    self.assertAllClose(api.grad(lambda x: api.vmap(f)(x).sum())(x),
                        2 * jnp.cos(x))
    self.assertAllClose(api.grad(lambda x: api.vmap(api.vmap(f))(x).sum())(xx),
                        2 * jnp.cos(xx))

    # vmap of grad of vmap of f
    self.assertAllClose(api.vmap(api.grad(lambda x: api.vmap(f)(x).sum()))(xx),
                        2 * jnp.cos(xx))

  def test_jit(self):
    @jax.custom_vjp
    def f(x):
      return jnp.sin(x)
    def f_fwd(x):
      return f(x), jnp.cos(x)
    def f_rev(cos_x, g):
      return (2 * cos_x * g,)
    f.defvjp(f_fwd, f_rev)

    x = 3.

    # jit
    self.assertAllClose(api.jit(f)(x), jnp.sin(x))
    self.assertAllClose(api.jit(api.jit(f))(x), jnp.sin(x))

    # jit of grad
    self.assertAllClose(api.jit(api.grad(f))(x), 2 * jnp.cos(x),
                        check_dtypes=False)

    # grad of jit
    self.assertAllClose(api.grad(api.jit(f))(x), 2 * jnp.cos(x),
                        check_dtypes=False)

  def test_pytrees(self):
    @jax.custom_vjp
    def f(x):
      return {'b': jnp.sin(x['a'])}
    def f_fwd(x):
      return f(x), {'r': jnp.cos(x['a'])}
    def f_bwd(res, g):
      cos_x = res['r']
      return ({'a': 2 * cos_x * g['b']},)
    f.defvjp(f_fwd, f_bwd)
    x = {'a': 3.}
    self.assertAllClose(f(x)['b'], jnp.sin(x['a']))
    self.assertAllClose(api.grad(lambda x: f(x)['b'])(x),
                        {'a': 2 * jnp.cos(x['a'])})

  def test_jvp_error(self):
    @jax.custom_vjp
    def f(x):
      return jnp.sin(x)
    def f_fwd(x):
      return f(x), jnp.cos(x)
    def f_rev(cos_x, g):
      return (2 * cos_x * g,)
    f.defvjp(f_fwd, f_rev)

    self.assertRaisesRegex(
        TypeError,
        r"can't apply forward-mode autodiff \(jvp\) to a custom_vjp function.",
        lambda: api.jvp(f, (3.,), (1.,)))
    self.assertRaisesRegex(
        TypeError,
        r"can't apply forward-mode autodiff \(jvp\) to a custom_vjp function.",
        lambda: api.jvp(api.vmap(f), (jnp.arange(3.),), (jnp.ones(3),)))
    self.assertRaisesRegex(
        TypeError,
        r"can't apply forward-mode autodiff \(jvp\) to a custom_vjp function.",
        lambda: api.jvp(jit(f), (3.,), (1.,)))

  def test_jvp_error_symbolic_zeros(self):
    @jax.custom_vjp
    def f(x):
      return jnp.sin(x)
    def f_fwd(x):
      return f(x.value), jnp.cos(x.value)
    def f_rev(cos_x, g):
      return (2 * cos_x * g,)
    f.defvjp(f_fwd, f_rev, symbolic_zeros=True)

    self.assertRaisesRegex(
        TypeError,
        r"can't apply forward-mode autodiff \(jvp\) to a custom_vjp function.",
        lambda: api.jvp(f, (3.,), (1.,)))

  def test_kwargs(self):
    # from https://github.com/jax-ml/jax/issues/1938
    @jax.custom_vjp
    def my_fun(x, y, c=1.):
      return c * (x + y)
    my_fun.defvjp(lambda x, y, c=1.: (my_fun(c, y, c), None),
                  lambda _, g: (g, g, g))
    f = lambda x, y: jnp.square(my_fun(x, y, c=2.)).sum()
    f(10., 5.)  # doesn't crash
    api.grad(f)(10., 5.)  # doesn't crash

  def test_initial_style(self):
    @jax.custom_vjp
    def f(x):
      return jnp.sin(x)
    def f_fwd(x):
      return f(x), jnp.cos(x)
    def f_rev(cos_x, g):
      return (2 * cos_x * g,)
    f.defvjp(f_fwd, f_rev)

    def foo(x):
      out, _  = lax.scan(lambda c, _: (f(c), None), x, None, length=1)
      return out

    ans = api.grad(foo)(3.)
    expected = 2. * jnp.cos(3.)
    self.assertAllClose(ans, expected, check_dtypes=False)

    ans = api.grad(api.grad(foo))(3.)
    expected = -2. * jnp.sin(3.)
    self.assertAllClose(ans, expected)

  def test_initial_style_vmap(self):
    @jax.custom_vjp
    def f(x):
      assert jnp.ndim(x) == 0
      return 3 * x
    def f_fwd(x):
      return f(x), jnp.cos(x)
    def f_rev(cos_x, g):
      return (2 * cos_x * g,)
    f.defvjp(f_fwd, f_rev)

    def foo(x):
      out, _  = lax.scan(lambda c, _: (f(c), None), x, None, length=1)
      return out

    ans = api.vmap(foo)(jnp.arange(3.))
    expected = 3. * jnp.arange(3.)
    self.assertAllClose(ans, expected, check_dtypes=False)

    ans = api.grad(lambda x: api.vmap(foo)(x).sum())(jnp.arange(3.))
    expected = 2. * jnp.cos(jnp.arange(3.))
    self.assertAllClose(ans, expected, check_dtypes=False)

  def test_nondiff_argnums(self):
    @partial(jax.custom_vjp, nondiff_argnums=(0,))
    def app(f, x):
      return f(x)
    def app_fwd(f, x):
      return app(f, x), jnp.cos(x)
    def app_rev(f, cos_x, g):
      return (cos_x * g,)
    app.defvjp(app_fwd, app_rev)

    ans = app(lambda x: 2 * x, 1)
    expected = 2
    self.assertAllClose(ans, expected, check_dtypes=False)

    ans = api.value_and_grad(lambda x: app(lambda y: 2 * y, x))(1.)
    expected = (2., jnp.cos(1.))
    self.assertAllClose(ans, expected, check_dtypes=False)

  def test_nondiff_argnames(self):
    @partial(jax.custom_vjp, nondiff_argnames=('f',))
    def app(f, x):
      return f(x)
    def app_fwd(f, x):
      return app(f, x), jnp.cos(x)
    def app_rev(f, cos_x, g):
      return (cos_x * g,)
    app.defvjp(app_fwd, app_rev)

    ans = app(lambda x: 2 * x, 1)
    expected = 2
    self.assertAllClose(ans, expected, check_dtypes=False)

    ans = api.value_and_grad(lambda x: app(lambda y: 2 * y, x))(1.)
    expected = (2., jnp.cos(1.))
    self.assertAllClose(ans, expected, check_dtypes=False)

  def test_nondiff_argnums_unhashable(self):
    @partial(jax.custom_vjp, nondiff_argnums=(0,))
    def f(lst, x):
      return lst[0] * jnp.sin(x)
    def f_fwd(lst, x):
      return f(lst, x), jnp.cos(x)
    def f_bwd(lst, cos_x, g):
      return (lst[0] * cos_x * g,)
    f.defvjp(f_fwd, f_bwd)

    lst = [2.]  # unhashable

    ans = f(lst, 3.)
    expected = 2. * jnp.sin(3.)
    self.assertAllClose(ans, expected, check_dtypes=False)

    ans = api.grad(f, argnums=1)(lst, 3.)
    expected = 2. * jnp.cos(3.)
    self.assertAllClose(ans, expected, check_dtypes=False)

    ans = jax.jit(lambda x: api.grad(f, argnums=1)(lst, x))(3.)
    self.assertAllClose(ans, expected, check_dtypes=False)

    ans = jax.vmap(api.grad(lambda x: f(lst, x)))(jnp.arange(3.))
    expected = 2. * jnp.cos(jnp.arange(3.))
    self.assertAllClose(ans, expected, check_dtypes=False)

  def test_nondiff_argnums_argnames(self):
    @partial(jax.custom_vjp, nondiff_argnums=(0,), nondiff_argnames=('g',))
    def app(f, g, x):
      return f(x) + g(x)
    def app_fwd(f, g, x):
      return app(f, g, x), jnp.cos(x)
    def app_rev(f, g, cos_x, v):
      return (cos_x * v,)
    app.defvjp(app_fwd, app_rev)

    f = lambda x: 2 * x
    g = lambda x: 2 * x
    ans = app(f, g, 1)
    expected = 4
    self.assertAllClose(ans, expected, check_dtypes=False)

    ans = api.value_and_grad(lambda x: app(f, g, x))(1.)
    expected = (4., jnp.cos(1.))
    self.assertAllClose(ans, expected, check_dtypes=False)

  def test_closed_over_jit_tracer(self):
    # Like test_nondiff_arg_jit_tracer, but closing over the jit tracer: the
    # fwd rule is traced only when the jitted function is differentiated, after
    # the jit trace has ended. That's an error, unlike differentiating inside.
    def outer(x):
      @jax.custom_vjp
      def f(y):
        return x * y
      def f_fwd(y):
        return f(y), jnp.cos(y)
      def f_rev(cos_y, g):
        return (cos_y * g,)
      f.defvjp(f_fwd, f_rev)
      return f

    @jit
    def g(x, y):
      return outer(x)(y)

    self.assertAllClose(g(2., 3.), 6., check_dtypes=False)
    self.assertAllClose(jit(api.grad(lambda x, y: outer(x)(y), 1))(2., 3.),
                        jnp.cos(3.), check_dtypes=False)
    with self.assertRaisesRegex(UnexpectedTracerError, "custom_vjp"):
      api.grad(g, 1)(2., 3.)

    @jax.custom_gradient
    def take(xs, i):
      return xs[i], lambda g: (jnp.zeros_like(xs).at[i].set(g), None)
    take2 = lambda xs, i: jax.custom_gradient(
        lambda xs: (xs[i], lambda g: (jnp.zeros_like(xs).at[i].set(g),)))(xs)
    xs, i = jnp.arange(3.), jnp.int32(1)
    self.assertAllClose(api.grad(jit(take))(xs, i), jnp.array([0., 1., 0.]),
                        check_dtypes=False)
    with self.assertRaisesRegex(UnexpectedTracerError, "custom_"):
      api.grad(jit(take2))(xs, i)

  def test_closed_over_vmap_tracer(self):
    def outer(x):
      @jax.custom_vjp
      def f(y):
        return x * y
      def f_fwd(y):
        return f(y), jnp.cos(y)
      def f_rev(cos_y, g):
        return (cos_y * g,)
      f.defvjp(f_fwd, f_rev)
      return f

    @api.vmap
    def g(x):
      return outer(x)(3.)

    ans = g(np.arange(3.))
    expected = np.arange(3.) * 3
    self.assertAllClose(ans, expected, check_dtypes=False)

  def test_closed_over_tracer3(self):
    def outer(x):
      @jax.custom_vjp
      def f(y):
        return x * y
      def f_fwd(y):
        return f(y), (x, jnp.cos(y))
      def f_rev(res, g):
        x, cos_y = res
        return (cos_y * g * x,)
      f.defvjp(f_fwd, f_rev)
      return api.grad(f)

    @api.vmap
    def g(x):
      return outer(x)(3.)

    ans = g(np.arange(3.))
    expected = np.cos(3.) * np.arange(3.)
    self.assertAllClose(ans, expected, check_dtypes=False)

  def test_nondiff_arg_tracer_error(self):
    # This is similar to the old (now skipped) test_nondiff_arg_tracer, except
    # we're testing for the error message that usage pattern now raises.

    @partial(jax.custom_vjp, nondiff_argnums=(0,))
    def f(x, y):
      return x * y
    def f_fwd(x, y):
      return f(x, y), jnp.cos(y)
    def f_rev(x, cos_y, g):
      return (cos_y * g,)
    f.defvjp(f_fwd, f_rev)

    @jit
    def g(x, y):
      return f(x, y)

    with self.assertRaisesRegex(UnexpectedTracerError, "custom_vjp"):
      _ = g(2, 3.)
    with self.assertRaisesRegex(UnexpectedTracerError, "custom_vjp"):
      _ = api.grad(g, 1)(2., 3.)

  def test_nondiff_arg_nested_tracer_error(self):
    # Like test_nondiff_arg_tracer_error, but with the tracer hidden inside a
    # container in the nondiff_argnums slot.
    @partial(jax.custom_vjp, nondiff_argnums=(0,))
    def f(xs, y):
      return xs[0] * y
    def f_fwd(xs, y):
      return f(xs, y), jnp.cos(y)
    def f_rev(xs, cos_y, g):
      return (cos_y * g,)
    f.defvjp(f_fwd, f_rev)

    @jit
    def g(x, y):
      return f((x,), y)

    with self.assertRaisesRegex(UnexpectedTracerError, "custom_vjp"):
      _ = g(2., 3.)
    with self.assertRaisesRegex(UnexpectedTracerError, "custom_vjp"):
      _ = api.grad(g, 1)(2., 3.)

  def test_vmap_axes(self):
    raise unittest.SkipTest("TODO")  # TODO(mattjj): write test

  def test_pmap(self):
    raise unittest.SkipTest("TODO")  # TODO(mattjj): write test

  def test_missing_vjp_rule_error(self):
    @jax.custom_vjp
    def foo(x):
      return x ** 2

    self.assertRaisesRegex(
        AttributeError,
        r"No VJP defined for custom_vjp function foo using defvjp.",
        lambda: foo(2))
    self.assertRaisesRegex(
        AttributeError,
        r"No VJP defined for custom_vjp function foo using defvjp.",
        lambda: api.grad(foo)(2.))

  def test_vjp_rule_inconsistent_pytree_structures_error(self):
    @jax.custom_vjp
    def f(x):
      return x

    def foo_fwd(x):
      return x, None

    def foo_bwd(_, g):
      return (g, g)

    f.defvjp(foo_fwd, foo_bwd)

    f(2)  # doesn't crash
    with self.assertRaisesRegex(Exception, "Custom VJP bwd rule .*must produce"):
      api.grad(f)(2.)

  def test_vjp_bwd_returns_non_tuple_error(self):
    @jax.custom_vjp
    def f(x):
      return x

    def foo_fwd(x):
      return x, None

    def foo_bwd(_, g):
      return 2. * g  # Should be a tuple

    f.defvjp(foo_fwd, foo_bwd)
    with self.assertRaisesRegex(TypeError, "Custom VJP bwd rule .* must produce a tuple"):
      api.grad(f)(3.)

  def test_fwd_rule_primal_out_type_doesnt_match_primal_error_message(self):
    # https://github.com/lucidrains/flash-attention-jax/issues/7

    def scan_apply(f, x):
      y, _ = jax.lax.scan(lambda x, _: (f(x), None), x, None, length=1)
      return y

    @jax.custom_vjp
    def f(x):
      return x

    def f_fwd(x):
      return (x, x), None

    def f_bwd(_, y_bar):
      return (y_bar,)

    f.defvjp(f_fwd, f_bwd)

    self.assertRaisesRegex(
        TypeError,
        "Custom VJP fwd rule f_fwd for function f must produce a pair ",
        lambda: jax.grad(lambda x: scan_apply(f, x))(jnp.float32(1.)))

    def f_fwd2(x):
      return jnp.zeros((3, *x.shape), x.dtype), None

    def f_bwd2(_, y_bar):
      return (y_bar,)

    f.defvjp(f_fwd2, f_bwd2)

    self.assertRaisesRegex(
        TypeError,
        re.escape(
            "Custom VJP fwd rule f_fwd2 for function f must produce a pair "
            "(list or tuple of length two) where the first element represents "
            "the primal output (equal to the output of the "
            "custom_vjp-decorated function f) and the second element "
            "represents residuals (i.e. values stored from the forward "
            "pass for use on the backward pass), but instead the fwd rule "
            "output's first element had shapes/dtypes of:\n"
            "    float32[3]\n"
            "while the custom_vjp-decorated function f had output "
            "shapes/dtypes of:\n"
            "    float32[]"
        ),
        lambda: jax.grad(lambda x: scan_apply(f, x))(jnp.float32(1.)))

  def test_issue2511(self):
    arr = jnp.ones((5, 2, 2))
    foo = lambda x: api.vmap(jnp.linalg.det, (0,))(x)
    api.jit(foo)(arr)  # doesn't crash

  def test_lowering_out_of_traces(self):
    # https://github.com/jax-ml/jax/issues/2578

    class F(collections.namedtuple("F", ["a"])):
      def __call__(self, x):
        return jax.nn.relu(self.a) * x

    @jax.jit
    def g(f, x):
      return f(x)

    jax.grad(g, argnums=(1,))(F(2.0), 0.)  # doesn't crash

  def test_clip_gradient(self):
    # https://github.com/jax-ml/jax/issues/2784
    @jax.custom_vjp
    def _clip_gradient(lo, hi, x):
      return x  # identity function when not differentiating

    def clip_gradient_fwd(lo, hi, x):
      return x, (lo, hi,)

    def clip_gradient_bwd(res, g):
      lo, hi = res
      return (None, None, jnp.clip(g, lo, hi),)

    _clip_gradient.defvjp(clip_gradient_fwd, clip_gradient_bwd)

    def clip_gradient(x):
      lo = -0.1
      hi = x + 0.1
      return _clip_gradient(lo, hi, x)

    g = jax.grad(clip_gradient)(0.1)  # doesn't crash
    self.assertAllClose(g, jnp.array(0.2))

  def test_nestable_vjp(self):
    # Verify that https://github.com/jax-ml/jax/issues/3667 is resolved.
    def f(x):
      return x ** 2

    @jax.custom_vjp
    def g(x):
      return f(x)

    def g_fwd(x):
      y, f_vjp = api.vjp(f, x)
      return y, f_vjp

    def g_bwd(f_vjp, y_bar):
      return f_vjp(y_bar)

    g.defvjp(g_fwd, g_bwd)

    # Check that VJP can be nested in simple situations.  For this to pass,
    # vjp has to return a PyTree.
    _, g_vjp = api.vjp(g, 1.0)
    y, = g_vjp(1.0)
    self.assertAllClose(y, jnp.array(2.0))

    # Check that VJP can be nested in complex situations.  For this to pass,
    # vjp can't treat the closed-over tracer x as a static argument.
    @jit
    def z(x):
      _, g_vjp = api.vjp(g, x)
      return g_vjp
    y, = z(1.0)(3.0)
    self.assertAllClose(y, jnp.array(6.0))

  def test_initial_style_vmap_2(self):
    # https://github.com/jax-ml/jax/issues/4173
    x = jnp.ones((10, 3))

    # Create the custom function
    @jax.custom_vjp
    def custom_fun(x):
      return x.sum()

    def forward(x):
      return x.sum(), (jnp.ones_like(x),)

    def backward(res, g):
      return g * res[0],

    custom_fun.defvjp(forward, backward)

    def train_fun(x):

      def summed_fun(x):
        return api.vmap(custom_fun)(x).sum()

      return api.grad(summed_fun)(x)

    def scan_body(carry, inputs):
      x = carry
      return carry, train_fun(x)

    scan_range = jnp.arange(4)
    lax.scan(scan_body, x, scan_range)  # don't crash

  def test_initial_style_vmap_3(self):
    # This is like test_initial_style_vmap except the primal function closes
    # over an array constant.
    y = jnp.arange(1., 4.)

    @jax.custom_vjp
    def f(x):
      assert jnp.ndim(x) == 0
      return 3 * x * jnp.sum(y)
    def f_fwd(x):
      return f(x), jnp.cos(x)
    def f_rev(cos_x, g):
      return (2 * cos_x * g,)
    f.defvjp(f_fwd, f_rev)

    def foo(x):
      out, _  = lax.scan(lambda c, _: (f(c), None), x, None, length=1)
      return out

    ans = api.vmap(foo)(jnp.arange(3.))
    expected = 3. * jnp.arange(3.) * 6
    self.assertAllClose(ans, expected, check_dtypes=False)

    ans = api.grad(lambda x: api.vmap(foo)(x).sum())(jnp.arange(3.))
    expected = 2. * jnp.cos(jnp.arange(3.))
    self.assertAllClose(ans, expected, check_dtypes=False)

  def test_initial_style_vmap_with_collective(self):

    @jax.custom_vjp
    def f(x):
      return lax.psum(x, 'foo')

    def f_fwd(x):
      return lax.psum(x, 'foo'), None

    def f_bwd(res, dx):
      return dx
    f.defvjp(f_fwd, f_bwd)

    def g(x):
      jaxpr = api.make_jaxpr(f)(x)
      return core.eval_jaxpr(jaxpr, [], x)[0]

    out = api.vmap(lambda _, x: g(x), axis_name='foo', in_axes=(0, None),
        out_axes=None)(jnp.arange(4.), 2.)
    self.assertAllClose(out, 8.)

  def test_bwd_closes_over_tracer(self):
    def f(y):
      @jax.custom_vjp
      def f(x):
        return 2. * jnp.sin(x)

      def fwd(x):
        return f(x), ()

      def bwd(_, g):
        return (2. * jnp.cos(y) * g,)  # capture!

      f.defvjp(fwd, bwd)

      return jax.grad(f)(1.)

    ans = jax.jit(f)(2.)
    self.assertAllClose(ans, 2. * jnp.cos(2.))

    ans = jax.vmap(f)(jnp.arange(3.))
    self.assertAllClose(ans, 2. * jnp.cos(jnp.arange(3.)))

    ans = jax.jit(jax.vmap(f))(jnp.arange(3.))
    self.assertAllClose(ans, 2. * jnp.cos(jnp.arange(3.)))

    ans = jax.vmap(jax.jit(f))(jnp.arange(3.))
    self.assertAllClose(ans, 2. * jnp.cos(jnp.arange(3.)))

    ans = jax.grad(f)(4.)
    self.assertAllClose(ans, -2. * jnp.sin(4.))

  def test_fwd_closes_over_tracer(self):
    def f(y):
      @jax.custom_vjp
      def f(x):
        return 2. * jnp.sin(x)

      def fwd(x):
        return f(x), y

      def bwd(y, g):
        return (2. * jnp.cos(y) * g,)  # capture!

      f.defvjp(fwd, bwd)

      return jax.grad(f)(1.)

    ans = jax.jit(f)(2.)
    self.assertAllClose(ans, 2. * jnp.cos(2.))

    ans = jax.vmap(f)(jnp.arange(3.))
    self.assertAllClose(ans, 2. * jnp.cos(jnp.arange(3.)))

    ans = jax.jit(jax.vmap(f))(jnp.arange(3.))
    self.assertAllClose(ans, 2. * jnp.cos(jnp.arange(3.)))

    ans = jax.vmap(jax.jit(f))(jnp.arange(3.))
    self.assertAllClose(ans, 2. * jnp.cos(jnp.arange(3.)))

    ans = jax.grad(f)(4.)
    self.assertAllClose(ans, -2. * jnp.sin(4.))

  def test_float0(self):
    @jax.custom_vjp
    def f(x, _):
      return x
    def f_fwd(x, _):
      # we need a defined (non-float0) tangent to trigger the rule
      return x, (2., 1)
    def f_rev(*_):
      return (2., 1)
    f.defvjp(f_fwd, f_rev)

    x = 2.
    y = 3
    self.assertEqual(api.grad(f, allow_int=True, argnums=(0, 1))(x, y),
                     (2., np.zeros(shape=(), dtype=float0)))

  def test_float0_initial_style(self):
    @jax.custom_vjp
    def f(x):
      return x
    def f_fwd(x):
      return x, (2., x)
    def f_rev(*_):
      return ((2., jnp.zeros(shape=(), dtype=float0)),)
    f.defvjp(f_fwd, f_rev)

    def foo(x, y):
      out, _ = lax.scan(lambda c, _: (f(c), None), (x, y), None, length=1)
      return out[0]

    x = 2.
    y = 3
    self.assertEqual(api.grad(foo, allow_int=True, argnums=(0, 1))(x, y),
                     (2., np.zeros(shape=(), dtype=float0)))

  def test_remat(self):
    @jax.custom_vjp
    def f(x):
      return jnp.sin(x)
    def f_fwd(x):
      return f(x), jnp.cos(x)
    def f_rev(cos_x, g):
      return (2 * cos_x * g,)
    f.defvjp(f_fwd, f_rev)

    @jax.remat
    def g(x):
      return f(f(x))

    ans = g(2.)
    expected = np.sin(np.sin(2.))
    self.assertAllClose(ans, expected, check_dtypes=False)

    ans = api.grad(g)(2.)
    expected = 4. * api.grad(lambda x: jnp.sin(jnp.sin(x)))(2.)
    self.assertAllClose(ans, expected, check_dtypes=False)

  def test_remat_pytree_arg(self):
    @jax.custom_vjp
    def f(xy):
      return xy['a'] * xy['b']
    def f_fwd(xy):
      return f(xy), xy
    def f_bwd(xy, g):
      return ({'a': g * xy['b'], 'b': g * xy['a']},)
    f.defvjp(f_fwd, f_bwd)

    @jax.remat
    def g(xy):
      return jnp.sin(f(xy))

    xy = {'a': 2., 'b': 3.}
    ans = g(xy)
    expected = np.sin(2. * 3.)
    self.assertAllClose(ans, expected, check_dtypes=False)

    ans = api.grad(g)(xy)
    expected = {'a': np.cos(6.) * 3., 'b': np.cos(6.) * 2.}
    self.assertAllClose(ans, expected, check_dtypes=False)

  def test_remat_unused_output(self):
    # One output of the custom_vjp function is unused by the differentiated
    # function, exercising dce of the staged linearized computation.
    @jax.custom_vjp
    def f(x):
      return jnp.sin(x), jnp.exp(x)
    def f_fwd(x):
      return f(x), x
    def f_bwd(x, gs):
      g1, g2 = gs
      return (2. * g1 * jnp.cos(x) + g2 * jnp.exp(x),)
    f.defvjp(f_fwd, f_bwd)

    g = jax.remat(lambda x: f(x)[0] * 3.)

    ans = api.grad(g)(0.5)
    expected = 3. * 2. * np.cos(0.5)
    self.assertAllClose(ans, expected, check_dtypes=False)

    ans = api.grad(api.grad(g))(0.5)
    expected = 3. * 2. * -np.sin(0.5)
    self.assertAllClose(ans, expected, check_dtypes=False)

  def test_remat_nondiff_argnums(self):
    @partial(jax.custom_vjp, nondiff_argnums=(0,))
    def f(k, x):
      return jnp.sin(k * x)
    def f_fwd(k, x):
      return f(k, x), jnp.cos(k * x)
    def f_bwd(k, cos_kx, g):
      return (k * cos_kx * g,)
    f.defvjp(f_fwd, f_bwd)

    @jax.remat
    def g(x):
      return f(2., x) * 3.

    ans = g(0.5)
    expected = 3. * np.sin(2. * 0.5)
    self.assertAllClose(ans, expected, check_dtypes=False)

    ans = api.grad(g)(0.5)
    expected = 3. * 2. * np.cos(2. * 0.5)
    self.assertAllClose(ans, expected, check_dtypes=False)

  def test_symbolic_zeros_nondiff_argnums(self):
    # With symbolic_zeros=True, fwd should receive nondiff args raw, and only
    # diff args wrapped as CustomVJPPrimal (with a bool perturbed flag).
    @partial(jax.custom_vjp, nondiff_argnums=(0,))
    def f(k, x):
      return k * x
    def f_fwd(k, x):
      self.assertIsInstance(k, float)
      self.assertIsInstance(x.perturbed, bool)
      return f(k, x.value), None
    def f_bwd(k, _, g):
      return (k * g,)
    f.defvjp(f_fwd, f_bwd, symbolic_zeros=True)

    ans = api.grad(lambda x: f(2., x))(3.)
    self.assertAllClose(ans, 2., check_dtypes=False)

  def test_remat_higher_order(self):
    @jax.custom_vjp
    def f(x):
      return jnp.sin(x)
    def f_fwd(x):
      return f(x), jnp.cos(x)
    def f_rev(cos_x, g):
      return (2 * cos_x * g,)
    f.defvjp(f_fwd, f_rev)

    def g(x):
      return f(f(x))

    ans = api.grad(api.grad(jax.remat(g)))(2.)
    expected = api.grad(api.grad(g))(2.)
    self.assertAllClose(ans, expected, check_dtypes=False)

    ans = api.grad(jax.remat(api.grad(g)))(2.)
    expected = api.grad(api.grad(g))(2.)
    self.assertAllClose(ans, expected, check_dtypes=False)

    ans = api.grad(api.grad(api.grad(jax.remat(g))))(2.)
    expected = api.grad(api.grad(api.grad(g)))(2.)
    self.assertAllClose(ans, expected, check_dtypes=False)

  def test_bwd_nones(self):
    @jax.custom_vjp
    def f(x, y):
      return x * jnp.sin(y)
    def f_fwd(x, y):
      return f(x, y), jnp.cos(y)
    def f_rev(cos, g):
      return (None, 2 * cos * g)
    f.defvjp(f_fwd, f_rev)

    ans = api.grad(lambda x: f(x, x))(3.)
    expected = 2 * jnp.cos(3.)
    self.assertAllClose(ans, expected, check_dtypes=False)

  def test_bwd_nones_vmap(self):
    @jax.custom_vjp
    def f(x, y):
      return x * jnp.sin(y)
    def f_fwd(x, y):
      return f(x, y), jnp.cos(y)
    def f_rev(cos, g):
      return (None, 2 * cos * g)
    f.defvjp(f_fwd, f_rev)

    ans = api.grad(lambda x: api.vmap(f)(x, x).sum())(jnp.arange(3.))
    expected = 2 * jnp.cos(jnp.arange(3.))
    self.assertAllClose(ans, expected, check_dtypes=False)

  def test_bwd_nones_pytree(self):
    @jax.custom_vjp
    def f(xs, y):
      x1, x2 = xs
      return x1 * x2 * jnp.sin(y)
    def f_fwd(xs, y):
      return f(xs, y), jnp.cos(y)
    def f_rev(cos, g):
      return (None, 2 * cos * g)
    f.defvjp(f_fwd, f_rev)

    ans = api.grad(lambda x: f((x, x), x))(3.)
    expected = 2 * jnp.cos(3.)
    self.assertAllClose(ans, expected, check_dtypes=False)

  def test_custom_vjp_closure_4521(self):
    # https://github.com/jax-ml/jax/issues/4521
    @jax.custom_vjp
    def g(x, y):
      return None
    def g_fwd(x, y):
      return None, y
    def g_bwd(residuals, z_bar):
      assert False

    g.defvjp(g_fwd, g_bwd)

    def f(xs, y):
      v_g = api.vmap(g, in_axes=(0, None), out_axes=None)
      v_g(xs, y)

    def scan_body(xs, _):
      y = jnp.zeros(1)
      _, vjp_f = api.vjp(f, xs, y)
      vjp_f(None)
      return xs, None

    lax.scan(scan_body, jnp.ones(5), None, 100)  # doesn't crash

  def test_float0_bwd_none(self):
    @jax.custom_vjp
    def f(i, x):
      return jnp.sin(x)
    def f_fwd(i, x):
      return f(i, x), jnp.cos(x)
    def f_rev(cos_x, g):
      return (None, 2 * cos_x * g)
    f.defvjp(f_fwd, f_rev)

    ans = api.grad(f, 1)(jnp.array([1, 2]), 3.)  # doesn't crash
    expected = 2 * jnp.cos(3.)
    self.assertAllClose(ans, expected, check_dtypes=False)

  def test_custom_gradient(self):
    @jax.custom_gradient
    def f(x):
      return x ** 2, lambda g: (g * x,)

    self.assertAllClose(f(3.), 9., check_dtypes=False)
    self.assertAllClose(api.grad(f)(3.), 3., check_dtypes=False)
    self.assertAllClose(api.grad(api.grad(f))(3.), 1., check_dtypes=False)

  def test_custom_gradient_2(self):
    @jax.custom_gradient
    def f(x, y):
      return x * y, lambda g: (y, x)

    self.assertAllClose(f(3., 4.), 12., check_dtypes=False)
    self.assertAllClose(api.grad(f, argnums=(0, 1))(3., 4.), (4., 3.),
                        check_dtypes=False)

  def test_custom_gradient_3(self):
    @jax.custom_gradient
    def f(x):
      vjp = lambda g: (jnp.cos(x) * jnp.arange(3., 6.),)
      return jnp.sum(jnp.sin(x)), vjp

    self.assertAllClose(f(jnp.arange(3)), jnp.sum(jnp.sin(jnp.arange(3.))),
                        check_dtypes=False)
    self.assertAllClose(
        api.grad(f)(jnp.arange(3.)),
        api.grad(lambda x: jnp.sum(jnp.sin(x)))(jnp.arange(3.)) * jnp.arange(3., 6.),
        check_dtypes=False)

  def test_custom_gradient_can_return_singleton_value_in_vjp(self):
    @jax.custom_gradient
    def f(x):
      return x ** 2, lambda g: g * x

    self.assertAllClose(f(3.), 9., check_dtypes=False)
    self.assertAllClose(api.grad(f)(3.), 3., check_dtypes=False)
    self.assertAllClose(api.grad(api.grad(f))(3.), 1., check_dtypes=False)

  def test_custom_gradient_with_logs(self):
    @jax.custom_gradient(with_logs=True)
    def f(x, y):
      return x * y, lambda g: ((g * y, g * x), {'f': {'ct_out': g, 'x': x}})

    self.assertAllClose(f(3., 4.), 12., check_dtypes=False)
    self.assertAllClose(api.grad(f)(3., 4.), 4., check_dtypes=False)
    _, f_vjp = jax.vjp(f, 3., 4.)
    (x_ct, y_ct), logs = f_vjp.with_logs(1.)
    self.assertAllClose(x_ct, 4., check_dtypes=False)
    self.assertAllClose(y_ct, 3., check_dtypes=False)
    self.assertAllClose(logs, {'f': {'ct_out': 1., 'x': 3.}},
                        check_dtypes=False)
    x_ct2, _ = f_vjp(1.)  # plain call drops the logs without error
    self.assertAllClose(x_ct2, 4., check_dtypes=False)

    _, logsj = jax.jit(
        lambda x, y, ct: jax.vjp(f, x, y)[1].with_logs(ct))(3., 4., 1.)
    self.assertAllClose(logsj['f']['x'], 3., check_dtypes=False)

    @jax.custom_gradient(with_logs=True)
    def g(x):
      return x ** 2, lambda ct: (ct * 2 * x, {'ct': ct})  # singleton cts

    self.assertAllClose(api.grad(g)(3.), 6., check_dtypes=False)
    (x_ct,), logsg = jax.vjp(g, 3.)[1].with_logs(1.)
    self.assertAllClose(x_ct, 6., check_dtypes=False)
    self.assertAllClose(logsg['ct'], 1., check_dtypes=False)

  def test_grad_and_value_and_grad_with_logs(self):
    @jax.custom_gradient(with_logs=True)
    def f(x, y):
      return x * y, lambda g: ((g * y, g * x), {'f': {'ct_out': g, 'x': x}})

    def f_aux(x, y):
      return f(x, y) * 2., {'sum': x + y}

    logs = {'f': {'ct_out': 1., 'x': 3.}}
    aux_logs = {'f': {'ct_out': 2., 'x': 3.}}
    check = partial(self.assertAllClose, check_dtypes=False)

    check(jax.grad(f, with_logs=True)(3., 4.), (4., logs))
    check(jax.grad(f, argnums=1, with_logs=True)(3., 4.), (3., logs))
    check(jax.grad(f, argnums=(0, 1), with_logs=True)(3., 4.),
          ((4., 3.), logs))
    check(jax.value_and_grad(f, with_logs=True)(3., 4.), (12., (4., logs)))
    check(jax.value_and_grad(f, argnums=(0, 1), with_logs=True)(3., 4.),
          (12., ((4., 3.), logs)))

    check(jax.grad(f_aux, has_aux=True, with_logs=True)(3., 4.),
          (8., {'sum': 7.}, aux_logs))
    check(jax.value_and_grad(f_aux, has_aux=True, with_logs=True)(3., 4.),
          ((24., {'sum': 7.}), (8., aux_logs)))
    check(jax.value_and_grad(f_aux, argnums=(0, 1), has_aux=True,
                             with_logs=True)(3., 4.),
          ((24., {'sum': 7.}), ((8., 6.), aux_logs)))

    # nothing logged
    check(jax.grad(jnp.sin, with_logs=True)(1.), (jnp.cos(1.), {}))

    # under jit and vmap
    check(jax.jit(jax.grad(f, with_logs=True))(3., 4.), (4., logs))
    check(jax.grad(jax.jit(f), with_logs=True)(3., 4.), (4., logs))
    xs, ys = jnp.array([1., 2., 3.]), jnp.array([4., 5., 6.])
    dxs, vmap_logs = jax.vmap(jax.grad(f, with_logs=True))(xs, ys)
    check(dxs, ys)
    check(vmap_logs['f']['x'], xs)

    # logged values are differentiable and can be returned as aux
    d2, inner_logs = jax.grad(
        lambda x: jax.grad(lambda z: f(z ** 2, 4.), with_logs=True)(x),
        has_aux=True)(3.)
    check(d2, 8.)
    check(inner_logs['f']['x'], 9.)

    with self.assertRaisesRegex(ValueError, "Duplicate backward-pass log key 'f'"):
      jax.grad(lambda x: f(f(x, 2.), 3.), with_logs=True)(1.)

  def test_custom_gradient_with_logs_bad_return_errors(self):
    @jax.custom_gradient(with_logs=True)
    def e(x):
      return x, lambda ct: (ct,)
    with self.assertRaisesRegex(TypeError, "pair"):
      api.grad(e)(1.)

    @jax.custom_gradient(with_logs=True)
    def e2(x):
      return x, lambda ct: (ct, [1.0])
    with self.assertRaisesRegex(TypeError, "None or a dict"):
      api.grad(e2)(1.)

  def _take_with_accums(self, seen, i=3):
    # the rule for x[i] that the docs on hijax's vjp_bwd use, recording the
    # kinds of accumulators it's given
    def accum(x_acc, g):
      seen.append(type(x_acc).__name__)
      if isinstance(x_acc, ad.RefAccum):
        x_acc.ref[i] += g                     # sparse in-place update
      else:                                   # dense for ValAccum; NullAccum drops it
        x_acc.accum(jnp.zeros(x_acc.aval.shape, x_acc.aval.dtype).at[i].add(g))
    return accum

  def test_defvjp_with_accums(self):
    seen = []
    accum = self._take_with_accums(seen)

    @jax.custom_vjp
    def f(c, x):
      return c * x[3]
    def f_bwd(res, g, c_acc, x_acc):
      c, x = res
      c_acc.accum(g * x[3])
      accum(x_acc, g * c)
      return {'g': g}
    f.defvjp_with_accums(lambda c, x: (f(c, x), (c, x)), f_bwd)

    x = jnp.arange(10.)
    expected = jnp.zeros(10).at[3].set(2.)
    self.assertAllClose(api.grad(f, 1)(2., x), expected)
    self.assertEqual(seen, ['ValAccum'])
    seen.clear()
    self.assertAllClose(api.grad(f)(2., x), 3.)
    self.assertEqual(seen, ['NullAccum'])
    seen.clear()

    _, f_vjp = jax.vjp(f, 2., x)
    ref = jax.new_ref(jnp.zeros(10))
    _, logs = f_vjp.with_logs.with_refs(jax.ad.DontWant(), ref)(1.)
    self.assertAllClose(ref[...], expected)
    self.assertAllClose(logs, {'g': 1.})
    self.assertEqual(seen, ['RefAccum'])

    # with a ref, the backward pass updates just one element in place
    def bwd(ref):
      _, f_vjp = jax.vjp(lambda x: f(2., x), x)
      f_vjp.with_refs(ref)(1.)
    jaxpr = jax.jit(bwd).trace(jax.new_ref(jnp.zeros(10))).jaxpr
    self.assertNotIn('f32[10] =', str(jaxpr))

  def test_defvjp_with_accums_transformations(self):
    seen = []
    accum = self._take_with_accums(seen)

    @partial(jax.custom_vjp, nondiff_argnums=(1,))
    def take(x, i):
      return x[i]
    take.defvjp_with_accums(lambda x, i: (x[i], None),
                            lambda i, _, g, x_acc: accum(x_acc, g))

    xs = jnp.arange(20.).reshape(2, 10)
    expected = jnp.zeros(10).at[3].set(1.)
    self.assertAllClose(jax.vmap(api.grad(lambda x: take(x, 3)))(xs),
                        jnp.stack([expected] * 2))
    # vmap wraps the bwd rule, so it gets ValAccums in place of RefAccums
    self.assertAllClose(api.grad(lambda xs: jax.vmap(take, (0, None))(xs, 3).sum())(xs),
                        jnp.stack([expected] * 2))
    scanned = lambda x: lax.scan(lambda c, _: (c + take(x, 3), None), 0.,
                                 None, length=2)[0]
    self.assertAllClose(api.grad(scanned)(xs[0]), 2 * expected)
    self.assertAllClose(jax.jit(api.grad(jax.remat(lambda x: take(x, 3))))(xs[0]),
                        expected)
    self.assertNotIn('RefAccum', seen)

  def test_custom_gradient_with_accums(self):
    seen = []

    # i is an integer, so it's never differentiated and gets a NullAccum
    @partial(jax.custom_gradient,
             with_accums=(ad.ValAccum, ad.RefAccum, ad.ValAccum))
    def f(c, x, i):
      def rule(g, c_acc, x_acc, i_acc):
        seen.append(tuple(type(a).__name__ for a in (c_acc, x_acc, i_acc)))
        c_acc.accum(g * x[i])
        if isinstance(x_acc, ad.RefAccum):    # it's a NullAccum if x isn't perturbed
          x_acc.ref[i] += g * c               # sparse in-place update
        return {'g': g}
      return c * x[i], rule

    x = jnp.arange(10.)
    expected = jnp.zeros(10).at[3].set(2.)
    self.assertAllClose(f(2., x, 3), 6.)
    _, f_vjp = jax.vjp(f, 2., x, 3)
    ref = jax.new_ref(jnp.zeros(10))
    (c_ct, _, _), logs = f_vjp.with_logs.with_refs(
        jax.ad.GradValue(), ref, jax.ad.DontWant())(1.)
    self.assertAllClose(c_ct, 3.)
    self.assertAllClose(ref[...], expected)
    self.assertAllClose(logs, {'g': 1.})
    # the rule is traced on the forward pass, with the declared accumulators
    # for inputs being differentiated, and NullAccums for the others
    self.assertEqual(seen, [('ValAccum', 'RefAccum', 'NullAccum')])
    seen.clear()
    self.assertAllClose(api.grad(f)(2., x, 3), 3.)
    self.assertEqual(seen, [('ValAccum', 'NullAccum', 'NullAccum')])

    # the caller can discard a ValAccum's cotangent, but otherwise must supply
    # the declared kinds
    ref = jax.new_ref(jnp.zeros(10))
    f_vjp.with_refs(jax.ad.DontWant(), ref, jax.ad.DontWant())(1.)
    self.assertAllClose(ref[...], expected)
    with self.assertRaisesRegex(
        TypeError, r"declared a RefAccum for its argument\[1\].*got a ValAccum"):
      api.grad(f, 1)(2., x, 3)
    with self.assertRaisesRegex(
        TypeError, r"declared a RefAccum for its argument\[1\].*got a NullAccum"):
      f_vjp.with_refs(jax.ad.GradValue(), jax.ad.DontWant(), jax.ad.DontWant())(1.)
    with self.assertRaisesRegex(
        TypeError, r"declared a ValAccum for its argument\[0\].*got a RefAccum"):
      f_vjp.with_refs(jax.new_ref(0.), ref, jax.ad.DontWant())(1.)

    # with a ref, the backward pass updates just one element in place
    def bwd(ref):
      _, f_vjp = jax.vjp(lambda x: f(2., x, 3), x)
      f_vjp.with_refs(ref)(1.)
    jaxpr = jax.jit(bwd).trace(jax.new_ref(jnp.zeros(10))).jaxpr
    self.assertNotIn('f32[10] =', str(jaxpr))

  def test_custom_gradient_with_accums_transformations(self):
    @partial(jax.custom_gradient, with_accums=ad.ValAccum)
    def sin(x):
      return jnp.sin(x), lambda g, x_acc: x_acc.accum(g * jnp.cos(x))

    xs = jnp.arange(6.).reshape(2, 3)
    loss = lambda x: sin(x).sum()
    self.assertAllClose(jax.vmap(api.grad(loss))(xs), jnp.cos(xs))
    self.assertAllClose(api.grad(lambda xs: jax.vmap(loss)(xs).sum())(xs),
                        jnp.cos(xs))
    self.assertAllClose(jax.jit(api.grad(loss))(xs), jnp.cos(xs))
    scanned = lambda x: lax.scan(lambda c, _: (c + loss(x), None), 0.,
                                 None, length=2)[0]
    self.assertAllClose(api.grad(scanned)(xs), 2 * jnp.cos(xs))

    # declarations can be pytree prefixes of the arguments
    @partial(jax.custom_gradient,
             with_accums=({'a': ad.ValAccum, 'b': ad.RefAccum},))
    def g(d):
      def rule(ct, d_accs):
        d_accs['a'].accum(ct)
        d_accs['b'].ref[...] += 2 * ct
      return d['a'] + 2 * d['b'], rule
    b_ref = jax.new_ref(0.)
    (d_ct,) = jax.vjp(g, {'a': 1., 'b': 1.})[1].with_refs(
        {'a': jax.ad.GradValue(), 'b': b_ref})(1.)
    self.assertAllClose(d_ct['a'], 1.)
    self.assertAllClose(b_ref[...], 2.)

    # which inputs get NullAccums depends on the call, e.g. on whether y is
    # data or depends on x, including under vmap before differentiation
    @partial(jax.custom_gradient, with_accums=(ad.ValAccum, ad.ValAccum))
    def mul(x, y):
      def rule(g, x_acc, y_acc):
        x_acc.accum(g * y)
        y_acc.accum(g * x)
      return x * y, rule
    self.assertAllClose(api.grad(lambda x: mul(x, 2.))(1.), 2.)
    self.assertAllClose(api.grad(lambda x: mul(x, jnp.sin(x)))(1.),
                        jnp.sin(1.) + jnp.cos(1.))
    self.assertAllClose(
        api.grad(lambda x: jax.vmap(lambda x: mul(x, 2.))(x).sum())(xs[0]),
        2 * jnp.ones(3))

    # vmap before differentiation can't hand the rule the caller's refs
    @partial(jax.custom_gradient, with_accums=ad.RefAccum)
    def sin_ref(x):
      def rule(g, x_acc):
        x_acc.ref[...] += g * jnp.cos(x)
      return jnp.sin(x), rule
    _, f_vjp = jax.vjp(jax.vmap(sin_ref), xs)
    with self.assertRaisesRegex(ValueError, "under vmap.*HiPrim"):
      f_vjp.with_refs(jax.new_ref(jnp.zeros_like(xs)))(jnp.ones_like(xs))

    for spec in [int, ad.NullAccum]:
      bad = jax.custom_gradient(lambda x: (x, None), with_accums=spec)
      with self.assertRaisesRegex(TypeError, "with_accums must be"):
        api.grad(bad)(1.)
    with self.assertRaisesRegex(NotImplementedError, "remat"):
      jax.custom_gradient(lambda x: (x, None), with_accums=ad.ValAccum,
                          remat=True)

  @parameterized.product(remat3=[False, True])
  def test_with_accums_jit_scan_remat(self, remat3):
    # rules staged into jaxprs, by jit, scan, and remat (whose transpose
    # rematerializes them), still get the caller's RefAccums
    seen = []
    accum = self._take_with_accums(seen)
    ones = jnp.ones(10)

    # closing over ones gives take's staged custom_vjp_call a const
    @partial(jax.custom_vjp, nondiff_argnums=(1,))
    def take(x, i):
      return x[i] * ones[i]
    take.defvjp_with_accums(lambda x, i: (x[i], None),
                            lambda i, _, g, x_acc: accum(x_acc, g))

    @partial(jax.custom_gradient, with_accums=ad.RefAccum)
    def take3(x):
      def rule(g, x_acc):
        x_acc.ref[3] += g
      return x[3], rule

    scan = lambda f: lambda x: lax.scan(lambda c, _: (c + f(x), None), 0.,
                                        None, length=2)[0] / 2
    saveable = jax.checkpoint_policies.everything_saveable
    x = jnp.arange(10.)
    expected = jnp.zeros(10).at[3].set(1.)
    with config.remat3(remat3):
      for f in [lambda x: take(x, 3), take3]:
        for g in [jax.jit(f), scan(f), jax.remat(f), jax.jit(jax.remat(f)),
                  jax.remat(jax.remat(f)), scan(jax.remat(f)),
                  jax.remat(f, policy=saveable),
                  jax.jit(jax.remat(f, prevent_cse=(False,)))]:
          ref = jax.new_ref(jnp.zeros(10))
          jax.vjp(g, x)[1].with_refs(ref)(1.)
          self.assertAllClose(ref[...], expected)

        # with a ref, the rematerialized backward pass updates x[3] in place
        def bwd(ref):
          jax.vjp(jax.remat(f), x)[1].with_refs(ref)(1.)
        jaxpr = jax.jit(bwd).trace(jax.new_ref(jnp.zeros(10))).jaxpr
        self.assertNotIn('[10] =', str(jaxpr))
    self.assertEqual(set(seen), {'RefAccum'})

    # under vmap, a staged rule gets a ValAccum, and the caller's refs are an
    # error
    seen.clear()
    take_xs = jax.vmap(jax.jit(lambda x: take(x, 3)))
    xs = jnp.stack([x, x])
    self.assertAllClose(api.grad(lambda xs: take_xs(xs).sum())(xs),
                        jnp.stack([expected, expected]))
    self.assertEqual(set(seen), {'ValAccum'})
    _, f_vjp = jax.vjp(take_xs, xs)
    with self.assertRaisesRegex(ValueError, "under vmap.*HiPrim"):
      f_vjp.with_refs(jax.new_ref(jnp.zeros_like(xs)))(jnp.ones(2))

  def test_closure_convert(self):
    def cos_after(fn, x):
      converted_fn, aux_args = jax.closure_convert(fn, x)
      self.assertLessEqual(len(aux_args), 1)
      return _cos_after(converted_fn, x, *aux_args)

    @partial(jax.custom_vjp, nondiff_argnums=(0,))
    def _cos_after(fn, x, *args):
      return jnp.cos(fn(x, *args))

    def fwd(fn, x, *args):
      y = _cos_after(fn, x, *args)
      return y, (x, args)

    def rev(fn, res, g):
      x, args = res
      x_bar = 17. * x
      args_bars = [42. * a for a in args]
      return (x_bar, *args_bars)

    _cos_after.defvjp(fwd, rev)

    def dist(c, x):
      return jnp.sum((x - c) ** 2.)

    def solve(c, x):
      def closure(x):
        return dist(c, x)
      return cos_after(closure, x)

    c, x = 2. * jnp.ones(2), jnp.ones(2)
    expected = jnp.cos(dist(c, x))
    self.assertAllClose(solve(c, x), expected, check_dtypes=False)
    g_c, g_x = api.grad(solve, argnums=(0, 1))(c, x)
    self.assertAllClose(g_c, 42. * c, check_dtypes=False)
    self.assertAllClose(g_x, 17. * x, check_dtypes=False)

  def test_closure_convert_mixed_consts(self):
    # Like test_closure_convert, but close over values that
    # participate in AD as well as values that do not.
    # See https://github.com/jax-ml/jax/issues/6415

    def cos_after(fn, x):
      converted_fn, aux_args = jax.closure_convert(fn, x)
      self.assertLessEqual(len(aux_args), 1)
      return _cos_after(converted_fn, x, *aux_args)

    @partial(jax.custom_vjp, nondiff_argnums=(0,))
    def _cos_after(fn, x, *args):
      return jnp.cos(fn(x, *args))

    def fwd(fn, x, *args):
      y = _cos_after(fn, x, *args)
      return y, (x, args)

    def rev(fn, res, g):
      x, args = res
      x_bar = 17. * x
      args_bars = [42. * a for a in args]
      return (x_bar, *args_bars)

    _cos_after.defvjp(fwd, rev)

    def dist(c, s, x):
      return jnp.sum(s * (x - c) ** 2.)

    def solve(c, s, x):
      def closure(x):
        return dist(c, s, x)
      return cos_after(closure, x)

    c, s, x = 2. * jnp.ones(2), 3. * jnp.ones(2), jnp.ones(2)
    expected = jnp.cos(dist(c, s, x))
    self.assertAllClose(solve(c, s, x), expected, check_dtypes=False)
    g_c, g_x = api.grad(solve, argnums=(0, 2))(c, s, x)
    self.assertAllClose(g_c, 42. * c, check_dtypes=False)
    self.assertAllClose(g_x, 17. * x, check_dtypes=False)

  def test_closure_convert_pytree_mismatch(self):
    # See https://github.com/jax-ml/jax/issues/23588
    def f(x, z):
      return z * x

    x, z = 2.0, 3.0
    _, vjp = api.vjp(f, x, z)
    vjp_pure, vjp_aux_args = jax.closure_convert(vjp, x)
    vjp_pure(x, *vjp_aux_args)
    with self.assertRaisesRegex(
        TypeError, "The inputs to the closure produced by closure_convert"):
      vjp_pure(x, vjp_aux_args)

  def test_float0_cotangents_automatically_handled(self):
    @jax.custom_vjp
    def f(x, y):
      return x

    def f_fwd(x, y):
      return x, None

    def f_bwd(_, zbar):
      return (0., 1)

    f.defvjp(f_fwd, f_bwd)

    jax.jit(lambda x: jax.vjp(f, 0., x)[1](1.))(1)  # doesn't crash

  def test_custom_vjp_scan_batching_edge_case(self):
    # https://github.com/jax-ml/jax/issues/5832
    @jax.custom_vjp
    def mul(x, coeff): return x * coeff
    def mul_fwd(x, coeff): return mul(x, coeff), (x, coeff)
    def mul_bwd(res, g):
      x, coeff = res
      g_x = g * coeff
      g_coeff = (x * g).sum()
      return g_x, g_coeff
    mul.defvjp(mul_fwd, mul_bwd)

    def scan_over_mul(x, coeff):
      def f_(x, t):
        return mul(x, coeff), None
      y, _ = jax.lax.scan(f_, x, jnp.arange(3))
      return y

    key = jax.random.key(0)
    key1, key2 = jax.random.split(key, 2)
    x_batch = jax.random.normal(key1, (3, 2))
    covector_batch = jax.random.normal(key2, (3, 2))
    coeff = jnp.array(1., dtype=x_batch.dtype)

    batched_scan_over_mul = jax.vmap(scan_over_mul, in_axes=(0, None), out_axes=0)
    res, vjp_fun = jax.vjp(batched_scan_over_mul, x_batch, coeff)
    vjp_fun(covector_batch)  # doesn't crash

    jtu.check_grads(batched_scan_over_mul, (x_batch, coeff), order=2,
                    modes=['rev'])

  def test_closure_with_vmap2(self):
    # https://github.com/jax-ml/jax/issues/8783
    def h(z):
      def f(x):
        @jax.custom_vjp
        def g(y):
          return x * y

        def g_fwd(y):
          return x * y, (x, x * y, y)
        def g_rev(res, w_bar):
          x, *_ = res
          return (x * w_bar,)
        g.defvjp(g_fwd, g_rev)

        return g(z)

      return jax.vmap(f)(jnp.arange(3., dtype='float32')).sum()

    jtu.check_grads(h, (jnp.float32(3.14),), order=1, modes=['rev'])

  def test_pytrees_not_required_to_contain_nones(self):
    class A(list):
      pass

    def unflatten(_, children):
      assert children[0] is not None
      return A(children)

    tree_util.register_pytree_node(A, lambda x: (x, None), unflatten)

    @jax.custom_vjp
    def f(x):
      return x[0]
    def f_fwd(x):
      return x[0], None
    def f_bwd(_, g):
      return A([g]),
    f.defvjp(f_fwd, f_bwd)

    jax.grad(f)(A([1.]))  # doesn't crash

  def test_vmap_vjp_called_twice(self):
    # https://github.com/jax-ml/jax/pull/14728
    @jax.custom_vjp
    def f(x):
      return x
    f.defvjp(lambda x: (x, None), lambda _, y_bar: (y_bar,))

    _, f_vjp = jax.vjp(jax.vmap(f), jnp.array([3.]))
    f_vjp(jnp.array([3.]))
    f_vjp(jnp.array([3.]))  # doesn't crash

  def test_symbolic_zero_custom_vjp_basic(self):
    ZERO = jax.custom_derivatives.SymbolicZero

    @jax.custom_vjp
    def f(x, y, z):
      return x, x

    def fwd(x, y, z):
      self.assertIsInstance(x, jax.custom_derivatives.CustomVJPPrimal)
      self.assertIsInstance(y, jax.custom_derivatives.CustomVJPPrimal)
      self.assertIsInstance(z, jax.custom_derivatives.CustomVJPPrimal)
      self.assertTrue(x.perturbed)
      self.assertFalse(y.perturbed)
      self.assertFalse(z.perturbed)
      return (x.value, x.value), None

    def fwd_all(x, y, z):
      self.assertIsInstance(x, jax.custom_derivatives.CustomVJPPrimal)
      self.assertIsInstance(y, jax.custom_derivatives.CustomVJPPrimal)
      self.assertIsInstance(z, jax.custom_derivatives.CustomVJPPrimal)
      self.assertTrue(x.perturbed)
      self.assertTrue(y.perturbed)
      self.assertTrue(z.perturbed)
      return (x.value, x.value), None

    def bwd_all(_, g):
      x1, x2 = g
      self.assertFalse(type(x1) is ZERO)
      self.assertFalse(type(x2) is ZERO)
      return x1, x1, x2

    def bwd_fst(_, g):
      x1, x2 = g
      self.assertFalse(type(x1) is ZERO)
      self.assertIs(type(x2), ZERO)
      return x1, x1, x2

    def bwd_snd(_, g):
      x1, x2 = g
      self.assertIs(type(x1), ZERO)
      self.assertFalse(type(x2) is ZERO)
      return x1, x1, x2

    x, y, z = 4., 5., 6.
    i = np.array(7, np.int32)
    zero = np.array(0.)

    f.defvjp(fwd, bwd_all, symbolic_zeros=True)
    h = jax.jit(f)
    jax.jacrev(h)(x, y, z)
    jax.jacrev(lambda x: h(x, y, z))(x)
    jax.jacrev(h, argnums=(0, 1, 2), allow_int=True)(x, i, i)

    f.defvjp(fwd_all, bwd_fst, symbolic_zeros=True)
    fst_f = lambda *xs: f(*xs)[0]
    _, vjp = jax.vjp(fst_f, x, y, z)
    _, _, gz = vjp(x)
    self.assertArraysAllClose(gz, zero)

    f.defvjp(fwd_all, bwd_snd, symbolic_zeros=True)
    snd_f = lambda *xs: f(*xs)[1]
    _, vjp = jax.vjp(snd_f, x, y, z)
    gx, gy, _ = vjp(x)
    self.assertArraysAllClose(gx, zero)
    self.assertArraysAllClose(gy, zero)

    f.defvjp(fwd, bwd_snd, symbolic_zeros=True)
    _, vjp = jax.vjp(lambda x: snd_f(x, y, z), x)
    gx, = vjp(x)
    self.assertArraysAllClose(gx, zero)

  def test_symbolic_zero_custom_vjp_bwd_shape_error(self):
    @jax.custom_vjp
    def f(x, y, z):
      return x, y, z

    def fwd(x, y, z):
      return f(x.value, y.value, z.value), None

    def bwd(_, gs):
      x_bar, y_bar, z_bar = gs
      return y_bar, x_bar, z_bar  # swapped!

    f.defvjp(fwd, bwd, symbolic_zeros=True)

    with self.assertRaisesRegex(
        ValueError,
        r'Consider just returning a None here'):
      jax.grad(lambda x, y, z: f(x, y, z)[2].sum())(
        jnp.ones(1), jnp.ones(2), jnp.ones(3))

  @parameterized.named_parameters(
      ('jit_vmap', True, True),
      ('jit', True, False),
      ('vmap', False, True),
      ('', False, False),
  )
  def test_symbolic_zero_custom_vjp(self, maybe_jit, maybe_vmap):
    # below:
    # * static_scalar will be static in and out
    # * static_array will be static in, but dynamic out
    # * dyn_scalar and dyn_array will be dynamic in and out

    ZERO = jax.custom_derivatives.SymbolicZero

    def f(static_scalar, static_array, dyn_scalar, dyn_array):
      out1 = static_scalar + dyn_scalar
      out2 = static_array + dyn_array
      return static_scalar, static_array, out1, out2

    def _pack(x):
      return lax.broadcast(x, (1,))

    def _unpack(x):
      (x,) = x
      return x

    def _vmap(fun):
      def _fun(*args):
        args = jax.tree.map(_pack, args)
        out = jax.vmap(fun)(*args)
        out = jax.tree.map(_unpack, out)
        return out
      return _fun

    f = jax.custom_vjp(f)

    def fwd(*args):
      xs, pert = [x.value for x in args], [x.perturbed for x in args]
      self.assertFalse(pert[0])
      self.assertFalse(pert[1])
      self.assertTrue(pert[2])
      self.assertTrue(pert[3])
      return f(*xs), xs

    def bwd(res, g):
      static_scalar, *_ = res
      t_static, t_static_arr, t_dyn_scalar, t_dyn_array = g
      self.assertIs(type(t_static), ZERO)
      self.assertFalse(type(t_static_arr) is ZERO)
      self.assertFalse(type(t_dyn_scalar) is ZERO)
      self.assertFalse(type(t_dyn_array)  is ZERO)
      self.assertEqual(t_static.shape, ())
      self.assertEqual(t_static_arr.shape, (2,))
      return (static_scalar + 90,
              t_static_arr  + 91,
              t_dyn_scalar  + 92,
              t_dyn_array   + 93)

    f.defvjp(fwd, bwd, symbolic_zeros=True)

    def g(dyn_scalar, dyn_array):
      if maybe_vmap:
        f_ = _vmap(f)
      else:
        f_ = f
      outs = f_(1., jnp.array([2., 3.]), dyn_scalar, dyn_array)
      return outs[1:]

    def run(primal_ins, cotangent_outs):
      primal_outs, vjp = jax.vjp(g, *primal_ins)
      cotangent_ins = vjp(cotangent_outs)
      return primal_outs, cotangent_ins

    if maybe_jit:
      run = jax.jit(run)

    scalar_type = jax.Array if maybe_jit or maybe_vmap else float
    primal_ins = (4., jnp.array([5., 6.]))
    cotangent_outs = (jnp.array([10., 11.]), 7., jnp.array([8., 9.]))
    primal_outs, cotangent_ins = run(primal_ins, cotangent_outs)

    primal_out1, primal_out2, primal_out3 = primal_outs
    self.assertIsInstance(primal_out1, (jax.Array, literals.TypedNdArray))
    self.assertAllClose(primal_out1, jnp.array([2., 3.]))
    if self.__class__ is CustomVJPTest:
      # TODO(mattjj): we don't yet support this behavior for CustomVJPTraced
      self.assertIsInstance(primal_out2, scalar_type)
    self.assertAllClose(primal_out2, 5.)
    self.assertIsInstance(primal_out3, jax.Array)
    self.assertAllClose(primal_out3, jnp.array([7., 9.]))

    ct_in1, ct_in2 = cotangent_ins
    self.assertIsInstance(ct_in1, scalar_type)
    self.assertAllClose(ct_in1, 99.)
    self.assertIsInstance(ct_in2, jax.Array)
    self.assertArraysAllClose(ct_in2, jnp.array([101., 102.]))

  def test_symbolic_zero_custom_vjp_vmap_output(self):
    @jax.custom_vjp
    def f(x, y):
      return x, y

    def fwd(x, y):
      self.assertTrue(x.perturbed)
      self.assertFalse(y.perturbed)
      return f(x.value, y.value), None

    def bwd(_, g):
      _, ct_y = g
      self.assertIs(type(ct_y), jax.custom_derivatives.SymbolicZero)
      return g

    f.defvjp(fwd, bwd, symbolic_zeros=True)
    jax.grad(lambda x, y: jax.vmap(f)(x, y)[0].sum())(jnp.ones(3), jnp.ones(3))

  def test_symbolic_zero_custom_vjp_custom_pytree(self):
    tree_values = jax.custom_derivatives.custom_vjp_primal_tree_values

    @tree_util.register_pytree_node_class
    class Box:
      def __init__(self_, strict, val):
        if strict:
          # make sure we aren't getting special arguments that should only
          # come up when symbolic_zeros is True
          self.assertFalse(hasattr(val, 'perturbed'))
        self_.strict = strict
        self_.x = val

      def tree_flatten(self_):
        return [self_.x], self_.strict

      @classmethod
      def tree_unflatten(cls, strict, xs):
        x, = xs
        return cls(strict, x)

    x, y = Box(False, jnp.array(72.)), jnp.array(73.)

    @jax.custom_vjp
    def f(box, y):
      return box.x * y

    def fwd0(box, y):
      self.assertTrue(box.x.perturbed)
      self.assertFalse(y.perturbed)
      box, y = map(tree_values, [box, y])
      return f(box, y), (box, y)

    def bwd0(res, g):
      box, y = res
      return y * g, box.x * g

    def fwd1(box, y):
      self.assertFalse(box.x.perturbed)
      self.assertTrue(y.perturbed)
      box, y = map(tree_values, [box, y])
      return f(box, y), (box, y)

    def bwd1(res, g):
      box, y = res
      return y * g, box.x * g

    f.defvjp(fwd0, bwd0, symbolic_zeros=True)
    jax.grad(f, argnums=0)(x, y)
    f.defvjp(fwd1, bwd1, symbolic_zeros=True)
    jax.grad(f, argnums=1)(x, y)

    def fwd_strict(box, y):
      return f(box, y), (box, y)

    def bwd_strict(res, g):
      box, y = res
      return y * g, box.x * g

    f.defvjp(fwd_strict, bwd_strict)
    jax.grad(f)(x, y)

  def test_symbolic_zeros_memoization_caching(self):
    # Tests multiple zero patterns for partial_eval._memoize, and also tests
    # that we're okay with stores being occupied with equal values.
    @jax.custom_vjp
    def f(x, y):
      return x * y

    def f_fwd(x, y):
      return x.value, None

    def f_bwd(_, z_bar):
      return z_bar, None

    f.defvjp(f_fwd, f_bwd, symbolic_zeros=True)

    f_ = core.jaxpr_as_fun(jax.make_jaxpr(f)(2., 3.))
    _ = jax.vjp(f_, 2., 3.)
    _ = jax.vjp(lambda x: f_(x, 3.), 2.)  # don't crash!

  def test_no_retracing_per_call_site(self):
    @jax.custom_vjp
    def f(x):
      return jnp.sin(x)
    f.defvjp(lambda x: (f(x), jnp.cos(x)), lambda c, g: (c * g,))

    def count_traces(num_calls):
      def g(x):
        for _ in range(num_calls):
          x = f(x)
        return x
      with jtu.count_jit_tracing_cache_miss() as count:
        jax.jit(jax.grad(g)).lower(1.)
      return count()

    count_traces(1)  # warm up
    self.assertEqual(count_traces(2), count_traces(10))

  def test_run_rules_more_than_once(self):
    # https://github.com/jax-ml/jax/issues/16614

    @jax.custom_vjp
    def f(x, y):
      return x + y

    def f_fwd(x, y):
      if y.perturbed:
        res = None
      else:
        res = []
      return x.value + y.value, res

    def f_bwd(res, ct):
      return ct, ct

    f.defvjp(f_fwd, f_bwd, symbolic_zeros=True)

    def body(x_y, _):
      x, y = x_y
      return (f(x, y), x), None

    @jax.grad
    def g(x):
      (out, _), _ = lax.scan(body, (x, 1.), xs=None, length=2)
      return out

    g(1.)  # doesn't crash

  def test_symbolic_zeros_remat(self):
    @jax.custom_vjp
    def f(x):
      return x
    def f_fwd(x):
      return f(x.value), None
    def f_bwd(_, g):
      return g,
    f.defvjp(f_fwd, f_bwd, symbolic_zeros=True)

    @jax.remat
    def foo(x):
      return f(f(x))

    jax.grad(foo)(3.)

  def test_nones_representing_zeros_in_subtrees_returned_by_bwd(self):
    # https://github.com/jax-ml/jax/issues/8356
    @jax.custom_vjp
    def f(x):
      return x[0]

    def f_fwd(x):
      return f(x), None

    def f_bwd(_, z_bar):
      return (z_bar, (None, None)),

    f.defvjp(f_fwd, f_bwd)

    jax.grad(f)((1.0, (2.0, 3.0)))  # don't crash

  def test_pytree_nones_returned_by_bwd(self):
    @jax.custom_vjp
    def f(x):
      return x[0]

    def f_fwd(x):
      return f(x), None

    def f_bwd(_, z_bar):
      return (z_bar, (None, None)),

    f.defvjp(f_fwd, f_bwd)

    jax.grad(f)((1.0, (2.0, None)))  # don't crash

  def test_bwd_rule_shape_mismatch(self):
    @jax.custom_vjp
    def foo(x, y):
      return x

    def foo_fwd(x, y):
      return x, None

    def foo_bwd(_, g):
      return jnp.zeros(3), jnp.zeros(3)

    foo.defvjp(foo_fwd, foo_bwd)

    with self.assertRaisesRegex(
        ValueError,
        r'Custom VJP bwd rule attached to foo.*at output\[1\] the bwd rule'
        r' produced an output of type f.*\[3\]'):
      jax.grad(lambda x, y: foo(x, y * y).sum(), 1)(jnp.ones(3), jnp.ones(4))

  def test_bwd_rule_shape_mismatch_disable(self):
    # TODO(mattjj): remove this test when the config option is removed
    @jax.custom_vjp
    def foo(x, y):
      return x

    def foo_fwd(x, y):
      return x, None

    def foo_bwd(_, g):
      return jnp.zeros(3), jnp.zeros(3)

    foo.defvjp(foo_fwd, foo_bwd)

    with config.disable_bwd_checks(True):
      jax.grad(lambda x, y: foo(x, y).sum(), 1)(jnp.ones(3), jnp.ones(4))

  def test_bwd_rule_can_produce_list_or_tuple(self):
    @jax.custom_vjp
    def f(x, y):
      return x * y

    def f_fwd(x, y):
      return f(x, y), (x, y)

    def f_bwd(xy, g):
      x, y = xy
      return [g * y, x * g]  # list, not tuple

    f.defvjp(f_fwd, f_bwd)

    jax.grad(f)(1., 2.)  # don't crash

  def test_optimize_remat(self):
    def fun(x):
      # This array is included to make sure that we handle consts appropriately
      return np.array([1.0])*x

    def fwd(x):
      return np.array([2.0])*x*x/np.array([1.0]), (2 * x,)

    x = jnp.linspace(0, 5.0, 10)
    fwd = custom_derivatives.optimize_remat_of_custom_vjp_fwd(
        fun, api_util.debug_info("custom_vjp fun", fun, (x,), {}),
        fwd, api_util.debug_info("custom_vjp fwd", fwd, (x,), {}))

    self.assertAllClose(jax.jit(fwd)(x)[0], 2*x*x)  # Shouldn't hit custom DCE
    self.assertAllClose(jax.jit(lambda x: fwd(x)[0])(x), x)  # Should be DCEed

  def test_optimize_remat_vmap(self):
    def fun(x):
      return (np.array([1.0])*x)[0]
    def fwd(x):
      return (np.array([2.0])*x*x/np.array([1.0]))[0], (2 * x,)
    x = jnp.linspace(0, 5.0, 10)
    fwd = custom_derivatives.optimize_remat_of_custom_vjp_fwd(
        fun, api_util.debug_info("custom_vjp fun", fun, (x,), {}),
        fwd, api_util.debug_info("custom_vjp fwd", fwd, (x,), {}))
    self.assertAllClose(jax.jit(jax.vmap(fwd))(x)[0], 2*x*x)
    self.assertAllClose(jax.jit(lambda x: jax.vmap(fwd)(x)[0])(x), x)

  def test_optimize_remat_cond(self):
    def fun(x):
      return x
    def fwd(x):
      return x*x, (2 * x,)

    x = jnp.linspace(0, 5.0, 10)
    fwd = custom_derivatives.optimize_remat_of_custom_vjp_fwd(
        fun, api_util.debug_info("custom_vjp fun", fun, (x,), {}),
        fwd, api_util.debug_info("custom_vjp fwd", fwd, (x,), {}))

    def g(x):
      return jax.lax.cond(True, fwd, lambda x: (2.0 * x, (x,)), x)

    self.assertAllClose(jax.jit(g)(x)[0], x*x)
    self.assertAllClose(jax.jit(lambda x: g(x)[0])(x), x)

  def test_optimize_remat_jvp(self):
    def fun(x):
      return x**2
    def fwd_(x):
      return x*x, (2 * x,)

    fwd = custom_derivatives.optimize_remat_of_custom_vjp_fwd(
        fun, api_util.debug_info("custom_vjp fun", fun, (3.2,), {}),
        fwd_, api_util.debug_info("custom_vjp fwd", fwd_, (3.2,), {}))
    calc = jax.jvp(fwd, (3.2,), (1.0,))
    expected = jax.jvp(fwd_, (3.2,), (1.0,))
    self.assertAllClose(calc, expected)

    @jax.jit
    def g(x, t):
      (y, r), (y_dot, r_dot) = jax.jvp(fwd, (x,), (t,))
      return y, y_dot
    calc = g(3.2, 1.0)
    expected = jax.jvp(fun, (3.2,), (1.0,))
    self.assertAllClose(calc, expected)

  def test_optimize_remat_gh21303(self):
    @jax.custom_vjp
    def f(x):
      return jnp.tan(x)

    def f_fwd(x):
      return jnp.sin(x), (x,)

    def f_bwd(res, g):
      x, = res
      cos_x = jnp.cos(x)
      return (cos_x * g,)

    f.defvjp(f_fwd, f_bwd, optimize_remat=True)

    def temp(x):
      out = jax.remat(f)(x)
      out = out ** 2
      return out

    v, g = jax.value_and_grad(temp)(3.2)
    self.assertAllClose(v, jnp.tan(3.2)**2)

  def test_optimize_remat_multiple_args(self):
    def f_(x, y):
      return jnp.sin(x) * y

    @jax.custom_vjp
    def f(x, y):
      return f_(x, y)

    def f_fwd(x, y):
      return f(x, y), (jnp.cos(x), jnp.sin(x), y)

    def f_bwd(res, g):
      cos_x, sin_x, y = res
      return (cos_x * g * y, sin_x * g)

    f.defvjp(f_fwd, f_bwd, optimize_remat=True)
    x, y = 3.2, 1.0
    self.assertAllClose(jax.grad(f)(x, y), jax.grad(f_)(x, y))

  def test_optimize_remat_kwargs(self):
    @jax.custom_vjp
    def f(x, y):
      return jnp.sin(x) * y

    def f_fwd(x, y, *, keyword=False):
      del keyword
      return f(x, y), (jnp.cos(x), jnp.sin(x), y)

    def f_bwd(res, g):
      cos_x, sin_x, y = res
      return (cos_x * g * y, sin_x * g)

    f.defvjp(f_fwd, f_bwd, optimize_remat=True)
    x, y = 3.2, 1.0
    jax.grad(f)(x, y)  # Doesn't error

  def test_optimize_remat_custom_vmap(self):
    # See https://github.com/jax-ml/jax/pull/23000
    @jax.custom_vjp
    def f(x, y):
      return jnp.sin(x) * y

    @jax.custom_batching.custom_vmap
    def f_fwd(x, y):
      return f(x, y), (jnp.cos(x), jnp.sin(x), y)

    @f_fwd.def_vmap
    def f_fwd_vmap(_, in_batched, x, y):
      # Insert a new const here to test the optimize_remat batching rule.
      out = np.array([2.0])*f(x, y)
      out_batched = (True, (True, True, True))
      return (out, (jnp.cos(x), jnp.sin(x), y)), out_batched

    def f_bwd(res, g):
      cos_x, sin_x, y = res
      return (cos_x * g * y, sin_x * g)

    f.defvjp(f_fwd, f_bwd, optimize_remat=True)
    x, y = jnp.linspace(0.0, 1.0, 5), jnp.linspace(2.0, 5.0, 5)
    jax.jit(jax.vmap(jax.grad(f)))(x, y)  # Doesn't error

  def test_dce(self):
    @jax.custom_vjp
    def f(x, y):
      return jnp.sin(x), x + jnp.cos(y)

    def f_fwd(x, y):
      return f(x, y), (jnp.cos(x), jnp.sin(y))

    def f_bwd(res, cts):
      cos_x, sin_y = res
      ct_a, ct_b = cts
      return 2.0 * cos_x * ct_a + 1.5 * ct_b, -0.5 * sin_y * ct_b

    f.defvjp(f_fwd, f_bwd)

    def check_jaxpr(jaxpr, used_outs, includes, excludes):
      dce_jaxpr, _ = pe.dce_jaxpr(jaxpr, used_outs)
      if not dce_jaxpr.eqns:
        assert not includes
        return
      call_jaxpr = dce_jaxpr.eqns[0].params["call_jaxpr"]
      for prim in includes:
        assert any(eqn.primitive == prim for eqn in call_jaxpr.eqns)
      for prim in excludes:
        assert all(eqn.primitive != prim for eqn in call_jaxpr.eqns)

    x, y = 0.1, -1.3
    jaxpr = jax.make_jaxpr(f)(x, y)
    check_jaxpr(jaxpr, [True, True], [lax.sin_p, lax.cos_p], [])
    check_jaxpr(jaxpr, [True, False], [lax.sin_p], [lax.cos_p])
    check_jaxpr(jaxpr, [False, True], [lax.cos_p], [lax.sin_p])
    check_jaxpr(jaxpr, [False, False], [], [lax.sin_p, lax.cos_p])

    def dce_jaxpr_as_fun(jaxpr, used_outs):
      jaxpr_, _ = pe.dce_jaxpr(jaxpr, used_outs)
      fun = core.jaxpr_as_fun(jaxpr_)
      return lambda *args: fun(*args)[0]

    f0 = dce_jaxpr_as_fun(jaxpr, [True, False])
    f1 = dce_jaxpr_as_fun(jaxpr, [False, True])
    self.assertAllClose(
        api.grad(f0, argnums=(0, 1))(x, y), (2.0 * jnp.cos(x), 0.0))
    self.assertAllClose(
        api.grad(f1, argnums=(0, 1))(x, y), (1.5, -0.5 * jnp.sin(y)))

  def test_resolve_kwargs_error_message(self):
    @jax.custom_vjp
    def f(x, y, *, z=None):
      return jnp.sin(x), x + jnp.cos(y)

    def f_fwd(x, y):
      self.fail("should not be executed")

    def f_bwd(res, cts):
      self.fail("should not be executed")

    f.defvjp(f_fwd, f_bwd)

    with self.assertRaisesRegex(
        TypeError,
        r"missing a required argument: 'y'"
    ):
      f(0.5)

    with self.assertRaisesRegex(
        TypeError,
        "The following keyword arguments could not be resolved to positions: z"
    ):
      f(0.5, 0.1, z=1.0)

  def test_pretty_print(self):
    @jax.custom_vjp
    def f(x):
      return x + 1

    def f_fwd(x):
      return f(x), ()

    def f_bwd(_, g):
      return g
    f.defvjp(f_fwd, f_bwd)

    x = jnp.array([4.2], dtype=jnp.float32)
    jaxpr = jax.make_jaxpr(f)(x)
    actual = jaxpr.pretty_print(use_color=False)
    expected = textwrap.dedent(
        """
        { lambda ; a:f32[1]. let
            b:f32[1] = custom_vjp_call[
              name=f
              bwd=f_bwd
              call_jaxpr={ lambda ; c:f32[1]. let d:f32[1] = add c 1.0:f32[] in (d,) }
              fwd=f_fwd
              symbolic_zeros=False
            ] a
          in (b,) }
        """).strip()
    self.assertEqual(actual, expected)

  def test_custom_lin_pretty_print(self):
    @jax.custom_vjp
    def f(x):
      return x + 1

    def f_fwd(x):
      return f(x), ()

    def f_bwd(_, g):
      return g
    f.defvjp(f_fwd, f_bwd)

    x = jnp.array([4.2], dtype=jnp.float32)
    jaxpr = jax.make_jaxpr(lambda x: jax.jvp(f, (x,), (x,)))(x)
    jaxpr, _ = pe.dce_jaxpr(jaxpr, [False, True])
    actual = jaxpr.pretty_print(use_color=False)
    expected = textwrap.dedent(
        """
        { lambda ; a:f32[1]. let
            b:f32[1] = custom_lin[
              bwd=f_bwd
              in_zeros=[False]
              num_res=0
              symbolic_zeros=False
            ] a
          in (b,) }
        """).strip()
    self.assertEqual(actual, expected)

  def test_defvjp_with_logs(self):
    @jax.custom_vjp
    def f(x, y):
      return jnp.sin(x) * y

    def f_fwd(x, y):
      return f(x, y), (jnp.cos(x), jnp.sin(x), y)

    def f_bwd(res, g):
      cos_x, sin_x, y = res
      return (cos_x * g * y, sin_x * g), {'f': {'ct_out': g, 'y': y}}

    f.defvjp_with_logs(f_fwd, f_bwd)

    _, f_vjp = jax.vjp(f, 1.0, 2.0)
    (x_ct, y_ct), logs = f_vjp.with_logs(1.0)
    self.assertAllClose(x_ct, jnp.cos(1.0) * 2.0)
    self.assertAllClose(y_ct, jnp.sin(1.0))
    self.assertAllClose(logs, {'f': {'ct_out': 1.0, 'y': 2.0}},
                        check_dtypes=False)
    x_ct2, _ = f_vjp(1.0)  # plain call drops the logs without error
    self.assertAllClose(x_ct2, jnp.cos(1.0) * 2.0)
    self.assertAllClose(jax.grad(f)(1.0, 2.0), jnp.cos(1.0) * 2.0,
                        check_dtypes=False)

    _, logsj = jax.vjp(jax.jit(f), 1.0, 2.0)[1].with_logs(1.0)
    self.assertAllClose(logsj['f']['y'], 2.0, check_dtypes=False)
    _, logst = jax.jit(
        lambda x, y, ct: jax.vjp(f, x, y)[1].with_logs(ct))(1.0, 2.0, 1.0)
    self.assertAllClose(logst['f']['y'], 2.0, check_dtypes=False)

    def f_scan(xs):
      c, _ = jax.lax.scan(lambda c, x: (c + f(x, 2.0), None), 0., xs)
      return c
    xs = jnp.arange(1., 4.)
    cts, logss = jax.vjp(f_scan, xs)[1].with_logs(1.0)
    self.assertAllClose(cts[0], 2.0 * jnp.cos(xs))
    self.assertEqual(logss['f']['ct_out'].shape, (3,))
    self.assertArraysAllClose(logss['f']['y'], jnp.full((3,), 2.0),
                              check_dtypes=False)

    (x_cts, _), logsv = jax.vmap(
        lambda x, y, ct: jax.vjp(f, x, y)[1].with_logs(ct))(
            xs, jnp.full((3,), 2.0), jnp.ones(3))
    self.assertAllClose(x_cts, 2.0 * jnp.cos(xs))
    self.assertEqual(logsv['f']['y'].shape, (3,))

    r = jax.grad(lambda x: jax.vmap(f, in_axes=(0, None))(x, 2.0).sum())(xs)
    self.assertAllClose(r, 2.0 * jnp.cos(xs))
    _, logsvm = jax.vjp(
        lambda x: jax.vmap(f, in_axes=(0, None))(x, 2.0), xs
        )[1].with_logs(jnp.ones(3))
    self.assertEqual(logsvm['f']['ct_out'].shape, (3,))

    fr = jax.checkpoint(lambda x, y: f(x, y) * 3.)
    (x_ct, _), logsr = jax.vjp(fr, 1.0, 2.0)[1].with_logs(1.0)
    self.assertAllClose(x_ct, 3.0 * jnp.cos(1.0) * 2.0, check_dtypes=False)
    self.assertAllClose(logsr['f']['ct_out'], 3.0, check_dtypes=False)

  def test_defvjp_with_logs_nondiff_argnums_and_none_logs(self):
    g = jax.custom_vjp(lambda n, x: x * n, nondiff_argnums=(0,))
    g.defvjp_with_logs(lambda n, x: (g(n, x), None),
                       lambda n, res, ct: ((ct * n,), {'g': ct * n}))
    (x_ct,), logs = jax.vjp(lambda x: g(3.0, x), 2.0)[1].with_logs(1.0)
    self.assertAllClose(x_ct, 3.0, check_dtypes=False)
    self.assertAllClose(logs['g'], 3.0, check_dtypes=False)

    h = jax.custom_vjp(lambda x: x * 2.)
    h.defvjp_with_logs(lambda x: (h(x), None), lambda _, ct: ((2. * ct,), None))
    (ct,), logs = jax.vjp(h, 1.0)[1].with_logs(1.0)
    self.assertAllClose(ct, 2.0, check_dtypes=False)
    self.assertEqual(logs, {})

  def test_defvjp_with_logs_bad_return_errors(self):
    @jax.custom_vjp
    def e(x):
      return x
    e.defvjp_with_logs(lambda x: (e(x), None), lambda _, ct: (ct,))
    with self.assertRaisesRegex(TypeError, "must produce a pair"):
      jax.grad(e)(1.0)

    @jax.custom_vjp
    def e2(x):
      return x
    e2.defvjp_with_logs(lambda x: (e2(x), None), lambda _, ct: ((ct,), [1.0]))
    with self.assertRaisesRegex(TypeError, "None or a dict"):
      jax.grad(e2)(1.0)

  def test_linear_transpose_of_jvp_and_linearize_of_vmap(self):
    @jax.custom_vjp
    def f(x):
      return jnp.sin(x)
    f.defvjp(lambda x: (jnp.sin(x), jnp.cos(x)), lambda c, g: (c * g,))

    xs = jnp.arange(3.)
    f_jvp = lambda t: jax.jvp(jax.vmap(f), (xs,), (t,))[1]
    _, f_lin = jax.linearize(jax.vmap(f), xs)
    for g in [f_jvp, f_lin]:
      ct, = jax.linear_transpose(g, xs)(jnp.ones(3))
      self.assertAllClose(ct, jnp.cos(xs))

  def _shared_output_fun(self, fwd_out0=lambda x, y: y, generic_batching=False):
    @jax.custom_vjp
    def f(x, y):
      return y, x * y
    f.defvjp(lambda x, y: ((fwd_out0(x, y), x * y), (x, y)),
             lambda res, cts: (cts[1] * res[1], cts[0] + cts[1] * res[0]),
             generic_batching=generic_batching)
    return f

  def test_vmap_shared_output_error(self):
    f = self._shared_output_fun()
    xs = jnp.arange(3.)
    loss = lambda y: sum(o.sum() for o in jax.vmap(f, (0, None))(xs, y))
    with self.assertRaisesRegex(ValueError, "shared across the batch"):
      jax.grad(loss)(2.)
    with self.assertRaisesRegex(ValueError, "shared across the batch"):
      jax.jit(jax.grad(loss))(2.)
    g = jax.grad(lambda y: jax.vmap(f, (0, None))(xs, y)[1].sum())
    self.assertAllClose(g(2.), 3.)
    self.assertAllClose(jax.jit(g)(2.), 3.)

  def test_vmap_shared_output_generic_batching(self):
    f = self._shared_output_fun(generic_batching=True)
    xs = jnp.arange(3.)
    loss = lambda y: sum(o.sum() for o in jax.vmap(f, (0, None))(xs, y))
    self.assertAllClose(jax.grad(loss)(2.), 6.)
    self.assertAllClose(jax.jit(jax.grad(loss))(2.), 6.)

  def test_vmap_overbatched_fwd_generic_batching(self):
    f = self._shared_output_fun(lambda x, y: y * (1. + 0. * x),
                                generic_batching=True)
    xs = jnp.arange(3.)
    loss = lambda y: sum(o.sum() for o in jax.vmap(f, (0, None))(xs, y))
    self.assertAllClose(jax.grad(loss)(2.), 6.)

  def test_vmap_shared_output_with_accums(self):
    def shared_output_fun(generic_batching):
      @jax.custom_vjp
      def f(x, y):
        return y, x * y
      def f_bwd(res, cts, x_acc, y_acc):
        x_acc.accum(cts[1] * res[1])
        y_acc.accum(cts[0] + cts[1] * res[0])
      f.defvjp_with_accums(lambda x, y: ((y, x * y), (x, y)), f_bwd,
                           generic_batching=generic_batching)
      return f

    xs = jnp.arange(3.)
    f = shared_output_fun(generic_batching=False)
    loss = lambda y: sum(o.sum() for o in jax.vmap(f, (0, None))(xs, y))
    with self.assertRaisesRegex(ValueError, "shared across the batch"):
      jax.grad(loss)(2.)
    f = shared_output_fun(generic_batching=True)
    loss = lambda y: sum(o.sum() for o in jax.vmap(f, (0, None))(xs, y))
    self.assertAllClose(jax.grad(loss)(2.), 6.)
    self.assertAllClose(jax.jit(jax.grad(loss))(2.), 6.)


  def test_grad_jit_reading_local_ref(self):
    @jax.custom_vjp
    def h(x):
      return x
    h.defvjp(lambda x: (x, None), lambda _, g: (g,))

    @jax.jit
    def f(x):
      ref = jax.new_ref(0.)
      return h(ref[...])

    g = lambda x: f(x) + jnp.sin(x)
    self.assertAllClose(jax.grad(f)(1.), 0., check_dtypes=False)
    self.assertAllClose(jax.jit(jax.grad(f))(1.), 0., check_dtypes=False)
    self.assertAllClose(jax.grad(g)(1.), jnp.cos(1.), check_dtypes=False)
    self.assertAllClose(jax.jit(jax.grad(g))(1.), jnp.cos(1.),
                        check_dtypes=False)
    if config.remat3.value:
      self.assertAllClose(jax.grad(jax.remat(g))(1.), jnp.cos(1.),
                          check_dtypes=False)

  def test_grad_hop_reading_local_ref(self):
    @jax.custom_vjp
    def h(x):
      return x
    h.defvjp(lambda x: (x, None), lambda _, g: (g,))
    fresh = lambda: h(jax.new_ref(0.)[...])
    sg = lax.stop_gradient

    fs = dict(
        cond=lambda x: lax.cond(sg(x) > 0, lambda x: fresh() + 0. * sg(x),
                                lambda x: fresh() + 0. * sg(x), x),
        scan_const=lambda x: lax.scan(lambda c, _: (c, fresh() + 0. * sg(x)),
                                      0., None, length=2)[1].sum(),
        scan_xs=lambda x: lax.scan(lambda c, xi: (c, fresh() + 0. * sg(xi)),
                                   0., jnp.stack([x, x]))[1].sum(),
        jit_in_shard_map=lambda x: jax.shard_map(
            jax.jit(lambda x: h(jax.new_ref(jnp.zeros_like(sg(x)))[...])
                    + 0. * sg(x)),
            mesh=jax.make_mesh((1,), ('i',)), in_specs=jax.P(),
            out_specs=jax.P())(x))
    for name, f in fs.items():
      with self.subTest(name):
        g = lambda x: f(x) + jnp.sin(x)
        self.assertAllClose(jax.grad(g)(1.), jnp.cos(1.), check_dtypes=False)
        self.assertAllClose(jax.jit(jax.grad(g))(1.), jnp.cos(1.),
                            check_dtypes=False)

  def test_literal_input_in_fwd(self):
    @jax.custom_vjp
    def f(x, y):
      return x * y

    def f_fwd(x, y):
      self.assertIsInstance(y, jax.Array)
      return x * y, (x, y)

    def f_bwd(res, g):
      x, y = res
      return g * y, g * x

    f.defvjp(f_fwd, f_bwd)

    for y in [2.0, np.array(2.0)]:
      g = jax.jit(lambda x: f(x, y))
      self.assertAllClose(jax.grad(g)(3.0), 2.0, check_dtypes=False)

  def test_constant_array_residual_in_bwd(self):
    @jax.custom_vjp
    def f(x):
      return x

    def f_fwd(x):
      mask = jnp.array(np.array([[1, 2], [3, 4]], dtype=np.int32),
                       dtype=jnp.int32)
      return x, mask

    def f_bwd(mask, g):
      self.assertIsInstance(mask, jax.Array)
      def body(i, acc):
        return acc + g * mask[i, 0].astype(g.dtype)
      return (jax.lax.fori_loop(0, 2, body, jnp.zeros_like(g)),)

    f.defvjp(f_fwd, f_bwd)

    self.assertAllClose(jax.grad(jax.jit(f))(3.0), 4.0, check_dtypes=False)
    self.assertAllClose(jax.jit(jax.grad(jax.jit(f)))(3.0), 4.0,
                        check_dtypes=False)

  @staticmethod
  def _make_perturbed_residual_layer():
    @tree_util.register_static
    class Flag(int):
      pass

    @jax.custom_vjp
    def layer(x, w):
      return x * w

    def fwd(x, w):
      res = (
          (x.value if w.perturbed else None),
          (w.value if x.perturbed else None),
          Flag(w.perturbed),
      )
      return x.value * w.value, res

    def bwd(res, g):
      x, w, w_perturbed = res
      dx = None if w is None else g * w
      dw = g * x if w_perturbed else jnp.zeros_like(g)
      return dx, dw

    layer.defvjp(fwd, bwd, symbolic_zeros=True)
    return layer

  @parameterized.named_parameters(
      ('jit', 'jit', False),
      ('remat2', 'checkpoint', False),
      ('remat3', 'checkpoint', True),
      ('partial_eval', 'pe', False),
  )
  def test_symbolic_zeros_staged_perturbed_residual_tree(
      self, mode, use_remat3):
    # Regression test for https://github.com/jax-ml/jax/issues/43434
    layer = self._make_perturbed_residual_layer()
    with config.remat3(use_remat3):
      if mode == 'jit':
        f = jax.jit(layer)
      elif mode == 'checkpoint':
        f = jax.checkpoint(layer)
      else:
        closed = jax.make_jaxpr(layer)(3.0, 2.0)
        _, jaxpr_unk, _, _ = pe.partial_eval_jaxpr_nounits(
            closed, (True, True), instantiate=False)
        f = lambda x, w: core.jaxpr_as_fun(jaxpr_unk)(x, w)[0]

      # Distinct patterns (True, True) -> (True, False) and memo hit A -> B -> A.
      loss_aba = lambda x, w: f(f(f(x, w), 5.0), w) + f(7.0, w)
      expected_aba = jax.grad(
          lambda x, w: layer(layer(layer(x, w), 5.0), w) + layer(7.0, w),
          argnums=(0, 1))(3.0, 2.0)
      self.assertAllClose(jax.grad(loss_aba, argnums=(0, 1))(3.0, 2.0),
                          expected_aba, check_dtypes=False)
      self.assertAllClose(jax.jit(jax.grad(loss_aba, argnums=(0, 1)))(3.0, 2.0),
                          expected_aba, check_dtypes=False)

  def test_symbolic_zeros_staged_interleaved_pullbacks(self):
    layer = self._make_perturbed_residual_layer()
    f = jax.jit(layer)

    _, pb_tt = jax.vjp(f, 3.0, 2.0)
    self.assertAllClose(jax.grad(lambda x: f(x, 5.0))(3.0), 5.0,
                        check_dtypes=False)
    self.assertAllClose(pb_tt(1.0), (2.0, 3.0), check_dtypes=False)

  def test_symbolic_zeros_staged_vmap(self):
    layer = self._make_perturbed_residual_layer()
    xs = jnp.array([3.0, 4.0], dtype=jnp.float32)
    w, five = jnp.float32(2.0), jnp.float32(5.0)
    c = jnp.array([1.0, 2.0], dtype=jnp.float32)

    def loss_with(vf):
      return lambda xs, w: vf(vf(vf(xs, w), five), w).sum() + vf(c, w).sum()

    expected = jax.grad(
        loss_with(jax.vmap(layer, in_axes=(0, None))), argnums=(0, 1))(xs, w)
    staged = core.jaxpr_as_fun(jax.make_jaxpr(layer)(xs[0], w))
    for vf in [
        jax.jit(jax.vmap(layer, in_axes=(0, None))),
        lambda xs, w: jax.vmap(lambda x: staged(x, w)[0])(xs),
    ]:
      self.assertAllClose(jax.grad(loss_with(vf), argnums=(0, 1))(xs, w),
                          expected, check_dtypes=False)

  def test_symbolic_zeros_staged_dce_and_accums(self):
    @tree_util.register_static
    class Flag(int):
      pass

    @jax.custom_vjp
    def pair_layer(x, w):
      return x * w, jnp.sin(x) + jnp.cos(w)

    def pair_fwd(x, w):
      res = (x.value, w.value, Flag(1)) if w.perturbed else (w.value, Flag(0))
      return pair_layer(x.value, w.value), res

    def pair_bwd(res, g):
      g0, _ = g
      if res[-1]:
        x, w, _ = res
        return g0 * w, g0 * x
      w, _ = res
      return g0 * w, None

    pair_layer.defvjp(pair_fwd, pair_bwd, symbolic_zeros=True)
    jaxpr = jax.make_jaxpr(pair_layer)(3.0, 2.0)
    dce_jaxpr, _ = pe.dce_jaxpr(jaxpr.jaxpr, [True, False])
    f_dce = lambda x, w: core.eval_jaxpr(dce_jaxpr, jaxpr.consts, x, w)[0]
    self.assertAllClose(
        jax.grad(lambda x, w: f_dce(f_dce(f_dce(x, w), 5.0), w),
                 argnums=(0, 1))(3.0, 2.0),
        (20.0, 60.0), check_dtypes=False)

    @jax.custom_vjp
    def layer_acc(x, w):
      return x * w

    def acc_fwd(x, w):
      res = (x.value, w.value, Flag(1)) if w.perturbed else (w.value, Flag(0))
      return x.value * w.value, res

    def acc_bwd(res, g, x_acc, w_acc):
      if res[-1]:
        x, w, _ = res
        x_acc.accum(g * w)
        w_acc.accum(g * x)
      else:
        w, _ = res
        x_acc.accum(g * w)

    layer_acc.defvjp_with_accums(acc_fwd, acc_bwd, symbolic_zeros=True)
    f_jit = jax.jit(layer_acc)
    _, pb = jax.vjp(lambda x, w: f_jit(f_jit(x, w), 5.0),
                    jnp.float32(3.0), jnp.float32(2.0))
    x_ref = jax.new_ref(jnp.float32(1.0))
    w_ref = jax.new_ref(jnp.float32(2.0))
    pb.with_refs(x_ref, w_ref)(jnp.float32(1.0))
    self.assertAllClose(x_ref[...], 11.0, check_dtypes=False)
    self.assertAllClose(w_ref[...], 17.0, check_dtypes=False)

@jtu.with_config(jax_custom_vjp3=True)
class CustomVJP3Test(CustomVJPTest):

  # regress these, hope no one cares
  def test_python_control_flow(self): pass
  def test_dce(self): pass

  def test_validating_custom_pytree_node(self):
    c = jnp.float32(2.0)

    @jax.custom_vjp
    def f(node, y):
      return CheckingNode(node.a * y + c, jnp.sin(node.b))

    def f_fwd(node, y):
      return f(node, y), (node, y)

    def f_bwd(res, g):
      node, y = res
      return (CheckingNode(g.a * y, g.b * jnp.cos(node.b)), g.a * node.a)

    f.defvjp(f_fwd, f_bwd)

    node = CheckingNode(jnp.float32(3.0), jnp.float32(1.0))
    y = jnp.float32(4.0)
    ys = jnp.arange(3, dtype=jnp.float32)

    out = f(node, y)
    self.assertAllClose(out.a, 14.0, check_dtypes=False)
    self.assertAllClose(out.b, jnp.sin(1.0), check_dtypes=False)
    out_jit = jax.jit(f)(node, y)
    self.assertAllClose((out_jit.a, out_jit.b), (out.a, out.b))
    out_vmap = jax.vmap(f, in_axes=(None, 0))(node, ys)
    self.assertAllClose(out_vmap.a, 3.0 * ys + 2.0, check_dtypes=False)

    # grad wrt y of .a only (node gets zero tangent, .b gets zero cotangent)
    loss_y = lambda n, y_: f(n, y_).a
    self.assertAllClose(jax.grad(loss_y, argnums=1)(node, y), 3.0,
                        check_dtypes=False)
    self.assertAllClose(jax.jit(jax.grad(loss_y, argnums=1))(node, y), 3.0,
                        check_dtypes=False)
    self.assertAllClose(
        jax.grad(jax.remat(loss_y), argnums=1)(node, y), 3.0,
        check_dtypes=False)
    g_node, g_y = jax.grad(loss_y, argnums=(0, 1))(node, y)
    self.assertAllClose((g_node.a, g_node.b, g_y), (4.0, 0.0, 3.0),
                        check_dtypes=False)

    # vmap of grad and grad of vmap, which batch the rules
    self.assertAllClose(
        jax.vmap(jax.grad(loss_y, argnums=1), in_axes=(None, 0))(node, ys),
        3.0 * jnp.ones(3), check_dtypes=False)
    self.assertAllClose(
        jax.grad(lambda y_: jax.vmap(loss_y, in_axes=(None, 0))(node, y_).sum())(ys),
        3.0 * jnp.ones(3), check_dtypes=False)

    # bwd returning None for CheckingNode argument
    @jax.custom_vjp
    def h(node, y):
      return node.a * y
    h.defvjp(lambda n, y_: (h(n, y_), (n, y_)),
             lambda res, g: (None, g * res[0].a))
    self.assertAllClose(jax.grad(h, argnums=1)(node, y), 3.0,
                        check_dtypes=False)

  def test_validating_custom_pytree_node_nondiff(self):
    @partial(jax.custom_vjp, nondiff_argnums=(0, 2))
    def f(scale, node, unhashable, y):
      return CheckingNode(scale * node.a * y, unhashable[0] * node.b)

    def f_fwd(scale, node, unhashable, y):
      return f(scale, node, unhashable, y), (node, y)

    def f_bwd(scale, unhashable, res, g):
      node, y = res
      return CheckingNode(scale * g.a * y, unhashable[0] * g.b), scale * g.a * node.a

    f.defvjp(f_fwd, f_bwd)

    node = CheckingNode(jnp.float32(3.0), jnp.float32(1.0))
    y = jnp.float32(4.0)
    ys = jnp.arange(3, dtype=jnp.float32)
    unhashable = [5.0]
    loss = lambda n, y_: (lambda o: o.a + o.b)(f(2.0, n, unhashable, y_))
    g_node, g_y = jax.grad(loss, argnums=(0, 1))(node, y)
    self.assertAllClose((g_node.a, g_node.b, g_y), (8.0, 5.0, 6.0),
                        check_dtypes=False)
    g_node, g_y = jax.jit(jax.grad(loss, argnums=(0, 1)))(node, y)
    self.assertAllClose((g_node.a, g_node.b, g_y), (8.0, 5.0, 6.0),
                        check_dtypes=False)
    g_ys = jax.vmap(jax.grad(loss, argnums=1), in_axes=(None, 0))(node, ys)
    self.assertAllClose(g_ys, 6.0 * jnp.ones(3), check_dtypes=False)
    g_ys = jax.grad(jax.remat(loss), argnums=1)(node, y)
    self.assertAllClose(g_ys, 6.0, check_dtypes=False)

  def test_bwd_rule_non_prefix_output_error(self):
    @jax.custom_vjp
    def f(x):
      return x[0]
    f.defvjp(lambda x: (f(x), None), lambda _, g: ((g, g, g),))
    with self.assertRaisesRegex(ValueError, "isn't a prefix of the args"):
      jax.grad(f)((1., 2.))

  def test_validating_custom_pytree_node_defremat(self):
    @jax.custom_vjp
    def f(node, y):
      return CheckingNode(node.a * y, jnp.sin(node.b))

    def f_fwd(node, y):
      return f(node, y), node

    def f_rem(node, node_, y):
      del node_
      return f(node, y), CheckingNode(node.a, jnp.cos(node.b))

    def f_bwd(res, g):
      return (CheckingNode(g.a * 4.0, g.b * res.b), g.a * res.a)

    f.defremat(f_fwd, f_rem, f_bwd)

    node = CheckingNode(jnp.float32(3.0), jnp.float32(1.0))
    y = jnp.float32(4.0)
    loss = lambda n, y_: (lambda o: o.a + o.b)(f(n, y_))
    expected = (4.0, jnp.cos(1.0), 3.0)
    for g in [jax.grad(loss, argnums=(0, 1)),
              jax.grad(jax.remat(loss), argnums=(0, 1)),
              jax.jit(jax.grad(jax.remat(loss), argnums=(0, 1)))]:
      g_node, g_y = g(node, y)
      self.assertAllClose((g_node.a, g_node.b, g_y), expected,
                          check_dtypes=False)
    ys = jnp.arange(3, dtype=jnp.float32)
    g_ys = jax.vmap(jax.grad(jax.remat(loss), argnums=1), in_axes=(None, 0))(node, ys)
    self.assertAllClose(g_ys, 3.0 * jnp.ones(3), check_dtypes=False)

  def test_pretty_print(self):
    @jax.custom_vjp
    def f(x):
      return x + 1

    def f_fwd(x):
      return f(x), ()

    def f_bwd(_, g):
      return g
    f.defvjp(f_fwd, f_bwd)

    x = jnp.array([4.2], dtype=jnp.float32)
    jaxpr = jax.make_jaxpr(f)(x)
    actual = jaxpr.pretty_print(use_color=False)
    expected = textwrap.dedent(
        """
        { lambda ; a:f32[1]. let
            b:f32[1] = CustomVJPTraced[
              name=f
              call_jaxpr={ lambda ; c:f32[1]. let d:f32[1] = add c 1.0:f32[] in (d,) }
              fwd=f_fwd
              bwd=f_bwd
              symbolic_zeros=False
            ] a
          in (b,) }
        """).strip()
    self.assertEqual(actual, expected)

  def test_custom_lin_pretty_print(self):
    @jax.custom_vjp
    def f(x):
      return x + 1

    def f_fwd(x):
      return f(x), ()

    def f_bwd(_, g):
      return g
    f.defvjp(f_fwd, f_bwd)

    x = jnp.array([4.2], dtype=jnp.float32)
    jaxpr = jax.make_jaxpr(lambda x: jax.jvp(f, (x,), (x,)))(x)
    jaxpr, _ = pe.dce_jaxpr(jaxpr, [False, True])
    actual = jaxpr.pretty_print(use_color=False)
    expected = textwrap.dedent(
        """
        { lambda ; a:f32[1]. let
            b:f32[1] = CustomVJPTraced.linearized[
              nz_in_flat=(True,)
              nz_out_flat=(True,)
            ] a
          in (b,) }
        """).strip()
    self.assertEqual(actual, expected)

  # vmap closure: supported by promoting closed-over tracers to explicit args
  def test_closed_over_vmap_tracer(self):
    def outer(x):
      @jax.custom_vjp
      def f(y):
        return x * y
      def f_fwd(y):
        return f(y), jnp.cos(y)
      def f_rev(cos_y, g):
        return (cos_y * g,)
      f.defvjp(f_fwd, f_rev)
      return f

    @api.vmap
    def g(x):
      return outer(x)(3.)

    ans = g(np.arange(3.))
    expected = np.arange(3.) * 3
    self.assertAllClose(ans, expected, check_dtypes=False)

  def test_closed_over_tracer3(self):
    def outer(x):
      @jax.custom_vjp
      def f(y):
        return x * y
      def f_fwd(y):
        return f(y), (x, jnp.cos(y))
      def f_rev(res, g):
        x, cos_y = res
        return (cos_y * g * x,)
      f.defvjp(f_fwd, f_rev)
      return api.grad(f)

    @api.vmap
    def g(x):
      return outer(x)(3.)

    ans = g(np.arange(3.))
    expected = np.cos(3.) * np.arange(3.)
    self.assertAllClose(ans, expected, check_dtypes=False)

  def test_closed_over_tracer_grad_error(self):
    def outer(c, x):
      @jax.custom_vjp
      def f(y):
        return c * y
      f.defvjp(lambda y: (c * y, (y,)), lambda res, g: (c * g,))
      return f(x)

    with self.assertRaisesRegex(Exception, "closed-over value"):
      api.vmap(api.grad(outer, argnums=0))(jnp.arange(3.) + 1., jnp.arange(3.))

  def test_closed_over_vmap_tracer_remat(self):
    def outer(c, x):
      @jax.custom_vjp
      def f(y):
        return c * y
      f.defvjp(lambda y: (c * y, (y,)), lambda res, g: (c * g,))
      return jax.remat(f)(x)

    ans = api.vmap(api.grad(outer, argnums=1))(jnp.arange(3.) + 1.,
                                               jnp.arange(3.))
    self.assertAllClose(ans, jnp.arange(3.) + 1., check_dtypes=False)

  def test_closure_with_vmap2(self):
    # https://github.com/jax-ml/jax/issues/8783
    def h(z):
      def f(x):
        @jax.custom_vjp
        def g(y):
          return x * y

        def g_fwd(y):
          return x * y, (x, x * y, y)
        def g_rev(res, w_bar):
          x, *_ = res
          return (x * w_bar,)
        g.defvjp(g_fwd, g_rev)

        return g(z)

      return jax.vmap(f)(jnp.arange(3., dtype='float32')).sum()

    # Closing over a vmap tracer in the fwd rule, with vmap inside grad, isn't
    # supported: the fwd rule's residuals capture the tracer, which is out of
    # scope by the time the backward pass runs.
    with self.assertRaisesRegex(UnexpectedTracerError, "unexpected tracer"):
      jtu.check_grads(h, (jnp.float32(3.14),), order=1, modes=['rev'])

  def test_overbatched_fwd_rule_error(self):
    # The batchedness of an application under vmap is inferred from the primal
    # function alone; a fwd rule with more-batched outputs (here, a batched
    # value where the primal output is an unbatched constant) raises a
    # pointed error.
    @jax.custom_vjp
    def f(x):
      return np.zeros(x.shape, x.dtype)

    def f_fwd(x):
      return x * 0., None

    def f_bwd(res, g):
      return (g,)
    f.defvjp(f_fwd, f_bwd)

    with self.assertRaisesRegex(ValueError,
                                "fwd rule of f.*batched along the mapped"):
      jax.grad(lambda x: jax.vmap(f)(x).sum())(jnp.arange(3.))

  # improved error message (classic raises "CustomVJPPrimal ... is not a valid
  # JAX type" here instead)
  # improved error message
  def test_fwd_rule_primal_out_type_doesnt_match_primal_error_message(self):
    def scan_apply(f, x):
      y, _ = jax.lax.scan(lambda x, _: (f(x), None), x, None, length=1)
      return y

    @jax.custom_vjp
    def f(x):
      return x

    def f_fwd(x):
      return (x, x), None

    def f_bwd(_, y_bar):
      return (y_bar,)

    f.defvjp(f_fwd, f_bwd)

    self.assertRaisesRegex(
        TypeError,
        "Custom VJP fwd rule f_fwd for function f must produce a pair ",
        lambda: jax.grad(lambda x: scan_apply(f, x))(jnp.float32(1.)))

    def f_fwd2(x):
      return jnp.zeros((3, *x.shape), x.dtype), None

    def f_bwd2(_, y_bar):
      return (y_bar,)

    f.defvjp(f_fwd2, f_bwd2)

    self.assertRaisesRegex(
        TypeError,
        r"got fwd output type float32\[3\] which doesn't match",
        lambda: jax.grad(lambda x: scan_apply(f, x))(jnp.float32(1.)))

  def test_expand_stages_call_without_inlining(self):
    # lowering stages the traced primal as a single eval_jaxpr call rather than
    # retracing it eqn-by-eqn
    @jax.custom_vjp
    def f(x):
      for _ in range(10):
        x = jnp.sin(x)
      return x
    f.defvjp(lambda x: (f(x), x), lambda x, g: (g,))

    hi = jax.jit(f).trace(1.).jaxpr
    lo = pe.lower_jaxpr2(hi.jaxpr)
    eqn, = lo.eqns
    self.assertIs(eqn.primitive, pe.eval_jaxpr_p)
    self.assertLen(eqn.params['call_jaxpr'].eqns, 10)

  def test_hityped_tracers(self):
    # A custom_vjp'd function and its rules can take and return hi-typed
    # values, seeing single hi-typed tracers rather than containers of
    # tracers, including hi-typed residuals and cotangents.
    @dataclasses.dataclass(frozen=True)
    class Pair:
      a: jax.Array
      b: jax.Array

    @dataclasses.dataclass(frozen=True)
    class PairTy(hijax.HiType):
      ty: core.ShapedArray

      def str_short(self, **_):
        return f'Pair[{self.ty.str_short()}]'
      def lo_ty(self):
        return [self.ty, self.ty]
      def lower_val(self, p):
        return [p.a, p.b]
      def raise_val(self, a, b):
        return Pair(a, b)
      def to_tangent_aval(self):
        return PairTy(self.ty.to_tangent_aval())
    hijax.register_hitype(Pair, lambda p: PairTy(core.typeof(p.a)))

    class PairProd(hijax.HiPrim):
      def __init__(self, pair_aval):
        self.in_avals = (pair_aval,)
        self.out_aval = pair_aval.ty
        self.params = {}
        super().__init__()

      def expand(self, p):
        return p.a * p.b

    class PairSwapScale(hijax.HiPrim):
      def __init__(self, pair_aval, s_aval):
        self.in_avals = (pair_aval, s_aval)
        self.out_aval = pair_aval
        self.params = {}
        super().__init__()

      def expand(self, p, s):
        return Pair(s * p.b, s * p.a)

    pair_prod = lambda p: PairProd(core.typeof(p))(p)
    seen = {}

    @jax.custom_vjp
    def f(p, y):
      seen['f'] = type(p), core.typeof(p)
      return pair_prod(p) * y

    def f_fwd(p, y):
      seen['fwd'] = type(p), core.typeof(p)
      return f(p, y), (p, y)  # hi-typed residual

    def f_bwd(res, g):
      p, y = res
      seen['bwd'] = type(p), core.typeof(p)
      ct_p = PairSwapScale(core.typeof(p), core.typeof(g))(p, g * y)
      return ct_p, pair_prod(p) * g  # hi-typed cotangent
    f.defvjp(f_fwd, f_bwd)

    p = Pair(jnp.float32(2.), jnp.float32(3.))
    y = jnp.float32(5.)

    self.assertAllClose(jax.jit(f)(p, y), 30., check_dtypes=False)
    dp, dy = jax.jit(jax.grad(f, argnums=(0, 1)))(p, y)
    self.assertAllClose(dp.a, 15., check_dtypes=False)  # d/da (a*b*y) = b*y
    self.assertAllClose(dp.b, 10., check_dtypes=False)  # d/db (a*b*y) = a*y
    self.assertAllClose(dy, 6., check_dtypes=False)     # d/dy (a*b*y) = a*b
    for where, (ty, aval) in seen.items():
      self.assertIs(type(aval), PairTy, msg=where)
      self.assertTrue(issubclass(ty, core.Tracer), msg=f'{where}: {ty}')

  def test_effects_preserved(self):
    @jax.custom_vjp
    def f(x):
      r = jax.new_ref(x)
      return r[...] * 2.0

    def f_fwd(x):
      r = jax.new_ref(x)
      return r[...] * 2.0, (x,)

    def f_bwd(res, g):
      (x,) = res
      return (g * 2.0,)

    f.defvjp(f_fwd, f_bwd)

    jaxpr = jax.make_jaxpr(f)(1.0)
    self.assertIn(core.internal_mutable_array_effect, jaxpr.effects)
    self.assertAllClose(jax.jit(f)(2.0), 4.0, check_dtypes=False)

  def test_staging_custom_pytree_trace_state(self):
    class CustomNode:
      def __init__(self, val):
        self.val = val

    def unflatten(aux, children):
      core.get_opaque_trace_state()
      return CustomNode(*children)

    def flatten(node):
      return (node.val,), None

    jax.tree_util.register_pytree_node(CustomNode, flatten, unflatten)

    @jax.custom_vjp
    def f(node):
      return node.val * 2.0

    def f_fwd(node):
      return f(node), node.val

    def f_bwd(res, g):
      return (CustomNode(g * 2.0),)

    f.defvjp(f_fwd, f_bwd)

    out = jax.jit(f)(CustomNode(3.0))
    self.assertEqual(out, 6.0)

  def test_vmap_gives_custom_vjp(self):
    @jax.custom_vjp
    def f(x):
      return jnp.sin(x)
    f.defvjp(lambda x: (jnp.sin(x), jnp.cos(x)), lambda c, g: (c * g,))

    eqn, = jax.make_jaxpr(jax.vmap(jax.vmap(f)))(jnp.ones((2, 3))).eqns
    self.assertIsInstance(eqn.params['_prim'], hijax.CustomVJPTraced)


class CustomVmapTest(jtu.JaxTestCase):

  def test_basic(self):
    @jax.custom_batching.custom_vmap
    def f(x): return jnp.sin(x)

    @f.def_vmap
    def rule(axis_size, in_batched, xs):
      xs_batched, = in_batched
      self.assertEqual(xs_batched, True)
      self.assertEqual(axis_size, xs.shape[0])
      return jnp.cos(xs), xs_batched

    x, xs = jnp.array(1.), jnp.arange(3)
    y = f(x)
    self.assertAllClose(y, jnp.sin(x))
    ys = api.vmap(f)(xs)
    self.assertAllClose(ys, jnp.cos(xs))

  @jax.numpy_dtype_promotion('standard')
  def test_closure(self):
    z = jnp.array([2., 1., 3.])

    @jax.custom_batching.custom_vmap
    def f(x): return z + jnp.sin(x)

    @f.def_vmap
    def rule(axis_size, in_batched, *args):
      self.assertEqual(len(in_batched), 1)
      self.assertEqual(len(args), 1)
      xs, = args
      xs_batched, = in_batched
      self.assertEqual(xs_batched, True)
      self.assertEqual(axis_size, xs.shape[0])
      return z + jnp.cos(xs), xs_batched

    x, xs = jnp.array(1.), jnp.arange(3)
    y = f(x)
    self.assertAllClose(y, z + jnp.sin(x))
    ys = api.vmap(f)(xs)
    self.assertAllClose(ys, z + jnp.cos(xs))

  def test_rule_multi_output(self):
    @jax.custom_batching.custom_vmap
    def f(x): return jnp.sin(x), jnp.cos(x)

    @f.def_vmap
    def rule(axis_size, in_batched, xs):
      return (jnp.cos(xs), jnp.sin(xs)), tuple(in_batched * 2)

    x, xs = jnp.array(1.), jnp.arange(3)
    y1, y2 = f(x)
    self.assertAllClose(y1, jnp.sin(x))
    self.assertAllClose(y2, jnp.cos(x))
    ys1, ys2 = api.vmap(f)(xs)
    self.assertAllClose(ys1, jnp.cos(xs))
    self.assertAllClose(ys2, jnp.sin(xs))

  def test_nary(self):
    @jax.custom_batching.custom_vmap
    def f(x, y): return jnp.sin(x) + y ** 2.

    @f.def_vmap
    def rule(axis_size, in_batched, xs, ys):
      self.assertEqual(in_batched, [True, True])
      self.assertEqual(axis_size, 3)
      self.assertEqual(axis_size, xs.shape[0])
      self.assertEqual(axis_size, ys.shape[0])
      return jnp.cos(xs) + ys ** 2., True

    xs, ys = jnp.arange(3.0), jnp.arange(3.0)
    zs = api.vmap(f)(xs, ys)
    self.assertAllClose(zs, jnp.cos(xs) + ys ** 2.)

  def test_nary_mixed_batching(self):
    @jax.custom_batching.custom_vmap
    def vector_dot(u, v):
      self.assertEqual(u.ndim, 1)
      self.assertEqual(v.ndim, 1)
      return u @ v

    size = 4
    vlen = 3
    in_batched_log = []

    @vector_dot.def_vmap
    def vector_dot_vmap_rule(axis_size, in_batched, u, v):
      in_batched_log.append(in_batched)
      self.assertEqual(axis_size, size)
      u_batched, v_batched = in_batched
      if u_batched:
        self.assertEqual(u.ndim, 2)
        self.assertEqual(u.shape[0], size)
      else:
        self.assertEqual(u.ndim, 1)
        self.assertEqual(u.shape[0], vlen)
      if v_batched:
        self.assertEqual(v.ndim, 2)
        self.assertEqual(v.shape[0], size)
      else:
        self.assertEqual(v.ndim, 1)
        self.assertEqual(v.shape[0], vlen)
      if u_batched and v_batched:
        out = jnp.sum(u * v, axis=1)
      else:
        out = u @ v if u_batched else v @ u
      return out, u_batched or v_batched

    f = vector_dot
    v = lambda *shape: jnp.ones(shape)

    y = api.vmap(f, in_axes=(0, None))(v(4, 3), v(3))
    self.assertAllClose(y, v(4, 3) @ v(3))
    y = api.vmap(f, in_axes=(1, None))(v(3, 4), v(3))
    self.assertAllClose(y, v(3, 4).T @ v(3))
    y = api.vmap(f, in_axes=(None, 0))(v(3), v(4, 3))
    self.assertAllClose(y, v(3) @ v(4, 3).T)
    y = api.vmap(f, in_axes=(0, 0))(v(4, 3), v(4, 3))
    self.assertAllClose(y, jnp.sum(v(4, 3) * v(4, 3), axis=1))
    self.assertEqual(in_batched_log[0], [True, False])
    self.assertEqual(in_batched_log[1], [True, False])
    self.assertEqual(in_batched_log[2], [False, True])
    self.assertEqual(in_batched_log[3], [True, True])

  def test_rule_input_signature(self):
    @jax.custom_batching.custom_vmap
    def f(x): return jnp.sin(x)

    rule_args = []

    @f.def_vmap
    def rule(axis_size, in_batched, xs):
      rule_args.append((axis_size, in_batched))
      return jnp.cos(xs), in_batched[0]

    xs = jnp.arange(3)
    _ = api.vmap(f)(xs)
    (axis_size, in_batched), = rule_args
    self.assertIs(type(axis_size), int)
    self.assertIs(type(in_batched), list)
    self.assertEqual(len(in_batched), 1)

  def test_rule_output_vs_batching_output_mismatch(self):
    @jax.custom_batching.custom_vmap
    def f(x): return jnp.sin(x)

    @f.def_vmap
    def test_rule_abc(axis_size, in_batched, xs):
      return [jnp.sin(xs), jnp.cos(xs)], in_batched

    xs = jnp.arange(3)
    self.assertRaisesRegex(
        ValueError,
        'structure of output value and output batching specification '
        r'returned by custom vmap rule \(test_rule_abc\) do not match.*',
        lambda: api.vmap(f)(xs))

  def test_rule_vs_call_output_mismatch(self):
    @jax.custom_batching.custom_vmap
    def f(x): return jnp.sin(x)

    @f.def_vmap
    def test_rule_abc2(axis_size, in_batched, xs):
      return [jnp.sin(xs)], in_batched

    xs = jnp.arange(3)
    self.assertRaisesRegex(
        ValueError,
        r'structure of output returned by custom vmap rule \(test_rule_abc2\) '
        r'does not match that of original custom-vmapped function.*',
        lambda: api.vmap(f)(xs))

  def test_jvp_basic(self):
    @jax.custom_batching.custom_vmap
    def f(x): return jnp.sin(x)

    @f.def_vmap
    def rule(axis_size, in_batched, xs):
      self.assertEqual(axis_size, 3)
      self.assertEqual(in_batched, [True])
      return jnp.cos(xs), in_batched[0]

    f_jvp = lambda x, tx: api.jvp(f, [x], [tx])

    x, tx = jnp.array(1.), jnp.array(2.)
    xs, txs = jnp.arange(3.), jnp.arange(3.) * 2.

    y, ty = f_jvp(x, tx)
    self.assertAllClose(y, jnp.sin(x))
    self.assertAllClose(ty, jnp.cos(x) * tx)

    ys, tys = api.vmap(f_jvp)(xs, txs)
    self.assertAllClose(ys, jnp.cos(xs))
    self.assertAllClose(tys, -jnp.sin(xs) * txs)

    ys, tys = api.jvp(api.vmap(f), [xs], [txs])
    self.assertAllClose(ys, jnp.cos(xs))
    self.assertAllClose(tys, -jnp.sin(xs) * txs)

  @jax.numpy_dtype_promotion('standard')
  def test_jvp_closure(self):
    z = jnp.array([2., 1., 3.])
    def bcast(x): return z + x - z

    @jax.custom_batching.custom_vmap
    def f(x): return z + jnp.sin(x)

    @f.def_vmap
    def rule(axis_size, in_batched, xs):
      self.assertEqual(axis_size, 3)
      self.assertEqual(in_batched, [True])
      return z + jnp.cos(xs), in_batched[0]

    f_jvp = lambda x, tx: api.jvp(f, [x], [tx])

    x, tx = jnp.array(1.), jnp.array(2.)
    xs, txs = jnp.arange(3.), jnp.arange(3.) * 2.

    y, ty = f_jvp(x, tx)
    self.assertAllClose(y, z + jnp.sin(x))
    self.assertAllClose(ty, bcast(jnp.cos(x)) * tx)

    ys, tys = api.vmap(f_jvp)(xs, txs)
    self.assertAllClose(ys, z + jnp.cos(xs))
    self.assertAllClose(tys, bcast(-jnp.sin(xs)) * txs)

    ys, tys = api.jvp(api.vmap(f), [xs], [txs])
    self.assertAllClose(ys, z + jnp.cos(xs))
    self.assertAllClose(tys, bcast(-jnp.sin(xs)) * txs)

  def test_jvp_nary(self):
    @jax.custom_batching.custom_vmap
    def f(x, y): return jnp.sin(x) + y

    @f.def_vmap
    def rule(axis_size, in_batched, xs, ys):
      self.assertEqual(axis_size, 3)
      self.assertEqual(in_batched, [True, True])
      return jnp.cos(xs) + ys, True

    f_jvp = lambda x, y, tx, ty: api.jvp(f, [x, y], [tx, ty])

    x, y, tx, ty = jnp.arange(4.)
    xs, ys, txs, tys = 4. + jnp.arange(3. * 4).reshape((4, 3))

    zs, tzs = api.vmap(f_jvp)(xs, ys, txs, tys)
    self.assertAllClose(zs, jnp.cos(xs) + ys)
    self.assertAllClose(tzs, -jnp.sin(xs) * txs + tys)

    zs, tzs = api.jvp(api.vmap(f), [xs, ys], [txs, tys])
    self.assertAllClose(zs, jnp.cos(xs) + ys)
    self.assertAllClose(tzs, -jnp.sin(xs) * txs + tys)

  def test_jvp_extra_batched_tangents(self):
    @jax.custom_batching.custom_vmap
    def f(x): return jnp.sin(x)

    @f.def_vmap
    def rule(axis_size, in_batched, xs):
      self.assertEqual(axis_size, 3)
      self.assertEqual(in_batched, [False])
      return jnp.cos(xs), in_batched[0]

    f_jvp = lambda x, tx: api.jvp(f, [x], [tx])

    txs = 2. + jnp.arange(3.)
    x = jnp.array(1, dtype=txs.dtype)
    y, tys = api.vmap(f_jvp, in_axes=(None, 0), out_axes=(None, 0))(x, txs)
    self.assertAllClose(y, jnp.cos(x))
    self.assertAllClose(tys, -jnp.sin(x) * txs)

  def test_jacfwd(self):
    # jacfwd is another way to exercise extra-batched tangents

    @jax.custom_batching.custom_vmap
    def f(x): return jnp.sin(x)

    @f.def_vmap
    def rule(axis_size, in_batched, xs):
      self.assertEqual(axis_size, 3)
      self.assertEqual(in_batched, [False])
      return jnp.cos(xs), in_batched[0]

    x = jnp.arange(3.) + .72
    j = api.jacfwd(f)(x)
    self.assertAllClose(j, -jnp.diag(jnp.sin(x)))

  def test_jvp_extra_batched_primals(self):
    @jax.custom_batching.custom_vmap
    def f(x): return jnp.sin(x)

    @f.def_vmap
    def rule(axis_size, in_batched, xs):
      self.assertEqual(axis_size, 3)
      self.assertEqual(in_batched, [False])
      return jnp.cos(xs), in_batched[0]

    f_jvp = lambda x, tx: api.jvp(f, [x], [tx])

    xs = jnp.arange(3.)
    tx = jnp.array(4, dtype=xs.dtype)
    ys, tys = api.vmap(f_jvp, in_axes=(0, None))(xs, tx)
    self.assertAllClose(ys, jnp.cos(xs))
    self.assertAllClose(tys, -jnp.sin(xs) * tx)

  def test_jvp_extra_batched_primals_with_linear_vmap_rule(self):
    # When a function is linear, its Jacobian is constant. JAX's JVP
    # of linear functions takes advantage of this: when mapping over a
    # batch of primals relative to a fixed (i.e. symbolically
    # replicated) tangent, output tangents remain replicated as well
    # (i.e. JAX will not broadcast them). This is true in general, and
    # this test checks that vmapped JVPs continue to behave this way
    # when custom_vmap is involved and the custom vmap rule is linear.

    @jax.custom_batching.custom_vmap
    def f_linear(x): return 7. * x

    @f_linear.def_vmap
    def linear_rule(axis_size, in_batched, xs):
      return 11. * xs, in_batched[0]

    @jax.custom_batching.custom_vmap
    def f_nonlinear(x): return jnp.sin(x)

    @f_nonlinear.def_vmap
    def nonlinear_rule(axis_size, in_batched, xs):
      return jnp.cos(xs), in_batched[0]

    f_lin_jvp = lambda x, tx: api.jvp(f_linear, [x], [tx])
    f_non_jvp = lambda x, tx: api.jvp(f_nonlinear, [x], [tx])
    xs = jnp.arange(3.)
    tx = jnp.array(4., dtype=xs.dtype)

    # doesn't err
    _ = api.vmap(f_lin_jvp, in_axes=(0, None), out_axes=(0, None))(xs, tx)

    # does err
    self.assertRaisesRegex(
        ValueError, "at vmap out_axes",
        lambda: api.vmap(
            f_non_jvp, in_axes=(0, None), out_axes=(0, None))(xs, tx))

  def test_jvp_dataflow_violation(self):
    # The jvp-of-custom-vmap machinery should not assume the standard
    # dataflow constraint on the JVP of the custom vmap rule (primal
    # outputs independent of tangent inputs). Both jvp and vmap are
    # "forward" transformations under which, at present, we don't
    # enforce the JVP dependence diagram. Because output primals can
    # depend on input tangents, extra-batched input tangents can
    # create batched output primals, as this test checks.

    @jax.custom_jvp
    def cos_with_invalid_dataflow_jvp(x): return jnp.cos(x)

    @cos_with_invalid_dataflow_jvp.defjvp
    def invalid_dataflow_jvp(x, tx):
      [x], [tx] = x, tx
      return jnp.cos(x * tx), tx

    @jax.custom_batching.custom_vmap
    def f(x): return jnp.sin(x)

    @f.def_vmap
    def rule(axis_size, in_batched, xs):
      return cos_with_invalid_dataflow_jvp(xs), in_batched[0]

    f_jvp = lambda x, tx: api.jvp(f, [x], [tx])
    txs = 2. + jnp.arange(3.)
    x = jnp.array(1, dtype=txs.dtype)

    # doesn't err
    ys, tys = api.vmap(f_jvp, in_axes=(None, 0))(x, txs)
    self.assertAllClose(ys, jnp.cos(x * txs))
    self.assertAllClose(tys, txs)

    # does err
    self.assertRaisesRegex(
        ValueError, "at vmap out_axes",
        lambda: api.vmap(
            f_jvp, in_axes=(None, 0), out_axes=(None, 0))(x, txs))

  def test_tree(self):
    tree_sin = partial(jax.tree.map, jnp.sin)
    tree_cos = partial(jax.tree.map, jnp.cos)

    x, xs = jnp.array(1.), jnp.arange(3)
    x  = (x,  [x  + 1, x  + 2], [x  + 3], x  + 4)
    xs = (xs, [xs + 1, xs + 2], [xs + 3], xs + 4)
    in_batched_ref = jax.tree.map(lambda _: True, x)

    @jax.custom_batching.custom_vmap
    def f(xs): return tree_sin(xs)

    @f.def_vmap
    def rule(axis_size, in_batched, xs):
      self.assertEqual(in_batched, [in_batched_ref])
      sz, = {z.shape[0] for z in jax.tree.leaves(xs)}
      self.assertEqual(axis_size, sz)
      return tree_cos(xs), in_batched[0]

    y = f(x)
    self.assertAllClose(y, tree_sin(x))
    ys = api.vmap(f)(xs)
    self.assertAllClose(ys, tree_cos(xs))

  def test_tree_with_nones(self):
    tree_sin = partial(jax.tree.map, jnp.sin)
    tree_cos = partial(jax.tree.map, jnp.cos)

    x, xs = jnp.array(1.), jnp.arange(3)
    x  = (x,  [x  + 1, None], [x  + 3], None)
    xs = (xs, [xs + 1, None], [xs + 3], None)
    in_batched_ref = jax.tree.map(lambda _: True, x)

    @jax.custom_batching.custom_vmap
    def f(xs): return tree_sin(xs)

    @f.def_vmap
    def rule(axis_size, in_batched, xs):
      self.assertEqual(in_batched, [in_batched_ref])
      sz, = {z.shape[0] for z in jax.tree.leaves(xs)}
      self.assertEqual(axis_size, sz)
      return tree_cos(xs), in_batched[0]

    y = f(x)
    self.assertAllClose(y, tree_sin(x))
    ys = api.vmap(f)(xs)
    self.assertAllClose(ys, tree_cos(xs))

  def test_jit(self):
    @jax.custom_batching.custom_vmap
    def f(x): return jnp.sin(x)

    @f.def_vmap
    def rule(axis_size, in_batched, xs):
      self.assertEqual(in_batched, [True])
      self.assertEqual(axis_size, xs.shape[0])
      return jnp.cos(xs), in_batched[0]

    x, xs = jnp.array(1.), jnp.arange(3)
    self.assertAllClose(f(x), jit(f)(x))
    self.assertAllClose(jit(api.vmap(f))(xs), api.vmap(f)(xs))
    self.assertAllClose(api.vmap(jit(f))(xs), api.vmap(f)(xs))

  def test_sequential_vmap_basic(self):
    @jax.custom_batching.sequential_vmap
    def f(x):
      return x + 1.

    def vmap_ref(xs):
      return lax.map(f, xs)

    xs = jnp.arange(3.)
    jaxpr = api.make_jaxpr(api.vmap(f))(xs)
    jaxpr_ref = api.make_jaxpr(vmap_ref)(xs)

    self.assertEqual(str(jaxpr), str(jaxpr_ref))

  def test_sequential_vmap_nary_same_batching(self):
    @jax.custom_batching.sequential_vmap
    def f(x, y):
      return x + y

    def vmap_ref(xs, ys):
      return lax.map(lambda args: f(*args), (xs, ys))

    xs, ys = jnp.arange(3.), 4. + jnp.arange(3.)
    jaxpr = api.make_jaxpr(api.vmap(f))(xs, ys)
    jaxpr_ref = api.make_jaxpr(vmap_ref)(xs, ys)

    self.assertEqual(str(jaxpr), str(jaxpr_ref))

  def test_sequential_vmap_nary_mixed_batching(self):
    @jax.custom_batching.sequential_vmap
    def f(x, y):
      return x + y

    def vmap_ref(xs, y):
      return lax.map(lambda x: f(x, y), xs)

    xs, y = jnp.arange(3.), 4.
    jaxpr = api.make_jaxpr(api.vmap(f, in_axes=(0, None)))(xs, y)
    jaxpr_ref = api.make_jaxpr(vmap_ref)(xs, y)

    self.assertEqual(str(jaxpr), str(jaxpr_ref))

  @parameterized.named_parameters(
    ("0", 0),
    ("1", 1),
    ("8", 4),
    ("12", 8),
    ("16", 16),
  )
  def test_batch_map_basic(self, batch_size: int):
    def f(x):
      self.assertEqual(x.shape, ())
      return x**2

    x = np.arange(16)
    y = jax.lax.map(f, x, batch_size=batch_size)

    np.testing.assert_array_equal(y, x**2)

  @parameterized.named_parameters(
    ("0", 0),
    ("1", 1),
    ("8", 4),
    ("12", 8),
    ("16", 16),
  )
  def test_batch_map_pytrees(self, batch_size: int):
    f = lambda x: {'b': x['a'] ** 2}
    inputs = {'a': np.arange(16)}
    expected = np.arange(16) ** 2

    outputs = jax.lax.map(f, inputs, batch_size=batch_size)
    self.assertAllClose(outputs['b'], expected)

    outputs = jax.lax.map(
      f, inputs, batch_size=batch_size
    )
    self.assertAllClose(outputs['b'], expected)

  def test_batch_divides_axis(self):
    def f(t):
      x, a = t
      self.assertEqual(x.shape, (4,))
      return (x + a)**2

    x = jax.random.randint(jax.random.key(0), (16, 4), -10, 10)
    a = jax.random.randint(jax.random.key(1), (16, 4), -10, 10)

    @jax.jit
    def g(x, a):
      return jax.lax.map(f, (x, a), batch_size=8)

    y = g(x, a)

    self.assertAllClose(y, (x + a)**2)

  def test_undefined_rule(self):
    @jax.custom_batching.custom_vmap
    def f(x): return jnp.sin(x)

    with self.assertRaisesRegex(
        AttributeError, "No batching rule defined for custom_vmap function f"):
      f(0.5)

  def test_kwargs(self):
    @jax.custom_batching.custom_vmap
    def f(x): return jnp.sin(x)

    @f.def_vmap
    def rule(axis_size, in_batched, xs):
      xs_batched, = in_batched
      self.assertEqual(xs_batched, True)
      self.assertEqual(axis_size, xs.shape[0])
      return jnp.cos(xs), xs_batched

    x, xs = jnp.array(1.), jnp.arange(3)
    y = f(x=x)
    self.assertAllClose(y, jnp.sin(x))
    ys = api.vmap(f)(x=xs)
    self.assertAllClose(ys, jnp.cos(xs))

  def test_partial_eval_raises(self):
    @jax.custom_batching.custom_vmap
    def f(x):
      return jnp.sin(x)

    @f.def_vmap
    def rule(axis_size, in_batched, xs):
      del axis_size  # unused
      return jnp.cos(xs), in_batched[0]

    with self.assertRaisesRegex(
        ValueError,
        "Linearization failed to produce known values for all output primals",
    ):
      jax.grad(f)(0.5)

  def test_compose_custom_vjp(self):
    @jax.custom_vjp
    @jax.custom_batching.custom_vmap
    def f(x, y):
      return jnp.sin(x) * y

    @f.def_vmap
    def f_vmap_rule(axis_size, in_batched, xs, ys):
      return jnp.cos(xs) * ys, True

    def f_fwd(x, y):
      return f(x, y), (jnp.cos(x), jnp.sin(x), y)

    def f_bwd(res, g):
      cos_x, sin_x, y = res
      return (cos_x * g * y, sin_x * g)

    f.defvjp(f_fwd, f_bwd)

    xs = jnp.linspace(0, 1, 5)
    ys = jnp.linspace(-0.1, 0.1, 5)
    self.assertAllClose(jax.vmap(f)(xs, ys), jnp.cos(xs) * ys)
    jax.grad(f)(xs[0], ys[0])  # Doesn't crash.

  def test_compose_custom_vjp_bwd_rule(self):
    # This tests the case where both the forward and backward rules are wrapped
    # in custom_vmap.
    @jax.custom_batching.sequential_vmap
    def fun_fwd(x, y):
      return jnp.sin(x) * y, (x, y)

    @jax.custom_batching.sequential_vmap
    def fun_bwd(res, ct):
      x, y = res
      return x * ct, y * ct

    fun = jax.custom_vjp(lambda *args: fun_fwd(*args)[0])
    fun.defvjp(fun_fwd, fun_bwd)

    xs = jnp.linspace(0, 1, 5)
    y = jnp.array(0.5, dtype=xs.dtype)
    f = jax.vmap(jax.jit(fun), in_axes=(0, None))
    out, f_vjp = jax.vjp(f, xs, y)
    f_vjp(out)  # Doesn't crash.

  def test_resolve_kwargs_error_message(self):
    @jax.custom_batching.custom_vmap
    def f(x, y, *, z=None):
      return jnp.sin(x) * y

    @f.def_vmap
    def f_vmap_rule(axis_size, in_batched, xs, ys):
      self.fail("should not be executed")

    with self.assertRaisesRegex(
        TypeError,
        r"The input arguments to the custom_vmap-decorated function f(.*)\n"
        r"missing a required argument: 'y'"
    ):
      f(0.5)

    with self.assertRaisesRegex(
        TypeError,
        r"The input arguments to the custom_vmap-decorated function f(.*)\n"
        "The following keyword arguments could not be resolved to positions: z"
    ):
      f(0.5, 0.1, z=1.0)


class CustomApiTest(jtu.JaxTestCase):
  """Test interactions among the custom_{vmap,jvp,vjp,transpose,*} APIs"""

  def test_method_forwarding(self):
    @jax.custom_batching.custom_vmap
    @jax.custom_jvp
    def f(x): return 2. * x

    # none of these err:
    @f.def_vmap
    def f_batch(sz, b, xs): return 2. * xs
    @f.defjvp
    def f_jvp(x, tx): return 2. * x, 2. * tx

  def test_def_method_forwarding_all_permutations(self):
    for wraps in it.permutations([
        jax.custom_jvp, jax.custom_batching.custom_vmap]):
      f = lambda x: x + 1.
      for wrap in wraps:
        f = wrap(f)
      for methods in it.permutations(['defjvp', 'def_vmap']):
        for method in methods:
          self.assertIsInstance(getattr(f, method), Callable)

    for decorators in it.permutations([
        jax.custom_vjp, jax.custom_batching.custom_vmap]):
      f = lambda x: x + 1.
      for decorator in decorators:
        f = decorator(f)
      for methods in it.permutations(['defvjp', 'def_vmap']):
        for method in methods:
          self.assertIsInstance(getattr(f, method), Callable)

  def test_flags_read_at_call_time(self):
    @jax.custom_jvp
    def f(x):
      return x
    f.defjvp(lambda p, t: (f(p[0]), t[0]))

    @jax.custom_vjp
    def g(x):
      return x
    g.defvjp(lambda x: (x, None), lambda _, ct: (ct,))

    h = jax.checkpoint(jnp.sin)

    for flag, fun, old, new in [
        (config.custom_jvp3, f, 'custom_jvp_call', 'CustomJVPTraced'),
        (config.custom_jvp3, jax.nn.relu, 'custom_jvp_call', 'CustomJVPTraced'),
        (config.custom_vjp3, g, 'custom_vjp_call', 'CustomVJPTraced'),
        (config.remat3, h, 'remat2', 'RematTraced')]:
      with flag(False):
        self.assertIn(old, str(jax.make_jaxpr(fun)(1.)))
      with flag(True):
        self.assertIn(new, str(jax.make_jaxpr(fun)(1.)))


@jtu.with_config(jax_remat3=True)
class CustomJVPRemat3Test(CustomJVPTest):
  ...


@jtu.with_config(jax_remat3=True)
class CustomVJP3Remat3Test(CustomVJP3Test):
  ...


@jtu.with_config(jax_custom_jvp3=True)
class CustomJVP3Test(CustomJVPTest):

  # regress these, hope no one cares (the decorated function is traced up
  # front, so no Python control flow on concrete values)
  def test_python_control_flow(self): pass
  def test_ensure_compile_time_eval(self): pass
  def test_dce(self): pass

  def test_closure_with_vmap2(self): pass
  def test_closure_with_vmap_jit(self): pass

  def test_hard_stuff2(self):
    # Like the base test, except the differentiated cases: the batchedness of
    # a custom_jvp application under vmap is inferred from its primal function
    # alone, so differentiating through a jvp rule whose tangent is more
    # batched than the (constant, hence unbatched) primal output raises.
    @jax.custom_jvp
    def f(x):
      return np.zeros(x.shape, x.dtype)

    @f.defjvp
    def f_jvp(primals, tangents):
      x, = primals
      t, = tangents
      return f(x), t

    # don't crash
    jax.jit(jax.vmap(f))(jnp.arange(3.))
    jax.jit(jax.vmap(jax.grad(f)))(jnp.arange(3.))

    for g in [jax.jit(jax.grad(lambda x: jax.vmap(f)(x).sum())),
              jax.grad(lambda x: jax.vmap(f)(x).sum()),
              jax.grad(lambda x: jax.jit(jax.vmap(f))(x).sum()),
              lambda x: jax.jvp(jax.vmap(f), (x,), (jnp.ones(3),))]:
      with self.assertRaisesRegex(ValueError, "batched along the mapped axis"):
        g(jnp.arange(3.))

  def test_overbatched_rule_remedy(self):
    # the remedy the error in test_hard_stuff2 recommends: a HiPrim
    # with a batch rule that declares the joined batchedness
    class ZerosButTangent(hijax.HiPrim):
      def __init__(self, in_aval):
        self.in_avals = (in_aval,)
        self.out_aval = in_aval
        self.params = {}
        super().__init__()

      def expand(self, x):
        return jnp.zeros_like(x)

      def jvp(self, primals, tangents):
        (x,), (t,) = primals, tangents
        return ZerosButTangent(core.typeof(x))(x), t

      def batch(self, axis_data, args, dims):
        (x,), (d,) = args, dims
        return ZerosButTangent(core.typeof(x))(x), d

    f = lambda x: ZerosButTangent(core.typeof(x))(x)
    out, tangents = jax.jvp(jax.vmap(f), (jnp.arange(3.),), (jnp.ones(3),))
    self.assertArraysAllClose(out, jnp.zeros(3))
    self.assertArraysAllClose(tangents, jnp.ones(3))

  def test_axis_index_in_primal_under_vmap(self):
    # batchedness inferred from the primal includes env-derived batchedness
    @jax.custom_jvp
    def f(x):
      return x * jax.lax.axis_index('i').astype(x.dtype)

    @f.defjvp
    def f_jvp(primals, tangents):
      (x,), (t,) = primals, tangents
      return f(x), t * jax.lax.axis_index('i').astype(t.dtype)

    out = jax.vmap(f, axis_name='i')(jnp.ones(3))
    self.assertArraysAllClose(out, jnp.arange(3.))
    _, tangents = jax.jvp(jax.vmap(f, axis_name='i'),
                          (jnp.ones(3),), (jnp.ones(3),))
    self.assertArraysAllClose(tangents, jnp.arange(3.))

  def test_axis_index_in_rule_only_error(self):
    # ...but env-derived batchedness only in a rule can't be inferred from
    # the primal, so it raises the same pointed error as test_hard_stuff2
    @jax.custom_jvp
    def f(x):
      return x + 1.

    @f.defjvp
    def f_jvp(primals, tangents):
      (x,), (t,) = primals, tangents
      return f(x), t * (1. + jax.lax.axis_index('i').astype(t.dtype))

    with self.assertRaisesRegex(ValueError, "batched along the mapped axis"):
      jax.jvp(
          lambda c: jax.vmap(lambda x: x * f(c), axis_name='i')(jnp.ones(3)),
          (jnp.float32(1.),), (jnp.float32(1.),))

  def test_closed_over_tracer_error(self):
    def h(z):
      def f(x):
        @jax.custom_jvp
        def g(y):
          return x * y
        @g.defjvp
        def g_jvp(primals, tangents):
          (y,), (y_dot,) = primals, tangents
          return g(y), x * y_dot
        return g(z)
      return jax.vmap(f)(jnp.arange(3., dtype='float32')).sum()

    # Closing over a vmap tracer in the jvp rule, with vmap inside jvp, isn't
    # supported: the jvp rule closes over the tracer, which is out of scope by
    # the time the jvp rule runs.
    with self.assertRaisesRegex(UnexpectedTracerError, "unexpected tracer"):
      jax.jvp(h, (jnp.float32(3.14),), (jnp.float32(1.),))

  @parameterized.named_parameters(
      ('jit_vmap', True, True),
      ('jit', True, False),
      ('vmap', False, True),
      ('', False, False),
  )
  def test_symbolic_zero_custom_jvp(self, maybe_jit, maybe_vmap):
    # Like the base test, but custom_jvp3 applications always produce Arrays,
    # even in eager mode (the function is traced up front), so drop the
    # python-float output expectation.
    def f(static_scalar, static_array, dyn_scalar, dyn_array):
      out1 = static_scalar + dyn_scalar
      out2 = static_array + dyn_array
      return out1, out2

    def _pack(x):
      return lax.broadcast(x, (1,))

    def _unpack(x):
      (x,) = x
      return x

    def _vmap(fun):
      def _fun(*args):
        args = jax.tree.map(_pack, args)
        out = jax.vmap(fun)(*args)
        out = jax.tree.map(_unpack, out)
        return out
      return _fun

    f = jax.custom_jvp(f)

    @partial(f.defjvp, symbolic_zeros=True)
    def f_jvp(primals, tangents):
      static_scalar, *_ = primals
      t_static, t_static_arr, t_dyn_scalar, t_dyn_array = tangents
      self.assertIs(type(t_static)    , jax.custom_derivatives.SymbolicZero)
      self.assertIs(type(t_static_arr), jax.custom_derivatives.SymbolicZero)
      self.assertEqual(t_static.shape, ())
      self.assertEqual(t_static_arr.shape, (2,))
      return f(*primals), (static_scalar + 90, t_dyn_array + 91)

    def g(dyn_scalar, dyn_array):
      if maybe_vmap:
        f_ = _vmap(f)
      else:
        f_ = f
      return f_(1., jnp.array([2., 3.]), dyn_scalar, dyn_array)

    def run(primal_ins, tangent_ins):
      return jax.jvp(g, primal_ins, tangent_ins)

    if maybe_jit:
      run = jax.jit(run)

    primal_ins = (4., jnp.array([5., 6.]))
    tangent_ins = (7., jnp.array([8., 9.]))
    primal_outs, tangent_outs = run(primal_ins, tangent_ins)
    primal_out1, primal_out2 = primal_outs
    tangent_out1, tangent_out2 = tangent_outs
    tangent_scalar_type = jax.Array if maybe_jit or maybe_vmap else float
    self.assertIsInstance(primal_out1, jax.Array)
    self.assertAllClose(primal_out1, 5.)
    self.assertIsInstance(tangent_out1, tangent_scalar_type)
    self.assertAllClose(tangent_out1, 91.)
    self.assertIsInstance(primal_out2, jax.Array)
    self.assertArraysAllClose(primal_out2, jnp.array([7., 9.]))
    self.assertIsInstance(tangent_out2, jax.Array)
    self.assertArraysAllClose(tangent_out2, jnp.array([99., 100.]))

  def test_pretty_print(self):
    @jax.custom_jvp
    def f(x):
      return x + 1

    @f.defjvp
    def f_jvp(primals, tangents):
      (x,), (t,) = primals, tangents
      return f(x), t

    x = jnp.array([4.2], dtype=jnp.float32)
    jaxpr = jax.make_jaxpr(f)(x)
    actual = jaxpr.pretty_print(use_color=False)
    expected = textwrap.dedent(
        """
        { lambda ; a:f32[1]. let
            b:f32[1] = CustomJVPTraced[
              name=f
              call_jaxpr={ lambda ; c:f32[1]. let d:f32[1] = add c 1.0:f32[] in (d,) }
              jvp=f_jvp
              symbolic_zeros=False
            ] a
          in (b,) }
        """).strip()
    self.assertEqual(actual, expected)

  def test_expand_stages_call_without_inlining(self):
    # lowering stages the traced primal as a single eval_jaxpr call rather than
    # retracing it eqn-by-eqn
    @jax.custom_jvp
    def f(x):
      for _ in range(10):
        x = jnp.cos(x)
      return x
    f.defjvp(lambda primals, tangents: (f(primals[0]), tangents[0]))

    hi = jax.jit(f).trace(1.).jaxpr
    lo = pe.lower_jaxpr2(hi.jaxpr)
    eqn, = lo.eqns
    self.assertIs(eqn.primitive, pe.eval_jaxpr_p)
    self.assertLen(eqn.params['call_jaxpr'].eqns, 10)

  def test_vmap_gives_custom_jvp(self):
    @jax.custom_jvp
    def f(x):
      return jnp.sin(x)
    f.defjvp(lambda p, t: (f(p[0]), jnp.cos(p[0]) * t[0]))

    eqn, = jax.make_jaxpr(jax.vmap(jax.vmap(f)))(jnp.ones((2, 3))).eqns
    self.assertIsInstance(eqn.params['_prim'], hijax.CustomJVPTraced)

  def test_skip_linearization_on_zero_tangents(self):
    @jax.custom_jvp
    def f(x):
      return x
    @f.defjvp
    def f_jvp(primals, tangents):
      raise RuntimeError("jvp rule should not be called on zero tangents")

    def g(x, y):
      return x * f(y)

    self.assertAllClose(jax.grad(g)(2., 3.), 3.)
    self.assertAllClose(jax.jit(jax.grad(g))(2., 3.), 3.)


@jtu.with_config(jax_remat3=True)
class CustomJVP3Remat3Test(CustomJVP3Test):
  ...


if __name__ == '__main__':
  absltest.main(testLoader=jtu.JaxTestLoader())
