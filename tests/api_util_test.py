# Copyright 2020 The JAX Authors.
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
import itertools as it
import operator
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized

import jax
from jax._src import api_util
from jax._src import config
from jax._src import core
from jax import numpy as jnp
from jax._src import linear_util as lu
from jax._src import test_util as jtu

jax.config.parse_flags_with_absl()


class ApiUtilTest(jtu.JaxTestCase):

  def test_donation_vector(self):
    params = {"a": jnp.ones([]), "b": jnp.ones([])}
    state = {"c": jnp.ones([]), "d": jnp.ones([])}
    x = jnp.ones([])
    args = params, state, x

    for size in range(4):
      for donate_argnums in it.permutations((0, 1, 2), size):
        for kwargs in ({}, {"a": x}):
          expected = ()
          expected += (True, True) if 0 in donate_argnums else (False, False)
          expected += (True, True) if 1 in donate_argnums else (False, False)
          expected += (True,) if 2 in donate_argnums else (False,)
          if kwargs:
            expected += (False,)
          self.assertEqual(
              expected,
              api_util.donation_vector(donate_argnums, (),
                                       jax.tree.structure((args, kwargs))))

  @parameterized.parameters(
      ((0,), (0,)),
      ((0, 1), (1, 2)),
      ((0, 1, 2), (0, 1, 2)),
  )
  def test_rebase_donate_argnums_rejects_overlapping(self, donate, static):
    with self.assertRaisesRegex(ValueError, "cannot intersect"):
      api_util.rebase_donate_argnums(donate, static)

  @parameterized.parameters(
      ((), (), ()),
      ((), (1, 2, 3), ()),
      ((0,), (2, 3), (0,)),
      ((0, 1), (2, 3), (0, 1)),
      ((2, 3), (0, 1), (0, 1)),
      ((3, 2), (1, 0), (0, 1)),
      ((3,), (0, 1), (1,)),
      ((3, 3, 3,), (0, 1), (1,)),
  )
  def test_rebase_donate_argnums(self, donate, static, expected):
    self.assertEqual(expected,
                     api_util.rebase_donate_argnums(donate, static))

  @parameterized.parameters(
      ((0, 0),),
      ((1, 1),),
      ((0, 1, 0),),
      ((1, -1),),  # Negative index aliasing a non-negative one.
      ((-2, 0),),
  )
  def test_argnums_partial2_rejects_duplicate_argnums(self, argnums):
    # https://github.com/jax-ml/jax/issues/42952
    def f(x, y):
      raise AssertionError("f should not be called.")

    with self.assertRaisesRegex(ValueError, "must not contain duplicates"):
      api_util.argnums_partial2(f, argnums, (1.0, 2.0), {})

  @parameterized.parameters(
      ((0, 0),),
      ((1, -1),),
  )
  def test_argnums_partial_rejects_duplicate_argnums(self, argnums):
    def f(x, y):
      raise AssertionError("f should not be called.")

    args = (1.0, 2.0)
    wrapped = lu.wrap_init(
        f, debug_info=api_util.debug_info("test", f, args, {}))
    with self.assertRaisesRegex(ValueError, "must not contain duplicates"):
      api_util.argnums_partial(wrapped, argnums, args)

  @parameterized.parameters(
      (0, (1.0,)),
      ((1, 0), (2.0, 1.0)),
      ((-1, 0), (2.0, 1.0)),
  )
  def test_argnums_partial2_unique_argnums(self, argnums, expected_dyn_args):
    def f(x, y, *, z):
      return (x, y, z)

    f_partial, dyn_args = api_util.argnums_partial2(
        f, argnums, (1.0, 2.0), {"z": 3.0})
    self.assertEqual(dyn_args, expected_dyn_args)
    self.assertEqual(f_partial(*dyn_args), (1.0, 2.0, 3.0))

  def test_resolve_kwargs(self):
    def fun(x, y, z=3):
      return x, y, z
    assert api_util.resolve_kwargs(fun, (1,), {"y": 2}) == (1, 2, 3)
    assert api_util.resolve_kwargs(fun, (1, 2), {"z": 3}) == (1, 2, 3)
    assert api_util.resolve_kwargs(
        fun, (), {"x": 1, "y": 2, "z": 3}) == (1, 2, 3)

  def test_resolve_kwargs_with_keyword(self):
    def fun(x, y, z, *, kw=True):
      del kw
      return x, y, z
    assert api_util.resolve_kwargs(fun, (1, 2), {"z": 3}) == (1, 2, 3)
    with self.assertRaisesRegex(TypeError, "keyword arguments"):
      api_util.resolve_kwargs(fun, (1, 2), {"z": 3, "kw": False})

  def test_flatten_axes_valid_prefix(self):
    treedef = jax.tree.structure({"a": [1, 2], "b": 3})
    spec = {"a": 0, "b": 1}
    result = api_util.flatten_axes("test", treedef, spec)
    self.assertEqual(result, [0, 0, 1])

  def test_flatten_axes_error_shows_mismatch_detail(self):
    treedef = jax.tree.structure({"a": 1, "b": 2})
    spec = {"a": 0, "b": (1, 2)}
    with self.assertRaisesRegex(
        ValueError, r"(?s)Mismatch details.*full pytree has a leaf"
    ):
      api_util.flatten_axes("test_spec", treedef, spec)

  def test_flatten_axes_error_shows_all_mismatches(self):
    treedef = jax.tree.structure({"a": 1, "b": 2})
    spec = {"a": [0, 1], "b": (2, 3)}
    with self.assertRaisesRegex(ValueError, r"Mismatch details \(2 found\)"):
      api_util.flatten_axes("test_spec", treedef, spec)

  def test_flatten_axes_error_treats_none_and_dummy_leaves_as_leaves(self):
    treedef = jax.tree.structure((None, 1))
    with self.assertRaises(ValueError) as error:
      api_util.flatten_axes("test_spec", treedef, ([], None))
    self.assertNotIn("NoneType", str(error.exception))
    self.assertNotIn("PytreeLeaf", str(error.exception))
    self.assertIn("the full pytree has a leaf", str(error.exception))

  def test_flatten_axis_resources_valid_prefix(self):
    tree = jax.tree.structure({"a": [1, 2], "b": 3})
    shardings = {"a": None, "b": None}
    result = api_util.flatten_axis_resources("test", tree, shardings, False)
    self.assertEqual(result, (None, None, None))

  def test_flatten_axis_resources_error_shows_mismatch_detail(self):
    tree = jax.tree.structure({"a": 1, "b": 2})
    shardings = {"a": None, "b": (None, None)}
    with self.assertRaisesRegex(
        ValueError, r"(?s)Mismatch details.*full pytree has a leaf"
    ):
      api_util.flatten_axis_resources("test_spec", tree, shardings, False)

  def test_flatten_axis_resources_error_shows_all_mismatches(self):
    tree = jax.tree.structure({"a": 1, "b": 2})
    shardings = {"a": [None, None], "b": (None, None)}
    with self.assertRaisesRegex(ValueError, r"Mismatch details \(2 found\)"):
      api_util.flatten_axis_resources("test_spec", tree, shardings, False)

  def test_flatten_axis_resources_error_treats_none_and_dummy_leaves_as_leaves(
      self):
    tree = jax.tree.structure((None, 1))
    with self.assertRaises(ValueError) as error:
      api_util.flatten_axis_resources("test_spec", tree, ([], None), False)
    self.assertNotIn("NoneType", str(error.exception))
    self.assertNotIn("PytreeLeaf", str(error.exception))
    self.assertIn("the full pytree has a leaf", str(error.exception))

  def test_fun_sourceinfo(self):
    fsi = api_util.fun_sourceinfo

    def f(): return None

    expected = "f at .*api_util_test.py:[0-9]+"

    self.assertRegex(fsi(f), expected)
    self.assertRegex(fsi(partial(f)), expected)
    self.assertRegex(fsi(jax.jit(f)), expected)
    self.assertRegex(fsi(partial(partial(jax.jit(partial(jax.jit(jax.jit((f)))))))),
                     expected)

    # Thwart CPython's collapsing of nested partials
    g = partial(f)
    g.foo = "bar"
    self.assertNotEqual(partial(g).func, g.func)
    self.assertRegex(fsi(partial(g)), expected)

    # Unwrap jax.tree_util.Partial(partial(...))'s _HashableCallableShim and
    # detect built-ins without calling str()/repr() on callables or bound args.
    class NoStr:
      def __call__(self):
        return None

      def __str__(self):
        raise AssertionError("unexpected __str__")

      def __repr__(self):
        raise AssertionError("unexpected __repr__")

    self.assertRegex(fsi(jax.tree_util.Partial(partial(f, NoStr()))), expected)
    self.assertRegex(
        fsi(jax.tree_util.Partial(
            jax.tree_util.Partial(partial(f, NoStr())))),
        expected)
    self.assertEqual(fsi(NoStr()), "<unknown>")
    self.assertEqual(fsi(max), "max")
    self.assertEqual(fsi(operator.add), "add")
    self.assertEqual(
        fsi(jax.tree_util.Partial(partial(operator.add, NoStr()))), "add")
    self.assertEqual(fsi([].append), "<unknown>")
    self.assertEqual(fsi(int.from_bytes), "<unknown>")

  def test_fun_sourceinfo_does_not_pretty_print_jaxprs(self):
    with mock.patch.object(core.Jaxpr, "pretty_print",
                           side_effect=AssertionError("unexpected pretty_print")):
      _, f_vjp = jax.vjp(jnp.sin, 1.0)
      jax.jit(f_vjp)(1.0)
      jax.jit(f_vjp.with_refs())(1.0)
      _, f_lin = jax.linearize(jnp.sin, 1.0)
      jax.jit(f_lin)(1.0)
      with config.remat3(True):
        jax.grad(jax.remat(jnp.sin))(1.0)


if __name__ == "__main__":
  absltest.main(testLoader=jtu.JaxTestLoader())
