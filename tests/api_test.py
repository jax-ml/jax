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

import collections
import collections.abc
import concurrent.futures
from contextlib import contextmanager
import copy
import dataclasses
import enum
import functools
from functools import partial
import gc
import importlib
import inspect
import itertools as it
import operator
import operator as op
import os
import re
import subprocess
import sys
import threading
import traceback
import types
from typing import NamedTuple
import unittest
from unittest import mock
import weakref

from absl import logging
from absl.testing import absltest, parameterized

import jax
from jax import device_put, float0, grad, hessian, jacfwd, jacrev, jit
from jax import lax
from jax import tree_util
from jax._src import ad_checkpoint
from jax._src import api, api_util, dtypes, lib
from jax._src import array
from jax._src import config
from jax._src import core
from jax._src import dispatch
from jax._src import flattree as ft
from jax._src import state
from jax._src import linear_util as lu
from jax._src import test_util as jtu
from jax._src import xla_bridge
from jax._src import debugging
from jax._src import literals
from jax._src import sharding_impls
from jax._src.ad_checkpoint import saved_residuals
from jax._src.interpreters import ad as ad_internal
from jax._src.interpreters import mlir
from jax._src.interpreters import partial_eval as pe
from jax._src.lax.eval_jaxpr import eval_jaxpr_p
from jax._src.compilation_cache import is_persistent_cache_enabled
from jax._src.sharding_impls import make_single_device_sharding
import jax._src.util as jax_util
from jax.ad_checkpoint import checkpoint_name, checkpoint_name_fwd
from jax.errors import (UnexpectedTracerError, TracerIntegerConversionError,
                        ConcretizationTypeError, TracerBoolConversionError)
from jax.interpreters import ad
from jax.interpreters import batching
import jax.numpy as jnp
from jax.sharding import (PartitionSpec as P, AbstractMesh, AbstractDevice,
                          AxisType)
import numpy as np

config.parse_flags_with_absl()


def _check_instance(self, x):
  self.assertIsInstance(x, array.ArrayImpl)


class JitTest(jtu.BufferDonationTestCase):
  """Shared tests between the Python and the C++ jax,jit implementations.

  Because the Python implementation supports more features, we need to have the
  Python tests that extend the C++ tests (and not the other way around).
  """

  def test_jit_repr(self):
    def my_function():
      return
    jitted = jit(my_function)
    self.assertEqual(repr(jitted), f"<PjitFunction of {repr(my_function)}>")

  def test_jit_decorator_factory(self):
    @jit(static_argnames=['flag'])
    def func(x, flag):
      return x if flag else -x

    self.assertEqual(func(1, True), 1)
    self.assertEqual(func(1, False), -1)

  def test_fun_name(self):
    def my_function():
      return

    with self.subTest("function"):
      jitted = jit(my_function)
      self.assertEqual(
          jitted.__getstate__()["function_name"], my_function.__name__
      )
    with self.subTest("default_partial"):
      my_partial = partial(my_function)
      jitted = jit(my_partial)
      self.assertEqual(
          jitted.__getstate__()["function_name"], my_function.__name__
      )
    with self.subTest("nested_default_partial"):
      my_partial = partial(partial(my_function))
      jitted = jit(my_partial)
      self.assertEqual(
          jitted.__getstate__()["function_name"], my_function.__name__
      )
    with self.subTest("named_partial"):
      my_partial = partial(my_function)
      my_partial.__name__ = "my_partial"
      jitted = jit(my_partial)
      self.assertEqual(
          jitted.__getstate__()["function_name"], my_partial.__name__
      )
    with self.subTest("lambda"):
      jitted = jit(lambda: my_function())
      self.assertEqual(jitted.__getstate__()["function_name"], "<lambda>")

  def test_jit_repr_errors(self):
    class Callable:
      def __call__(self): pass
      def __repr__(self):
        raise ValueError("invalid repr")

    # repr succeeds when underlying function repr fails.
    jitted = jit(Callable())
    self.assertEqual(repr(jitted), "<PjitFunction>")

    # repr succeeds when object is malformed.
    del jitted.__wrapped__
    self.assertEqual(repr(jitted), "<PjitFunction>")

  def test_jit_of_noncallable(self):
    self.assertRaisesRegex(TypeError, "Expected a callable value.*",
                           lambda: jit(3))

  def test_jit_of_generator(self):

    def gen(x):
      yield x

    self.assertRaisesRegex(TypeError,
                           "Expected a function, got a generator function.*",
                           lambda: jit(gen))

  @parameterized.parameters([
      # Integer support
      (1, 2, 3, 4, 5),
      # Numpy array support
      (
          np.asarray(1, np.int32),
          np.asarray(2, np.int32),
          np.asarray(3, np.int32),
          np.asarray(4, np.int32),
          np.asarray(5, np.int32),
      ),
  ])
  def test_jit_static_args(self, one, two, three, four, five):
    side = []

    def f(x, y, z, flag=False, flag2=False):
      del flag2  # unused
      assert flag
      side.append(None)
      return 100 * x + 10 * y + z

    f1 = jit(f, static_argnums=(3, 4))
    assert f1(one, two, three, True, False) == 123
    assert len(side) == 1
    assert f1(one, two, three, True, False) == 123
    assert len(side) == 1  # Obvious cache hit.
    assert f1(two, one, three, True, False) == 213
    assert len(side) == 1  # Should cache hit because same signature.
    assert f1(two, one, three, True, True) == 213
    assert len(side) == 2

    side[:] = []
    f2 = jit(f, static_argnums=(0, 2, 3, 4))
    assert f2(1, 2, 3, True, False) == 123
    assert len(side) == 1
    assert f2(1, 3, 3, True, False) == 133
    assert len(side) == 1
    assert f2(2, 2, 3, True, False) == 223
    assert len(side) == 2
    assert f2(2, 4, 3, True, False) == 243
    assert len(side) == 2
    assert f2(2, 4, 3, True, True) == 243
    assert len(side) == 3
    assert f2(2, 5, 3, True, True) == 253
    assert len(side) == 3

  def test_static_args_equality(self):
    class A():

      def __hash__(self):
        return 1

      def __eq__(self, other):
        return isinstance(other, A)

    side = []
    def f(x, static_arg):
      del static_arg
      side.append(None)
      return x * 100

    f1 = jit(f, static_argnums=(1,))

    self.assertEqual(f1(1, A()), 100)
    self.assertLen(side, 1)
    self.assertEqual(f1(1, A()), 100)
    self.assertLen(side, 1)
    f1_cpp = getattr(f1, "_cpp_jitted_f", f1)
    self.assertEqual(f1_cpp._cache_size(), 1)

  @parameterized.parameters([
      (1, 2, 3),
      (
          np.asarray(1, np.int32),
          np.asarray(2, np.int32),
          np.asarray(3, np.int32),
      ),
  ])
  def test_jit_kwargs(self, one, two, three):
    side = []
    # For the CPP jit, we need to clear the cache to prevent cache hits between
    # parameterized tests.
    if hasattr(jit, "cache_clear"):
      jit.cache_clear()

    def f(x, y, z):
      side.append(None)
      return 100 * x + 10 * y + z.astype(y.dtype)

    f = jit(f)
    assert f(one, two, three) == 123
    assert len(side) == 1
    assert f(one, two, three) == 123
    assert len(side) == 1

    assert f(one, two, z=three) == 123
    assert len(side) == 2  # actually recompiles from kwarg
    assert f(one, two, z=three) == 123
    assert len(side) == 2  # but should still cache

    f(one, two, z=np.zeros(3))  # doesn't crash
    if config.enable_x64.value:
      # In the above call, three is of a new type (int64), thus it should
      # trigger a new compilation.
      assert len(side) == 3

  def test_jit_device(self):
    device = jax.devices()[-1]
    with jtu.ignore_warning(category=DeprecationWarning,
                            message="backend and device argument"):
      x = jit(lambda x: x, device=device)(3.)
    _check_instance(self, x)
    self.assertEqual(x.devices(), {device})

  @jtu.skip_on_devices("cpu")
  def test_jit_default_device(self):
    if jax.device_count() == 1:
      raise unittest.SkipTest("Test requires multiple devices")

    system_default_devices = jnp.add(1, 1).devices()
    self.assertLen(system_default_devices, 1)
    system_default_device = list(system_default_devices)[0]
    test_device = jax.devices()[-1]
    self.assertNotEqual(system_default_device, test_device)

    f = jax.jit(lambda x: x + 1)
    self.assertEqual(f(1).devices(), system_default_devices)

    with jax.default_device(test_device):
      self.assertEqual(jnp.add(1, 1).devices(), {test_device})
      self.assertEqual(f(1).devices(), {test_device})

    self.assertEqual(jnp.add(1, 1).devices(), system_default_devices)
    self.assertEqual(f(1).devices(), system_default_devices)

    with jax.default_device(test_device):
      # Explicit `device` or `backend` argument to jit overrides default_device
      with jtu.ignore_warning(category=DeprecationWarning,
                              message="backend and device argument"):
        self.assertEqual(
            jax.jit(f, device=system_default_device)(1).devices(),
            system_default_devices)
        out = jax.jit(f, backend="cpu")(1)
      self.assertEqual(next(iter(out.devices())).platform, "cpu")

      # Sticky input device overrides default_device
      sticky = jax.device_put(1, system_default_device)
      self.assertEqual(jnp.add(sticky, 1).devices(), system_default_devices)
      self.assertEqual(f(sticky).devices(), system_default_devices)

      # Test nested default_devices
      with jax.default_device(system_default_device):
        self.assertEqual(f(1).devices(), system_default_devices)
      self.assertEqual(f(1).devices(), {test_device})

    # Test a few more non-default_device calls for good luck
    self.assertEqual(jnp.add(1, 1).devices(), system_default_devices)
    self.assertEqual(f(sticky).devices(), system_default_devices)
    self.assertEqual(f(1).devices(), system_default_devices)

  def test_jit_default_platform(self):
    with jax.default_device("cpu"):
      result = jax.jit(lambda x: x + 1)(1)
    self.assertEqual(result.device.platform, "cpu")
    self.assertEqual(result.device, jax.local_devices(backend="cpu")[0])

    result = jax.jit(lambda x: x + 1)(1)
    self.assertEqual(result.device.platform, jax.default_backend())
    self.assertEqual(result.device, jax.local_devices()[0])

  def test_complex_support(self):
    self.assertEqual(jit(lambda x: x + 1)(1 + 1j), 2 + 1j)

  @parameterized.parameters("static_argnums", "donate_argnums")
  def test_jit_argnums_overflow_error(self, argnum_type: str):
    def f(a, b, c):
      ...

    def g(a, /, b, *, c):
      ...

    def h(a, *args):
      ...

    def i():
      ...

    # Simplest cases
    jit(f, **{argnum_type: (0, 1)})
    jit(g, **{argnum_type: (0, 1)})
    jit(f, **{argnum_type: (0, 1, -3)})

    # Out of bounds without *args
    with self.assertRaises(ValueError):
      jit(f, **{argnum_type: (0, 1, 3)})

    with self.assertRaises(ValueError):
      jit(f, **{argnum_type: (0, 1, -4)})

    with self.assertRaises(ValueError):
      jit(g, **{argnum_type: (0, 1, 3)})

    with self.assertRaises(ValueError):
      jit(g, **{argnum_type: (0, 1, -3)})

    # Out of bounds with *args
    jit(h, **{argnum_type: (0, 999)})
    jit(h, **{argnum_type: (0, -999)})

    # No positional arguments
    jit(i, static_argnums=())
    jit(i)

  @parameterized.parameters("static_argnames", "donate_argnames")
  def test_jit_argnames_validation(self, argnum_type: str):
    def f(a, b, c):
      ...

    def g(a, b, **kwargs):
      ...

    def h(a, /, b, c, *args, **kwargs):
      ...

    # Simplest case
    jit(f, **{argnum_type: ("b", "c")})

    # Undefined arg without **kwargs
    with self.assertRaises(ValueError):
      jit(f, **{argnum_type: ("b", "c", "not_defined")})

    # Undefined arg with **kwargs
    jit(g, **{argnum_type: ("a", "b", "not_defined")})

    jit(h, **{argnum_type: ("b", "c")})
    jit(h, **{argnum_type: ("b", "c", "not_defined")})

    # Positional only
    with self.assertRaises(ValueError):
      jit(h, **{argnum_type: ("a", "c")})

    # Var positional
    with self.assertRaises(ValueError):
      jit(h, **{argnum_type: ("args", "c")})

  def test_jit_with_many_args_works(self):

    @jit
    def f(args_list):
      return sum(args_list)

    self.assertEqual(f(list(range(500))), sum(range(500)))

  # Jit and Donate arguments

  def test_donate_argnames_signature_fail(self):
    class NoSignature:
      @property
      def __signature__(self):
        raise TypeError("no signature")
      def __call__(self, *args, **kwargs):
        return None
    fun = NoSignature()

    inp = np.arange(4)
    with self.assertRaisesRegex(
        ValueError,
        "Getting the signature of function.*failed. Pass donate_argnums "
        "instead of donate_argnames."):
      jax.jit(fun, donate_argnames='a')(inp, inp)

  @parameterized.named_parameters(
      ("argnums", "donate_argnums", (0, 1)),
      ("argnames", "donate_argnames", ('x', 'y')),
  )
  def test_jit_donate_warning_raised(self, argnum_type, argnum_val):
    x = jnp.array([1.0, 2.0], jnp.float32)
    y = jnp.array([1, 2], jnp.int32)
    f = jit(lambda x, y: x.sum() + jnp.float32(y.sum()),
                 **{argnum_type: argnum_val})
    with self.assertWarnsRegex(UserWarning, "Some donated buffers were not usable"):
      f(x, y)

  @parameterized.named_parameters(
      ("argnums", "donate_argnums", 0),
      ("argnames", "donate_argnames", 'x'),
  )
  @jtu.device_supports_buffer_donation()
  def test_jit_donate_invalidates_input(self, argnum_type, argnum_val):
    # We can't just use `lambda x: x` because JAX simplifies this away to an
    # empty XLA computation.
    move = jit(lambda x: x + x - x, **{argnum_type: argnum_val})
    x = jnp.ones([])
    y = move(x)
    self.assertDeleted(x)
    self.assertEqual(y, 1.)

  @parameterized.named_parameters(
      ("donate_argnums", "donate_argnums", (2, 3)),
      ("donate_argnames", "donate_argnames", ('c', 'd')),
  )
  @jtu.device_supports_buffer_donation()
  def test_jit_donate_static_argnums(self, argnum_type, argnum_val):
    jit_fun = jit(
        lambda a, b, c, d: ((a + b + c), (a + b + d)),
        static_argnums=(0, 1),
        **{argnum_type: argnum_val})

    c = jax.device_put(jnp.array([2., 2.]))
    d = jax.device_put(jnp.array([1., 1., 1., 1.]))
    e, f = jit_fun(1, 2, c, d)
    np.testing.assert_allclose(e, jnp.array([5., 5.]))
    np.testing.assert_allclose(f, jnp.array([4., 4., 4., 4.]))
    self.assertDeleted(c)
    self.assertDeleted(d)

  @jtu.device_supports_buffer_donation()
  def test_jit_donate_argnames_kwargs_static_argnums(self):
    jit_fun = jit(
        lambda a, b, c, d, e: ((a + b + c), (a + b + d), (a + b + e)),
        static_argnums=(0, 1),
        donate_argnames=('d', 'e'))

    c = jax.device_put(jnp.array([2., 2.]))
    d = jax.device_put(jnp.array([1., 1., 1., 1.]))
    e = jax.device_put(jnp.array([3., 3., 3., 3.]))
    f, g, h = jit_fun(1, 2, c, d=d, e=e)
    np.testing.assert_allclose(f, jnp.array([5., 5.]))
    np.testing.assert_allclose(g, jnp.array([4., 4., 4., 4.]))
    np.testing.assert_allclose(h, jnp.array([6., 6., 6., 6.]))
    self.assertNotDeleted(c)
    self.assertDeleted(d)
    self.assertDeleted(e)

  def test_device_put_aliasing(self):
    arr = jax.device_put(np.arange(8), jax.devices()[0])
    out = jax.device_put(arr, may_alias=True, donate=False)
    self.assertEqual(id(arr), id(out))

    out = jax.device_put(arr, may_alias=False, donate=False)
    self.assertNotEqual(id(arr), id(out))

    with self.assertRaisesRegex(
        ValueError, "may_alias and donate cannot be True at the same time."):
      jax.device_put(arr, may_alias=True, donate=True)

    out = jax.device_put(arr,
                         make_single_device_sharding(jax.devices()[0]),
                         may_alias=True, donate=False)
    self.assertEqual(id(arr), id(out))

    out = jax.device_put(arr,
                         make_single_device_sharding(jax.devices()[0]),
                         may_alias=False, donate=False)
    self.assertNotEqual(id(arr), id(out))

  def test_device_put_aliasing_with_diff_compatible_sharding(self):
    if jax.device_count() < 2:
      raise unittest.SkipTest("Test requires >= 2 devices")

    mesh = jax.sharding.Mesh(
        np.array(jax.devices()[:2]).reshape((2, 1)), ("x", "y")
    )
    x = jax.device_put(
        np.arange(16).reshape((4, 4)),
        jax.NamedSharding(mesh, P("x", None)),
    )
    expanded_mesh = jax.sharding.Mesh(
        np.array(jax.devices()[:2]).reshape((1, 2, 1)), ("replicas", "x", "y")
    )
    dst_sharding = jax.NamedSharding(expanded_mesh, P("x", None))
    # No transfer should happen because the array is aliased to compatible
    # sharding that only has a mesh with an additional dimension of size 1.
    with jax.transfer_guard_device_to_device("disallow_explicit"):
      res = jax.device_put(x, dst_sharding, may_alias=True)
    self.assertEqual(dst_sharding, res.sharding)

  @parameterized.named_parameters(
      ("argnums", "donate_argnums", 0),
      ("argnames", "donate_argnames", 'x'),
  )
  @jtu.device_supports_buffer_donation()
  def test_jit_donate_weak_type(self, argnum_type, argnum_val):
    # input has weak-type, output does not have weak-type
    move = jit(lambda x: x.astype(int), **{argnum_type: argnum_val})
    x = jnp.broadcast_to(2, (3,))
    move(x)
    self.assertDeleted(x)

  @parameterized.named_parameters(
      ("argnums", "donate_argnums", (0,)),
      ("argnames", "donate_argnames", ('array',)),
  )
  def test_jnp_array_copy(self, argnum_type, argnum_val):
    # https://github.com/jax-ml/jax/issues/3412

    @jit(**{argnum_type: argnum_val})
    def _test(array):
      return array.at[0].set(77)

    x = jnp.asarray([0, 1])
    x_copy = jnp.array(x, copy=True)
    with jtu.ignore_warning():
      _test(x)  # donation

    # Gives: RuntimeError: Invalid argument: CopyToHostAsync() called on invalid buffer.
    print(x_copy)  # doesn't crash

  @jtu.device_supports_buffer_donation()
  def test_specify_donate_argnums_and_argnames(self):
    @jax.jit(donate_argnums=0, donate_argnames=('inp2', 'inp3'))
    def f(inp1, inp2, inp3):
      return inp1 * 2, inp2 * 2, inp3 * 2

    x = jnp.ones((2, 5)) * 4
    y = jnp.ones((2, 5)) * 2
    z = jnp.ones((2, 5))

    f(x, inp2=y, inp3=z)
    self.assertDeleted(x)
    self.assertDeleted(y)
    self.assertDeleted(z)

  def test_resolve_argnums_signature_fail(self):
    api_util.resolve_argnums(int, None, None, None, None, None)  # doesn't crash

  @jtu.device_supports_buffer_donation()
  def test_donate_argnames_with_args(self):
    @jax.jit(donate_argnames='inp1')
    def f(inp1):
      return inp1 * 2

    x = jax.device_put(jnp.ones((2, 5)) * 4, jax.devices()[0])
    f(x)
    self.assertDeleted(x)

  @jtu.device_supports_buffer_donation()
  def test_donate_argnums_with_kwargs(self):
    @jax.jit(donate_argnums=0)
    def f(inp1):
      return inp1 * 2

    x = jax.device_put(jnp.ones((2, 5)) * 4, jax.devices()[0])
    f(inp1=x)
    self.assertDeleted(x)

  def test_donate_args_info_aot(self):
    def fn(x, y):
      return jax.tree.map(lambda i: i * 2, x), y * 2

    x = jax.device_put({"A": np.array(1.0), "B": np.array(2.0)},
                       jax.devices()[0])
    y = jax.device_put(np.array(3.0), jax.devices()[0])

    f = jax.jit(fn, donate_argnums=1)
    lowered = f.lower(x, y)
    args_info = lowered.args_info[0]
    # x is not donated.
    self.assertFalse(args_info[0]['A'].donated)
    self.assertFalse(args_info[0]['B'].donated)
    # y is donated.
    self.assertTrue(args_info[1].donated)

    g = jax.jit(fn, donate_argnums=0)
    lowered = g.lower(x, y)
    args_info = lowered.args_info[0]
    # x is donated.
    self.assertTrue(args_info[0]['A'].donated)
    self.assertTrue(args_info[0]['B'].donated)
    # y is not donated.
    self.assertFalse(args_info[1].donated)

  def test_double_donation(self):
    def add(x, y):
      return x + y

    f = jax.jit(add, donate_argnums=(0,))
    x = jnp.zeros((10,), jnp.float32)

    with self.assertRaises(RuntimeError):
      result = f(x, x)
      result.block_until_ready()

  @parameterized.named_parameters(
      ('argnames', {'donate_argnames': ('z', 'y')}),
      ('argnums', {'donate_argnums': (0, 1)})
  )
  def test_dict_donation(self, jit_kwargs):
    @jax.jit(**jit_kwargs)
    def f(z, y, x):
      return z, y, x

    z = {'c': 3.}
    y = {'b': 2.}
    x = {'a': 1.}

    _, kwargs_info = f.lower(z=z, y=y, x=x).args_info
    self.assertTrue(kwargs_info['z']['c'].donated)
    self.assertTrue(kwargs_info['y']['b'].donated)
    self.assertFalse(kwargs_info['x']['a'].donated)

  @parameterized.named_parameters(
      ('argnames', {'donate_argnames': ('z', 'y')}),
      ('argnums', {'donate_argnums': (0, 1)})
  )
  def test_dict_donation_args_kwargs(self, jit_kwargs):
    @jax.jit(**jit_kwargs)
    def f(z, y, x):
      return z, y, x

    z = {'c': 3.}
    y = {'b': 2.}
    x = {'a': 1.}

    args_info, kwargs_info = f.lower(z, y=y, x=x).args_info
    self.assertTrue(args_info[0]['c'].donated)
    self.assertTrue(kwargs_info['y']['b'].donated)
    self.assertFalse(kwargs_info['x']['a'].donated)

  def test_intersecting_static_and_donate_argnames(self):
    with self.assertRaisesRegex(
        ValueError, "static_argnames and donate_argnames cannot intersect"):
      jax.jit(lambda x: x, static_argnames='x', donate_argnames='x')

  def test_jit_global_cache(self):
    def f(x):
      assert python_should_be_executing
      return x

    python_should_be_executing = True
    jit(f)(2)
    python_should_be_executing = False
    jit(f)(3)

  @jtu.thread_unsafe_test()  # GC effects aren't predictable with threads
  def test_jit_cache_clear(self):
    @jit
    def f(x, y):
      return x + y

    client = jax.devices()[0].client
    gc.collect()
    num_live_initial = len(client.live_executables())
    f(1, 2).block_until_ready()
    gc.collect()
    num_live = len(client.live_executables())
    self.assertEqual(num_live_initial + 1, num_live)
    f.clear_cache()
    gc.collect()
    num_live = len(client.live_executables())
    # You would hope that these would be equal, but in practice we sometimes
    # observe *fewer* live executables after this code runs in threaded tests.
    # I suspect this is an artifact of other caches and garbage collection.
    self.assertGreaterEqual(num_live_initial, num_live)

  def test_pe_close_jaxpr_identity(self):
    # Since the Jaxpr/ClosedJaxpr merge, close_jaxpr is the identity on jaxprs
    # whose consts are attached (in particular, constvar-free jaxprs).
    @jax.jit
    def f(x):
      return lax.cond(x, lambda: x, lambda: ~ x)

    jaxpr = f.trace(True).jaxpr
    self.assertIs(pe.close_jaxpr(jaxpr), jaxpr.jaxpr)

  def test_jit_shallow_copy(self):
    def f(x):
      return copy.copy(x)
    jit(f)(1)

  def test_jit_deep_copy(self):
    def f(x):
      return copy.deepcopy(x)
    jit(f)(1)

  def test_disable_jit(self):
    effects = []

    @jit
    def f(x):
      effects.append(1)
      return x

    with api.disable_jit():
      f(2)
      f(2)
    assert len(effects) == 2

    f(2)
    f(2)
    assert len(effects) == 3

  def test_static_argnum_on_method(self):

    class A:

      @jit(static_argnums=(0,))
      def my_func_jit(self, x):
        return x+2

    A().my_func_jit(3)

  def test_static_argnum_on_static_method_is_not_supported(self):
    with self.assertRaisesRegex(TypeError, "Expected a callable value"):

      class A:

        @jit(static_argnums=(0,))
        @classmethod
        def my_classmethod_jit(cls, x):
          return x+2

  def test_staticmethod_is_not_supported(self):
    with self.assertRaisesRegex(TypeError,
                                "staticmethod arguments are not supported"):

      class A:

        @jit
        @staticmethod
        def my_staticmethod_jit(x):
          return x + 2

  def test_concurrent_jit(self):
    @jit
    def f(x):
      return x + x - 3.

    xs = [self.rng().randn(i) for i in range(10)]
    with concurrent.futures.ThreadPoolExecutor() as executor:
      futures = [executor.submit(partial(f, x)) for x in xs]
      ys = [f.result() for f in futures]
    for x, y in zip(xs, ys):
      self.assertAllClose(x * 2 - 3., y)

  def test_trivial_computations(self):
    x = jnp.array([1, 2, 3])
    y = jit(lambda x: x)(x)
    self.assertNotEqual(x.unsafe_buffer_pointer(), y.unsafe_buffer_pointer())

    z1, z2 = jit(lambda x: (x, x))(x)
    self.assertNotEqual(z1.unsafe_buffer_pointer(), z2.unsafe_buffer_pointer())

    x1, x2 = jnp.array([1, 2]), jnp.array([2, 3])
    z1, z2, z3 = jit(lambda x, y: (y, 1, x))(x1, x2)
    self.assertNotEqual(z1.unsafe_buffer_pointer(), x2.unsafe_buffer_pointer())
    self.assertNotEqual(z3.unsafe_buffer_pointer(), x1.unsafe_buffer_pointer())
    self.assertEqual(z2, 1)

  def test_print_token_buffer_error(self):
    token = jax.lax.create_token()
    with self.assertRaisesRegex(
        RuntimeError, "Cannot convert a token-shape buffer to a numpy array."
    ):
      token._buf._value

  def test_trivial_computations_with_tokens(self):
    @jit
    def noop(arr, token):
      return arr, token

    arr = jnp.ones(10)
    token = jax.lax.create_token()
    _, out_token = noop(arr, token)

    self.assertIsInstance(token, core.Token)
    self.assertIsInstance(out_token, core.Token)
    # Different token objects.
    self.assertIsNot(token, out_token)

  def test_jit_bad_input(self):
    def f(x):
      return x

    err_str = ("Error interpreting argument to .* as an abstract array. The problematic "
               "value is of type .* and was passed to the function at path x.")
    with self.assertRaisesRegex(TypeError, err_str):
      jit(f)("foo")

    # Jax type objects aren't valid data arguments.
    with self.assertRaisesRegex(TypeError, err_str):
      jit(f)(jnp.int32)

  def test_jit_masked_array(self):
    x = np.ma.array([1, 2, 3], mask=[True, False, True])
    f = jit(lambda x: x)
    with self.assertRaisesRegex(ValueError, "numpy masked arrays are not supported"):
      f(x)

  def test_jit_on_all_devices(self):
    # Verifies we can run the same computation on every device present, even
    # if they are, for example, different models of GPU.
    data = self.rng().rand(1000).astype(np.float32)
    f = jit(jnp.negative)
    for device in jax.local_devices():
      x = device_put(data, device=device)
      np.testing.assert_array_equal(-data, f(x))

  def test_jit_nested_donate_ignored(self):
    jit_fun = jit(lambda x: jit(lambda y: y**2, donate_argnums=0)(x))
    a = jax.device_put(jnp.array(1))

    # NOTE(mattjj): stopped raising error here and instead just ignored
    # with self.assertRaisesRegex(ValueError, "nested.*not supported"):
    #   jit_fun(a)

    jit_fun(a)  # doesn't crash

  @jtu.device_supports_buffer_donation()
  def test_jit_donate_vjp(self):
    c, x, y = jnp.array(1.), jnp.array(2.), jnp.array(3.)
    f = jit(lambda x, y: (x * x + y + c, y), donate_argnums=(0, 1))
    (_, z), pullback = jax.vjp(f, x, y)
    self.assertNotDeleted(x)
    self.assertDeleted(y)
    self.assertEqual(z, 3.)
    self.assertAllClose(pullback((1., 1.)), (4., 2.))

  @jtu.device_supports_buffer_donation()
  def test_jit_donate_partial_eval(self):
    f = jit(lambda t, x, y: (x + y, y, x * t), donate_argnums=(1, 2))
    x, y = jnp.array(2.), jnp.array(3.)
    def g(t):
      _, z, xt = f(t, x, y)
      return xt + z * t
    transpose = jax.linear_transpose(g, 1.)
    self.assertDeleted(y)
    self.assertEqual(transpose(1.)[0], 5.)

  def test_jit_reference_dropping(self):
    x = jnp.ones(10)
    f = (lambda x: lambda: x)(x)  # reference to x in f's closure
    g = jit(f)
    x = weakref.ref(x)      # no more strong ref to x in this scope
    assert x() is not None  # x is still around
    f()                     # f runs
    g()                     # g runs
    g()                     # g runs a second time
    del f                   # delete the raw callable
    assert x() is not None  # x is still around
    g()                     # g still runs
    del g                   # no more references to x
    assert x() is None      # x is gone

  def test_jit_of_nonweakreferenceable_function(self):
    class CallableWithSlots:
      __slots__ = []
      def __call__(self, x):
        return x + 1

    c = CallableWithSlots()
    with self.assertRaisesRegex(TypeError, "cannot create weak reference.*"):
      weakref.ref(c)
    # Building a jit object does not crash.
    f = jit(c)
    with self.assertRaisesRegex(TypeError, "cannot create weak reference.*"):
      # Calling the jit object will fail, but not because of the C++ JIT. The
      # Python-level jit cache requires weak reference support.
      f(3)

  def test_jit_raises_on_first_invocation_on_non_hashable_static_argnum(self):
    f = lambda x, y: x + 3
    jitted_f = jit(f, static_argnums=(1,))

    msg = "Non-hashable static arguments are not supported"
    with self.assertRaisesRegex(ValueError, msg):
      jitted_f(1, np.asarray(1))

  def test_cpp_jit_raises_on_non_hashable_static_argnum(self):
    f = lambda x, y: x + 3
    jitted_f = jit(f, static_argnums=[1])

    jitted_f(1, 1)

    msg = "Non-hashable static arguments are not supported"

    with self.assertRaisesRegex(ValueError, msg):
      jitted_f(1, np.asarray(1))

    class HashableWithoutEq:

      def __hash__(self):
        return 1

      def __eq__(self, other):
        raise NotImplementedError(
            "A Python error is as is, without stack trace")

    with self.assertRaisesRegex(
        ValueError,
        re.escape("static arguments should be comparable using __eq__")):
      jitted_f(1, HashableWithoutEq())
      # __eq__ would only be called if we might have a cache hit. Call the
      # function a second time with exactly the same arguments to make sure that
      # we could.
      jitted_f(1, HashableWithoutEq())

  def test_cpp_jit_raises_other_exceptions_when_hashing_fails(self):
    class A:
      def __hash__(self):
        raise ValueError

    f = jax.jit(lambda x: x + 1, static_argnums=(0,))
    a = A()
    with self.assertRaisesRegex(ValueError, '^$'):  # no extra message
      f(a)

  def test_cpp_jitted_function_returns_PyBuffer(self):
    jitted_f = jit(lambda a: a + 1)
    jitted_f(1)
    out = jitted_f(2)
    self.assertIsInstance(out, array.ArrayImpl)

  @jtu.skip_on_devices("cpu")
  def test_explicit_backend(self):
    f = lambda x: x + 1
    with jtu.ignore_warning(category=DeprecationWarning,
                            message="backend and device argument"):
      jitted_f = jax.jit(f, backend=jtu.device_under_test())
      jitted_f_cpu = jax.jit(f, backend="cpu")

    result = jitted_f(1.)
    result_cpu = jitted_f_cpu(1.)
    self.assertEqual(list(result.devices())[0].platform, jtu.device_under_test())
    self.assertEqual(list(result_cpu.devices())[0].platform, "cpu")

  @jtu.skip_on_devices("cpu")
  def test_device_to_device_copy_between_backends(self):
    # b/186624243
    f = lambda x: x + 1
    with jtu.ignore_warning(category=DeprecationWarning,
                            message="backend and device argument"):
      jitted_f = jax.jit(f, backend=jtu.device_under_test())
      jitted_f_cpu = jax.jit(f, backend="cpu")

    x = np.arange(30).reshape(1, 10, 3)
    result = jitted_f(x)
    result_cpu = jitted_f_cpu(result)
    result_2 = jitted_f(result_cpu)
    result_cpu_2 = jitted_f_cpu(result_2)
    self.assertAllClose(result_2, x + 3)
    self.assertAllClose(result_cpu_2, x + 4)

  @jtu.skip_on_devices("cpu")
  @jtu.ignore_warning(category=DeprecationWarning,
                      message="backend and device argument")
  def test_mismatched_nested_backends(self):
    @jax.jit(backend=jtu.device_under_test())
    def f(x):
      return jax.jit(lambda x: x + 1, backend="cpu")(x)

    msg = 'Received incompatible devices for jitted computation'
    with self.assertRaisesRegex(ValueError, msg):
      f(1.)

  @jax.legacy_prng_key('allow')
  def test_omnistaging(self):
    # See https://github.com/jax-ml/jax/issues/5206

    # TODO(frostig): remove `wrap` once we always enable_custom_prng
    def wrap(arr):
      arr = np.array(arr, dtype=np.uint32)
      if config.enable_custom_prng.value:
        return jax.random.wrap_key_data(arr)
      else:
        return arr

    key_list = [None]

    def init():
      key, subkey = jax.random.split(key_list[0])
      key_list[0] = key
      return jax.random.normal(subkey, ())

    key_list[0] = wrap([2384771982, 3928867769])
    init()
    jit(init)()
    self.assertIsInstance(key_list[0], core.Tracer)
    del key_list[0]

  def test_jit_wrapped_attributes(self):
    def f(x: int) -> int:
      """docstring of f."""
      return x + 1
    f.some_value = 4
    jf = jit(f)
    for attr in ["doc", "name", "module", "qualname", "annotations"]:
      self.assertEqual(
        {attr: getattr(f, f"__{attr}__")},
        {attr: getattr(jf, f"__{attr}__")})
    self.assertEqual(f.some_value, jf.some_value)

  def test_jit_python_builtin(self):
    x = jnp.array([1, 2])
    expected = x + 1
    jit_add = jit(operator.add, static_argnums=(1,))
    actual = jit_add(x, 1)
    self.assertArraysEqual(expected, actual)

  def test_infer_argnums_and_argnames(self):
    def f(x, y=1):
      pass

    sig = inspect.signature(f)

    argnums, argnames = api_util.infer_argnums_and_argnames(
        sig, argnums=None, argnames=None)
    assert argnums == ()
    assert argnames == ()

    argnums, argnames = api_util.infer_argnums_and_argnames(
        sig, argnums=0, argnames=None)
    assert argnums == (0,)
    assert argnames == ('x',)

    argnums, argnames = api_util.infer_argnums_and_argnames(
        sig, argnums=None, argnames='y')
    assert argnums == (1,)
    assert argnames == ('y',)

    argnums, argnames = api_util.infer_argnums_and_argnames(
        sig, argnums=0, argnames='y')  # no validation
    assert argnums == (0,)
    assert argnames == ('y',)

    argnums, argnames = api_util.infer_argnums_and_argnames(
        sig, argnums=-1, argnames=None)  # no validation
    assert argnums == (-1,)
    assert argnames == ('y',)

    def g(x, y, *args):
      pass

    sig = inspect.signature(g)

    argnums, argnames = api_util.infer_argnums_and_argnames(
        sig, argnums=(1, 2), argnames=None)
    assert argnums == (1, 2)
    assert argnames == ('y',)

    argnums, argnames = api_util.infer_argnums_and_argnames(
        sig, argnums=(1, -1), argnames=None)
    assert argnums == (1, -1)
    assert argnames == ('y',)

    def h(x, y, **kwargs):
      pass

    sig = inspect.signature(h)

    argnums, argnames = api_util.infer_argnums_and_argnames(
        sig, argnums=None, argnames=('foo', 'bar'))
    assert argnums == ()
    assert argnames == ('foo', 'bar')

  def test_jit_with_static_argnames(self):

    def f(x):
      assert x == 'foo'
      return 1

    f_nums = jit(f, static_argnums=0)
    assert f_nums('foo') == 1
    assert f_nums(x='foo') == 1

    f_names = jit(f, static_argnames='x')
    assert f_names('foo') == 1
    assert f_names(x='foo') == 1

  def test_new_static_argnum_on_keyword_arguments(self):
    f = jit(lambda x: x, static_argnums=0)
    y = f(x=4)
    assert y == 4

  def test_new_static_argnum_with_default_arguments(self):
    f = jit(lambda x=4: x, static_argnums=0)
    y = f()
    assert y == 4

  def test_jit_with_mismatched_static_argnames(self):
    x_is_tracer, y_is_tracer = False, False
    def f(x, y):
      assert isinstance(x, core.Tracer) == x_is_tracer
      assert isinstance(y, core.Tracer) == y_is_tracer
      return 1

    # If both static_argnums and static_argnames are provided, they are allowed
    # to disagree and `jit` will respect the user's choices.
    f_nums = jit(f, static_argnums=1, static_argnames=())
    x_is_tracer, y_is_tracer = True, False
    assert f_nums(2, 'foo') == 1
    x_is_tracer, y_is_tracer = True, True
    assert f_nums(1, y=2) == 1

    f_names = jit(f, static_argnums=(), static_argnames='y')
    x_is_tracer, y_is_tracer = True, True
    assert f_names(2, 3) == 1
    x_is_tracer, y_is_tracer = True, False
    assert f_names(1, y='foo') == 1

    f_mixed = jit(f, static_argnums=(1,), static_argnames='x')
    x_is_tracer, y_is_tracer = True, False
    assert f_mixed(2, 'foo') == 1
    x_is_tracer, y_is_tracer = True, True
    assert f_mixed(1, y=3) == 1
    x_is_tracer, y_is_tracer = False, True
    assert f_mixed(x='foo', y=3) == 1

  # TODO(zhangqiaorjc): Test pruning constants after DCE pass prunes primitive
  # applications.
  @parameterized.parameters(2, 3, 4)
  def test_jit_with_pruned_args(self, num_args):
    def f(*args):
      used = np.array(2)
      return args[1] + used
    f_pruned = jit(f)
    args = range(num_args)
    np.testing.assert_allclose(f_pruned(*args), 3)

  def testBuffersAreFreedPromptly(self):
    # Regression test for a bug where garbage collection was delayed too long
    # for NumPy buffers that are aliased zero-copy by the runtime.
    @jit
    def f(x):
      return x + 1

    refs = []
    x = np.ones((10000,), np.float32)
    for step in range(1000):
      x = f(x)
      refs.append(weakref.ref(x))
      x = np.asarray(x)

    # We expect most of the input buffers to have been garbage
    # collected in parallel with the execution. We can't call
    # block_until_ready() here because it would force a garbage collection.
    live_refs = len([ref for ref in refs if ref() is not None])
    self.assertLessEqual(live_refs, 100)

  def test_jit_lower_compile(self):
    def f(x):
      return jnp.sqrt(x ** 2) + 1.

    f_jit = jit(f)
    lowered = f_jit.lower(1.)
    compiled = lowered.compile()
    self.assertAllClose(compiled(1.), 2.)
    self.assertEqual(lowered.in_avals, compiled.in_avals)
    expected_dtype = np.float64 if config.enable_x64.value else np.float32
    for obj in [lowered, compiled]:
      self.assertEqual(
          obj.in_avals,
          ((core.ShapedArray([], expected_dtype, weak_type=True),), {}))
      self.assertEqual(obj.in_tree, jax.tree.flatten(((0,), {}))[1])

  def test_jit_lower_duck_typing(self):
    f_jit = jit(lambda x: 2 * x)
    f_low = f_jit.lower(jax.ShapeDtypeStruct((), 'float32'))  # doesn't crash
    f_exe = f_low.compile()
    self.assertAllClose(f_exe(jnp.float32(1.)), jnp.float32(2.))

  def test_jit_lower_compile_in_tree_mismatch(self):
    def f(x):
      return jnp.sqrt(x ** 2) + 1.

    f_jit = jit(f)
    f_low = f_jit.lower(1.)
    f_exe = f_low.compile()
    self.assertRaisesRegex(
        TypeError,
        'Function compiled with input pytree does not match the input pytree it'
        ' was called with',
        lambda: f_exe([1.]))

  def test_jit_lower_compile_trivial(self):
    def f(x): return x
    out = jit(f).lower(1.).compile()(4.)
    self.assertAllClose(out, 4.)

  def test_jit_lower_compile_sharding_computation(self):
    s = make_single_device_sharding(jax.devices()[0])
    def f(x): return jax.lax.with_sharding_constraint(x, s)
    out = jit(f).lower(1.).compile()(4.)
    self.assertAllClose(out, 4.)

  def test_jit_lower_compile_trivial_in_tree_mismatch(self):
    def f(x): return x
    f_exe = jit(f).lower(1.).compile()
    self.assertRaisesRegex(
        TypeError,
        "Function compiled with input pytree does not match the input pytree it"
        " was called with",
        lambda: f_exe([4.0]),
    )

  def test_jit_lower_compile_arg_type_mismatch(self):
    def f(x):
      return jnp.sqrt(x ** 2) + 1.

    x = jnp.array(1, dtype=int)
    x_f32 = x.astype(jnp.float32)
    x_i32 = x.astype(jnp.int32)
    f_exe = jit(f).lower(x_f32).compile()
    self.assertRaisesRegex(
        TypeError,
        r"Argument types differ .*"
        r"The mismatches are:\n"
        r"Argument 'x' compiled with.*float32.*and called with.*int32.*",
        lambda: f_exe(x_i32))

  def test_jit_lower_compile_multi_arg(self):
    def f(*args):
      x, *_ = args
      return jnp.sqrt(x ** 2) + 1.
    f_exe = jit(f).lower(1., 1.).compile()
    self.assertAllClose(f_exe(1., 1.), 2.)

  def test_jit_lower_compile_trivial_multi_arg(self):
    def f(*args):
      x, *_ = args
      return x
    f_exe = jit(f).lower(1., 1.).compile()
    self.assertAllClose(f_exe(1., 1.), 1.)

  def test_jit_lower_donate_argnums_available(self):
    def f(*args):
      x, *_ = args
      return x + 4.
    f_low = jit(f, donate_argnums=(0,)).lower(1., 1.)
    f_com = f_low.compile()
    f_low.donate_argnums == f_com.donate_argnums == (0,)

  def test_jit_lower_compile_vmap(self):
    f = jit(lambda x: x + 4).lower(1.).compile()
    def err():
      return jax.vmap(lambda x: f(x) + 2)(jnp.ones(3))
    self.assertRaisesRegex(
        TypeError,
        "Cannot apply JAX transformations to a function lowered and compiled "
        "for a particular signature. Detected .*BatchTracer",
        err)

  def test_jit_lower_as_text(self):
    f = jit(lambda x: x + 4).lower(1.)
    self.assertIsInstance(f.as_text(), str)
    self.assertIsInstance(f.as_text(dialect='hlo'), str)
    self.assertIsInstance(f.as_text(dialect="stablehlo"), str)

  def test_jit_lower_compiler_ir(self):
    f = jit(lambda x: x + 4).lower(1.)
    self.assertIsNotNone(f.compiler_ir())
    self.assertIsNotNone(f.compiler_ir(dialect='hlo'))
    self.assertIsNotNone(f.compiler_ir(dialect="stablehlo"))

  def test_jit_lower_trivial_compiler_ir(self):
    f = jit(lambda x: x).lower(1.)
    self.assertIsNotNone(f.compiler_ir())
    self.assertIsNotNone(f.compiler_ir(dialect='hlo'))
    self.assertIsNotNone(f.compiler_ir(dialect="stablehlo"))

  def test_jit_replica_attributes(self):
    hlo = jit(lambda x: x + 4).lower(1.).as_text("stablehlo")
    self.assertIn("mhlo.num_partitions = 1", hlo)
    self.assertIn("mhlo.num_replicas = 1", hlo)

  def test_jit_lower_no_pruning(self):
    compiled = jit(lambda x, y: x + y).lower(1., 2.).compile()
    self.assertEqual(compiled._executable._kept_var_idx, {0, 1})
    self.assertLen(compiled._executable.in_avals, 2)

    compiled = jit(lambda x, y: x).lower(1., 2.).compile()
    self.assertEqual(compiled._executable._kept_var_idx, {0})
    self.assertLen(compiled._executable.in_avals, 1)

    compiled = jit(lambda x, y: x, keep_unused=True).lower(
        1., 2.).compile()
    self.assertEqual(compiled._executable._kept_var_idx, {0, 1})
    self.assertLen(compiled._executable.in_avals, 2)
    # Also works with jax.jit
    jitted_f = jit(lambda x, y: x, keep_unused=True)
    with jtu.count_pjit_cpp_cache_miss() as count:
      _ = jitted_f(1, 2)
    self.assertEqual(count(), 1)

  def test_jit_lower_compile_compiler_ir(self):
    f = jit(lambda x: x + 4).lower(1.).compile()
    self.assertIsNotNone(f.runtime_executable())

  def test_jit_lower_trivial_compile_compiler_ir(self):
    f = jit(lambda x: x).lower(1.).compile()
    self.assertIsNotNone(f.runtime_executable())

  def test_jit_lower_compile_as_text(self):
    f = jit(lambda x: x).lower(1.).compile()
    g = jit(lambda x: x + 4).lower(1.).compile()
    self.assertIsInstance(f.as_text(), (str, type(None)))
    self.assertIsInstance(g.as_text(), (str, type(None)))

  def test_jit_lower_cost_analysis(self):
    # TODO(b/261771737): add support for uncompiled cost analysis in C API.
    if xla_bridge.using_pjrt_c_api():
      raise unittest.SkipTest("C API does not support uncompiled cost analysis")
    f = jit(lambda x: x).lower(1.)
    g = jit(lambda x: x + 4).lower(1.)
    f.cost_analysis()  # doesn't raise
    g.cost_analysis()  # doesn't raise

  def test_jit_lower_compile_cost_analysis(self):
    f = jit(lambda x: x).lower(1.).compile()
    g = jit(lambda x: x + 4).lower(1.).compile()
    self.assertIsNotNone(f.cost_analysis())
    self.assertIsNotNone(g.cost_analysis())

  def test_jit_lower_compile_memory_analysis(self):
    f = jit(lambda x: x).lower(1.).compile()
    g = jit(lambda x: x + 4).lower(1.).compile()
    f.memory_analysis()  # doesn't raise
    g.memory_analysis()  # doesn't raise

  def test_jit_lower_compile_executable(self):
    f = jit(lambda x: x).lower(1.).compile()
    g = jit(lambda x: x + 4).lower(1.).compile()
    self.assertIsNotNone(f.runtime_executable())
    self.assertIsNotNone(g.runtime_executable())

  def test_jit_lower_compile_with_compiler_options(self):
    def f(x):
      return jnp.sqrt(x ** 2) + 1.

    f_jit = jit(f)
    lowered = f_jit.lower(1.)
    lowered.compile(  # doesn't crash
        compiler_options={
            "xla_embed_ir_in_executable": True,
            "xla_dump_max_hlo_modules": 200,
            "xla_gpu_auto_spmd_partitioning_memory_budget_ratio": 0.5,
        }
    )

  @jtu.run_on_devices("gpu")
  def test_jit_lower_compile_with_individually_defined_outputs(self):
    def f(x):
      return x + 1, x * 2

    x = jnp.arange(4, dtype=jnp.float32)
    executable = jit(f).lower(x).compile(
        compiler_options={"individually_defined_output_indices": (0, 1)}
    )

    add, multiply = jax.device_get(executable(x))
    self.assertArraysEqual(add, np.arange(4, dtype=np.float32) + 1)
    self.assertArraysEqual(multiply, np.arange(4, dtype=np.float32) * 2)

  def test_compile_options_jit(self):
    def f(x):
      return jnp.sqrt(x ** 2) + 1.

    jit(
        f,
        compiler_options={
            "xla_embed_ir_in_executable": True,
            "xla_dump_max_hlo_modules": 200,
            "xla_gpu_auto_spmd_partitioning_memory_budget_ratio": 0.5,
        })(1.0)  # doesn't crash.

  def test_effort_level_compiler_option(self):
    def f(x):
      return jnp.sqrt(x**2) + 1.0

    jit(
        f,
        compiler_options={
            "optimization_level": jax.CompilerEffortLevel.O1,
            "memory_fitting_level": jax.CompilerEffortLevel.O1,
        },
    )(
        1.0
    )  # doesn't crash.

  def test_effort_level_as_strings_compiler_option(self):
    def f(x):
      return jnp.sqrt(x**2) + 1.0

    jit(
        f,
        compiler_options={
            "optimization_level": "O0",
            "memory_fitting_level": "O0",
        },
    )(
        1.0
    )  # doesn't crash.

  def test_jit_lower_compile_with_compiler_options_invalid(self):
    def f(x):
      return jnp.sqrt(x ** 2) + 1.

    f_jit = jit(f)
    lowered = f_jit.lower(1.)

    self.assertRaisesRegex(
        jax.errors.JaxRuntimeError, "No such compile option: 'invalid_key'",
        lambda: lowered.compile(
            compiler_options={"invalid_key": "invalid_value"}))

    self.assertRaisesRegex(
        jax.errors.JaxRuntimeError, "is not a valid bool value.",
        lambda: lowered.compile(
            compiler_options={"xla_embed_ir_in_executable": "invalid_value"}))

  def test_jit_compile_with_compiler_options_multiple(self):
    def f(x):
      return jnp.sqrt(x ** 2) + 1.

    with jtu.count_jit_compilation_cache_miss() as count:
      jit(f, compiler_options={"xla_embed_ir_in_executable": True})(1.)
      jit(f, compiler_options={"xla_embed_ir_in_executable": False})(1.)
    self.assertEqual(count(), 2)

    # We should still error on invalid options after some valid compiles
    with self.assertRaisesRegex(
        jax.errors.JaxRuntimeError, "No such compile option: 'invalid_key'"):
      jit(f, compiler_options={"invalid_key": "invalid_value"})(1.)

  def test_lower_compile_with_compiler_options_multiple(self):
    def f(x):
      return jnp.sqrt(x ** 2) + 1.

    f_jit = jit(f)
    lowered = f_jit.lower(1.)

    l1 = lowered.compile()
    l2 = lowered.compile(
        compiler_options={"xla_embed_ir_in_executable": True})
    l3 = lowered.compile(
        compiler_options={"xla_embed_ir_in_executable": False})

    # Ideally we could test that these objects are different only in
    # that they respect the different options. Object identity is a
    # heuristic proxy for that.
    self.assertTrue(l1 is not l2)
    self.assertTrue(l1 is not l3)
    self.assertTrue(l2 is not l3)

    # We should still error on invalid options after some valid compiles
    self.assertRaisesRegex(
        jax.errors.JaxRuntimeError, "No such compile option: 'invalid_key'",
        lambda: lowered.compile(
            compiler_options={"invalid_key": "invalid_value"}))

  def test_jit_enum_as_dict_keys_fails(self):
    class E(enum.Enum):
      A = 0
      B = 1

    @jit
    def f(d) -> float:
      return d[E.A]

    with self.assertRaisesRegex(
        (TypeError, ValueError),
        "('<' not supported|Comparator raised exception).*"):
      f({E.A: 1.0, E.B: 2.0})

  def test_jit_static_argnums_requires_type_equality(self):
    # See: https://github.com/jax-ml/jax/pull/9311
    @jit(static_argnums=(0,))
    def f(k):
      assert python_should_be_executing
      return k

    # Values of 'x' that compare as equal but have different types do not lead
    # to cache hits.
    for x in [1, True, 1.0]:
      python_should_be_executing = True
      self.assertEqual(x, f(x))
      python_should_be_executing = False
      self.assertEqual(x, f(x))

  def test_jit_static_argnums_not_shared_between_jit_instances(self):
    # The C++ dispatch cache is shared between jit instances of the same
    # function. Instances that differ in which arguments are static must not
    # share entries, even when the dynamic avals and the static values match.
    def f(a, b):
      return a * 10 + b

    x = jnp.float32(2.)
    self.assertEqual(jit(f, static_argnums=0)(1, x), 12.)
    self.assertEqual(jit(f, static_argnums=1)(x, 1), 21.)

    def g(a, b):
      return a * 10 + b

    self.assertEqual(jit(g, static_argnames='a')(1, x), 12.)
    self.assertEqual(jit(g, static_argnames='b')(x, 1), 21.)

  @jtu.thread_unsafe_test()  # count_pjit_cpp_cache_miss is not thread-safe
  def test_jit_options_not_shared_between_jit_instances(self):
    def f(x, y):
      return x + 1

    x = jnp.arange(3.)
    with jtu.count_pjit_cpp_cache_miss() as count:
      jit(f)(x, x)
      jit(f)(x, x)
      self.assertEqual(count(), 1)
      jit(f, keep_unused=True)(x, x)
      self.assertEqual(count(), 2)
      jit(f, donate_argnums=1)(x, jnp.arange(3.))
      self.assertEqual(count(), 3)
      jit(f, static_argnums=1)(x, 1)
      self.assertEqual(count(), 4)
      jit(f, static_argnames='y')(x, 1)
      self.assertEqual(count(), 4)

  def test_caches_depend_on_axis_env(self):
    # https://github.com/jax-ml/jax/issues/9187
    f = lambda: lax.axis_size("i")
    g = jax.jit(f)
    expected = jax.vmap(f, axis_name="i", axis_size=2, out_axes=None)()
    ans = jax.vmap(g, axis_name="i", axis_size=2, out_axes=None)()
    self.assertEqual(ans, expected)

    # This second call to g could erroneously get a cache hit.
    expected = jax.vmap(f, axis_name="i", axis_size=3, out_axes=None)()
    ans = jax.vmap(g, axis_name="i", axis_size=3, out_axes=None)()
    self.assertEqual(ans, expected)

  # Since stackless, the vmap(f) version gets compiled a second time
  @unittest.skip
  def test_caches_dont_depend_on_unnamed_axis_env(self):
    # https://github.com/jax-ml/jax/issues/9187
    f = jax.jit(lambda: jnp.sin(1))
    expected = f()
    with jtu.count_jit_and_pmap_lowerings() as count:  # noqa: F841
      ans = jax.vmap(f, axis_size=2, out_axes=None)()
    self.assertEqual(count(), 0)  # no compiles
    self.assertArraysAllClose(ans, expected, check_dtypes=True)

  def test_cache_key_defaults(self):
    # https://github.com/jax-ml/jax/discussions/11875
    f = jit(lambda x: (x ** 2).sum())
    self.assertEqual(f._cache_size(), 0)
    x = jnp.arange(5.0)
    for _ in range(3):
      _ = f(x)
    self.assertEqual(f._cache_size(), 1)

  @jtu.sample_product(dtype=jtu.dtypes.numeric)
  def test_jit_non_native_byte_order(self, dtype):
    # Regression test for https://github.com/jax-ml/jax/issues/42712
    native = np.array([1, 3], dtype=dtype)
    swapped = native.astype(native.dtype.newbyteorder('S'))

    f_cold = jit(lambda x: x)
    with self.assertRaisesRegex(TypeError, "Error interpreting argument") as cm:
      f_cold(swapped)
    self.assertIn("is not a valid JAX array type", str(cm.exception.__cause__))

    f_warm = jit(lambda x: x)
    _ = f_warm(native)
    with self.assertRaisesRegex(TypeError, "Error interpreting argument") as cm:
      f_warm(swapped)
    self.assertIn("is not a valid JAX array type", str(cm.exception.__cause__))

  def test_jit_nan_times_zero(self):
    # https://github.com/jax-ml/jax/issues/4780
    def f(x):
      return 1 + x * 0
    self.assertAllClose(f(np.nan), np.nan)
    self.assertAllClose(jit(f)(np.nan), np.nan)

  def test_no_tracing(self):
    @jax.jit
    def f(x):
      return x

    x = jnp.arange(3)
    y = jnp.arange(4)

    _ = f(x)  # no crash

    with self.assertRaisesRegex(RuntimeError, 'no_tracing'):
      with jax.no_tracing():
        _ = f(y)  # crash!

  def test_no_execution(self):
    @jax.jit
    def f():
      return jnp.ones(3)

    f()  # no crash
    with self.assertRaisesRegex(RuntimeError, 'no_execution'):
      with jax.no_execution():
        f()  # crash
    f()  # no crash

  def test_sum_of_closed_over_bools(self, N=32):
    # Regression test for https://github.com/jax-ml/jax/issues/35762
    mask = jnp.ones(N, dtype=jnp.bool_)

    with self.subTest("eager"):
      self.assertEqual(jnp.sum(mask), N)

    with self.subTest("jit arg"):
      self.assertEqual(jax.jit(lambda m: jnp.sum(m))(mask), N)

    with self.subTest("jit closure"):
      self.assertEqual(jax.jit(lambda: jnp.sum(mask))(), N)

  def test_jit_large_fusion_intrinsic_lowering(self):
    # Regression test for https://github.com/jax-ml/jax/issues/43054:
    # XLA:CPU LowerXlaIntrinsicLibPass previously ran greedy region
    # simplification on fusions with many control-flow blocks, causing
    # compilation hangs on large modules with math intrinsics.
    n = 64
    perm = [(i * 7) % n for i in range(n)]

    @jit
    def f(x):
      y = jnp.exp(x)
      parts = [y[p : p + 1] for p in perm]
      z = jnp.concatenate(parts, axis=0)
      return lax.while_loop(
          lambda state: state[0] < 3,
          lambda state: (
              state[0] + 1,
              lax.cond(
                  state[0] % 2 == 0,
                  lambda v: jnp.log1p(jnp.exp(v)),
                  lambda v: jnp.exp(jnp.log1p(v)),
                  state[1],
              ),
          ),
          (jnp.int32(0), z),
      )[1]

    x = jnp.linspace(-0.5, 0.5, n)
    out = f(x)

    expected = np.exp(np.asarray(x))[perm]
    for step in range(3):
      if step % 2 == 0:
        expected = np.log1p(np.exp(expected))
      else:
        expected = np.exp(np.log1p(expected))
    tol = {np.float32: 1e-3, np.float64: 1e-6}
    self.assertAllClose(out, expected, rtol=tol, atol=tol)

  def test_execution_options_custom_options(self):
    traces = 0

    @jax.jit
    def f(x):
      nonlocal traces
      traces += 1
      return x + 1

    compiled = f.lower(1).compile()
    self.assertEqual(f(1), 2)
    with jax.execution_options(custom_options={"scale": 2.5, "count": 7,
                                               "mode": "fast", "flag": True,
                                               "ids": [1, 2, 3]}):
      self.assertEqual(f(1), 2)
      self.assertEqual(compiled(1), 2)
      with jax.execution_options(custom_options={"count": 8}):
        self.assertEqual(f(1), 2)
        self.assertEqual(compiled(1), 2)
    self.assertEqual(f(1), 2)
    self.assertEqual(traces, 1)

    with self.assertRaisesRegex(TypeError, "Unsupported custom option"):
      with jax.execution_options(custom_options={"bad": object()}):
        f(1)


class APITest(jtu.JaxTestCase):

  def test_grad_item(self):
    def f(x):
      if x.astype(bool).item():
        return x ** 2
      else:
        return x
    out = jax.grad(f)(2.0)
    self.assertEqual(out, 4)

  def test_jit_item(self):
    def f(x):
      return x.item()
    x = jnp.array(1.0)
    self.assertEqual(f(x), x)
    with self.assertRaisesRegex(core.ConcretizationTypeError, "Abstract tracer value"):
      jax.jit(f)(x)

  @parameterized.named_parameters(
      ('grad', jax.grad),
      ('jacfwd', jax.jacfwd),
      ('jacref', jax.jacrev),
  )
  def test_grad_wrap(self, transform):
    # Ensures that transforms wrap transformed functions with the correct signature.

    @jit(static_argnames=['flag'])
    @transform
    def my_function(x, flag):
      return x if flag else jnp.zeros_like(x)

    self.assertEqual(my_function(1.0, False), 0.0)
    self.assertEqual(my_function(1.0, True), 1.0)

  def test_grad_bad_input(self):
    def f(x):
      return x

    self.assertRaisesRegex(
        TypeError, ".* 'foo' of type <.*'str'> is not a valid JAX type",
        lambda: grad(f)("foo"))

  def test_grad_argnums(self):
    def f(x, y, z, flag=False):
      assert flag
      return 1.0 * x + 2.0 * y + 3.0 * z

    assert grad(f)(1.0, 1.0, 1.0, flag=True) == 1.0
    assert grad(f, argnums=1)(1.0, 1.0, 1.0, flag=True) == 2.0
    assert grad(f, argnums=(2, 0))(1.0, 1.0, 1.0, flag=True) == (3.0, 1.0)

  def test_value_and_grad_argnums(self):
    def f(x, y, z, flag=False):
      assert flag
      return 1.0 * x + 2.0 * y + 3.0 * z

    y = f(1.0, 1.0, 1.0, flag=True)
    assert api.value_and_grad(f)(1.0, 1.0, 1.0, flag=True) == (y, 1.0)
    assert api.value_and_grad(f, argnums=1)(1.0, 1.0, 1.0, flag=True) == (y, 2.0)
    assert api.value_and_grad(f, argnums=(2, 0))(1.0, 1.0, 1.0, flag=True) == (y, (3.0, 1.0))

  @parameterized.named_parameters(
      ("grad", lambda f, argnums: api.grad(f, argnums=argnums)),
      ("value_and_grad",
       lambda f, argnums: api.value_and_grad(f, argnums=argnums)),
      ("fwd_and_bwd",
       lambda f, argnums: api.fwd_and_bwd(f, argnums=argnums)[0]),
      ("jacfwd", lambda f, argnums: api.jacfwd(f, argnums=argnums)),
      ("jacrev", lambda f, argnums: api.jacrev(f, argnums=argnums)),
      ("hessian", lambda f, argnums: api.hessian(f, argnums=argnums)),
  )
  def test_duplicate_argnums_error(self, transform):
    # https://github.com/jax-ml/jax/issues/42952
    def f(x, y):
      if x is None or y is None:
        raise AssertionError("f should not be called with a None argument.")
      return 2.0 * x + y

    x = jnp.array(4.0)
    y = jnp.array(1.0)
    msg = "must not contain duplicates"
    with self.assertRaisesRegex(ValueError, msg):
      transform(f, (0, 0))(x, y)
    # Negative indices that alias a non-negative index are also duplicates.
    with self.assertRaisesRegex(ValueError, msg):
      transform(f, (1, -1))(x, y)
    with self.assertRaisesRegex(ValueError, msg):
      transform(f, (-2, 0))(x, y)
    # Unique argnums (in any order) still work.
    transform(f, (1, 0))(x, y)
    transform(f, (-1, 0))(x, y)

  def test_value_and_grad_duplicate_argnums_does_not_call_fun(self):
    # https://github.com/jax-ml/jax/issues/42952
    calls = []

    def f(x):
      calls.append(x)
      return 2 * x

    with self.assertRaisesRegex(ValueError, "must not contain duplicates"):
      api.value_and_grad(f, argnums=(0, 0))(jnp.array(4.0))
    self.assertEmpty(calls)

  @jtu.thread_unsafe_test()  # Concurrent cache eviction means we may retrace.
  def test_grad_of_jit(self):
    side = []

    @jit
    def f(x):
      side.append(None)
      return x * x

    assert grad(f)(1.0) == 2.0
    assert len(side) == 1
    assert grad(f)(2.0) == 4.0
    assert len(side) == 1

  @jtu.thread_unsafe_test()  # Concurrent ache eviction means we may retrace.
  def test_jit_of_grad(self):
    side = []

    @jit
    def f(x):
      side.append(None)
      return x * x

    g = jit(grad(f))
    assert g(1.0) == 2.0
    assert len(side) == 1
    assert g(2.0) == 4.0
    assert len(side) == 1

  @jtu.thread_unsafe_test()  # Concurrent ache eviction means we may retrace.
  def test_fwd_and_bwd(self):
    def f(x, W):
      return x @ W

    x = W = cot_out = jnp.ones((4,4))
    expected_y, f_vjp = api.vjp(f, x, W)
    expected_cot_x, expected_cot_W = f_vjp(cot_out)

    fwd, bwd = api.fwd_and_bwd(f, argnums=(0,1))
    y, residuals = fwd(x, W)
    cot_x, cot_W = bwd(residuals, cot_out)

    self.assertArraysAllClose(y, expected_y)
    self.assertArraysAllClose(cot_x, expected_cot_x)
    self.assertArraysAllClose(cot_W, expected_cot_W)

    with jax.no_tracing():
      y, residuals = fwd(x, W)
      cot_x, cot_W = bwd(residuals, cot_out)  # no recompilation

  @jtu.sample_product(has_aux=[False, True], jitted=[False, True])
  def test_fwd_and_bwd_kwargs(self, has_aux, jitted):
    def f(x, *, scale=1.0, bias):
      value = scale * jnp.sum(x) + bias
      return (value, (scale, bias)) if has_aux else value

    x = jnp.arange(1.0, 4.0)
    kwargs = dict(scale=0.5, bias=2.0)
    fwd, bwd = api.fwd_and_bwd(f, argnums=0, has_aux=has_aux, jitted=jitted)
    value, residuals, *aux = fwd(x, **kwargs)
    grads = bwd(residuals, jnp.ones(()))
    expected_out, expected_grads = api.value_and_grad(
        f, has_aux=has_aux)(x, **kwargs)
    self.assertAllClose((value, *aux) if has_aux else value, expected_out)
    self.assertAllClose(grads, expected_grads)

  @parameterized.named_parameters(
      {"testcase_name": f"_{transform.__name__}", "transform": transform}
      for transform in [grad, jacfwd, jacrev])
  def test_ad_weak_types(self, transform):
    out = transform(lambda x: x)(1.0)
    self.assertTrue(dtypes.is_weakly_typed(out))

  def test_bad_input(self):
    def f(x):
      return x

    with self.assertRaisesRegex(TypeError, ".* 'foo' of type <.*'str'> is not a valid JAX type"):
      grad(f)("foo")

    err_str = ("Error interpreting argument to .* as an abstract array. The problematic "
               "value is of type .* and was passed to the function at path x.")
    with self.assertRaisesRegex(TypeError, err_str):
      jit(f)("foo")

  def test_grad_tuple_output(self):
    jtu.check_raises(lambda: grad(lambda x: (x,x))(1.0), TypeError,
                     "Gradient only defined for scalar-output functions. ")

  def test_grad_unit_output(self):
    jtu.check_raises(lambda: grad(lambda x: ())(np.zeros(3)), TypeError,
                     "Gradient only defined for scalar-output functions. ")

  def test_grad_nonscalar_output(self):
    jtu.check_raises(lambda: grad(lambda x: x)(np.zeros(3)), TypeError,
                     "Gradient only defined for scalar-output functions. ")

  def test_grad_nonscalar_output_hint(self):
    # https://github.com/jax-ml/jax/issues/2303
    with self.assertRaises(TypeError) as cm:
      grad(lambda x: jnp.array([x ** 2]))(1.0)
    self.assertIn("Output had shape: (1,).", str(cm.exception))
    self.assertIn("output.reshape(()) or output[0]", str(cm.exception))
    self.assertIn("output.sum()", str(cm.exception))
    self.assertIn("jax.jacobian", str(cm.exception))

    # Scalar-extraction advice is only given for size-1 outputs.
    with self.assertRaises(TypeError) as cm:
      api.value_and_grad(lambda x: x)(np.zeros(3))
    self.assertIn("Output had shape: (3,).", str(cm.exception))
    self.assertIn("output.sum()", str(cm.exception))
    self.assertIn("jax.jacobian", str(cm.exception))
    self.assertNotIn("reshape", str(cm.exception))

    # output[0] advice is only given for 1-D outputs; it would not extract a
    # scalar from e.g. a (1, 1) output.
    with self.assertRaises(TypeError) as cm:
      grad(lambda x: jnp.array([[x ** 2]]))(1.0)
    self.assertIn("Output had shape: (1, 1).", str(cm.exception))
    self.assertIn("output.reshape(())", str(cm.exception))
    self.assertNotIn("output[0]", str(cm.exception))

  def test_unwrapped_numpy(self):
    def f(x):
      return np.exp(x)

    with self.assertRaisesRegex(Exception, "The numpy.ndarray conversion .*"):
      grad(f)(np.zeros(3))

  def test_binop_mismatch(self):
    def f(x, y):
      return x + y

    jtu.check_raises(
        lambda: f(jnp.zeros(3), jnp.zeros(4)),
        TypeError,
        "add got incompatible shapes for broadcasting: (3,), (4,).")

    jtu.check_raises(
        lambda: grad(f)(np.zeros(3), np.zeros(4)),
        TypeError,
        "add got incompatible shapes for broadcasting: (3,), (4,).")

  def test_dot_mismatch(self):
    def f(x, y):
      return jnp.dot(x, y)

    self.assertRaisesRegex(
        TypeError, ("dot_general requires contracting dimensions to have "
                    "the same shape, got \\(3L?,\\) and \\(4L?,\\)."),
      lambda: grad(f)(np.zeros(3), np.zeros(4)))

  def test_abstract_error_message(self):
    for castfun in [float, complex, int]:
      def f(x):
        return castfun(x)

      self.assertRaisesRegex(
          TypeError,
          f"[Tt]ry using `x.astype\\({castfun.__name__}\\)`",
          lambda: jit(f)(1.0))

  def test_switch_value_jit(self):
    def f(x):
      y = x > 0
      if y:
        return x
      else:
        return -x

    assert grad(f)(1.0) == 1.0
    assert grad(f)(-1.0) == -1.0
    with self.assertRaisesRegex(core.ConcretizationTypeError,
                                "Attempted boolean conversion"):
      jit(f)(1)

  def test_list_index_err(self):
    L = [1, 2, 3]
    def f(n):
      return L[n]

    assert jit(f, static_argnums=(0,))(0) == L[0]
    self.assertRaisesRegex(
        TypeError,
        r"The __index__\(\) method was called on traced array.*",
        lambda: jit(f)(0))

  def test_range_err(self):
    def f(x, n):
      for i in range(n):
        x = x + i
      return x

    assert jit(f, static_argnums=(1,))(0, 5) == 10
    self.assertRaisesRegex(
        TypeError,
        r"The __index__\(\) method was called on traced array.*",
        lambda: jit(f)(0, 5))

  def test_cast_int(self):
    f = lambda x: int(x)
    self.assertRaisesRegex(
        TypeError,
        "('(?:JaxprTracer|DynamicJaxprTracer)' object cannot be interpreted as an integer"
        "|Abstract tracer value encountered where concrete value is expected.*)", lambda: jit(f)(0))

  def test_casts(self):
    for castfun in [hex, oct]:
      f = lambda x: castfun(x)
      self.assertRaisesRegex(
          TypeError,
          r"The __index__\(\) method was called on traced array.*", lambda: jit(f)(0))

  def test_unimplemented_interpreter_rules(self):
    foo_p = core.Primitive('foo')
    def foo(x):
      return foo_p.bind(x)

    jtu.check_raises(lambda: foo(1.0), NotImplementedError,
                     "Evaluation rule for 'foo' not implemented")

    jtu.check_raises(lambda: jit(foo)(1.0), NotImplementedError,
                     "Abstract evaluation for 'foo' not implemented")

    jtu.check_raises(lambda: grad(foo)(1.0), NotImplementedError,
                     "Differentiation rule for 'foo' not implemented")

    foo_p.def_abstract_eval(lambda x: x)

    jtu.check_raises_regexp(lambda: jit(foo)(1.0), NotImplementedError,
                     ".* rule for primitive 'foo' not found.*")

    foo_p.def_impl(lambda x: x)
    ad.defjvp(foo_p, lambda g, x: foo(g))

    jtu.check_raises(lambda: grad(foo)(1.0), NotImplementedError,
                     "Transpose rule (for reverse-mode differentiation) for 'foo' not implemented")

  def test_wrong_output_abstract_eval(self):
    foo_p = core.Primitive('foo')
    def foo(x):
      return foo_p.bind(x)
    foo_p.def_abstract_eval(lambda x: [x]) # Shouldn't return a list.

    foo_p.def_impl(lambda x: x)
    jitted = jit(lambda x: foo(x))
    jtu.check_raises(lambda: jitted(1.0), ValueError,
                     "foo.abstract_eval() method should return a tuple or")

    foo2_p = core.Primitive('foo2')
    foo2_p.multiple_results = True
    def foo2(x):
      return foo2_p.bind(x),

    foo2_p.def_abstract_eval(lambda x: x) # Should return a list.
    foo2_p.def_impl(lambda x: [x])
    jitted = jit(lambda x: foo2(x))
    jtu.check_raises(lambda: jitted(1.0), ValueError,
                     "foo2.abstract_eval() method should return a tuple or")

  def test_is_subclass(self):
    self.assertFalse(issubclass(np.ndarray, jax.Array))

  def test_is_instance(self):
    def f(x):
      self.assertIsInstance(x, jax.Array)
      self.assertNotIsInstance(x, np.ndarray)
      return x + 2
    jit(f)(3)
    jax.vmap(f)(np.arange(3))

  def test_device_put_and_get(self):
    x = np.arange(12.).reshape((3, 4)).astype("float32")
    dx = api.device_put(x)
    _check_instance(self, dx)
    self.assertIsInstance(dx, jax.Array)
    self.assertNotIsInstance(dx, np.ndarray)
    x2 = api.device_get(dx)
    self.assertNotIsInstance(x2, jax.Array)
    self.assertIsInstance(x2, np.ndarray)
    self.assertArraysEqual(x2, x)

    y = [x, (2 * x, 3 * x)]
    dy = api.device_put(y)
    y2 = api.device_get(dy)
    self.assertIsInstance(y2, list)
    self.assertIsInstance(y2[0], np.ndarray)
    self.assertArraysEqual(y2[0], x)
    self.assertIsInstance(y2[1], tuple)
    self.assertIsInstance(y2[1][0], np.ndarray)
    self.assertArraysEqual(y2[1][0], 2 * x)
    self.assertIsInstance(y2[1][1], np.ndarray)
    self.assertArraysEqual(y2[1][1], 3 * x)

  def test_device_put_sharding(self):
    mesh = jax.sharding.Mesh(jax.devices(), ('x',))
    s = jax.NamedSharding(mesh, P('x'))
    x = jnp.arange(len(jax.devices()))

    y = jax.device_put(x, s)
    self.assertEqual(y.sharding, s)
    self.assertArraysAllClose(y, x)

    # this might hit a special fast path
    z = jax.device_put(y, s)
    self.assertEqual(z.sharding, s)
    self.assertArraysAllClose(z, x)
    self.assertIs(z, y)  # no copy

    w = jax.device_put(z)
    self.assertIs(w, z)

    u = jax.device_put(y, jax.devices()[0])
    self.assertArraysAllClose(u, y)
    self.assertEqual(u.devices(), {jax.devices()[0]})

  def test_device_put_sharding_tree(self):
    if jax.device_count() < 2:
      raise unittest.SkipTest("Test requires >= 2 devices")

    mesh = jax.sharding.Mesh(np.array(jax.devices()[:2]).reshape((2, 1)),
                             ("x", "y"))
    s1 = jax.NamedSharding(mesh, P("x"))
    s2 = jax.NamedSharding(mesh, P("y"))
    s3 = jax.NamedSharding(mesh, P("x", "y"))

    x = jnp.arange(2)
    y = jnp.arange(2) + 10
    z = (jnp.arange(2) + 100).reshape((2, 1))

    out = jax.device_put((x, (y, z)), device=(s1, (s2, s3)))
    self.assertEqual(out[0].sharding, s1)
    self.assertEqual(out[1][0].sharding, s2)
    self.assertEqual(out[1][1].sharding, s3)

    self.assertArraysAllClose(out[0], x)
    self.assertArraysAllClose(out[1][0], y)
    self.assertArraysAllClose(out[1][1], z)

  def test_device_put_sharding_tree_prefix(self):
    if jax.device_count() < 2:
      raise unittest.SkipTest("Test requires >= 2 devices")

    mesh = jax.sharding.Mesh(np.array(jax.devices()[:2]).reshape((2, 1)), ("x", "y"))
    s1 = jax.sharding.NamedSharding(mesh, P("x"))
    s2 = jax.sharding.NamedSharding(mesh, P("y"))

    x = jnp.arange(2)
    y = jnp.arange(2) + 10
    z = jnp.arange(2) + 100

    out = jax.device_put((x, (y, z)), device=(s1, s2))
    self.assertEqual(out[0].sharding, s1)
    self.assertEqual(out[1][0].sharding, s2)
    self.assertEqual(out[1][1].sharding, s2)

    self.assertArraysAllClose(out[0], x)
    self.assertArraysAllClose(out[1][0], y)
    self.assertArraysAllClose(out[1][1], z)

  def test_device_put_sharding_mismatched_tree_same_leaf_count(self):
    if jax.device_count() < 2:
      raise unittest.SkipTest("Test requires >= 2 devices")

    mesh = jax.sharding.Mesh(np.array(jax.devices()[:2]).reshape((2, 1)), ("x", "y"))
    s1 = jax.sharding.NamedSharding(mesh, P("x"))
    s2 = jax.sharding.NamedSharding(mesh, P("y"))

    x = jnp.arange(2)
    y = jnp.arange(2) + 10
    z = jnp.arange(2) + 100

    with self.assertRaisesRegex(
        ValueError,
        r"(?s)device_put device specification must be a tree prefix of the "
        r"corresponding value;.*Mismatch details"
    ):
      jax.device_put((x, (y, z)), device=((s1, s2), s2))

  def test_device_put_sharding_mismatched_tree_different_leaf_count(self):
    if jax.device_count() < 2:
      raise unittest.SkipTest("Test requires >= 2 devices")

    mesh = jax.sharding.Mesh(np.array(jax.devices()[:2]).reshape((2, 1)), ("x", "y"))
    s1 = jax.sharding.NamedSharding(mesh, P("x"))
    s2 = jax.sharding.NamedSharding(mesh, P("y"))

    x = jnp.arange(2)
    y = jnp.arange(2) + 10
    z = jnp.arange(2) + 100

    with self.assertRaisesRegex(
        ValueError,
        r"(?s)device_put device specification must be a tree prefix of the "
        r"corresponding value;.*Mismatch details"
    ):
      jax.device_put((x, y, z), device=(s1, s2))

  def test_device_put_mismatched_tree_shows_mismatch_detail(self):
    x = {"a": jnp.arange(2), "b": jnp.arange(3)}
    with self.assertRaisesRegex(
        ValueError,
        r"(?s)device_put device specification must be a tree prefix.*"
        r"Mismatch details.*different types",
    ):
      jax.device_put(x, device={"a": None, "b": (None, None)})

  def test_device_put_mismatched_tree_shows_all_mismatches(self):
    x = {"a": jnp.arange(2), "b": jnp.arange(3)}
    with self.assertRaisesRegex(
        ValueError, r"(?s)Mismatch details \(2 found\)"
    ):
      jax.device_put(x, device={"a": [None, None], "b": (None, None)})

  def test_internal_device_put_with_device(self):
    # Hitting the cache for a single-device jitted execution while using a numpy
    # array calls internal `DevicePutWithDevice`.
    f = jax.jit(lambda x: x + 1)
    f(np.arange(8))

    with jtu.count_internal_device_puts() as counts:
      f(np.arange(8))
    self.assertEqual(counts(), {"device_put_with_device": 1})

  def test_internal_device_put_assembled(self):
    if jax.device_count() < 2:
      raise unittest.SkipTest("Test requires >= 2 devices")

    # Creating an array from per-device JAX arrays calls internal
    # `DevicePutWithSharding`, performing per-shard array adoption followed by
    # assembly.
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:2]), "x")
    sharding = jax.NamedSharding(mesh, P("x"))

    arr = np.arange(8)
    per_device_arrs = {
        # Use uncommitted arrays that are not aligned with the destination
        # sharding so that we trigger `BatchedDevicePut`.
        sharding_impls.hashed_index(index): jnp.array(arr[index])
        for _, index in sharding.devices_indices_map(arr.shape).items()
    }
    data_callback = lambda index: per_device_arrs[
        sharding_impls.hashed_index(index)
    ]
    with jtu.count_internal_device_puts() as counts:
      jax.make_array_from_callback(arr.shape, sharding, data_callback)
    self.assertEqual(
        counts(), {"device_put_with_sharding": 1, "device_put_assembled": 1}
    )

  def test_device_put_custom_type_not_accepting_none_leaves(self):

    class CustomNode(list):
      pass

    def unflatten(unused_aux_data, children):
      self.assertIsNotNone(children[0])
      return CustomNode(children)

    tree_util.register_pytree_node(CustomNode, lambda x: (x, None), unflatten)
    jax.device_put(CustomNode([0.1]))

  def test_device_put_literals(self):
    self.assertEqual(
        np.dtype(np.int32),
        jax.device_put(literals.TypedInt(1, np.dtype(np.int32))).dtype)
    self.assertEqual(
        np.dtype(np.int64),
        jax.device_put(literals.TypedInt(1, np.dtype(np.int64))).dtype)
    self.assertEqual(
        np.dtype(np.float32),
        jax.device_put(literals.TypedFloat(1, np.dtype(np.float32))).dtype)
    self.assertEqual(
        np.dtype(np.float64),
        jax.device_put(literals.TypedFloat(1, np.dtype(np.float64))).dtype)
    self.assertEqual(
        np.dtype(np.complex64),
        jax.device_put(literals.TypedComplex(1, np.dtype(np.complex64))).dtype)
    if jtu.device_under_test() != "tpu":
      # The TPU compiler does not support complex128.
      self.assertEqual(
          np.dtype(np.complex128),
          jax.device_put(literals.TypedComplex(1, np.dtype(np.complex128))).dtype)
    self.assertEqual(
        np.dtype(np.int32),
        jax.device_put(literals.TypedNdArray(
          np.array([1], dtype=np.int32))).dtype)
    self.assertEqual(
        np.dtype(np.int64),
        jax.device_put(literals.TypedNdArray(
          np.array([1], dtype=np.int64))).dtype)

  def test_vmap_inconsistent_sizes_constructs_proper_error_message(self):
    def f(x1, x2, g):
      return g(x1, x2)

    with self.assertRaisesRegex(
        ValueError,
        "vmap got inconsistent sizes for array axes to be mapped:"
    ):
      jax.vmap(f, (0, 0, None))(jnp.ones(2), jnp.ones(3), jnp.add)

  def test_vmap_inconsistent_sizes_constructs_proper_error_message_kwargs(self):
    # regression test for https://github.com/jax-ml/jax/issues/24406
    def f(x1, x2, a3):
      return x1 + x2 + a3

    with self.assertRaisesRegex(
      ValueError,
      "vmap got inconsistent sizes for array axes to be mapped:\n"
      r"  \* most axes \(2 of them\) had size 2, e.g. axis 0 of argument x1 of type float32\[2\];\n"
      r"  \* one axis had size 1: axis 0 of kwargs\['a3'\] of type float32\[1\]",
    ):
      jax.vmap(f)(
        jnp.ones(2, dtype=jnp.float32),
        a3=jnp.ones(1, dtype=jnp.float32),
        x2=jnp.ones(2, dtype=jnp.float32)
      )

  def test_vmap_inconsistent_sizes_constructs_proper_error_message_starargs(self):
    # regression test for https://github.com/jax-ml/jax/issues/26908
    def f(x, *args):
      return x - sum(args)

    with self.assertRaisesRegex(
      ValueError,
      "vmap got inconsistent sizes for array axes to be mapped:"
    ):
      jax.vmap(f)(jnp.ones(4), jnp.ones(2), jnp.ones(2))

  def test_device_get_scalar(self):
    x = np.arange(12.).reshape((3, 4)).astype("float32")
    x = api.device_put(x)
    _check_instance(self, x)
    for s in x.addressable_shards:
      self.assertArraysEqual(s.data, x)
      self.assertEqual(s.replica_id, 0)
      self.assertEqual(s.index, (slice(None), slice(None)))
    y = [x, 2]
    y2 = api.device_get(y)
    self.assertIsInstance(y2, list)
    self.assertIsInstance(y2[0], np.ndarray)
    self.assertArraysEqual(y2[0], x)
    self.assertIsInstance(y2[1], int)
    self.assertEqual(y2[1], 2)

  @parameterized.parameters([(3,)], [(2, 0)])
  def test_device_put_across_devices(self, shape):
    if len(jax.local_devices()) < 2:
      raise unittest.SkipTest("this test requires multiple devices")
    d1, d2 = jax.local_devices()[:2]
    data = self.rng().randn(*shape).astype(np.float32)
    x = api.device_put(data, device=d1)
    self.assertEqual(x.devices(), {d1})

    y = api.device_put(x, device=d2)
    self.assertEqual(y.devices(), {d2})

    np.testing.assert_array_equal(data, np.array(y))
    # Make sure these don't crash
    api.device_put(x)
    api.device_put(y)

  @jtu.skip_on_devices("cpu")
  def test_device_put_across_platforms(self):
    default_device = jax.devices()[0]
    cpu_device = jax.devices("cpu")[0]

    np_arr = np.array([1,2,3])
    scalar = 1
    device_arr = jnp.array([1,2,3])
    assert device_arr.devices() == {default_device}

    for val in [np_arr, device_arr, scalar]:
      x = api.device_put(val, device=cpu_device)
      self.assertEqual(x.devices(), {cpu_device})

  def test_device_put_on_single_device_donated_buffer_fails(self):
    @jax.jit(donate_argnums=0)
    def f(inp1):
      return inp1 * 2

    x = jnp.zeros((10,), jnp.float32)
    f(x)

    with self.assertRaises(RuntimeError):
      result = jax.device_put(x, jax.devices()[0])
      result.block_until_ready()

    with self.assertRaises(RuntimeError):
      result = jax.device_put(x, jax.devices()[-1])
      result.block_until_ready()

  def test_device_put_on_multi_device_donated_buffer_fails(self):
    @jax.jit(donate_argnums=0)
    def f(inp1):
      return inp1 * 2

    mesh1 = jax.sharding.Mesh(jax.devices(), ("x",))
    s1 = jax.NamedSharding(mesh1, P("x"))

    mesh2 = jax.sharding.Mesh(tuple(reversed(jax.devices())), ("x",))
    s2 = jax.NamedSharding(mesh2, P("x"))

    x = jax.device_put(np.arange(len(jax.devices()), dtype=jnp.float32), s1)
    f(x)

    with self.assertRaises(RuntimeError):
      result = jax.device_put(x, s1)
      result.block_until_ready()

    with self.assertRaises(RuntimeError):
      result = jax.device_put(x, s2)
      result.block_until_ready()

  @jax.default_matmul_precision("float32")
  def test_jacobian(self):
    R = self.rng().randn
    A = R(4, 3)
    x = R(3)

    f = lambda x: jnp.dot(A, x)
    self.assertAllClose(jacfwd(f)(x), A)
    self.assertAllClose(jacrev(f)(x), A)

    f = lambda x: jnp.tanh(jnp.dot(A, x))
    self.assertAllClose(jacfwd(f)(x), jacrev(f)(x))

  @jax.default_matmul_precision("float32")
  def test_hessian(self):
    R = self.rng().randn
    A = R(4, 4)
    x = R(4)

    f = lambda x: jnp.dot(x, jnp.dot(A, x))
    self.assertAllClose(hessian(f)(x), A + A.T)

  @jax.default_matmul_precision("float32")
  def test_hessian_holomorphic(self):
    R = self.rng().randn
    A = R(4, 4)
    x = R(4).astype('complex64') * (1 + 2j)

    f = lambda x: jnp.dot(x, jnp.dot(A.astype(x.dtype), x))
    self.assertAllClose(
        hessian(f, holomorphic=True)(x), (A + A.T).astype(x.dtype))

  @jax.default_matmul_precision("float32")
  def test_hessian_aux(self):
    R = self.rng().randn
    A = R(4, 4)
    x = R(4)

    f = lambda x: (jnp.dot(x, jnp.dot(A, x)), x)
    h, aux = hessian(f, has_aux=True)(x)
    self.assertAllClose(h, A + A.T)
    self.assertAllClose(aux, x)

  def test_std_basis(self):
    basis = api._std_basis(jnp.zeros(3))
    assert getattr(basis, "shape", None) == (3, 3)
    self.assertAllClose(basis, np.eye(3))

    basis = api._std_basis(jnp.zeros((3, 3)))
    assert getattr(basis, "shape", None) == (9, 3, 3)
    self.assertAllClose(basis, np.eye(9).reshape(9, 3, 3))

    basis = api._std_basis([0., (jnp.zeros(3), jnp.zeros((3, 4)))])
    assert isinstance(basis, list) and len(basis) == 2
    assert getattr(basis[0], "shape", None) == (16,)
    assert isinstance(basis[1], tuple) and len(basis[1]) == 2
    assert getattr(basis[1][0], "shape", None) == (16, 3)
    assert getattr(basis[1][1], "shape", None) == (16, 3, 4)

  @jtu.skip_on_devices("tpu")
  def test_jacobian_on_pytrees(self):
    for jacfun in [jacfwd, jacrev]:
      ans = jacfun(lambda x, y: (x, y))(0., 1.)
      expected = (1., 0.)
      self.assertAllClose(ans, expected, check_dtypes=False)

      ans = jacfun(lambda x, y: (x, y), 1)(0., 1.)
      expected = (0., 1.)
      self.assertAllClose(ans, expected, check_dtypes=False)

      ans = jacfun(lambda x, y: (x, y), (0, 1))(0., 1.)
      expected = ((1., 0.),
                  (0., 1.),)
      self.assertAllClose(ans, expected, check_dtypes=False)

      ans = jacfun(lambda x: x[:2])((1., 2., 3.))
      expected = ((1., 0., 0.),
                  (0., 1., 0.))
      self.assertAllClose(ans, expected, check_dtypes=False)

      R = self.rng().randn
      x = jnp.array(R(2))
      y = jnp.array(R(3))
      ans = jacfun(lambda x, y: {'x': x, 'xy': jnp.outer(x, y)})(x, y)
      expected = {'x': np.eye(2),
                  'xy': np.kron(np.eye(2), y[:, None]).reshape(2, 3, 2)}
      self.assertAllClose(ans, expected, check_dtypes=False)

  @jtu.skip_on_devices("tpu")
  def test_hessian_on_pytrees(self):
    ans = hessian(lambda x: jnp.array(x)**2)((1., 2.))
    expected = ((np.array([2., 0.]), np.array([0., 0.])),
                (np.array([0., 0.]), np.array([0., 2.])))
    self.assertAllClose(ans, expected, check_dtypes=False)

  @jtu.skip_on_devices("tpu")
  def test_issue1372(self):
    def quad(x):
      return jnp.dot(x, x)

    def f(x, u):
      return quad(x) + quad(u)

    x, u = jnp.ones(5), jnp.ones(2)

    rev = jacrev
    fwd = jacfwd

    # Diagonal entries
    self.assertEqual(rev(rev(f, 0), 0)(x, u).shape, (5, 5))
    self.assertEqual(rev(fwd(f, 0), 0)(x, u).shape, (5, 5))
    self.assertEqual(fwd(rev(f, 0), 0)(x, u).shape, (5, 5))
    self.assertEqual(fwd(fwd(f, 0), 0)(x, u).shape, (5, 5))
    self.assertEqual(rev(rev(f, 1), 1)(x, u).shape, (2, 2))
    self.assertEqual(rev(fwd(f, 1), 1)(x, u).shape, (2, 2))
    self.assertEqual(fwd(rev(f, 1), 1)(x, u).shape, (2, 2))
    self.assertEqual(fwd(fwd(f, 1), 1)(x, u).shape, (2, 2))

    # Off-diagonal entries by reverse-mode on the outside
    self.assertEqual(rev(rev(f, 1), 0)(x, u).shape, (2, 5))
    self.assertEqual(rev(fwd(f, 1), 0)(x, u).shape, (2, 5))
    self.assertEqual(rev(rev(f, 0), 1)(x, u).shape, (5, 2))
    self.assertEqual(rev(fwd(f, 0), 1)(x, u).shape, (5, 2))

    # Off-diagonal entries by forward-mode on the outside
    self.assertEqual(fwd(rev(f, 1), 0)(x, u).shape, (2, 5))
    self.assertEqual(fwd(fwd(f, 1), 0)(x, u).shape, (2, 5))
    self.assertEqual(fwd(rev(f, 0), 1)(x, u).shape, (5, 2))
    self.assertEqual(fwd(fwd(f, 0), 1)(x, u).shape, (5, 2))

  def test_large_device_constant(self):
    ans = jit(lambda x: 2 * x)(jnp.ones(int(2e6)))  # doesn't crash
    self.assertAllClose(ans, np.ones(int(2e6)) * 2., check_dtypes=False)

  def test_grad_and_aux_basic(self):
    g, aux = grad(lambda x: (x**3, [x**2]), has_aux=True)(3.)
    self.assertAllClose(g, grad(lambda x: x**3)(3.))
    self.assertAllClose(aux, [9.], check_dtypes=False)

  def test_grad_and_aux_error(self):
    with self.assertRaisesRegex(TypeError, "two-element tuple"):
      grad(lambda x: (1, 2, 3), has_aux=True)(1.)

    with self.assertRaisesRegex(TypeError, "two-element tuple"):
      grad(lambda x: x, has_aux=True)(1.)

    with self.assertRaisesRegex(TypeError, "two-element tuple"):
      grad(lambda x: (x,), has_aux=True)(1.)

  def test_grad_and_aux_nested(self):
    def f(x):
      g, aux = grad(lambda x: (x**3, [x**3]), has_aux=True)(x)
      return aux[0]

    f2 = lambda x: x**3

    self.assertEqual(grad(f)(4.), grad(f2)(4.))
    self.assertEqual(jit(grad(f))(4.), grad(f2)(4.))
    self.assertEqual(jit(grad(jit(f)))(4.), grad(f2)(4.))

    def f(x):
      g, aux = grad(lambda x: (x**3, [x**3]), has_aux=True)(x)
      return aux[0] * jnp.sin(x)

    f2 = lambda x: x**3 * jnp.sin(x)

    self.assertEqual(grad(f)(4.), grad(f2)(4.))
    self.assertEqual(jit(grad(f))(4.), grad(f2)(4.))
    self.assertEqual(jit(grad(jit(f)))(4.), grad(f2)(4.))

  def test_grad_and_aux_constant(self):
    g, aux = grad(lambda x: (x**3, [4.]), has_aux=True)(4.)
    self.assertEqual(g, grad(lambda x: x**3)(4.))
    self.assertEqual(aux, [4.])

    g, aux = grad(lambda x: (x**3, [x**2, 4.]), has_aux=True)(4.)
    self.assertEqual(g, grad(lambda x: x**3)(4.))
    self.assertEqual(aux, [4.**2, 4.])

  def test_grad_and_aux_no_tracers(self):
    # see https://github.com/jax-ml/jax/issues/1950
    def f(x):
      aux = dict(identity=x, p1=x+1)
      return x ** 2, aux

    _, aux = jax.grad(f, has_aux=True)(3.)
    self.assertIsInstance(aux, dict)
    for val in aux.values():
      self.assertNotIsInstance(val, core.Tracer)

  def test_jacfwd_and_aux_basic(self):
    jac, aux = jacfwd(lambda x: (x**3, [x**2]), has_aux=True)(3.)
    self.assertAllClose(jac, jacfwd(lambda x: x**3)(3.))
    self.assertAllClose(aux, [9.], check_dtypes=False)

  @parameterized.parameters(4, 0)
  def test_jacfwd_and_hessian_with_new_ref(self, size):
    # https://github.com/jax-ml/jax/issues/42821
    def f(x):
      r = jax.new_ref(x)
      r[...] = r[...] ** 3
      s = r[...].sum()
      return jax.freeze(r), s
    x = jnp.arange(float(size))
    jac, aux = jit(jacfwd(f, has_aux=True))(x)
    self.assertAllClose(jac, jnp.diag(3 * x ** 2))
    self.assertAllClose(aux, (x ** 3).sum())
    self.assertAllClose(hessian(lambda x: f(x)[1])(x), jnp.diag(6 * x))

  def test_jacrev_and_aux_basic(self):
    jac, aux = jacrev(lambda x: (x**3, [x**2]), has_aux=True)(3.)
    self.assertAllClose(jac, jacrev(lambda x: x**3)(3.))
    self.assertAllClose(aux, [9.], check_dtypes=False)

  def test_jacfwd_and_aux_nested(self):
    def f(x):
      jac, aux = jacfwd(lambda x: (x**3, [x**3]), has_aux=True)(x)
      return aux[0]

    f2 = lambda x: x**3

    self.assertEqual(jacfwd(f)(4.), jacfwd(f2)(4.))
    self.assertEqual(jit(jacfwd(f))(4.), jacfwd(f2)(4.))
    self.assertEqual(jit(jacfwd(jit(f)))(4.), jacfwd(f2)(4.))

    def f(x):
      jac, aux = jacfwd(lambda x: (x**3, [x**3]), has_aux=True)(x)
      return aux[0] * jnp.sin(x)

    f2 = lambda x: x**3 * jnp.sin(x)

    self.assertEqual(jacfwd(f)(4.), jacfwd(f2)(4.))
    self.assertEqual(jit(jacfwd(f))(4.), jacfwd(f2)(4.))
    self.assertEqual(jit(jacfwd(jit(f)))(4.), jacfwd(f2)(4.))

  def test_jacrev_and_aux_nested(self):
    def f(x):
      jac, aux = jacrev(lambda x: (x**3, [x**3]), has_aux=True)(x)
      return aux[0]

    f2 = lambda x: x**3

    self.assertEqual(jacrev(f)(4.), jacrev(f2)(4.))
    self.assertEqual(jit(jacrev(f))(4.), jacrev(f2)(4.))
    self.assertEqual(jit(jacrev(jit(f)))(4.), jacrev(f2)(4.))

    def f(x):
      jac, aux = jacrev(lambda x: (x**3, [x**3]), has_aux=True)(x)
      return aux[0] * jnp.sin(x)

    f2 = lambda x: x**3 * jnp.sin(x)

    self.assertEqual(jacrev(f)(4.), jacrev(f2)(4.))
    self.assertEqual(jit(jacrev(f))(4.), jacrev(f2)(4.))
    self.assertEqual(jit(jacrev(jit(f)))(4.), jacrev(f2)(4.))

  def test_jvp_and_aux_basic(self):
    fun = lambda x: (x**3, [x**2])
    primals, tangents, aux = api.jvp(fun, (3.,), (4.,), has_aux=True)
    expected_primals, expected_tangents = api.jvp(lambda x: x**3, (3.,), (4.,))
    self.assertAllClose(primals, expected_primals, check_dtypes=True)
    self.assertAllClose(tangents, expected_tangents, check_dtypes=True)
    self.assertEqual(aux, [3.**2])

  def test_jvp_mismatched_arguments(self):
    self.assertRaisesRegex(
      TypeError,
      ("primal and tangent arguments to jax.jvp must have the same tree "
       "structure"),
      lambda: api.jvp(lambda x, y: x * y, (np.float32(2),), ()))
    # If primals and tangents must both be tuples or both lists
    self.assertRaisesRegex(
      TypeError,
      ("primal and tangent arguments to jax.jvp must have the same tree "
       "structure"),
      lambda: api.jvp(lambda x, y: x * y, (np.float32(2),), [np.float32(2)]))
    self.assertRaisesRegex(
      TypeError,
      "primal and tangent arguments to jax.jvp do not match.",
      lambda: api.jvp(lambda x: -x, (np.float16(2),), (np.float32(4),)))
    # If primals and tangents are not of the same shape then raise error
    fun = lambda x: x+1
    with self.assertRaisesRegex(
      ValueError, "jvp called with different primal and tangent shapes"):
      api.jvp(fun, (jnp.array([1.,2.,3.]),), (jnp.array([1.,2.,3.,4.]),))
    with self.assertRaisesRegex(
      ValueError, "jvp called with different primal and tangent shapes"):
      api.jvp(fun, (jnp.float32(10.),), (jnp.array([1.,2.,3.], dtype=jnp.float32),))
    with self.assertRaisesRegex(
      ValueError, "jvp called with different primal and tangent shapes"):
      api.jvp(fun, (jnp.array([1.,2.,3.], dtype=jnp.float32),), (jnp.float32(20.),))
    with self.assertRaisesRegex(
      ValueError, "jvp called with different primal and tangent shapes"):
      api.jvp(fun, (jnp.array([1.,2.,3.]),), (20.,))

  def test_jvp_non_tuple_arguments(self):
    def f(x, y): return x + y
    self.assertRaisesRegex(
        TypeError,
        "primal and tangent arguments to jax.jvp must be tuples or lists; found float and tuple.",
        lambda: api.jvp(f, 0., (1.,)))
    self.assertRaisesRegex(
        TypeError,
        "primal and tangent arguments to jax.jvp must be tuples or lists; found tuple and ndarray.",
        lambda: api.jvp(f, (0.,), np.array([1., 2.])))

  def test_vjp_mismatched_arguments(self):
    _, pullback = api.vjp(lambda x, y: x * y, np.float32(3), np.float32(4))
    self.assertRaisesRegex(
      ValueError, "unexpected tree structure",
      lambda: pullback((np.float32(7), np.float32(100))))
    self.assertRaisesRegex(
      ValueError, "unexpected JAX type",
      lambda: pullback(np.float16(42)))

  def test_vjp_bad_cotangent_shape(self):
    x = np.ones((2, 5), dtype=np.float32)
    y = np.ones((5, 3), dtype=np.float32)
    def f_jax(x, y):
      return jnp.matmul(x, y)
    res, pullback = jax.vjp(f_jax, x, y)
    with self.assertRaisesRegex(ValueError, "unexpected JAX type"):
      pullback(np.ones((2, 4), dtype=np.float32))

  def test_vjp_too_many_args(self):
    def f(x): return x, x
    _, pullback = api.vjp(f, 1.)
    with self.assertRaisesRegex(TypeError, "f was called with 2 arguments"):
      pullback(1., 1.)

  def test_jvp_jit_cached(self):
    """Bug in caching in presence of JVP and JIT."""

    def func(x):
      def inner(y):
        return y * x

      # Must have two calls to the inner jit (the second one hits the cache)
      res1 = api.jit(inner)(4.)
      res2 = api.jit(inner)(5.)
      return res1 + res2

    self.assertAllClose((45., 9.), api.jvp(func, (5.,), (1.,)))

  def test_linear_transpose_abstract(self):
    x = types.SimpleNamespace(shape=(3,), dtype=np.dtype(np.float32))
    y = jnp.arange(3, dtype=np.float32)
    transpose_fun = api.linear_transpose(lambda x: 2 * x, x)
    z, = transpose_fun(y)
    self.assertArraysEqual(2 * y, z, check_dtypes=True)

  def test_linear_transpose_integer(self):
    f = lambda x: 2 * x
    transpose = api.linear_transpose(f, 1)
    actual, = transpose(3)
    expected = 6
    self.assertEqual(actual, expected)

  def test_linear_transpose_dce(self):
    # https://github.com/jax-ml/jax/issues/15660
    f = jit(lambda x: (2 * x, x > 0))
    g = lambda x: f(x)[0]
    api.linear_transpose(g, 1.)(1.)

  def test_linear_transpose_error(self):
    with self.assertRaisesRegex(
        TypeError, "linear_transpose only supports"):
      api.linear_transpose(lambda x: 2. * x, 1)
    transpose_fun = api.linear_transpose(lambda x: [x, x], 1.0)
    with self.assertRaisesRegex(TypeError, "cotangent tree does not match"):
      transpose_fun(1.0)

    transpose_fun = api.linear_transpose(lambda x: jnp.stack([x, x]), 1.0)
    with self.assertRaisesRegex(TypeError, "cotangent type does not match"):
      transpose_fun(1.0)

    transpose_fun = api.linear_transpose(lambda x: 1j * x, 1.0)
    with self.assertRaisesRegex(TypeError, "cotangent type does not match"):
      transpose_fun(1.0)

    transpose_fun = api.linear_transpose(lambda x: x, 1.0)
    with self.assertRaisesRegex(TypeError, "cotangent type does not match"):
      transpose_fun(1j)

  def test_linear_transpose_complex(self):
    f = lambda x: (1 + 2j) * x
    transpose = api.linear_transpose(f, 1j)
    actual, = transpose(3 + 4j)
    expected = -5 + 10j
    self.assertEqual(actual, expected)

  def test_linear_transpose_zeros(self):
    f = lambda x: x[0]
    transpose = api.linear_transpose(f, [1., 2.])
    actual, = transpose(3.)
    expected = [3., 0.]
    self.assertEqual(actual, expected)

  def test_linear_transpose_symbolic_zeros(self):
    f32 = core.ShapedArray((), np.dtype('float32'))
    zero = ad_internal.Zero(f32)
    f = lambda x, y, z: (2. * x, 3. * x, zero)
    one = np.float32(1.)

    transpose = api._linear_transpose(f, f32, f32, zero, instantiate=False)
    x_bar, y_bar, z_bar = transpose((one, zero, one))
    self.assertAllClose(x_bar, 2 * one)
    self.assertIsInstance(y_bar, ad_internal.Zero)
    self.assertIsInstance(z_bar, ad_internal.Zero)
    x_bar, y_bar, z_bar = transpose((zero, zero, zero))
    self.assertIsInstance(x_bar, ad_internal.Zero)
    self.assertIsInstance(y_bar, ad_internal.Zero)
    self.assertIsInstance(z_bar, ad_internal.Zero)

    x_bar, y_bar, z_bar = api.linear_transpose(f, f32, f32, zero)(
        (one, zero, one))
    self.assertAllClose(x_bar, 2 * one)
    self.assertAllClose(y_bar, 0 * one)
    self.assertIsInstance(z_bar, ad_internal.Zero)

  def test_linear_transpose_custom_pytree_output(self):
    @jax.tree_util.register_pytree_node_class
    class CheckingNode:
      def __init__(self, x):
        self.x = jnp.asarray(x)

      def tree_flatten(self):
        return (self.x,), None

      @classmethod
      def tree_unflatten(cls, _, children):
        return cls(*children)

    transpose = api.linear_transpose(lambda x: CheckingNode(2. * x), 1.)
    x_bar, = transpose(CheckingNode(3.))
    self.assertAllClose(x_bar, 6., check_dtypes=False)

  @parameterized.product(jit=[False, True], dtype=[np.float32, np.complex64,
                                                np.int32])
  def test_linear_transpose_float0(self, jit, dtype):
    zero = np.zeros((2,), dtype=float0)
    unused = np.zeros((3,), dtype=float0)
    x = np.arange(2, dtype=dtype)
    f = lambda x, z, unused: {'value': 2 * x, 'zeros': (z, z)}
    if jit:
      f = api.jit(f)
    transpose = api.linear_transpose(f, x, zero, unused)
    if jit:
      transpose = api.jit(transpose)
    # The repeated output must accumulate symbolically: adding float0 arrays
    # is undefined, even though the transpose is well-defined.
    x_ct, z_ct, unused_ct = transpose({'value': x, 'zeros': (zero, zero)})
    self.assertArraysEqual(x_ct, 2 * x)
    self.assertArraysEqual(z_ct, zero)
    self.assertArraysEqual(unused_ct, unused)

  @parameterized.parameters(False, True)
  def test_linear_transpose_float0_only(self, jit):
    zero = np.zeros((2,), dtype=float0)
    transpose = api.linear_transpose(lambda z: (z, z), zero)
    if jit:
      transpose = api.jit(transpose)
    actual, = transpose((zero, zero))
    self.assertArraysEqual(actual, zero)

  @parameterized.product(jit=[False, True], float0_input=[False, True])
  def test_linear_transpose_float0_zero_map(self, jit, float0_input):
    x = np.ones((2,), dtype=float0 if float0_input else np.float32)
    y = np.zeros((3,), dtype=np.float32 if float0_input else float0)
    transpose = api.linear_transpose(lambda x: y, x)
    if jit:
      transpose = api.jit(transpose)
    actual, = transpose(y)
    self.assertArraysEqual(actual, np.zeros_like(x))

  def test_complex_grad_raises_error(self):
    self.assertRaises(TypeError, lambda: grad(lambda x: jnp.sin(x))(1 + 2j))

  def test_holomorphic_grad(self):
    out = grad(lambda x: jnp.sin(x), holomorphic=True)(1 + 2j)
    expected = 2.0327230070196656 - 3.0518977991518j
    self.assertAllClose(out, expected, check_dtypes=False)

  def test_nonholomorphic_grad(self):
    zs = 0.5j * np.arange(5) + np.arange(5)

    def f(z):
      return jnp.sum(jnp.cos(jnp.abs(z)))

    ans = grad(f)(zs)
    expected = np.array([ 0.          + 0.j,
                          -0.80430663 + 0.40215331j,
                          -0.70368982 + 0.35184491j,
                           0.1886467  - 0.09432335j,
                           0.86873727 - 0.43436864j])
    self.assertAllClose(ans, expected, check_dtypes=False,
                        atol=jtu.default_gradient_tolerance,
                        rtol=jtu.default_gradient_tolerance)

  def test_complex_output_jacrev_raises_error(self):
    self.assertRaises(TypeError, lambda: jacrev(lambda x: jnp.sin(x))(1 + 2j))

  def test_nonholomorphic_jacrev(self):
    # code based on https://github.com/jax-ml/jax/issues/603
    zs = 0.5j * np.arange(5) + np.arange(5)

    def f(z):
      return jnp.cos(jnp.linalg.norm(2 * z))

    ans = jacrev(f)(zs)
    expected = grad(f)(zs)
    self.assertAllClose(ans, expected)

  @jax.numpy_dtype_promotion('standard')  # Test explicitly exercises implicit dtype promotion.
  def test_heterogeneous_jacfwd(self):
    # See https://github.com/jax-ml/jax/issues/7157
    # See https://github.com/jax-ml/jax/issues/7780
    x = np.array([2.0], dtype=np.float16)
    y = np.array([3.0], dtype=np.float32)
    a = (x, y)

    def f(tup):
      jtu._check_dtypes_match(tup, a)
      x, y = tup
      return x, y, x + y

    actual = jacfwd(f)(a)
    desired = ((np.array(1., dtype=np.float16), np.array(0., dtype=np.float16)),
               (np.array(0., dtype=np.float32), np.array(1., dtype=np.float32)),
               (np.array(1., dtype=np.float32), np.array(1., dtype=np.float32)))
    jtu._check_dtypes_match(actual, desired)
    jtu.check_eq(actual, desired)

  @jax.numpy_dtype_promotion('standard')  # Test explicitly exercises implicit dtype promotion.
  def test_heterogeneous_jacrev(self):
    # See https://github.com/jax-ml/jax/issues/7157
    # See https://github.com/jax-ml/jax/issues/7780
    x = np.array([2.0], dtype=np.float16)
    y = np.array([3.0], dtype=np.float32)
    a = (x, y)

    def f(tup):
      jtu._check_dtypes_match(tup, a)
      x, y = tup
      return x, y, x + y

    actual = jacrev(f)(a)
    desired = ((np.array(1., dtype=np.float16), np.array(0., dtype=np.float32)),
               (np.array(0., dtype=np.float16), np.array(1., dtype=np.float32)),
               (np.array(1., dtype=np.float16), np.array(1., dtype=np.float32)))
    jtu._check_dtypes_match(actual, desired)
    jtu.check_eq(actual, desired)

  def test_heterogeneous_grad(self):
    # See https://github.com/jax-ml/jax/issues/7157
    x = np.array(1.0+1j)
    y = np.array(2.0)
    a = (x, y)

    def f(tup):
      jtu._check_dtypes_match(tup, a)
      x, y = tup
      return jnp.square(jnp.abs(x)) + y

    actual = grad(f)(a)
    desired = (np.array(2 - 2j), np.array(1.))
    jtu._check_dtypes_match(actual, desired)
    jtu.check_eq(actual, desired)

  def test_complex_input_jacfwd_raises_error(self):
    self.assertRaises(TypeError, lambda: jacfwd(lambda x: jnp.sin(x))(1 + 2j))

  def test_legacy_devicearray_repr(self):
    dx = device_put(3.)
    str(dx.item())  # doesn't crash

  def test_devicearray_repr(self):
    x = device_put(jnp.zeros(3))
    _check_instance(self, x)
    repr(x)  # doesn't crash

    x = device_put(jnp.full(3, 1 + 1j))
    _check_instance(self, x)
    repr(x)  # doesn't crash

  def test_devicearray_delete(self):
    x = device_put(1.)
    x.delete()
    self.assertRaisesRegex(RuntimeError, "Array has been deleted.",
                           lambda: repr(x))

  def test_devicearray_block_until_ready(self):
    x = device_put(1.)
    y = x.block_until_ready()
    # Tests mostly that block_until_ready() does not produce an error.
    self.assertTrue(y is x)

  def test_block_until_ready_function(self):
    # Just tests that we don't error...
    pytree = (device_put(1.), np.ones(3))
    pytree = jax.block_until_ready(pytree)
    self.assertAllClose(pytree[0], jnp.array(1.), check_dtypes=False)
    self.assertAllClose(pytree[1], np.ones(3), check_dtypes=False)

  def test_block_until_ready_numpy_arrays(self):
    pytree = (np.ones(1), np.ones(2))
    pytree = jax.block_until_ready(pytree)
    self.assertAllClose(pytree[0], np.ones(1), check_dtypes=False)
    self.assertAllClose(pytree[1], np.ones(2), check_dtypes=False)

  def test_block_until_ready_mixed(self):
    pytree = (device_put(1.), device_put(2.), np.ones(3), 4)
    pytree = jax.block_until_ready(pytree)
    self.assertAllClose(pytree[0], jnp.array(1.), check_dtypes=False)
    self.assertAllClose(pytree[1], jnp.array(2.), check_dtypes=False)
    self.assertAllClose(pytree[2], np.ones(3), check_dtypes=False)
    self.assertEqual(pytree[3], 4)

  def test_copy_to_host_async(self):
    x = device_put(1.)
    y = jax.copy_to_host_async(x)
    # Tests mostly that copy_to_host_async() does not produce an error.
    self.assertIs(y, x)
    self.assertEqual(np.asarray(y), 1.)

  def test_copy_to_host_async_pytree(self):
    # Test jax.copy_to_host_async() called with multiple arrays.
    x = device_put(np.arange(10.0))
    y = device_put(np.ones((4, 4), dtype=np.float32))
    z = device_put(42)
    pytree = {"a": x, "b": [y, z], "c": "non_array_data"}
    res_async = jax.copy_to_host_async(pytree)
    self.assertIs(res_async, pytree)
    self.assertArraysEqual(np.asarray(res_async["a"]), np.arange(10.0))
    self.assertArraysEqual(
        np.asarray(res_async["b"][0]), np.ones((4, 4), dtype=np.float32)
    )
    self.assertEqual(np.asarray(res_async["b"][1]), 42)

  def test_copy_to_host_async_string_and_numeric_arrays(self):
    cpu_devices = jax.devices("cpu")
    if len(cpu_devices) < 4:
      self.skipTest(f"Need at least 4 CPU devices, got {len(cpu_devices)}")
    global_mesh = jax.sharding.Mesh(
        np.array(cpu_devices[:4]).reshape((2, 2)), ("x", "y")
    )
    sharding = jax.sharding.NamedSharding(
        global_mesh, jax.sharding.PartitionSpec("x", "y")
    )
    np_strings = np.array(
        [["hello", "world"], ["jax", "array"]], dtype=np.dtypes.StringDType()
    )
    np_numeric = np.arange(4, dtype=np.float32).reshape((2, 2))
    str_arr = device_put(np_strings, sharding)
    num_arr = device_put(np_numeric, sharding)

    res_async = jax.copy_to_host_async((str_arr, num_arr))
    self.assertIs(res_async[0], str_arr)
    self.assertIs(res_async[1], num_arr)
    self.assertEqual(str_arr.dtype, np.dtypes.StringDType())
    np.testing.assert_array_equal(np_strings, np.asarray(str_arr))
    np.testing.assert_array_equal(np_numeric, np.asarray(num_arr))

  def test_copy_to_host_async_pytree_deleted_array(self):
    # Test jax.copy_to_host_async() called with multiple arrays, one of which
    # has been deleted.
    x = device_put(np.arange(5.0))
    y = device_put(np.arange(5.0))
    x.delete()
    with self.assertRaisesRegex(Exception, "Array has been deleted"):
      jax.copy_to_host_async([x, y])

  def test_copy_to_host_async_non_array(self):
    # Just tests that we don't error...
    o = object()
    mock_array = unittest.mock.Mock()
    mock_array.copy_to_host_async.return_value = None
    x = [o, 1, 2, 3, mock_array]
    y = jax.copy_to_host_async(x)
    self.assertIs(y, x)
    self.assertEqual(y, [o, 1, 2, 3, mock_array])
    mock_array.copy_to_host_async.assert_called_once()

  def test_copy_to_host_async_does_not_hide_attribute_error(self):
    x = unittest.mock.Mock()
    x.copy_to_host_async.side_effect = AttributeError("foo")
    with self.assertRaisesRegex(AttributeError, "foo"):
      jax.copy_to_host_async(x)

  @jtu.thread_unsafe_test()  # Weakref destruction seems unpredictable with threads
  def test_devicearray_weakref_friendly(self):
    x = device_put(1.)
    y = weakref.ref(x)
    self.assertEqual(y(), 1.)
    del x
    self.assertIsNone(y())

  def test_namedtuple_transparency(self):
    # See https://github.com/jax-ml/jax/issues/446
    Point = collections.namedtuple("Point", ["x", "y"])

    def f(pt):
      return jnp.sqrt(pt.x ** 2 + pt.y ** 2)

    pt = Point(1., 2.)

    f(pt)  # doesn't crash
    g = api.grad(f)(pt)
    self.assertIsInstance(g, Point)

    f_jit = api.jit(f)
    self.assertAllClose(f(pt), f_jit(pt), check_dtypes=False)

  def test_namedtuple_subclass_transparency(self):
    # See https://github.com/jax-ml/jax/issues/806
    Point = collections.namedtuple("Point", ["x", "y"])

    class ZeroPoint(Point):
      def is_zero(self):
        return (self.x == 0) and (self.y == 0)

    pt = ZeroPoint(0., 0.)

    def f(pt):
      return 0. if pt.is_zero() else jnp.sqrt(pt.x ** 2 + pt.y ** 2)

    f(pt)  # doesn't crash
    _ = api.grad(f)(pt)
    self.assertIsInstance(pt, ZeroPoint)

  @parameterized.parameters(1, 2, 3)
  def test_shape_dtype_struct(self, i):
    s = api.ShapeDtypeStruct(shape=(i, 2, 3), dtype=jnp.float32)
    self.assertEqual(s.shape, (i, 2, 3))
    self.assertEqual(s.dtype, jnp.float32)
    self.assertEqual(s.ndim, 3)
    self.assertEqual(s.size, i * 2 * 3)
    self.assertLen(s, i)
    for f in (str, repr):
      self.assertEqual(
          f(s), f"ShapeDtypeStruct(shape=({i}, 2, 3), dtype=float32)")

  def test_shape_dtype_struct_scalar(self):
    s = api.ShapeDtypeStruct(shape=(), dtype=jnp.float32)
    self.assertEmpty(s.shape)
    self.assertEqual(s.size, 1)
    self.assertEqual(s.ndim, 0)
    with self.assertRaisesRegex(TypeError, "len[(][)] of unsized object"):
      _ = len(s)

  def test_shape_dtype_struct_hash(self):
    s1 = api.ShapeDtypeStruct(shape=(2, 3), dtype=jnp.float32)
    s2 = api.ShapeDtypeStruct(shape=(2, 3), dtype=jnp.float32)
    s3 = api.ShapeDtypeStruct(shape=(2, 4), dtype=jnp.float32)
    self.assertEqual(hash(s1), hash(s2))
    self.assertNotEqual(hash(s1), hash(s3))

  def test_shape_dtype_struct_invalid_shape(self):
    with self.assertRaisesRegex(TypeError, "'int' object is not iterable"):
      api.ShapeDtypeStruct(shape=4, dtype='float32')

  def test_shape_dtype_struct_dtype_none(self):
    with self.assertRaisesRegex(ValueError, "dtype must be specified"):
      api.ShapeDtypeStruct(shape=(), dtype=None)

  def test_shape_dtype_struct_non_jax_dtypes(self):
    # To avoid breaking downstream users who store non-JAX dtypes (such as
    # np.bytes_ or np.object_) in ShapeDtypeStruct metadata containers,
    # ShapeDtypeStruct.__init__ preserves dtypes without downcasting or validating.
    bytes_spec = api.ShapeDtypeStruct((), np.bytes_)
    self.assertEqual(bytes_spec.dtype, np.dtype(np.bytes_))
    obj_spec = api.ShapeDtypeStruct((), np.object_)
    self.assertEqual(obj_spec.dtype, np.dtype(np.object_))

  def test_eval_shape(self):
    def fun(x, y):
      return jnp.tanh(jnp.dot(x, y) + 3.)

    x = jnp.ones((2, 3))
    y = jnp.ones((3, 4))
    out_shape = api.eval_shape(fun, x, y)

    self.assertEqual(out_shape.shape, (2, 4))

  def test_eval_shape_constants(self):
    def fun():
      x = jnp.ones((2, 3))
      y = jnp.ones((3, 4))
      return jnp.tanh(jnp.dot(x, y) + 3.)

    out_shape = api.eval_shape(fun)

    self.assertEqual(out_shape.shape, (2, 4))

  def test_eval_shape_nested_jit_sds(self):
    @jit
    def inner(x):
      return x + 1

    def outer():
      sds = api.ShapeDtypeStruct((), jnp.float32)
      return inner(sds)

    out_shape = api.eval_shape(outer)
    self.assertEqual(out_shape.shape, ())

  def test_eval_shape_tuple_unpacking(self):
    def fun(x, y):
      a, b = x
      return a + b + y

    x = (jnp.ones(2), jnp.ones(2))
    y = 3.
    out_shape = api.eval_shape(fun, x, y)

    self.assertEqual(out_shape.shape, (2,))

  def test_eval_shape_tuple_itemgetting(self):
    def fun(x, y):
      return x[0] + x[1] + y

    x = (jnp.ones(2), jnp.ones(2))
    y = 3.
    out_shape = api.eval_shape(fun, x, y)

    self.assertEqual(out_shape.shape, (2,))

  def test_eval_shape_output_dict(self):
    def fun(x, y):
      return {'hi': x[0] + x[1] + y}

    x = (jnp.ones(2), jnp.ones(2))
    y = 3.
    out_shape = api.eval_shape(fun, x, y)
    out_shape = jax.tree.map(np.shape, out_shape)

    self.assertEqual(out_shape, {'hi': (2,)})

  def test_eval_shape_shape_error(self):
    def fun(x, y):
      return jnp.tanh(jnp.dot(x, y) + 3.)

    x = jnp.ones((3, 3))
    y = jnp.ones((4, 4))

    self.assertRaises(TypeError, lambda: api.eval_shape(fun, x, y))

  def test_eval_shape_trace_cache_share(self):
    def f(x):
      return x

    inp = np.arange(8)

    with jtu.count_jit_tracing_cache_miss() as count:
      jax.eval_shape(f, inp)
      jax.jit(f)(inp)

    self.assertEqual(count(), 1)

  def test_eval_shape_out_shardings(self):
    s = make_single_device_sharding(jax.devices()[0])

    @jax.jit(out_shardings=s)
    def f(x):
      return x * 2

    inp = np.arange(8)
    out = f.eval_shape(inp)
    self.assertEqual(out.sharding, s)
    self.assertEqual(out.shape, (inp * 2).shape)

  def test_eval_shape_duck_typing(self):
    def fun(A, b, x):
      return jnp.dot(A, x) + b

    class MyArgArray:
      def __init__(self, shape, dtype):
        self.shape = shape
        self.dtype = np.dtype(dtype)

    A = MyArgArray((3, 4), jnp.float32)
    b = MyArgArray((1, 5), jnp.float32)
    x = MyArgArray((4, 5), jnp.float32)
    out_shape = api.eval_shape(fun, A, b, x)

    self.assertEqual(out_shape.shape, (3, 5))

  def test_eval_shape_duck_typing2(self):
    # https://github.com/jax-ml/jax/issues/5683
    class EasyDict(dict):
      def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.__dict__ = self

    x = EasyDict(shape=(3,), dtype=np.dtype('float32'))
    out_shape = api.eval_shape(lambda x: x, x)  # doesn't crash
    self.assertEqual(out_shape.shape, (3,))

  def test_eval_shape_error_bad_output(self):
    def f(x):
      return (2.0, f)

    with self.assertRaisesRegex(
        TypeError,
        r'function f at .*returned a value.*'
        r'at output component \[1\], which is not a valid JAX type'):
      api.eval_shape(f, 1)

  def test_issue_871(self):
    T = jnp.array([[1., 2.], [3., 4.], [5., 6.]])
    x = jnp.array([1, 2, 3])
    msg = ("linearized function called on tangent values inconsistent with "
           "the original primal values")

    y, f_jvp = api.linearize(jnp.sum, x)
    with self.assertRaisesRegex(ValueError, msg):
      f_jvp(T)

    y, f_jvp = api.linearize(api.jit(jnp.sum), x)
    with self.assertRaisesRegex(ValueError, msg):
      f_jvp(T)

  def test_linearize_instantiates_zero_outputs(self):
    _, f_lin = api.linearize(lambda x: (x, 1.), 3.)
    _, y = f_lin(1.)
    self.assertAllClose(y + 1, 1, check_dtypes=False)  # don't crash

  def test_grad_of_int_errors(self):
    # Errors without allow_int=True
    dfn = grad(lambda x: x ** 2)
    self.assertRaisesRegex(
      TypeError,
      (r"grad requires real- or complex-valued inputs \(input dtype that is a "
       r"sub-dtype of np.inexact\), but got int.*."),
      lambda: dfn(3))

  def test_jvp_of_int_identity(self):
    primals = (1,)
    tangents = (np.zeros(shape=(), dtype=float0),)

    _, out = api.jvp(lambda x: x, primals, tangents)
    self.assertEqual(out, np.zeros(shape=(), dtype=float0))

  def test_jvp_of_int_add(self):
    primals = (2,)
    tangents = (np.zeros(shape=(), dtype=float0),)

    _, out_tangent = api.jvp(lambda x: x+1, primals, tangents)
    self.assertEqual(out_tangent, np.zeros(shape=(), dtype=float0))

  def test_jit_jvp_of_int(self):
    primals = (2,)
    tangents = (np.zeros(shape=(), dtype=float0),)

    _, out_tangent = api.jvp(jax.jit(lambda x: x+1), primals, tangents)
    self.assertEqual(out_tangent, np.zeros(shape=(), dtype=float0))

  def test_none_in_sds_shape_error(self):
    with self.assertRaisesRegex(ValueError, "`shape`.*cannot have None."):
      jax.ShapeDtypeStruct((None, 2), np.int32)

  def test_jvp_of_convert_element_type(self):
    fun = lambda x: x.astype(np.int32) + 1
    primal, tangent = jax.jvp(fun, (2.,), (1.,))
    self.assertAllClose(primal, np.int32(3))
    self.assertEqual(tangent, np.zeros((), dtype=float0))

  @jtu.run_on_devices('cpu')
  def test_lax_logistic(self):
    arr = np.arange(4.)

    @jax.jit
    def f(x):
      return jax.lax.logistic(x)

    lowered = f.trace(arr).lower(lowering_platforms=('tpu',))
    self.assertNotIn('stablehlo.logistic', lowered.as_text())

    adev = AbstractDevice('TPU8t', 1, 'tpu')
    am = AbstractMesh((1,), ('x',), (AxisType.Explicit,), abstract_device=adev)
    with jax.sharding.use_abstract_mesh(am):
      lowered = f.trace(arr).lower()
      self.assertIn('stablehlo.logistic', lowered.as_text())

  def test_vjp_of_int_index(self):
    primal, fn_vjp = api.vjp(lambda x, i: x[i], np.ones(2)*2, 1)
    tangent_x, tangent_i = fn_vjp(1.)
    self.assertEqual(primal, 2.)
    self.assertAllClose(tangent_x, jnp.array([0., 1.]))
    self.assertEqual(tangent_i, np.zeros(shape=(), dtype=float0))

  def test_vjp_of_int_shapes(self):
    out, fn_vjp = api.vjp(
        lambda x: lax.reshape(x, (2, 2)), np.ones((4, 1), dtype=int))
    tangent, = fn_vjp(np.zeros((2, 2), dtypes.float0))
    self.assertArraysEqual(tangent, np.zeros(shape=(4, 1), dtype=float0))

  def test_jit_vjp_of_int(self):
    primal, fn_vjp = api.vjp(lambda x, y: x+y, 2, 1)
    tangent_x, tangent_i = jax.jit(fn_vjp)(np.zeros((), dtypes.float0))
    self.assertEqual(primal, 3)
    self.assertEqual(tangent_x, np.zeros(shape=(), dtype=float0))
    self.assertEqual(tangent_i, np.zeros(shape=(), dtype=float0))

  def test_vjp_of_int_fulllike(self):
    # Regression test for tangent and cotangent mismatch in convert_element_type
    # transpose rule wrt a ConstVar
    f = lax.full_like
    out, vjp = api.vjp(f, jnp.zeros((2, 2)), 1)
    self.assertAllClose(out, jnp.ones((2, 2)))
    tangent_x, tangent_y = vjp(out)
    self.assertAllClose(tangent_x, jnp.zeros((2, 2)))
    self.assertEqual(tangent_y, np.zeros(shape=(), dtype=float0))

  def test_grad_of_int(self):
    # Need real-valued output, but testing integer input.
    out = api.grad(lambda x: x+0., allow_int=True)(1)
    self.assertEqual(out, np.zeros(shape=(), dtype=float0))

  def test_grad_of_bool(self):
    def cond(pred):
      return lax.cond(pred, lambda _: 1., lambda _: 2., 1.)
    value, grd = api.value_and_grad(cond, allow_int=True)(True)
    self.assertEqual(value, 1.)
    self.assertEqual(grd, np.zeros(shape=(), dtype=float0))

  def test_grad_of_bool_vjp3(self):
    def cond(pred):
      return lax.cond(pred, lambda _: 1., lambda _: 2., 1.)
    value, f_vjp = api.vjp(cond, True)
    grd, = f_vjp(1.)
    self.assertEqual(value, 1.)
    self.assertEqual(grd, np.zeros(shape=(), dtype=float0))

  def test_grad_of_int_index(self):
    grad_x, grad_i = api.grad(lambda x, i: x[i], argnums=(0, 1),
                              allow_int=True)(np.ones(2), 1)
    self.assertAllClose(grad_x, jnp.array([0., 1.]))
    self.assertEqual(grad_i, np.zeros(shape=(), dtype=float0))

  def test_jit_grad_of_int(self):
    grad_f = api.grad(lambda x, i: x[i], argnums=(0, 1), allow_int=True)
    grad_x, grad_i = jax.jit(grad_f)(np.ones(2), 1)
    self.assertAllClose(grad_x, jnp.array([0., 1.]))
    self.assertEqual(grad_i, np.zeros(shape=(), dtype=float0))

  def test_float0_reshape(self):
    # dtype-agnostic operations are supported
    float0_array = jax.grad(lambda x: jnp.sum(x+0.),
                            allow_int=True)(np.ones((2, 4), dtype=int))

    self.assertArraysEqual(float0_array.reshape((4, 2)),
                           np.zeros((4, 2), dtype=float0))
    self.assertArraysEqual(float0_array.transpose(),
                           np.zeros((4, 2), dtype=float0))

  def test_float0_constant_lowering(self):
    def return_float0():
      return (
          np.zeros((), dtype=float0),
          np.zeros((2, 4), dtype=float0),
          np.zeros((0, 4), dtype=float0),
      )

    hlo = jax.jit(return_float0).lower().as_text()
    self.assertIn("stablehlo.constant dense<false> : tensor<i1>", hlo)
    self.assertIn("stablehlo.constant dense<false> : tensor<2x4xi1>", hlo)
    self.assertIn("stablehlo.constant dense<> : tensor<0x4xi1>", hlo)

  def test_float0_error(self):
    # float0 is incompatible with other dtypes
    float0_array = jax.grad(lambda x: x+0., allow_int=True)(1)
    self.assertEqual(float0_array.dtype, dtypes.float0)
    error_text = "float0s do not support any operations by design"

    with self.assertRaisesRegex(TypeError, error_text):
      # dispatch via Array.__add__ and hence jax.numpy
      _ = float0_array + jnp.zeros(())

    with self.assertRaisesRegex(TypeError, error_text):
      # dispatch via lax
      _ = lax.add(float0_array, jnp.zeros(()))

  def test_grad_complex_result_errors(self):
    dfn = grad(lambda x: x ** 2 + 1j)
    self.assertRaisesRegex(
      TypeError,
      (r"grad requires real-valued outputs \(output dtype that is a "
       r"sub-dtype of np.floating\), but got complex.*"),
      lambda: dfn(3.))

  def test_holomorphic_grad_of_float_errors(self):
    dfn = grad(lambda x: x ** 2, holomorphic=True)
    self.assertRaisesRegex(
      TypeError,
      (r"grad with holomorphic=True requires inputs with complex dtype, "
       r"but got float.*"),
      lambda: dfn(3.))

  def test_holomorphic_jacrev_of_float_errors(self):
    dfn = jacrev(lambda x: x ** 2, holomorphic=True)
    self.assertRaisesRegex(
      TypeError,
      (r"jacrev with holomorphic=True requires inputs with complex dtype, "
       r"but got float.*"),
      lambda: dfn(3.))

  def test_holomorphic_jacfwd_of_float_errors(self):
    dfn = jacfwd(lambda x: x ** 2, holomorphic=True)
    self.assertRaisesRegex(
      TypeError,
      (r"jacfwd with holomorphic=True requires inputs with complex dtype, "
       r"but got float.*"),
      lambda: dfn(3.))

  def test_jacfwd_of_complex_errors(self):
    dfn = jacfwd(lambda x: x ** 2)
    self.assertRaisesRegex(
      TypeError,
      (r"jacfwd requires real-valued inputs \(input dtype that is a "
       r"sub-dtype of np.floating\), but got complex.*"),
      lambda: dfn(3. + 1j))

  def test_compiler_ir(self):
    # TODO(phawkins): merge these tests with the `xla_computation` tests.
    def e(x):
      return jnp.sin(jnp.cos(x))
    hlo = api.jit(e).lower(2.).compiler_ir(dialect="hlo").as_hlo_text()
    self.assertIn(' cosine', hlo)
    self.assertIn(' sine', hlo)
    stablehlo = str(api.jit(e).lower(2.).compiler_ir(dialect="stablehlo"))
    self.assertIn("stablehlo.cosine", stablehlo)
    self.assertIn("stablehlo.sine", stablehlo)

  def test_constants_not_in_lowering_jit(self):
    const_size = 500
    const = jax.random.uniform(jax.random.key(0), (const_size,),
                               dtype=np.float32)

    @jax.jit
    def f():
      return jax.jit(lambda: const + 1.)()

    with jtu.collect_lowered_jaxprs() as collection:
      res = f()
      res = f()
    self.assertAllClose(const + 1., res)

    for j, j_module in collection:
      self.assertNotRegex(str(j_module),
       f"stablehlo.constant dense.*tensor<{const_size}x")

  def test_basic_vjp3(self):
    f = jax.jit(lambda x: jnp.sin(jnp.sin(x)))
    _, f_vjp = jax.vjp(f, 1.)
    g, = f_vjp(1.0)
    self.assertAllClose(g, jnp.cos(jnp.sin(1.)) * jnp.cos(1.), check_dtypes=False)

  def test_constants_not_in_lowering_scan(self):
    const_size = 500
    const = jax.random.uniform(jax.random.key(0), (const_size,),
                               dtype=np.float32)
    def f():
      def scan_body(carry, x):
        return const, None  # Closed over and return
      return lax.scan(jax.jit(scan_body),
                      jnp.zeros((const_size,), dtype=np.float32),  # ignored
                      jnp.zeros((8, const_size), dtype=np.float32))

    with jtu.collect_lowered_jaxprs() as collection:
      res, _ = f()
      res, _ = f()
    self.assertAllClose(const, res)

    for j, j_module in collection:
      self.assertNotRegex(str(j_module),
          f"stablehlo.constant dense.*tensor<{const_size}x")

  def test_constants_not_in_lowering_cond(self):
    const_size = 500
    const = jax.random.uniform(jax.random.key(0), (const_size,),
                               dtype=np.float32)

    def f(x):
      return lax.cond(x >= 0., jax.jit(lambda: const),
                      lambda: const)

    with jtu.collect_lowered_jaxprs() as collection:
      res = f(42.)
      f(43.)
    self.assertAllClose(const, res)

    for j, j_module in collection:
      self.assertNotRegex(str(j_module),
          f"stablehlo.constant dense.*tensor<{const_size}x")

  def test_concurrent_device_get_and_put(self):
    def f(x):
      for _ in range(100):
        y = jax.device_put(x)
        x = jax.device_get(y)
      return x

    xs = [self.rng().randn(i) for i in range(10)]
    # Make sure JAX backend is initialised on the main thread since some JAX
    # backends install signal handlers.
    jax.device_put(0)
    with concurrent.futures.ThreadPoolExecutor() as executor:
      futures = [executor.submit(partial(f, x)) for x in xs]
      ys = [f.result() for f in futures]
    for x, y in zip(xs, ys):
      self.assertAllClose(x, y)

  def test_dtype_from_builtin_types(self):
    for dtype in [bool, int, float, complex]:
      with self.assertNoWarnings():
        x = jnp.array(0, dtype=dtype)
      self.assertEqual(x.dtype, dtypes.canonicalize_dtype(dtype))

  @jtu.sample_product(
      explicit_x64_dtypes=[
          config.ExplicitX64Mode.WARN,
          config.ExplicitX64Mode.ERROR,
          config.ExplicitX64Mode.ALLOW,
      ],
      enable_x64=[True, False],
  )
  def test_dtype_warning(self, explicit_x64_dtypes, enable_x64):
    # cf. issue #1230
    @config.explicit_x64_dtypes(explicit_x64_dtypes)
    @config.enable_x64(enable_x64)
    def check(warn, nowarn):
      if (
          config.enable_x64.value
          or config.explicit_x64_dtypes.value == config.ExplicitX64Mode.ALLOW
      ):
        if config.enable_x64.value:
          with self.assertNoWarnings():
            warn()
      elif config.explicit_x64_dtypes.value == config.ExplicitX64Mode.WARN:
        with self.assertWarnsRegex(UserWarning, "Explicitly requested dtype"):
          warn()
      else:
        with self.assertRaisesRegex(ValueError, "Explicitly requested dtype"):
          warn()

      with self.assertNoWarnings():
        nowarn()

    check(lambda: jnp.array([1, 2, 3], dtype="float64"),
          lambda: jnp.array([1, 2, 3], dtype="float32"))
    check(lambda: jnp.array([1, 2, 3], dtype="float64"),
          lambda: jnp.array([1, 2, 3], dtype=float))
    check(lambda: jnp.ones(3, dtype=np.float64),
          lambda: jnp.ones(3))
    check(lambda: jnp.ones(3, dtype=np.float64),
          lambda: jnp.ones(3, dtype=float))
    check(lambda: jnp.ones_like(3, dtype=np.int64),
          lambda: jnp.ones_like(3, dtype=np.int32))
    check(lambda: jnp.zeros(3, dtype="int64"),
          lambda: jnp.zeros(3, dtype="int32"))
    check(lambda: jnp.zeros_like(3, dtype="float64"),
          lambda: jnp.zeros_like(3, dtype="float32"))
    check(lambda: jnp.full((2, 3), 1, dtype="int64"),
          lambda: jnp.full((2, 3), 1))
    check(lambda: jnp.ones(3).astype("float64"),
          lambda: jnp.ones(3).astype("float32"))
    check(lambda: jnp.eye(3, dtype=np.float64),
          lambda: jnp.eye(3))
    check(lambda: jnp.arange(3, dtype=np.float64),
          lambda: jnp.arange(3, dtype=np.float32))
    check(lambda: jnp.linspace(0, 3, dtype=np.float64),
          lambda: jnp.linspace(0, 3, dtype=np.float32))
    check(lambda: jnp.tri(2, dtype="float64"),
          lambda: jnp.tri(2, dtype="float32"))
    check(lambda: jnp.arange(1).astype("float64"),
          lambda: jnp.arange(1).astype(float))
    check(lambda: jnp.arange(1.0).astype("int64"),
          lambda: jnp.arange(1.0).astype(int))

  def test_error_for_invalid_dtype(self):
    err_str = (
        "Error interpreting argument to .* as a JAX value. The problematic "
        "value is of type .* and was passed to add at position 1."
    )
    with self.assertRaisesRegex(TypeError, err_str):
      lax.add(jnp.array(7), np.array("hello"))

  def test_vmap_preserves_docstr(self):
    def superfun(a):
      """Does things with stuff."""

    self.assertRegex(api.vmap(superfun).__doc__, "\n".join([
        "Vectorized version of superfun.*",
        "",
        "Original documentation:",
        "",
        superfun.__doc__,
    ]))

  def test_vmap_in_axes_list(self):
    # https://github.com/jax-ml/jax/issues/2367
    dictionary = {'a': 5., 'b': jnp.ones(2)}
    x = jnp.zeros(3)
    y = jnp.arange(3.)

    def f(dct, x, y):
      return dct['a'] + dct['b'] + x + y

    out1 = api.vmap(f, (None, 0, 0))(dictionary, x, y)
    out2 = api.vmap(f, [None, 0, 0])(dictionary, x, y)
    self.assertAllClose(out1, out2)

  def test_vmap_in_axes_non_tuple_error(self):
    # https://github.com/jax-ml/jax/issues/18548
    with self.assertRaisesRegex(
        TypeError,
        re.escape("vmap in_axes must be an int, None, or a tuple of entries corresponding "
                  "to the positional arguments passed to the function, but got {'a': 0}.")):
      jax.vmap(lambda x: x['a'], in_axes={'a': 0})

  def test_vmap_in_axes_wrong_length_tuple_error(self):
    # https://github.com/jax-ml/jax/issues/18548
    with self.assertRaisesRegex(
        ValueError,
        re.escape("vmap in_axes must be an int, None, or a tuple of entries corresponding to the "
                  "positional arguments passed to the function, but got len(in_axes)=2, len(args)=1")):
      jax.vmap(lambda x: x['a'], in_axes=(0, {'a': 0}))({'a': jnp.zeros((3, 3))})

  def test_vmap_in_axes_tuple_with_kwargs_error(self):
    # https://github.com/jax-ml/jax/issues/7465
    def f(a, b, c):
      return a + b + c

    with self.assertRaisesRegex(
        ValueError,
        re.escape("but got len(in_axes)=3, len(args)=0. Note that the function "
                  "was called with keyword arguments ['a', 'b', 'c'], which "
                  "the entries of a tuple in_axes never correspond to: "
                  "keyword arguments are always mapped along their leading "
                  "axis (axis 0)")):
      jax.vmap(f, in_axes=(0, 0, None))(
          a=jnp.array([1, 2]), b=jnp.array([2, 4]), c=0.5)

  def test_vmap_in_axes_tuple_with_kwonly_error(self):
    # https://github.com/jax-ml/jax/issues/7465
    def g(a, *, b):
      return a @ b

    with self.assertRaisesRegex(
        ValueError,
        re.escape("but got len(in_axes)=2, len(args)=1. Note that the function "
                  "was called with keyword arguments ['b']")):
      jax.vmap(g, in_axes=(None, 0))(jnp.ones((2, 4)), b=jnp.ones((10, 4, 2)))

  def test_vmap_in_axes_tree_prefix_error(self):
    # https://github.com/jax-ml/jax/issues/795
    value_tree = jnp.ones(3)
    self.assertRaisesRegex(
        ValueError,
        r"(?s)vmap in_axes specification must be a tree prefix of the "
        r"corresponding value;.*Mismatch details.*different types",
        lambda: api.vmap(lambda x: x, in_axes=([0],))(value_tree)
    )

  def test_vmap_in_axes_leaf_types(self):
    with self.assertRaisesRegex(
        TypeError, r"vmap in_axes must be an int, None, or .*"):
      api.vmap(lambda x: x, in_axes=(jnp.array([1., 2.]),))(jnp.array([1., 2.]))

  def test_vmap_out_axes_leaf_types(self):
    with self.assertRaisesRegex(
        TypeError, r"vmap out_axes must be an int, None, or .*"):
      api.vmap(lambda x: x, out_axes=(jnp.array([1., 2.]),))(jnp.array([1., 2.]))

  def test_vmap_unbatched_object_passthrough_issue_183(self):
    # https://github.com/jax-ml/jax/issues/183
    fun = lambda f, x: f(x)
    vfun = api.vmap(fun, (None, 0))
    ans = vfun(lambda x: x + 1, jnp.arange(3))
    self.assertAllClose(ans, np.arange(1, 4), check_dtypes=False)

  def test_vmap_mismatched_keyword(self):
    # https://github.com/jax-ml/jax/issues/10193
    @jax.vmap
    def f(x, y):
      return x + y

    with self.assertRaisesRegex(
        ValueError,
        "vmap got inconsistent sizes for array axes to be mapped:\n"
        r"  \* one axis had size 1: axis 0 of argument x of type int32\[1\];"
        "\n"
        r"  \* one axis had size 2: axis 0 of kwargs\['y'\] of type int32\[2\]"):
      f(jnp.array([1], 'int32'), y=jnp.array([1, 2], 'int32'))

  def test_vmap_mismatched_axis_sizes_error_message_issue_705(self):
    # https://github.com/jax-ml/jax/issues/705
    def h(a, b):
      return jnp.sum(a) + jnp.sum(b)

    X = self.rng().randn(10, 4).astype('float32')
    U = self.rng().randn(10, 2).astype('float32')

    with self.assertRaisesRegex(
        ValueError,
        "vmap got inconsistent sizes for array axes to be mapped:\n"
        r"  \* one axis had size 10: axis 0 of argument a of type float32\[10,4\];""\n"
        r"  \* one axis had size 2: axis 1 of argument b of type float32\[10,2\]"):
      api.vmap(h, in_axes=(0, 1))(X, U)

    with self.assertRaisesRegex(
        ValueError,
        "vmap got inconsistent sizes for array axes to be mapped:\n"
        r"  \* most axes \(2 of them\) had size 10, e.g. axis 0 of argument x "
        r"of type float32\[10,4\];" "\n"
        r"  \* one axis had size 2: axis 1 of argument y of type float32\[10,2\]"):
      api.vmap(lambda x, y, z: None, in_axes=(0, 1, 0))(X, U, X)

    with self.assertRaisesRegex(
        ValueError,
        "vmap got inconsistent sizes for array axes to be mapped:\n"
        r"  \* most axes \(2 of them\) had size 2, e.g. axis 1 of argument b\[0\] "
        r"of type float32\[10,2\];" "\n"
        r"  \* one axis had size 10: axis 0 of argument a of type float32\[10,4\]"):
      api.vmap(h, in_axes=(0, 1))(X, [U, U])

    error = (r"vmap was requested to map its argument along axis 0, which "
             r"implies that its rank should be at least 1, but is only 0 "
             r"\(its shape is \(\)\)")
    with self.assertRaisesRegex(ValueError, error):
      # The mapped inputs cannot be scalars
      api.vmap(lambda x: x)(1.)

    with self.assertRaisesRegex(
        ValueError, "vmap must have at least one non-None value in in_axes"):
      # If the output is mapped, there must be a non-None in_axes
      api.vmap(lambda x: x, in_axes=None)(jnp.array([1., 2.]))

    error = (r"vmap was requested to map its argument along axis 1, which "
             r"implies that its rank should be at least 2, but is only 1 "
             r"\(its shape is \(2,\)\)")
    with self.assertRaisesRegex(ValueError, error):
      api.vmap(lambda x: x, in_axes=1)(jnp.array([1., 2.]))

    # Error is: TypeError: only integer scalar arrays can be converted to a scalar index
    with self.assertRaisesRegex(
        ValueError,
        "vmap out_axes specification must be a tree prefix of the "
        "corresponding value.*"):
      api.vmap(lambda x: x, in_axes=0, out_axes=(2, 3))(jnp.array([1., 2.]))

    with self.assertRaisesRegex(
        ValueError,
        r"vmap has mapped output.*axis_name=foo.*but out_axes is None"):
      # If the output is mapped (user-named axis), then there must be some
      # out_axes specified.
      api.vmap(lambda x: x, out_axes=None, axis_name="foo")(jnp.array([1., 2.]))

    with self.assertRaisesRegex(ValueError, "at vmap out_axes"):
      # If the output is mapped (unnamed axis), then there must be some out_axes
      # specified.
      api.vmap(lambda x: x, out_axes=None)(jnp.array([1., 2.]))

  def test_vmap_explicit_axis_size_mismatch(self):
    expected_error = (
        r"vmap got inconsistent sizes for array axes to be mapped:\n"
        r"  \* the `axis_size` argument was 2;\n"
        r"  \* one axis had size 8: axis 0 of argument x of type int32\[8\]"
    )
    with self.assertRaisesRegex(ValueError, expected_error):
      api.vmap(lambda x: x, in_axes=0, axis_size=2)(jnp.arange(8, dtype=jnp.int32))

  def test_vmap_structured_in_axes(self):

    A, B, C, D = 2, 3, 4, 5
    K = 6  # batch size
    x = np.ones((K, A, B))  # batch axis in different locations
    y = np.ones((B, K, C))
    z = np.ones((C, D, K))

    def foo(tree_arg):
      x, (y, z) = tree_arg
      return jnp.dot(x, jnp.dot(y, z))

    tree = (x, (y, z))
    vfoo = api.vmap(foo, in_axes=((0, (1, 2)),))
    self.assertEqual(vfoo(tree).shape, (6, 2, 5))

    Point = collections.namedtuple("Point", ["x", "y"])
    tree = (x, Point(y, z))
    vfoo = api.vmap(foo, in_axes=((0, Point(1, 2)),))
    self.assertEqual(vfoo(tree).shape, (6, 2, 5))

    def foo(tree_arg):
      x, dct = tree_arg
      y, z = dct['a'], dct['b']
      return jnp.dot(x, jnp.dot(y, z))

    tree = (x, {'a': y, 'b': z})
    vfoo = api.vmap(foo, in_axes=((0, {'a': 1, 'b': 2}),))
    self.assertEqual(vfoo(tree).shape, (6, 2, 5))

    tree = (x, collections.OrderedDict([('a', y), ('b', z)]))
    vfoo = api.vmap(
        foo, in_axes=((0, collections.OrderedDict([('a', 1), ('b', 2)])),))
    self.assertEqual(vfoo(tree).shape, (6, 2, 5))

  def test_vmap_in_axes_bool_error(self):
    # https://github.com/jax-ml/jax/issues/6372
    with self.assertRaisesRegex(TypeError, "must be an int"):
      api.vmap(lambda x: x, in_axes=False)(jnp.zeros(3))

  def test_pmap_in_axes_bool_error(self):
    # https://github.com/jax-ml/jax/issues/6372
    with self.assertRaisesRegex(TypeError, "must be an int"):
      jax.pmap(lambda x: x, in_axes=False)(jnp.zeros(1))

  def test_vmap_empty_arguments(self):
    with self.assertRaisesRegex(
        ValueError,
        "vmap wrapped function must be passed at least one argument "
        r"containing an array or axis_size must be specified, got empty \*args=\(\{\},\) and \*\*kwargs=\{\}"):
      api.vmap(lambda x: x)({})

  def test_vmap_scalar(self):
    api.vmap(lambda x: x, in_axes=None, axis_size=1)(1.)
    with self.assertRaisesRegex(
        ValueError, r"vmap was requested to map its argument along axis 0.*"):
      api.vmap(lambda x: x, in_axes=0, axis_size=1)(1.)
    with self.assertRaisesRegex(
        ValueError, r"vmap was requested to map its argument along axis 1.*"):
      api.vmap(lambda x: x, in_axes=1, axis_size=1)(1.)

  def test_pmap_empty_arguments(self):
    with self.assertRaisesRegex(
        ValueError, "pmap requires at least one argument with a mapped axis."
    ):
      jax.pmap(lambda x: x)({})

  @jtu.thread_unsafe_test()  # counting compilations isn't thread-safe
  def test_pmap_global_cache(self):
    def f(x, y):
      return x, y

    x = np.ones((1, 1, 1), dtype=np.float32)

    # All defaults
    with jtu.assert_num_jit_and_pmap_compilations(1):
      for _ in range(2):
        jax.pmap(f)(x, x)

    # With axis name
    with jtu.assert_num_jit_and_pmap_compilations(1):
      for _ in range(2):
        jax.pmap(f, 'i')(x, x)

    # With in_axes and out_axes
    for x_in, y_in, x_out, y_out in it.product(*((0, 1, 2) for _ in range(4))):
      with jtu.assert_num_jit_and_pmap_compilations(1):
        for _ in range(2):
          jax.pmap(f, 'i', in_axes=(x_in, y_in), out_axes=(x_out, y_out))(x, x)

    # Forward-mode AD on the outside
    with jtu.assert_num_jit_and_pmap_compilations(1):
      for _ in range(2):
        api.jvp(jax.pmap(f), (x, x), (x, x))

    # Reverse-mode AD on the outside. One compilation for forward, one for backward.
    with jtu.assert_num_jit_and_pmap_compilations(2):
      for _ in range(2):
        api.vjp(jax.pmap(f), x, x)[1]((x, x))

  def test_device_array_repr(self):
    rep = jnp.ones(()) + 1.
    self.assertStartsWith(repr(rep), 'Array')

  def test_device_array_hash(self):
    rep = jnp.ones((1,)) + 1.
    _check_instance(self, rep)
    self.assertNotIsInstance(rep, collections.abc.Hashable)
    with self.assertRaisesRegex(TypeError, 'unhashable type'):
      hash(rep)

  def test_grad_without_enough_args_error_message(self):
    # https://github.com/jax-ml/jax/issues/1696
    def f(x, y): return x + y
    df = api.grad(f, argnums=0)
    self.assertRaisesRegex(
        TypeError,
        "differentiating with respect to argnums=0 requires at least 1 "
        "positional arguments to be passed by the caller, but got only 0 "
        "positional arguments.",
        lambda: partial(df, x=0.)(y=1.))

  def test_grad_object_array_error(self):
    x = np.array([1, 2, 3], dtype=object)
    with self.assertRaisesRegex(TypeError, ".*is not a valid JAX type"):
      jax.grad(lambda x: x)(x)

  @jtu.thread_unsafe_test()  # logging isn't thread-safe
  def test_jit_compilation_time_logging(self):
    @api.jit
    def f(x):
      return x * 2

    # make sure some initial warnings & cached operations already happen.
    f(jnp.ones(2))

    prev_level = logging.get_verbosity()
    try:
      logging.set_verbosity('DEBUG')
      with self.assertLogs(level=logging.DEBUG) as l:
        f(2.)
    finally:
      logging.set_verbosity(prev_level)
    self.assertGreaterEqual(len(l.output), 3)  # 3 lines
    self.assertTrue(any('Finished tracing' in line for line in l.output))
    self.assertTrue(any('Compiling jit(' in line for line in l.output))
    self.assertTrue(any('Finished XLA compilation' in line for line in l.output))

  @jtu.thread_unsafe_test()  # logging isn't thread-safe
  def test_grad_of_jit_compilation_caching(self):
    if not hasattr(self, "assertLogs"):
      raise unittest.SkipTest("test requires assertLogs (python 3)")

    # make sure some initial warnings & cached operations already happen.
    api.grad(api.jit(lambda x: x))(1.0)

    @api.jit
    def f(x):
      return jnp.sin(x)

    prev_level = logging.get_verbosity()
    try:
      logging.set_verbosity('DEBUG')
      with self.assertLogs(level=logging.DEBUG) as l:
        ans1 = api.grad(f)(2.)
        ans2 = api.grad(f)(3.)
    finally:
      logging.set_verbosity(prev_level)
    self.assertGreaterEqual(len(l.output), 2 * 3)  # one for fwd, one for bwd, 3 lines each
    self.assertAllClose(ans1, np.cos(2.), check_dtypes=False)
    self.assertAllClose(ans2, np.cos(3.), check_dtypes=False)

  def test_grad_of_jit_compilation_caching2(self):
    # Like the above test, but instead of logging use our compile counters.

    # make sure some initial convert element type operations are pre-cached.
    api.grad(api.jit(lambda x: x))(1.0)

    @api.jit
    def f(x):
      return jnp.sin(x)

    with jtu.count_jit_and_pmap_lowerings() as count:  # noqa: F841
      _  = jax.grad(f)(3.)
    self.assertEqual(count(), 2)  # one for fwd, one for bwd

    with jtu.count_jit_and_pmap_lowerings() as count:  # noqa: F841
      _  = jax.grad(f)(3.)
      _  = jax.grad(f)(4.)
    self.assertEqual(count(), 0)  # cache hits on both fwd and bwd

  def test_grad_does_not_unflatten_tree_with_none(self):
    # https://github.com/jax-ml/jax/issues/7546
    class CustomNode(list):
      pass

    def unflatten(unused_aux_data, children):
      self.assertIsNotNone(children[0])
      return CustomNode(children)

    tree_util.register_pytree_node(CustomNode, lambda x: (x, None), unflatten)
    grad(lambda x: x[0])(CustomNode([0.]))

  def test_trivial_computations(self):
    x = jnp.array([1, 2, 3])
    y = api.jit(lambda x: x)(x)
    self.assertNotEqual(x.unsafe_buffer_pointer(), y.unsafe_buffer_pointer())

    z1, z2 = api.jit(lambda x: (x, x))(x)
    self.assertNotEqual(z1.unsafe_buffer_pointer(), z2.unsafe_buffer_pointer())

    x1, x2 = jnp.array([1, 2]), jnp.array([2, 3])
    z1, z2, z3 = api.jit(lambda x, y: (y, 1, x))(x1, x2)
    self.assertNotEqual(z1.unsafe_buffer_pointer(), x2.unsafe_buffer_pointer())
    self.assertNotEqual(z3.unsafe_buffer_pointer(), x1.unsafe_buffer_pointer())
    self.assertEqual(z2, 1)

  @jtu.thread_unsafe_test()  # monkey-patching mlir.jaxpr_subcomp isn't thread-safe
  def test_nested_jit_hoisting(self):
    @api.jit
    def f(x, y):
      z = 2 * x
      return y + z, 3

    @api.jit
    def g(x):
      return f(2, x)

    mlir_jaxpr_subcomp = mlir.jaxpr_subcomp

    jaxprs = []
    def mlir_jaxpr_subcomp_and_collect(c, jaxpr, *args, **kwargs):
      jaxprs.append(jaxpr)
      return mlir_jaxpr_subcomp(c, jaxpr, *args, **kwargs)

    try:
      mlir.jaxpr_subcomp = mlir_jaxpr_subcomp_and_collect
      ans = g(3)
    finally:
      mlir.jaxpr_subcomp = mlir_jaxpr_subcomp

    self.assertEqual(ans, (7, 3))
    self.assertLen(jaxprs, 2)
    outer_jaxpr, inner_jaxpr = jaxprs

    self.assertLen(outer_jaxpr.eqns, 1)
    prim_name = 'jit'
    jaxpr_param = 'jaxpr'
    self.assertEqual(outer_jaxpr.eqns[0].primitive.name, f'{prim_name}')
    subjaxpr_1 = outer_jaxpr.eqns[0].params[f"{jaxpr_param}"]
    self.assertEqual(str(subjaxpr_1), str(inner_jaxpr))
    self.assertLen(inner_jaxpr.eqns, 2)
    self.assertEqual(inner_jaxpr.eqns[-2].primitive.name, 'mul')
    self.assertEqual(inner_jaxpr.eqns[-1].primitive.name, 'add')

  @jtu.thread_unsafe_test()  # count_primitive_compiles isn't thread-safe
  def test_primitive_compilation_cache(self):
    with jtu.count_primitive_compiles() as count:
      lax.add(1, 2)
      lax.add(2, 3)
    self.assertEqual(count(), 1)

  def test_arange_jit(self):
    # see https://github.com/jax-ml/jax/issues/553
    def fun(x):
      r = jnp.arange(x.shape[0])[x]
      return r

    jit(fun)(jnp.array([0, 1, 2], dtype=jnp.int32))  # doesn't crash

  def helper_save_tracer(self, x):
    self._saved_tracer = x
    return x

  def test_escaped_tracers_different_top_level_traces(self):
    api.jit(self.helper_save_tracer)(0.)
    with self.assertRaisesRegex(
        UnexpectedTracerError, "Encountered an unexpected tracer"):
      api.jit(lambda x: self._saved_tracer)(0.)

  def test_tree_map_rest_prefix_err(self):
    x = {"a": 1, "b": 2, "c": [1, 2], "d": 4}
    y = {"a": 1, "b": 2, "c": None, "d": {"d1": 4.1, "d2": 4.2}}
    with self.assertRaisesRegex(ValueError, "pytree structure error"):
      jax.tree.map(lambda x, y: (x, y), x, y, is_leaf=lambda x: x is None)
    with self.assertRaisesRegex(ValueError, "pytree structure error"):
      jax.tree_util.tree_map_with_path(lambda path, x, y: (x, y), x, y,
                                      is_leaf=lambda x: x is None)

  def test_escaped_tracers_cant_lift_sublevels(self):
    api.jit(self.helper_save_tracer)(0.)
    with self.assertRaisesRegex(
        UnexpectedTracerError,
        re.compile(
          "Encountered an unexpected tracer",
          re.DOTALL)):
      api.jit(lambda x: x)(self._saved_tracer)

  @unittest.skip # TODO(dougalm): rethink what this should do under stackless
  def test_escaped_tracers_tracer_from_higher_level(self):
    api.grad(self.helper_save_tracer)(0.)
    with self.assertRaises(UnexpectedTracerError):
      api.grad(lambda x: x)(self._saved_tracer)

  def test_escaped_tracers_incompatible_sublevel(self):
    def func1(x):
      api.jit(self.helper_save_tracer)(0.)
      # Use the tracer
      return x + self._saved_tracer
    with self.assertRaisesRegex(
        UnexpectedTracerError,
        re.compile("Encountered an unexpected tracer",
                   re.DOTALL)):
      api.jit(func1)(2.)

  def test_escaped_tracers_cant_lift(self):
    def func1(x):
      api.grad(self.helper_save_tracer)(0.)
      return x + self._saved_tracer
    with self.assertRaisesRegex(
        UnexpectedTracerError,
        re.compile("unexpected tracer")):
      api.grad(func1)(2.)

  def test_escaped_tracers_not_among_input_tracers(self):
    def func1(x):
      api.grad(self.helper_save_tracer)(x)
      # Use the tracer
      return x + self._saved_tracer

    msg = "Encountered an unexpected tracer"
    with self.assertRaisesRegex(
        UnexpectedTracerError, re.compile(msg, re.DOTALL)):
      api.jit(func1)(2.0)

  def test_escaped_tracer_omnistaging(self):
    count = 1

    @jit
    def f():
      nonlocal count
      count = jnp.add(count, 1)
    f()  # leaked a tracer! but currently undetected

    def f(x, c):
      jnp.add(count, 1)
      return None, None

    @jit
    def g():
      lax.scan(f, None, None, length=2)

    with self.assertRaisesRegex(UnexpectedTracerError,
                                "was created on line"):
      g()

  def test_escaped_tracer_omnistaging_top_trace(self):
    count = 1

    def f(_, __):
      nonlocal count
      count = jnp.add(count, 1)
      return None, None

    lax.scan(f, None, None, length=2)  # leaked a tracer! (of level 1!)

    with self.assertRaisesRegex(UnexpectedTracerError,
                                "was created on line"):
      # The following call will try and raise the ones array to the count tracer
      # level, which is no longer live.
      jax.jit(jnp.add)(jnp.ones(()), count)

  def test_escaped_tracer_shape_dtype(self):
    with self.assertRaisesRegex(core.UnexpectedTracerError, r"int32\[4,3\]"):
      jax.jit(self.helper_save_tracer)(jnp.ones((4, 3), dtype=jnp.int32))
      _ = self._saved_tracer+1

  def test_pmap_static_kwarg_error_message(self):
    # https://github.com/jax-ml/jax/issues/3007
    def f(a, b):
      return a + b

    g = jax.pmap(f, static_broadcasted_argnums=(1,))

    msg = (r"pmapped function has static_broadcasted_argnums=\(1,\) but was "
           r"called with only 1 positional argument. All static broadcasted "
           r"arguments must be passed positionally.")
    with self.assertRaisesRegex(ValueError, msg):
      g(jnp.ones((1, 1)), b=1)

  def test_vmap_unmapped_last(self):
    @partial(jax.vmap, out_axes=-1)
    def f(x):
      return np.zeros((2,))
    f(np.zeros((5,)))

  # TODO(jakevdp): re-enable this if possible.
  @unittest.skipIf(True, "broken by convert_element_type change.")
  def test_xla_constant_dedup(self):
    y = np.array([7, 14], dtype=np.float32)
    def f(x):
      return x + y + y

    x = np.array([1, 2], dtype=np.float32)
    hlo_lines = jax.jit(f).lower(x).as_text('hlo').split('\n')
    hlo_lines = {s.strip() for s in hlo_lines}
    self.assertIn('constant.1 = f32[2]{0} constant({7, 14})', hlo_lines)
    self.assertNotIn('constant.2 = f32[2]{0} constant({7, 14})', hlo_lines)

  def test_eval_context(self):
    @jit
    def f():
      with core.eval_context():
        assert jnp.add(1, 1) == 2

    f()  # doesn't crash

  def test_linearize_aux(self):
    def fn(x):
      return x * 2 - 3, x > 0

    f, lin_fn, aux = api.linearize(fn, 3.4, has_aux=True)
    tang = lin_fn(5.)

    self.assertAllClose(f, 3.8)
    self.assertAllClose(tang, 10.)
    self.assertEqual(aux, True)

  def test_linearize_aval_error(self):
    # https://github.com/jax-ml/jax/issues/4622
    f = lambda x: x

    # these should not error
    _, f_jvp = api.linearize(f, 1.)
    f_jvp(1.)
    _, f_jvp = api.linearize(f, np.ones(2, np.int32))
    f_jvp(np.zeros(2, float0))

    # these should error
    _, f_jvp = api.linearize(f, 1.)
    with self.assertRaisesRegex(ValueError, "tangent values inconsistent"):
      f_jvp(1)
    _, f_jvp = api.linearize(f, np.ones(2, np.int32))
    with self.assertRaisesRegex(ValueError, "tangent values inconsistent"):
      f_jvp(np.ones(2, np.int32))

  def test_grad_of_token_consuming_primitive(self):
    # https://github.com/jax-ml/jax/issues/5463
    tokentest_p = core.Primitive("tokentest")
    tokentest_p.def_impl(partial(dispatch.apply_primitive, tokentest_p))
    tokentest_p.def_abstract_eval(lambda x, y: x)
    mlir.register_lowering(tokentest_p, lambda ctx, x, y: [x])
    ad.defjvp(tokentest_p, (lambda g, x, token: x), None)

    token = jax.lax.create_token(123)
    arr = jnp.ones((3, 2))
    res, vjp_fun = jax.vjp(lambda x: tokentest_p.bind(x, token), arr)
    # Should not crash.
    vjp_fun(arr)

  def test_jit_returning_token(self):
    x = jax.jit(jax.lax.create_token)(1.0)
    self.assertIsInstance(x, core.Token)

  def test_jit_capturing_token(self):
    tok = jax.lax.create_token()
    _, y = jax.jit(lambda x: (x + 2, tok))(7)
    self.assertIsInstance(y, core.Token)

  def test_leak_checker_catches_a_jit_leak(self):
    with jax.checking_leaks():
      lst = []

      @jit
      def f(x):
        lst.append(x)
        return x

      with self.assertRaisesRegex(Exception, r"Leaked"):
        f(3)

  def test_leak_checker_catches_a_pmap_leak(self):
    with jax.checking_leaks():
      lst = []

      @jax.pmap
      def f(x):
        lst.append(x)
        return x

      with self.assertRaisesRegex(Exception, r"Leaked"):
        f(np.ones(1))

  @unittest.skip('TODO(dougalm): re-enable once we fix tests that were showing tracer leaks')
  def test_leak_checker_catches_a_grad_leak(self):
    with jax.checking_leaks():
      lst = []

      def f(x):
        lst.append(x)
        return x

      with self.assertRaisesRegex(Exception, r"Leaked trace"):
        api.grad(f)(3.)

  def test_leak_checker_avoids_false_positives(self):
    with jax.checking_leaks():
      api.vmap(lambda x: x)(np.arange(3.))  # doesn't crash

      @jit
      def f(x):
        return x
      f(3)  # doesn't crash
      api.vmap(f)(np.arange(3))  # doesn't crash
      api.grad(f)(3.)  # doesn't crash

      @jax.pmap
      def f(x):
        return x
      f(np.ones(1))  # doesn't crash
      api.vmap(f)(np.ones((1, 1)))  # doesn't crash

  def test_leak_checker_catches_a_scan_leak(self):
    with jax.checking_leaks():
      lst = []

      to_scan = lambda c, x: (lst.append(c) or jnp.sin(c), None)

      with self.assertRaisesRegex(Exception, r"Leaked trace"):
        lax.scan(to_scan, 1., np.arange(3.))

  def test_leak_checker_avoids_false_positives_scan(self):
    with jax.checking_leaks():
      to_scan = lambda c, x: (jnp.sin(c), None)
      lax.scan(to_scan, 1., np.arange(3.))  # doesn't crash

  def test_leak_checker_avoids_false_positives_scan_jvp(self):
    with jax.checking_leaks():
      to_scan = lambda c, x: (c, None)

      def f(x):
        lax.scan(to_scan, x, None, length=1)
      api.jvp(f, (3.,), (1.,))  # doesn't crash

  def test_leak_checker_avoids_false_positives_scan_vmap(self):
    with jax.checking_leaks():
      to_scan = lambda c, _: (1., None)

      @api.vmap
      def f(x):
        lax.scan(to_scan, x, None, length=1)
      f(np.arange(5.))  # doesn't crash

  def test_leak_checker_avoids_false_positives_scan_vmap_2(self):
    with jax.checking_leaks():
      to_scan = lambda c, _: (c, None)

      @api.vmap
      def f(x):
        lax.scan(to_scan, x, None, length=1)
      f(np.arange(5.))  # doesn't crash

  def test_leak_checker_avoids_false_positives_remat3_jit(self):
    with config.remat3(True), jax.checking_leaks():
      f = jax.jit(jax.remat(lambda x: x + 1))
      f(jnp.arange(3))  # doesn't crash

  def test_leak_checker_avoids_false_positives_remat3_scan_transpose(self):
    policy = jax.checkpoint_policies.save_only_these_names('block')

    def body(c, w):
      c = jax.remat(lambda h, w: h * jnp.sin(w), policy=policy)(c, w)
      return ad_checkpoint.checkpoint_name(c, 'block'), None

    def f(x, w):
      y, _ = lax.scan(body, x, w)
      return jnp.sum(y)

    with config.remat3(True), jax.checking_leaks():
      jax.grad(f)(jnp.ones(3), jnp.ones((2, 3)))  # doesn't crash

  def test_leak_checker_remat3_zero_tangent_output_stays_concrete(self):
    def f(x):
      y, aux = jax.remat(lambda x: (jnp.sin(x), lax.stop_gradient(x) * 2.0))(x)
      self.assertNotIsInstance(aux, core.Tracer)
      return y

    with config.remat3(True), jax.checking_leaks():
      jax.value_and_grad(f)(3.0)  # doesn't crash

  def test_leak_checker_remat3_linearize_zero_tangent_output(self):
    def f(x):
      y, aux = jax.remat(lambda x: (jnp.sin(x), lax.stop_gradient(x) * 2.0))(x)
      self.assertNotIsInstance(aux, core.Tracer)
      return y

    with config.remat3(True), jax.checking_leaks():
      _, f_jvp = jax.linearize(f, 3.0)
    self.assertAllClose(f_jvp(1.0), jnp.cos(3.0))

  def test_leak_checker_catches_a_sublevel_leak(self):
    with jax.checking_leaks():
      @jit
      def f(x):
        lst = []
        @jit
        def g(x):
          lst.append(x)
          return x

        x = g(x)
        return x

      msg = r'Leaked trace DynamicJaxprTrace'
      with self.assertRaisesRegex(Exception, f"{msg}"):
        f(3)

  def test_leak_checker_avoids_false_positive_custom_jvp(self):
    # see https://github.com/jax-ml/jax/issues/5636
    with jax.checking_leaks():
      @jax.custom_jvp
      def t(y):
        return y

      def t_jvp(p, t):
        pass

      t.defjvp(t_jvp)

      @jit
      def s(y):
        return t(y)
      s(3)  # doesn't crash

  def test_leak_checker_internal_error(self):
    def apply_fn(inp):
      fn = jax.checkpoint(lambda x: jax.nn.relu(1.0 * x))
      return jax.vjp(fn, inp)

    with jax.check_tracer_leaks():
      jax.jit(apply_fn)(1.0)  # don't crash

  def test_leak_checker_reference_chain(self):
    class A:
      def __init__(self, dct):
        self.dct = dct

    a = A({})
    x = jnp.arange(3)

    def sketch(x):
      def foo():
        return x
      a.dct['hi'] = [foo]
      return x

    # TODO(mattjj): full test msg below fails (harmlessly) on CI, investigate
    msg = (
        r"This VmapTracer with object id [0-9]+ was created on line:\n"
        r"  .*\n"
        r"<BatchTracer [0-9]+> is referred to by"
    )

    # msg = (
    #     r"This VmapTracer with object id [0-9]+ was created on line:\n"
    #     r"  .*\n"
    #     r"<BatchTracer [0-9]+> is referred to by <function [0-9]+> \(foo\) "
    #     r"closed-over variable x\n"
    #     r"<function [0-9]+> is referred to by <list [0-9]+>\[0\]\n"
    #     r"<list [0-9]+> is referred to by <dict [0-9]+>\['hi'\]\n"
    #     r"<dict [0-9]+> is referred to by <A [0-9]+>\.dct\n"
    # )

    with jax.check_tracer_leaks():
      with self.assertRaisesRegex(Exception, msg):
        jax.vmap(sketch)(x)

  def test_leak_checker_reports_frame_locals(self):
    from jax._src import source_info_util
    from jax._src.interpreters import partial_eval as pe

    def scope():
      trace = pe.DynamicJaxprTrace(None)
      with core.ensure_no_leaks(trace):
        sneaky = trace.new_arg(core.ShapedArray((), np.dtype('float32')),
                               source_info_util.current())
        assert sneaky is not None
        del trace

    with jax.checking_leaks():
      with self.assertRaisesRegex(
          Exception, r"local variable 'sneaky' of the frame .*scope"):
        scope()

  def test_leak_checker_catches_linearize_tracer_escape(self):
    sneaky = None
    def f(x):
      nonlocal sneaky
      sneaky = jnp.sin(x)
      return sneaky * 2.0

    with jax.checking_leaks():
      with self.assertRaisesRegex(Exception, r"Leaked trace LinearizeTrace"):
        jax.value_and_grad(f)(1.0)

  def test_why_alive_ref_chain_ending_in_frame_local(self):
    class Sentinel:
      pass

    def scope():
      s = Sentinel()
      lst = [s]
      dct = {'k': lst}
      assert dct
      return core._why_alive(set(), s)

    self.assertIn('is referred to by', scope())  # doesn't crash

  def test_traced_closure_convert(self):
    x = jnp.float32(2.)
    traced = jit(lambda y: y ** 2 * x).trace(jnp.float32(3.))
    consts, fun = traced.closure_convert()
    self.assertAllClose(fun(consts, jnp.float32(3.)), jnp.float32(18.))
    self.assertAllClose(fun([jnp.float32(10.)], jnp.float32(3.)),
                        jnp.float32(90.))
    consts2, traced2 = traced.with_consts_as_arg()
    self.assertAllClose(traced2(consts2, jnp.float32(3.)), [jnp.float32(18.)])

  def test_traced_with_consts_as_arg_cache_hit(self):
    f = lambda y: y ** 2 * jnp.float32(2.)
    _, traced1 = jit(f).trace(jnp.float32(3.)).with_consts_as_arg()
    with jtu.count_jit_tracing_cache_miss() as count:
      _, traced2 = jit(f).trace(jnp.float32(3.)).with_consts_as_arg()
    self.assertEqual(count(), 0)
    self.assertIs(traced1.jaxpr, traced2.jaxpr)

  def test_traced_effects(self):
    traced_pure = jit(lambda x: x * 2.0).trace(jnp.float32(3.0))
    self.assertEqual(traced_pure.effects, frozenset())
    self.assertIsInstance(traced_pure.effects, frozenset)

    def f_ref(x):
      r = jax.new_ref(x)
      return r[...] * 2.0
    traced_ref = jit(f_ref).trace(jnp.float32(3.0))
    self.assertIn(core.internal_mutable_array_effect, traced_ref.effects)
    self.assertIsInstance(traced_ref.effects, frozenset)

    def f_mut(r):
      r[...] = r[...] * 2.0
    ref = jax.new_ref(3.0)
    traced_mut = jit(f_mut).trace(ref)
    self.assertEqual(traced_mut.effects,
                     frozenset({state.ReadEffect(0), state.WriteEffect(0)}))
    self.assertIsInstance(traced_mut.effects, frozenset)

  def test_default_backend(self):
    first_local_device = jax.local_devices()[0]
    self.assertEqual(first_local_device.platform, jax.default_backend())

  @jtu.skip_on_devices("cpu")
  def test_default_device(self):
    system_default_devices = jnp.add(1, 1).devices()
    self.assertLen(system_default_devices, 1)
    test_device = jax.devices("cpu")[-1]

    # Sanity check creating array using system default device
    self.assertEqual(jnp.ones(1).devices(), system_default_devices)

    # Create array with default_device set
    with jax.default_device(test_device):
      # Hits cached primitive path
      self.assertEqual(jnp.ones(1).devices(), {test_device})
      # Uncached
      self.assertEqual(jnp.zeros((1, 2)).devices(), {test_device})

    # Test that we can reset to system default device
    self.assertEqual(jnp.ones(1).devices(), system_default_devices)

  def test_dunder_jax_array(self):
    # https://github.com/jax-ml/jax/pull/4725

    @partial(jax.tree_util.register_dataclass,
             data_fields=['jax_val'],
             meta_fields=[])
    class AlexArray:
      def __init__(self, jax_val):
        self.jax_val = jax_val
      def __jax_array__(self):
        return self.jax_val
      dtype = property(lambda self: self.jax_val.dtype)
      shape = property(lambda self: self.jax_val.shape)

    x = AlexArray(jnp.array([1., 2., 3.]))

    y = jax.jit(lambda x: x)(x)
    self.assertIsInstance(x, AlexArray)
    self.assertArraysEqual(jnp.asarray(x), jnp.asarray(y))

    y = jnp.sin(x)
    self.assertAllClose(y, jnp.sin(jnp.array([1., 2., 3.])))
    y = api.grad(api.jit(lambda x: jnp.sin(x).sum()))(x)
    self.assertIsInstance(y, AlexArray)
    self.assertAllClose(jnp.asarray(y), jnp.cos(jnp.array([1., 2., 3.])))

    x = AlexArray(jnp.array([[1., 2., 3.]]))
    y = jax.pmap(jnp.sin)(x)
    self.assertAllClose(y, jnp.sin(jnp.array([[1., 2., 3.]])))

    x = jnp.array(1)
    a = AlexArray(x)
    for f in [jnp.isscalar, jnp.size, jnp.shape, jnp.result_type]:
      self.assertEqual(f(x), f(a))

    x = AlexArray(jnp.array(1))
    a1 = jnp.array(x)
    self.assertAllClose(1, a1)

    a2 = jnp.array(((x, x), [x, x]))
    self.assertAllClose(np.array(((1, 1), (1, 1))), a2)

  def test_dunder_jax_array_warnings(self):
    class AlexArray:
      def __init__(self, jax_val):
        self.jax_val = jax_val
      def __jax_array__(self):
        return self.jax_val

    f = jax.jit(lambda x: x)
    a = AlexArray(jnp.arange(4))
    msg = (
        r"Triggering __jax_array__\(\) during abstractification is no longer"
        r" supported."
    )
    with self.assertRaisesRegex(ValueError, msg):
      f(a)

  @jtu.thread_unsafe_test()  # count_jit_tracing_cache_miss() isn't thread-safe
  def test_eval_shape_weak_type(self):
    # https://github.com/jax-ml/jax/issues/23302
    arr = jax.numpy.array(1)

    def f(x):
      return jax.numpy.array(x)

    with jtu.count_jit_tracing_cache_miss() as count:
      jax.eval_shape(f, 1)
      out = jax.eval_shape(f, 1)

    self.assertEqual(count(), 1)
    self.assertTrue(out.weak_type)
    self.assertEqual(out.weak_type, arr.weak_type)

  def test_dunder_jax_array_bug(self):
    @jax.tree_util.register_pytree_node_class
    class A:
      x: jax.Array

      def __init__(self, x: jax.Array):
        self.x = x

      def tree_flatten(self):
        return ((self.x,), None)

      @classmethod
      def tree_unflatten(cls, _, children):
        x, = children
        return cls(x)

      def __jax_array__(self) -> jax.Array:
        return self.x

      ndim = property(operator.attrgetter('x.ndim'))
      dtype = property(operator.attrgetter('x.dtype'))
      shape = property(operator.attrgetter('x.shape'))

    a = A(jnp.ones((3, 3)))
    jnp.asarray(a)  # don't crash

    f = jax.jit(jnp.matmul)
    f(a, a)  # don't crash

  def test_constant_handler_mro(self):
    # https://github.com/jax-ml/jax/issues/6129

    class Foo(enum.IntEnum):
      bar = 1

    @jax.pmap
    def f(_):
      return Foo.bar

    ans = f(jnp.arange(1))  # doesn't crash
    expected = jnp.arange(1) + 1
    self.assertAllClose(ans, expected, check_dtypes=False)

  @parameterized.named_parameters([
      {"testcase_name": f"{dtype.__name__}", "dtype": dtype}
      for dtype in jtu.dtypes.all])
  def test_constant_handlers(self, dtype):
    # https://github.com/jax-ml/jax/issues/9380
    @jax.jit
    def f():
      return jnp.exp(dtype(0))
    f()  # doesn't error

  def test_vmap_make_jaxpr_close_over_tracer(self):
    def run(inp):
      def f(x, y):
        return x + y
      g = lambda x: f(x, inp)
      jaxpr = jax.make_jaxpr(g)(1)
      return jax.core.eval_jaxpr(jaxpr, jaxpr.consts, 1)

    jax.vmap(run)(jnp.arange(2))  # doesn't crash

  def test_large_python_ints(self):
    with self.assertRaises(OverflowError):
      jnp.multiply(2 ** 100, 3.)

    out = lax.convert_element_type(2 ** 100, jnp.float32)  # doesn't crash
    self.assertArraysEqual(out, np.float32(2 ** 100))

  def test_dot_precision_context_manager(self):
    x = jnp.zeros((2, 2))

    with jax.default_matmul_precision(None):
      jnp.dot(x, x)  # doesn't crash
      jaxpr = jax.make_jaxpr(jnp.dot)(x, x)
    # self.assertIn('precision=None', str(jaxpr))
    self.assertIs(jaxpr.eqns[0].params['precision'], None)

    with jax.default_matmul_precision("bfloat16"):
      x @ x  # doesn't crash
      jaxpr = jax.make_jaxpr(op.matmul)(x, x)
    self.assertIn('Precision.DEFAULT', str(jaxpr))

    with jax.default_matmul_precision("tensorfloat32"):
      jnp.dot(x, x)  # doesn't crash
      jaxpr = jax.make_jaxpr(jnp.dot)(x, x)
    self.assertIn('Precision.HIGH', str(jaxpr))

    with jax.default_matmul_precision("float32"):
      jnp.dot(x, x)  # doesn't crash
      jaxpr = jax.make_jaxpr(jnp.dot)(x, x)
    self.assertIn('Precision.HIGHEST', str(jaxpr))

    dot = partial(jnp.dot, precision=lax.Precision.HIGHEST)
    with jax.default_matmul_precision("tensorfloat32"):
      dot(x, x)  # doesn't crash
      jaxpr = jax.make_jaxpr(dot)(x, x)
    self.assertIn('Precision.HIGHEST', str(jaxpr))

  def test_dot_precision_flag(self):
    x = jnp.zeros((2, 2))

    with config.default_matmul_precision("tensorfloat32"):
      jnp.dot(x, x)  # doesn't crash
      jaxpr = jax.make_jaxpr(jnp.dot)(x, x)
    self.assertIn('Precision.HIGH', str(jaxpr))

    with config.default_matmul_precision("tensorfloat32"):
      jnp.dot(x, x)  # doesn't crash
      jaxpr = jax.make_jaxpr(jnp.dot)(x, x)
    self.assertIn('Precision.HIGH', str(jaxpr))

  @jtu.thread_unsafe_test()  # Updating global configs is not thread-safe.
  def test_dot_precision_forces_retrace(self):
    num_traces = 0

    def g(x):
      nonlocal num_traces
      num_traces += 1
      return jnp.dot(x, x)
    def f_cond(x):
      return lax.cond(True, g, g, x)

    @jax.jit
    def f_jit(x):
      nonlocal num_traces
      num_traces += 1
      return jnp.dot(x, x)

    for f in [f_jit, f_cond]:
      # Use _read() to read the flag value rather than threadlocal value.
      precision = config._read("jax_default_matmul_precision")
      try:
        num_traces = 0
        x = jnp.zeros((2, 2))
        f(x)
        self.assertEqual(num_traces, 1)
        f(x)
        self.assertEqual(num_traces, 1)
        with jax.default_matmul_precision("tensorfloat32"):
          f(x)
          self.assertEqual(num_traces, 2)
          config.update("jax_default_matmul_precision", "float32")
          f(x)
          self.assertGreaterEqual(num_traces, 2)
        nt = num_traces
        f(x)
        self.assertEqual(num_traces, nt + 1)
        f(x)
        self.assertEqual(num_traces, nt + 1)
      finally:
        config.update("jax_default_matmul_precision", precision)

  def test_backward_pass_ref_dropping(self):
    refs = []

    @jax.custom_vjp
    def f(x):
      return x
    def f_fwd(x):
      return x, None
    def f_rev(_, g):
      assert len(refs) != 2 or refs[0]() is None
      zero = np.zeros(())
      refs.append(weakref.ref(zero))
      return (zero,)
    f.defvjp(f_fwd, f_rev)

    api.grad(lambda x: f(f(f(x))))(1.)

  def test_jit_inline(self):
    @api.jit(inline=False)
    def f(x):
      return x * 2

    jaxpr = api.make_jaxpr(f)(3)
    self.assertIn('jit', str(jaxpr))

    @api.jit(inline=jax.Inline.JAX_EARLY)
    def f(x):
      return x * 2

    jaxpr = api.make_jaxpr(f)(3)
    self.assertNotIn('jit', str(jaxpr))

    # inline=True means JAX_LATE, which is preserved in make_jaxpr
    @api.jit(inline=True)
    def f(x):
      return x * 2

    jaxpr = api.make_jaxpr(f)(3)
    self.assertIn('jit', str(jaxpr))

  def test_jit_inline_multistate(self):
    @api.jit(inline=jax.Inline.AUTO)
    def f(x):
      return x * 2

    jaxpr = api.make_jaxpr(f)(3)
    self.assertIn("jit", str(jaxpr))

    @api.jit(inline=jax.Inline.JAX_EARLY)
    def f(x):
      return x * 2

    jaxpr = api.make_jaxpr(f)(3)
    self.assertNotIn("jit", str(jaxpr))

    @api.jit(inline=jax.Inline.JAX_LATE)
    def f(x):
      return x * 2

    jaxpr = api.make_jaxpr(f)(3)
    self.assertIn("jit", str(jaxpr))

    @api.jit(inline=jax.Inline.XLA_EARLY)
    def f(x):
      return x * 2

    jaxpr = api.make_jaxpr(f)(3)
    self.assertIn("jit", str(jaxpr))

    @api.jit(inline=jax.Inline.XLA_LATE)
    def f(x):
      return x * 2

    jaxpr = api.make_jaxpr(f)(3)
    self.assertIn("jit", str(jaxpr))

  def test_inline_optimized_hlo(self):
    def sub(x):
      return x * 2

    get_mlir = lambda inline_mode: api.jit(
        lambda x: api.jit(sub, inline=inline_mode)(x) + 1.0
    ).lower(1.0).as_text()

    # For jax_late, we expect it to be inlined during MLIR lowering, without
    # adding the inlined function to the MLIR module.
    mlir_jax_late = get_mlir(jax.Inline.JAX_LATE)
    self.assertNotIn("call ", mlir_jax_late)
    self.assertNotIn("func.func private", mlir_jax_late)
    self.assertNotIn("sub", mlir_jax_late)

    get_hlo = lambda inline_mode: api.jit(
        lambda x: api.jit(sub, inline=inline_mode)(x) + 1.0
    ).lower(1.0).compile().as_text()

    # For jax_early, we expect it to be inlined by JAX.
    self.assertNotIn("call(", get_hlo(jax.Inline.JAX_EARLY))

    # For xla_early and xla_late, we expect it not to be inlined by Jax.
    # For xla_early, we expect XLA to inline it early.
    self.assertNotIn("call(", get_hlo(jax.Inline.XLA_EARLY))
    # For xla_late, we expect XLA to preserve the call on CPU, but it
    # will be inlined/flattened on TPU and GPU.
    if jtu.device_under_test() in ('tpu', 'gpu'):
      self.assertNotIn("call(", get_hlo(jax.Inline.XLA_LATE))
    else:
      self.assertIn("call(", get_hlo(jax.Inline.XLA_LATE))

  def test_register_lowering_inline_mode(self):
    prim = jax._src.core.Primitive("inline_mode_test")
    prim.def_abstract_eval(lambda x: x)

    def lowering(ctx, x):
      return mlir.lower_fun(lambda v: v * 2, multiple_results=False)(ctx, x)

    with self.assertRaisesRegex(ValueError, "JAX_EARLY is not supported"):
      mlir.register_lowering(prim, lowering, inline=jax.Inline.JAX_EARLY)

    def lower_and_compile(inline_mode):
      mlir.register_lowering(prim, lowering, inline=inline_mode)
      lowered = api.jit(lambda x: prim.bind(x) + 1.0).lower(1.0)
      return lowered.as_text(), lowered.compile().as_text()

    mlir_text, hlo_text = lower_and_compile(True)
    self.assertNotIn("func.func private @inline_mode_test", mlir_text)
    self.assertNotIn("call(", hlo_text)

    mlir_text, _ = lower_and_compile(False)
    self.assertIn("func.func private @inline_mode_test", mlir_text)
    self.assertNotIn("inlineable", mlir_text)

    mlir_text, hlo_text = lower_and_compile(jax.Inline.XLA_EARLY)
    self.assertIn("func.func private @inline_mode_test", mlir_text)
    self.assertIn('inlineable = "xla_early"', mlir_text)
    self.assertNotIn("call(", hlo_text)

    mlir_text, hlo_text = lower_and_compile(jax.Inline.XLA_LATE)
    self.assertIn("func.func private @inline_mode_test", mlir_text)
    self.assertIn('inlineable = "xla_late"', mlir_text)
    if jtu.device_under_test() in ('tpu', 'gpu'):
      self.assertNotIn("call(", hlo_text)
    else:
      self.assertIn("call(", hlo_text)

    # A platform-specific rule's inline setting overrides the default rule's.
    mlir.register_lowering(prim, lowering, inline=jax.Inline.XLA_EARLY)
    mlir.register_lowering(
        prim, lowering, platform=jtu.device_under_test(), inline=True
    )
    mlir_text = api.jit(lambda x: prim.bind(x) + 1.0).lower(1.0).as_text()
    self.assertNotIn("func.func private @inline_mode_test", mlir_text)

    # Conflicting inline modes across multi-platform export fall back to AUTO.
    mlir.register_lowering(
        prim, lowering, platform="cpu", inline=jax.Inline.XLA_EARLY
    )
    mlir.register_lowering(
        prim, lowering, platform="cuda", inline=jax.Inline.XLA_LATE
    )
    exported_mlir = jax.export.export(
        api.jit(lambda x: prim.bind(x) + 1.0), platforms=("cpu", "cuda")
    )(1.0).mlir_module()
    self.assertIn("func.func private @inline_mode_test", exported_mlir)
    self.assertNotIn("inlineable", exported_mlir)

  # Repro for https://github.com/jax-ml/jax/issues/7229.
  def test_compute_with_large_transfer(self):
    def f(x, delta):
      return x + jnp.asarray(delta, x.dtype)

    # A large and potentially unaligned array to trigger non-zero-copy and
    # async device array copy.
    xs = self.rng().uniform(0., 1., size=(10, 131, 111, 3)).astype(np.float32)
    for x in xs:
      delta = self.rng().uniform(-0.5, 0.5, size=())
      jitted_f = api.jit(f)
      np.testing.assert_allclose(jitted_f(x, delta), f(x, delta))

  def test_vjp_fun_jit(self):
    # test that the function returned by vjp can be returned
    # from and passed to jitted functions
    f = lambda x: 2. * x

    @jit(static_argnums=0)
    def linearize_vjp(f, x):
      _, vjp_fun = api.vjp(f, x)
      return vjp_fun

    linearized = linearize_vjp(f, 1.)
    actual = jit(lambda f, x: f(x))(linearized, 3.)
    expected = (6.,)
    self.assertEqual(actual, expected)

  def test_linearize_fun_jit(self):
    # test that the function returned by linearize can be returned
    # from and passed to jitted functions
    f = lambda x: 2. * x

    @jit(static_argnums=0)
    def linearize(f, x):
      _, jvp_fun = api.linearize(f, x)
      return jvp_fun

    linearized = linearize(f, 1.)
    actual = jit(lambda f, x: f(x))(linearized, 3.)
    expected = 6.
    self.assertEqual(actual, expected)

  def test_linear_transpose_fun_jit(self):
    # test that the function returned by linear_transpose can be returned
    # from and passed to jitted functions
    f = lambda x: 2. * x

    @jit(static_argnums=0)
    def transpose(f, x):
      return api.linear_transpose(f, x)

    transposed = transpose(f, 1.)
    actual = jit(lambda f, x: f(x))(transposed, 3.)
    expected = (6.,)
    self.assertEqual(actual, expected)

  def test_lax_real_empty(self):
    out = jax.lax.empty((2, 2), dtype=jnp.float32)
    self.assertEqual(out.shape, (2, 2))
    self.assertEqual(out.dtype, jnp.float32)

  def test_lax_empty_vmap(self):
    inp = np.arange(8, dtype=jnp.int32).reshape(4, 2)

    def f(x):
      return jax.lax.empty(x.shape, x.dtype)

    f = jax.jit(jax.vmap(f))
    result = f(inp)
    self.assertEqual(result.shape, inp.shape)

  def test_lax_empty_batching_bug(self):
    def f(x):
      out = jax.lax.empty((2,), x.dtype)
      out = out.at[0].set(1)
      return out.at[1].set(out[0] * x[0])

    x = jnp.arange(3.0)
    res = jax.hessian(f)(x)
    self.assertArraysEqual(res, np.zeros((2, 3, 3)))

  def test_leaked_tracer_issue_7613(self):
    # from https://github.com/jax-ml/jax/issues/7613
    import numpy.random as npr

    x = jnp.ones((1, 50))
    A = jnp.array(npr.randn(50, 50), dtype=x.dtype)

    @jax.jit
    def loss(A, x):
      h = jax.nn.sigmoid(A * x)
      return jnp.sum((h - x)**2)

    with jax.checking_leaks():
      _ = jax.grad(loss)(A, x)  # doesn't crash

  def test_vmap_caching(self):
    # https://github.com/jax-ml/jax/issues/7621

    f = lambda x: jnp.square(x).mean()
    jf = jax.jit(f)
    x = jax.random.uniform(jax.random.key(0), shape=(8, 4))

    with jtu.count_jit_and_pmap_lowerings() as count:  # noqa: F841
      for _ in range(5):
        jax.hessian(jf)(x).block_until_ready()

      n = count()
      # The exact number of compilations may vary depending on the number of
      # jit decorators in the function above, but it should not grow after an
      # initial warmup phase.
      for _ in range(5):
        jax.hessian(jf)(x).block_until_ready()

    self.assertEqual(count(), n)

  @jtu.thread_unsafe_test()  # Updating global configs is not thread-safe.
  def test_rank_promotion_forces_retrace(self):
    num_traces = 0

    def g(x):
      nonlocal num_traces
      num_traces += 1
      return x + x
    def f_cond(x):
      return lax.cond(True, g, g, x)

    @jax.jit
    def f_jit(x):
      nonlocal num_traces
      num_traces += 1
      return x + x

    for f in [f_jit, f_cond]:
      # Use _read() to read the flag value rather than threadlocal value.
      allow_promotion = jax.numpy_rank_promotion.get_global()
      try:
        config.update("jax_numpy_rank_promotion", "allow")
        num_traces = 0
        @jax.jit
        def f(x):
          nonlocal num_traces
          num_traces += 1
          return x + x
        x = jnp.zeros((2, 2))
        f(x)
        self.assertEqual(num_traces, 1)
        f(x)
        self.assertEqual(num_traces, 1)
        with jax.numpy_rank_promotion("warn"):
          f(x)
          self.assertEqual(num_traces, 2)
          config.update("jax_numpy_rank_promotion", "raise")
          f(x)
          self.assertGreaterEqual(num_traces, 2)
        nt = num_traces
        f(x)
        self.assertEqual(num_traces, nt)
        f(x)
        self.assertEqual(num_traces, nt)
      finally:
        config.update("jax_numpy_rank_promotion", allow_promotion)

  def test_frexp_sharded(self):
    mesh = jtu.create_mesh((1,), 'x')
    x = jax.device_put(np.ones(8), jax.NamedSharding(mesh, jax.P('x')))
    jax.jacrev(lambda x: jnp.frexp(x)[0])(x)  # doesn't crash

  def test_grad_negative_argnums(self):
    def f(x, y):
      return x.sum() * y.sum()

    x = jax.random.normal(jax.random.key(0), (16, 16))
    y = jax.random.normal(jax.random.key(1), (16, 16))
    g = jax.grad(f, argnums=-1)
    g(x, y)  # doesn't crash

  def test_jit_negative_static_argnums(self):
    @jax.jit(static_argnums=-1)
    def g(x, y):
      assert isinstance(x, jax.Array)
      assert isinstance(y, int)
      return x * y
    for i in range(3):  # Loop verifies we exercise both Python and C++ dispatch
      self.assertEqual(2 * i, g(2, i), msg=f"g(2, {i})")
      self.assertEqual(2 * i, g(2, y=i), msg=f"g(2, y={i})")
      self.assertEqual(2 * i, g(x=2, y=i), msg=f"g(x=2, y={i})")

  def test_make_jaxpr_static_argnums_order(self):
    # https://github.com/jax-ml/jax/issues/28065
    def f(a, b, c):
      x = a + c
      y = b * c
      z = x - y
      return z

    for static_argnums in [(1, 0), (0, 1)]:
      val = jax.jit(f, static_argnums=static_argnums)(1, 2, 3)
      self.assertEqual(val, -2)
      jaxpr = jax.make_jaxpr(f, static_argnums=static_argnums)(1, 2, 3)
      self.assertEqual(jaxpr.eqns[0].invars[0].val, 1)
      self.assertEqual(jaxpr.eqns[1].invars[0].val, 2)

  def test_fastpath_cache_confusion(self):
    # https://github.com/jax-ml/jax/issues/12542
    @jax.jit
    def a(x):
      return ()

    @jax.jit
    def b(x):
      return a(x)

    @jax.jit
    def g(x):
      return x, x

    @jax.jit
    def h(x):
      return g(x)

    jaxpr = jax.make_jaxpr(h)(7)
    core.eval_jaxpr(jaxpr, jaxpr.consts, 7)

    b(8)  # don't crash

  def test_fastpath_cache_confusion2(self):
    @jax.jit
    def a():  # note nullary function, still staged out though
      return ()

    @jax.jit
    def b(x):
      return a()

    @jax.jit
    def g(x):
      return x, x

    @jax.jit
    def h(x):
      return g(x)

    jaxpr = jax.make_jaxpr(h)(7)
    core.eval_jaxpr(jaxpr, jaxpr.consts, 7)

    b(8)  # don't crash

  def test_vjp_multiple_arguments_error_message(self):
    # https://github.com/jax-ml/jax/issues/13099
    def foo(x):
      return (x, x)
    _, f_vjp = jax.vjp(foo, 1.0)
    with self.assertRaisesRegex(TypeError, "applied to foo"):
      f_vjp(1.0, 1.0)

  def test_make_jaxpr_weakref(self):
    class Foo(NamedTuple):
      x: int

      def __call__(self, y):
        return self.x + y

    jax.make_jaxpr(Foo(1))(3)  # don't crash

  def test_make_jaxpr_name(self):
    def foo(x, y, z):
      return x + y + z
    jfoo = jax.make_jaxpr(foo)
    self.assertEqual(jfoo.__name__, f"make_jaxpr({foo.__name__})")
    self.assertEqual(jfoo.__qualname__, f"make_jaxpr({foo.__qualname__})")
    self.assertEqual(jfoo.__module__, "jax")

  @jtu.thread_unsafe_test()  # Concurrent cache eviction means we may retrace
  def test_inner_jit_function_retracing(self):
    # https://github.com/jax-ml/jax/issues/7155
    inner_count = outer_count = 0

    @jax.jit
    def inner_fn(state):
      nonlocal inner_count
      inner_count += 1
      return 2*state

    @jax.jit
    def outer_fn(x):
      nonlocal outer_count
      outer_count += 1
      old_x = x
      for _ in range(10):
        x = inner_fn(x)
      x = x + old_x
      return x

    state = jnp.arange(5, dtype=jnp.uint32)

    outer_fn(state)
    outer_fn(state)
    self.assertEqual(inner_count, 1)
    self.assertEqual(outer_count, 1)

    inner_fn(state)
    self.assertEqual(inner_count, 1)  # not retraced when top-level

  def test_grad_conj_symbolic_zeros(self):
    # https://github.com/jax-ml/jax/issues/15400
    f = lambda x: jax.jit(lambda x, y: (x, y))(x, jax.lax.conj(x))[0]
    out = jax.grad(f)(3.0)  # doesn't crash
    self.assertAllClose(out, 1., check_dtypes=False)

  def test_invalid_value_device_put(self):
    with self.assertRaisesRegex(ValueError, r".*Received invalid value.*"):
      jax.device_put(jnp.arange(8), 'cpu')

  def test_num_cpu_devices_called_after_initialization(self):
    jax.devices()
    with self.assertRaisesRegex(
        RuntimeError,
        "jax_num_cpu_devices config should be updated before backends are "
        "initialized"):
      config.update('jax_num_cpu_devices', 2)

  @jtu.thread_unsafe_test()  # logging is not thread-safe
  def test_clear_cache(self):
    @jax.jit
    def add(x):
      return x * 2

    inp = jnp.arange(8)

    with config.log_compiles(True):
      with self.assertLogs(level='WARNING') as cm:
        add(inp)
        jax.clear_caches()
        add(inp)
      tracing_add_count = 0
      for m in cm.output:
        if 'Finished tracing add for jit' in m:
          tracing_add_count += 1
      self.assertEqual(tracing_add_count, 2)

  @jtu.thread_unsafe_test()  # logging is not thread-safe
  def test_cache_miss_explanations_skip_internals(self):
    if is_persistent_cache_enabled():
      self.skipTest('With persistent cache, we see the cache misses')

    with config.explain_cache_misses(True):
      with self.assertNoLogs(level='WARNING'):
        for i in range(2):
          jnp.sin(jnp.arange(i + 1, dtype=np.float32))

  @jtu.thread_unsafe_test()  # logging is not thread-safe
  def test_cache_miss_explanations_first_miss(self):
    @jax.jit
    def f(x): return x
    x = jnp.float32(1.)

    expected_log_len = 1 if not is_persistent_cache_enabled() else 3
    # print on first miss, not on hit
    with config.explain_cache_misses(True):
      with self.assertLogs(level="WARNING") as cm:
        f(x)
        f(x)
    self.assertLen(cm.output, expected_log_len)
    msg = cm.output[0]
    self.assertIn("TRACING CACHE MISS", msg)
    self.assertIn("never seen function", msg)
    self.assertNotIn("explanation unavailable!", msg)

  @jtu.thread_unsafe_test()  # logging is not thread-safe
  def test_cache_miss_explanations_other_in_tree(self):
    @jax.jit
    def f(*args, **kwargs): return args[0]

    f(0., 1., y=(2., 2.1))

    with config.explain_cache_misses(True):
      with self.assertLogs(level="WARNING") as cm:
        # Same number of leaves but different trees
        f(0., (1., 1.1), y=2.)
    self.assertLen(cm.output, 1)
    msg = cm.output[0]
    self.assertIn("different input pytree", msg)
    self.assertNotIn("explanation unavailable!", msg)

  @unittest.skip('TODO(mattjj): re-enable after updating cache miss explainer')
  @jtu.thread_unsafe_test()  # logging is not thread-safe
  def test_cache_miss_explanations_other_arg_passed_as_kwarg(self):
    @jax.jit
    def f(x, y): return jnp.sin(x) + y

    f(0., 1.)

    # kwarg change
    with config.explain_cache_misses(True):
      with self.assertLogs(level="WARNING") as cm:
        f(0., y=1.)

    self.assertLen(cm.output, 1)
    msg = cm.output[0]
    self.assertIn("different number of args and kwargs, but same total number", msg)
    self.assertIn("now 1 args and kwargs with keys ['y']", msg)
    self.assertIn("before 1 args and kwargs with keys []", msg)
    self.assertNotIn("explanation unavailable!", msg)

  @unittest.skip('TODO(mattjj): re-enable after updating cache miss explainer')
  @jtu.thread_unsafe_test()  # logging is not thread-safe
  def test_cache_miss_explanations_other_static_argnums(self):
    @jax.jit(static_argnums=(0, 2))
    def f(x, y, z):
      return y

    f(1., 2., "foo")

    with config.explain_cache_misses(True):
      with self.assertLogs(level="WARNING") as cm:
        f(1., 2., "bar")
    self.assertLen(cm.output, 1)
    msg = cm.output[0]
    self.assertIn("different value of static args", msg)
    self.assertIn("now 1.0, 'bar' and before 1.0, 'foo'", msg)
    self.assertNotIn("explanation unavailable!", msg)

  @unittest.skip('TODO(mattjj): re-enable after updating cache miss explainer')
  @jtu.thread_unsafe_test()  # logging is not thread-safe
  def test_cache_miss_explanations_other_static_argnames(self):
    @jax.jit(static_argnames="foo")
    def f(*, foo):
      return 1

    f(foo="foo")

    with config.explain_cache_misses(True):
      with self.assertLogs(level="WARNING") as cm:
        f(foo="bar")
    self.assertLen(cm.output, 1)
    msg = cm.output[0]
    self.assertIn("different value of static kwargs", msg)
    self.assertIn("now {foo: 'bar'} and before {foo: 'foo'}", msg)
    self.assertNotIn('explanation unavailable!', msg)

  @jtu.thread_unsafe_test()  # logging is not thread-safe
  def test_cache_miss_explanations_other_dtype(self):
    @jax.jit
    def f(x, y): return x
    f(np.float32(0), np.float32(1))

    with config.explain_cache_misses(True):
      with self.assertLogs(level='WARNING') as cm:
        f(np.float32(0), np.int32(1))
    self.assertLen(cm.output, 1)
    msg = cm.output[0]
    self.assertIn("different input types", msg)
    self.assertIn("at y, now i32[] and before f32[]", msg)
    self.assertNotIn("explanation unavailable!", msg)

  @jtu.thread_unsafe_test()  # logging is not thread-safe
  def test_cache_miss_explanations_other_weak_type(self):
    @jax.jit
    def f(x, y): return jnp.sin(x) + y

    y = jnp.arange(4, dtype="float32")
    f(jnp.float32(0.), y)
    # weak type change (assuming no x64)
    if config.enable_x64.value:
      self.skipTest("Work only for 32 bit mode")
    with config.explain_cache_misses(True):
      with self.assertLogs(level="WARNING") as cm:
        f(0., y)
    expected_log_len = 1 if not is_persistent_cache_enabled() else 3
    self.assertLen(cm.output, expected_log_len)
    msg = cm.output[0]
    self.assertIn("different input types", msg)
    self.assertIn("at x, now f32[]{weak_type=True} and before f32[]{weak_type=False}", msg)
    self.assertIn("https://docs.jax.dev/en/latest/101/type_promotion.html#weak-types", msg)
    self.assertNotIn("explanation unavailable!", msg)

  @jtu.thread_unsafe_test()  # logging is not thread-safe
  def test_cache_miss_explanations_other_shape(self):
    @jax.jit
    def f(x, y): return jnp.sin(x) + y
    f(np.float32(0), np.arange(1, dtype=np.float32))

    with config.explain_cache_misses(True):
      with self.assertLogs(level='WARNING') as cm:
        f(np.float32(0), np.arange(2, dtype=np.float32))
    expected_log_len = 1 if not is_persistent_cache_enabled() else 3
    self.assertLen(cm.output, expected_log_len)
    msg = cm.output[0]
    self.assertIn("different input types", msg)
    self.assertIn("at y, now f32[2] and before f32[1]", msg)
    self.assertNotIn("explanation unavailable!", msg)

  @jtu.thread_unsafe_test()  # logging is not thread-safe
  def test_cache_miss_explanations_custom_vmap(self):
    # https://github.com/jax-ml/jax/issues/40110
    @jax.custom_batching.custom_vmap
    def f(a): return jnp.sin(a)

    @f.def_vmap
    def f_vmap(axis_size, in_batched, a): return jnp.sin(a), in_batched[0]

    f(jnp.ones(3, 'float32'))
    with config.explain_cache_misses(True):
      with self.assertLogs(level="WARNING") as cm:
        f(jnp.ones(7, 'float32'))
    self.assertTrue(any("different input types" in msg for msg in cm.output))
    self.assertTrue(any("at a, now f32[7] and before f32[3]" in msg
                        for msg in cm.output))

  @jtu.thread_unsafe_test()  # logging is not thread-safe
  def test_cache_miss_explanations_custom_partitioning(self):
    # https://github.com/jax-ml/jax/issues/40110
    from jax.experimental.custom_partitioning import custom_partitioning

    @custom_partitioning
    def f(x): return jnp.sin(x)

    def partition(mesh, arg_shapes, result_shape):
      raise NotImplementedError

    def infer_sharding_from_operands(mesh, arg_shapes, result_shape):
      raise NotImplementedError

    f.def_partition(partition=partition,
                    infer_sharding_from_operands=infer_sharding_from_operands,
                    sharding_rule='i -> i')

    f(jnp.ones(3, 'float32'))
    with config.explain_cache_misses(True):
      with self.assertLogs(level="WARNING") as cm:
        f(jnp.ones(7, 'float32'))
    self.assertTrue(any("at x, now f32[7] and before f32[3]" in msg
                        for msg in cm.output))

  @jtu.thread_unsafe_test()  # logging is not thread-safe
  def test_cache_miss_explanations_custom_gradient(self):
    # https://github.com/jax-ml/jax/issues/40110
    # The bwd rule must be a stable function (not a per-call closure) so that
    # the second trace of it finds the first trace's cache entry to diff.
    def rule(g): return (g,)

    @jax.custom_gradient
    def f(x):
      return jnp.sin(x), rule

    jax.vjp(f, jnp.ones(3, 'float32'))
    with config.explain_cache_misses(True):
      with self.assertLogs(level="WARNING") as cm:
        jax.vjp(f, jnp.ones(7, 'float32'))
    self.assertTrue(any("at g, now f32[7] and before f32[3]" in msg
                        for msg in cm.output))

  @jtu.thread_unsafe_test()  # logging is not thread-safe
  def test_cache_miss_explanations_closure_convert(self):
    # https://github.com/jax-ml/jax/issues/40110
    def fn(x): return x * 2.

    jax.closure_convert(fn, jnp.ones(3, 'float32'))
    with config.explain_cache_misses(True):
      with self.assertLogs(level="WARNING") as cm:
        jax.closure_convert(fn, jnp.ones(7, 'float32'))
    self.assertTrue(any("at x, now f32[7] and before f32[3]" in msg
                        for msg in cm.output))

  @jtu.thread_unsafe_test()  # logging is not thread-safe
  def test_cache_miss_explanations_linear_call(self):
    # https://github.com/jax-ml/jax/issues/40110
    def mul(r, x): return r * x
    def mul_t(r, ct): return r * ct

    jax.custom_derivatives.linear_call(mul, mul_t, jnp.ones(3, 'float32'), jnp.ones(3, 'float32'))
    with config.explain_cache_misses(True):
      with self.assertLogs(level="WARNING") as cm:
        jax.custom_derivatives.linear_call(mul, mul_t, jnp.ones(7, 'float32'),
                                           jnp.ones(7, 'float32'))
    self.assertTrue(any("now f32[7] and before f32[3]" in msg
                        for msg in cm.output))

  @jtu.thread_unsafe_test()  # logging is not thread-safe
  def test_cache_miss_explanations_compute_on(self):
    # https://github.com/jax-ml/jax/issues/40110
    from jax.experimental.compute_on import compute_on

    @compute_on(compute_type='device_host',
                out_memory_spaces=jax.memory.Space.Device)
    def f(x): return jnp.sin(x)

    f(jnp.ones(3, 'float32'))
    with config.explain_cache_misses(True):
      with self.assertLogs(level="WARNING") as cm:
        f(jnp.ones(7, 'float32'))
    self.assertTrue(any("at x, now f32[7] and before f32[3]" in msg
                        for msg in cm.output))

  @jtu.thread_unsafe_test()  # logging is not thread-safe
  def test_cache_miss_explanations_run_state(self):
    # https://github.com/jax-ml/jax/issues/40110
    from jax._src.state.discharge import run_state

    def body(refs):
      a, b = refs
      a[...] = a[...] + b[...]

    run_state(body)((jnp.ones(3), jnp.ones(3)))
    with config.explain_cache_misses(True):
      with self.assertLogs(level="WARNING") as cm:
        run_state(body)((jnp.ones(7), jnp.ones(7)))
    self.assertTrue(any("different input types" in msg for msg in cm.output))

  @jtu.thread_unsafe_test()  # logging is not thread-safe
  def test_cache_miss_explanations_run_state_reference(self):
    # https://github.com/jax-ml/jax/issues/40110
    from jax._src.state.discharge import run_state_reference

    def body(refs):
      a, b = refs
      a[...] = a[...] + b[...]

    run_state_reference(body)((jnp.ones(3), jnp.ones(3)))
    with config.explain_cache_misses(True):
      with self.assertLogs(level="WARNING") as cm:
        run_state_reference(body)((jnp.ones(7), jnp.ones(7)))
    self.assertTrue(any("different input types" in msg for msg in cm.output))

  @jtu.thread_unsafe_test()  # logging is not thread-safe
  def test_cache_miss_explanations_explain_cache_misses_kwarg_debug_info(self):
    # https://github.com/jax-ml/jax/issues/41455
    from jax._src import flattree as ft

    def f(x):
      return jnp.sin(x)

    x1 = jnp.ones(3, 'float32')
    x2 = jnp.ones(7, 'float32')
    dbg1 = api_util.debug_info("test", f, (x1,), {})
    dbg2 = api_util.debug_info("test", f, (x2,), {})
    pe.trace_to_jaxpr(f, ft.flatten_args(core.typeof(x1)), debug_info=dbg1,
                      requires_low=True)
    with config.explain_cache_misses(True):
      with self.assertLogs(level="WARNING") as cm:
        pe.trace_to_jaxpr(f, ft.flatten_args(core.typeof(x2)), debug_info=dbg2,
                          requires_low=True)
    self.assertTrue(any("at x, now f32[7] and before f32[3]" in msg
                        for msg in cm.output))

  @jtu.thread_unsafe_test()  # logging is not thread-safe
  def test_cache_miss_explanations_unknown_arg_names(self):
    from jax._src import flattree as ft

    def f(x):
      return jnp.sin(x)

    x1 = jnp.ones(3, 'float32')
    x2 = jnp.ones(7, 'float32')
    dbg1 = api_util.debug_info("test", f, (x1,), {}).with_unknown_names()
    dbg2 = api_util.debug_info("test", f, (x2,), {}).with_unknown_names()
    pe.trace_to_jaxpr(f, ft.flatten_args(core.typeof(x1)), dbg1)
    with config.explain_cache_misses(True):
      with self.assertLogs(level="WARNING") as cm:
        pe.trace_to_jaxpr(f, ft.flatten_args(core.typeof(x2)), dbg2)
    self.assertTrue(any("at flat_arg[0], now f32[7] and before f32[3]" in msg
                        for msg in cm.output))

    dbg_empty = core.DebugInfo("test", "f", ("x", ""), None)
    diff = pe.diff_types(
        dbg_empty,
        [core.typeof(x2), core.typeof(x2)],
        [core.typeof(x1), core.typeof(x1)],
    )
    self.assertIsNotNone(diff)
    _, _, explanation = diff
    self.assertIn("at x, now f32[7] and before f32[3]", explanation)
    self.assertIn("at flat_arg[1], now f32[7] and before f32[3]", explanation)

  @unittest.skip('TODO(mattjj): re-enable after updating cache miss explainer')
  @jtu.thread_unsafe_test()  # logging is not thread-safe
  def test_cache_miss_explanations_other_shape_explain_closest(self):
    @jax.jit
    def f(x): return x
    f(np.ones((1, 2), dtype=np.float32))
    f(np.ones((10, 20, 30), dtype=np.float32))
    f(np.ones((1, 2, 3), dtype=np.float32))

    with config.explain_cache_misses(True):
      with self.assertLogs(level='WARNING') as cm:
        f(np.ones((10, 2, 30), dtype=np.float32))
    expected_log_len = 1 if not is_persistent_cache_enabled() else 3
    self.assertLen(cm.output, expected_log_len)
    msg = cm.output[0]
    self.assertIn("key with different input types", msg)
    self.assertIn("at x, now f32[10,2,30] and before f32[10,20,30]", msg)
    self.assertNotIn("explanation unavailable!", msg)

  @jtu.thread_unsafe_test()  # logging is not thread-safe
  def test_cache_miss_explanations_other_tracing_config(self):
    @jax.jit
    def f(x, y): return jnp.sin(x) + y

    f(0., 1.)
    # tracing config change
    with config.explain_cache_misses(True):
      with self.assertLogs(level="WARNING") as cm:
        with jax.numpy_rank_promotion("warn"):
          with jax.default_matmul_precision("high"):
            f(0., 1.)

    msg = cm.output[0]
    self.assertIn("racing context", msg)
    self.assertIn("now warn and before", msg)
    self.assertIn("now high and before", msg)
    self.assertNotIn("explanation unavailable!", msg)

  @unittest.skip('TODO(mattjj): re-enable after updating cache miss explainer')
  @jtu.thread_unsafe_test()  # logging is not thread-safe
  def test_cache_miss_explanations_multiple_changes(self):
    @jax.jit
    def f(x): return jnp.sin(x)

    f(np.arange(4, dtype=np.float32))
    with jax.numpy_rank_promotion("warn"):
      f(np.arange(8, dtype=np.float32))

    with config.explain_cache_misses(True):
      with self.assertLogs(level='WARNING') as cm:
        # Matches call_2 in shape but not context, and call_1 in context but
        # not in shape.
        f(np.arange(8, dtype=np.float32))

    self.assertLen(cm.output, 1)
    msg = cm.output[0]
    self.assertIn("key with different input types", msg)
    self.assertIn("at x, now f32[8] and before f32[4]", msg)
    self.assertIn("key with different tracing context", msg)
    self.assertNotIn("explanation unavailable!", msg)

  @jtu.thread_unsafe_test()  # logging is not thread-safe
  def test_cache_miss_explanations_new_function_in_loop(self):
    @jax.jit
    def f(x, y):
      return jnp.sin(x) * y['hi']

    with config.explain_cache_misses(True):
      with self.assertLogs(level='WARNING') as cm:
        for _ in range(2):
          jax.jit(lambda x: 2 * x)(3)
    if is_persistent_cache_enabled():
      # number of warnings depends on the backend
      self.assertTrue(4 <= len(cm.output) <= 6)
      msg = cm.output[3]
      self.assertIn('another function defined on the same line', msg)
    else:
      self.assertLen(cm.output, 2)
      _, msg = cm.output
      self.assertIn('another function defined on the same line', msg)

  def test_cache_miss_explanations_no_source_info(self):
    # ``operator.add`` is a built-in function and does not have source info.
    with config.explain_cache_misses(True):
      jax.jit(operator.add)(42, 24)  # doesn't crash

  def test_cache_miss_explanations_are_thread_safe(self):
    @jax.jit
    def f(i):
      return jnp.sum(i)

    saw_exception: Exception | None = None

    def thread(i0):
      nonlocal saw_exception
      try:
        for i in range(i0, 100, 10):
          if saw_exception is not None:
            break
          with config.explain_cache_misses(True):
            f(jnp.zeros(i))
      except Exception as e:
        saw_exception = e
        raise

    t = [threading.Thread(target=thread, args=(i,)) for i in range(10)]
    for i in t:
      i.start()
    for i in t:
      i.join()
    self.assertIsNone(saw_exception,
                      msg=f"Unexpected exception was raised: {saw_exception}")

  @parameterized.named_parameters([
      {"testcase_name": f"{np.dtype(dtype)}", "dtype": dtype}
      for dtype in jtu.dtypes.custom_floats])
  def test_jit_custom_floats(self, dtype):
    f = lambda x: x + 1
    args_maker = lambda: [jnp.ones((), dtype=dtype)]
    self._CompileAndCheck(f, args_maker)

  def test_jvp_asarray_returns_array(self):
    # https://github.com/jax-ml/jax/issues/15676
    p, t = jax.jvp(jax.numpy.asarray, (1.,), (2.,))
    _check_instance(self, p)
    _check_instance(self, t)

  def test_scalar_conversion_errors(self):
    array_int = jnp.arange(10, dtype=int)
    scalar_float = jnp.float32(0)
    scalar_int = jnp.int32(0)
    empty_int = jnp.arange(0, dtype='int32')
    array1_float = jnp.arange(1, dtype='float32')

    assertIntError = partial(self.assertRaisesRegex, TypeError,
                             "Only integer scalar arrays can be converted to a scalar index.")
    for func in [operator.index, hex, oct]:
      assertIntError(func, array_int)
      assertIntError(func, empty_int)
      assertIntError(func, scalar_float)
      assertIntError(jax.jit(func), array_int)
      assertIntError(jax.jit(func), empty_int)
      assertIntError(jax.jit(func), scalar_float)
      self.assertRaises(TracerIntegerConversionError, jax.jit(func), scalar_int)
      _ = func(scalar_int)  # no error

    assertScalarError = partial(self.assertRaisesRegex, TypeError,
                                "Only scalar arrays can be converted to Python scalars.")
    for func in [int, float, complex]:
      assertScalarError(func, array_int)
      assertScalarError(jax.jit(func), array_int)
      self.assertRaises(ConcretizationTypeError, jax.jit(func), scalar_int)
      _ = func(scalar_int)  # no error
      assertScalarError(func, array1_float)

    assertEmptyBoolError = partial(
        self.assertRaisesRegex, ValueError,
        "The truth value of an empty array is ambiguous.")
    assertEmptyBoolError(bool, empty_int)
    assertEmptyBoolError(jax.jit(bool), empty_int)

    assertBoolError = partial(
        self.assertRaisesRegex, ValueError,
        "The truth value of an array with more than one element is ambiguous.")
    assertBoolError(bool, array_int)
    assertBoolError(jax.jit(bool), array_int)
    self.assertRaises(TracerBoolConversionError, jax.jit(bool), scalar_int)
    _ = bool(scalar_int)  # no error

  @jtu.run_on_devices('cpu')
  def test_asarray_no_copy_np(self):
    x = np.random.uniform(0, 1, (1000, 2000)).astype("float32")
    out = jnp.asarray(x)

    x_ptr = x.__array_interface__["data"][0]
    # This is because the PJRT CPU client shares memory if it is 16-byte aligned.
    if (x_ptr & 15) != 0:
      self.assertTrue(np.shares_memory(out, x))

  def test_mesh_creation_error_message(self):
    with self.assertRaisesRegex(ValueError, "ndim of its first argument"):
      jax.sharding.Mesh(jax.devices(), ("x", "y"))

  @jtu.thread_unsafe_test()  # weakref gc doesn't seem predictable
  def test_jit_boundmethod_reference_cycle(self):
    class A:
      def __init__(self):
        self._foo = jax.jit(self.foo)
      def foo(self):
        pass
    a = weakref.ref(A())
    gc.collect()
    assert a() is None

  def test_forwarding_bug(self):
    # Test for issue #20267.
    def f(x):

      @jax.jit
      def inner(a, x):
        return a, jnp.exp(x)

      return inner(0.0, x)[0]
    jax.grad(f)(1.)  # don't crash

  @parameterized.parameters((remat, *rest) for remat in [False, True]
                            for rest in it.product(range(4), repeat=3))
  @jtu.run_on_devices("cpu")
  def test_jit_forwarding_correctness(self, remat, seed, num_input_fwd, num_output_fwd):
    num_args = 3
    rng = np.random.RandomState(seed)
    in_perm = rng.permutation(num_args)
    out_perm = rng.permutation(num_args)

    @jax.jit
    def f(inputs):
      inputs = [inputs[i] for i in in_perm]
      outputs = inputs[:num_input_fwd] + [
          jnp.exp(inputs[i]) if i < num_output_fwd else jnp.sin(inputs[i])
          for i in range(num_args - num_input_fwd)]
      return [outputs[i] for i in out_perm]

    if remat:
      f = jax.remat(f)

    jtu.check_grads(f, (list(jnp.arange(float(num_args))),), order=1,
                    modes=['rev'], atol=1e-3, rtol=1e-3)

  def test_remat_of_jit_input_to_output_forwarding(self):
    # Old-remat-only: remat3 consults policies only at named values, dots, and
    # convs, so on this function (just muls) the all-True policy acts as full
    # remat, under which it saves no residuals.
    with config.remat3(False):
      @partial(jax.remat, policy=lambda *_, **__: True)
      def f(x):
        y = jnp.ones(2, 'float32')
        x = jax.jit(lambda: x * y)()
        x = jax.jit(lambda: x * y)()
        return x
      res = saved_residuals(f, jnp.float32(3.))
      self.assertLen(res, 1)

  @unittest.skip # TODO(dougalm): figure out with Matt what to do with this feature
  def test_inner_jit_forwarded_consts_stay_const(self):
    out = jax.jit(lambda: int(jax.jit(lambda x: x)(3)))()  # don't crash
    self.assertEqual(out, 3)

  def test_lowering_platform_aot(self):
    @jax.jit
    def f(x):
      return x * 2

    f.trace(jnp.arange(8)).lower(lowering_platforms=('tpu',))  # doesn't crash

  def test_no_double_dots_in_error_message(self):
    @jax.jit
    def f(x):
      return 1 if x > 0 else 0

    with self.assertRaisesRegex(TracerBoolConversionError, r"with shape bool\[\]\.[^\.]"):
      f(0)

  def test_inlined_literals_with_error(self):
    @jax.jit
    def f():
      @jax.jit(inline=True)
      def g():
        return jnp.sin(1.)
      if g() > 0:
        return 1.
      return 0.

    with self.assertRaisesRegex(TracerBoolConversionError, "Attempted boolean"):
      f()

  def test_inline_return_twice(self):
    # https://github.com/jax-ml/jax/issues/22944
    @jax.jit
    def add_one(x: int) -> int:
      return x + 1

    def add_one_and_dupe(x: int) -> tuple[int, int]:
      y = add_one(x)
      return (y, y)

    jit_add_one_dupe = jax.jit(add_one_and_dupe, inline=True)
    jax.eval_shape(jit_add_one_dupe, 0)  # don't crash

  def test_use_direct_linearize(self):

    def check_invariant_to_use_direct_linearize(f):
      with config.use_direct_linearize(False):
        ans1 = f()
      with config.use_direct_linearize(True):
        ans2 = f()

      self.assertEqual(ans1, ans2)

    def sin_of_sin(x):
      return lax.sin(jax.jit(lax.sin)(x))

    check_invariant_to_use_direct_linearize(lambda: jax.grad(sin_of_sin)(1.0))

  def test_deferred_primal_with_direct_linearize(self):
    def my_sin_lin(_is_vjp, nzs, x):
      nz, = nzs
      return (my_sin_p.bind(x, accuracy=None), nz, x, None,
              lambda x, _, t: lax.mul(t, lax.cos(x)))

    my_sin_p = core.Primitive("my_sin_p")
    my_sin_p.def_impl(lax.sin)
    my_sin_p.def_abstract_eval(lambda x: x)
    ad_internal.primitive_linearizations[my_sin_p] = my_sin_lin

    with config.use_direct_linearize(True):
      jax.grad(my_sin_p.bind)(1.0)  # doesn't crash

  def test_linear_primitives_skip_fallback_linearize_rule(self):
    def f(x):
      y = jnp.broadcast_to(jnp.sin(x), (3, x.shape[0]))
      z = jnp.concatenate([y[:, 1:], y[:, :1]], axis=1).T.reshape(-1)
      return jnp.sum(-z * jnp.cumsum(z)) + jnp.squeeze(x[None, :1])

    fallback_prims = []
    fallback = ad_internal.fallback_linearize_rule
    def recording_fallback(prim, *args, **kwargs):
      fallback_prims.append(prim.name)
      return fallback(prim, *args, **kwargs)

    x = jnp.linspace(0.1, 1.3, 5)
    with (mock.patch.object(ad_internal, 'fallback_linearize_rule',
                            recording_fallback),
          config.use_direct_linearize(True)):
      jax.grad(f)(x)
    expected_not_in = {'broadcast_in_dim', 'slice', 'concatenate', 'transpose',
                       'reshape', 'squeeze', 'neg', 'reduce_sum'}
    self.assertEmpty(expected_not_in.intersection(fallback_prims))
    jtu.check_grads(f, (x,), order=2, modes=['fwd', 'rev'])

  def test_structured_residuals_deduped_by_jit(self):
    # Structured residuals can refer to the same value in multiple tree
    # positions. The jit fwd call should return one copy of each value, then
    # re-duplicate to restore the tree structure.
    def my_sin_lin(_is_vjp, nzs, x):
      nz, = nzs
      c = lax.cos(x)
      return (my_sin_p.bind(x), nz, (), {'a': c, 'b': c},
              lambda _, sres, t: lax.mul(t, sres['b']))

    my_sin_p = core.Primitive("my_sin_p")
    my_sin_p.def_impl(lax.sin)
    my_sin_p.def_abstract_eval(lambda x: x)
    mlir.register_lowering(my_sin_p,
                           mlir.lower_fun(lax.sin, multiple_results=False))
    ad_internal.primitive_linearizations[my_sin_p] = my_sin_lin

    f = jax.jit(my_sin_p.bind)
    with config.use_direct_linearize(True):
      y, f_vjp = jax.vjp(f, 1.0)
      x_ct, = f_vjp(1.0)
      self.assertAllClose(y, jnp.sin(1.0))
      self.assertAllClose(x_ct, jnp.cos(1.0))
      leaves = jax.tree.leaves(f_vjp.structured_residuals)
      self.assertLen(leaves, 2)
      self.assertIs(leaves[0], leaves[1])

      jaxpr = jax.make_jaxpr(lambda x: jax.vjp(f, x)[1](1.0))(1.0)
      fwd_eqn = next(e for e in jaxpr.eqns if e.primitive.name == 'jit')
      self.assertLen(fwd_eqn.outvars, 2)  # primal out and one copy of cos

  def test_structured_residuals_deduped_by_scan(self):
    # Like test_structured_residuals_deduped_by_jit, but for scan: one stacked
    # copy of each residual comes out of the scan, then the tree structure is
    # restored by re-duplication.
    def my_sin_lin(_is_vjp, nzs, x):
      nz, = nzs
      c = lax.cos(x)
      return (my_sin_p.bind(x), nz, (), {'a': c, 'b': c},
              lambda _, sres, t: lax.mul(t, sres['b']))

    my_sin_p = core.Primitive("my_sin_p")
    my_sin_p.def_impl(lax.sin)
    my_sin_p.def_abstract_eval(lambda x: x)
    mlir.register_lowering(my_sin_p,
                           mlir.lower_fun(lax.sin, multiple_results=False))
    ad_internal.primitive_linearizations[my_sin_p] = my_sin_lin

    def f(xs):
      def body(c, x):
        y = my_sin_p.bind(x)
        return c + y, y * 2.
      c_out, ys = jax.lax.scan(body, 0., xs)
      return c_out + ys.sum()

    xs = jnp.arange(1., 4.)
    with config.use_direct_linearize(True):
      _, f_vjp = jax.vjp(f, xs)
      x_ct, = f_vjp(1.0)
      self.assertAllClose(x_ct, 3 * jnp.cos(xs))
      leaves = jax.tree.leaves(f_vjp.structured_residuals)
      self.assertLen(leaves, 2)
      self.assertIs(leaves[0], leaves[1])
      self.assertEqual(leaves[0].shape, xs.shape)  # stacked

      jaxpr = jax.make_jaxpr(lambda xs: jax.vjp(f, xs)[1](1.0))(xs)
      fwd_eqn = next(e for e in jaxpr.eqns if e.primitive.name == 'scan')
      self.assertLen(fwd_eqn.outvars, 3)  # carry, ys, one stacked copy of cos

  def test_structured_residuals_deduped_by_shard_map(self):
    # Like test_structured_residuals_deduped_by_jit, but for shard_map: an
    # sres leaf can forward to a primal output (with the primal's out_spec), a
    # ures output, or an earlier sres leaf.
    def my_sin_lin(_is_vjp, nzs, x):
      nz, = nzs
      c = lax.cos(x)
      return (my_sin_p.bind(x), nz, (), {'a': c, 'b': c},
              lambda _, sres, t: lax.mul(t, sres['b']))

    my_sin_p = core.Primitive("my_sin_p")
    my_sin_p.def_impl(lax.sin)
    my_sin_p.def_abstract_eval(lambda x: x)
    mlir.register_lowering(my_sin_p,
                           mlir.lower_fun(lax.sin, multiple_results=False))
    ad_internal.primitive_linearizations[my_sin_p] = my_sin_lin

    mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ('i',))
    g = jax.shard_map(my_sin_p.bind, mesh=mesh, in_specs=P('i'),
                      out_specs=P('i'))
    f = lambda xs: g(xs).sum()

    xs = jnp.arange(1., 5.)
    with config.use_direct_linearize(True):
      _, f_vjp = jax.vjp(f, xs)
      x_ct, = f_vjp(1.0)
      self.assertAllClose(x_ct, jnp.cos(xs))

      # the sres tree structure propagates out of the shard_map, with the
      # duplicated pair re-duplicated to the same object
      leaves = jax.tree.leaves(f_vjp.structured_residuals)
      self.assertLen(leaves, 2)
      self.assertIs(leaves[0], leaves[1])

      # the fwd shard_map returns the primal and one copy of cos
      jaxpr = jax.make_jaxpr(lambda x: jax.vjp(f, x)[1](1.0))(xs)
      fwd_eqn = next(e for e in jaxpr.eqns if e.primitive.name == 'shard_map')
      self.assertLen(fwd_eqn.outvars, 2)

  @parameterized.parameters(False, True)
  def test_structured_residuals_input_forwarded_by_jit(self, donate):
    # An sres leaf that is a forwarded input shouldn't be returned from the
    # jit fwd call; it's restored from the caller's argument.
    def my_sin_lin(_is_vjp, nzs, x):
      nz, = nzs
      return (my_sin_p.bind(x), nz, (), {'x': x},
              lambda _, sres, t: lax.mul(t, lax.cos(sres['x'])))

    my_sin_p = core.Primitive("my_sin_p")
    my_sin_p.def_impl(lax.sin)
    my_sin_p.def_abstract_eval(lambda x: x)
    mlir.register_lowering(my_sin_p,
                           mlir.lower_fun(lax.sin, multiple_results=False))
    ad_internal.primitive_linearizations[my_sin_p] = my_sin_lin

    c = jnp.array(1.)
    f = jax.jit(lambda x: my_sin_p.bind(x) + c,
                donate_argnums=0 if donate else None)
    with config.use_direct_linearize(True):
      _, f_vjp = jax.vjp(f, jnp.array(1.))
      x_ct, = f_vjp(1.0)
      self.assertAllClose(x_ct, jnp.cos(1.0))

      jaxpr = jax.make_jaxpr(lambda x: jax.vjp(f, x)[1](1.0))(1.0)
      fwd_eqn = next(e for e in jaxpr.eqns if e.primitive.name == 'jit')
      self.assertLen(fwd_eqn.outvars, 1)  # just the primal; x is forwarded

  def test_structured_residuals_input_forwarded_by_scan(self):
    # An sres leaf that is a forwarded xs element has stacked value equal to
    # the whole xs argument, so the scan needn't return it; it's restored from
    # the caller's argument. (Consts and carries can't be forwarded this way.)
    def my_sin_lin(_is_vjp, nzs, x):
      nz, = nzs
      return (my_sin_p.bind(x), nz, (), {'x': x},
              lambda _, sres, t: lax.mul(t, lax.cos(sres['x'])))

    my_sin_p = core.Primitive("my_sin_p")
    my_sin_p.def_impl(lax.sin)
    my_sin_p.def_abstract_eval(lambda x: x)
    mlir.register_lowering(my_sin_p,
                           mlir.lower_fun(lax.sin, multiple_results=False))
    ad_internal.primitive_linearizations[my_sin_p] = my_sin_lin

    def f(xs):
      def body(c, x):
        return c + my_sin_p.bind(x), c
      c_out, ys = jax.lax.scan(body, 0., xs)
      return c_out

    xs = jnp.arange(1., 4.)
    with config.use_direct_linearize(True):
      _, f_vjp = jax.vjp(f, xs)
      x_ct, = f_vjp(1.0)
      self.assertAllClose(x_ct, jnp.cos(xs))
      leaf, = jax.tree.leaves(f_vjp.structured_residuals)
      self.assertIs(leaf, xs)  # the xs argument itself, not a stacked copy

      jaxpr = jax.make_jaxpr(lambda x: jax.vjp(f, x)[1](1.0))(xs)
      fwd_eqn = next(e for e in jaxpr.eqns if e.primitive.name == 'scan')
      # carry out and ys only; the stacked x residual is forwarded
      self.assertLen(fwd_eqn.outvars, 2)

  def test_ensure_compile_time_eval_no_leaks(self):
    # https://github.com/jax-ml/jax/issues/25847
    with jax.ensure_compile_time_eval():
      jnp.linalg.solve(jnp.eye(3), jnp.ones(3))  # doesn't crash

  def test_returned_non_jaxtype(self):

    class TestEnum(enum.Enum):
      A = enum.auto()

    @jax.tree_util.register_dataclass
    @dataclasses.dataclass
    class TestClass3:
      test_enum_field: TestEnum = jax.tree.static()
      test_data_field: int

    def test_jax_function(test_class: TestClass3) -> TestEnum:
      return test_class.test_enum_field

    jitted_test_function = jax.jit(test_jax_function)
    with self.assertRaisesRegex(TypeError, "returned a value of type"):
      jitted_test_function(
            TestClass3(
                test_data_field=1,
                test_enum_field=TestEnum.A,
            )
        )

  def test_make_jaxpr_deduplicates_consts(self):
    # We don't promise this behavior in the public API, but we've had it for a
    # long time. This test checks we don't *unintentionally* break it.

    # We are careful to choose a type that would not be canonicalized here,
    # otherwise the jnp.array(...) calls will induce constant duplication.
    c = np.ones(3).astype(np.float32)

    def find_constants(jaxpr: core.Jaxpr):
      for j in it.chain([jaxpr], core.subjaxprs(jaxpr)):
        for eq in j.eqns:
          for inv in eq.invars:
            if isinstance(inv, core.Literal) and np.shape(inv.val):
              yield inv.val

    def uniq(lst):
      def key(a):
        if isinstance(a, literals.TypedNdArray):
          return np.asarray(a)
        else:
          return a
      return {id(key(v)): v for v in lst}.values()

    @jax.make_jaxpr
    def f():
      return jnp.array(c), jnp.sum(c), c, jnp.array(c), jnp.sum(c), c

    consts = f().consts

    self.assertLen(consts, 1)

    # TODO(mattjj,phawkins): we broke this on purpose, as it probably isn't
    # load-bearing (see above comment). If we wanted to fix it, we might share
    # the constid cache across jaxpr traces, or we might hash on const value.
    # @jax.make_jaxpr
    # def g():
    #   return jax.lax.cond(True,
    #                       lambda: (c, jnp.sum(c), c),
    #                       lambda: (c, jnp.sum(d), d))
    # consts = uniq(find_constants(g()))
    # self.assertLen(consts, 2)

  # TODO(mattjj,dougalm): this test was flakey on CI; figure out how to enable?
  # @jtu.run_on_devices('cpu')
  # def test_implicit_dce_linearize(self):
  #   def foo(x):
  #     const = np.zeros((300,))
  #     x * const
  #     r = weakref.ref(const)
  #     del const
  #     assert r() is None, "oops, the constant wasn't DCE'd"
  #     return x
  #   with config.use_direct_linearize(True):
  #     _ = jax.grad(foo)(3.)

  @jtu.run_on_devices('cpu')
  def test_implicit_dce_linearize_jaxpr(self):
    def foo(x):
      const = np.zeros((300,))
      x * const
      del const
      return x

    with config.use_direct_linearize(True):
      _, f_vjp = jax.vjp(foo, 3.)

    self.assertNotIn('mul', str(f_vjp))

  @jtu.thread_unsafe_test()  # make_user_context() is not thread-safe at the moment
  def test_user_trace_context_hooks(self):
    my_config = jax.make_user_context()

    @jax.jit
    def f(x):
      return x

    with jtu.count_jit_tracing_cache_miss() as tracing_count:
      f(1.)
      with my_config(2):
        f(1.)
      with my_config(3):
        f(1.)
        with my_config(4):
          f(1.)
    self.assertEqual(tracing_count(), 4)

  @jtu.thread_unsafe_test()  # make_user_context() is not thread-safe at the moment
  def test_user_context_global(self):
    my_config = jax.make_user_context()

    @jax.jit
    def f(x):
      return x

    prev_val = my_config.get_global()
    try:
      my_config.set_global(2)
      self.assertEqual(my_config.get_global(), 2)
    finally:
      my_config.set_global(prev_val)

  # TODO(mattjj,dougalm): re-enable if we set auto_dce=True by default
  # @jtu.run_on_devices('cpu')
  # def test_implicit_dce(self):
  #   @api.jit
  #   def foo(x):
  #     const = np.zeros((300,))
  #     r = weakref.ref(const)
  #     jnp.sin(const) + const
  #     del const
  #     assert r() is None, "oops, the constant wasn't DCE'd"
  #     return x + x
  #   foo(1.0)

  def test_dce_sink_vmap(self):
    def f(x):
      jax.lax.dce_sink(x)
      return x

    jax.vmap(f)(jnp.arange(3.))  # don't crash

  def test_dce_sink_in_custom_jvp_and_vjp(self):
    @jax.custom_jvp
    def f_jvp(x):
      jax.lax.dce_sink(x)
      return x * 2.0

    @f_jvp.defjvp
    def f_jvp_rule(primals, tangents):
      (x,) = primals
      (x_dot,) = tangents
      jax.lax.dce_sink(x)
      return f_jvp(x), x_dot * 2.0

    x = jnp.array([1.0, 2.0])
    x_dot = jnp.array([1.0, 1.0])

    # Using jax.make_jaxpr or jax.jit forces JAX to build call_jaxpr and run
    # custom_derivatives_allowed_effects type-checking.
    jaxpr = jax.make_jaxpr(f_jvp)(x)
    needle = 'CustomJVPTraced' if config.custom_jvp3.value else 'custom_jvp_call'
    self.assertIn(needle, str(jaxpr))

    # Test execution under jit
    primal_out, tangent_out = jax.jit(
        lambda v, v_dot: jax.jvp(f_jvp, (v,), (v_dot,))
    )(x, x_dot)
    self.assertAllClose(primal_out, x * 2.0)
    self.assertAllClose(tangent_out, x_dot * 2.0)

    @jax.custom_vjp
    def f_vjp(x):
      jax.lax.dce_sink(x)
      return x * 3.0

    def f_fwd(x):
      jax.lax.dce_sink(x)
      return f_vjp(x), ()

    def f_bwd(res, g):
      del res
      return (g * 3.0,)

    f_vjp.defvjp(f_fwd, f_bwd)

    # Verify reverse differentiation when staged under jit and make_jaxpr
    grad_fn = jax.jit(jax.grad(lambda v: jnp.sum(f_vjp(v))))
    _ = jax.make_jaxpr(grad_fn)(x)
    grad_val = grad_fn(x)
    self.assertAllClose(grad_val, jnp.full(2, 3.0))

  def test_sharding_attr_on_tracer_error(self):
    @jax.jit
    def f(x):
      with self.assertRaisesRegex(AttributeError, 'typeof'):
        x.sharding

    f(jnp.arange(2.))

  def test_disallowed_bf16_reductions(self):
    x = jnp.ones(3, 'bfloat16')
    jax.lax.reduce_sum(x, [0])  # allowed by default
    with jax.allow_f16_reductions(False):
      with self.assertRaisesRegex(ValueError, "not allowed"):
        jax.lax.reduce_sum(x, [0])
    x = jnp.ones((1, 3), 'bfloat16')
    with jax.allow_f16_reductions(False):
      jax.lax.reduce_sum(x, [0])  # allowed on singleton axes

  def test_vjp3_dont_want(self):
    @jax.jit
    def f(x, y):
      return x + y

    out, f_vjp = jax.vjp(f, jnp.arange(8.), jnp.arange(8.))
    out1, out2 = f_vjp.with_refs(jax.ad.DontWant(), jax.ad.DontWant()
                                 )(jnp.ones((8,)))
    self.assertIsInstance(out1, jax.ad.DidntWant)
    self.assertIsInstance(out2, jax.ad.DidntWant)

    out, f_vjp = jax.vjp(f, jnp.arange(8.), jnp.arange(8.))
    new_ref = jax.new_ref(jnp.zeros((8,)))
    out1, out2 = f_vjp.with_refs(new_ref, jax.ad.DontWant())(jnp.ones((8,)))
    self.assertIsInstance(out1, api.GradRef)
    self.assertIsInstance(out2, jax.ad.DidntWant)
    self.assertArraysEqual(new_ref[...], jnp.ones((8,)))

    out, f_vjp = jax.vjp(f, jnp.arange(8.), jnp.arange(8.))
    out1, out2 = f_vjp.with_refs(jax.ad.GradValue(), jax.ad.DontWant()
                                 )(jnp.ones((8,)))
    self.assertArraysEqual(out1, jnp.ones((8,)))
    self.assertIsInstance(out2, jax.ad.DidntWant)

  def test_vjp3_dont_want_bilinear(self):
    def f(x, y):
      return x * y
    x = y = jnp.arange(3.)
    z, f_vjp = jax.vjp(f, x, y)
    f_vjp = f_vjp.with_refs(jax.ad.DontWant(), jax.ad.GradValue())
    ones = jnp.ones_like(z)
    g = jax.jit(lambda: f_vjp(ones))
    x_grad, y_grad = g()
    self.assertEqual(x_grad, jax.ad.DidntWant())
    self.assertAllClose(y_grad, x)
    self.assertLen(g.trace().jaxpr.eqns, 1)

  def test_vjp3_with_refs_tree_errors(self):
    # wrong number of entries
    _, f_vjp = jax.vjp(lambda x, y: x * y, 1., 2.)
    with self.assertRaisesRegex(ValueError, "tree structures differ"):
      f_vjp.with_refs(jax.new_ref(0.))

    # None is an empty pytree, so it can't be used as a placeholder
    _, f_vjp = jax.vjp(lambda x, y: x * y, 1., 2.)
    with self.assertRaisesRegex(ValueError, "NoneType"):
      f_vjp.with_refs(jax.new_ref(0.), None)

  def test_vjp3_with_refs_aval_mismatch_errors(self):
    # binding a gradient ref of the wrong shape errors at bind time
    _, f_vjp = jax.vjp(lambda x: x.sum(), jnp.zeros(3))
    with self.assertRaisesRegex(ValueError, "requires a ref of type"):
      f_vjp.with_refs(jax.new_ref(jnp.zeros(4)))

    # wrong dtype too
    _, f_vjp = jax.vjp(lambda x: x.sum(), jnp.zeros(3))
    with self.assertRaisesRegex(ValueError, "requires a ref of type"):
      f_vjp.with_refs(jax.new_ref(jnp.zeros(3, 'int32')))

  def test_vjp3_ref_arg_needs_with_refs_errors(self):
    def f(x_ref):
      return x_ref[...] ** 2

    # differentiating wrt a ref-typed argument requires binding a gradient ref
    _, f_vjp = jax.vjp(f, jax.new_ref(2.))
    with self.assertRaisesRegex(ValueError, "with_refs"):
      f_vjp(1.0)

    # a GradValue entry doesn't cut it either...
    _, f_vjp = jax.vjp(f, jax.new_ref(2.))
    with self.assertRaisesRegex(ValueError, "can't be returned as a value"):
      f_vjp.with_refs(jax.ad.GradValue())

    # ...though a DontWant entry works
    _, f_vjp = jax.vjp(f, jax.new_ref(2.))
    out, = f_vjp.with_refs(jax.ad.DontWant())(1.)
    self.assertIsInstance(out, jax.ad.DidntWant)

  def test_grad_wrt_ref_arg_error(self):
    def f(x_ref):
      return x_ref[...] ** 2

    with self.assertRaisesRegex(
        TypeError, "grad cannot differentiate with respect to a Ref"):
      jax.grad(f)(jax.new_ref(2.))

    g = lambda x, y_ref: x * y_ref[...]
    with self.assertRaisesRegex(
        TypeError, "grad cannot differentiate with respect to a Ref"):
      jax.grad(g, argnums=1)(1., jax.new_ref(2.))

    with self.assertRaisesRegex(
        TypeError, "jacrev cannot differentiate with respect to a Ref"):
      jax.jacrev(f)(jax.new_ref(2.))

    # ref args not selected by argnums are plumbing, and still work
    self.assertAllClose(jax.grad(g)(3., jax.new_ref(2.)), 2.,
                        check_dtypes=False)

  def test_while_jvp_debug_info_crash(self):
    def loop_fun(x, p):
      cond = lambda val: val[0] < 3
      body = lambda val: (val[0] + 1, val[1] * p)
      _, res = jax.lax.while_loop(cond, body, (0, x))
      return jax.lax.stop_gradient(res)

    def inner_grad(p):
      return jax.grad(lambda param: loop_fun(1.0, param))(p)

    vmapped_inner_grad = jax.vmap(inner_grad)

    def outer_fun(p_vector):
      grads = vmapped_inner_grad(p_vector)
      return jnp.sum(grads)

    jax.grad(outer_fun)(jnp.array([2.0, 3.0]))  # don't crash


@jtu.with_config(jax_remat3=False)
class RematTest(jtu.JaxTestCase):

  @parameterized.named_parameters(
      {"testcase_name": f"{suffix}", "remat": remat}
      for suffix, remat in [
          ('', jax.remat),
          ('_policy', partial(jax.remat, policy=lambda *_, **__: False)),
      ])
  @jtu.thread_unsafe_test()  # monkey patches sin_p and cos_p
  def test_remat_basic(self, remat):
    @remat
    def g(x):
      return lax.sin(lax.sin(x)), 3.

    def f(x):
      x, _ = g(x)
      return x

    ans = f(2.)
    expected = np.sin(np.sin(2.))
    self.assertAllClose(ans, expected, check_dtypes=False)

    ans, f_lin = api.linearize(f, 2.)
    expected = np.sin(np.sin(2.))
    self.assertAllClose(ans, expected, check_dtypes=False)

    ans = f_lin(3.)
    expected = np.cos(np.sin(2.)) * np.cos(2.) * 3.
    self.assertAllClose(ans, expected, check_dtypes=False)

    sin_calls = []
    cos_calls = []
    sin_impl = lax.sin_p.impl
    cos_impl = lax.cos_p.impl
    try:
      lax.sin_p.def_impl(lambda x, **kwargs: sin_calls.append(1) or sin_impl(x, **kwargs))
      lax.cos_p.def_impl(lambda x, **kwargs: cos_calls.append(1) or cos_impl(x, **kwargs))
      f_lin(3.)
    finally:
      lax.sin_p.def_impl(sin_impl)
      lax.cos_p.def_impl(cos_impl)
    self.assertEqual(len(sin_calls), 1)
    self.assertEqual(len(cos_calls), 2)

  @parameterized.named_parameters(
      {"testcase_name": f"{suffix}", "remat": remat}
      for suffix, remat in [
          ('', jax.remat),
          ('_policy', partial(jax.remat, policy=lambda *_, **__: False)),
      ])
  def test_remat_freevars(self, remat):
    def f1(x):
      y = 2 * jnp.sin(x)
      z = jnp.cos(x) * jnp.sin(y)
      return z

    def f2(x):
      y = 2 * jnp.sin(x)
      z = remat(lambda x: jnp.cos(x) * jnp.sin(y))(x)
      return z

    ans, f_lin = api.linearize(f2, 2.)
    expected, f_lin_expected = api.linearize(f1, 2.)
    self.assertAllClose(ans, expected, check_dtypes=False)

    ans = f_lin(3.)
    expected = f_lin_expected(3.)
    self.assertAllClose(ans, expected, check_dtypes=False)

  @unittest.skip
  def test_remat_grad_python_control_flow_static_argnums(self):
    @partial(jax.remat, static_argnums=(0,))
    def g(x):
      with jax.ensure_compile_time_eval():
        x_pos = x > 0
      if x_pos:
        return lax.sin(x), 3.
      else:
        return lax.cos(x), 4.

    def f(x):
      x, _ = g(x)
      return x

    ans = f(2.)
    expected = np.sin(2.)
    self.assertAllClose(ans, expected, check_dtypes=False)

    ans = api.grad(f)(2.)
    expected = np.cos(2.)
    self.assertAllClose(ans, expected, check_dtypes=False)

  @unittest.skip
  def test_remat_grad_python_control_flow_unhashable_static_argnums(self):
    @partial(jax.remat, static_argnums=(0,))
    def g(x):
      x = x.val
      with jax.ensure_compile_time_eval():
        x_pos = x > 0
      if x_pos:
        return lax.sin(x), 3.
      else:
        return lax.cos(x), 4.

    def f(x):
      x, _ = g(x)
      return x

    class A:
      def __init__(self, val):
        self.val = val
      def __hash__(self):
        raise TypeError

    ans = f(A(2.))
    expected = np.sin(2.)
    self.assertAllClose(ans, expected, check_dtypes=False)

    ans = api.grad(lambda x: f(A(x)))(2.)
    expected = np.cos(2.)
    self.assertAllClose(ans, expected, check_dtypes=False)

  def test_remat_wrapped_kwarg_with_static_argnums(self):
    def f(x, is_training):
      return x * 2. if is_training else x

    @functools.wraps(f)
    def stateful_fun(*args, **kwargs):
      extra = kwargs.pop('extra', 0.)
      return f(*args, **kwargs) + extra

    rematted = jax.remat(stateful_fun, static_argnums=1)
    ans = rematted(3.0, True, extra=1.0)
    self.assertEqual(ans, 7.0)

    grad_ans = jax.grad(lambda x: rematted(x, True, extra=1.0))(3.0)
    self.assertEqual(grad_ans, 2.0)

  def test_remat_static_argnums_called_with_kwargs(self):
    @functools.partial(jax.checkpoint, static_argnums=1)
    def f(x, flag=False):
      if flag:
        x = x + 1.0
      return x

    self.assertEqual(f(5.0, False), 5.0)
    self.assertEqual(f(5.0, flag=False), 5.0)
    self.assertEqual(f(5.0, flag=True), 6.0)
    self.assertEqual(f(5.0), 5.0)
    self.assertEqual(jax.grad(lambda x: f(x, flag=True))(5.0), 1.0)

    @functools.partial(jax.jit, static_argnums=1)
    @functools.partial(jax.checkpoint, static_argnums=1)
    def f_jit(x, flag=False):
      if flag:
        x = x + 1.0
      return x

    self.assertEqual(f_jit(5.0, False), 5.0)
    self.assertEqual(f_jit(5.0, flag=False), 5.0)
    self.assertEqual(f_jit(5.0, flag=True), 6.0)
    self.assertEqual(f_jit(5.0), 5.0)

  def test_remat_static_argnames(self):
    @functools.partial(jax.checkpoint, static_argnames="flag")
    def f(x, flag=False):
      if flag:
        x = x + 2.0
      return x

    self.assertEqual(f(5.0, False), 5.0)
    self.assertEqual(f(5.0, flag=False), 5.0)
    self.assertEqual(f(5.0, flag=True), 7.0)
    self.assertEqual(f(5.0), 5.0)
    self.assertEqual(jax.grad(lambda x: f(x, flag=True))(5.0), 1.0)

  def test_remat_retracing(self):
    # This is *not* a very important behavior; remat doesn't need to provide
    # caching guarantees with the same importance as jit. But even so, in the
    # interest of not redoing tracing work (and thus make jax.remat more
    # feasible to use in eager mode), this test checks that we don't re-trace
    # the remat-decorated function.
    count = 0

    @jax.remat
    def g(x):
      nonlocal count
      count += 1
      return lax.sin(x), 3.

    def f(x):
      x, _ = g(x)
      return x

    for _ in range(10):
      y = f(2.)
      y.block_until_ready()
    self.assertEqual(count, 1)

  def test_remat_static_agnums_retracing(self):
    # This is *not* a super important behavior; remat doesn't need to provide
    # caching guarantees with the same importance as jit. But even so, in the
    # interest of not redoing tracing work (and thus make jax.remat more
    # feasible to use in eager mode), this test checks that we don't re-trace
    # the remat-decorated function *even with static_argnums*. See also the
    # above test, which doesn't check for static_argnums.
    count = 0

    @partial(jax.remat, static_argnums=(0,))
    def g(x):
      nonlocal count
      count += 1
      with jax.ensure_compile_time_eval():
        x_pos = x > 0
      if x_pos:
        return lax.sin(x), 3.
      else:
        return lax.cos(x), 4.

    def f(x):
      x, _ = g(x)
      return x

    for _ in range(10):
      y = f(2.)
      y.block_until_ready()
    self.assertEqual(count, 1)

  @parameterized.named_parameters(
      {"testcase_name": f"{suffix}", "remat": remat}
      for suffix, remat in [
          ('', jax.remat),
          ('_policy', partial(jax.remat, policy=lambda *_, **__: False)),
          ('_new', partial(jax.checkpoint, policy=lambda *_, **__: False)),
      ])
  def test_remat_jit(self, remat):
    @remat
    def g(x):
      return lax.sin(lax.sin(x))

    def f_(x):
      return g(x)
    f = api.jit(f_)

    ans = f(2.)
    expected = np.sin(np.sin(2.))
    self.assertAllClose(ans, expected, check_dtypes=False)

    ans = api.grad(f)(2.)
    expected = np.cos(np.sin(2.)) * np.cos(2.)
    self.assertAllClose(ans, expected, check_dtypes=False)

    ans = api.jit(api.grad(f_))(2.)
    expected = np.cos(np.sin(2.)) * np.cos(2.)
    self.assertAllClose(ans, expected, check_dtypes=False)

  @parameterized.named_parameters(
      {"testcase_name": f"{suffix}", "remat": remat}
      for suffix, remat in [
          ('', jax.remat),
          ('_policy', partial(jax.remat, policy=lambda *_, **__: False)),
          ('_new', partial(jax.checkpoint, policy=lambda *_, **__: False)),
      ])
  def test_remat_vmap(self, remat):
    @remat
    def g(x):
      return lax.sin(lax.sin(x))

    x = np.arange(3.)

    ans = api.vmap(g)(x)
    expected = np.sin(np.sin(x))
    self.assertAllClose(ans, expected, check_dtypes=False)

    ans = api.jacfwd(g)(x)
    expected = np.diag(np.cos(np.sin(x)) * np.cos(x))
    self.assertAllClose(ans, expected, check_dtypes=False)

    ans = api.jacrev(g)(x)
    expected = np.diag(np.cos(np.sin(x)) * np.cos(x))
    self.assertAllClose(ans, expected, check_dtypes=False)

    # Make sure that introducing constants in vmap works.
    constant_introducing_p = core.Primitive('introduce_constant')
    constant_introducing_p.def_abstract_eval(lambda x: x)
    def _constant_introducing_batcher(xs, ds):
      (x,), (d,) = xs, ds
      return (x + np.arange(x.size, dtype=x.dtype).reshape(x.shape)), d
    batching.primitive_batchers[constant_introducing_p] = _constant_introducing_batcher

    api.vmap(remat(constant_introducing_p.bind))(jnp.ones(20))

  @parameterized.named_parameters(
      {"testcase_name": f"{suffix}", "remat": remat}
      for suffix, remat in [
          ('', jax.remat),
          ('_policy', partial(jax.remat, policy=lambda *_, **__: False)),
          ('_new', partial(jax.checkpoint, policy=lambda *_, **__: False)),
      ])
  def test_remat_vmap_not_leading_dim(self, remat):
    @remat
    def g(x):
      return lax.sin(lax.sin(x))

    x = np.arange(3 * 5.).reshape(3, 5)

    ans = api.vmap(g, 1, 0)(x)
    expected = np.sin(np.sin(x)).T
    self.assertAllClose(ans, expected, check_dtypes=False)

  @parameterized.named_parameters(
      {"testcase_name": f"{suffix}", "remat": remat}
      for suffix, remat in [
          ('', jax.remat),
          ('_policy', partial(jax.remat, policy=lambda *_, **__: False)),
          ('_new', partial(jax.checkpoint, policy=lambda *_, **__: False)),
      ])
  def test_remat_higher_order_autodiff(self, remat):
    def f(x):
      return lax.cos(lax.sin(x))
    g = remat(f)

    ans = api.grad(api.grad(g))(3.)
    expected = api.grad(api.grad(f))(3.)
    self.assertAllClose(ans, expected, check_dtypes=False)

  @parameterized.named_parameters(
      {"testcase_name": name, "f": f}
      for name, f in [
          ('basic', lambda x: jnp.sin(jnp.sin(x))),
          ('cond', lambda x: lax.cond(x > 0, jnp.sin, jnp.cos, x)),
      ])
  def test_remat_higher_order_ad_preserves_remat_primitive(self, f):
    g = jax.remat(f)
    self.assertAllClose(api.grad(api.grad(g))(0.3),
                        api.grad(api.grad(f))(0.3), check_dtypes=False)
    jaxpr_text = str(jax.make_jaxpr(api.grad(api.grad(g)))(0.3))
    needle = 'RematTraced' if config.remat3.value else 'remat2'
    self.assertIn(needle, jaxpr_text)

  @parameterized.named_parameters(
      {"testcase_name": f"{suffix}", "remat": remat}
      for suffix, remat in [
          ('', jax.remat),
          ('_new', jax.checkpoint),
      ])
  def test_remat_scan(self, remat):
    to_scan = lambda c, x: (jnp.sin(c), None)

    def f_noremat(x):
      y, _ = lax.scan(to_scan, x, np.arange(3.))
      return y

    def f_yesremat(x):
      y, _ = lax.scan(remat(to_scan), x, np.arange(3.))
      return y

    ans = f_yesremat(4.)
    expected = f_noremat(4.)
    self.assertAllClose(ans, expected, check_dtypes=False)

    ans = api.grad(f_yesremat)(4.)
    expected = api.grad(f_noremat)(4.)
    self.assertAllClose(ans, expected, check_dtypes=False)

    jaxpr = api.make_jaxpr(api.linearize(f_yesremat, 4.)[1])(1.)
    scan_eqn, = jaxpr.eqns
    self.assertIn(' cos ', str(scan_eqn.params['jaxpr']))

    jaxpr = api.make_jaxpr(api.vjp(f_yesremat, 4.)[1])(1.)
    scan_eqn, = jaxpr.eqns
    self.assertIn(' cos ', str(scan_eqn.params['jaxpr']))

  @parameterized.named_parameters(
      {"testcase_name": f"{suffix}", "remat": remat}
      for suffix, remat in [
          ('', jax.remat),
          ('_policy', partial(jax.remat, policy=lambda *_, **__: False)),
          ('_new', partial(jax.checkpoint, policy=lambda *_, **__: False)),
      ])
  @jtu.thread_unsafe_test()  # monkey patches sin_p
  def test_remat_no_redundant_flops(self, remat):
    # see https://github.com/jax-ml/jax/pull/1749#issuecomment-558267584

    @api.jit
    def g(x):
      return f(2., x)

    @remat
    def f(x, y):
      return jnp.sin(x) * y

    # We swap out sin_p's impl rule to count how many times it's invoked
    called = []
    sin_impl = lax.sin_p.impl
    try:
      lax.sin_p.def_impl(lambda x, **kwargs: called.append(1) or sin_impl(x, **kwargs))
      api.grad(g)(3.)
    finally:
      lax.sin_p.def_impl(sin_impl)
    num_calls = len(called)
    self.assertLessEqual(num_calls, 1)

  @parameterized.named_parameters(
      {"testcase_name": f"{suffix}", "remat": remat}
      for suffix, remat in [
          ('', jax.remat),
          ('_policy', partial(jax.remat, policy=lambda *_, **__: False)),
          ('_new', partial(jax.checkpoint, policy=lambda *_, **__: False)),
      ])
  def test_remat_binomial_checkpointing(self, remat):
    def binom_checkpoint(funs):
      if len(funs) == 1:
        return funs[0]
      else:
        f1 = binom_checkpoint(funs[:len(funs)//2])
        f2 = binom_checkpoint(funs[len(funs)//2:])
        return remat(lambda x: f1(f2(x)))

    f1 = binom_checkpoint([jnp.sin, jnp.sin, jnp.sin, jnp.sin])
    f2 = lambda x: jnp.sin(jnp.sin(jnp.sin(jnp.sin(x))))
    x = 4.
    self.assertAllClose(f1(x), f2(x), check_dtypes=False)
    self.assertAllClose(api.grad(f1)(x), api.grad(f2)(x), check_dtypes=False)

  @parameterized.named_parameters(
      {"testcase_name": f"{suffix}", "remat": remat}
      for suffix, remat in [
          ('', jax.remat),
          ('_new', jax.checkpoint),
      ])
  def test_remat_symbolic_zeros(self, remat):
    # code from https://github.com/jax-ml/jax/issues/1907

    key = jax.random.key(0)
    key, split = jax.random.split(key)
    n = 5

    def func(D0):
      def shift(R, dR, **unused_kwargs):
        return R + dR

      def apply_fn(R):
        return D0 * R

      Rinit = jax.random.uniform(split, (n,3), minval=0.0, maxval=5.0,
                                 dtype=jnp.float32)

      def move(R,i):
        F = apply_fn(R)
        return shift(R, 0.001 * F), jnp.array([0.])

      move = remat(move)
      R, temp = lax.scan(move, Rinit, jnp.arange(2))
      return R[0, 0]

    api.grad(func)(5.0)  # doesn't crash

  @parameterized.named_parameters(
      {"testcase_name": f"{suffix}", "remat": remat}
      for suffix, remat in [
          ('', jax.remat),
          ('_policy', partial(jax.remat, policy=lambda *_, **__: False)),
          ('_new', partial(jax.checkpoint, policy=lambda *_, **__: False)),
      ])
  def test_remat_jit2(self, remat):
    @api.jit
    def f(x):
      y = 2 * x

      @remat
      def g():
        return y

      return g()

    self.assertAllClose(f(3), 6, check_dtypes=False)

  @parameterized.named_parameters(
      {"testcase_name": f"{suffix}", "remat": remat}
      for suffix, remat in [
          ('', jax.remat),
          ('_new', jax.checkpoint),
      ])
  def test_remat_nontrivial_env(self, remat):
    # simplified from https://github.com/jax-ml/jax/issues/2030

    @remat
    def foo(state, dt=0.5, c=1):
      u, u_t = state
      u_tt = c**2 * u
      u_t = u_t + u_tt * dt
      return (u, u_t)

    @api.jit(static_argnums=(1,))
    def _multi_step(state, count, dt, c):
      f = lambda s, _: (foo(s, dt, c), _)
      return lax.scan(f, state, None, count)

    def multi_step(state, count, dt=1/jnp.sqrt(2), c=1):
      return _multi_step(state, count, dt, c)

    def loss(u0, target, steps, dt=1/jnp.sqrt(2), c=1):
      init = (u0, jnp.zeros_like(u0))
      (uf, _), _ = multi_step(init, steps, dt, c)
      return ((uf - target) ** 2).mean()

    target = jnp.zeros((128, 128))
    u0 = jnp.ones_like(target)
    loss(u0, target, 10)  # doesn't crash

  @parameterized.named_parameters(
      {"testcase_name": f"{suffix}", "remat": remat}
      for suffix, remat in [
          ('', jax.remat),
          ('_policy', partial(jax.remat, policy=lambda *_, **__: False)),
          ('_new', partial(jax.checkpoint, policy=lambda *_, **__: False)),
      ])
  def test_remat_jit3(self, remat):
    # https://github.com/jax-ml/jax/issues/2180
    def f(w, x):
      a = jnp.dot(x, w)
      b = jnp.einsum("btd,bTd->btT", a, a)
      c = jnp.einsum("btT,btd->btd", b, a)
      return jnp.sum(c)

    w = jnp.ones([1, 1])
    x = jnp.ones([1, 1, 1])
    f = remat(f)
    api.grad(f)(w, x)  # doesn't crash

    @api.jit
    def mul(a, b):
      return a * b

    def f(w, x):
      a = mul(w, x)
      b = mul(a, a)
      return b

    w = 1.
    x = 1.
    f = remat(f)
    api.grad(f)(w, x)  # doesn't crash

  @parameterized.named_parameters(
      {"testcase_name": f"{suffix}", "remat": remat}
      for suffix, remat in [
          ('', jax.remat),
          ('_new', jax.checkpoint),
      ])
  def test_remat_scan2(self, remat):
    # https://github.com/jax-ml/jax/issues/1963

    def scan_bug(x0):
      f = lambda x, _: (x + 1, None)
      def scanned_f(x, _):
        return lax.scan(f, x, xs=None, length=1)[0], None
      x, _ = remat(scanned_f)(x0, None)
      return x

    jax.grad(scan_bug)(1.0)  # doesn't crash

  def test_remat_jit_static_argnum_omnistaging(self):
    # https://github.com/jax-ml/jax/issues/2833
    # NOTE(mattjj): after #3370, this test doesn't actually call remat...
    def named_call(f):
      def named_f(*args):
        my_f = lambda: (f(*args),)
        dbg = api_util.debug_info("test_remat", my_f, (), {})
        jaxpr, _ = pe.trace_to_jaxpr_nocache(my_f, ft.flatten_args(), dbg)
        jaxpr, consts = pe.separate_consts(jaxpr)
        out, = core.eval_jaxpr_p.bind(*consts, call_jaxpr=jaxpr)
        return out
      return named_f

    def f(a_bool, y):
      if a_bool:
        return y + 1
      else:
        return y

    api.jit(named_call(f), static_argnums=0)(True, 1)  # no crash

  def test_remat_eval_counter(self):
    # https://github.com/jax-ml/jax/issues/2737
    add_one_p = core.Primitive('add_one')
    add_one = add_one_p.bind

    num_evals = 0

    @contextmanager
    def assertEvals(n):
      start = num_evals
      yield
      assert num_evals - start == n

    def add_one_impl(x):
      nonlocal num_evals
      num_evals += 1
      return x + 1
    add_one_p.def_impl(add_one_impl)

    def add_one_jvp(pin, tin):
      pout = add_one(pin[0])
      return pout, pout * tin[0]
    ad.primitive_jvps[add_one_p] = add_one_jvp

    add_one_p.def_abstract_eval(lambda x: x)

    v = np.zeros((1,))

    f = jax.remat(add_one)
    g = jax.remat(lambda x: add_one(f(x)))

    # 2 calls needed to evaluate g
    with assertEvals(2):
      _, vjp = jax.vjp(g, v)
    # 2 calls made while transposing g, 1 call made while transposing f
    with assertEvals(3):
      vjp(v)

    @jax_util.curry
    def call(f, *args):
      my_f = lambda *args: [f(*args)]
      dbg = api_util.debug_info("test_remat", my_f, args, {})
      jaxpr, _ = pe.trace_to_jaxpr_nocache(
          my_f, ft.flatten_args(*(core.typeof(x) for x in args)), dbg)
      jaxpr, consts = pe.separate_consts(jaxpr)
      return core.eval_jaxpr_p.bind(*consts, *args, call_jaxpr=jaxpr)[0]

    f = call(add_one)
    g = jax.remat(lambda x: add_one(f(x)))

    # 2 calls needed to evaluate g
    with assertEvals(2):
      _, vjp = jax.vjp(g, v)
    # 2 calls made while transposing g, no reevaluation for transposition of f
    with assertEvals(2):
      vjp(v)

  def test_remat_recursive_checkpoint_recompute_counts(self):
    add_one_p = core.Primitive('add_one')
    num_evals = 0

    def add_one_impl(x):
      nonlocal num_evals
      num_evals += 1
      return x + 1
    add_one_p.def_impl(add_one_impl)
    add_one_p.def_abstract_eval(lambda x: x)

    def add_one_jvp(pin, tin):
      pout = add_one_p.bind(pin[0])
      return pout, pout * tin[0]
    ad.primitive_jvps[add_one_p] = add_one_jvp

    def recursive_checkpoint(funs):
      if len(funs) == 1:
        return funs[0]
      elif len(funs) == 2:
        f1, f2 = funs
        return lambda x: f1(f2(x))
      else:
        f1 = recursive_checkpoint(funs[:len(funs)//2])
        f2 = recursive_checkpoint(funs[len(funs)//2:])
        return lambda x: f1(jax.checkpoint(f2)(x))

    for n, expected_bwd_evals in [(4, 2), (8, 8), (16, 24)]:
      f = recursive_checkpoint([add_one_p.bind] * n)
      num_evals = 0
      _, vjp = jax.vjp(f, np.ones(()))
      self.assertEqual(num_evals, n)
      num_evals = 0
      vjp(np.ones(()))
      self.assertEqual(num_evals, expected_bwd_evals)

  @parameterized.named_parameters(
      {"testcase_name": f"{suffix}", "remat": remat}
      for suffix, remat in [
          ('', jax.remat),
          ('_policy', partial(jax.remat, policy=lambda *_, **__: False)),
          ('_new', partial(jax.checkpoint, policy=lambda *_, **__: False)),
      ])
  def test_escaped_tracer_remat(self, remat):
    # b/169779185
    def f():
      seq = [jnp.zeros([])]
      def g():
        seq[0] += 1  # this is line 7 btw
        return seq[0]

      remat(g)()
      remat(lambda: g())()  # lambda defeats caching

    with self.assertRaisesRegex(UnexpectedTracerError, "global state"):
      api.jit(f)()

  @parameterized.named_parameters(
      {"testcase_name": f"{suffix}", "remat": remat}
      for suffix, remat in [
          ('', jax.remat),
          ('_policy', partial(jax.remat, policy=lambda *_, **__: False)),
          ('_new', partial(jax.checkpoint, policy=lambda *_, **__: False)),
      ])
  def test_no_cse_widget_on_primals(self, remat):
    @remat
    def g(x):
      return lax.sin(lax.sin(x)), 3.

    def f(x):
      x, _ = g(x)
      return x

    text = jax.jit(f).lower(2.).as_text('hlo')
    self.assertNotIn('while', text)
    self.assertNotIn('conditional', text)
    self.assertNotIn('opt-barrier', text)

    text = jax.jit(grad(f)).lower(2.).as_text('hlo')
    self.assertTrue('while' in text or 'conditional' in text
                    or 'opt-barrier' in text)

  @parameterized.named_parameters(
      {"testcase_name": f"{suffix}", "remat": remat}
      for suffix, remat in [
          ('', jax.remat),
          ('_new', jax.checkpoint),
      ])
  def test_no_cse_widget_with_prevent_cse_false(self, remat):
    @partial(remat, prevent_cse=False)
    def g(x):
      return lax.sin(lax.sin(x)), 3.

    def f(x):
      x, _ = g(x)
      return x

    text = jax.jit(f).lower(2.).as_text('hlo')
    self.assertNotIn('while', text)
    self.assertNotIn('conditional', text)

    text = jax.jit(grad(f)).lower(2.).as_text('hlo')
    self.assertNotIn('while', text)
    self.assertNotIn('conditional', text)

  @parameterized.named_parameters(
      {"testcase_name": f"_{policy_name}_{remat_name}", "remat": remat,
       "policy": policy, "in_jaxpr2": in_jaxpr2, "not_in_jaxpr2": not_in_jaxpr2}
      for remat_name, remat in [
          ('new_remat', jax.checkpoint),
      ]
      for policy_name, policy, in_jaxpr2, not_in_jaxpr2 in [
          ('save_anything', jax.checkpoint_policies.everything_saveable, [], [' sin ', ' cos ']),
          ('save_nothing',  None, [' sin ', ' cos '], []),
          ('save_sin',  jax.checkpoint_policies.save_only_these_names('sin'), [' cos '], [' sin ']),
      ])
  def test_remat_custom_policy(self, remat, policy, in_jaxpr2, not_in_jaxpr2):
    sin = lambda x: checkpoint_name(jnp.sin(x), 'sin')
    for square in [lambda x: x * x, api.jit(lambda x: x * x)]:
      f = remat(lambda x: sin(square(sin(x))), policy=policy)
      y, f_lin = api.linearize(f, 1.)
      ydot = f_lin(2.)
      jaxpr_text = str(f_lin.func.args[0])
      for substr in in_jaxpr2:
        self.assertIn(substr, jaxpr_text)
      for substr in not_in_jaxpr2:
        self.assertNotIn(substr, jaxpr_text)
      y_expected, ydot_expected = api.jvp(lambda x: sin(square(sin(x))),
                                          [1.], [2.])
      self.assertAllClose(y, y_expected)
      self.assertAllClose(ydot, ydot_expected)
      jtu.check_grads(f, (3.,), order=2, modes=['fwd', 'rev'])

  def test_remat_custom_policy_save_cos(self):
    save_cos = lambda prim, *_, **__: str(prim) == 'cos'
    f = jax.remat(lambda x: jnp.sin(jnp.sin(x)),  # different function
                  policy=save_cos)
    _, f_lin = api.linearize(f, 1.)
    jaxpr_text = str(f_lin.func.args[0])
    self.assertNotIn(' sin ', jaxpr_text)
    self.assertNotIn(' cos ', jaxpr_text)
    jtu.check_grads(f, (3.,), order=2, modes=['fwd', 'rev'])

  @parameterized.named_parameters(
      {"testcase_name": f"_{remat_name}", "remat": remat}
      for remat_name, remat in [
          ('old_remat', jax.remat),
          ('new_remat', jax.checkpoint),
      ])
  def test_remat_checkpoint_dots(self, remat):
    @partial(remat, policy=jax.checkpoint_policies.checkpoint_dots)
    def f(x):
      x = jnp.dot(x, x, precision=lax.Precision.HIGHEST)
      x = jnp.sin(x)
      x = jnp.dot(x, x, precision=lax.Precision.HIGHEST)
      x = jnp.sin(x)
      x = jnp.dot(x, x, precision=lax.Precision.HIGHEST)
      x = jnp.sin(x)
      return x

    _, f_lin = api.linearize(f, jnp.ones((2, 2)))
    jaxpr_text = str(f_lin.func.args[0])
    self.assertEqual(jaxpr_text.count(' sin '), 2)
    self.assertEqual(jaxpr_text.count(' dot_'), 6)
    jtu.check_grads(f, (jnp.ones((2, 2)),), order=2, modes=['fwd', 'rev'])

  @parameterized.named_parameters(
      {"testcase_name": f"_{remat_name}", "remat": remat}
      for remat_name, remat in [
          ('old_remat', jax.remat),
          ('new_remat', jax.checkpoint),
      ])
  def test_remat_checkpoint_dots_with_no_batch_dims(self, remat):
    @partial(remat, policy=jax.checkpoint_policies.checkpoint_dots_with_no_batch_dims)
    def f(x):
      x = jnp.einsum('ij,jk->ik', x, x, precision=lax.Precision.HIGHEST)
      x = jnp.sin(x)
      x = jnp.einsum('ij,jk->ik', x, x, precision=lax.Precision.HIGHEST)
      x = jnp.sin(x)
      x = jnp.einsum('ij,jk->ik', x, x, precision=lax.Precision.HIGHEST)
      x = jnp.sin(x)
      return x

    _, f_lin = api.linearize(f, jnp.ones((2, 2)))
    jaxpr_text = str(f_lin.func.args[0])
    self.assertEqual(jaxpr_text.count(' sin '), 2)
    self.assertEqual(jaxpr_text.count(' dot_general'), 6)
    jtu.check_grads(f, (jnp.ones((2, 2)),), order=2, modes=['fwd', 'rev'])

  @parameterized.named_parameters(
      {"testcase_name": f"_{remat_name}", "remat": remat}
      for remat_name, remat in [
          ('old_remat', jax.remat),
          ('new_remat', jax.checkpoint),
      ])
  def test_remat_checkpoint_dots_with_no_batch_dims2(self, remat):
    @partial(remat, policy=jax.checkpoint_policies.checkpoint_dots_with_no_batch_dims)
    def f(x):
      x = jnp.einsum('nij,njk->nik', x, x, precision=lax.Precision.HIGHEST)
      x = jnp.sin(x)
      x = jnp.einsum('nij,njk->nik', x, x, precision=lax.Precision.HIGHEST)
      x = jnp.sin(x)
      x = jnp.einsum('nij,njk->nik', x, x, precision=lax.Precision.HIGHEST)
      x = jnp.sin(x)
      return x

    _, f_lin = api.linearize(f, jnp.ones((3, 2, 2)))
    jaxpr_text = str(f_lin.func.args[0])
    self.assertEqual(jaxpr_text.count(' sin '), 2)
    self.assertEqual(jaxpr_text.count(' dot_general'), 9)
    jtu.check_grads(f, (jnp.ones((3, 2, 2)),), order=2, modes=['fwd', 'rev'])

  def _conv_chain(self):
    def conv(x, k):
      return lax.conv_general_dilated(
          x, k, (1, 1), 'SAME', dimension_numbers=('NHWC', 'HWIO', 'NHWC'),
          precision=lax.Precision.HIGHEST)

    def f(x, k):
      x = jnp.sin(conv(x, k))
      x = jnp.sin(conv(x, k))
      return jnp.sum(x)

    return f, jnp.ones((1, 4, 4, 2)), 0.1 * jnp.ones((3, 3, 2, 2))

  def test_remat_checkpoint_dots_saves_convs(self):
    f, x, k = self._conv_chain()
    g = jax.checkpoint(f, policy=jax.checkpoint_policies.dots_saveable)
    res = saved_residuals(g, x, k)
    self.assertEqual(
        sum('conv_general_dilated' in desc for _, desc in res), 2)
    jtu.check_grads(g, (x, k), order=2, modes=['fwd', 'rev'])

  def test_remat_checkpoint_dots_with_no_batch_dims_skips_convs(self):
    f, x, k = self._conv_chain()
    g = jax.checkpoint(
        f, policy=jax.checkpoint_policies.dots_with_no_batch_dims_saveable)
    res = saved_residuals(g, x, k)
    self.assertEqual(
        sum('conv_general_dilated' in desc for _, desc in res), 0)
    jtu.check_grads(g, (x, k), order=2, modes=['fwd', 'rev'])

  def test_remat_offload_convs(self):
    f, x, k = self._conv_chain()

    def policy(prim, *_, **__):
      if prim is lax.conv_general_dilated_p:
        return jax.ad_checkpoint.Offloadable(src='device', dst='pinned_host')
      return jax.ad_checkpoint.Recompute

    g = jax.checkpoint(f, policy=policy)
    res = saved_residuals(g, x, k)
    host_res = [aval for aval, _ in res
                if aval.memory_space == core.MemorySpace.Host]
    self.assertLen(host_res, 2)
    self.assertAllClose(jax.grad(g, argnums=(0, 1))(x, k),
                        jax.grad(f, argnums=(0, 1))(x, k))

  @parameterized.named_parameters(
      {"testcase_name": f"_{remat_name}", "remat": remat}
      for remat_name, remat in [
          ('old_remat', jax.remat),
      ])
  def test_remat_checkpoint_dots_jit(self, remat):
    @api.jit
    @partial(remat, policy=jax.checkpoint_policies.checkpoint_dots)
    def f(x):
      x = jnp.dot(x, x, precision=lax.Precision.HIGHEST)
      x = jnp.sin(x * 1e-3)
      x = jnp.dot(x, x, precision=lax.Precision.HIGHEST)
      x = jnp.sin(x * 1e-3)
      x = jnp.dot(x, x, precision=lax.Precision.HIGHEST)
      x = jnp.sin(x * 1e-3)
      return x

    _, f_lin = api.linearize(f, jnp.ones((2, 2)))
    jaxpr_text = str(f_lin.func.args[0])
    self.assertEqual(jaxpr_text.count(' sin '), 2)
    self.assertEqual(jaxpr_text.count(' dot_'), 6)
    jtu.check_grads(f, (jnp.ones((2, 2)),), order=2, modes=['fwd', 'rev'])

  def test_remat_checkpoint_dots_inside_scan(self):
    x = jnp.ones((5,))

    def f(W):
      @partial(jax.remat, policy=jax.checkpoint_policies.checkpoint_dots)
      def f(x):
        x = jnp.sin(jnp.dot(x, W, precision=lax.Precision.HIGHEST))
        x = jnp.sin(jnp.dot(x, W, precision=lax.Precision.HIGHEST))
        x = jnp.sin(jnp.dot(x, W, precision=lax.Precision.HIGHEST))
        return x

      def body(x, _): return f(x), None
      return lax.scan(body, x, None, length=2)[0]

    y, f_vjp = api.vjp(f, jnp.ones((5, 5)))
    jaxpr_text = str(jax.make_jaxpr(f_vjp)(y))

    # Two sine calls in the backward pass because while we don't save sines
    # within the (rematted) body function, we can save the scan carry, which
    # effectively saves one sine. Three cosines for the Jacobian coefficients.
    self.assertEqual(jaxpr_text.count(' sin '), 2)
    self.assertEqual(jaxpr_text.count(' cos '), 3)
    # Six calls to dot_general in the backward pass because we save the primal
    # matmuls and only compure the backward pass ones (two for each primal one).
    self.assertEqual(jaxpr_text.count(' dot_'), 6)

    jtu.check_grads(api.jit(f), (jnp.ones((5, 5)),), order=2,
                    modes=['fwd', 'rev'])

  def test_remat_custom_jvp_policy(self):
    @jax.custom_jvp
    def sin(x):
      return jnp.sin(x)
    def sin_jvp(primals, tangents):
      x, = primals
      g, = tangents
      return sin(x), jnp.cos(x) * g
    sin.defjvp(sin_jvp)

    @partial(jax.remat, policy=jax.checkpoint_policies.checkpoint_dots)
    def f(x):
      x = jnp.dot(x, x, precision=lax.Precision.HIGHEST)
      x = sin(x * 1e-3)
      x = jnp.dot(x, x, precision=lax.Precision.HIGHEST)
      x = sin(x * 1e-3)
      x = jnp.dot(x, x, precision=lax.Precision.HIGHEST)
      x = sin(x * 1e-3)
      return x

    jtu.check_grads(f, (3.,), order=2, modes=['fwd', 'rev'])

    def g(x):
      return lax.scan(lambda x, _: (f(x), None), x, None, length=2)[0]
    jtu.check_grads(g, (3.,), order=2, modes=['fwd', 'rev'])

  def test_remat_custom_vjp_policy(self):
    @jax.custom_vjp
    def sin(x):
      return jnp.sin(x)
    def sin_fwd(x):
      return sin(x), x
    def sin_bwd(x, y_bar):
      return (jnp.cos(x) * y_bar,)
    sin.defvjp(sin_fwd, sin_bwd)

    @partial(jax.remat, policy=jax.checkpoint_policies.checkpoint_dots)
    def f(x):
      @partial(api.named_call, name="dot")
      def dot2(y, z):
        return jnp.dot(x, jnp.dot(y, z, precision=lax.Precision.HIGHEST),
                       precision=lax.Precision.HIGHEST)

      x = dot2(x, x)
      x = sin(x * 1e-3)
      x = dot2(x, x)
      x = sin(x * 1e-3)
      x = dot2(x, x)
      x = sin(x * 1e-3)
      return x

    jtu.check_grads(f, (3.,), order=2, modes=['rev'])

    def g(x):
      return lax.scan(lambda x, _: (f(x), None), x, None, length=2)[0]
    jtu.check_grads(g, (3.,), order=2, modes=['rev'])

  @parameterized.named_parameters(
      {"testcase_name": f"_{remat_name}", "remat": remat}
      for remat_name, remat in [
          ('old_remat', jax.remat),
          ('new_remat', jax.checkpoint),
      ])
  def test_remat_dropvar_policy(self, remat):
    def f(x):
      return x, x

    @partial(remat, policy=jax.checkpoint_policies.checkpoint_dots)
    def g(x):
      x = api.grad(lambda x: f(x)[0])(x)
      return x

    api.grad(g)(3.)

  def test_remat_custom_jvp_linear_policy(self):
    @jax.custom_jvp
    def sum(x):
      return jnp.sum(x, axis=0)
    @sum.defjvp
    def sum_jvp(primals, tangents):
      (x,), (xdot,) = primals, tangents
      return sum(x), sum(xdot)

    @partial(jax.remat, policy=jax.checkpoint_policies.checkpoint_dots)
    def f(x):
      return sum(x)
    jtu.check_grads(f, (jnp.ones(3),), order=2, modes=['fwd', 'rev'])

    def g(x):
      return lax.scan(lambda _, x: (None, f(x)), None, x)[1]
    jtu.check_grads(g, (jnp.ones((2, 3)),), order=2, modes=['fwd', 'rev'])

  def test_constants_not_hoisted(self):
    # The old implementation of remat worked by data dependence, and so
    # (potentially large) constants would not be rematerialized and could be
    # wastefully instantiated. This test checks that the newer remat
    # implementation avoids that. See https://github.com/jax-ml/jax/pull/8191.

    # no residuals from constants created inside jnp.einsum
    @partial(jax.checkpoint, policy=lambda *_, **__: False)
    def f(x):
      return jnp.einsum('ii->i', x)
    res_avals = saved_residuals(f, jnp.ones((2, 2)))
    self.assertLen(res_avals, 0)

    # no residuals from jnp.zeros
    @partial(jax.checkpoint, policy=lambda *_, **__: False)
    def f(x):
      return jnp.zeros_like(x) * x
    res_avals = saved_residuals(f, jnp.ones((2, 2)))
    self.assertLen(res_avals, 0)

    # no residuals from jnp.zeros, but input must be saved
    @partial(jax.checkpoint, policy=lambda *_, **__: False)
    def f(x):
      return jnp.zeros_like(x) * jnp.sin(x)
    res_avals = saved_residuals(f, jnp.ones((2, 2)))
    self.assertLen(res_avals, 1)

  def test_name_saveable_input(self):
    policy = jax.checkpoint_policies.save_only_these_names('foo')
    @partial(jax.remat, policy=policy)
    def f(x):
      x = checkpoint_name(jnp.dot(x, x), 'foo')
      x = jnp.dot(x, x)
      return x

    res = saved_residuals(f, jnp.ones((3, 3)))
    self.assertStartsWith(res[1][1], "named 'foo'")

  def test_name_pytree(self):
    policy = jax.checkpoint_policies.save_only_these_names('foo')

    @partial(jax.remat, policy=policy)
    def f(x):
      x = checkpoint_name({'a': jnp.dot(x, x)}, 'foo')['a']
      x = jnp.dot(x, x)
      return x

    res = saved_residuals(f, jnp.ones((3, 3)))
    self.assertStartsWith(res[1][1], "named 'foo'")

  def test_name_denylist(self):
    def f(x):
      y = checkpoint_name(jnp.multiply(2., 2.), 'y')
      z = checkpoint_name(jnp.multiply(2., 2.), 'z')
      w = checkpoint_name(jnp.multiply(2., 2.), 'w')
      u = jnp.multiply(2., 2.)
      return (((x * y) * z) * w) * u

    policy = jax.checkpoint_policies.save_any_names_but_these('y', 'z', 'w')
    res = saved_residuals(jax.checkpoint(f, policy=policy), 1.)
    self.assertLen(res, 0)  # can't save anything

    policy = jax.checkpoint_policies.save_any_names_but_these('z', 'w')
    res = saved_residuals(jax.checkpoint(f, policy=policy), 1.)
    self.assertLen(res, 1)  # can save only y

    policy = jax.checkpoint_policies.save_any_names_but_these('w')
    res = saved_residuals(jax.checkpoint(f, policy=policy), 1.)
    self.assertLen(res, 2)  # can save y and z

    policy = jax.checkpoint_policies.save_any_names_but_these()
    res = saved_residuals(jax.checkpoint(f, policy=policy), 1.)
    self.assertLen(res, 3)  # can save y, z, and w

  def test_name_allowlist(self):
    def f(x):
      y = checkpoint_name(jnp.multiply(2., 2.), 'y')
      z = checkpoint_name(jnp.multiply(2., 2.), 'z')
      w = checkpoint_name(jnp.multiply(2., 2.), 'w')
      u = jnp.multiply(2., 2.)
      return (((x * y) * z) * w) * u

    policy = jax.checkpoint_policies.save_only_these_names('y', 'z', 'w')
    res = saved_residuals(jax.checkpoint(f, policy=policy), 1.)
    self.assertLen(res, 3)  # can save y, z, and w

    policy = jax.checkpoint_policies.save_only_these_names('z', 'w')
    res = saved_residuals(jax.checkpoint(f, policy=policy), 1.)
    self.assertLen(res, 2)  # can save z and w

    policy = jax.checkpoint_policies.save_only_these_names('w')
    res = saved_residuals(jax.checkpoint(f, policy=policy), 1.)
    self.assertLen(res, 1)  # can save w

    policy = jax.checkpoint_policies.save_only_these_names()
    res = saved_residuals(jax.checkpoint(f, policy=policy), 1.)
    self.assertLen(res, 0)  # can't save anything!

  def test_checkpoint_name_vmap(self):
    def f(x):
      y = checkpoint_name(x * 2., 'y')
      return y + 1.

    policy = jax.checkpoint_policies.save_only_these_names('y')
    f_remat = jax.checkpoint(f, policy=policy)
    f_vmapped = jax.vmap(f_remat)

    x = jnp.arange(6.).reshape(2, 3)
    y_expected = f(x)
    y_actual = f_vmapped(x)
    self.assertAllClose(y_expected, y_actual, check_dtypes=False)

    grad_actual = jax.grad(lambda a: jnp.sum(f_vmapped(a)))(x)
    self.assertAllClose(grad_actual, jnp.full_like(x, 2.), check_dtypes=False)


  def test_saved_residuals_utility(self):
    def f(x, y):
      x1, x2 = x
      z = checkpoint_name(jnp.sin(3.), 'z')
      return z * ((x1 * x2) * y) * np.array([3.])

    res = saved_residuals(f, (2., 3.), y=4.)
    self.assertLen(res, 6)
    self.assertEqual(res[0][0].shape, (1,))
    self.assertEqual(res[0][1], "from a constant")
    self.assertEqual(res[1][0].shape, ())
    self.assertEqual(res[1][1], "from the argument x[0]")
    self.assertEqual(res[2][0].shape, ())
    self.assertEqual(res[2][1], "from the argument x[1]")
    self.assertEqual(res[3][0].shape, ())
    self.assertEqual(res[3][1], "from the argument y")
    self.assertEqual(res[4][0].shape, ())
    self.assertStartsWith(res[4][1], "named 'z'")
    self.assertEqual(res[5][0].shape, ())

  def test_saved_residuals_utility_jit(self):
    @jax.jit
    def f(x, y):
      x1, x2 = x
      z = checkpoint_name(jnp.sin(3.), 'z')
      return z * ((x1 * x2) * y) * np.array([3.])

    res = saved_residuals(f, (2., 3.), y=4.)
    self.assertLen(res, 6)
    self.assertEqual(res[0][1], "from a constant")
    self.assertEqual(res[0][0].shape, (1,))
    self.assertEqual(res[1][1], "from the argument x[0]")
    self.assertEqual(res[1][0].shape, ())
    self.assertEqual(res[2][1], "from the argument x[1]")
    self.assertEqual(res[2][0].shape, ())
    self.assertEqual(res[3][1], "from the argument y")
    self.assertEqual(res[4][0].shape, ())
    self.assertStartsWith(res[4][1], "output of jitted function 'f'")
    self.assertEqual(res[4][0].shape, ())
    self.assertStartsWith(res[5][1], "output of jitted function 'f'")
    self.assertEqual(res[5][0].shape, ())

  @parameterized.named_parameters(
      {"testcase_name": f"{suffix}", "remat": remat}
      for suffix, remat in [
          ('', jax.remat),
          ('_policy', partial(jax.remat, policy=lambda *_, **__: False)),
          ('_new', partial(jax.checkpoint, policy=lambda *_, **__: False)),
      ])
  def test_checkpoint_dropvars(self, remat):
    @remat
    def f(x):
      _, x = api.jit(lambda: (x, x))()
      return x

    _ = api.grad(f)(3.)  # doesn't crash

  def test_dce_keeps_eqns_with_used_outputs_but_no_used_inputs(self):
    @jax.checkpoint
    def f(x):
      c = jax.jit(lambda: 3.)()
      return c * x

    _ = jax.grad(f)(3.)  # doesn't crash

  @parameterized.named_parameters(("remat", False), ("remat3", True))
  def test_dce_keeps_effectful_remat_with_no_used_outputs(self, remat3):
    x_ref = jax.new_ref(jnp.zeros(3, jnp.float32))
    def f():
      def body():
        x_ref[...] = jnp.ones(3, jnp.float32)
      jax.checkpoint(body)()

    with config.remat3(remat3):
      jaxpr = jax.make_jaxpr(f)()
      dced, _ = pe.dce_jaxpr(jaxpr, [])
      self.assertLen(dced.eqns, 1)

      jax.jit(f)()
    self.assertAllClose(x_ref[...], jnp.ones(3, jnp.float32))

  def test_linearize_caching(self):
    # https://github.com/jax-ml/jax/issues/9661
    identity = jax.checkpoint(jax.jit(lambda x: 2 * x))
    _, f_lin = jax.linearize(identity, 1.)
    with jtu.count_jit_and_pmap_lowerings() as count:  # noqa: F841
      for _ in range(20):
        f_lin(1.).block_until_ready()
    self.assertEqual(count(), 1)  # cached after first execution

  def test_vjp_caching(self):
    # https://github.com/jax-ml/jax/issues/9661
    identity = jax.checkpoint(jax.jit(lambda x: 2 * x))
    _, f_vjp = jax.vjp(identity, 1.)
    with jtu.count_pjit_cpp_cache_miss() as count:  # noqa: F841
      for _ in range(20):
        f_vjp(1.)[0].block_until_ready()
    self.assertLessEqual(count(), 2)

  def test_vjp_caching_static_argnums(self):
    identity = jax.remat(lambda x, y: jax.jit(lambda x: 2 * x if y else x)(x),
                         static_argnums=(1,))
    _, f_vjp = jax.vjp(lambda x: identity(x, True), 1.)
    with jtu.count_jit_and_pmap_lowerings() as count:  # noqa: F841
      for _ in range(20):
        f_vjp(1.)[0].block_until_ready()
    self.assertLessEqual(count(), 2)

  def test_fwd_caching(self):
    # see above test also
    identity = jax.checkpoint(jax.jit(lambda x: 2 * x))
    with jtu.count_jit_and_pmap_lowerings() as count:  # noqa: F841
      for _ in range(20):
        y, _ = jax.vjp(identity, 1.)
        y.block_until_ready()
    self.assertEqual(count(), 1)

  def test_fwd_caching_static_argnums(self):
    # see above test also
    identity = jax.checkpoint(jax.jit(lambda x: 2 * x), static_argnums=(0,))
    with jtu.count_jit_and_pmap_lowerings() as count:  # noqa: F841
      for _ in range(20):
        y = identity(1.)
        y.block_until_ready()
    self.assertEqual(count(), 1)

  @parameterized.named_parameters(
      {"testcase_name": f"{suffix}", "remat": remat}
      for suffix, remat in [
          ('', jax.remat),
          ('_new', jax.checkpoint),
      ])
  def test_remat_of_scan(self, remat):
    to_scan = lambda c, _: (jnp.sin(c), jnp.sin(c))
    f = lambda x: lax.scan(to_scan, x, None, length=3)
    jtu.check_grads(remat(f), (3.,), order=2, modes=['rev'])

    jaxpr = api.make_jaxpr(api.linearize(remat(f), 4.)[1])(1.)
    print("debug jaxpr: ", str(jaxpr))
    self.assertIn(' sin ', str(jaxpr))
    self.assertIn(' cos ', str(jaxpr))

  def test_remat_of_scan_unused_extensive_output_grad(self):
    # The scanned-over output `b` is unused by the differentiated function, so
    # its cotangent is a symbolic zero with the stacked aval; the scan
    # transpose must handle it.
    def f(c, a):
      b = jnp.sin(a).sum() + jnp.sin(c).sum()
      return jnp.sin(c * b), b

    g = jax.remat(partial(lax.scan, f),
                  policy=jax.checkpoint_policies.nothing_saveable)
    c = jnp.arange(4.) / 4.
    as_ = jnp.arange(15.).reshape(5, 3) / 15.

    ans = api.grad(lambda c, as_: g(c, as_)[0].sum())(c, as_)
    expected = api.grad(lambda c, as_: lax.scan(f, c, as_)[0].sum())(c, as_)
    self.assertAllClose(ans, expected, check_dtypes=False)

  def test_remat_of_jit_residual_forwarding(self):
    policy = jax.checkpoint_policies.save_only_these_names('y')
    @partial(jax.remat, policy=policy)
    def f(x):
      y = checkpoint_name(jnp.sin(jnp.ones(2, 'float32')), 'y')
      x = jax.jit(lambda: x * y)()
      x = jax.jit(lambda: x * y)()
      return x

    res = saved_residuals(f, jnp.float32(3.))
    self.assertLen(res, 1)

    ans = api.grad(lambda x: f(x).sum())(jnp.float32(3.))
    self.assertAllClose(ans, 2 * np.sin(1.) ** 2, check_dtypes=False)

  def test_remat_offload_names_jaxpr(self):
    # Jaxpr-level check of save_and_offload_only_these_names: offloaded values
    # are device_put to the offload destination on the fwd pass and saved
    # there, then device_put back on the bwd pass. (Execution needs a device
    # with memory kinds; see tests/memories_test.py.)
    policy = jax.checkpoint_policies.save_and_offload_only_these_names(
        names_which_can_be_saved=['y'], names_which_can_be_offloaded=['z', 'w'],
        offload_src='device', offload_dst='pinned_host')

    @partial(jax.remat, policy=policy)
    def f(x):
      y = checkpoint_name(jnp.sin(x), 'y')
      z = checkpoint_name(jnp.sin(y), 'z')
      w = checkpoint_name(jnp.sin(z), 'w')
      return jnp.sum(w * z)

    jaxpr_text = str(api.make_jaxpr(api.grad(f))(jnp.arange(16.)))
    self.assertEqual(jaxpr_text.count('MemorySpace.Host'), 2)
    self.assertEqual(jaxpr_text.count('MemorySpace.Device'), 2)

    with self.assertRaisesRegex(
        ValueError, "The names should be exclusive and should not intersect"):
      jax.checkpoint_policies.save_and_offload_only_these_names(
          names_which_can_be_saved=['y'], names_which_can_be_offloaded=['y'],
          offload_src='device', offload_dst='pinned_host')

  def test_remat_offload_names_of_scan_jaxpr(self):
    # Like test_remat_offload_names_jaxpr, but with the named values inside a
    # scan body: the per-iteration offloaded copies are saved as stacked
    # host-space residuals.
    policy = jax.checkpoint_policies.save_and_offload_only_these_names(
        names_which_can_be_saved=['y'], names_which_can_be_offloaded=['z', 'w'],
        offload_src='device', offload_dst='pinned_host')

    @partial(jax.remat, policy=policy)
    def f(x):
      def g(y, _):
        y = checkpoint_name(jnp.sin(y), 'y')
        z = checkpoint_name(jnp.sin(y), 'z')
        w = checkpoint_name(jnp.sin(z), 'w')
        return w, jnp.sum(w * z)
      _, out = lax.scan(g, x, None, length=3)
      return jnp.sum(out)

    jaxpr_text = str(api.make_jaxpr(api.grad(f))(jnp.arange(16.)))
    self.assertEqual(jaxpr_text.count('MemorySpace.Host'), 2)
    self.assertEqual(jaxpr_text.count('MemorySpace.Device'), 2)
    self.assertIn('<host>[3,16]', jaxpr_text)  # stacked host residuals

  def test_remat_offload_dot_with_no_batch_dims_jaxpr(self):
    # Jaxpr-level check of offload_dot_with_no_batch_dims: outputs of dots
    # without batch dimensions are device_put to the offload destination on
    # the fwd pass and saved there, then device_put back on the bwd pass;
    # dots with batch dimensions are rematerialized as usual.
    policy = jax.checkpoint_policies.offload_dot_with_no_batch_dims(
        'device', 'pinned_host')

    @partial(jax.remat, policy=policy)
    def f(x, b):
      x = jnp.einsum('ij,jk->ik', x, x)      # offloaded
      b = jnp.einsum('bij,bjk->bik', b, b)   # batch dims: not offloaded
      x = jnp.sin(x)
      return jnp.sum(x) + jnp.sum(jnp.sin(b))

    jaxpr_text = str(api.make_jaxpr(api.grad(f))(jnp.ones((4, 4)),
                                                 jnp.ones((2, 4, 4))))
    self.assertEqual(jaxpr_text.count('MemorySpace.Host'), 1)
    self.assertEqual(jaxpr_text.count('MemorySpace.Device'), 1)

  def test_remat_dce_unused_output(self):
    @jax.remat
    def f(x):
      return jnp.sin(x), jnp.exp(x)

    jaxpr = jax.jit(lambda x: f(x)[0]).trace(0.5).jaxpr
    jaxpr_dce, _ = pe.dce_jaxpr(jaxpr.jaxpr, [True])
    self.assertIn(' sin ', str(jaxpr_dce))
    self.assertNotIn(' exp ', str(jaxpr_dce))

    ans = api.grad(lambda x: f(x)[0])(0.5)
    self.assertAllClose(ans, np.cos(0.5), check_dtypes=False)

  @parameterized.named_parameters(
      {"testcase_name": f"{suffix}", "remat": remat}
      for suffix, remat in [
          ('', jax.remat),
          ('_new', jax.checkpoint),
      ])
  def test_const_in_jvp_scan(self, remat):
    @jax.custom_jvp
    def f(x):
      return x * jnp.arange(3.)
    @f.defjvp
    def f_jvp(primals, tangents):
      (x,), (xdot,) = primals, tangents
      return f(x), xdot * jnp.arange(3.)

    @remat
    def g(x):
      def body(c, _):
        return f(c), None
      y, _ = jax.lax.scan(body, x, None, length=1)
      return y.sum()

    jax.grad(g)(jnp.arange(3.))  # doesn't crash

  def test_remat_checkpoint_dots_outside_scan(self):
    # see also above test test_remat_checkpoint_dots_inside_scan
    x = jnp.ones((5,))

    @partial(jax.checkpoint, policy=jax.checkpoint_policies.checkpoint_dots)
    def f(W):
      def f(x):
        x = jnp.sin(jnp.dot(x, W, precision=lax.Precision.HIGHEST))
        x = jnp.sin(jnp.dot(x, W, precision=lax.Precision.HIGHEST))
        x = jnp.sin(jnp.dot(x, W, precision=lax.Precision.HIGHEST))
        return x

      def body(x, _): return f(x), None
      return lax.scan(body, x, None, length=2)[0]

    y, f_vjp = api.vjp(f, jnp.ones((5, 5)))
    jaxpr_text = str(jax.make_jaxpr(f_vjp)(y))

    self.assertEqual(jaxpr_text.count(' sin '), 3)
    self.assertEqual(jaxpr_text.count(' cos '), 3)
    # Six calls to dot_general in the backward pass because we save the primal
    # matmuls and only compute the backward pass ones (two for each primal one).
    self.assertEqual(jaxpr_text.count(' dot_'), 6)

    jtu.check_grads(api.jit(f), (jnp.ones((5, 5)),), order=2,
                    modes=['fwd', 'rev'])

  def test_remat_of_scan_policy(self):
    save_cos = lambda prim, *_, **__: str(prim) == 'cos'
    to_scan = lambda c, _: (jnp.sin(c), jnp.sin(c))
    f = jax.checkpoint(lambda x: lax.scan(to_scan, x, None, length=3),
                       policy=save_cos)
    jtu.check_grads(f, (3.,), order=2, modes=['rev'])

    jaxpr = api.make_jaxpr(api.linearize(f, 4.)[1])(1.)
    jaxpr_text = str(jaxpr)
    self.assertEqual(jaxpr_text.count(' sin '), 0)
    self.assertEqual(jaxpr_text.count(' cos '), 0)

  def test_remat_of_scan_funky_custom_jvp(self):
    def scan_apply(f, x):
      y, _ = lax.scan(lambda x, _: (f(x), None), x, None, length=1)
      return y

    @jax.custom_jvp
    def sin(x):
      return jnp.sin(x)
    def sin_jvp(primals, tangents):
      x, = primals
      xdot, = tangents
      y, c = jax.jit(lambda: (jnp.sin(x), jnp.cos(x)))()
      ydot = c * xdot
      return y, ydot
    sin.defjvp(sin_jvp)

    save_cos = lambda prim, *_, **__: str(prim) == 'cos'
    f = jax.checkpoint(partial(scan_apply, sin), policy=save_cos)
    jtu.check_grads(f, (3.,), order=2, modes=['rev'])
    jaxpr = api.make_jaxpr(api.linearize(f, 4.)[1])(1.)
    jaxpr_text = str(jaxpr)
    self.assertEqual(jaxpr_text.count(' sin '), 0)
    self.assertEqual(jaxpr_text.count(' cos '), 0)

    save_sin = lambda prim, *_, **__: str(prim) == 'sin'
    f = jax.checkpoint(partial(scan_apply, sin), policy=save_sin)
    jtu.check_grads(f, (3.,), order=2, modes=['rev'])
    jaxpr = api.make_jaxpr(api.linearize(f, 4.)[1])(1.)
    jaxpr_text = str(jaxpr)
    self.assertEqual(jaxpr_text.count(' sin '), 0)
    self.assertEqual(jaxpr_text.count(' cos '), 1)

    f = jax.checkpoint(partial(scan_apply, sin),
                       policy=jax.checkpoint_policies.everything_saveable)
    jtu.check_grads(f, (3.,), order=2, modes=['rev'])
    jaxpr = api.make_jaxpr(api.linearize(f, 4.)[1])(1.)
    jaxpr_text = str(jaxpr)
    self.assertEqual(jaxpr_text.count(' sin '), 0)
    self.assertEqual(jaxpr_text.count(' cos '), 0)

    f = jax.checkpoint(partial(scan_apply, sin),
                       policy=jax.checkpoint_policies.nothing_saveable)
    jtu.check_grads(f, (3.,), order=2, modes=['rev'])
    jaxpr = api.make_jaxpr(api.linearize(f, 4.)[1])(1.)
    jaxpr_text = str(jaxpr)
    self.assertEqual(jaxpr_text.count(' sin '), 1)  # +1 b/c dce fixed point
    self.assertEqual(jaxpr_text.count(' cos '), 1)

    f = jax.checkpoint(lambda x: scan_apply(sin, scan_apply(sin, x)),
                       policy=jax.checkpoint_policies.nothing_saveable)
    jtu.check_grads(f, (3.,), order=2, modes=['rev'])
    jaxpr = api.make_jaxpr(api.linearize(f, 4.)[1])(1.)
    jaxpr_text = str(jaxpr)
    self.assertEqual(jaxpr_text.count(' sin '), 2)  # +1 b/c dce fixed point
    self.assertEqual(jaxpr_text.count(' cos '), 2)

  def test_remat_of_scan_funky_custom_jvp2(self):
    # Like the above test but instead of using jit inside custom_jvp, use scan.

    def scan_apply(f, x):
      y, _ = lax.scan(lambda x, _: (f(x), None), x, None, length=1)
      return y

    @jax.custom_jvp
    def sin(x):
      return jnp.sin(x)
    def sin_jvp(primals, tangents):
      x, = primals
      xdot, = tangents
      y, c = scan_apply(lambda xs: (jnp.sin(xs[0]), jnp.cos(xs[1])), (x, x))
      ydot = c * xdot
      return y, ydot
    sin.defjvp(sin_jvp)

    save_cos = lambda prim, *_, **__: str(prim) == 'cos'
    f = jax.checkpoint(partial(scan_apply, sin), policy=save_cos)
    jtu.check_grads(f, (3.,), order=2, modes=['rev'])
    jaxpr = api.make_jaxpr(api.linearize(f, 4.)[1])(1.)
    jaxpr_text = str(jaxpr)
    self.assertEqual(jaxpr_text.count(' sin '), 1)  # +1 b/c dce fixed point
    self.assertEqual(jaxpr_text.count(' cos '), 0)

    save_sin = lambda prim, *_, **__: str(prim) == 'sin'
    f = jax.checkpoint(partial(scan_apply, sin), policy=save_sin)
    jtu.check_grads(f, (3.,), order=2, modes=['rev'])
    jaxpr = api.make_jaxpr(api.linearize(f, 4.)[1])(1.)
    jaxpr_text = str(jaxpr)
    self.assertEqual(jaxpr_text.count(' sin '), 0)
    self.assertEqual(jaxpr_text.count(' cos '), 1)

    f = jax.checkpoint(partial(scan_apply, sin),
                       policy=jax.checkpoint_policies.everything_saveable)
    jtu.check_grads(f, (3.,), order=2, modes=['rev'])
    jaxpr = api.make_jaxpr(api.linearize(f, 4.)[1])(1.)
    jaxpr_text = str(jaxpr)
    self.assertEqual(jaxpr_text.count(' sin '), 0)
    self.assertEqual(jaxpr_text.count(' cos '), 0)

    f = jax.checkpoint(partial(scan_apply, sin),
                       policy=jax.checkpoint_policies.nothing_saveable)
    jtu.check_grads(f, (3.,), order=2, modes=['rev'])
    jaxpr = api.make_jaxpr(api.linearize(f, 4.)[1])(1.)
    jaxpr_text = str(jaxpr)
    self.assertEqual(jaxpr_text.count(' sin '), 1)  # +1 b/c dce fixed point
    self.assertEqual(jaxpr_text.count(' cos '), 1)

    f = jax.checkpoint(lambda x: scan_apply(sin, scan_apply(sin, x)),
                       policy=jax.checkpoint_policies.nothing_saveable)
    jtu.check_grads(f, (3.,), order=2, modes=['rev'])
    jaxpr = api.make_jaxpr(api.linearize(f, 4.)[1])(1.)
    jaxpr_text = str(jaxpr)
    self.assertEqual(jaxpr_text.count(' sin '), 2)  # +1 b/c dce fixed point
    self.assertEqual(jaxpr_text.count(' cos '), 2)

  @parameterized.named_parameters(
      {"testcase_name": f"{suffix}", "remat": remat}
      for suffix, remat in [
          ('', jax.remat),
          ('_new', jax.checkpoint),
      ])
  def test_remat_of_cond(self, remat):
    true_fn  = lambda c: (jnp.sin(c), jnp.sin(c))
    false_fn = lambda c: (jnp.sin(c), jnp.sin(c))
    f = lambda x: lax.cond(x > 0., true_fn, false_fn, x)
    jtu.check_grads(remat(f), (3.,), order=2, modes=['rev'])

    jaxpr = api.make_jaxpr(api.linearize(remat(f), 4.)[1])(1.)
    self.assertNotIn(' sin ', str(jaxpr))
    self.assertIn(' cos ', str(jaxpr))

    true_fn  = lambda c: jnp.sin(jnp.sin(c))
    false_fn = lambda c: c
    f = lambda x: lax.cond(x > 0., true_fn, false_fn, x)
    jtu.check_grads(remat(f), (3.,), order=2, modes=['rev'])

    jaxpr = api.make_jaxpr(api.linearize(remat(f), 4.)[1])(1.)
    self.assertIn(' sin ', str(jaxpr))
    self.assertIn(' cos ', str(jaxpr))

  @parameterized.named_parameters(
      {"testcase_name": f"{suffix}", "remat": remat}
      for suffix, remat in [
          ('', jax.remat),
          ('_new', jax.checkpoint),
      ])
  def test_const_in_jvp_cond(self, remat):
    @jax.custom_jvp
    def f(x):
      return x * jnp.arange(3.)
    @f.defjvp
    def f_jvp(primals, tangents):
      (x,), (xdot,) = primals, tangents
      return f(x), xdot * jnp.arange(3.)

    @remat
    def g(x):
      y = jax.lax.cond(x.sum() > 0, f, lambda x: x, x)
      return y.sum()

    jax.grad(g)(jnp.arange(3.))  # doesn't crash

  def test_remat_checkpoint_dots_inside_cond(self):
    x = jnp.ones((5,))

    @partial(jax.remat, policy=jax.checkpoint_policies.checkpoint_dots)
    def f(W):
      def f(x):
        x = jnp.sin(jnp.dot(x, W, precision=lax.Precision.HIGHEST))
        x = jnp.sin(jnp.dot(x, W, precision=lax.Precision.HIGHEST))
        x = jnp.sin(jnp.dot(x, W, precision=lax.Precision.HIGHEST))
        return x

      return lax.cond(x.sum() > 0, f, lambda x: x, x)

    y, f_vjp = api.vjp(f, jnp.ones((5, 5)))
    jaxpr_text = str(jax.make_jaxpr(f_vjp)(y))

    self.assertEqual(jaxpr_text.count(' sin '), 2)
    self.assertEqual(jaxpr_text.count(' cos '), 3)
    # Five calls to dot_general in the backward pass because we have two for
    # each forward-pass dot, except for the first which only has one (as we are
    # differentiating with respect to only W and not x).
    self.assertEqual(jaxpr_text.count(' dot_'), 5)

    jtu.check_grads(api.jit(f), (jnp.ones((5, 5)),), order=2,
                    modes=['fwd', 'rev'])

  def test_remat_checkpoint_dots_outside_cond(self):
    # see also above test test_remat_checkpoint_dots_inside_cond
    # The behavior between the two tests is essentially identical, whereas for
    # scan different things are saved based on this difference in remat
    # placement (because of the carry).
    x = jnp.ones((5,))

    @partial(jax.checkpoint, policy=jax.checkpoint_policies.checkpoint_dots)
    def f(W):
      def f(x):
        x = jnp.sin(jnp.dot(x, W, precision=lax.Precision.HIGHEST))
        x = jnp.sin(jnp.dot(x, W, precision=lax.Precision.HIGHEST))
        x = jnp.sin(jnp.dot(x, W, precision=lax.Precision.HIGHEST))
        return x

      return lax.cond(x.sum() > 0, f, lambda x: x, x)

    y, f_vjp = api.vjp(f, jnp.ones((5, 5)))
    jaxpr_text = str(jax.make_jaxpr(f_vjp)(y))

    self.assertEqual(jaxpr_text.count(' sin '), 2)
    self.assertEqual(jaxpr_text.count(' cos '), 3)
    self.assertEqual(jaxpr_text.count(' dot_'), 5)

    jtu.check_grads(api.jit(f), (jnp.ones((5, 5)),), order=2,
                    modes=['fwd', 'rev'])

  def test_remat_of_cond_policy(self):
    save_cos = lambda prim, *_, **__: str(prim) == 'cos'
    f = jax.checkpoint(lambda x: lax.cond(x > 0, jnp.sin, lambda x: x, x),
                       policy=save_cos)
    jtu.check_grads(f, (3.,), order=2, modes=['rev'])

    jaxpr = api.make_jaxpr(api.linearize(f, 4.)[1])(1.)
    jaxpr_text = str(jaxpr)
    self.assertEqual(jaxpr_text.count(' sin '), 0)
    self.assertEqual(jaxpr_text.count(' cos '), 0)

  def test_remat_of_cond_funky_custom_jvp(self):
    def cond_apply(f, x):
      return lax.cond(x.sum() > -jnp.inf, f, lambda x: x, x)

    @jax.custom_jvp
    def sin(x):
      return jnp.sin(x)
    def sin_jvp(primals, tangents):
      x, = primals
      xdot, = tangents
      y, c = jax.jit(lambda: (jnp.sin(x), jnp.cos(x)))()
      ydot = c * xdot
      return y, ydot
    sin.defjvp(sin_jvp)

    save_cos = lambda prim, *_, **__: str(prim) == 'cos'
    f = jax.checkpoint(partial(cond_apply, sin), policy=save_cos)
    jtu.check_grads(f, (3.,), order=2, modes=['rev'])
    jaxpr = api.make_jaxpr(api.linearize(f, 4.)[1])(1.)
    jaxpr_text = str(jaxpr)
    self.assertEqual(jaxpr_text.count(' sin '), 0)
    self.assertEqual(jaxpr_text.count(' cos '), 0)

    save_sin = lambda prim, *_, **__: str(prim) == 'sin'
    f = jax.checkpoint(partial(cond_apply, sin), policy=save_sin)
    jtu.check_grads(f, (3.,), order=2, modes=['rev'])
    jaxpr = api.make_jaxpr(api.linearize(f, 4.)[1])(1.)
    jaxpr_text = str(jaxpr)
    self.assertEqual(jaxpr_text.count(' sin '), 0)
    self.assertEqual(jaxpr_text.count(' cos '), 1)

    f = jax.checkpoint(partial(cond_apply, sin),
                       policy=jax.checkpoint_policies.everything_saveable)
    jtu.check_grads(f, (3.,), order=2, modes=['rev'])
    jaxpr = api.make_jaxpr(api.linearize(f, 4.)[1])(1.)
    jaxpr_text = str(jaxpr)
    self.assertEqual(jaxpr_text.count(' sin '), 0)
    self.assertEqual(jaxpr_text.count(' cos '), 0)

    f = jax.checkpoint(partial(cond_apply, sin),
                       policy=jax.checkpoint_policies.nothing_saveable)
    jtu.check_grads(f, (3.,), order=2, modes=['rev'])
    jaxpr = api.make_jaxpr(api.linearize(f, 4.)[1])(1.)
    jaxpr_text = str(jaxpr)
    self.assertEqual(jaxpr_text.count(' sin '), 0)
    self.assertEqual(jaxpr_text.count(' cos '), 1)

    f = jax.checkpoint(lambda x: cond_apply(sin, cond_apply(sin, x)),
                       policy=jax.checkpoint_policies.nothing_saveable)
    jtu.check_grads(f, (3.,), order=2, modes=['rev'])
    jaxpr = api.make_jaxpr(api.linearize(f, 4.)[1])(1.)
    jaxpr_text = str(jaxpr)
    self.assertEqual(jaxpr_text.count(' sin '), 1)
    self.assertEqual(jaxpr_text.count(' cos '), 2)

  def test_remat_of_cond_funky_custom_jvp2(self):
    # Like the above test but instead of using jit inside custom_jvp, use cond.

    def cond_apply(f, x):
      return lax.cond(True, f, lambda x: x, x)

    @jax.custom_jvp
    def sin(x):
      return jnp.sin(x)
    def sin_jvp(primals, tangents):
      x, = primals
      xdot, = tangents
      y, c = cond_apply(lambda xs: (jnp.sin(xs[0]), jnp.cos(xs[1])), (x, x))
      ydot = c * xdot
      return y, ydot
    sin.defjvp(sin_jvp)

    save_cos = lambda prim, *_, **__: str(prim) == 'cos'
    f = jax.checkpoint(partial(cond_apply, sin), policy=save_cos)
    jtu.check_grads(f, (3.,), order=2, modes=['rev'])
    jaxpr = api.make_jaxpr(api.linearize(f, 4.)[1])(1.)
    jaxpr_text = str(jaxpr)
    self.assertEqual(jaxpr_text.count(' sin '), 0)
    self.assertEqual(jaxpr_text.count(' cos '), 0)

    save_sin = lambda prim, *_, **__: str(prim) == 'sin'
    f = jax.checkpoint(partial(cond_apply, sin), policy=save_sin)
    jtu.check_grads(f, (3.,), order=2, modes=['rev'])
    jaxpr = api.make_jaxpr(api.linearize(f, 4.)[1])(1.)
    jaxpr_text = str(jaxpr)
    self.assertEqual(jaxpr_text.count(' sin '), 0)
    self.assertEqual(jaxpr_text.count(' cos '), 1)

    f = jax.checkpoint(partial(cond_apply, sin),
                       policy=jax.checkpoint_policies.everything_saveable)
    jtu.check_grads(f, (3.,), order=2, modes=['rev'])
    jaxpr = api.make_jaxpr(api.linearize(f, 4.)[1])(1.)
    jaxpr_text = str(jaxpr)
    self.assertEqual(jaxpr_text.count(' sin '), 0)
    self.assertEqual(jaxpr_text.count(' cos '), 0)

    f = jax.checkpoint(partial(cond_apply, sin),
                       policy=jax.checkpoint_policies.nothing_saveable)
    jtu.check_grads(f, (3.,), order=2, modes=['rev'])
    jaxpr = api.make_jaxpr(api.linearize(f, 4.)[1])(1.)
    jaxpr_text = str(jaxpr)
    self.assertEqual(jaxpr_text.count(' sin '), 0)
    self.assertEqual(jaxpr_text.count(' cos '), 1)

    f = jax.checkpoint(lambda x: cond_apply(sin, cond_apply(sin, x)),
                       policy=jax.checkpoint_policies.nothing_saveable)
    jtu.check_grads(f, (3.,), order=2, modes=['rev'])
    jaxpr = api.make_jaxpr(api.linearize(f, 4.)[1])(1.)
    jaxpr_text = str(jaxpr)
    self.assertEqual(jaxpr_text.count(' sin '), 1)
    self.assertEqual(jaxpr_text.count(' cos '), 2)

  @parameterized.named_parameters(
      {"testcase_name": f"{suffix}", "remat": remat}
      for suffix, remat in [
          ('', jax.remat),
          ('_new', jax.checkpoint),
      ])
  def test_remat_of_while_loop(self, remat):
    def cond_fn(carry):
      i, _ = carry
      return i < 3
    def body_fn(carry):
      i, x = carry
      return i + 1, jnp.sin(x)
    def f(x):
      _, y = lax.while_loop(cond_fn, body_fn, (0, x))
      return y

    _, f_lin = jax.linearize(remat(f), 3.)
    y_dot = f_lin(1.0)
    expected = jax.grad(lambda x: jnp.sin(jnp.sin(jnp.sin(x))))(3.)
    self.assertArraysAllClose(y_dot, expected, check_dtypes=False)

    jaxpr = api.make_jaxpr(jax.linearize(remat(f), 4.)[1])(1.)
    self.assertIn(' sin ', str(jaxpr))
    self.assertIn(' cos ', str(jaxpr))

  def test_remat_of_while_loop_policy(self):
    def cond_fn(carry):
      i, _ = carry
      return i < 3
    def body_fn(carry):
      i, x = carry
      return i + 1, jnp.sin(x)
    def f(x):
      _, y = lax.while_loop(cond_fn, body_fn, (0, x))
      return y

    # even with a policy, we can't save residuals (w/o dynamic shapes)!
    save_cos = lambda prim, *_, **__: str(prim) == 'cos'
    g = jax.checkpoint(f, policy=save_cos)
    jaxpr = api.make_jaxpr(jax.linearize(g, 4.)[1])(1.)
    self.assertIn(' sin ', str(jaxpr))
    self.assertIn(' cos ', str(jaxpr))

  @jtu.thread_unsafe_test()  # logging isn't thread-safe
  def test_remat_residual_logging(self):
    def f(x):
      x = jnp.sin(x)
      x = jnp.cos(x.sum())
      return x

    x = jnp.arange(3.)

    f1 = jax.remat(f)
    f2 = jax.remat(f, policy=lambda *_, **__: True)
    f3 = jax.remat(f, policy=lambda p, *_, **__: str(p) == 'cos')

    prev_level = logging.get_verbosity()
    try:
      logging.set_verbosity('DEBUG')
      with self.assertLogs(level=logging.DEBUG) as l:
        jax.grad(f1)(x)
    finally:
      logging.set_verbosity(prev_level)
    self.assertTrue(any('remat-decorated function saving inputs with shapes:'
                        in line for line in l.output))
    self.assertFalse(any('intermediates' in line for line in l.output))

    prev_level = logging.get_verbosity()
    try:
      logging.set_verbosity('DEBUG')
      with self.assertLogs(level=logging.DEBUG) as l:
        jax.grad(f2)(x)
    finally:
      logging.set_verbosity(prev_level)
    self.assertFalse(any('saving inputs' in line for line in l.output))
    self.assertTrue(any('remat-decorated function saving these intermediates:'
                        in line for line in l.output))
    self.assertTrue(any(' sin ' in line for line in l.output))
    self.assertTrue(any(' cos ' in line for line in l.output))

    prev_level = logging.get_verbosity()
    try:
      logging.set_verbosity('DEBUG')
      with self.assertLogs(level=logging.DEBUG) as l:
        jax.grad(f3)(x)
    finally:
      logging.set_verbosity(prev_level)
    self.assertTrue(any('remat-decorated function saving inputs with shapes:'
                        in line for line in l.output))
    self.assertTrue(any('and saving these intermediates:'
                        in line for line in l.output))
    self.assertFalse(any(' sin ' in line for line in l.output))
    self.assertTrue(any(' cos ' in line for line in l.output))

  def test_excess_precision_hell(self):
    finfo = jnp.finfo('bfloat16')
    eps = finfo.eps

    @jax.custom_vjp
    def dot(x):
      return jnp.dot(x, x)
    def dot_fwd(x):
      return dot(x), None
    def dot_bwd(_, g):
      return g,
    dot.defvjp(dot_fwd, dot_bwd)

    @jax.custom_vjp
    def foo(x):
      return jnp.float32(1.) * x.astype('float32')
    def foo_fwd(x):
      return foo(x), x
    def foo_bwd(x, _):
      return jnp.float32(1.) * x.astype('float32'),
    foo.defvjp(foo_fwd, foo_bwd)

    @jax.jit
    @partial(jax.remat, policy=lambda *_, **__: True)
    def f(x):
      x = dot(x)
      return foo(x)

    x = (jnp.bfloat16(1) + eps) * jnp.eye(2, dtype='bfloat16')
    y, vjp = jax.vjp(f, x)
    y_, = vjp(jnp.ones_like(y))
    self.assertAllClose(y, y_, atol=0, rtol=0)

  def test_excess_precision_hell_narrow_float(self):
    # Like test_excess_precision_hell, with a saved float8_e4m3fn product read
    # through a float16 convert: unless remat pins the saved residual, XLA:CPU
    # computes the product in float16 and hands the reader its unrounded value.
    @jax.custom_vjp
    def square(x):
      return x * x

    square.defvjp(lambda x: (square(x), None), lambda _, g: (g,))

    @jax.custom_vjp
    def foo(x):
      return jnp.float32(1.0) * x.astype('float16').astype('float32')

    def foo_fwd(x):
      return foo(x), x

    def foo_bwd(x, _):
      return (
          (jnp.float32(1.0) * x.astype('float16').astype('float32')).astype(
              x.dtype
          ),
      )

    foo.defvjp(foo_fwd, foo_bwd)

    @jax.jit
    @partial(
        jax.remat, policy=jax.checkpoint_policies.save_only_these_names('y')
    )
    def f(x):
      return foo(checkpoint_name(square(x), 'y'))

    x = jnp.array([1.125, 3.0], jnp.float8_e4m3fn)  # 1.125**2 rounds to 1.25
    y, vjp = jax.vjp(f, x)
    (y_,) = vjp(jnp.ones_like(y))
    self.assertArraysEqual(y, y_.astype(y.dtype))

  def test_saved_narrow_float_residual(self):
    # Remat pins saved residuals with reduce_precision(x, finfo.nexp,
    # finfo.nmant). If XLA lowers an identity reduce_precision as an IEEE-style
    # bit-fiddle in a wider type (with infinities and without subnormals), for
    # float8_e4m3fn it turns the saved values 256..448 into NaN, in the forward
    # value and in the gradient.
    def f(x):
      c = checkpoint_name(x.astype(jnp.float8_e4m3fn), 'c')
      return jnp.sum(c.astype(jnp.float32) * x)

    policy = jax.checkpoint_policies.save_only_these_names('c')
    g = jax.checkpoint(f, policy=policy)
    x = jnp.array([448.0, 1.0], jnp.float32)
    for g_ in [g, jax.jit(g)]:
      y, dx = jax.value_and_grad(g_)(x)
      self.assertArraysEqual(y, np.float32(200705.0))
      self.assertArraysEqual(dx, np.array([896.0, 2.0], np.float32))

  @parameterized.named_parameters(
      {'testcase_name': f'_{np.dtype(dtype).name}', 'dtype': dtype}
      for dtype in [
          dtypes.float8_e3m4,
          dtypes.float8_e4m3,
          dtypes.float8_e4m3b11fnuz,
          dtypes.float8_e4m3fn,
          dtypes.float8_e4m3fnuz,
          dtypes.float8_e5m2,
          dtypes.float8_e5m2fnuz,
          dtypes.float8_e8m0fnu,
          dtypes.float4_e2m1fn,
      ]
  )
  def test_saved_narrow_float_residual_all_values(self, dtype):
    # XLA:CPU computes all of these types, other backends only some of them.
    if (
        not jtu.test_device_matches(['cpu'])
        and dtype not in jtu.supported_dtypes()
    ):
      self.skipTest(f'{np.dtype(dtype).name} is not supported on this backend')
    # Every finite value of dtype (sub-byte floats take a byte each), except
    # float8_e8m0fnu's 2**-127, a float32 denormal that XLA may flush.
    x = np.arange(2 ** dtypes.finfo(dtype).bits, dtype=np.uint8).view(dtype)
    x = x[np.isfinite(x)].astype(np.float32)
    x = x[(x == 0) | (np.abs(x) >= np.finfo(np.float32).tiny)]

    def f(x, w):
      c = checkpoint_name(x.astype(dtype), 'c')
      return c.astype(jnp.float32) * w

    @jax.jit(static_argnums=0)
    def value_and_cotangent(f, x, w):
      y, f_vjp = jax.vjp(partial(f, x), w)
      return y, *f_vjp(jnp.ones_like(y))

    # The casts are exact, so both the value and its cotangent are x.
    policy = jax.checkpoint_policies.save_only_these_names('c')
    for f_ in [f, jax.checkpoint(f, policy=policy)]:
      y, dw = value_and_cotangent(f_, x, np.ones_like(x))
      self.assertArraysEqual(y, x)
      self.assertArraysEqual(dw, x)

  def test_saved_residuals_narrow_float(self):
    def f(x):
      c = checkpoint_name(x.astype(jnp.float8_e4m3fn), 'c')
      return jnp.sum(c.astype(jnp.float32) * x)

    policy = jax.checkpoint_policies.save_only_these_names('c')
    res = saved_residuals(
        jax.checkpoint(f, policy=policy), np.ones(3, np.float32)
    )
    self.assertTrue(any(src.startswith("named 'c'") for _, src in res), res)

  @jtu.sample_product(dtype=jtu.dtypes.complex)
  def test_saved_complex_residual(self, dtype):
    def f(x):
      c = checkpoint_name(x + 1j, 'c')
      return jnp.sum(jnp.real(c * x))

    x = jnp.array([1.0, 2.0], dtype=dtypes.finfo(dtype).dtype)
    g = jax.checkpoint(
        f, policy=jax.checkpoint_policies.save_only_these_names('c'))
    self.assertAllClose(
        jax.jit(jax.value_and_grad(g))(x), jax.value_and_grad(f)(x))

  def test_concreteness_error_includes_user_code(self):
    @jax.remat
    def f(x):
      if x > 0:
        return x
      else:
        return jnp.sin(x)

    try:
      f(3.)
    except TracerBoolConversionError:
      self.assertIn('x > 0', traceback.format_exc())
    else:
      assert False

  def test_concreteness_error_includes_user_code_with_static_argnums(self):
    @partial(jax.remat, static_argnums=(1,))
    def f(x, _):
      if x > 0:
        return x
      else:
        return jnp.sin(x)

    try:
      f(3., 1.)
    except TracerBoolConversionError:
      self.assertIn('x > 0', traceback.format_exc())
    else:
      assert False

  def test_name_stack_annotation(self):
    def g(x, y):
      with jax.named_scope("g"):
        return x @ y

    def g1(x, y):
      with jax.named_scope("g1"):
        t = checkpoint_name(x @ y, "save_me")
      return t

    def f2(x, ws):
      for i, w in enumerate(ws):
        if i % 8 == 1:
          x = g1(x, w)
        else:
          x = g(x, w)
        x = jnp.tanh(x)
      return jnp.sum(x)

    @jax.remat
    def f(x, ws):
      return jax.named_call(jax.jit(f2), name='run_per_expert_shard')(x, ws)

    def make_weight(i):
      if i % 2 == 0:
        return jnp.ones([64, 128])
      else:
        return jnp.ones([128, 64])

    x = jnp.ones([64, 64])
    ws = [make_weight(i) for i in range(2)]

    out = f(x, ws)
    vjp = jax.make_jaxpr(jax.vjp(functools.partial(f, x), ws)[1])(out)

    s = vjp.jaxpr.pretty_print(name_stack=True)
    self.assertEqual(s.count('rematted_computation'), 1)

  def test_remat_partial_cse_prevention(self):
    @partial(jax.remat, prevent_cse=(False, True))
    def layer(W, x):
      res = x @ W
      res += jnp.array([1.0, 2.0, 3.0])  # ensure the jaxpr also contains a const
      return res

    def net(Ws, x):
      for W in Ws:
        x = layer(W, x)
      return x

    def loss(Ws, x):
      return jnp.sum(net(Ws, x)**2)

    Ws = [jnp.ones((3, 3)) for _ in range(2)]
    x = jnp.ones(3)
    txt = jax.jit(jax.grad(loss, (0, 1))).lower(Ws, x).as_text()
    self.assertRegex(txt, r'optimization_barrier %[a-z0-9]+, %[a-z0-9]+ :')

  def test_remat_partial_cse_prevention_all_false(self):
    @partial(jax.remat, prevent_cse=(False, False))
    def layer(W, x):
      return x @ W

    def net(Ws, x):
      for W in Ws:
        x = layer(W, x)
      return x

    def loss(Ws, x):
      return jnp.sum(net(Ws, x)**2)

    Ws = [jnp.ones((3, 3)) for _ in range(2)]
    x = jnp.ones(3)
    jax.jit(jax.grad(loss, (0, 1))).lower(Ws, x).as_text()  # don't crash

  def test_remat_partial_cse_prevention_pytree(self):
    @partial(jax.remat, prevent_cse=({'W': False, 'x': True},))
    def layer(dct):
      return dct['x'] @ dct['W']

    def net(Ws, x):
      for W in Ws:
        x = layer(dict(W=W, x=x))
      return x

    def loss(Ws, x):
      return jnp.sum(net(Ws, x)**2)

    Ws = [jnp.ones((3, 3)) for _ in range(2)]
    x = jnp.ones(3)
    txt = jax.jit(jax.grad(loss, (0, 1))).lower(Ws, x).as_text()
    self.assertRegex(txt, r'optimization_barrier %[a-z0-9]+, %[a-z0-9]+ :')

  def test_remat_partial_cse_prevention_rule_consts(self):
    # rules closing over an array give the jvp, transposed and batched jaxprs
    # consts, which need prevent_cse entries too
    c = jnp.arange(3.)

    @jax.custom_jvp
    def f(x):
      return x * c
    f.defjvp(lambda primals, tangents: (f(*primals), tangents[0] * c))

    @jax.custom_vjp
    def g(x):
      return x * c
    g.defvjp(lambda x: (g(x), None), lambda _, ct: (ct * c,))

    @jax.custom_batching.custom_vmap
    def h(x):
      return x * 2.
    h.def_vmap(lambda axis_size, in_batched, x: (x * 2. + c, True))

    remat = partial(jax.remat, prevent_cse=(False,))
    x = jnp.ones(3)
    self.assertAllClose(jax.jvp(remat(f), (x,), (x,))[1], c)
    self.assertAllClose(jax.grad(lambda x: remat(g)(x).sum())(x), c)
    self.assertAllClose(jax.vmap(remat(h))(x), 2. + c)

  def test_remat_grad_accum_refs(self):
    @jax.remat
    def f(param: jax.Array) -> jax.Array:
      return jnp.sin(param)


    param = jnp.array(2.0, dtype=jnp.float32)
    loss, vjp_fn = jax.vjp(f, param)
    grad_ref = jax.ref.new_ref(jnp.zeros_like(param))

    vjp_fn.with_refs(grad_ref)(jnp.array(1.0, dtype=param.dtype))

    np.testing.assert_allclose(loss, f(param))
    np.testing.assert_allclose(jax.ref.get(grad_ref), jax.grad(f)(param))


@jtu.with_config(jax_remat3=True, jax_remat_barrier_no_cotangents=False)
class Remat3Test(RematTest):
  # The original versions of these tests used a "save cosine" policy that can't
  # be expressed the same way with remat3. Instead, we use custom_vjp.defremat.
  @config.custom_vjp3(True)
  def test_remat_custom_policy_save_cos(self):
    sin = self._sin_with_defremat(save_cos=True)
    f = jax.remat(lambda x: sin(sin(x)))
    _, f_lin = api.linearize(f, 1.)
    jaxpr_text = str(jax.jit(f_lin).trace(1.).jaxpr)
    self.assertNotIn(' sin ', jaxpr_text)
    self.assertNotIn(' cos ', jaxpr_text)
    jtu.check_grads(f, (3.,), order=2, modes=['rev'])

  def _sin_with_defremat(self, save_cos):
    # a sin that, when rematerialized, saves its cosine only if save_cos is set
    def sin_fwd(x):
      return jnp.sin(x), (jnp.cos(x) if save_cos else None)
    def sin_rem(cos_x, x):
      return jnp.sin(x), (jnp.cos(x) if cos_x is None else cos_x)
    def sin_bwd(cos_x, g):
      return cos_x * g,
    sin = jax.custom_vjp(jnp.sin)
    sin.defremat(sin_fwd, sin_rem, sin_bwd)
    return sin

  @config.custom_vjp3(True)
  def test_remat_of_scan_funky_custom_jvp(self):
    def scan_apply(f, x):
      y, _ = lax.scan(lambda x, _: (f(x), None), x, None, length=1)
      return y

    sin = self._sin_with_defremat(save_cos=True)
    f = jax.checkpoint(partial(scan_apply, sin))
    jtu.check_grads(f, (3.,), order=2, modes=['rev'])
    _, f_lin = api.linearize(f, 4.)
    jaxpr_text = str(jax.jit(f_lin).trace(1.).jaxpr)
    self.assertEqual(jaxpr_text.count(' sin '), 0)
    self.assertEqual(jaxpr_text.count(' cos '), 0)

    sin = self._sin_with_defremat(save_cos=False)
    f = jax.checkpoint(partial(scan_apply, sin))
    jtu.check_grads(f, (3.,), order=2, modes=['rev'])
    jaxpr = api.make_jaxpr(api.linearize(f, 4.)[1])(1.)
    jaxpr_text = str(jaxpr)
    self.assertEqual(jaxpr_text.count(' sin '), 1)  # +1 b/c dce fixed point
    self.assertEqual(jaxpr_text.count(' cos '), 1)

    f = jax.checkpoint(lambda x: scan_apply(sin, scan_apply(sin, x)))
    jtu.check_grads(f, (3.,), order=2, modes=['rev'])
    jaxpr = api.make_jaxpr(api.linearize(f, 4.)[1])(1.)
    jaxpr_text = str(jaxpr)
    self.assertEqual(jaxpr_text.count(' sin '), 2)  # +1 b/c dce fixed point
    self.assertEqual(jaxpr_text.count(' cos '), 2)

  @config.custom_vjp3(True)
  def test_remat_of_cond_funky_custom_jvp(self):
    def cond_apply(f, x):
      return lax.cond(x.sum() > -jnp.inf, f, lambda x: x, x)

    sin = self._sin_with_defremat(save_cos=True)
    f = jax.checkpoint(partial(cond_apply, sin))
    jtu.check_grads(f, (3.,), order=2, modes=['rev'])
    jaxpr = api.make_jaxpr(api.linearize(f, 4.)[1])(1.)
    jaxpr_text = str(jaxpr)
    self.assertEqual(jaxpr_text.count(' sin '), 0)
    self.assertEqual(jaxpr_text.count(' cos '), 0)

    sin = self._sin_with_defremat(save_cos=False)
    f = jax.checkpoint(partial(cond_apply, sin))
    jtu.check_grads(f, (3.,), order=2, modes=['rev'])
    jaxpr = api.make_jaxpr(api.linearize(f, 4.)[1])(1.)
    jaxpr_text = str(jaxpr)
    self.assertEqual(jaxpr_text.count(' sin '), 0)
    self.assertEqual(jaxpr_text.count(' cos '), 1)

    f = jax.checkpoint(lambda x: cond_apply(sin, cond_apply(sin, x)))
    jtu.check_grads(f, (3.,), order=2, modes=['rev'])
    jaxpr = api.make_jaxpr(api.linearize(f, 4.)[1])(1.)
    jaxpr_text = str(jaxpr)
    self.assertEqual(jaxpr_text.count(' sin '), 1)
    self.assertEqual(jaxpr_text.count(' cos '), 2)

  def test_remat_of_cond_funky_custom_jvp2(self):
    raise unittest.SkipTest()

  @config.custom_vjp3(True)
  def test_remat_of_cond_policy(self):
    sin = self._sin_with_defremat(save_cos=True)
    f = jax.checkpoint(lambda x: lax.cond(x > 0, sin, lambda x: x, x))
    jtu.check_grads(f, (3.,), order=2, modes=['rev'])
    _, f_lin = api.linearize(f, 4.)
    jaxpr_text = str(jax.jit(f_lin).trace(1.).jaxpr)
    self.assertEqual(jaxpr_text.count(' sin '), 0)
    self.assertEqual(jaxpr_text.count(' cos '), 0)

  def test_remat_of_scan_funky_custom_jvp2(self):
    raise unittest.SkipTest()

  @config.custom_vjp3(True)
  def test_remat_of_scan_policy(self):
    sin = self._sin_with_defremat(save_cos=True)
    to_scan = lambda c, _: (sin(c), sin(c))
    f = jax.checkpoint(lambda x: lax.scan(to_scan, x, None, length=3))
    jtu.check_grads(f, (3.,), order=2, modes=['rev'])
    jaxpr = api.make_jaxpr(api.linearize(f, 4.)[1])(1.)
    jaxpr_text = str(jaxpr)
    self.assertEqual(jaxpr_text.count(' sin '), 0)
    self.assertEqual(jaxpr_text.count(' cos '), 0)


  def test_remat_output_to_residual_forwarding(self):
    # When a saved residual is also a primal output, the fwd jaxpr shouldn't
    # return it twice; the wiring in fwds records the forwarding instead.
    from jax._src.interpreters import remat as remat_internal

    def body(x):
      return checkpoint_name(jnp.sin(x), 'y')

    jaxpr = jax.jit(body).trace(1.).jaxpr
    policy = jax.checkpoint_policies.save_only_these_names('y')
    fwd_jaxpr, _, fwds = remat_internal.remat_jaxpr(
        jaxpr, policy, custom_vjp_rules=True, allow_fwds=True)
    self.assertEqual(fwds, [0])
    self.assertLen(fwd_jaxpr.outvars, len(jaxpr.jaxpr.outvars))

    f = jax.remat(lambda x: jax.jit(body)(x), policy=policy)
    self.assertAllClose(api.grad(f)(1.), jnp.cos(1.), check_dtypes=False)

  def test_remat_of_jit_output_to_residual_forwarding(self):
    # Like test_remat_output_to_residual_forwarding, but through the jit remat
    # rule: the saved value is both a bwd residual (for y * y) and demanded by
    # a consumer of the primal output (for a ** 2), so without forwarding the
    # jit eqn in the traced vjp jaxpr would carry a duplicated live output.
    policy = jax.checkpoint_policies.save_only_these_names('y')
    @partial(jax.remat, policy=policy)
    def f(x):
      y = jax.jit(lambda: checkpoint_name(jnp.sin(x), 'y'))()
      return y, y * y
    def g(x):
      a, b = f(x)
      return a ** 2 + b

    jaxpr = api.make_jaxpr(lambda x: api.vjp(g, x))(1.)
    [jit_eqn] = [e for e in jaxpr.eqns if e.primitive.name == 'jit']
    self.assertLen(jit_eqn.outvars, 1)

    def g_ref(x):
      a, b = jnp.sin(x), jnp.sin(x) * jnp.sin(x)
      return a ** 2 + b
    self.assertAllClose(api.grad(g)(1.), api.grad(g_ref)(1.),
                        check_dtypes=False)

  def test_remat_residual_logging(self): pass

  # The latter part of RematTest.test_remat_eval_counter used core.call_p, which
  # need not be supported by remat3.
  def test_remat_eval_counter(self):
    # https://github.com/jax-ml/jax/issues/2737
    add_one_p = core.Primitive('add_one')
    add_one = add_one_p.bind

    num_evals = 0

    @contextmanager
    def assertEvals(n):
      start = num_evals
      yield
      assert num_evals - start == n

    def add_one_impl(x):
      nonlocal num_evals
      num_evals += 1
      return x + 1
    add_one_p.def_impl(add_one_impl)

    def add_one_jvp(pin, tin):
      pout = add_one(pin[0])
      return pout, pout * tin[0]
    ad.primitive_jvps[add_one_p] = add_one_jvp

    add_one_p.def_abstract_eval(lambda x: x)

    v = np.zeros((1,))

    f = jax.remat(add_one)
    g = jax.remat(lambda x: add_one(f(x)))

    # 2 calls needed to evaluate g
    with assertEvals(2):
      _, vjp = jax.vjp(g, v)
    # 2 calls made while transposing g, 1 call made while transposing f
    with assertEvals(3):
      vjp(v)

  @config.custom_vjp3(True)
  def test_custom_vjp_with_checkpoint_name_in_fwd(self):
    assert jax.config.jax_custom_vjp3
    sin = jax.custom_vjp(jnp.sin)
    def fwd(x):
      return jnp.sin(x), checkpoint_name_fwd(jnp.cos(x), 'cos')
    def bwd(cos_x, g):
      return cos_x * g,
    sin.defvjp(fwd, bwd)

    def fwd_bwd_jaxpr_strs(f, *args):
      fwd_jaxpr = jax.jit(partial(jax.vjp, f)).trace(*args).lojax.jaxpr
      fwd_jaxpr, _ = pe.dce_jaxpr(fwd_jaxpr, True)
      fwd_str = fwd_jaxpr.pretty_print(use_color=False)

      y, f_vjp = jax.vjp(f, *args)
      bwd_jaxpr = jax.jit(f_vjp).trace(y).lojax.jaxpr
      bwd_jaxpr, _ = pe.dce_jaxpr(bwd_jaxpr, True)
      bwd_str = bwd_jaxpr.pretty_print(use_color=False)

      return fwd_str, bwd_str

    policy = jax.checkpoint_policies.save_only_these_names('cos')
    f = jax.remat(sin, policy=policy)
    fwd_str, bwd_str = fwd_bwd_jaxpr_strs(f, jnp.arange(3.))
    self.assertIn('cos ', fwd_str)
    self.assertNotIn('cos ', bwd_str)
    jtu.check_grads(f, (3.,), order=2, modes=['rev'])

    f = jax.remat(sin)
    fwd_str, bwd_str = fwd_bwd_jaxpr_strs(f, jnp.arange(3.))
    self.assertNotIn('cos', fwd_str)
    self.assertIn('cos ', bwd_str)
    jtu.check_grads(f, (3.,), order=2, modes=['rev'])

  @config.custom_vjp3(True)
  def test_custom_vjp_with_checkpoint_name_in_fwd_static_argnums(self):
    # Like the above test, but exercises nondiff_argnums
    assert jax.config.jax_custom_vjp3
    sin = jax.custom_vjp(lambda _, x: jnp.sin(x), nondiff_argnums=(0,))
    def fwd(_, x):
      return jnp.sin(x), checkpoint_name_fwd(jnp.cos(x), 'cos')
    def bwd(_, cos_x, g):
      return cos_x * g,
    sin.defvjp(fwd, bwd)

    def fwd_bwd_jaxpr_strs(f, *args):
      fwd_jaxpr = jax.jit(partial(jax.vjp, f)).trace(*args).lojax.jaxpr
      fwd_jaxpr, _ = pe.dce_jaxpr(fwd_jaxpr, True)
      fwd_str = fwd_jaxpr.pretty_print(use_color=False)

      y, f_vjp = jax.vjp(f, *args)
      bwd_jaxpr = jax.jit(f_vjp).trace(y).lojax.jaxpr
      bwd_jaxpr, _ = pe.dce_jaxpr(bwd_jaxpr, True)
      bwd_str = bwd_jaxpr.pretty_print(use_color=False)

      return fwd_str, bwd_str

    policy = jax.checkpoint_policies.save_only_these_names('cos')
    f = jax.remat(partial(sin, 'hi'), policy=policy)
    fwd_str, bwd_str = fwd_bwd_jaxpr_strs(f, jnp.arange(3.))
    self.assertIn('cos ', fwd_str)
    self.assertNotIn('cos ', bwd_str)
    jtu.check_grads(f, (3.,), order=2, modes=['rev'])

    f = jax.remat(partial(sin, 'hi'))
    fwd_str, bwd_str = fwd_bwd_jaxpr_strs(f, jnp.arange(3.))
    self.assertNotIn('cos', fwd_str)
    self.assertIn('cos ', bwd_str)
    jtu.check_grads(f, (3.,), order=2, modes=['rev'])

  @config.custom_vjp3(True)
  def test_checkpoint_name_combined_policy(self):
    # save_from_both_policies returns a plain callable policy, not one of the
    # name-based policy classes; both plain checkpoint_name and names inside
    # custom_vjp fwd rules must honor it via the policy(prim, ...) protocol.
    policy = jax.checkpoint_policies.save_from_both_policies(
        jax.checkpoint_policies.save_only_these_names('cos'),
        jax.checkpoint_policies.save_only_these_names('other'))
    x = jnp.arange(3.)

    def bwd_recomputes_cos(f):
      y, f_vjp = jax.vjp(f, x)
      jaxpr = jax.jit(f_vjp).trace(y).lojax.jaxpr
      jaxpr, _ = pe.dce_jaxpr(jaxpr, True)
      return '= cos' in jaxpr.pretty_print(use_color=False)

    def plain(z):
      return z * checkpoint_name(jnp.cos(z), 'cos')
    self.assertFalse(bwd_recomputes_cos(jax.remat(plain, policy=policy)))

    sin = jax.custom_vjp(jnp.sin)
    def fwd(z):
      return jnp.sin(z), checkpoint_name_fwd(jnp.cos(z), 'cos')
    def bwd(c, g):
      return c * g,
    sin.defvjp(fwd, bwd)
    self.assertFalse(bwd_recomputes_cos(jax.remat(sin, policy=policy)))
    jtu.check_grads(jax.remat(sin, policy=policy), (3.,), order=2,
                    modes=['rev'])

  def test_checkpoint_name_zero_tangent_residuals(self):
    pos = jnp.arange(3.)
    policy = jax.checkpoint_policies.save_only_these_names('scale')
    def f(x):
      return x * checkpoint_name(jnp.cos(pos * 2.0), 'scale')

    x = jnp.ones(3)
    for block in [f, jax.jit(f)]:
      _, f_vjp = jax.vjp(jax.remat(block, policy=policy), x)
      leaves = jax.tree.leaves(f_vjp)
      self.assertLen(leaves, 1)
      self.assertArraysAllClose(leaves[0], jnp.cos(pos * 2.0))

    g = jax.remat(
        lambda x: (x * x * checkpoint_name(jnp.cos(pos * 2.0), 'scale')).sum(),
        policy=policy)
    g2 = jax.grad(lambda x: jax.grad(g)(x).sum())(x)
    self.assertArraysAllClose(g2, 2 * jnp.cos(pos * 2.0))

  @config.custom_vjp3(True)
  def test_custom_vjp_saved_residual_is_vjp_pytree_leaf(self):
    sin = jax.custom_vjp(jnp.sin)
    def fwd(x):
      return jnp.sin(x), checkpoint_name_fwd(jnp.cos(x), 'cos')
    def bwd(c, g):
      return c * g,
    sin.defvjp(fwd, bwd)

    policy = jax.checkpoint_policies.save_only_these_names('cos')
    x = jnp.arange(3.)
    for block in [sin, jax.jit(sin)]:
      _, f_vjp = jax.vjp(jax.remat(block, policy=policy), x)
      leaves = jax.tree.leaves(f_vjp)
      # Exactly the named value is saved, with or without a jit boundary:
      # checkpoint_name_fwd stages the value directly, so no recompute branch
      # drags the input x in as an extra residual.
      self.assertLen(leaves, 1)
      self.assertArraysAllClose(leaves[0], jnp.cos(x))
      x_bar, = f_vjp(jnp.ones_like(x))
      self.assertArraysAllClose(x_bar, jnp.cos(x))

  @config.custom_vjp3(True)
  def test_defremat_nested_remat(self):
    x = jnp.arange(3.)

    def bwd_recomputes_cos(f):
      y, f_vjp = jax.vjp(f, x)
      jaxpr = jax.jit(f_vjp).trace(y).lojax.jaxpr
      jaxpr, _ = pe.dce_jaxpr(jaxpr, True)
      return '= cos' in jaxpr.pretty_print(use_color=False)

    for save_cos in [True, False]:
      sin = self._sin_with_defremat(save_cos)
      self.assertEqual(bwd_recomputes_cos(jax.remat(jax.remat(sin))),
                       not save_cos)


  @config.custom_vjp3(True)
  def test_remat_combined_dots_and_names_policy(self):
    policy = jax.checkpoint_policies.save_from_both_policies(
        jax.checkpoint_policies.checkpoint_dots,
        jax.checkpoint_policies.save_only_these_names('named_sin'))

    @partial(jax.remat, policy=policy)
    def f(x):
      y = jnp.dot(x, x, precision=lax.Precision.HIGHEST)
      z = checkpoint_name(jnp.sin(y), 'named_sin')
      return jnp.dot(z, z, precision=lax.Precision.HIGHEST)

    x = jnp.ones((2, 2))
    out, f_vjp = jax.vjp(f, x)
    bwd_jaxpr = jax.jit(f_vjp).trace(out).lojax.jaxpr
    bwd_jaxpr, _ = pe.dce_jaxpr(bwd_jaxpr, True)
    bwd_str = bwd_jaxpr.pretty_print(use_color=False)
    # sin was saved by name, and the first dot was saved by checkpoint_dots
    self.assertNotIn('= sin', bwd_str)
    self.assertEqual(bwd_str.count('dot_general'), 4)
    jtu.check_grads(f, (x,), order=2, modes=['rev'])

  @config.custom_vjp3(True)
  def test_remat_vmap_checkpoint_name_and_custom_vjp(self):
    policy = jax.checkpoint_policies.save_only_these_names('cos')
    xs = jnp.ones((4,))

    @partial(jax.remat, policy=policy)
    def f_name(xs):
      return jax.vmap(lambda x: checkpoint_name(jnp.cos(x), 'cos') * x)(xs)

    y, f_vjp = jax.vjp(f_name, xs)
    bwd_jaxpr = jax.jit(f_vjp).trace(y).lojax.jaxpr
    bwd_jaxpr, _ = pe.dce_jaxpr(bwd_jaxpr, True)
    self.assertNotIn('= cos', bwd_jaxpr.pretty_print(use_color=False))
    jtu.check_grads(f_name, (xs,), order=2, modes=['rev'])

    sin = jax.custom_vjp(jnp.sin)
    def fwd(x):
      return jnp.sin(x), checkpoint_name_fwd(jnp.cos(x), 'cos')
    def bwd(c, g):
      return c * g,
    sin.defvjp(fwd, bwd)

    @partial(jax.remat, policy=policy)
    def f_cvjp(xs):
      return jax.vmap(sin)(xs)

    y, f_vjp = jax.vjp(f_cvjp, xs)
    bwd_jaxpr = jax.jit(f_vjp).trace(y).lojax.jaxpr
    bwd_jaxpr, _ = pe.dce_jaxpr(bwd_jaxpr, True)
    self.assertNotIn('= cos', bwd_jaxpr.pretty_print(use_color=False))
    jtu.check_grads(f_cvjp, (xs,), order=2, modes=['rev'])

    closed_jaxpr = jax.make_jaxpr(
        lambda x: checkpoint_name(jnp.cos(x), 'cos') * x)(xs)
    @partial(jax.remat, policy=policy)
    def f_eval_jaxpr(xs):
      y, = eval_jaxpr_p.bind(xs, call_jaxpr=closed_jaxpr)
      return y
    y, f_vjp = jax.vjp(f_eval_jaxpr, xs)
    bwd_jaxpr = jax.jit(f_vjp).trace(y).lojax.jaxpr
    bwd_jaxpr, _ = pe.dce_jaxpr(bwd_jaxpr, True)
    self.assertNotIn('= cos', bwd_jaxpr.pretty_print(use_color=False))
    jtu.check_grads(f_eval_jaxpr, (xs,), order=2, modes=['rev'])

  @config.custom_vjp3(True)
  def test_custom_vjp_layered_outermost_policy_wins(self):
    sin = jax.custom_vjp(jnp.sin)
    def fwd(x):
      return jnp.sin(x), checkpoint_name_fwd(jnp.cos(x), 'cos')
    def bwd(cos_x, g):
      return cos_x * g,
    sin.defvjp(fwd, bwd)
    policy = jax.checkpoint_policies.save_only_these_names('cos')
    x = jnp.arange(3.)

    def bwd_recomputes_cos(f):
      y, f_vjp = jax.vjp(f, x)
      jaxpr = jax.jit(f_vjp).trace(y).lojax.jaxpr
      jaxpr, _ = pe.dce_jaxpr(jaxpr, True)
      return '= cos' in jaxpr.pretty_print(use_color=False)

    self.assertFalse(bwd_recomputes_cos(
        jax.remat(jax.remat(sin), policy=policy)))
    self.assertTrue(bwd_recomputes_cos(
        jax.remat(jax.remat(sin, policy=policy))))
    jtu.check_grads(jax.remat(jax.remat(sin), policy=policy), (3.,),
                    order=2, modes=['rev'])

  @config.custom_vjp3(True)
  def test_custom_vjp_offload_names_in_fwd_jaxpr(self):
    # Jaxpr-level check like test_remat_offload_names_jaxpr, but with the
    # named values inside a custom_vjp fwd rule: the offloaded residual is
    # device_put to the offload destination on the fwd pass and saved there,
    # then device_put back on the bwd pass.
    policy = jax.checkpoint_policies.save_and_offload_only_these_names(
        names_which_can_be_saved=['cos'], names_which_can_be_offloaded=['sin2'],
        offload_src='device', offload_dst='pinned_host')

    sin = jax.custom_vjp(jnp.sin)
    def fwd(x):
      return jnp.sin(x), (checkpoint_name_fwd(jnp.cos(x), 'cos'),
                          checkpoint_name_fwd(jnp.sin(x * 2), 'sin2'))
    def bwd(res, g):
      cos_x, sin_2x = res
      return (cos_x + 0 * sin_2x) * g,
    sin.defvjp(fwd, bwd)

    f = jax.remat(sin, policy=policy)
    jaxpr_text = str(api.make_jaxpr(api.grad(lambda x: f(x).sum()))(jnp.arange(16.)))
    self.assertEqual(jaxpr_text.count('MemorySpace.Host'), 1)
    self.assertEqual(jaxpr_text.count('MemorySpace.Device'), 1)

  def test_remat_dce_input_to_output_forwarding(self):
    traced = jax.jit(lambda x, y: (x, x * y)).trace(
        jnp.float32(1.), jnp.float32(2.))
    used, _, rem = ad_checkpoint.dce(traced, None)
    self.assertEqual(used, [True, True])
    self.assertLen(rem.func.args[0].outvars, 1)
    self.assertAllClose(rem(jnp.float32(3.), jnp.float32(4.)), (3., 12.),
                        check_dtypes=False)

    # a forwarding source is kept even if the pruned jaxpr doesn't use it
    traced = jax.jit(lambda x, y: (x, y * y)).trace(
        jnp.float32(1.), jnp.float32(2.))
    used, _, rem = ad_checkpoint.dce(traced, None)
    self.assertEqual(used, [True, True])
    self.assertLen(rem.func.args[0].invars, 1)
    self.assertAllClose(rem(jnp.float32(3.), jnp.float32(4.)), (3., 16.),
                        check_dtypes=False)

  def test_remat_partial_cse_prevention_pytree_prefix_forms(self):
    # remat3 accepts a pytree prefix or an isomorphic tuple-tree prefix
    # (tuples matched against containers by their number of children)
    for prevent_cse in [({'W': False, 'x': True},), ((False, True),)]:
      @partial(jax.remat, prevent_cse=prevent_cse)
      def layer(dct):
        return dct['x'] @ dct['W']

      def net(Ws, x):
        for W in Ws:
          x = layer(dict(W=W, x=x))
        return x

      def loss(Ws, x):
        return jnp.sum(net(Ws, x)**2)

      Ws = [jnp.ones((3, 3)) for _ in range(2)]
      x = jnp.ones(3)
      txt = jax.jit(jax.grad(loss, (0, 1))).lower(Ws, x).as_text()
      self.assertRegex(txt, r'optimization_barrier %[a-z0-9]+, %[a-z0-9]+ :')

  def test_remat_computed_residuals_cse_prevention(self):
    # computed (policy-saved) residuals are always barriered when any cse
    # prevention is on, even if no primal is selected: e.g. for
    # remat(lambda x: sin(x) ** 2), the sin recompute must not be cse'd with
    # the primal sin, and the ** 2 consumer puts sin(x) in the
    # computed-residuals slot
    @partial(jax.remat, policy=jax.checkpoint_policies.dots_saveable,
             prevent_cse=(False, False))
    def layer(W, x):
      return jnp.tanh(x @ W)

    W, x = jnp.ones((3, 3)), jnp.ones(3)
    f = jax.grad(lambda W, x: layer(W, x).sum(), (0, 1))
    txt = jax.jit(f).lower(W, x).as_text()
    self.assertRegex(txt, r'optimization_barrier %[a-z0-9]+, %[a-z0-9]+ :')
    with config.remat_barrier_no_cotangents(True):
      txt = jax.jit(f).lower(W, x).as_text()
      self.assertRegex(txt, r'optimization_barrier %[a-z0-9]+ :')
      self.assertNotRegex(txt, r'optimization_barrier %[a-z0-9]+, %')

  def test_remat_cse_prevention_no_cotangents_flag(self):
    # under the upgrade flag, barriers never pin cotangents, and scalar True
    # is equivalent to an all-True tuple
    def loss(W, x):
      return jnp.sum(layer(W, x)**2)

    W, x = jnp.ones((3, 3)), jnp.ones(3)
    with config.remat_barrier_no_cotangents(True):
      for prevent_cse in [True, (True, True)]:
        layer = jax.remat(lambda W, x: x @ W, prevent_cse=prevent_cse)
        txt = jax.jit(jax.grad(loss, (0, 1))).lower(W, x).as_text()
        # both saved primals pinned together, but not the cotangent
        self.assertRegex(txt, r'optimization_barrier %[a-z0-9]+, %[a-z0-9]+ :')
        self.assertNotRegex(txt,
                            r'optimization_barrier %[a-z0-9]+, %[a-z0-9]+, %')

  def test_remat_unhashable_static_argnums(self):
    # unhashable static values are closed over rather than hashed
    @partial(jax.remat, static_argnums=1)
    def f(x, static_dict):
      return x * static_dict['scale']

    x = jnp.ones(4)
    g = jax.grad(lambda x: jnp.sum(f(x, {'scale': 2.0})))(x)
    self.assertAllClose(g, jnp.full(4, 2.), check_dtypes=False)

    @partial(jax.checkpoint, static_argnames='cfg')
    def h(x, cfg):
      return x * cfg['scale']

    g = jax.grad(lambda x: jnp.sum(h(x, cfg={'scale': 3.0})))(x)
    self.assertAllClose(g, jnp.full(4, 3.), check_dtypes=False)

  def test_remat_eqn_dce(self):
    @jax.remat
    def f(x, y):
      return jnp.sin(x), jnp.cos(y)

    jaxpr = jax.make_jaxpr(f)(jnp.float32(1.), jnp.float32(2.))
    dced, used_ins = pe.dce_jaxpr(jaxpr, [True, False])
    self.assertEqual(used_ins, [True, False])
    eqn, = dced.eqns
    self.assertEqual(eqn.primitive.name, 'call_hi_primitive')
    self.assertLen(eqn.invars, 1)
    self.assertLen(eqn.outvars, 1)
    out, = core.eval_jaxpr(dced, dced.consts, jnp.float32(3.))
    self.assertAllClose(out, jnp.sin(3.), check_dtypes=False)

    # with all outputs used, the primitive is unchanged
    dced2, used_ins2 = pe.dce_jaxpr(jaxpr, [True, True])
    self.assertEqual(used_ins2, [True, True])
    eqn2, = dced2.eqns
    self.assertIs(eqn2.params['_prim'], jaxpr.eqns[0].params['_prim'])

  def test_remat_expand_stages_call_without_inlining(self):
    # expand binds eval_jaxpr_p, staging a single eval_jaxpr eqn rather than
    # retracing the body, so lowering work doesn't scale with the jaxpr size
    @jax.remat
    def f(x):
      for _ in range(10):
        x = jnp.sin(x)
      return x

    hi = jax.jit(f).trace(1.).jaxpr
    lo = pe.lower_jaxpr2(hi.jaxpr)
    eqn, = lo.eqns
    self.assertIs(eqn.primitive, pe.eval_jaxpr_p)
    self.assertLen(eqn.params['call_jaxpr'].eqns, 10)

  def test_remat_expand_stages_call_without_inlining_high_jaxpr(self):
    # a high (here nested-remat) body is lowered and staged as a single
    # eval_jaxpr call rather than inlined
    inner = jax.remat(lambda x: jnp.cos(jnp.cos(x)))

    @jax.remat
    def f(x):
      for _ in range(10):
        x = jnp.sin(x)
      return inner(x)

    hi = jax.jit(f).trace(1.).jaxpr
    lo = pe.lower_jaxpr2(hi.jaxpr)
    eqn, = lo.eqns
    self.assertIs(eqn.primitive, pe.eval_jaxpr_p)
    self.assertLen(eqn.params['call_jaxpr'].eqns, 11)  # 10 sins + inner call

  @jtu.thread_unsafe_test()  # toggles process-global GC
  def test_remat_lowering_independent_of_gc(self):
    # https://github.com/jax-ml/jax/issues/43435
    def lowered_text(collect):
      @partial(jax.remat, policy=jax.checkpoint_policies.checkpoint_dots)
      def body(x, w):
        m = jnp.dot(x, x)
        n = jnp.dot(w, w)
        cycle = [m * n]
        cycle.append(cycle)
        del cycle
        if collect:
          gc.collect()
        return jnp.sin(n) + m * n
      g = jax.jit(jax.grad(lambda x, w: body(x, w).sum(), argnums=(0, 1)))
      s = jax.ShapeDtypeStruct((4, 4), jnp.float32)
      traced = g.trace(s, s)
      return str(traced.jaxpr), traced.lower().as_text()

    was_enabled = gc.isenabled()
    gc.collect()
    gc.disable()
    try:
      jaxpr_without_gc, mlir_without_gc = lowered_text(False)
      jaxpr_with_gc, mlir_with_gc = lowered_text(True)
    finally:
      if was_enabled:
        gc.enable()
    self.assertEqual(jaxpr_without_gc, jaxpr_with_gc)
    self.assertEqual(mlir_without_gc, mlir_with_gc)


@jtu.with_config(jax_pprint_use_color=False)
class JaxprTest(jtu.JaxTestCase):

  def test_scalar_literals(self):
    jaxpr = api.make_jaxpr(lambda x: x + 2)(42)
    self.assertLen(jaxpr.constvars, 0)

  def test_abstract_inputs(self):
    jaxpr = api.make_jaxpr(lambda x: x + 2.)(
        types.SimpleNamespace(shape=(), dtype=np.dtype(np.float32)))
    self.assertEqual(jaxpr.in_avals[0].shape, ())
    self.assertEqual(jaxpr.in_avals[0].dtype, np.float32)

  def test_const(self):
    def fun(x):
      return (x, 1., np.zeros(1, dtype=jnp.float32))

    dtype = "f64" if config.enable_x64.value else "f32"
    expected = f"{{ lambda a:f32[1]; b:f32[]. let  in (b, 1.0:{dtype}[], a) }}"
    jaxpr = api.make_jaxpr(fun)(jnp.float32(0.))
    self.assertMultiLineStrippedEqual(expected, str(jaxpr))

  def test_non_scalar_const(self):
    def fun(x):
      return (x, np.zeros(3, dtype=jnp.float32))

    expected = "{ lambda a:f32[3]; b:f32[]. let  in (b, a) }"
    jaxpr = api.make_jaxpr(fun)(jnp.float32(0.))
    self.assertMultiLineStrippedEqual(expected, str(jaxpr))

  def test_cond(self):
    def f(x):
      return lax.cond(x >= 0.,
                      lambda xt, _: xt + x,
                      lambda _, xf: xf - x,
                      x + 1.,
                      x + 2.)
    expected = """{ lambda ; a:f32[]. let
    b:bool[] = ge a 0.0:f32[]
    c:f32[] = add a 1.0:f32[]
    d:f32[] = add a 2.0:f32[]
    e:i32[] = convert_element_type[new_dtype=int32 weak_type=False] b
    f:f32[] = cond[
      branches=(
        { lambda ; g:f32[] h:f32[] i:f32[]. let j:f32[] = sub i g in (j,) }
        { lambda ; k:f32[] l:f32[] m:f32[]. let n:f32[] = add l k in (n,) }
      )
    ] e a c d
  in (f,) }"""
    jaxpr = api.make_jaxpr(f)(jnp.float32(3.))
    self.assertMultiLineStrippedEqual(expected, str(jaxpr))

  def test_make_jaxpr_static_argnums(self):
    def f(x, y):
      return x + y

    jaxpr = api.make_jaxpr(f, static_argnums=(1,))(2, 3)
    self.assertIn('3', str(jaxpr))

  def test_make_jaxpr_return_shape(self):
    _, shape_tree = api.make_jaxpr(lambda x: (x + 1, jnp.zeros(2, jnp.float32)),
                                   return_shape=True)(jnp.int32(1))
    expected = (api.ShapeDtypeStruct(shape=(), dtype=jnp.int32),
                api.ShapeDtypeStruct(shape=(2,), dtype=jnp.float32))
    self.assertEqual(shape_tree, expected)

  def test_make_jaxpr_axis_env(self):
    def f(x):
      return x - lax.psum(x, 'i')
    jaxpr = api.make_jaxpr(f, axis_env=[('i', 4)])(2)
    self.assertIn('psum', str(jaxpr))

  def test_weak_type_jit_invariance(self):
    y = jnp.broadcast_to(3., (3,))
    self.assertTrue(y.aval.weak_type)

    def f():
      return lax.convert_element_type(y, 'float32')

    self.assertEqual(f().aval.weak_type, api.jit(f)().aval.weak_type)

  def test_elide_trivial_convert_element_types(self):
    # since we apply convert_element_type to a numpy.ndarray, the primitive is
    # still bound and thus would appear in the jaxpr if we didn't clean it up
    if config.enable_x64.value:
      x = np.arange(3, dtype='float64')
    else:
      x = np.arange(3, dtype='float32')

    cet = partial(lax.convert_element_type, new_dtype=x.dtype)
    jaxpr = api.make_jaxpr(lambda: cet(cet(cet(x))))()
    self.assertLen(jaxpr.eqns, 0)

  def test_elide_trivial_broadcasts(self):
    # since we apply broadcast to a numpy.ndarray, the primitive is still bound
    # and thus would appear in the jaxpr if we didn't clean it up
    jaxpr = api.make_jaxpr(lambda: lax.broadcast(np.float32(3), ()))()
    self.assertLen(jaxpr.eqns, 0)

  def test_convert_element_type_literal_constant_folding(self):
    # this convert_element_type is nontrivial, but because it's on a scalar we
    # constant-fold it
    cet = partial(lax.convert_element_type, new_dtype='float16')
    jaxpr = api.make_jaxpr(lambda: cet(3.))()
    self.assertLen(jaxpr.eqns, 0)

  def test_eqn_repr_with_no_lhs(self):
    def f(x):
      jax.debug.print("{}", x)
      return x
    jaxpr = jax.make_jaxpr(f)(np.int32(0))
    self.assertEqual(jaxpr.eqns[0].primitive, debugging.debug_print_p)
    self.assertStartsWith(str(jaxpr.eqns[0]), "debug_print[")


class DCETest(jtu.JaxTestCase):

  def assert_dce_result(self, jaxpr: core.Jaxpr, used_outputs: list[bool],
                        expected_used_inputs: list[bool],
                        expected_num_eqns: int | None = None,
                        check_diff: bool = True):
    jaxpr_dce, used_inputs = pe.dce_jaxpr(jaxpr, used_outputs)
    core.check_jaxpr(jaxpr_dce)
    self.assertEqual(used_inputs, expected_used_inputs)
    if expected_num_eqns is not None:
      all_jaxprs = it.chain([jaxpr_dce], core.subjaxprs(jaxpr_dce))
      num_eqns = sum(len(subjaxpr.eqns) for subjaxpr in all_jaxprs)
      if num_eqns != expected_num_eqns:
        self.fail(f"{num_eqns=} != {expected_num_eqns=}\n{jaxpr_dce}")

    rand_ = jtu.rand_small(np.random.RandomState(0))
    rand  = lambda v: rand_(v.aval.shape, v.aval.dtype)
    consts = [rand(v) for v in jaxpr.constvars]
    inputs = [rand(v) for v in jaxpr.invars   ]
    inputs_dce = [x for x, used in zip(inputs, used_inputs) if used]
    full_outs = core.eval_jaxpr(jaxpr    , consts, *inputs)
    expected_outs_dce = [y for y, used in zip(full_outs, used_outputs) if used]
    outs = core.eval_jaxpr(jaxpr_dce, consts, *inputs_dce)
    self.assertAllClose(outs, expected_outs_dce)

    if check_diff and expected_num_eqns != 0:
      f = lambda *args: core.eval_jaxpr(jaxpr_dce, consts, *args)
      jtu.check_grads(f, inputs_dce, order=2, modes=['rev'])

  def test_dce_jaxpr_scan_nontrivial_fixedpoint_carry(self):
    # The idea is that each element of the output carry tuple depends on the
    # corresponding carried input as well as the one to the left. The extensive
    # inputs and outputs aren't used here; just the carry depending on itself.
    def f(lst):
      def body(c, _):
        return [c[0]] + [c1 + c2 for c1, c2 in zip(c[:-1], c[1:])], None
      out, _ = jax.lax.scan(body, lst, None, length=len(lst))
      return out
    jaxpr = api.make_jaxpr(f)([1., 2., 3., 4.]).jaxpr
    self.assertLen(jaxpr.eqns, 1)
    self.assertLen(jaxpr.eqns[0].params['jaxpr'].jaxpr.eqns, 3)

    # If we use all but the last element, all but the first input is used, and
    # only one eqn is pruned.
    self.assert_dce_result(
        jaxpr,  used_outputs=[True, True, True, False],
        expected_used_inputs=[True, True, True, False],
        expected_num_eqns=1 + 2)  # one outer scan eqn, two adds in the body

    # Same as above if we just pull on the third element.
    self.assert_dce_result(
        jaxpr,  used_outputs=[False, False, True, False],
        expected_used_inputs=[True, True, True, False],
        expected_num_eqns=1 + 2)  # one outer scan eqn, two adds in the body

    # If we use all but the last two elements, the last two inputs are not used,
    # and two eqns can be pruned.
    self.assert_dce_result(
        jaxpr,  used_outputs=[True, True, False, False],
        expected_used_inputs=[True, True, False, False],
        expected_num_eqns=1 + 1)  # one outer scan eqn, one add in body

    # If we only use the last element, no eqns can be pruned.
    self.assert_dce_result(
        jaxpr,  used_outputs=[False, False, False, True],
        expected_used_inputs=[True, True, True, True],
        expected_num_eqns=1 + 3)  # one outer scan eqn, three adds in body

  def test_dce_jaxpr_scan_nontrivial_fixedpoint_carry_2(self):
    # This is much like the above test, except with a more interesting
    # dependence structure among the carry elements. Also add a const and
    # extensive input.
    hidden_sequence = [1, 2, 3, 5, 8]
    def f(lst):
      def body(c, _):
        _ = jnp.sin(np.array([3., 1., 4.]))
        sub_c = [c[i] for i in hidden_sequence]
        sub_c = [sub_c[0]] + [c1 * c2 for c1, c2 in zip(sub_c[:-1], sub_c[1:])]
        new_c = list(c)
        for i, elt in zip(hidden_sequence, sub_c):
          new_c[i] = elt
        return new_c, None
      out, _ = jax.lax.scan(body, lst, np.arange(len(lst), dtype='float32'))
      return out
    jaxpr = api.make_jaxpr(f)([1., 2., 3., 4., 5., 6., 7., 8., 9., 10.]).jaxpr
    self.assertLen(jaxpr.eqns, 1)
    self.assertLen(jaxpr.eqns[0].params['jaxpr'].jaxpr.eqns, 5)

    # If we use the value at index 8 only, all the hidden sequence must be kept
    # and no eqns can be pruned.
    used_outputs = [False] * 10
    used_outputs[8] = True
    expected_used_inputs = [False] * 10
    for i in hidden_sequence:
      expected_used_inputs[i] = True
    self.assert_dce_result(
        jaxpr,   used_outputs=used_outputs,
        expected_used_inputs=expected_used_inputs,
        expected_num_eqns=1 + 4)

    # If we use the value at any indices not in the hidden sequence, none of the
    # hidden sequence must be kept and we can prune all body eqns.
    used_outputs = [False] * 10
    expected_used_inputs = [False] * 10
    used_outputs[9] = expected_used_inputs[9] = True
    self.assert_dce_result(
        jaxpr,   used_outputs=used_outputs,
        expected_used_inputs=expected_used_inputs,
        expected_num_eqns=0)
    used_outputs[7] = expected_used_inputs[7] = True
    used_outputs[6] = expected_used_inputs[6] = True
    self.assert_dce_result(
        jaxpr,   used_outputs=used_outputs,
        expected_used_inputs=expected_used_inputs,
        expected_num_eqns=0)

    # If we use the value at index 3 only, some of the hidden sequence must be
    # kept but the rest pruned.
    used_outputs = [False] * 10
    used_outputs[3] = True
    expected_used_inputs = [False] * 10
    expected_used_inputs[1] = expected_used_inputs[2] = \
        expected_used_inputs[3] = True
    self.assert_dce_result(
        jaxpr,   used_outputs=used_outputs,
        expected_used_inputs=expected_used_inputs,
        expected_num_eqns=1 + 2)

  def test_dce_jaxpr_scan_nontrivial_fixedpoint_extensive_output(self):
    # Here we test how using the extensive output affects the carry.
    def f(lst):
      def body(c, _):
        return [c[-1], *c[:-1]], c[-1]
      _, ys = jax.lax.scan(body, lst, None, length=len(lst))
      return ys
    jaxpr = api.make_jaxpr(f)([1., 2., 3., 4.]).jaxpr
    self.assertLen(jaxpr.eqns, 1)

    # If we only use the extensive output, all carry elements are needed, and we
    # need to keep the scan itself.
    self.assert_dce_result(
        jaxpr,   used_outputs=[True],
        expected_used_inputs=[True, True, True, True],
        expected_num_eqns=1)

    # If we don't use the extensive output, no carry elements are needed, and we
    # don't need to keep the scan.
    self.assert_dce_result(
        jaxpr,   used_outputs=[False],
        expected_used_inputs=[False, False, False, False],
        expected_num_eqns=0)

  def test_dce_jaxpr_scan_extensive_input(self):
    # Here we test an extensive input affecting the carry.
    def cumprod(xs):
      def body(c, x):
        return c * x, c
      c, ys = jax.lax.scan(body, jnp.float32(1.), xs)
      return c, ys
    jaxpr = api.make_jaxpr(cumprod)(jnp.arange(1., 5., dtype='float32')).jaxpr

    # If we only use the carry output or extensive output, we need the input.
    self.assert_dce_result(
        jaxpr,   used_outputs=[True, False],
        expected_used_inputs=[True],
        expected_num_eqns=2)
    self.assert_dce_result(
        jaxpr,   used_outputs=[False, True],
        expected_used_inputs=[True],
        expected_num_eqns=2)

    # If we don't use either output, the scan is eliminated.
    self.assert_dce_result(
        jaxpr,   used_outputs=[False, False],
        expected_used_inputs=[False],
        expected_num_eqns=0)

  def test_dce_jaxpr_scan_overpruning(self):
    # This is a regression test for a specific issue.
    @jax.remat
    def scanned_f(c, x):
      out = jnp.tanh(c * x)
      return out, out

    def f(xs):
      return lax.scan(scanned_f, jnp.array(1., 'float32'), xs)

    xs = jnp.arange(10., dtype='float32')
    jaxpr = api.make_jaxpr(lambda xs: api.linearize(f, xs)[1])(xs).jaxpr

    jaxpr, used_inputs = pe.dce_jaxpr(jaxpr, [True] * len(jaxpr.outvars))
    self.assertLen(jaxpr.eqns, 1)
    self.assertLen(jaxpr.eqns[-1].params['jaxpr'].jaxpr.eqns, 2)

  def test_dce_jaxpr_scan_const_in_jvp(self):
    # The main point of this test is to check for a crash.
    @jax.custom_jvp
    def f(x):
      return x * np.arange(3.)
    @f.defjvp
    def f_jvp(primals, tangents):
      (x,), (xdot,) = primals, tangents
      return f(x), xdot * np.arange(3.)

    def g(x):
      def body(c, _):
        return f(c), None
      y, _ = jax.lax.scan(body, x, None, length=1)
      return y

    jaxpr = api.make_jaxpr(lambda x, xdot: api.jvp(g, (x,), (xdot,))
                           )(np.arange(3.), np.arange(3.)).jaxpr

    self.assert_dce_result(
        jaxpr,   used_outputs=[True, True],
        expected_used_inputs=[True, True])

    self.assert_dce_result(
        jaxpr,   used_outputs=[True, False],
        expected_used_inputs=[True, False])

  def test_dce_jaxpr_scan_results(self):
    # This doesn't test whether DCE is doing nontrivial work; instead it tests
    # whether the result after applying DCE computes different values. If
    # dce_jaxpr were an identity function, it'd pass this test!
    def f(cs, xs):
      def body(c, x):
        return (c[0], c[0] + c[1], jnp.arange(3.)), x
      cs, xs = jax.lax.scan(body, cs, xs)
      return cs[::2], xs[::2]

    cs = 1., 2., jnp.arange(3.)
    xs = jnp.arange(3.), jnp.arange(3.) + 5
    jaxpr_ = jax.make_jaxpr(f)(cs, xs)
    jaxpr, consts = jaxpr_.jaxpr, jaxpr_.consts
    jaxpr_pruned, used_inputs = pe.dce_jaxpr(jaxpr, [True] * len(jaxpr.outvars))

    args = (*cs, *xs)
    result1 = core.eval_jaxpr(jaxpr       , consts, *cs, *xs)
    pruned_args = [x for x, used in zip(args, used_inputs) if used]
    result2 = core.eval_jaxpr(jaxpr_pruned, consts, *pruned_args)
    self.assertAllClose(result1, result2)

  def test_dce_jaxpr_cond_trivial(self):
    x = jnp.array(1., dtype='float32')

    # start with 7 eqns, use both outputs so nothing can be pruned
    def f(x1, x2):
      return lax.cond(x1 > 0,
                      lambda x1, x2: (jnp.sin(x1), jnp.sin(x2)),
                      lambda x1, x2: (jnp.sin(x1), jnp.sin(x2)),
                      x1, x2)
    jaxpr = jax.make_jaxpr(f)(x, x).jaxpr
    self.assert_dce_result(jaxpr, [True, True], [True, True], 7)

    # use neither output so everything can be pruned
    self.assert_dce_result(jaxpr, [False, False], [False, False], 0)

  def test_dce_jaxpr_cond_nontrivial(self):
    x = jnp.array(1., dtype='float32')

    # start with 7 eqns, don't use an output so an eqn can be trimmed on each
    # side and x2 _can_ be pruned
    def f(x1, x2):
      return lax.cond(x1 > 0,
                      lambda x1, x2: (jnp.sin(x1), jnp.sin(x2)),
                      lambda x1, x2: (jnp.sin(x1), jnp.sin(x1)),
                      x1, x2)
    jaxpr = jax.make_jaxpr(f)(x, x).jaxpr
    self.assert_dce_result(jaxpr, [True, False], [True, False], 5)

    # start with 7 eqns, don't use an output so an eqn can be trimmed on each
    # side, but x2 _can't_ be pruned b/c of a swap
    def f(x1, x2):
      return lax.cond(x1 > 0,
                      lambda x1, x2: (jnp.sin(x1), jnp.sin(x2)),
                      lambda x1, x2: (jnp.sin(x2), jnp.sin(x1)),
                      x1, x2)
    jaxpr = jax.make_jaxpr(f)(x, x).jaxpr
    self.assert_dce_result(jaxpr, [True, False], [True, True], 5)

    # start with 7 eqns, only use x1 on one side and x2 on the other, so we
    # can't prune any inputs or eqns
    def f(x1, x2):
      return lax.cond(x1 > 0,
                      lambda x1, x2: (jnp.sin(x1), jnp.sin(x1)),
                      lambda x1, x2: (jnp.sin(x2), jnp.sin(x2)),
                      x1, x2)
    jaxpr = jax.make_jaxpr(f)(x, x).jaxpr
    self.assert_dce_result(jaxpr, [True, True], [True, True], 7)
    # use only one output, so we can prune eqns but not inputs
    self.assert_dce_result(jaxpr, [True, False], [True, True], 5)

  def test_dce_jaxpr_while_cond_dependency(self):
    def f(c0, c1, c2):
      def cond(c):
        c0, c1, c2 = c
        return c1 < 5

      def body(c):
        c0, c1, c2 = c
        new_c0 = c0 + 1
        new_c1 = c1 + c2
        new_c2 = c2 + 1
        return (new_c0, new_c1, new_c2)

      return lax.while_loop(cond, body, (c0, c1, c2))

    c0 = jnp.int32(0)
    c1 = jnp.int32(0)
    c2 = jnp.int32(1)
    jaxpr = api.make_jaxpr(f)(c0, c1, c2).jaxpr

    self.assert_dce_result(
        jaxpr,
        used_outputs=[True, False, False],
        expected_used_inputs=[True, True, True],
        expected_num_eqns=5,
        check_diff=False)

  def test_dce_jaxpr_while(self):
    def f(c):
      i, x, y = c
      def cond(c):
        i, _, _ = c  # i is used anyway
        return i < 5
      def body(c):
        i, x, y = c
        return i + 1, x * 2, y + i
      return lax.while_loop(cond, body, (i, x, y))

    i = jnp.int32(0)
    x = jnp.int32(1)
    y = jnp.int32(2)
    jaxpr = api.make_jaxpr(f)((i, x, y)).jaxpr

    # Use x: y should be pruned.
    self.assert_dce_result(
        jaxpr,
        used_outputs=[False, True, False],
        expected_used_inputs=[True, True, False],
        expected_num_eqns=4,
        check_diff=False)

    # Use i and x: y should be pruned.
    self.assert_dce_result(
        jaxpr,
        used_outputs=[True, True, False],
        expected_used_inputs=[True, True, False],
        expected_num_eqns=4,
        check_diff=False)

    # Use i and y: x should be pruned.
    self.assert_dce_result(
        jaxpr,
        used_outputs=[True, False, True],
        expected_used_inputs=[True, False, True],
        expected_num_eqns=4,
        check_diff=False)

    # Use i: x and y should be pruned
    self.assert_dce_result(
        jaxpr,
        used_outputs=[True, False, False],
        expected_used_inputs=[True, False, False],
        expected_num_eqns=3,
        check_diff=False)

  def _while_live_carry(self, used_outputs, cond_reads, body_deps):
    # Reference model for which carry elements while_loop DCE should keep: those
    # used as outputs or read by the cond, closed under body dependencies, where
    # body_deps[j] lists the carry elements read to compute carry element j.
    if not any(used_outputs):
      return [False] * len(used_outputs)
    live = {j for j, used in enumerate(used_outputs) if used} | set(cond_reads)
    while (new_live := live.union(*(body_deps[j] for j in live))) != live:
      live = new_live
    return [j in live for j in range(len(used_outputs))]

  @parameterized.named_parameters(
      (f"_cond_reads_{m:03b}", [i for i in range(3) if m >> i & 1])
      for m in range(8))
  def test_dce_jaxpr_while_exhaustive(self, cond_reads):
    # With a 3-element carry, try every body dependency structure (each carry
    # output reads some subset of the carry inputs) and every used_outputs.
    n = 3
    subsets = [[i for i in range(n) if m >> i & 1] for m in range(2 ** n)]
    for body_deps in it.product(subsets, repeat=n):
      def f(*init):
        def cond(c):
          return sum((c[i] for i in cond_reads), jnp.int32(0)) < 0
        def body(c):
          return tuple(sum((c[i] for i in deps), jnp.int32(j + 1))
                       for j, deps in enumerate(body_deps))
        return lax.while_loop(cond, body, init)
      jaxpr = api.make_jaxpr(f)(*[jnp.int32(0)] * n).jaxpr

      for used_outputs in it.product([False, True], repeat=n):
        msg = f"{body_deps=} {used_outputs=}"
        live = self._while_live_carry(used_outputs, cond_reads, body_deps)
        jaxpr_dce, used_inputs = pe.dce_jaxpr(jaxpr, list(used_outputs))
        self.assertEqual(used_inputs, live, msg)
        if not any(live):
          self.assertEmpty(jaxpr_dce.eqns, msg)
          continue
        eqn, = jaxpr_dce.eqns
        self.assertLen(eqn.outvars, sum(live), msg)
        # The body has one add per dependency of each live carry element.
        num_adds = sum(len(deps) for deps, l in zip(body_deps, live) if l)
        self.assertLen(eqn.params['body_jaxpr'].eqns, num_adds, msg)

  @jtu.sample_product(
      num_carry=[1, 2, 4, 6],
      num_consts=[0, 1, 3],
      seed=range(4),
  )
  def test_dce_jaxpr_while_random(self, num_carry, num_consts, seed):
    # Random dependency structures, now including cond and body consts, and
    # checking that the pruned loop computes the same values. To ensure
    # termination, carry element ctr is a counter that bounds the trip count,
    # but the cond reads other elements too so that they affect the trip count.
    rng = np.random.RandomState(seed)
    rand_subset = lambda n: [i for i in range(n) if rng.rand() < 0.4]
    ctr = rng.randint(num_carry)
    cond_reads = sorted({ctr, *rand_subset(num_carry)})
    cond_const_reads = rand_subset(num_consts)
    body_deps = [[ctr] if j == ctr else rand_subset(num_carry)
                 for j in range(num_carry)]
    body_const_deps = [[] if j == ctr else rand_subset(num_consts)
                       for j in range(num_carry)]

    def f(cond_consts, body_consts, init):
      def cond(c):
        s = sum((c[i] for i in cond_reads if i != ctr), jnp.int32(0))
        s = sum((cond_consts[i] for i in cond_const_reads), s)
        return c[ctr] < 10 - s % 3
      def body(c):
        return [c[ctr] + 1 if j == ctr else
                sum([*(c[i] for i in body_deps[j]),
                     *(body_consts[i] for i in body_const_deps[j])],
                    jnp.int32(j + 1)) % 7
                for j in range(num_carry)]
      return lax.while_loop(cond, body, init)

    args = [[jnp.int32(x) for x in rng.randint(7, size=n)]
            for n in [num_consts, num_consts, num_carry]]
    flat_args = [*args[0], *args[1], *args[2]]
    jaxpr = api.make_jaxpr(f)(*args).jaxpr
    full_outs = core.eval_jaxpr(jaxpr, [], *flat_args)

    for used_outputs in it.product([False, True], repeat=num_carry):
      msg = f"{cond_reads=} {body_deps=} {used_outputs=}"
      live = self._while_live_carry(used_outputs, cond_reads, body_deps)
      used_cond_consts = [any(live) and i in cond_const_reads
                          for i in range(num_consts)]
      used_body_consts = [any(l and i in deps
                              for deps, l in zip(body_const_deps, live))
                          for i in range(num_consts)]
      jaxpr_dce, used_inputs = pe.dce_jaxpr(jaxpr, list(used_outputs))
      self.assertEqual(used_inputs,
                       [*used_cond_consts, *used_body_consts, *live], msg)
      if any(live):
        eqn, = jaxpr_dce.eqns
        self.assertLen(eqn.outvars, sum(live), msg)
        self.assertEqual(eqn.params['cond_nconsts'], sum(used_cond_consts), msg)
        self.assertEqual(eqn.params['body_nconsts'], sum(used_body_consts), msg)
      outs = core.eval_jaxpr(
          jaxpr_dce, [], *[x for x, u in zip(flat_args, used_inputs) if u])
      self.assertAllClose(
          outs, [y for y, u in zip(full_outs, used_outputs) if u], err_msg=msg)

  @parameterized.product(where=['cond', 'body'],
                         effect=['write', 'accum', 'read'])
  def test_dce_jaxpr_while_effects(self, where, effect):
    # Writes to a Ref keep the loop alive even when no loop outputs are used,
    # and keep alive the carry elements they read (and those elements'
    # dependencies). Reads alone don't keep the loop alive.
    def emit(ref, x):
      if effect == 'write':
        ref[...] = x
      elif effect == 'accum':
        jax.ref.addupdate(ref, ..., x)
      else:
        _ = ref[...]

    def f(i, x, y, z):
      ref = jax.new_ref(jnp.int32(0))
      def cond(c):
        i, x, _, _ = c
        if where == 'cond': emit(ref, x)
        return i < 3
      def body(c):
        i, x, y, z = c
        if where == 'body': emit(ref, x)
        return i + 1, x + y, y * 2, z + 1
      return *lax.while_loop(cond, body, (i, x, y, z)), ref[...]

    args = [jnp.int32(0), jnp.int32(1), jnp.int32(2), jnp.int32(3)]
    jaxpr = api.make_jaxpr(f)(*args).jaxpr
    eqn, = [e for e in jaxpr.eqns if e.primitive is lax.while_p]
    num_carry = len(eqn.outvars)

    # Each case is (used_outputs, expected_used_inputs, num_carry_pruned), where
    # num_carry_pruned is None if the whole loop is pruned. If the Ref isn't
    # read after the loop, writes to it are dead too.
    if effect == 'read':
      cases = [([False] * 4 + [True], [False] * 4, None),
               ([False] * 3 + [True] * 2, [True, False, False, True], 2)]
    else:
      cases = [([False] * 4 + [True], [True] * 3 + [False], 1),
               ([False] * 3 + [True] * 2, [True] * 4, 0)]
    cases.append(([False] * 5, [False] * 4, None))
    for used_outputs, expected_used_inputs, num_carry_pruned in cases:
      self.assert_dce_result(jaxpr, used_outputs, expected_used_inputs,
                             check_diff=False)
      jaxpr_dce, _ = pe.dce_jaxpr(jaxpr, used_outputs)
      eqns = [e for e in jaxpr_dce.eqns if e.primitive is lax.while_p]
      if num_carry_pruned is None:
        self.assertEmpty(eqns)
      else:
        eqn, = eqns
        self.assertLen(eqn.outvars, num_carry - num_carry_pruned)

  def test_dce_jaxpr_while_ref_effect(self):
    # A loop whose only observable result is a Ref update is kept.
    def f(x, y):
      ref = jax.new_ref(jnp.int32(0))
      def body(c):
        i, x, y = c
        ref[...] += x
        return i + 1, x * 2, y + 1
      lax.while_loop(lambda c: c[0] < 3, body, (jnp.int32(0), x, y))
      return ref[...]

    jaxpr = api.make_jaxpr(f)(jnp.int32(1), jnp.int32(2)).jaxpr
    self.assert_dce_result(jaxpr, [True], [True, False], check_diff=False)
    jaxpr_dce, _ = pe.dce_jaxpr(jaxpr, [True])
    eqn, = [e for e in jaxpr_dce.eqns if e.primitive is lax.while_p]
    self.assertLen(eqn.outvars, 2)  # y is pruned

  def test_dce_jaxpr_while_effects_only_fixpoint(self):
    # No loop outputs are used and the cond reads no carry elements, but a Ref
    # write in the body reads x0, which reads x1, which reads x2. Discovering
    # that takes the most fixpoint iterations. (Since the cond reads nothing
    # the body changes, the loop can only run with a trip count of zero.)
    def f(x0, x1, x2, go):
      ref = jax.new_ref(jnp.int32(0))
      def body(c):
        x0, x1, x2 = c
        ref[...] = x0
        return x1 + 1, x2 + 1, x2 * 2
      lax.while_loop(lambda _: go, body, (x0, x1, x2))
      return ref[...]

    args = jnp.int32(1), jnp.int32(2), jnp.int32(3), jnp.bool_(False)
    jaxpr = api.make_jaxpr(f)(*args).jaxpr
    jaxpr_dce, used_inputs = pe.dce_jaxpr(jaxpr, [True])
    self.assertEqual(used_inputs, [True, True, True, True])
    eqn, = [e for e in jaxpr_dce.eqns if e.primitive is lax.while_p]
    self.assertLen(eqn.outvars, 3)
    self.assertAllClose(core.eval_jaxpr(jaxpr_dce, [], *args),
                        core.eval_jaxpr(jaxpr, [], *args))

  @parameterized.parameters([True, False])
  def test_dce_jaxpr_while_dead_ref_write(self, use_carry_out):
    def f(x):
      r = jax.new_ref(x)
      def body(c):
        i, y = c
        r[...] = y  # never read
        return i + 1, y * 2.
      _, y = lax.while_loop(lambda c: c[0] < 3, body, (jnp.int32(0), x))
      return y if use_carry_out else x

    jaxpr = api.make_jaxpr(f)(jnp.float32(1.)).jaxpr
    jaxpr_dce, _ = pe.dce_jaxpr(jaxpr, [True])
    if use_carry_out:
      eqn, = jaxpr_dce.eqns
      self.assertEqual([e.primitive.name for e in eqn.params['body_jaxpr'].eqns],
                       ['add', 'mul'])
      self.assertAllClose(core.eval_jaxpr(jaxpr_dce, [], jnp.float32(1.)),
                          [f(jnp.float32(1.))])
    else:
      self.assertEmpty(jaxpr_dce.eqns)

  def test_dce_jaxpr_while_keeps_ref_write_read_by_cond(self):
    # The Ref is both a cond const and a body const, and it's never read after
    # the loop, but the body's write to it is read by the cond.
    def f(n):
      r = jax.new_ref(jnp.int32(0))
      def body(i):
        r[...] = i + 1
        return i + 1
      # The bound on i just keeps the loop from running forever.
      return lax.while_loop(lambda i: (r[...] < n) & (i < 10), body,
                            jnp.int32(0))

    jaxpr = api.make_jaxpr(f)(jnp.int32(3)).jaxpr
    jaxpr_dce, _ = pe.dce_jaxpr(jaxpr, [True])
    eqn, = [e for e in jaxpr_dce.eqns if e.primitive is lax.while_p]
    body_prims = [e.primitive.name for e in eqn.params['body_jaxpr'].eqns]
    self.assertIn('swap', body_prims)

  def test_dce_jaxpr_while_keeps_ref_write_read_by_next_iteration(self):
    def f(x):
      r = jax.new_ref(jnp.float32(0.))
      def body(c):
        i, y = c
        z = r[...]
        r[...] = y + 1.  # read by the next iteration
        return i + 1, y + z
      _, y = lax.while_loop(lambda c: c[0] < 3, body, (jnp.int32(0), x))
      return y

    x = jnp.float32(1.)
    jaxpr = api.make_jaxpr(f)(x).jaxpr
    jaxpr_dce, _ = pe.dce_jaxpr(jaxpr, [True])
    self.assertAllClose(core.eval_jaxpr(jaxpr_dce, [], x), [f(x)])

  def test_dce_jaxpr_while_ref_liveness_fixpoint(self):
    # Only r1 is read after the loop, but it's written from r2, which is written
    # from r3, and so on, so discovering that they're all live takes several
    # iterations of the fixpoint.
    def f(x):
      r1, r2, r3, r4 = [jax.new_ref(x) for _ in range(4)]
      def body(c):
        i, y = c
        r1[...] = r2[...]
        r2[...] = r3[...]
        r3[...] = r4[...]
        r4[...] = y
        return i + 1, y + 1.
      lax.while_loop(lambda c: c[0] < 5, body, (jnp.int32(0), x))
      return r1[...]

    x = jnp.float32(1.)
    jaxpr = api.make_jaxpr(f)(x).jaxpr
    jaxpr_dce, _ = pe.dce_jaxpr(jaxpr, [True])
    eqn, = [e for e in jaxpr_dce.eqns if e.primitive is lax.while_p]
    body_prims = [e.primitive.name for e in eqn.params['body_jaxpr'].eqns]
    self.assertEqual(body_prims.count('swap'), 4)
    self.assertAllClose(core.eval_jaxpr(jaxpr_dce, [], x), [f(x)])

  def test_dce_jaxpr_while_shared_const(self):
    # The same outer variable is both a cond const and a body const.
    def f(n, x, y):
      def body(c):
        i, x, y = c
        return i + 1, x * 2, y + n
      return lax.while_loop(lambda c: c[0] < n, body, (jnp.int32(0), x, y))

    jaxpr = api.make_jaxpr(f)(jnp.int32(3), jnp.int32(1), jnp.int32(2)).jaxpr
    n, *_ = jaxpr.invars
    self.assertEqual(jaxpr.eqns[0].invars[:2], [n, n])

    for used_outputs, expected_used_inputs, cond_nconsts, body_nconsts in [
        ([False, True, False], [True, True, False], 1, 0),
        ([False, False, True], [True, False, True], 1, 1),
    ]:
      self.assert_dce_result(jaxpr, used_outputs, expected_used_inputs,
                             check_diff=False)
      jaxpr_dce, _ = pe.dce_jaxpr(jaxpr, used_outputs)
      eqn, = jaxpr_dce.eqns
      self.assertEqual(eqn.params['cond_nconsts'], cond_nconsts)
      self.assertEqual(eqn.params['body_nconsts'], body_nconsts)

  def test_dce_jaxpr_while_attached_consts(self):
    # The cond and body jaxprs may have attached consts, which stay attached.
    c = jnp.arange(3, dtype='float32')
    def cond(carry):
      return carry[0] < 3
    def body(carry):
      i, x, y = carry
      return i + 1, x + 1., y * c
    init = jnp.int32(0), jnp.ones(3, 'float32'), jnp.ones(3, 'float32')
    cond_jaxpr = api.make_jaxpr(cond)(init)
    body_jaxpr = api.make_jaxpr(body)(init)
    self.assertLen(body_jaxpr.consts, 1)

    def f(*init):
      return lax.while_p.bind(*init, cond_jaxpr=cond_jaxpr, cond_nconsts=0,
                              body_jaxpr=body_jaxpr, body_nconsts=0)
    jaxpr = api.make_jaxpr(f)(*init).jaxpr
    self.assert_dce_result(jaxpr, [False, True, False], [True, True, False],
                           expected_num_eqns=1 + 1 + 2, check_diff=False)
    self.assert_dce_result(jaxpr, [False, False, True], [True, False, True],
                           expected_num_eqns=1 + 1 + 2, check_diff=False)

  @parameterized.parameters(2, 5, 10)
  def test_dce_jaxpr_while_chain_fixpoint(self, n):
    # Carry element j reads element j + 1, so using the first one requires all
    # of them, which takes n iterations of the fixpoint to discover.
    def f(i, *xs):
      def body(c):
        i, *xs = c
        return i + 1, *[x + y for x, y in zip(xs[:-1], xs[1:])], xs[-1] * 2
      return lax.while_loop(lambda c: c[0] < 3, body, (i, *xs))

    args = [jnp.int32(0), *[jnp.float32(k) for k in range(n)]]
    jaxpr = api.make_jaxpr(f)(*args).jaxpr
    # One outer while eqn, one lt in the cond, and the body eqns.
    self.assert_dce_result(
        jaxpr, [False, True, *[False] * (n - 1)], [True] * (n + 1),
        expected_num_eqns=1 + 1 + (n + 1), check_diff=False)
    self.assert_dce_result(
        jaxpr, [*[False] * n, True], [True, *[False] * (n - 1), True],
        expected_num_eqns=1 + 1 + 2, check_diff=False)

  def test_dce_jaxpr_while_nested(self):
    def f(i, x, y):
      def inner_body(c):
        j, x, y = c
        return j + 1, x * 2, y + x
      def body(c):
        i, x, y = c
        _, x, y = lax.while_loop(lambda c: c[0] < 2, inner_body,
                                 (jnp.int32(0), x, y))
        return i + 1, x, y
      return lax.while_loop(lambda c: c[0] < 3, body, (i, x, y))

    args = jnp.int32(0), jnp.float32(1.), jnp.float32(2.)
    jaxpr = api.make_jaxpr(f)(*args).jaxpr
    self.assert_dce_result(jaxpr, [False, False, True], [True, True, True],
                           check_diff=False)
    self.assert_dce_result(jaxpr, [False, True, False], [True, True, False],
                           check_diff=False)
    jaxpr_dce, _ = pe.dce_jaxpr(jaxpr, [False, True, False])
    outer_eqn, = jaxpr_dce.eqns
    inner_eqn, = [e for e in outer_eqn.params['body_jaxpr'].eqns
                  if e.primitive is lax.while_p]
    self.assertLen(outer_eqn.outvars, 2)
    self.assertLen(inner_eqn.outvars, 2)

  def test_dce_jaxpr_while_jvp(self):
    def f(x):
      def body(c):
        i, x = c
        return i + 1, jnp.sin(x)
      return lax.while_loop(lambda c: c[0] < 3, body, (jnp.int32(0), x))[1]

    jaxpr = api.make_jaxpr(lambda x, t: api.jvp(f, (x,), (t,)))(
        jnp.float32(1.), jnp.float32(1.)).jaxpr
    self.assert_dce_result(jaxpr, [True, True], [True, True], check_diff=False)
    self.assert_dce_result(jaxpr, [False, True], [True, True], check_diff=False)
    # If only the primal output is used, the tangent carry is pruned.
    self.assert_dce_result(jaxpr, [True, False], [True, False],
                           expected_num_eqns=1 + 1 + 2, check_diff=False)

  def test_dce_jaxpr_while_vmap_batched_predicate(self):
    def f(n, x, y):
      def body(c):
        i, x, y = c
        return i + 1, x * 2., y + 1.
      return lax.while_loop(lambda c: c[0] < n, body, (jnp.int32(0), x, y))

    ns = jnp.arange(3, dtype='int32')
    xs = jnp.arange(3, dtype='float32')
    jaxpr = api.make_jaxpr(jax.vmap(f))(ns, xs, xs).jaxpr
    self.assert_dce_result(jaxpr, [False, True, False], [True, True, False],
                           check_diff=False)
    self.assert_dce_result(jaxpr, [False, False, True], [True, False, True],
                           check_diff=False)

  def test_dce_while_jit_prunes_args(self):
    def f(i, x, y):
      _, x, _ = lax.while_loop(lambda c: c[0] < 3,
                               lambda c: (c[0] + 1, c[1] * 2, c[2] + 1),
                               (i, x, y))
      return x
    args = jnp.int32(0), jnp.int32(1), jnp.int32(2)
    compiled = jit(f).lower(*args).compile()
    self.assertEqual(compiled._executable._kept_var_idx, {0, 1})
    self.assertEqual(compiled(*args), f(*args))


class BufferDonationTest(jtu.BufferDonationTestCase):

  @jtu.device_supports_buffer_donation()
  def test_pmap_donate_argnums_invalidates_input(self):
    move = jax.pmap(lambda x: x + x - x, donate_argnums=0)
    n = jax.local_device_count()
    x = jax.pmap(lambda x: x)(jnp.ones([n]))
    y = move(x)
    self.assertDeleted(x)
    np.testing.assert_allclose(y, [1.] * n)

  @jtu.device_supports_buffer_donation()
  def test_pmap_nested_donate_ignored(self):
    pmap_fun = jit(lambda x: jax.pmap(lambda y: y ** 2, donate_argnums=0)(x))
    a = jax.pmap(lambda x: x)(jnp.array([1]))

    # NOTE(mattjj): stopped raising error here and instead just ignored
    # with self.assertRaisesRegex(ValueError, "nested.*not supported"):
    #   pmap_fun(a)

    pmap_fun(a)  # doesn't crash


class NamedCallTest(jtu.JaxTestCase):

  def test_non_jaxtype_arg(self):
    # For the test to fail without the invalid JaxType filter we need to pass
    # in a valid JaxType that forces the invalid Jaxtype to be raised to an
    # abstract value.
    def f(not_a_jaxtype, a_jaxtype):
      # then Jax needs to try and evaluate the abstractified non-JaxType
      if not_a_jaxtype:
        return a_jaxtype
      return 0

    f = api.named_call(f, name="test")
    out = jax.jit(f, static_argnums=(0,))("not a Jaxtype", 1)
    self.assertEqual(out, 1)

  @parameterized.parameters(jax.jit, jax.grad, jax.vmap, jax.remat)
  def test_jax_transforms(self, transform):
    f = jnp.sum
    x = jnp.array([1.])

    unnamed_out = transform(f)(x)
    named_out = transform(api.named_call(f, name="test"))(x)

    self.assertEqual(unnamed_out, named_out)

  def test_static_argnums(self):
    f = api.named_call(lambda x, y: y if x else None, name="test")
    f = jax.jit(f, static_argnums=(0,))
    out = f(True, 5)
    self.assertEqual(out, 5)

  def test_partial_eval(self):
    f = api.named_call(lambda x, y: y if x else None, name="test")
    f = jax.jit(functools.partial(f, True))
    out = f(5)
    self.assertEqual(out, 5)

  @parameterized.parameters(
    [dict(func=func, jit=jit)
      for func in ['identity_trivial', 'identity', 'closure_trivial', 'closure',
                   'asarray', 'device_put']
      for jit in jtu.JIT_IMPLEMENTATION
      if not (jit._name == "noop" and func in ('identity', 'identity_trivial'))
    ],
  )
  def test_integer_overflow(self, jit, func):
    funcdict = {
      'identity_trivial': lambda x: x,  # may hit trivial dispatch path
      'identity': lambda x: x + 0,
      'closure_trivial': lambda x: jax.jit(lambda: x)(),
      'closure': lambda x: jax.jit(lambda: x + 0)(),
      'asarray': lambda x: jnp.asarray(x),  # add lambdas so no cross-test cache
      'device_put': lambda x: api.device_put(x),
    }

    f = jit(funcdict[func])

    int_dtype = dtypes.default_int_dtype()
    int_max = np.iinfo(int_dtype).max
    int_min = np.iinfo(int_dtype).min

    # check before any jit cache entries
    self.assertRaises(OverflowError, f, int_max + 1)
    self.assertRaises(OverflowError, f, int_min - 1)

    self.assertEqual(f(int_max).dtype, int_dtype)
    self.assertEqual(f(int_min).dtype, int_dtype)
    self.assertAllClose(f(int_max), int_max)
    self.assertAllClose(f(int_min), int_min)

    # check after any cache entries
    self.assertRaises(OverflowError, f, int_max + 1)
    self.assertRaises(OverflowError, f, int_min - 1)
    if func in ('trivial', 'identity'):
      self.assertRaisesRegex(
          OverflowError, 'An overflow.*whose argument path is x.', f,
          int_max + 1)


class BackendsTest(jtu.JaxTestCase):

  @unittest.skipIf(not sys.executable, "test requires sys.executable")
  @jtu.run_on_devices("cpu")
  def test_no_backend_warning_on_cpu_if_platform_specified(self):
    warning_not_expected = (
      "import jax; "
      "jax.config.update('jax_platform_name', 'cpu'); "
      "jax.numpy.arange(10)")

    result = subprocess.run([sys.executable, '-c', warning_not_expected],
                            check=True, capture_output=True)
    assert "may be present" not in result.stderr.decode()


class CleanupTest(jtu.JaxTestCase):
  def test_call_wrapped_second_phase_cleanup(self):
    try:
      jax.vmap(lambda x: x, out_axes=None)(jnp.arange(3))
    except:
      assert core.trace_state_clean()  # this is the hard one
    assert core.trace_state_clean()


class EnvironmentInfoTest(jtu.JaxTestCase):
  @parameterized.parameters([True, False])
  @jtu.thread_unsafe_test()
  def test_print_environment_info(self, return_string):
    # Flush stdout buffer before checking.
    sys.stdout.flush()
    with jtu.capture_stdout() as stdout:
      result = jax.print_environment_info(return_string=return_string)
    if return_string:
      self.assertEmpty(stdout())
    else:
      self.assertIsNone(result)
      result = stdout()
    assert f"jax:    {jax.__version__}" in result
    assert f"jaxlib: {lib.version_str}" in result
    assert f"numpy:  {np.__version__}" in result

class AutodidaxTest(jtu.JaxTestCase):
  def test_autodidax_smoketest(self):
    autodidax_file = os.path.join(
      os.path.dirname(os.path.dirname(__file__)),
      'docs',
      'autodidax.py')
    if not os.path.exists(autodidax_file):
      self.skipTest("Cannot locate autodidax.py")
    spec = importlib.util.spec_from_file_location('autodidax', autodidax_file)
    autodidax_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(autodidax_module)

class GarbageCollectionTest(jtu.JaxTestCase):

  @jtu.thread_unsafe_test()  # GC isn't predictable
  def test_xla_gc_callback(self):
    # https://github.com/jax-ml/jax/issues/14882
    x_np = np.arange(10, dtype='int32')
    x_jax = jax.device_put(x_np)
    x_np_weakref = weakref.ref(x_np)

    del x_np
    del x_jax
    gc.collect()

    assert x_np_weakref() is None

  @jtu.thread_unsafe_test()  # toggles process-global GC
  def test_auto_dce_jaxpr_independent_of_gc(self):
    # https://github.com/jax-ml/jax/issues/43435
    c1 = np.ones((4,), dtype=np.float32)
    c2 = np.full((4,), 2.0, dtype=np.float32)
    aval = core.ShapedArray((4,), jnp.float32)

    def trace_once(collect):
      def f(x):
        cycle = [x + c1, x * 3.0]
        cycle.append(cycle)
        del cycle
        if collect:
          gc.collect()
        return [jnp.sin(x + c2) + c1]
      dbg = api_util.debug_info('test_auto_dce', f, (aval,), {})
      wf = lu.wrap_init(f, debug_info=dbg)
      jaxpr, _, consts = pe.trace_to_jaxpr_dynamic(wf, [aval], auto_dce=True)
      return jaxpr, consts

    was_enabled = gc.isenabled()
    gc.collect()
    gc.disable()
    try:
      jaxpr_no_gc, consts_no_gc = trace_once(False)
      jaxpr_gc, consts_gc = trace_once(True)
    finally:
      if was_enabled:
        gc.enable()
    self.assertEqual(str(jaxpr_no_gc), str(jaxpr_gc))
    self.assertNotIn('mul', str(jaxpr_no_gc))
    self.assertLen(consts_no_gc, 2)
    self.assertAllClose(consts_no_gc, consts_gc)

  @jtu.thread_unsafe_test()  # toggles process-global GC
  def test_jit_lowering_independent_of_gc(self):
    # https://github.com/jax-ml/jax/issues/43435
    c = np.arange(4, dtype=np.float32) + 5.0
    d = np.arange(4, dtype=np.float32) + 9.0

    def lowered_text(collect):
      def f(x):
        t = jax.lax.convert_element_type(jnp.asarray(c), jnp.float32)
        cycle = [t]
        cycle.append(cycle)
        del cycle, t
        if collect:
          gc.collect()
        return x * d + c
      s = jax.ShapeDtypeStruct((4,), jnp.float32)
      return jax.jit(f).lower(s).as_text()

    was_enabled = gc.isenabled()
    gc.collect()
    gc.disable()
    try:
      without_gc = lowered_text(False)
      with_gc = lowered_text(True)
    finally:
      if was_enabled:
        gc.enable()
    self.assertEqual(without_gc, with_gc)


class OverrideLoweringTest(jtu.JaxTestCase):

  def test_sharding_constraint_as_noop(self):
    def f(x):
      return jax.lax.with_sharding_constraint(
          x, make_single_device_sharding(jax.devices()[0]))

    def wsc_as_noop(ctx, operand, *args, **kwargs):
      del ctx, args, kwargs
      return [operand]

    rules = ((jax.lax.sharding_constraint_p, wsc_as_noop),)
    lowered_ir = (
        jax.jit(f)
        .trace(jax.ShapeDtypeStruct((2, 4), dtype=jnp.bfloat16))
        .lower(_private_parameters=mlir.LoweringParameters(
            override_lowering_rules=rules))
        .as_text()
    )
    self.assertNotIn("stablehlo.custom_call @Sharding", lowered_ir)


class InputSavedVJPTest(jtu.JaxTestCase):

  def test_basic(self):
    def f(x, y):
      return x * y

    primals = [2., 3.]
    y, f_vjp = jax.vjp(f, *primals)
    f_vjp.args_res = [None, None]
    f_vjp.args_res = primals
    arg_cts = f_vjp(1.)
    self.assertAllClose(y, 6.)
    self.assertAllClose(arg_cts, (3., 2.))

  def test_basic_pass_through_jit(self):
    def f(x, y):
      return x * y

    @jax.jit
    def g():
      primals = 2., 3.
      y, f_vjp = jax.vjp(f, *primals)
      f_vjp.args_res = [None, None]
      return y, f_vjp

    @jax.jit
    def h(f_vjp):
      f_vjp.args_res = [2., 3.]
      return f_vjp(1.)

    y, f_vjp = g()
    arg_cts = h(f_vjp)
    self.assertAllClose(y, 6.)
    self.assertAllClose(arg_cts, (3., 2.))

  def test_basic_unused_vjp3(self):
    f = jnp.sin
    primals = 3.,
    y, f_vjp = api.vjp(f, *primals)
    x_ct, = f_vjp(1.)
    self.assertAllClose(y, jnp.sin(3.))
    self.assertAllClose(x_ct, jnp.cos(3.))
    self.assertIsInstance(f_vjp.args_res[0], api.NotNeeded)  # can check if unused

  def test_basic_opaque_vjp3(self):
    f = jnp.sin
    primals = 3.,
    _, f_vjp = api.vjp(f, *primals)
    self.assertTrue(f_vjp.opaque_residuals)  # can detect if opaque res are used

  def test_basic_opaque_cond_vjp3(self):
    f = lambda x: jax.lax.cond(x > 0, jnp.sin, jnp.cos, x)
    primals = 3.,
    _, f_vjp = api.vjp(f, *primals)
    self.assertTrue(f_vjp.opaque_residuals)  # can detect if opaque res are used

  def test_basic_pytree_error(self):
    def f(x):
      return [x['hi'] * x['bye']]

    y, f_vjp = jax.vjp(f, {'hi': 2., 'bye': 3.})
    f_vjp.args_res = [None]
    y_grad = [1.]
    f_vjp.args_res = [{'hi': 2., 'bye': 3.}]
    arg_ct, = f_vjp(y_grad)
    self.assertAllClose(y, [6.])
    self.assertAllClose(arg_ct, {'hi': 3., 'bye': 2.})

    # TODO(mattjj): Raise an error message.
    # with self.assertRaisesRegex(ValueError, "but the structures differ"):
    #   f_vjp.args_res = [{'hi': 2.}]
    #   f_vjp([1.])

  def test_fsdp_error(self):
    # see https://github.com/jax-ml/jax/pull/27017 for why this is called "fsdp"
    def f2(x, w):
      x = 1. * x
      x = x @ w
      x = 2. * x
      return x

    x = jnp.ones((3, 4))
    w = jnp.ones((4, 4))
    y, f2_vjp = jax.vjp(f2, x, w)
    f2_vjp.args_res[1] = None
    y_grad = jnp.ones((2, 4))
    f2_vjp.args_res[1] = w
    with self.assertRaisesRegex(ValueError, "unexpected JAX type"):
      f2_vjp(y_grad)

  def test_fsdp_vjp3(self):
    # see https://github.com/jax-ml/jax/pull/27017 for why this is called "fsdp"
    def f2(x, w):
      x = 1. * x
      x = x @ w
      x = 2. * x
      return x

    x = jnp.ones((3, 4))
    w = jnp.ones((4, 4))
    y, f2_vjp = api.vjp(f2, x, w)
    f2_vjp.args_res[1] = None
    y_grad = jnp.ones_like(y)
    f2_vjp.args_res[1] = w
    x_grad, w_grad = f2_vjp(y_grad)
    self.assertAllClose(x_grad, 2. * y_grad @ w.T)
    self.assertAllClose(w_grad, 2. * x.T @ y_grad)
    self.assertAllClose(w_grad, 2. * x.T @ y_grad)

  def test_doesnt_leak_symbolic_zeros(self):
    _, vjp = jax.vjp(lambda x: 1., 3.14)
    ans, = vjp(1.0)
    self.assertIsInstance(ans, jax.Array)

  def test_saveable_args_basic(self):
    def f2(x, w):
      x = 1. * x
      x = x @ w
      x = 2. * x
      return x

    x = jnp.ones((3, 4))
    w = jnp.ones((4, 4))
    y, f2_vjp = api.vjp(f2, x, w, saveable_args=(True, False))
    self.assertIsInstance(f2_vjp.args_res[1], api.NotSaveable)
    y_grad = jnp.ones_like(y)
    with self.assertRaisesRegex(
        ValueError, re.compile(r"not-saveable.*args\[1\]", re.DOTALL)):
      f2_vjp(y_grad)
    f2_vjp.args_res[1] = w
    x_grad, w_grad = f2_vjp(y_grad)
    self.assertAllClose(x_grad, 2. * y_grad @ w.T)
    self.assertAllClose(w_grad, 2. * x.T @ y_grad)

  def test_saveable_args_broadcasts(self):
    def f(x, w):
      return x @ w

    x = jnp.ones((3, 4))
    w = jnp.ones((4, 4))
    _, f_vjp = api.vjp(f, x, w, saveable_args=False)
    self.assertIsInstance(f_vjp.args_res[0], api.NotSaveable)
    self.assertIsInstance(f_vjp.args_res[1], api.NotSaveable)
    self.assertLen(jax.tree.leaves(f_vjp), 0)  # nothing saved at all
    f_vjp.args_res = [x, w]
    x_grad, w_grad = f_vjp(jnp.ones((3, 4)))
    self.assertAllClose(x_grad, jnp.ones((3, 4)) @ w.T)
    self.assertAllClose(w_grad, x.T @ jnp.ones((3, 4)))

  def test_saveable_args_loose_prefix(self):
    # a tuple entry in saveable_args can correspond to a dict argument
    def f(d):
      return d['bye'] @ d['hi']

    d = {'hi': jnp.ones((4, 5)), 'bye': jnp.ones((3, 4))}
    _, f_vjp = api.vjp(f, d, saveable_args=((True, False),))
    res = f_vjp.args_res[0]  # mirrors the dict argument
    self.assertAllClose(res['bye'], d['bye'])
    self.assertIsInstance(res['hi'], api.NotSaveable)
    with self.assertRaisesRegex(
        ValueError,
        re.compile(r"not-saveable.*args\[0\]\['hi'\]", re.DOTALL)):
      f_vjp(jnp.ones((3, 5)))
    f_vjp.args_res = [d]  # can restore with the original pytree structure
    d_grad, = f_vjp(jnp.ones((3, 5)))
    self.assertAllClose(d_grad['hi'], d['bye'].T @ jnp.ones((3, 5)))
    self.assertAllClose(d_grad['bye'], jnp.ones((3, 5)) @ d['hi'].T)

  def test_saveable_args_unused_arg_stays_not_needed(self):
    _, f_vjp = api.vjp(jnp.sin, 3., saveable_args=False)
    self.assertIsInstance(f_vjp.args_res[0], api.NotNeeded)
    x_ct, = f_vjp(1.)  # nothing to restore
    self.assertAllClose(x_ct, jnp.cos(3.))

  def test_saveable_args_pass_through_jit(self):
    def f2(x, w):
      x = 1. * x
      x = x @ w
      x = 2. * x
      return x

    @jax.jit
    def g(x, w):
      return jax.vjp(f2, x, w, saveable_args=(True, False))

    @jax.jit
    def h(f2_vjp, w, ct):
      f2_vjp.args_res[1] = w
      return f2_vjp(ct)

    x = jnp.ones((3, 4))
    w = jnp.ones((4, 4))
    y, f2_vjp = g(x, w)
    self.assertIsInstance(f2_vjp.args_res[1], api.NotSaveable)
    y_grad = jnp.ones_like(y)
    with self.assertRaisesRegex(ValueError, "not-saveable"):
      jax.jit(lambda f_vjp, ct: f_vjp(ct))(f2_vjp, y_grad)
    x_grad, w_grad = h(f2_vjp, w, y_grad)
    self.assertAllClose(x_grad, 2. * y_grad @ w.T)
    self.assertAllClose(w_grad, 2. * x.T @ y_grad)

  def test_saveable_args_structure_errors(self):
    f = lambda x, w: x @ w
    x = jnp.ones((3, 4))
    w = jnp.ones((4, 4))
    with self.assertRaisesRegex(ValueError, "number of children"):
      api.vjp(f, x, w, saveable_args=(True,))
    with self.assertRaisesRegex(ValueError, "leaf"):
      api.vjp(f, x, w, saveable_args=(True, (True, True)))
    with self.assertRaisesRegex(ValueError, "tree of bools"):
      api.vjp(f, x, w, saveable_args=(1, True))
    with self.assertRaisesRegex(ValueError, "keys"):
      api.vjp(lambda d: d['x'] @ d['w'], dict(x=x, w=w),
              saveable_args=(dict(x=True, W=False),))

  def test_saveable_args_isomorphic_trees(self):
    # containers are matched by their number of children (and dict keys), so
    # any isomorphic tree works, not just a tuple-tree or a pytree prefix
    Pair = collections.namedtuple('Pair', ['x', 'w'])
    f = lambda d, p: (d['x'] @ d['w']) @ (p.x @ p.w)
    x, w = jnp.ones((3, 3)), 2. * jnp.ones((3, 3))
    args = (dict(x=x, w=w), Pair(3. * x, 4. * w))
    for saveable_args in [((False, True), (False, True)),  # dict order: w, x
                          [dict(w=False, x=True), [False, True]],
                          (dict(w=False, x=True), Pair(False, True))]:
      _, f_vjp = api.vjp(f, *args, saveable_args=saveable_args)
      d_res, p_res = f_vjp.args_res
      self.assertIsInstance(d_res, dict)  # built-in containers are mirrored
      self.assertIsInstance(d_res['w'], api.NotSaveable)
      self.assertIs(type(p_res), tuple)  # other pytree nodes become tuples
      self.assertIsInstance(p_res[0], api.NotSaveable)


class TracebackTest(jtu.JaxTestCase):
  # These tests are to catch regressions in Python traceback sizes. Our
  # second-order APIs can be nested arbitrarily and if each one adds a dozen
  # stack frames then we can end up with very deep tracebacks. We expect the
  # particular `expected_depth` constants in these tests to change from time to
  # time. We just want to know when it happens and what caused it.

  def cur_depth(self):
    return len(inspect.stack())

  def test_traceback_test(self):
    expected_depth_foo = 1
    expected_depth_bar = 2
    init_depth = self.cur_depth()
    def foo():
      self.assertExpectedDepth(init_depth, expected_depth_foo)
      def bar():
        self.assertExpectedDepth(init_depth, expected_depth_bar)
      bar()

    foo()

  def assertExpectedDepth(self, init_depth, expected_depth):
    # `- 1` is for the `assertExpectedDepth` stack frame itself
    self.assertEqual(self.cur_depth() - init_depth - 1, expected_depth)

  def test_scan_traceback(self):
    expected_depth = 5
    init_depth = self.cur_depth()

    def f(c, x):
      self.assertExpectedDepth(init_depth, expected_depth)
      return (c, ())

    jax.lax.scan(f, 0, jnp.arange(4))

  def test_cond_traceback(self):
    if sys.version_info < (3, 13):
      # Fails because 3.11 adds an extra stack frame due to a list comprehension
      self.skipTest("Expected failure.")
    expected_depth = 4
    init_depth = self.cur_depth()

    def f():
      self.assertExpectedDepth(init_depth, expected_depth)

    lax.cond(True, f, lambda: None)

  def test_jit_traceback(self):
    # TODO(dougalm): shoud be able to get this down to 2 or 3
    expected_depth = 6
    init_depth = self.cur_depth()
    @jit
    def foo(x):
      self.assertExpectedDepth(init_depth, expected_depth)
      return x
    foo(1)

  def test_grad_traceback(self):
    # TODO(dougalm): improve this
    expected_depth = 9
    init_depth = self.cur_depth()

    def foo(x):
      self.assertExpectedDepth(init_depth, expected_depth)
      return x

    grad(foo)(1.0)

  def test_vmap_traceback(self):
    # TODO(dougalm): improve this
    expected_depth = 6
    init_depth = self.cur_depth()

    def foo(x):
      self.assertExpectedDepth(init_depth, expected_depth)
      return x

    jax.vmap(foo)(np.arange(3))

  def test_custom_vjp_traceback(self):
    # TODO(dougalm): improve this
    expected_depth_f = 4 if config.custom_vjp3.value else 9
    expected_depth_f_fwd = 19 if config.custom_vjp3.value else 16
    expected_depth_f_rev = 12
    init_depth = self.cur_depth()

    @jax.custom_vjp
    def f(x):
      self.assertExpectedDepth(init_depth, expected_depth_f)
      return x
    f.defvjp(lambda x: (x, None), lambda _, g: (g,))
    f(1.0)

    @jax.custom_vjp
    def g(x):
      return x
    def g_fwd(x):
      self.assertExpectedDepth(init_depth, expected_depth_f_fwd)
      return x, None
    def g_rev(_, g):
      self.assertExpectedDepth(init_depth, expected_depth_f_rev)
      return (g,)
    g.defvjp(g_fwd, g_rev)
    grad(g)(1.0)


class EvalJaxprPrimitiveTest(jtu.JaxTestCase):
  """Tests for eval_jaxpr_p and its transformation rules."""

  def _bind_eval_jaxpr(self, f, *args):
    """Trace f into a jaxpr and evaluate it via eval_jaxpr_p.bind."""
    closed_jaxpr = jax.make_jaxpr(f)(*args)
    return eval_jaxpr_p.bind(*args, call_jaxpr=closed_jaxpr)

  def test_eval_jaxpr_impl(self):
    def f(x, y):
      return [x * y + 1.0]
    x, y = jnp.array(3.0), jnp.array(4.0)
    [result] = self._bind_eval_jaxpr(f, x, y)
    self.assertAllClose(result, x * y + 1.0)

  def test_eval_jaxpr_jvp(self):
    def g(x):
      return self._bind_eval_jaxpr(lambda x: [x ** 3], x)[0]
    x = jnp.array(2.0)
    primals, tangents = jax.jvp(g, (x,), (jnp.ones_like(x),))
    self.assertAllClose(primals, x ** 3)
    self.assertAllClose(tangents, 3.0 * x ** 2)

  def test_eval_jaxpr_grad(self):
    def g(x):
      return self._bind_eval_jaxpr(lambda x: [x ** 3], x)[0]
    x = jnp.array(2.0)
    self.assertAllClose(jax.grad(g)(x), 3.0 * x ** 2)

  def test_eval_jaxpr_vmap(self):
    def g(x):
      return self._bind_eval_jaxpr(lambda x: [x ** 2 + 1.0], x)[0]
    xs = jnp.array([1.0, 2.0, 3.0])
    self.assertAllClose(jax.vmap(g)(xs), xs ** 2 + 1.0)

  def test_eval_jaxpr_jit(self):
    def g(x):
      return self._bind_eval_jaxpr(lambda x: [jnp.sin(x)], x)[0]
    x = jnp.array(1.0)
    self.assertAllClose(jax.jit(g)(x), jnp.sin(x))

  def test_eval_jaxpr_linearize_of_while(self):
    # JaxprTrace partial eval must split eval_jaxpr eqns into known and
    # unknown parts rather than staging them atomically
    def f(x):
      def body(c):
        i, v = c
        v2 = self._bind_eval_jaxpr(lambda u: [jnp.sin(u) * 2.0], v)[0]
        return i + 1, v2
      _, y = lax.while_loop(lambda c: c[0] < 3, body, (0, x))
      return y

    x = jnp.float32(1.)
    ref = lambda v: jnp.sin(jnp.sin(jnp.sin(v) * 2.) * 2.) * 2.
    y, lin = jax.linearize(f, x)
    y_ref, lin_ref = jax.linearize(ref, x)
    self.assertAllClose(y, y_ref)
    self.assertAllClose(lin(jnp.float32(1.)), lin_ref(jnp.float32(1.)))


if __name__ == '__main__':
  absltest.main(testLoader=jtu.JaxTestLoader())
