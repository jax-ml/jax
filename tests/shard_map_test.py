# Copyright 2023 The JAX Authors.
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

from collections.abc import Callable, Generator, Iterable, Iterator, Sequence
from functools import partial
import gc
import itertools as it
import math
import operator as op
from types import SimpleNamespace
from typing import Any, NamedTuple
import unittest

from absl.testing import absltest
from absl.testing import parameterized
import numpy as np

import jax
import jax.ad_checkpoint
from jax import api_util
from jax import lax
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P, UnreducedKind
from jax._src import config
from jax._src import core
from jax._src.random import prng
from jax._src.random import threefry2x32
from jax._src.shard_map import shard_map
from jax._src import test_util as jtu
from jax._src.util import safe_zip, safe_map, partition_list, merge_lists
from jax._src.ad_checkpoint import saved_residuals
from jax._src.mesh import AxisType, get_abstract_mesh, empty_concrete_mesh
from jax._src.interpreters import partial_eval as pe
from jax._src.interpreters.remat import remat_transform
from jax._src import flattree as ft
from jax._src import tree_util
from jax.custom_derivatives import SymbolicZero
import jax.numpy as jnp

from jax.experimental.custom_partitioning import custom_partitioning


config.parse_flags_with_absl()
jtu.request_cpu_devices(8)

map, unsafe_map = safe_map, map
zip, unsafe_zip = safe_zip, zip

# Helper for some tests.
def create_inputs(a_sharding, b_sharding, dtype=None):
  mesh = jtu.create_mesh((2, 2, 2), ('x', 'y', 'z'))
  b, e, f = 8, 8, 8
  m1 = jax.device_put(
      jnp.arange(b * e, dtype=dtype).reshape((b, e)),
      jax.sharding.NamedSharding(mesh, a_sharding))
  m2 = jax.device_put(
      jnp.arange(e * f, dtype=dtype).reshape((e, f)),
      jax.sharding.NamedSharding(mesh, b_sharding))
  return mesh, m1, m2


class ShardMapTest(jtu.JaxTestCase):

  def test_identity(self):
    mesh, a, _ = create_inputs(P('z', ('x', 'y')), P(None, None))
    assert a.addressable_data(0).shape == (4, 2)

    def identity(x):
      return x

    @jax.jit
    def fwd(a):
      c = shard_map(
          identity,
          mesh=mesh,
          in_specs=(P('z', ('x', 'y')),),
          out_specs=P('z', ('x', 'y')))(a)
      return c

    c = fwd(a)
    self.assertEqual(c.addressable_data(0).shape, (4, 2))

  def test_all_gather(self):
    mesh, a, _ = create_inputs(P('z', ('x', 'y')), P(None, None))
    assert a.addressable_data(0).shape == (4, 2)

    @jax.jit
    @partial(shard_map, mesh=mesh,
             in_specs=(P('z', ('x', 'y')),), out_specs=P('z', ('x', 'y')))
    def fwd(a):
      return (lax.all_gather(a, 'z', axis=0, tiled=True),
              lax.all_gather(a, ('x', 'y'), axis=-1, tiled=True))

    c, d = fwd(a)
    self.assertEqual(c.addressable_data(0).shape, (8, 2))
    for i, a_shard in enumerate(np.split(a, 4, axis=1)):
      self.assertAllClose(c.addressable_data(2 * i), a_shard)
    self.assertEqual(d.addressable_data(0).shape, (4, 8))
    for i, a_shard in enumerate(np.split(a, 2, axis=0)):
      self.assertAllClose(d.addressable_data(i), a_shard)

  def test_all_gather_invariant_basic(self):
    mesh = jtu.create_mesh((4,), 'x')
    arr = jnp.arange(8.)

    @jax.jit
    @shard_map(mesh=mesh, in_specs=P('x'), out_specs=P())
    def f(a):
      out = jax.lax.all_gather(a, 'x', tiled=True, to='invarying')
      self.assertEqual(out.aval.mat.varying, set())
      return out

    out = f(arr)
    self.assertArraysEqual(out, arr)

    jtu.check_grads(f, (arr,), order=2)

    def g(x):
      return f(x).sum()
    out = jax.jit(jax.grad(g))(arr)
    self.assertEqual(out.shape, (8,))
    self.assertEqual(out.sharding, NamedSharding(mesh, P('x')))

  @jtu.with_explicit_mesh((4,), 'x')
  def test_all_gather_invariant_grad_no_auto_pcast(self, mesh):
    arr = jax.device_put(jnp.arange(8.), P('x'))

    @jax.jit
    @shard_map(in_specs=P('x'), out_specs=P())
    def f(a):
      return jax.lax.all_gather(a, 'x', to='invarying')

    # The transpose must cast cts to vary over 'x' itself; with auto_pcast off,
    # dynamic_slice won't do it for float operands.
    with config.auto_pcast(False):
      out = jax.jit(jax.grad(lambda x: f(x).sum()))(arr)
    self.assertAllClose(out, jnp.ones_like(arr))

  @parameterized.parameters(['invarying', 'reduced'])
  def test_all_gather_no_check_vma_grad(self, to):
    mesh = jtu.create_mesh((4,), 'x')

    @jax.jit
    @shard_map(mesh=mesh, in_specs=P('x'), out_specs=P(), check_vma=False)
    def f(a):
      return jax.lax.all_gather(a, 'x', tiled=True, to=to)

    arr = jnp.arange(8.)
    self.assertArraysEqual(f(arr), arr)

    ct = jnp.arange(8.) + 1.
    _, f_vjp = jax.vjp(f, arr)
    arr_bar, = f_vjp(ct)
    self.assertAllClose(arr_bar, ct)
    jtu.check_grads(f, (arr,), order=2)

  @jtu.with_explicit_mesh((2,), 'x')
  def test_all_gather_invariant_operand_not_varying_over_axis(self, mesh):
    @jax.jit
    @shard_map(in_specs=P(), out_specs=P())
    def f(a):
      return jax.lax.all_gather(a, 'x', to='invarying')

    with self.assertRaisesRegex(
        ValueError, 'Collective all_gather_invariant must be applied to a '
        'device-varying'):
      f(jnp.arange(2.))

  def test_all_gather_invariant_complex(self):
    mesh, a, _ = create_inputs(P('z', ('x', 'y')), P(None, None),
                               dtype=np.float32)
    assert a.addressable_data(0).shape == (4, 2)

    @jax.jit
    @shard_map(mesh=mesh, in_specs=(P('z', ('x', 'y')),),
               out_specs=(P(None, ('x', 'y')), P('z')))
    def f(a):
      c = jax.lax.all_gather(a, 'z', axis=0, tiled=True, to='invarying')
      self.assertEqual(jax.typeof(c).mat.varying, {'x', 'y'})
      d = jax.lax.all_gather(a, ('x', 'y'), axis=-1, tiled=True, to='invarying')
      self.assertEqual(jax.typeof(d).mat.varying, {'z'})
      return c, d

    c, d = f(a)

    self.assertEqual(c.addressable_data(0).shape, (8, 2))
    for i, a_shard in enumerate(np.split(a, 4, axis=1)):
      self.assertAllClose(c.addressable_data(2 * i), a_shard)

    self.assertEqual(d.addressable_data(0).shape, (4, 8))
    for i, a_shard in enumerate(np.split(a, 2, axis=0)):
      self.assertAllClose(d.addressable_data(i), a_shard)

    def g(x):
      return f(x)[0].sum()

    out1 = jax.jit(jax.grad(g))(a)
    self.assertEqual(out1.shape, (8, 8))
    self.assertEqual(out1.sharding, NamedSharding(mesh, P('z', ('x', 'y'))))

    out2 = jax.grad(g)(a)
    self.assertEqual(out2.shape, (8, 8))
    self.assertEqual(out2.sharding, NamedSharding(mesh, P('z', ('x', 'y'))))

  def test_all_gather_with_axis_index_groups(self):
    mesh, a, _ = create_inputs(P('x', ('y', 'z')), P(None, None))

    @jax.jit
    @partial(
        shard_map,
        mesh=mesh,
        in_specs=(P('x', ('y', 'z')),),
        out_specs=P('x', ('y', 'z')),
    )
    def fwd(a):
      return lax.all_gather(
          a, ('y', 'z'), axis_index_groups=((0, 1), (2, 3)), axis=-1, tiled=True
      )

    c = fwd(a)
    self.assertEqual(c.addressable_data(0).shape, (4, 4))
    for i, row_block in enumerate(np.split(a, 2, axis=0)):
      for j, block in enumerate(np.split(row_block, 2, axis=-1)):
        self.assertAllClose(c.addressable_data(4 * i + 2 * j), block)
        self.assertAllClose(c.addressable_data(4 * i + 2 * j + 1), block)

  def test_with_static_arg(self):
    mesh, a, _ = create_inputs(P('x', 'y'), P(None, None))
    assert a.addressable_data(0).shape == (4, 4)

    def add_one(x, static_shape):
      return x + jnp.ones(static_shape, dtype=x.dtype)

    @jax.jit(static_argnums=(1,))
    def fun(a, static_shape):
      return shard_map(
          add_one,
          mesh=mesh,
          in_specs=(P('x', 'y'), None),
          out_specs=P('x', 'y'))(a, static_shape)

    self.assertAllClose(a + 1, fun(a, a.addressable_data(0).shape))

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_matmul_unreduced(self, mesh):
    np_inp1 = np.arange(8.).reshape(2, 4)
    np_inp2 = np.arange(8.).reshape(4, 2)
    arr1 = jax.device_put(np_inp1, P('x', 'y'))
    arr2 = jax.device_put(np_inp2, P('y', None))

    @jax.jit
    @shard_map(in_specs=(P('x', 'y'), P('y', None)),
               out_specs=P('x', None, unreduced={'y'}))
    def f(a, b):
      c = jnp.einsum('ab,bc->ac', a, b)
      self.assertEqual(c.aval.mat.varying, {'x', 'y'})
      c = jax.lax.pcast(c, 'y', to='unreduced')
      self.assertEqual(c.aval.mat.varying, {'x'})
      self.assertEqual(c.aval.mat.unreduced, {'y'})
      return c

    out = f(arr1, arr2)
    self.assertEqual(out.shape, (2, 2))
    self.assertEqual(out.sharding,
                     NamedSharding(mesh, P('x', None, unreduced={'y'})))

    expected_shards = [np.array([[2., 3.]]), np.array([[26., 31.]]),
                       np.array([[10., 19.]]), np.array([[66., 79.]])]
    for s, es in zip(out.addressable_shards, expected_shards):
      self.assertEqual(s.data.shape, (1, 2))
      self.assertArraysEqual(s.data, es)

    resharded_out = jax.sharding.reshard(out, P('x', None))
    self.assertArraysEqual(resharded_out, np_inp1 @ np_inp2)

    def g(x, y):
      out = f(x, y)
      return jax.sharding.reshard(out, P('x', None)).sum()

    out1, out2 = jax.jit(jax.grad(g, argnums=(0, 1)))(arr1, arr2)
    self.assertEqual(out1.sharding, NamedSharding(mesh, P('x', 'y')))
    self.assertEqual(out2.sharding, NamedSharding(mesh, P('y', None)))

    with jax.set_mesh(jtu.create_mesh((1,), 'x')):
      ex_out1, ex_out2 = jax.jit(jax.grad(lambda x, y: (x @ y).sum(),
                                          argnums=(0, 1)))(np_inp1, np_inp2)
    self.assertArraysAllClose(ex_out1, out1, rtol=2e-4)
    self.assertArraysAllClose(ex_out2, out2, rtol=2e-4)

  @jtu.with_explicit_mesh((2, 1), ('x', 'y'))
  def test_matmul_full_unreduced_out(self, mesh):
    arr1 = jax.device_put(np.ones((8, 4)), P(None, 'x'))
    arr2 = jax.device_put(np.ones((4, 6)), P('x', None))

    @jax.jit
    @shard_map(out_specs=P(unreduced={'x'}))
    def f(a, b):
      c = jnp.dot(a, b)
      self.assertEqual(c.aval.mat.varying, {'x'})
      c = jax.lax.pcast(c, 'x', to='unreduced')
      self.assertEqual(c.aval.mat.unreduced, {'x'})
      return c

    out = f(arr1, arr2)
    self.assertEqual(out.sharding,
                     NamedSharding(mesh, P(None, None, unreduced={'x'})))

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_matmul_unreduced_error(self, mesh):
    np_inp1 = np.arange(8.).reshape(2, 4)
    np_inp2 = np.arange(8.).reshape(4, 2)
    arr1 = jax.device_put(np_inp1, P('x', None))
    arr2 = jax.device_put(np_inp2, P(None, None))

    @jax.jit
    @shard_map(out_specs=P('x', None, unreduced={'y'}))
    def f(a, b):
      c = jnp.einsum('ab,bc->ac', a, b)
      self.assertEqual(c.aval.mat.varying, {'x'})
      return c

    with self.assertRaisesRegex(ValueError, "out_specs passed to shard_map"):
      f(arr1, arr2)

  def test_matmul_reduce_scatter(self):
    mesh, a, b = create_inputs(P('z', 'y'), P('y', None))
    assert a.addressable_data(0).shape == (4, 4)

    @jax.jit
    @partial(shard_map, mesh=mesh,
             in_specs=(P('z', 'y'), P('y', None)),
             out_specs=P(('z', 'y'), None))
    def fwd(a, b):
      c = jnp.matmul(a, b)  # [B.z, F] {y.unreduced}
      return (
          lax.psum_scatter(c, 'y', scatter_dimension=0, tiled=True),
          lax.psum_scatter(c, ('z', 'y'), scatter_dimension=0, tiled=True),
      )

    expected = jnp.matmul(a, b)
    c, d = fwd(a, b)
    self.assertEqual(c.addressable_data(0).shape, (2, 8))
    self.assertAllClose(expected, c)
    self.assertEqual(d.addressable_data(0).shape, (1, 8))
    self.assertAllClose(expected[:4] + expected[4:], d)

  def test_reduce_scatter_with_axis_index_groups(self):
    axis_index_groups = ((0, 2, 4, 6), (1, 3, 5, 7))
    mesh, a, _ = create_inputs(P(None, ('x', 'y', 'z')), P(None, None))
    assert a.addressable_data(0).shape == (8, 1)

    @jax.jit
    @partial(
        shard_map,
        mesh=mesh,
        in_specs=(P(None, ('x', 'y', 'z')),),
        out_specs=P(None, ('x', 'y', 'z')),
    )
    def fwd(a):
      return lax.psum_scatter(
          a,
          ('x', 'y', 'z'),
          scatter_dimension=0,
          axis_index_groups=axis_index_groups,
          tiled=True,
      )

    c = fwd(a)

    self.assertEqual(c.addressable_data(0).shape, (2, 1))

    sum_of_even_columns = np.sum(a[..., axis_index_groups[0]], -1)
    for i, sums in enumerate(np.split(sum_of_even_columns, 4, 0)):
      self.assertAllClose(np.squeeze(c.addressable_data(2 * i), -1), sums)

    sum_of_odd_columns = np.sum(a[..., axis_index_groups[1]], -1)
    for i, sums in enumerate(np.split(sum_of_odd_columns, 4, 0)):
      self.assertAllClose(np.squeeze(c.addressable_data(2 * i + 1), -1), sums)

  def test_collective_permute(self):
    mesh = jtu.create_mesh((8,), 'x')
    a = jax.device_put(
        jnp.arange(8 * 8).reshape((8, 8)),
        jax.sharding.NamedSharding(mesh, P('x', None)))

    @jax.jit
    @partial(
        shard_map, mesh=mesh, in_specs=(P('x', None),), out_specs=P('x', None)
    )
    def fwd(a):
      axis_size = lax.axis_size('x')
      perm = [(j, (j + 1) % axis_size) for j in range(axis_size)]
      return lax.ppermute(a, 'x', perm=perm)

    c = fwd(a)
    self.assertAllClose(c[1, :], a[0, :])

  def test_collective_permute_in_loop_and_after_loop(self):
    n = jax.device_count()
    if n < 2:
      self.skipTest('Requires at least 2 devices')
    mesh = jtu.create_mesh((n,), 'x')
    pairs = [(i, (i + 1) % n) for i in range(n)]
    swap = lambda v: lax.ppermute(v, 'x', pairs)

    def program(a, b):
      # Regression test for https://github.com/openxla/xla/issues/50882.
      # On XLA:CPU, 10 local arrays of 65536 int32s exceed the sequential
      # execution thresholds so both the loop body and outer thunk executors
      # run on worker threads.
      local = tuple(jnp.full((1, 65536), k, jnp.int32) for k in range(10))
      a, local = lax.fori_loop(
          0,
          8,
          lambda i, c: (
              swap(c[0]) + 1,
              tuple(e * 3 + k for k, e in enumerate(c[1])),
          ),
          (a, local),
      )
      chain = []
      for _ in range(8):
        b = swap(b)
        chain.append(b)
      return a, chain, local

    spec = P('x', None)
    sh = NamedSharding(mesh, spec)
    fn = jax.jit(shard_map(program, mesh=mesh, in_specs=spec, out_specs=spec))

    for trial in range(10):
      a_np = (
          np.arange(n, dtype=np.int32)[:, None] * 10_000 + 1_000_000 + trial
      ) + np.zeros((n, 1024), np.int32)
      b_np = a_np + 1_000_000
      a, chain, _ = fn(jax.device_put(a_np, sh), jax.device_put(b_np, sh))

      expected_a = np.roll(a_np, shift=8, axis=0) + 8
      self.assertArraysEqual(a, expected_a)
      for k, c in enumerate(chain):
        self.assertArraysEqual(c, np.roll(b_np, shift=k + 1, axis=0))

  def test_psum_in_cond_and_after_cond(self):
    n = jax.device_count()
    if n < 2:
      self.skipTest('Requires at least 2 devices')
    mesh = jtu.create_mesh((n,), 'x')
    num_elements = 200_000

    def branch(k):
      def f(a):
        # On XLA:CPU, 200k float32 elements (800 KiB) splits across worker
        # threads and completes asynchronously.
        h = jnp.sin(a + k)
        return lax.psum(h, 'x'), h
      return f

    def program(i, a, b, c):
      a, b, c = a[0], b[0], c[0]
      y, h = lax.cond(i > 0, branch(0.0), branch(1.0), a)
      # Depend on c.sum() so XLA schedules this psum after lax.cond.
      z = lax.psum(b + 0.0 * c.sum(), 'x')
      # On XLA:CPU, more than 8 thunks in the entry computation forces the
      # outer thunk executor to run asynchronously.
      more = sum(jnp.sort(c * (k + 2.0))[::-1] for k in range(12))
      return y[None], z[None], h[None], more[None]

    split = NamedSharding(mesh, P('x'))
    whole = NamedSharding(mesh, P())
    a0 = np.linspace(0.0, 3.0, n * num_elements, dtype=np.float32).reshape(
        n, num_elements
    )
    b0 = (
        np.full((n, num_elements), 1_000_000.0, dtype=np.float32)
        + np.arange(n, dtype=np.float32)[:, None]
    )
    c0 = np.arange(n * 5000, dtype=np.float32).reshape(n, 5000)
    args = (
        jax.device_put(np.asarray(1, np.int32), whole),
        jax.device_put(a0, split),
        jax.device_put(b0, split),
        jax.device_put(c0, split),
    )

    fn = jax.jit(
        shard_map(
            program,
            mesh=mesh,
            in_specs=(P(), P('x'), P('x'), P('x')),
            out_specs=P('x'),
            check_vma=False,
        )
    )
    expected_z = np.broadcast_to(b0.sum(axis=0), (n, num_elements))
    for trial in range(10):
      y, z, *_ = jax.block_until_ready(fn(*args))
      self.assertLessEqual(
          np.max(np.abs(np.asarray(y))),
          float(n),
          msg=f'trial {trial}: y took values from the second psum',
      )
      self.assertArraysEqual(z, expected_z)

  @jtu.run_on_devices("gpu")
  @jtu.ignore_warning(category=DeprecationWarning, message="jax.lax.psend is deprecated")
  @jtu.ignore_warning(category=DeprecationWarning, message="jax.lax.precv is deprecated")
  def test_psend_precv_basic_two_gpus(self):
    mesh = jtu.create_mesh((2,), 'x')
    a = jax.device_put(
        jnp.arange(2 * 2, dtype=jnp.float32).reshape((2, 2)),
        jax.sharding.NamedSharding(mesh, P('x', None)))
    weights = jax.random.uniform(
        key=jax.random.key(0), shape=(2, 1), dtype=jnp.float32)

    @jax.jit
    @partial(
        shard_map, mesh=mesh, in_specs=(P('x', None),), out_specs=P('x', None)
    )
    def fwd(a):
      return_dtype_and_shape = jax.ShapeDtypeStruct.like(a)
      fwd_token = jax.lax.psend(a, 'x', [(0, 1)])
      data = jax.lax.precv(
          fwd_token, return_dtype_and_shape, 'x', [(0, 1)])
      # Here we use an optimization barrier to enforce an arbitrary ordering of
      # operations. This makes sure the mat mul only happens after the recv is
      # complete.
      weights_, _ = (
          jax.lax.optimization_barrier(
              (weights, data)
          )
      )
      res = jnp.dot(weights_, data)

      # send the compute result back to the first device
      bwd_token = jax.lax.psend(
          res,
          axis_name='x',
          perm=[(1, 0)],
      )

      bwd_data = jax.lax.precv(
          bwd_token,
          out_shape=return_dtype_and_shape,
          axis_name='x',
          perm=[(1, 0)]
      )
      return bwd_data

    c = fwd(a)
    self.assertEqual(c.shape, a.shape)

  @jtu.run_on_devices("gpu")
  @jtu.ignore_warning(category=DeprecationWarning, message="jax.lax.psend is deprecated")
  @jtu.ignore_warning(category=DeprecationWarning, message="jax.lax.precv is deprecated")
  def test_psend_precv_basic_with_no_deadlock_cycle(self):
    mesh = jtu.create_mesh((8,), 'x')
    a = jax.device_put(
        jnp.arange(8 * 8, dtype=jnp.float32).reshape((8, 8)),
        jax.sharding.NamedSharding(mesh, P('x', None)))
    weights = jax.random.uniform(
        key=jax.random.key(0), shape=(8, 1), dtype=jnp.float32)

    @jax.jit
    @partial(
        jax.shard_map, mesh=mesh, in_specs=(P('x', None),), out_specs=P('x', None)
    )
    def fwd(a):
      return_dtype_and_shape = jax.ShapeDtypeStruct.like(a)

      # We define the "forward edge" to be the device-to-device communication
      # originating from device 0 in increasing indices.
      fwd_token = jax.lax.psend(
          a,
          axis_name="x",
          perm=[(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7)],
      )

      data = jax.lax.precv(
          fwd_token,
          out_shape=return_dtype_and_shape,
          axis_name="x",
          perm=[(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7)],
      )

      # Here we use an optimization barrier to enforce an arbitrary ordering of
      # collectives. This will make sure compute happens after recv on the forward
      # edge, and by extension will make sure the send on the back edge happens
      # after the recv on the forward edge. Without this optimization barrier, the
      # send on the backward edge might slip before the forward edge recv ops are
      # completed, and will cause a deadlock.
      weights_, _ = (
          jax.lax.optimization_barrier(
              (weights, data)
          )
      )
      res = jnp.dot(weights_, data)

      # send the compute result back to the first device
      bwd_token = jax.lax.psend(
          res,
          axis_name="x",
          perm=[(7, 0)],
      )

      bwd_data = jax.lax.precv(
          bwd_token,
          out_shape=return_dtype_and_shape,
          axis_name="x",
          perm=[(7, 0)]
      )
      return bwd_data

    c = fwd(a)
    self.assertEqual(c.shape, a.shape)

  @jtu.run_on_devices('gpu')
  @jtu.ignore_warning(category=DeprecationWarning, message="jax.lax.psend is deprecated")
  @jtu.ignore_warning(category=DeprecationWarning, message="jax.lax.precv is deprecated")
  def test_psend_precv_basic_with_deadlock_cycle(self):
    mesh = jtu.create_mesh((2,), 'x')
    a = jax.device_put(
        jnp.arange(2 * 2, dtype=jnp.float32).reshape((2, 2)),
        jax.sharding.NamedSharding(mesh, P('x', None)),
    )

    @jax.jit
    @partial(
        jax.shard_map,
        mesh=mesh,
        in_specs=P('x', None),
        out_specs=P('x', None),
    )
    def fwd(a):
      return_dtype_and_shape = jax.ShapeDtypeStruct.like(a)
      fwd_token = jax.lax.psend(
          a,
          axis_name='x',
          perm=[(0, 1), (1, 0)],
      )

      data = jax.lax.precv(
          fwd_token,
          out_shape=return_dtype_and_shape,
          axis_name='x',
          perm=[(0, 1), (1, 0)],
      )
      return data
    expected_error_message = (
        'Expected send and recv instructions to have non-cyclical'
        ' source-target pairs'
    )
    with self.assertRaisesRegex(
        jax.errors.JaxRuntimeError, expected_error_message
    ):
      fwd(a)

  @jtu.run_on_devices('gpu')
  @jtu.ignore_warning(category=DeprecationWarning, message="jax.lax.psend is deprecated")
  @jtu.ignore_warning(category=DeprecationWarning, message="jax.lax.precv is deprecated")
  def test_psend_precv_basic_with_dangling_recv(self):
    mesh = jtu.create_mesh((2,), 'x')
    a = jax.device_put(
        jnp.arange(2 * 2, dtype=jnp.float32).reshape((2, 2)),
        jax.sharding.NamedSharding(mesh, P('x', None)),
    )

    @jax.jit
    @partial(
        jax.shard_map,
        mesh=mesh,
        in_specs=P('x', None),
        out_specs=P('x', None),
    )
    def fwd(a):
      return_dtype_and_shape = jax.ShapeDtypeStruct.like(a)
      data = jax.lax.precv(
          jax.lax.create_token(),
          out_shape=return_dtype_and_shape,
          axis_name='x',
          perm=[(0, 1)],
      )
      return data

    expected_error_message = 'Expected send to match recv'
    with self.assertRaisesRegex(
        jax.errors.JaxRuntimeError, expected_error_message
    ):
      fwd(a)

  @jtu.run_on_devices('gpu')
  @jtu.ignore_warning(category=DeprecationWarning, message="jax.lax.psend is deprecated")
  @jtu.ignore_warning(category=DeprecationWarning, message="jax.lax.precv is deprecated")
  def test_psend_precv_basic_with_non_matching_source_target_pairs(self):
    mesh = jtu.create_mesh((2,), 'x')
    a = jax.device_put(
        jnp.arange(2 * 2, dtype=jnp.float32).reshape((2, 2)),
        jax.sharding.NamedSharding(mesh, P('x', None)),
    )

    @jax.jit
    @partial(
        jax.shard_map,
        mesh=mesh,
        in_specs=P('x', None),
        out_specs=P('x', None),
    )
    def fwd(a):
      return_dtype_and_shape = jax.ShapeDtypeStruct.like(a)
      fwd_token = jax.lax.psend(
          a,
          axis_name='x',
          perm=[(0, 1)],
      )

      data = jax.lax.precv(
          fwd_token,
          out_shape=return_dtype_and_shape,
          axis_name='x',
          perm=[(1, 0)],
      )
      return data

    expected_error_message = (
        'Deadlock detected. Last checked instructions: %psend'
    )
    with self.assertRaisesRegex(
        jax.errors.JaxRuntimeError, expected_error_message
    ):
      fwd(a)

  @jtu.run_on_devices('gpu')
  @jtu.ignore_warning(category=DeprecationWarning, message="jax.lax.psend is deprecated")
  @jtu.ignore_warning(category=DeprecationWarning, message="jax.lax.precv is deprecated")
  def test_psend_precv_basic_with_duplicate_source_target_pairs(self):
    mesh = jtu.create_mesh((2,), 'x')
    a = jax.device_put(
        jnp.arange(2 * 2, dtype=jnp.float32).reshape((2, 2)),
        jax.sharding.NamedSharding(mesh, P('x', None)),
    )

    @jax.jit
    @partial(
        jax.shard_map,
        mesh=mesh,
        in_specs=P('x', None),
        out_specs=P('x', None),
    )
    def fwd(a):
      return_dtype_and_shape = jax.ShapeDtypeStruct.like(a)
      fwd_token = jax.lax.psend(
          a,
          axis_name='x',
          perm=[(0, 1), (0, 1)],
      )

      data = jax.lax.precv(
          fwd_token,
          out_shape=return_dtype_and_shape,
          axis_name='x',
          perm=[(1, 0)],
      )
      return data

    expected_error_message = (
        'psend sources and destinations must be unique'
    )
    with self.assertRaisesRegex(
        ValueError, expected_error_message
    ):
      fwd(a)

  @jtu.run_on_devices("gpu")
  @jtu.ignore_warning(category=DeprecationWarning, message="jax.lax.psend is deprecated")
  @jtu.ignore_warning(category=DeprecationWarning, message="jax.lax.precv is deprecated")
  def test_psend_precv_reverse_two_gpus(self):
    mesh = jtu.create_mesh((2,), 'x')
    a = jax.device_put(
        jnp.arange(2 * 2, dtype=jnp.float32).reshape((2, 2)),
        jax.sharding.NamedSharding(mesh, P('x', None)))
    @jax.jit
    @partial(
        jax.shard_map, mesh=mesh, in_specs=(P('x', None),), out_specs=P('x', None)
    )
    def fwd(a):
      return_dtype_and_shape = jax.ShapeDtypeStruct.like(a)
      dummy_data = jax.lax.precv(
          jax.lax.create_token(),
          out_shape=return_dtype_and_shape,
          axis_name="x",
          perm=[(0, 1)],
      )

      _ = jax.lax.psend(
          dummy_data,
          axis_name="x",
          perm=[(0, 1)],
      )
      return dummy_data

    c = fwd(a)
    self.assertAllClose(c, jnp.zeros_like(a))

  def test_collective_permute_with_multiple_axis_names(self):
    mesh = jtu.create_mesh((2, 2, 2), ('x', 'y', 'z'))
    a = jax.device_put(
        jnp.arange(8 * 8).reshape((4, 16)),
        jax.sharding.NamedSharding(mesh, P('x', ('y', 'z'))),
    )

    @jax.jit
    @partial(
        shard_map,
        mesh=mesh,
        in_specs=(P('x', ('y', 'z')),),
        out_specs=P('x', ('y', 'z')),
    )
    def fwd(a):
      xy_axis_size = lax.axis_size(('x', 'y'))
      yz_axis_size = lax.axis_size(('y', 'z'))
      xy_perm = [(j, (j + 1) % xy_axis_size) for j in range(xy_axis_size)]
      yz_perm = [(j, (j + 1) % yz_axis_size) for j in range(yz_axis_size)]
      return (
          lax.ppermute(a, ('x', 'y'), perm=xy_perm),
          lax.ppermute(a, ('y', 'z'), perm=yz_perm),
      )

    c, d = fwd(a)
    for i in range(8):
      self.assertAllClose(
          a.addressable_data(i), c.addressable_data((i + 2) % 8)
      )
      self.assertAllClose(
          a.addressable_data(i), d.addressable_data(4 * (i // 4) + (i + 1) % 4)
      )

  @parameterized.named_parameters(
      dict(
          testcase_name='_single_axis_name', axis_name='x', mesh_axes=dict(x=8)
      ),
      dict(
          testcase_name='_multiple_axis_names',
          axis_name=('x', 'y'),
          mesh_axes=dict(x=4, y=2),
      ),
  )
  def test_all_to_all(self, axis_name, mesh_axes):
    mesh = jtu.create_mesh(tuple(mesh_axes.values()), tuple(mesh_axes.keys()))
    a = jax.device_put(
        jnp.arange(8 * 8).reshape((8, 8)),
        jax.sharding.NamedSharding(mesh, P(axis_name, None)),
    )

    @jax.jit
    @partial(
        shard_map,
        mesh=mesh,
        in_specs=(P(axis_name, None),),
        out_specs=P(None, axis_name),
    )
    def fwd(a):
      return lax.all_to_all(
          a, axis_name, split_axis=1, concat_axis=1, tiled=True
      )

    c = fwd(a)
    assert (c == jnp.reshape(a.T, (1, 64))).all()

  @parameterized.named_parameters(
      dict(
          testcase_name='_partial_replicated', replicate_on_axes='x',
      ),
      dict(
          testcase_name='_fully_replicated',
          replicate_on_axes=('x', 'y'),
      ),
  )
  @jtu.run_on_devices("gpu")
  def test_pbroadcast(self, replicate_on_axes):
    mesh = jtu.create_mesh((4, 2), ('x', 'y'))
    sharded_axes = set(mesh.axis_names) - set(replicate_on_axes)
    sharded_axes = None if not sharded_axes else list(sharded_axes)
    in_out_sharding = jax.sharding.NamedSharding(mesh, P(sharded_axes, None))
    a = jax.device_put(jnp.arange(16).reshape((4, 4)), in_out_sharding)

    @jax.jit
    @partial(
        shard_map,
        mesh=mesh,
        in_specs=(in_out_sharding.spec,),
        out_specs=in_out_sharding.spec,
        check_vma=False,
    )
    def fwd(x):
      axis_index = lax.axis_index(replicate_on_axes)
      x = jnp.where(axis_index == 0, x + 1, x)
      return lax.pbroadcast(x, replicate_on_axes, source=0)

    c = fwd(a)  # Don't crash
    self.assertAllClose(c, a + 1)

  @jtu.run_on_devices("gpu")
  def test_pbroadcast_dynamic_root(self):
    # Test pbroadcast with dynamic source (has_dynamic_root=True) via shard_map.
    # The broadcast root is passed as a jitted function argument (not hardcoded),
    # exercising the has_dynamic_root path end-to-end.
    mesh = jtu.create_mesh((4,), ('x',))
    in_out_sharding = jax.sharding.NamedSharding(mesh, P('x', None))
    scalar_sharding = jax.sharding.NamedSharding(mesh, P())
    a = jax.device_put(jnp.arange(16).reshape((4, 4)), in_out_sharding)

    @jax.jit
    @partial(
        shard_map,
        mesh=mesh,
        in_specs=(in_out_sharding.spec, P()),
        out_specs=in_out_sharding.spec,
    )
    def fwd(x, root):
      return lax.pbroadcast(x, 'x', source=root)

    for root in range(4):
      root_arr = jax.device_put(jnp.int32(root), scalar_sharding)
      c = fwd(a, root_arr)
      # Every device should receive the shard held by device `root`.
      expected = jnp.broadcast_to(a[root:root + 1], a.shape)
      self.assertAllClose(c, expected)

  def test_all_to_all_with_axis_index_groups(self):
    mesh = jtu.create_mesh((4,), ('x',))
    a = jax.device_put(
        jnp.arange(4 * 4).reshape((4, 4)),
        jax.sharding.NamedSharding(mesh, P('x', None)),
    )
    self.assertEqual(a.addressable_data(0).shape, (1, 4))

    @jax.jit
    @partial(
        shard_map,
        mesh=mesh,
        in_specs=(P('x', None),),
        out_specs=P(None, 'x'),
    )
    def fwd(a):
      return lax.all_to_all(
          a,
          'x',
          split_axis=1,
          concat_axis=0,
          axis_index_groups=((0, 1), (2, 3)),
          tiled=True,
      )

    c = fwd(a)

    # Each shard corresponds to a quadrant rather than a row.
    self.assertEqual(c.addressable_data(0).shape, (2, 2))
    for i, row_block in enumerate(np.split(a, 2, axis=0)):
      for j, block in enumerate(np.split(row_block, 2, axis=-1)):
        self.assertAllClose(block, c.addressable_data(2 * i + j))

  def test_all_to_all_with_axis_index_groups_vmap(self):
    mesh = jtu.create_mesh((4,), ('x',))
    a2a = partial(lax.all_to_all, axis_name='x', split_axis=0, concat_axis=0,
                  axis_index_groups=((0, 1), (2, 3)), tiled=True)

    # vmap over an axis other than 'x', with the operand batched and unbatched
    @partial(shard_map, mesh=mesh, in_specs=P('x'), out_specs=P('x'))
    def f(x):
      c = jnp.arange(2.)
      ys = jax.vmap(a2a)(x)
      ys_expected = jnp.stack([a2a(x[0]), a2a(x[1])])
      zs = jax.vmap(lambda c: c * a2a(x[0]))(c)
      zs_expected = c[:, None] * a2a(x[0])[None]
      return ys, ys_expected, zs, zs_expected

    ys, ys_expected, zs, zs_expected = f(jnp.arange(16.).reshape(8, 2))
    self.assertAllClose(ys, ys_expected)
    self.assertAllClose(zs, zs_expected)

  def test_all_to_all_grad(self):
    mesh = jtu.create_mesh((4,), 'x')
    a = jax.device_put(
        jnp.arange(8 * 8, dtype=jnp.float32).reshape((8, 8)),
        jax.sharding.NamedSharding(mesh, P('x', None)),
    )
    self.assertEqual(a.addressable_data(0).shape, (2, 8))

    @jax.jit
    @partial(
        shard_map, mesh=mesh, in_specs=(P('x', None),), out_specs=P(None, 'x')
    )
    def fwd(x):
      return lax.all_to_all(x, 'x', split_axis=1, concat_axis=0, tiled=True)

    c = fwd(a)
    self.assertEqual(c.addressable_data(0).shape, (8, 2))
    self.assertAllClose(a, c)

    @jax.jit
    @partial(jax.grad, has_aux=True)
    def loss_and_grad(x):
      loss = fwd(x).sum() * 2
      return loss, loss

    grad, loss = loss_and_grad(a)
    self.assertEqual(loss, 2 * sum(range(64)))
    self.assertAllClose(grad, 2 * np.ones_like(a))

  def test_eager_repr(self):
    mesh = jtu.create_mesh((2, 2), ('x', 'y'))
    s = None

    @partial(shard_map, mesh=mesh, in_specs=P('x', 'y'), out_specs=P('x', 'y'))
    def f(x):
      nonlocal s
      s = str(x)
      return x
    _ = f(np.arange(8 * 8.).reshape(8, 8))

    self.assertIsInstance(s, str)
    self.assertIn('at mesh coordinates', s)

  def test_jvp_basic(self):
    mesh = jtu.create_mesh((2, 2), ('x', 'y'))
    g = shard_map(lambda x: jnp.sin(jnp.cos(x)), mesh=mesh,
                  in_specs=(P('x', 'y'),), out_specs=P('x', 'y'))
    args = np.arange(4 * 4.).reshape(4, 4),
    jtu.check_grads(g, args, 2, ['fwd'])
    jtu.check_grads(jax.jit(g), args, 2, ['fwd'])

  @jtu.thread_unsafe_test()  # toggles process-global GC
  def test_grad_lowering_independent_of_gc(self):
    # https://github.com/jax-ml/jax/issues/43435
    mesh = jtu.create_mesh((2,), 'x')

    def lowered_text(collect):
      def body(x, w):
        m = jax.lax.stop_gradient(jnp.exp(x))
        cycle = [m * w]
        cycle.append(cycle)  # dead eqn kept alive until the gc runs
        del cycle
        if collect:
          gc.collect()
        return jnp.tanh(jnp.sin(w)) + m * w
      f = shard_map(body, mesh=mesh, in_specs=P('x'), out_specs=P('x'))
      g = jax.jit(jax.grad(lambda x, w: f(x, w).sum(), argnums=(0, 1)))
      s = jax.ShapeDtypeStruct((8,), jnp.float32)
      return g.lower(s, s).as_text()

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

  def test_linearize_basic(self):
    mesh = jtu.create_mesh((2, 2), ('x', 'y'))
    g = shard_map(lambda x: jnp.sin(jnp.cos(x)), mesh=mesh,
                  in_specs=(P('x', 'y'),), out_specs=P('x', 'y'))
    x = np.arange(4 * 4.).reshape(4, 4)

    y, y_dot = jax.jvp(g, [x], [x])

    y_, g_lin = jax.linearize(g, x)
    y_dot_ = g_lin(x)

    self.assertAllClose(y, y_, check_dtypes=False)
    self.assertAllClose(y_dot, y_dot_, check_dtypes=False)

  def test_linearize_basic_repres(self):
    mesh = jtu.create_mesh((2, 2), ('x', 'y'))
    g = shard_map(lambda x: jax.lax.sin(jax.lax.cos(x)), mesh=mesh,
                  in_specs=(P('x',),), out_specs=P('x',))
    x = np.arange(4.)

    y, y_dot = jax.jvp(g, [x], [x])

    y_, g_lin = jax.linearize(g, x)
    y_dot_ = g_lin(x)

    self.assertAllClose(y, y_, check_dtypes=False)
    self.assertAllClose(y_dot, y_dot_, check_dtypes=False)

  def test_linearize_basic_repres_jit(self):
    mesh = jtu.create_mesh((2, 2), ('x', 'y'))
    g = shard_map(lambda x: jnp.sin(jnp.cos(x)), mesh=mesh,
                  in_specs=(P('x',),), out_specs=P('x',))
    x = np.arange(4.)

    y, y_dot = jax.jvp(g, [x], [x])

    y_, g_lin = jax.linearize(g, x)
    y_dot_ = g_lin(x)

    self.assertAllClose(y, y_, check_dtypes=False)
    self.assertAllClose(y_dot, y_dot_, check_dtypes=False)

  def test_replication_checker_eager(self):
    mesh = jtu.create_mesh((2, 2), ('x', 'y'))
    x = np.arange(8 * 8.).reshape(8, 8)

    def f(x):
      return 2 * x
    def g(x):
      return shard_map(f, mesh=mesh, in_specs=(P('x', 'y'),), out_specs=P(None, 'y'))(x)

    with self.assertRaisesRegex(ValueError, 'statically inferred'):
      g(x)

    def f2(x):
      return jax.lax.psum(x, 'x')
    def g2(x):
      return shard_map(f2, mesh=mesh, in_specs=(P('x', 'y'),), out_specs=P(None, 'y'))(x)
    _ = g2(x)  # doesn't crash

  def test_replication_checker_jit(self):
    mesh = jtu.create_mesh((2, 2), ('x', 'y'))
    x = np.arange(8 * 8.).reshape(8, 8)

    def g(x):
      return shard_map(lambda x: x * 2, mesh=mesh, in_specs=P('x', 'y'),
                       out_specs=P(None, 'y'))(x)

    with self.assertRaisesRegex(ValueError, 'statically inferred'):
      jax.jit(g)(x)

    def g2(x):
      return shard_map(lambda x: jax.lax.psum(x, 'x'), mesh=mesh,
                       in_specs=P('x', 'y'), out_specs=P(None, 'y'))(x)
    jax.jit(g2)(x)  # doesn't crash

  def test_process_env_traces(self):
    mesh = Mesh(np.array(jax.devices()[:4]), ('x',))
    x = np.arange(8.)

    def g(x):
      y = (3. * x).sum()
      z = shard_map(lambda x: 2 * x * y, mesh=mesh,
                    in_specs=(P('x'),), out_specs=P('x'))(np.arange(8.))
      return z

    jtu.check_grads(g, (x,), modes=['fwd'], order=2)

  def test_eager_control_flow(self):
    mesh = jtu.create_mesh((2, 2), ('x', 'y'))
    x = jnp.arange(2 * 2.).reshape(2, 2)

    def f(x):
      y = jax.lax.psum(x, ('x', 'y'))
      if y < 0:
        return x
      else:
        return -x

    def g(x):
      return shard_map(f, mesh=mesh, in_specs=(P('x', 'y'),), out_specs=P('x', 'y'))(x)
    y = g(x)
    self.assertAllClose(y, -x, check_dtypes=False)

  def test_outer_jit_detects_shard_map_mesh(self):
    mesh = jtu.create_mesh((2, 2), ('x', 'y'))
    f = shard_map(lambda x: x.reshape(1, *x.shape), mesh=mesh, in_specs=P(),
                  out_specs=P('x'))
    _ = jax.jit(f)(jnp.array(2.0))  # doesn't crash

  def test_vmap_basic(self):
    mesh = jtu.create_mesh((2, 2), ('x', 'y'))
    x = jnp.arange(8 * 8.).reshape(8, 8)

    def g(x):
      return shard_map(lambda x: 2. * x, mesh=mesh,
                       in_specs=P('y'), out_specs=P('y'))(x)
    y = jax.vmap(g)(x)
    self.assertAllClose(y, 2 * x, check_dtypes=False)

  def test_vmap_basic_axis_name(self):
    mesh = jtu.create_mesh((2, 2), ('x', 'y'))
    x = jnp.arange(8 * 8.).reshape(8, 8)

    def g(x):
      return shard_map(lambda x: 2. * x, mesh=mesh,
                       in_specs=P('y'), out_specs=P('y'))(x)
    y = jax.vmap(g, axis_name='i')(x)
    self.assertAllClose(y, 2 * x, check_dtypes=False)

  def test_vmap_basic_axis_name_reuse_mesh_name(self):
    mesh = jtu.create_mesh((2, 2), ('x', 'y'))
    x = jnp.arange(8 * 8.).reshape(8, 8)

    def g(x):
      return shard_map(lambda x: 2. * x, mesh=mesh,
                       in_specs=P('y'), out_specs=P('y'))(x)
    y = jax.vmap(g, axis_name='x')(x)  # NOTE reuse same 'x' as on mesh
    self.assertAllClose(y, 2 * x, check_dtypes=False)

  def test_tree_prefix_error(self):
    mesh = jtu.create_mesh((2, 2), ('x', 'y'))

    @partial(shard_map, mesh=mesh, in_specs=([P('x', 'y')],), out_specs=P('x', 'y'))
    def f(x):
      return x

    x = jnp.arange(8 * 8.).reshape(8, 8)
    with self.assertRaisesRegex(ValueError, r'shard_map in_specs\[0\]'):
      f([x, x])

  def test_rank_errors(self):
    mesh = jtu.create_mesh((2, 2), ('x', 'y'))

    def foo():
      return {'hi': [3.]}

    with self.assertRaisesRegex(ValueError, 'which has length 1'):
      shard_map(foo, mesh=mesh, in_specs=(), out_specs={'hi': P('x')})()

    with self.assertRaisesRegex(ValueError, 'which has length 1'):
      jax.jit(lambda: shard_map(foo, mesh=mesh,
                                in_specs=(), out_specs={'hi': P('x')})())()

    with self.assertRaisesRegex(ValueError, 'which has rank 0'):
      shard_map(foo, mesh=mesh, in_specs=({'hi': P('x')},), out_specs=())(
          {'hi': [jnp.array(3.)]})

    with self.assertRaisesRegex(ValueError,
                                r'consider using an in_specs entry of `P\(\)`'):
      shard_map(foo, mesh=mesh, in_specs=P(None), out_specs=())(3.)

  def test_reverse_mode_ad(self):
    mesh = jtu.create_mesh((2, 2), ('x', 'y'))

    @jax.jit
    @partial(shard_map, mesh=mesh,
             in_specs=(P('x',), P(None)), out_specs=P('x',))
    def f(x, y):
      return jnp.sin(x) + 3 + jnp.tan(2.) * jnp.cos(x) + y

    x = jnp.arange(8.) / 10.
    y = jnp.arange(4.) / 10.
    jtu.check_grads(f, (x, y), modes=['fwd', 'rev'], order=2)

  def test_post_process(self):
    # JVPTrace.post_process_shard_map and JaxprTrace.post_process_shard_map
    mesh = jtu.create_mesh((2, 2), ('x', 'y'))

    def f(x):
      @partial(shard_map, mesh=mesh, in_specs=P('x'), out_specs=P('x'))
      def g(y):
        return jnp.sin(y) * jnp.sin(x).sum()
      return g(jnp.arange(8.))

    x = jnp.arange(8.)
    _, f_lin = jax.linearize(f, x)
    y_dot = f_lin(x)

    y_dot_expected = jnp.sin(jnp.arange(8.)) * (jnp.cos(x) * x).sum()
    self.assertAllClose(y_dot, y_dot_expected, check_dtypes=False)

  @jtu.run_on_devices('gpu', 'tpu')
  def test_axis_index(self):
    mesh = jtu.create_mesh((4,), 'x')

    @jax.jit
    @partial(shard_map, mesh=mesh, in_specs=(), out_specs=P('x'))
    def f():
      return jax.lax.axis_index('x')[None]

    x = f()
    self.assertAllClose(x, jnp.arange(4), check_dtypes=False)

  def test_optimize_remat(self):
    mesh = jtu.create_mesh((4,), 'x')

    @jax.custom_vjp
    def f(x):
      return jnp.tan(x)

    def f_fwd(x):
      return jax.lax.psum(x, 'x'), (x,)

    def f_bwd(res, g):
      x, = res
      cos_x = jnp.cos(x)
      return (cos_x * g,)

    f.defvjp(f_fwd, f_bwd, optimize_remat=True)

    @jax.jit
    @jax.shard_map(mesh=mesh, in_specs=P(), out_specs=P())
    def temp(x):
      out = jax.remat(f)(x)
      out = out ** 2
      return out

    jax.grad(lambda x: temp(x).sum())(jnp.arange(4.))

  def test_remat_basic(self):
    # this tests remat-of-shmap
    mesh = Mesh(np.array(jax.devices()[:4]), ('x',))

    # check param updating is handled
    @jax.remat
    @partial(shard_map, mesh=mesh, in_specs=P('x'), out_specs=P('x'))
    def f(x):
      return jnp.sin(jnp.sin(x))

    x = jnp.arange(4.)
    g = jax.grad(lambda x: f(x).sum())(x)  # doesn't crash
    self.assertAllClose(g, jnp.cos(jnp.sin(x)) * jnp.cos(x), check_dtypes=False,
                        atol=1e-3, rtol=1e-3)
    saved_res = saved_residuals(f, x)
    self.assertLen(saved_res, 1)

    # also check residuals are handled correctly
    @partial(jax.remat, policy=jax.checkpoint_policies.everything_saveable)
    @partial(shard_map, mesh=mesh, in_specs=P('x'), out_specs=P('x'))
    def f2(x):
      return jnp.sin(jnp.sin(x))

    g2 = jax.grad(lambda x: f2(x).sum())(x)  # doesn't crash
    self.assertAllClose(g2, jnp.cos(jnp.sin(x)) * jnp.cos(x),
                        check_dtypes=False, atol=1e-3, rtol=1e-3)
    saved_res = saved_residuals(f2, x)
    self.assertLen(saved_res, 2)

  @jtu.with_explicit_mesh((2,), ('i',), axis_types=(AxisType.Auto,))
  def test_remat_transform(self, mesh):
    # exercise `env` logic in remat_subtrace. can't be targeted from jax.remat
    # API while that's an initial-style primitive.
    checkpoint_name = jax.ad_checkpoint.checkpoint_name
    policy = jax.ad_checkpoint.checkpoint_policies.save_only_these_names('foo')

    def f(x):
      y = checkpoint_name(jax.lax.sin(x), 'foo')
      z = jax.smap(lambda x: x * jax.lax.cos(y).sum(), in_axes=0, out_axes=0, axis_name='i')(x)
      return z.sum()

    x = jax.device_put(jnp.arange(2.), jax.P('i'))
    y1, f_ = remat_transform(policy, f, x, custom_vjp_rules=True)  # don't crash
    y2 = f_(x)
    self.assertAllClose(y1, y2, check_dtypes=False)

  def test_shmap_of_remat_basic(self):
    mesh = Mesh(np.array(jax.devices()[:4]), ('x',))

    x = jnp.arange(4.)

    @partial(shard_map, mesh=mesh, in_specs=P('x'), out_specs=P('x'))
    @partial(jax.remat, policy=jax.checkpoint_policies.everything_saveable)
    def f2(x):
      return jnp.sin(x)

    g2 = jax.grad(lambda x: f2(x).sum())(x)  # doesn't crash
    self.assertAllClose(g2, jnp.cos(x), check_dtypes=False)

  @jtu.skip_on_flag("jax_skip_slow_tests", True)
  def test_remat_scalar_residuals(self):
    mesh = Mesh(np.array(jax.devices()[:4]), ('x',))

    @partial(jax.remat, policy=jax.checkpoint_policies.everything_saveable)
    @partial(shard_map, mesh=mesh, in_specs=P('x'), out_specs=P('x'))
    def f(x):
      return jnp.sin(jnp.sin(jnp.sin(x.sum()))[None])

    x = jnp.arange(8.)
    _ = jax.grad(lambda x: f(x).sum())(x)  # doesn't crash
    jtu.check_grads(f, (x,), modes=['rev'], order=2, atol=1e-2, rtol=1e-2)

  def test_collectives_not_saved(self):
    # regression test for bug in cl/612416803
    mesh = Mesh(np.array(jax.devices()[:4]), ('x',))

    @jax.remat
    @partial(shard_map, mesh=mesh, in_specs=P('x'), out_specs=P('x'))
    def f(x):
      return jax.lax.all_gather(x, 'x') * jax.lax.all_gather(x, 'x')

    saved_res = saved_residuals(f, jnp.ones(4))
    self.assertLen(saved_res, 1)

  def test_check_rep_false_doesnt_hit_rep_rules(self):
    mesh = Mesh(np.array(jax.devices()[:4]), ('x',))

    prim = core.Primitive('prim')  # no rep rule here!
    prim.multiple_results = True
    prim.def_impl(lambda: [])
    prim.def_abstract_eval(lambda: [])

    @partial(shard_map, mesh=mesh, in_specs=(), out_specs=None, check_vma=True)
    def f():
      prim.bind()

    @partial(shard_map, mesh=mesh, in_specs=(), out_specs=None, check_vma=False)
    def f2():
      prim.bind()

    f2()
    jax.jit(f2)()

    @partial(shard_map, mesh=mesh, in_specs=(), out_specs=None, check_vma=False)
    def f3():
      jax.jit(prim.bind)()

    f3()
    jax.jit(f3)()

  def test_multiple_result_primitive_with_none_sharding(self):
    # https://github.com/jax-ml/jax/issues/27673
    xs = jnp.arange(20).reshape(2, 10)
    mesh = jtu.create_mesh((2,), ("i",))
    y = shard_map(
          lambda x: jnp.split(x.squeeze(), 2),
          mesh=mesh,
          in_specs=(None,),
          out_specs=P("i"),
    )(xs)
    expected = jnp.repeat(xs, 2, axis=0).reshape(2, 2, 10)
    self.assertArraysEqual(y, expected)

  def test_vmap_spmd_axis_name(self):
    mesh = jtu.create_mesh((2, 2), ('x', 'y'))

    @partial(shard_map, mesh=mesh, in_specs=P('x'), out_specs=P('x'))
    def f(x):
      return x

    x = jnp.arange(4 * 4).reshape(4, 4)
    jaxpr = jax.make_jaxpr(jax.vmap(f, spmd_axis_name='y'))(x)
    e, = jaxpr.eqns
    self.assertIn('in_specs', e.params)
    self.assertEqual(e.params['in_specs'], (P('y', 'x'),))
    self.assertIn('out_specs', e.params)
    self.assertEqual(e.params['out_specs'], (P('y', 'x'),))

  def test_vmap_explicit_mesh_axis(self):
    mesh = jtu.create_mesh(
        (1, 2, 2), ('z', 'x', 'y'), axis_types=(AxisType.Explicit,) * 3)

    @shard_map(mesh=mesh, in_specs=P('y'), out_specs=P('y'))
    def f(x):
      return x

    s = NamedSharding(mesh, P(('z', 'x'), 'y'))
    x = jax.device_put(jnp.arange(4 * 4).reshape(4, 4), s)

    f = jax.jit(jax.vmap(f))
    out = f(x)
    self.assertEqual(out.sharding, s)

  @jtu.with_explicit_mesh((2, 2), ('data', 'model'))
  def test_vmap_explicit_mesh_axis_single_axis(self, mesh):
    x = jax.device_put(jnp.arange(4 * 4).reshape(4, 4), P('data', 'model'))

    @shard_map(in_specs=P('model'), out_specs=P('model'))
    def f(x):
      return x

    f = jax.jit(jax.vmap(f))
    out = f(x)
    self.assertEqual(out.sharding, NamedSharding(mesh, P('data', 'model')))

  def test_vmap_explicit_mesh_axis_error(self):
    mesh = jtu.create_mesh((2, 2), ('x', 'y'),
                           axis_types=(AxisType.Explicit,) * 2)

    @shard_map(mesh=mesh, in_specs=P('x'), out_specs=P('x'),
               axis_names={'x', 'y'})
    def f(x):
      return x

    x = jnp.arange(4 * 4).reshape(4, 4)
    s = NamedSharding(mesh, P('x', 'y'))
    x = jax.device_put(x, s)

    f = jax.jit(jax.vmap(f))
    with self.assertRaisesRegex(
        ValueError, "jax.shard_map requires axis_names.*subset of"):
      f(x)

    f = jax.jit(jax.vmap(f, spmd_axis_name='y'))
    with self.assertRaisesRegex(
        ValueError,
        'Only one of spmd_axis_name or arrays sharded on `Explicit` mesh axis'
        ' type is allowed'):
      f(x)

  def test_vmap_of_grad_spmd_axis_name(self):
    mesh = jtu.create_mesh((2, 2), ('x', 'y'))

    @partial(
        shard_map, mesh=mesh, in_specs=P('y'), out_specs=P(), check_vma=False
    )
    def f(x):
      return jnp.sin(jnp.sum(x))

    x = jnp.arange(4 * 4, dtype=jnp.float32).reshape(4, 4)
    put_x = jax.device_put(
        x,
        jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec('x', 'y')),
    )
    vmap_spmd_axisname_result = jax.vmap(jax.grad(f), spmd_axis_name='x')(put_x)
    vmap_no_spmd_axisname_result = jax.vmap(jax.grad(f))(put_x)
    self.assertArraysEqual(
        vmap_spmd_axisname_result, vmap_no_spmd_axisname_result
    )

  def test_vmap_spmd_axis_name_pair(self):
    mesh = jtu.create_mesh((2, 2), ('x', 'y'))

    @partial(shard_map, mesh=mesh, in_specs=P(), out_specs=P())
    def f(x):
      return x

    x = jnp.arange(4 * 4).reshape(4, 4)
    jaxpr = jax.make_jaxpr(jax.vmap(f, spmd_axis_name=('x', 'y')))(x)
    e, = jaxpr.eqns
    self.assertIn('in_specs', e.params)
    self.assertEqual(e.params['in_specs'][0], P(('x', 'y')))
    self.assertIn('out_specs', e.params)
    self.assertEqual(e.params['out_specs'][0], P(('x', 'y')))

  @jtu.with_explicit_mesh((2, 2), ('data', 'track'))
  def test_nested_shard_map_no_remaining_axes_error(self, mesh):
    x = jax.device_put(np.ones((2, 4, 3)), P("track", "data"))

    def inner(x):
      return jax.shard_map(lambda y: y * 2, in_specs=P(), out_specs=P())(x)

    def body(x):
      f = jax.shard_map(inner, in_specs=P("data"), out_specs=P("data"),
                        axis_names={"data"})
      return f(x)

    with self.assertRaisesRegex(
        ValueError,
        "shard_map requires at least one mesh axis name to go manual over"):
      jax.jit(jax.vmap(body))(x)

  @jtu.with_explicit_mesh((2, 2, 2), ('track', 'x', 'y'))
  def test_nested_partial_manual_shard_map_under_vmap_explicit(self, mesh):
    x = jax.device_put(jnp.arange(32, dtype=np.float32).reshape(2, 4, 4),
                       P('track', 'x', 'y'))

    @jax.jit
    @jax.vmap
    def f(x):
      @shard_map(out_specs=P('x', None), axis_names={'x'})
      def outer(x):
        @shard_map(out_specs=P(None, 'y'))
        def inner(x):
          return x * 2.0 + 1.0
        return inner(x)
      return outer(x)

    compiled_text = f.lower(x).compile().as_text()
    self.assertNotIn('all-gather', compiled_text)
    out = f(x)
    self.assertEqual(out.sharding, NamedSharding(mesh, P('track', 'x', 'y')))
    self.assertArraysEqual(out, x * 2.0 + 1.0)

  def test_nested_vmap_with_capture_spmd_axis_name(self):
    self.skipTest('https://github.com/jax-ml/jax/issues/23476')
    mesh = jtu.create_mesh((2, 2), ('x', 'y'))

    def to_map_with_capture(x, y):

      # We capture x from `to_map_with_capture`'s parameters.
      def with_capture(y_slice):
        # Inside of all the maps, we have 'mapped everything away'--we are just
        # adding two scalars, but one by fully mapping across each of the two
        # dimensions, the other by mapping across one and capturing the
        # resulting scalar.
        self.assertEqual(x.shape, ())
        self.assertEqual(y_slice.shape, ())
        return x + y_slice

      # This vmap i will refer to as 'inner vmap'.
      vmap_with_capture = jax.vmap(with_capture)
      shmap_vmap_capture = shard_map(
          vmap_with_capture, mesh=mesh, in_specs=P('y'), out_specs=P('y')
      )
      return shmap_vmap_capture(y)

    # And this one is the outer vmap.
    mapped = jax.vmap(to_map_with_capture, spmd_axis_name='x')
    x = jnp.arange(2).reshape(2)
    y = jnp.arange(2 * 2).reshape(2, 2)
    # Inner vmap inside of shard-map will be over an axis of size 1. Outer vmap
    # is over an axis of size 2. This is a problem at the moment.
    jax.make_jaxpr(mapped)(x, y)

  def test_shard_map_abstract_mesh(self):
    mesh = jtu.create_mesh((2, 2), ('x', 'y'))
    np_inp = np.arange(16).reshape(8, 2)
    arr = jax.device_put(np_inp, NamedSharding(mesh, P('x', 'y')))

    def f(x):
      return shard_map(lambda x: x, mesh=mesh.abstract_mesh, in_specs=P('x'),
                       out_specs=P('x'))(x)

    out1 = jax.jit(f)(arr)
    self.assertArraysEqual(out1, np_inp)
    self.assertEqual(out1.sharding, NamedSharding(mesh, P('x')))

    out_eager = f(arr)
    self.assertArraysEqual(out_eager, np_inp)
    self.assertEqual(out_eager.sharding, NamedSharding(mesh, P('x')))

    out1, out2 = shard_map(lambda x, y: (x, y), mesh=mesh.abstract_mesh,
                           in_specs=P('x'), out_specs=P('x'))(np_inp, arr)
    self.assertArraysEqual(out1, np_inp)
    self.assertEqual(out1.sharding, NamedSharding(mesh, P('x')))
    self.assertArraysEqual(out2, np_inp)
    self.assertEqual(out2.sharding, NamedSharding(mesh, P('x')))

  def test_different_devices_shmap_abstract_mesh_cache_hit(self):
    if jax.device_count() < 4:
      self.skipTest('Requires >=4 devices')

    mesh1 = jax.sharding.Mesh(jax.devices()[:2], 'i')
    mesh2 = jax.sharding.Mesh(jax.devices()[2:4], 'i')
    abstract_mesh = mesh1.abstract_mesh

    @jax.jit
    def f(x):
      x = shard_map(lambda x: x, mesh=abstract_mesh, in_specs=P('i'),
                    out_specs=P('i'))(x)
      return jax.lax.sin(x)

    with (
        jtu.count_jit_tracing_cache_miss() as tracing_count,
        jtu.count_jit_and_pmap_lowerings() as lowering_count,
        jtu.count_jit_compilation_cache_miss() as compilation_count,
    ):
      a = jax.device_put(np.arange(8.), NamedSharding(mesh1, P()))
      out_a = f(a)  # tracing and lowering cached

      # same num_devices but different devices.
      b = jax.device_put(out_a, NamedSharding(mesh2, P()))
      f(b)  # tracing and lowering cache *hit*

    self.assertEqual(tracing_count(), 2)  # 1 for jit, 1 for shmap
    self.assertEqual(lowering_count(), 1)
    self.assertEqual(compilation_count(), 2)  # 2 misses since devices differ.

  def test_shmap_abstract_mesh_errors(self):
    mesh = jtu.create_mesh((2,), ('x',))
    np_inp = np.arange(8)
    abstract_mesh = mesh.abstract_mesh

    with self.assertRaisesRegex(
        ValueError,
        "Please pass `jax.Array`s with a `NamedSharding` as input to"
        " `shard_map` when passing `AbstractMesh` to the mesh argument"):
      shard_map(lambda x: x, mesh=abstract_mesh, in_specs=P('x'),
                out_specs=P('x'))(jnp.arange(8))

    arr = jax.device_put(np_inp, NamedSharding(mesh, P('x')))
    mesh2 = jtu.create_mesh((2,), 'y')
    abs_mesh2 = mesh2.abstract_mesh
    with self.assertRaisesRegex(
        ValueError,
        'Mesh shape of the input.*does not match the mesh shape passed to'
        ' shard_map'):
      shard_map(lambda x: x, mesh=abs_mesh2, in_specs=P('y'),
                out_specs=P('y'))(arr)

    with self.assertRaisesRegex(
        ValueError,
        'Please pass `jax.Array`s with a `NamedSharding` as input to'
        ' `shard_map` when passing `AbstractMesh` to the mesh argument.'):
      shard_map(lambda x: x, mesh=abstract_mesh, in_specs=P('x'),
                out_specs=P('x'))(np_inp)

    arr_mesh2 = jax.device_put(np_inp, NamedSharding(mesh2, P('y')))
    with self.assertRaisesRegex(
        ValueError,
        'Mesh shape of the input.*does not match the mesh shape passed to'
        ' shard_map'):
      shard_map(lambda x, y: (x, y), mesh=abstract_mesh, in_specs=P('x'),
                out_specs=P('x'))(arr, arr_mesh2)

  @jtu.with_explicit_mesh((4,), 'p')
  def test_use_abstract_mesh_reshape_jit(self, mesh):
    inner = Mesh(mesh.devices.reshape(2, 2), ('x', 'y'),
                 (AxisType.Explicit, AxisType.Explicit))
    x = jax.device_put(np.arange(4, dtype=np.float32), P('p'))
    spec = P(('x', 'y'))

    def body(v):
      return lax.psum(v, 'y')

    @jax.jit
    def f(x):
      with jax.use_abstract_mesh(inner.abstract_mesh):
        x = jax.reshard(x, NamedSharding(inner, spec))
        y = jax.shard_map(body, out_specs=spec)(x)
      return jax.reshard(y, P('p'))

    out = f(x)
    self.assertArraysEqual(out, np.array([1., 1., 5., 5.], dtype=np.float32))
    self.assertEqual(out.sharding, NamedSharding(mesh, P('p')))

  @jtu.with_explicit_mesh((4,), 'p')
  def test_use_abstract_mesh_reshape_grad(self, mesh):
    inner = Mesh(mesh.devices.reshape(2, 2), ('x', 'y'),
                 (AxisType.Explicit, AxisType.Explicit))
    x = jax.device_put(np.arange(4, dtype=np.float32), P('p'))
    spec = P(('x', 'y'))

    def body(v):
      return lax.psum(v, 'y')

    @jax.jit
    def f(x):
      with jax.use_abstract_mesh(inner.abstract_mesh):
        x = jax.reshard(x, NamedSharding(inner, spec))
        y = jax.shard_map(body, mesh=inner.abstract_mesh, out_specs=spec)(x)
      return jnp.sum(jax.reshard(y, P('p')) ** 2)

    g = jax.grad(f)(x)
    self.assertArraysEqual(g, np.array([4., 4., 20., 20.], dtype=np.float32))
    self.assertEqual(g.sharding, NamedSharding(mesh, P('p')))

  @jtu.with_explicit_mesh((4,), 'p')
  def test_use_abstract_mesh_reshape_eager(self, mesh):
    inner = Mesh(mesh.devices.reshape(2, 2), ('x', 'y'),
                 (AxisType.Explicit, AxisType.Explicit))
    x = jax.device_put(np.arange(4, dtype=np.float32), P('p'))
    spec = P(('x', 'y'))

    def body(v):
      return lax.psum(v, 'y')

    with jax.use_abstract_mesh(inner.abstract_mesh):
      x = jax.reshard(x, NamedSharding(inner, spec))
      y = jax.shard_map(body, out_specs=spec)(x)
    out = jax.reshard(y, P('p'))
    self.assertArraysEqual(out, np.array([1., 1., 5., 5.], dtype=np.float32))
    self.assertEqual(out.sharding, NamedSharding(mesh, P('p')))

  @parameterized.parameters([True, False])
  @jtu.run_on_devices('cpu', 'gpu', 'tpu')
  @jtu.thread_unsafe_test()
  def test_debug_print_jit(self, jit):
    mesh = Mesh(jax.devices(), ('i',))

    @partial(shard_map, mesh=mesh, in_specs=P('i'), out_specs=P('i'))
    def f(x):
      idx = jax.lax.axis_index('i')
      jax.debug.print("instance {i} has value x={x}", i=idx, x=x)
      y = jnp.cos(x)
      jax.debug.print("instance {i} has value y={y}", i=idx, y=y)
      return y

    if jit:
      f = jax.jit(f)

    x = jnp.arange(2 * len(jax.devices()))

    with jtu.capture_stdout() as output:
      f(x)
      jax.effects_barrier()
    for i in range(len(jax.devices())):
      self.assertIn(f'instance {i} has value', output())

  @jtu.with_explicit_mesh((2,), ('x'))
  def test_pure_callback_return_multiple_arrays(self, mesh):
    def host_kernel(arr: np.ndarray):
      return arr + 1, arr * 2.0

    @jax.shard_map(in_specs=P('x'), out_specs=(P('x'), P('x')))
    def per_shard(x_shard):
      spec = jax.ShapeDtypeStruct.like(x_shard)
      return jax.pure_callback(host_kernel, (spec, spec), x_shard)

    x = jax.device_put(np.arange(32, dtype=np.float32).reshape(16, 2), P('x'))
    per_shard(x)  # doesn't crash

  def test_psum_transpose_non_zero_cts(self):
    mesh = jtu.create_mesh((8,), 'x')
    @shard_map(mesh=mesh, in_specs=P('x'), out_specs=(P('x'), P()))
    def f1(x_block):
      return x_block, jax.lax.psum(x_block, axis_name='x')

    x1 = jnp.arange(16.)
    f1(x1)  # doesn't crash

    def f2(x_block):
      y, _ = f1(x_block)
      return y.sum()

    jax.jit(jax.grad(f2))(x1)  # doesn't crash
    jax.grad(f2)(x1)  # doesn't crash

  @jtu.with_explicit_mesh((2,), 'x')
  def test_shmap_bwd_rep_to_unreduced_check_vma_true(self, mesh):
    arr = jax.device_put(np.arange(8.), P(reduced={'x'}))
    rep_arr = jax.device_put(np.arange(8.), P())

    @jax.jit
    @jax.shard_map(out_specs=P(reduced={'x'}))
    def f(x):
      return x * x

    out = f(arr)
    self.assertEqual(out.sharding, NamedSharding(mesh, P(None, reduced={'x'})))

    out_g = jax.jit(jax.grad(lambda x: f(x).sum()))(arr)
    self.assertEqual(out_g.sharding, NamedSharding(mesh, P(None, unreduced={'x'})))

    @jax.jit
    @jax.shard_map(out_specs=P())
    def g(x):
      return x * x

    expected_out_g = jax.jit(jax.grad(lambda x: g(x).sum()))(rep_arr)
    self.assertArraysEqual(jax.reshard(out_g, P()), expected_out_g)

  @jtu.run_on_devices('cpu', 'gpu', 'tpu')
  @jtu.thread_unsafe_test()
  def test_debug_print_jit_partial_auto(self):
    mesh = jtu.create_mesh((2,2), ('x', 'y'))

    @partial(shard_map, mesh=mesh, in_specs=P('x'), out_specs=P('x'),
             axis_names=frozenset({'x'}))
    def f(x):
      idx = jax.lax.axis_index('x')
      jax.debug.print("instance {i} has value x={x}", i=idx, x=x)
      y = jnp.cos(x)
      return y

    f = jax.jit(f)
    x = jnp.arange(2 * len(jax.devices()))
    f(x)  # don't crash!

  def test_debug_print_eager(self):
    mesh = Mesh(jax.devices(), ('i',))

    @partial(shard_map, mesh=mesh, in_specs=P('i'), out_specs=P('i'))
    def f(x):
      jax.debug.print("x={x}", x=x)
      y = jnp.cos(x)
      jax.debug.print("y={y}", y=y)
      return y

    x = jnp.arange(2 * len(jax.devices()))

    with jtu.capture_stdout() as output:
      f(x)
      jax.effects_barrier()
    for i in range(len(jax.devices())):
      self.assertIn(f'x=[{2*i} {2*i+1}]', output())

  def test_partial_auto_axis_index_eager(self):
    mesh = jtu.create_mesh((2, 2, 1), ('i', 'j', 'k'))

    def f():
      return jax.lax.axis_index('i').reshape((1,))

    def g():
      return jax.shard_map(f, mesh=mesh, in_specs=(), out_specs=P('i'),
                           axis_names={'i'}, check_vma=False)()

    out = g()
    expected_out = jax.jit(g)()
    self.assertArraysEqual(out, expected_out)

  def test_partial_auto_no_check_vma_eager(self):
    mesh = jtu.create_mesh((2, 2), ('i', 'j'))
    x = jnp.arange(8.)

    f = jax.shard_map(lambda y: y * 2, mesh=mesh, in_specs=P('i'),
                      out_specs=P('i'), axis_names={'i'}, check_vma=False)

    self.assertArraysEqual(f(x), 2 * x)
    self.assertArraysEqual(f(x), jax.jit(f)(x))

  def test_partial_eval_custom_axis_env(self):
    mesh = Mesh(jax.devices(), ('i',))

    @partial(shard_map, mesh=mesh, in_specs=P('i'), out_specs=P('i'))
    def f(_):
      _, idx = jax.lax.scan(lambda _, __: (None, jax.lax.axis_index('i')),
                            None, None, length=1)
      return idx

    xs = jnp.arange(16.)
    jax.eval_shape(jax.grad(lambda x: jax.remat(f)(x).sum().astype('float32')),
                   xs)

  @jax.legacy_prng_key('allow')
  def test_prngkeyarray_eager(self):
    # https://github.com/jax-ml/jax/issues/15398
    mesh = jtu.create_mesh((4,), ('x',))
    sharding = jax.sharding.NamedSharding(mesh, P('x'))

    rng = jax.random.PRNGKey(0)
    sharded_rng = jax.random.split(rng, num=4)
    sharded_rng = jax.device_put(sharded_rng, sharding)

    def f(key):
      return jax.random.randint(key[0], shape=(1, 16), minval=0, maxval=16,
                                dtype=jnp.int32)

    pspec = P('x') if config.enable_custom_prng.value else P('x', None)
    g = shard_map(f, mesh=mesh, in_specs=(pspec,), out_specs=pspec)
    _ = g(sharded_rng)  # don't crash!

  @parameterized.parameters(['threefry2x32', 'rbg', 'unsafe_rbg'])
  def test_sharded_random_bits(self, prng_impl):
    mesh = jtu.create_mesh((4,), ('x',))
    sharding = jax.sharding.NamedSharding(mesh, P('x'))

    rng = jax.random.key(0, impl=prng_impl)
    sharded_rng = jax.random.split(rng, num=4)
    sharded_rng = jax.device_put(sharded_rng, sharding)

    def f(key):
      return jax.random.bits(key[0], shape=(4,), dtype=jnp.uint8)

    g = shard_map(f, mesh=mesh, in_specs=P('x'), out_specs=P('x'))
    g(sharded_rng)  # don't crash!

  def test_vma_out_specs_error_check(self):
    mesh = jtu.create_mesh((2, 2, 2), ('x', 'y', 'z'))
    @shard_map(mesh=mesh, in_specs=P('x', 'y', 'z'), out_specs=P('x'))
    def f(x):
      return x * 2

    with self.assertRaisesRegex(
        ValueError,
        r".*out_specs is P\('x',\) which implies that the.*"
        r' output value is only varying across mesh axes \{x\} and not \{y,z\},'
        r' but it was inferred to be possibly varying over \{x,y,z\}.*'):
      f(np.arange(16).reshape(4, 2, 2))

  def test_functools_partial_rank_error(self):
    mesh = jtu.create_mesh((4,), ('x',))

    @partial
    def f(x):
      return x

    g = shard_map(f, mesh=mesh, in_specs=(P('x', None),), out_specs=P('x',))
    x = jnp.arange(4)
    with self.assertRaises(ValueError):
      g(x)

  def test_in_specs_none_error(self):
    mesh = jtu.create_mesh((4,), ('x',))

    def f(x): return x

    shard_map(f, mesh=mesh, in_specs=None, out_specs=P())(3.)  # doesn't crash
    shard_map(f, mesh=mesh, in_specs=(None,), out_specs=P())(3.)  # doesn't crash
    shard_map(f, mesh=mesh, in_specs=P(), out_specs=P())(3.)  # doesn't crash

  def test_scan_rep_rule(self):
    mesh = jtu.create_mesh((2, 2,), ('x', 'y'))

    def f(x, y, z):
      x, y, z = x.sum(), y.sum(), z.sum()
      def body(c, _):
        c, *cs = c
        return (*cs, c), None
      x = lax.pcast(x, ('x', 'y'), to='varying')
      y = lax.pcast(y, 'y', to='varying')
      out, _  = jax.lax.scan(body, (x, y, z), None, length=3)
      return [jnp.expand_dims(a, 0) for a in out]

    x = jnp.arange(4)
    # doesn't crash, because out_spec assumes no replication (and there is none)
    shard_map(f, mesh=mesh, in_specs=(P(None), P('x'), P(('x', 'y'))),
              out_specs=P(('x', 'y')))(x, x, x)

    # does crash, because output incorrectly promises replication
    with self.assertRaisesRegex(ValueError, "require replication"):
      shard_map(f, mesh=mesh, in_specs=(P(None), P('x'), P(('x', 'y'))),
                out_specs=P('x'))(x, x, x)
    with self.assertRaisesRegex(ValueError, "require replication"):
      shard_map(f, mesh=mesh, in_specs=(P(None), P('x'), P(('x', 'y'))),
                out_specs=P('y'))(x, x, x)
    with self.assertRaisesRegex(ValueError, "require replication"):
      shard_map(f, mesh=mesh, in_specs=(P(None), P('x'), P(('x', 'y'))),
                out_specs=P(None))(x, x, x)

    def g(x, y, z):
      x, y, z = x.sum(), y.sum(), z.sum()
      def body(c, _):
        return c, None
      out, _  = jax.lax.scan(body, (x, y, z), None, length=1)
      return [jnp.expand_dims(a, 0) for a in out]

    # doesn't crash, because everything matches
    shard_map(g, mesh=mesh, in_specs=(P(None), P('x'), P(('x', 'y'))),
              out_specs=[P(None), P('x'), P(('x', 'y'))])(x, x, x)

    # does crash, because the second guy is wrong
    with self.assertRaisesRegex(ValueError, "require replication"):
      shard_map(g, mesh=mesh, in_specs=(P(None), P('x'), P(('x', 'y'))),
                out_specs=[P(None), P(None), P(('x', 'y'))])(x, x, x)

  def test_while_rep_rule(self):
    mesh = jtu.create_mesh((2, 2,), ('x', 'y'))

    def f(x, y, z):
      x, y, z = x.sum(), y.sum(), z.sum()
      def cond(c):
        i, *_ = c
        return i < 5
      def body(c):
        i, c, *cs = c
        return (i + 1, *cs, c)
      x = lax.pcast(x, ('x', 'y'), to='varying')
      y = lax.pcast(y, 'y', to='varying')
      _, *out = jax.lax.while_loop(cond, body, (0, x, y, z))
      return [jnp.expand_dims(a, 0) for a in out]

    x = jnp.arange(4)

    # doesn't crash, because out_spec assumes no replication (and there is none)
    shard_map(f, mesh=mesh, in_specs=(P(None), P('x'), P(('x', 'y'))),
              out_specs=P(('x', 'y')))(x, x, x)

    # does crash, because output incorrectly promises replication
    with self.assertRaisesRegex(ValueError, "require replication"):
      shard_map(f, mesh=mesh, in_specs=(P(None), P('x'), P(('x', 'y'))),
                out_specs=P('x'))(x, x, x)
    with self.assertRaisesRegex(ValueError, "require replication"):
      shard_map(f, mesh=mesh, in_specs=(P(None), P('x'), P(('x', 'y'))),
                out_specs=P('y'))(x, x, x)
    with self.assertRaisesRegex(ValueError, "require replication"):
      shard_map(f, mesh=mesh, in_specs=(P(None), P('x'), P(('x', 'y'))),
                out_specs=P(None))(x, x, x)

    def g(x, y, z):
      x, y, z = x.sum(), y.sum(), z.sum()
      def cond(c):
        i, *_ = c
        return i < 1
      def body(c):
        i, *cs = c
        return (i + 1, *cs)
      _, *out = jax.lax.while_loop(cond, body, (0, x, y, z))
      return [jnp.expand_dims(a, 0) for a in out]

    # doesn't crash, because everything matches
    shard_map(g, mesh=mesh, in_specs=(P(None), P('x'), P(('x', 'y'))),
              out_specs=[P(None), P('x'), P(('x', 'y'))])(x, x, x)

    # does crash, because the second guy is wrong
    with self.assertRaisesRegex(ValueError, "require replication"):
      shard_map(g, mesh=mesh, in_specs=(P(None), P('x'), P(('x', 'y'))),
                out_specs=[P(None), P(None), P(('x', 'y'))])(x, x, x)

  def test_cond_rep_rule(self):
    mesh = jtu.create_mesh((2, 2,), ('x', 'y'))
    x = jnp.arange(4)

    def f(x, y):
      def true_fn(x, y):
        return x
      def false_fun(x, y):
        return x + 1
      return jax.lax.cond(True, true_fn, false_fun, x, y)

    shard_map(f, mesh=mesh, in_specs=(P('x'), P('y')), out_specs=P('x'))(x, x)

    with self.assertRaisesRegex(ValueError, "require replication"):
      shard_map(f, mesh=mesh, in_specs=(P('x'), P('y')), out_specs=P(None))(x, x)

    def f(x, y):
      def true_fn(x, y):
        return lax.pcast(x, 'y', to='varying')
      def false_fun(x, y):
        return lax.pcast(y, 'x', to='varying')
      return jax.lax.cond(True, true_fn, false_fun, x, y)

    shard_map(f, mesh=mesh, in_specs=(P('x'), P('y')), out_specs=P(('x', 'y')))(x, x)

    with self.assertRaisesRegex(ValueError, "require replication"):
      shard_map(f, mesh=mesh, in_specs=(P('x'), P('y')), out_specs=P('x'))(x, x)

    def f(x, y):
      def true_fn(x, y):
        return x
      def false_fun(x, y):
        return x + 1
      return jax.lax.cond(jnp.any(x > 0), true_fn, false_fun, x, y)

    shard_map(f, mesh=mesh, in_specs=(P('x'), P('y')), out_specs=P('x'))(x, x)

    with self.assertRaisesRegex(ValueError, "require replication"):
      shard_map(f, mesh=mesh, in_specs=(P('x'), P('y')), out_specs=P(None))(x, x)

    def f(x, y):
      def true_fn(x, y):
        return x
      def false_fun(x, y):
        return x + 1
      return jax.lax.cond(jnp.any(y > 0), true_fn, false_fun, x, y)

    shard_map(f, mesh=mesh, in_specs=(P('x'), P('y')), out_specs=P(('x', 'y')))(x, x)
    shard_map(f, mesh=mesh, in_specs=(P('x'), P('y')), out_specs=P('x'))(x, x)

    # https://github.com/jax-ml/jax/issues/24418
    def f(a):
      c = jax.lax.cond(jnp.any(a), lambda: 1, lambda: 0)
      return jnp.reshape(c, a.shape)

    mesh = jtu.create_mesh((2,), ('x',))
    a = jnp.array([True, False])
    shard_map(f, mesh=mesh, in_specs=P('x'), out_specs=P('x'))(a)

  def test_switch_rep_rule(self):
    mesh = jtu.create_mesh((2, 2,), ('x', 'y'))
    x = jnp.arange(4)

    def f(n, x, y):
      return jax.lax.switch(
          n, [lambda x, _: x, lambda x, _: x + 1, lambda x, _: x + 2], x, y)

    shard_map(f, mesh=mesh, in_specs=(P(), P('x'), P('y')), out_specs=P('x'))(1, x, x)

  def test_eager_custom_jvp_basic(self):
    @jax.custom_jvp
    def foo(x):
      return 2. * x

    @foo.defjvp
    def foo_jvp(primals, tangents):
      (x,), (x_dot,) = primals, tangents
      return foo(x), 3. * x_dot

    mesh = jtu.create_mesh((4,), ('x',))
    g = shard_map(foo, mesh=mesh, in_specs=(P('x'),), out_specs=P('x'))
    y, x_bar = jax.value_and_grad(lambda x: g(x).sum())(jnp.arange(4.))
    self.assertAllClose(y, (2. * jnp.arange(4.)).sum())
    self.assertAllClose(x_bar, 3. * jnp.ones(4), check_dtypes=False)

  def test_eager_custom_vjp_basic(self):
    @jax.custom_vjp
    def foo(x):
      return 2. * x

    def foo_fwd(x):
      return foo(x), None

    def foo_bwd(_, y_bar):
      return 3. * y_bar,

    foo.defvjp(foo_fwd, foo_bwd)

    mesh = jtu.create_mesh((4,), ('x',))
    g = shard_map(foo, mesh=mesh, in_specs=(P('x'),), out_specs=P('x'))
    y, x_bar = jax.value_and_grad(lambda x: g(x).sum())(jnp.arange(4.))
    self.assertAllClose(y, (2. * jnp.arange(4.)).sum())
    self.assertAllClose(x_bar, 3. * jnp.ones(4), check_dtypes=False)

  @parameterized.parameters([True, False])
  def test_axis_index_basic(self, jit):
    def foo():
      return jax.lax.axis_index('x')[None]

    if jit:
      foo = jax.jit(foo)

    mesh = jtu.create_mesh((4,), ('x',))
    ans = shard_map(foo, mesh=mesh, in_specs=(), out_specs=P('x'))()
    expected = jnp.arange(4.)
    self.assertAllClose(ans, expected, check_dtypes=False)

  @parameterized.parameters([True, False])
  def test_axis_index_twoaxes(self, jit):
    def foo():
      out1 = jax.lax.axis_index('i')[None, None]
      out2 = jax.lax.axis_index('j')[None, None]
      out3 = jax.lax.axis_index(('i', 'j'))[None, None]
      return out1, out2, out3

    if jit:
      foo = jax.jit(foo)

    mesh = jtu.create_mesh((4, 2), ('i', 'j'))
    ans1, ans2, ans3 = shard_map(foo, mesh=mesh, in_specs=(),
                                 out_specs=P('i', 'j'))()
    expected1 = jnp.arange(4.)[:, None] + jnp.zeros((4, 2))
    expected2 = jnp.arange(2.)[None, :] + jnp.zeros((4, 2))
    expected3 = jnp.arange(8.).reshape(4, 2)
    self.assertAllClose(ans1, expected1, check_dtypes=False)
    self.assertAllClose(ans2, expected2, check_dtypes=False)
    self.assertAllClose(ans3, expected3, check_dtypes=False)

  def test_axis_index_eager(self):
    mesh = jtu.create_mesh((4,), ('x',))

    @partial(shard_map, mesh=mesh, in_specs=(), out_specs=P())
    def foo():
      val = jax.lax.psum(jax.lax.axis_index('x'), 'x')
      return 1. if val > 0 else -1.

    out = foo()  # doesn't crash
    self.assertEqual(out, 1.)

  def test_jaxpr_shardings_with_no_outputs(self):
    # https://github.com/jax-ml/jax/issues/15385
    mesh = jtu.create_mesh((4,), ('i',))

    @jax.jit
    @partial(shard_map, mesh=mesh, in_specs=(), out_specs=P('i'))
    def f():
      return jax.lax.iota(jnp.dtype('int32'), 4)
    f()  # don't crash

    @partial(shard_map, mesh=mesh, in_specs=(P('i'),), out_specs=P('i'))
    def g(a_block):
      i = jnp.arange(a_block.shape[0])
      return i + a_block

    g(np.arange(32))  # don't crash

  def test_device_put(self):
    mesh = jtu.create_mesh((4,), ('i',))

    @partial(shard_map, mesh=mesh, in_specs=P('i'), out_specs=P('i'))
    def f(x):
      return x + jax.device_put(1)

    x = jnp.arange(32.)
    f(x)  # doesn't crash
    jax.jit(f)(x)  # doesn't crash

    @partial(shard_map, mesh=mesh, in_specs=P('i'), out_specs=P('i'))
    def g(x):
      return x + jax.device_put(1, jax.devices()[0])

    with self.assertRaisesRegex(ValueError, "got device"):
      g(x)

    # jit means device_puts are ignored, even those within shmap bodies, so no
    # error!
    jax.jit(g)(x)  # doesn't crash

  @jtu.run_on_devices('cpu', 'gpu', 'tpu')
  def test_key_array_with_replicated_last_tile_dim(self):
    # See https://github.com/jax-ml/jax/issues/16137

    mesh = jtu.create_mesh((2, 4), ('i', 'j'))

    def f(rng):
      @partial(shard_map, mesh=mesh, in_specs=P('i'), out_specs=P('i'),
               check_vma=False)
      def g(rng):
        return jnp.array([jax.random.normal(rng[0])])
      return g(jax.random.split(rng, 4))

    jax.jit(f)(jax.random.key(0))  # doesn't crash

  # same method appears in api_test.py:DCETest
  # TODO(mattjj): consider moving this method to be a helper in jtu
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

  def test_returned_out_sharding(self):
    mesh = jtu.create_mesh((1, 2), ('x', 'y'))
    s = NamedSharding(mesh, P('x', 'y'))
    inp = jax.device_put(jnp.zeros((2, 2)), s)
    out = shard_map(lambda x: x, mesh=mesh, in_specs=P('x', 'y'),
                    out_specs=P('x', 'y'))(inp)
    self.assertEqual(out.sharding, s)
    self.assertArraysEqual(out, inp)

  def test_dce(self):
    mesh = jtu.create_mesh((4, 2), ('i', 'j'))

    def f(x, y, z):
      @partial(shard_map, mesh=mesh, in_specs=(P('i', 'j'), P(None, 'i')),
               out_specs=(P(None, None), P(None, 'i'), P('i', 'j')))
      def g(y, z):
        return jnp.sin(x), jnp.cos(z), jnp.tan(y)

      return g(y, z)

    x = jnp.zeros((4, 4))
    y = jnp.zeros((8, 8))
    z = jnp.zeros((16, 16))
    jaxpr = jax.make_jaxpr(f)(x, y, z)
    self.assertLen(jaxpr.eqns, 1)
    self.assertLen(jaxpr.eqns[0].params['jaxpr'].eqns, 3)

    # If we use all outputs, nothing should be deleted.
    self.assert_dce_result(
        jaxpr,  used_outputs=[True, True, True],
        expected_used_inputs=[True, True, True],
        expected_num_eqns=1 + 3,  # one outer eqn, three remain in body
        check_diff=False)

    # If we drop the last output, the second input should be dropped.
    self.assert_dce_result(
        jaxpr,  used_outputs=[True, True, False],
        expected_used_inputs=[True, False, True],
        expected_num_eqns=1 + 2,  # one outer eqn, two remain in body
        check_diff=False)
    # If we drop the second output, the last input should be dropped.
    self.assert_dce_result(
        jaxpr,  used_outputs=[True, False, True],
        expected_used_inputs=[True, True, False],
        expected_num_eqns=1 + 2,  # one outer eqn, two remain in body
        check_diff=False)
    # If we drop the latter two outputs, the latter two inputs should be dropped
    self.assert_dce_result(
        jaxpr,  used_outputs=[True, False, False],
        expected_used_inputs=[True, False, False],
        expected_num_eqns=1 + 1,  # one outer eqn, two remain in body
        check_diff=False)

    # Finally, try dropping the closed-over value.
    self.assert_dce_result(
        jaxpr,  used_outputs=[False, True, False],
        expected_used_inputs=[False, False, True],
        expected_num_eqns=1 + 1,  # one outer eqn, two remain in body
        check_diff=False)

  def test_post_process_partial_eval_with_scalar_res(self):
    mesh = jtu.create_mesh((4, 2), ('i', 'j'))
    g = jax.grad(lambda x: shard_map(lambda: jnp.sin(x), mesh=mesh,
                                     in_specs=P(), out_specs=P())())(2.0)
    self.assertAllClose(g, jnp.cos(2.0), check_dtypes=False)

  def test_sharding_metadata_in_hlo_attrs(self):
    mesh = Mesh(jax.devices(), ('i',))
    x = jnp.arange(len(jax.devices()), dtype='float32')
    y = jnp.array([3.], dtype='float32')

    def foo(x):
      x = jnp.sin(x)
      x = shard_map(lambda x: jnp.cos(x * y), mesh=mesh,
                    in_specs=P('i'), out_specs=P('i'))(x)
      x = shard_map(lambda x: jnp.cos(x * y), mesh=mesh,
                    in_specs=P('i'), out_specs=P('i'))(x)
      return x

    hlo_str = jax.jit(foo).lower(x).as_text("stablehlo", debug_info=True)
    if len(jax.devices()) > 1:
      self.assertEqual(2, hlo_str.count('sdy.manual_computation'))
    else:
      # When devices == 1, the `sdy.manual_computation` is inlined.
      self.assertEqual(0, hlo_str.count('sdy.manual_computation'))

  def test_rewrite_process_call(self):
    def f(x):
      sub = lambda x: [2. * x]
      dbg = api_util.debug_info("test", sub, (x,), {})
      jaxpr, _ = pe.trace_to_jaxpr_nocache(
          sub, ft.flatten_args(core.typeof(x)), dbg)
      jaxpr, consts = pe.separate_consts(jaxpr)
      return core.call_p.bind(*consts, x, call_jaxpr=jaxpr)[0] * x

    mesh = jtu.create_mesh((4,), ('x',))
    g = shard_map(f, mesh=mesh, in_specs=(P('x'),), out_specs=P('x'))
    x = jnp.arange(4.)
    y = jax.jit(g)(x)  # eager requires shmap to have ShardMapTrace.process_call
    self.assertAllClose(y, 2 * x * x, check_dtypes=True)

  def test_rewrite_post_process_call(self):
    # We shouldn't hit post_process_call here because of RewriteTrace's dynamic
    # behavior (i.e. no data dependence).
    mesh = jtu.create_mesh((4,), ('x',))

    @jax.jit
    @partial(shard_map, mesh=mesh, in_specs=(P('x'),), out_specs=P('x'))
    def f(x):
      sub = lambda: [2. * x]
      dbg = api_util.debug_info("test", sub, (), {})
      jaxpr, _ = pe.trace_to_jaxpr_nocache(sub, ft.flatten_args(), dbg)
      jaxpr, consts = pe.separate_consts(jaxpr)
      return core.call_p.bind(*consts, call_jaxpr=jaxpr)[0] * x

    x = jnp.arange(4.)
    y = f(x)
    self.assertAllClose(y, 2 * x * x, check_dtypes=True)

  @parameterized.parameters([True, False])
  def test_rewrite_process_custom_jvp_call(self, jit):
    @jax.custom_jvp
    def foo(x):
      return 2. * x

    @foo.defjvp
    def foo_jvp(primals, tangents):
      (x,), (x_dot,) = primals, tangents
      return foo(x), 2. * x_dot

    mesh = jtu.create_mesh((4,), ('x',))
    g = shard_map(lambda x: foo(x) * x, mesh=mesh,
                  in_specs=(P('x'),), out_specs=P('x'))
    if jit:
      g = jax.jit(g)

    x = jnp.arange(4.)
    y = g(x)
    self.assertAllClose(y, 2 * x * x, check_dtypes=True)

    y2, y_dot = jax.jvp(g, (x,), (3 * x,))
    self.assertAllClose(y2, 2 * x * x, check_dtypes=True)
    self.assertAllClose(y_dot, 2 * 2 * 3 * x * x, check_dtypes=True)

  @parameterized.parameters([True, False])
  def test_rewrite_process_custom_vjp_call(self, jit):
    @jax.custom_vjp
    def foo(x):
      return 2. * x

    def foo_fwd(x):
      return foo(x), None

    def foo_bwd(_, y_bar):
      return 2. * y_bar,

    foo.defvjp(foo_fwd, foo_bwd)

    mesh = jtu.create_mesh((4,), ('x',))
    g = shard_map(lambda x: foo(x) * x, mesh=mesh,
                  in_specs=(P('x'),), out_specs=P('x'))
    if jit:
      g = jax.jit(g)

    x = jnp.arange(4.)
    y = g(x)
    self.assertAllClose(y, 2 * x * x, check_dtypes=True)

    y_, x_bar = jax.value_and_grad(lambda x: g(x).sum())(x)
    self.assertAllClose(y_, (2 * x * x).sum(), check_dtypes=True)
    self.assertAllClose(x_bar, 2 * 2 * x, check_dtypes=True)

  @parameterized.parameters([True, False])
  def test_rewrite_process_custom_vjp_call_match_more_replicated(self, jit):
    @jax.custom_vjp
    def foo(x):
      return 2. * x

    def foo_fwd(x):
      return foo(x), None

    def foo_bwd(_, y_bar):
      return jnp.ones_like(y_bar),  # diff! more replicated than primal/tangent

    foo.defvjp(foo_fwd, foo_bwd)

    mesh = jtu.create_mesh((4,), ('x',))
    g = shard_map(lambda x: foo(x) * x, mesh=mesh,
                  in_specs=(P('x'),), out_specs=P('x'))
    if jit:
      g = jax.jit(g)

    x = jnp.arange(4.)
    y = g(x)
    self.assertAllClose(y, 2 * x * x, check_dtypes=True)

    y_, x_bar = jax.value_and_grad(lambda x: g(x).sum())(x)
    self.assertAllClose(y_, (2 * x * x).sum(), check_dtypes=True)
    self.assertAllClose(x_bar, jnp.ones_like(x) + 2 * x, check_dtypes=True)

  def test_same_pspec_eager_shard_map(self):
    # This behavior is not guaranteed by JAX and this test can be changed if
    # the behavior changes.
    mesh = jtu.create_mesh((1, 4, 1), ('data', 'seq', 'model'))

    def f(x):
      return x * x + 2

    x = jnp.ones([2, 16, 4])
    x_spec = jax.sharding.PartitionSpec("data", "seq", "model")
    x = jax.device_put(x, jax.sharding.NamedSharding(mesh, x_spec))
    shard_f = shard_map(f, mesh=mesh, in_specs=x_spec, out_specs=x_spec)

    y = shard_f(x)
    self.assertEqual(x_spec, y.sharding.spec)

  @parameterized.parameters([True, False])
  def test_rewrite_custom_vjp_call_jaxpr(self, jit):
    @jax.custom_vjp
    def foo(x):
      return 2. * x

    def foo_fwd(x):
      return foo(x), None

    def foo_bwd(_, y_bar):
      return 2. * y_bar,

    foo.defvjp(foo_fwd, foo_bwd)

    def foo_scan(x):
      y, _ = jax.lax.scan(lambda x, _: (foo(x), None), x, None, length=1)
      return y

    mesh = jtu.create_mesh((4,), ('x',))
    g = shard_map(lambda x: foo_scan(x) * x, mesh=mesh,
                  in_specs=(P('x'),), out_specs=P('x'))
    if jit:
      g = jax.jit(g)

    x = jnp.arange(4.)
    y = g(x)
    self.assertAllClose(y, 2 * x * x, check_dtypes=True)

    y_, x_bar = jax.value_and_grad(lambda x: g(x).sum())(x)
    self.assertAllClose(y_, (2 * x * x).sum(), check_dtypes=True)
    self.assertAllClose(x_bar, 2 * 2 * x, check_dtypes=True)

  def test_transpose_identity(self):
    mesh = jtu.create_mesh((4,), ('x',))

    @partial(shard_map, mesh=mesh, in_specs=P(), out_specs=P())
    def f(x):
      return x

    jaxpr = jax.make_jaxpr(jax.vjp(f, 1.)[1])(1.)
    e, = jaxpr.eqns
    self.assertEmpty(e.params['jaxpr'].eqns)

    jaxpr = jax.make_jaxpr(jax.vjp(jax.vjp(f, 1.)[1], 1.)[1])((1.,))
    e, = jaxpr.eqns
    self.assertEmpty(e.params['jaxpr'].eqns)

    @partial(shard_map, mesh=mesh, in_specs=P(), out_specs=P())
    def g(x):
      return jax.jit(lambda x: 1. * x)(x)

    jaxpr = jax.make_jaxpr(jax.vjp(g, 1.)[1])(1.)
    e, = jaxpr.eqns
    e1, = e.params['jaxpr'].eqns
    self.assertLen(e1.params['jaxpr'].eqns, 1)

  def test_fanout_specs_transpose_to_psum(self):
    mesh = jtu.create_mesh((4,), ('x',))

    @partial(shard_map, mesh=mesh, in_specs=P(), out_specs=P('x'))
    def f(x):
      return x

    jaxpr = jax.make_jaxpr(jax.vjp(f, jnp.arange(1.))[1])(jnp.arange(4.))
    e, = jaxpr.eqns
    e2, = e.params['jaxpr'].eqns
    self.assertEqual(str(e2.primitive), 'psum_invariant')
    self.assertEqual(e2.params['axes'], ('x',))

  def test_fanin_psum_transposes_to_fanout(self):
    mesh = jtu.create_mesh((4,), ('x',))

    @partial(shard_map, mesh=mesh, in_specs=P('x'), out_specs=P())
    def f(x):
      return jax.lax.psum(x, 'x')

    jaxpr = jax.make_jaxpr(jax.vjp(f, jnp.arange(4.))[1])(jnp.array([1.]))
    e, = jaxpr.eqns
    e1, = e.params['jaxpr'].eqns
    self.assertEqual(str(e1.primitive), 'pvary')

  def test_psum_with_implicit_fanout_self_transposes(self):
    mesh = jtu.create_mesh((4,), ('x',))

    @partial(shard_map, mesh=mesh, in_specs=P('x'), out_specs=P('x'))
    def f(x):
      return jax.lax.psum(x, 'x')

    jaxpr = jax.make_jaxpr(jax.vjp(f, jnp.arange(4.))[1])(jnp.arange(4.))
    e, = jaxpr.eqns
    e1, e2 = e.params['jaxpr'].eqns
    self.assertEqual(str(e1.primitive), 'psum_invariant')
    self.assertEqual(str(e2.primitive), 'pvary')

  def test_transpose_float0(self):
    mesh = jtu.create_mesh((4,), ('x',))

    s = jax.sharding.NamedSharding(mesh, P(None, 'x'))

    # vjp that triggers float0
    @jax.custom_vjp
    def f(x, _):
      return x
    def f_fwd(x, y):
      return x, jnp.zeros(shape=y.shape, dtype=np.int32)
    def f_rev(tmp, g):
      return (g, tmp)
    f.defvjp(f_fwd, f_rev)

    # trivial vjp that consumes float0
    @jax.custom_vjp
    def g(x, y):
      return x, y
    def g_fwd(x, y):
      return jax.vjp(lambda x, y: (x, y), x, y)
    def g_bwd(vjp_fn, result):
      return vjp_fn(result)
    g.defvjp(g_fwd, g_bwd)

    @partial(shard_map, mesh=mesh, in_specs=(P('x'), P()), out_specs=P())
    def f_shmapped(x, y):
      return jax.lax.psum(f(x, y).sum(), axis_name=('x'))

    @partial(shard_map, mesh=mesh, check_vma=False,
                       in_specs=P('x'), out_specs=(P('x'), P()))
    def f_shmapped2(x, y):
      return g(x, y)

    def f_wrapper(x, y):
      x, y = jax.lax.map(lambda xs: f_shmapped2(xs[0], xs[1]), (x, y))
      return jax.lax.map(lambda xs: f_shmapped(xs[0], xs[1]), (x, y)).sum()

    @jax.jit(in_shardings=s,
             out_shardings=jax.sharding.NamedSharding(mesh, P()))
    def example(x, y):
      return jax.grad(f_wrapper, allow_int=True, argnums=(0, 1))(x, y)

    x = np.zeros(shape=(8,16), dtype=np.float32)
    y = np.zeros(shape=(8,16), dtype=np.int32)
    # Doesn't crash.
    dx, dy = example(x, y)
    self.assertEqual(dy.dtype, jax.dtypes.float0)

  def test_pvary(self):
    mesh = jtu.create_mesh((4,), ('x',))

    @partial(shard_map, mesh=mesh, in_specs=P(), out_specs=P('x'))
    def f(x):
      y = jax.lax.pcast(x, 'x', to='varying')
      self.assertEqual(y.aval.mat.varying, {'x'})
      return y

    f(jnp.arange(8.))
    jax.grad(lambda x: f(x).sum())(jnp.arange(8.))

  @jtu.with_explicit_mesh((2,), 'x')
  def test_pcast_axis_name_is_not_set(self, mesh):
    def f(axis_name_type, x):
      with self.assertRaisesRegex(TypeError, 'must be a tuple or a str'):
        if axis_name_type == 'str':
          jax.lax.pcast(x, {'x'}, to='varying')
        elif axis_name_type == 'aval.vma':
          jax.lax.pcast(x, x.aval.mat.varying, to='varying')

    jax.shard_map(partial(f, 'str'), mesh=mesh, in_specs=P(),
                  out_specs=None)(np.arange(8.))
    jax.shard_map(partial(f, 'aval.vma'), mesh=mesh, in_specs=P(),
                  out_specs=None)(np.arange(8.))
    jax.jit(jax.shard_map(partial(f, 'str'), mesh=mesh, in_specs=P(),
                          out_specs=None))(np.arange(8.))
    jax.jit(jax.shard_map(partial(f, 'aval.vma'), mesh=mesh, in_specs=P(),
                          out_specs=None))(np.arange(8.))

  def test_rewrite_binops(self):
    mesh = jtu.create_mesh((4,), ('x',))

    @partial(shard_map, mesh=mesh, in_specs=(P(), P('x')), out_specs=P('x'))
    def f(x, y):
      return x * y

    jaxpr = jax.make_jaxpr(f)(jnp.arange(1.), jnp.arange(4.))
    e, = jaxpr.eqns
    e = e.params['jaxpr'].eqns[0]
    self.assertEqual(e.primitive.name, 'pvary')
    self.assertEqual(e.params['axes'], ('x',))

  def test_rewrite_scan(self):
    mesh = jtu.create_mesh((4,), ('x',))

    @partial(shard_map, mesh=mesh, in_specs=P('x'), out_specs=P('x'))
    def f(x):
      def g(x, _):
        return lax.pcast(jax.lax.psum(x, 'x'), 'x', to='varying'), None
      x, _ = jax.lax.scan(g, x, None, length=2)
      return x

    jaxpr = jax.make_jaxpr(f)(jnp.arange(4.))
    e, = jaxpr.eqns
    e, = e.params['jaxpr'].eqns
    e1, e2 = e.params['jaxpr'].eqns
    self.assertEqual(e1.primitive.name, 'psum_invariant')
    self.assertEqual(e2.primitive.name, 'pvary')

  def test_check_rep_false_grads(self):
    if jtu.is_device_tpu(5, 'e'):
      self.skipTest('TODO(b/307508823): Test currently fails on TPU v5e')

    # This test is redundant with the systematic tests below, but it serves as a
    # direct regression test for a bug.
    mesh = jtu.create_mesh((4,), ('heads',))

    def f(q, k, v):
      def body(q, k, v):
        return q * k[None, :] + v[None, :]

      out = shard_map(body, mesh=mesh, check_vma=False,
                      in_specs=(q_spec, kv_spec, kv_spec,),
                      out_specs=q_spec)(q, k, v)
      return out.sum()

    q_spec = P('heads', None)
    kv_spec = P(None)
    q = jax.device_put(jnp.arange(32.).reshape(4, 8), jax.sharding.NamedSharding(mesh, q_spec))
    k = jax.device_put(jnp.arange(8.), jax.sharding.NamedSharding(mesh, kv_spec))
    v = jax.device_put(jnp.arange(8.), jax.sharding.NamedSharding(mesh, kv_spec))

    if jtu.device_under_test() == 'tpu':
      rtol = 2e-2
    else:
      rtol = 1e-2
    jtu.check_grads(f, (q, k, v), order=1, modes=['rev'], rtol=rtol)

  def test_axis_env_extension_regression(self):
    def foo(x):
      i = jax.lax.axis_index('x')
      return jnp.exp(x) + i.astype(x.dtype)

    @partial(jax.remat, policy=lambda *args, **kwargs: True)
    def bar(x):
      return shard_map(foo, mesh=Mesh(jax.devices(), ['x']), in_specs=(P('x'),),
                       out_specs=P('x'), check_vma=False)(x)

    jax.jit(jax.grad(lambda x: bar(x).sum()))(jnp.arange(8.))  # doesn't crash

  def test_optimization_barrier_varying_manual_axes(self):
    mesh = Mesh(jax.devices(), ['x'])
    def f(a, b):
      a_out, b_out = jax.lax.optimization_barrier((a, b))
      return a_out, b_out

    a = jnp.arange(float(len(jax.devices())))
    b = jnp.arange(1.)
    out_a, out_b = shard_map(
        f, mesh=mesh, in_specs=(P('x'), P(None)), out_specs=(P('x'), P(None))
    )(a, b)
    self.assertAllClose(out_a, a)
    self.assertAllClose(out_b, b)

  @parameterized.parameters(it.product([True, False], repeat=2))
  def test_res_forwarding_optimization(self, jit, remat):
    mesh = jtu.create_mesh((4,), ('i',))

    @shard_map(mesh=mesh, in_specs=P('i'), out_specs=P('i'))
    def f(x):
      return jax.lax.exp(x)
    if jit:
      f = jax.jit(f)
    if remat:
      policy = jax.ad_checkpoint.checkpoint_policies.everything_saveable
      f = jax.remat(f, policy=policy)
    g = lambda x: f(x).sum()

    x = jnp.arange(16.)
    jaxpr_ = jax.make_jaxpr(jax.grad(g))(x)
    jaxpr, _ = pe.dce_jaxpr(jaxpr_, [True] * len(jaxpr_.out_avals))
    e1, *_, e2 = jaxpr.eqns
    self.assertLen(e1.outvars, 1)  # only primal output
    self.assertLen(e2.invars, 2)   # res and cotangent inputs
    self.assertEqual(sum(e1.outvars[0] is v for v in e2.invars), 1)

  def test_res_forwarding_optimization_2(self):
    mesh = jtu.create_mesh((4,), ('i',))

    @shard_map(mesh=mesh, in_specs=P('i'), out_specs=P('i'))
    def f(x):
      return jax.lax.exp(x), jax.lax.exp(x)
    policy = jax.ad_checkpoint.checkpoint_policies.everything_saveable
    g = jax.remat(lambda x: f(x)[1].sum(), policy=policy)

    x = jnp.arange(16.)
    jax.grad(g)(x)

  @parameterized.parameters(it.product([True, False], repeat=2))
  def test_res_forwarding_optimization_complex(self, jit, remat):
    # like the above test, but a different function `f`
    mesh = jtu.create_mesh((4,), ('i',))

    @shard_map(mesh=mesh, in_specs=P('i'), out_specs=P('i'))
    def f(x):
      return jax.lax.exp(x.sum()) + x, jax.lax.exp(x)
    if jit:
      f = jax.jit(f)
    if remat:
      policy = jax.ad_checkpoint.checkpoint_policies.everything_saveable
      f = jax.remat(f, policy=policy)
    g = lambda x: sum(f(x)).sum()

    x = jnp.arange(16.)
    jaxpr_ = jax.make_jaxpr(jax.grad(g))(x)
    jaxpr, _ = pe.dce_jaxpr(jaxpr_, [True] * len(jaxpr_.out_avals))
    e1, *_, e2 = jaxpr.eqns
    self.assertLen(e1.outvars, 2)  # one primal and one res output
    self.assertLen(e2.invars, 4)   # two res and two cotangent inputs
    self.assertEqual(sum(e1.outvars[-1] is v for v in e2.invars), 1)

  @parameterized.parameters([True, False])
  def test_check_rep_failure_inside_rule(self, jit):
    mesh = jtu.create_mesh((4,), ('i',))

    def loss(w, x):
      @shard_map(mesh=mesh, in_specs=P('i'), out_specs=P())
      def f(x):
        return jax.lax.psum(((w * x) ** 2).sum(), 'i')
      return f(x)

    if jit:
      loss = jax.jit(loss)

    jax.grad(loss)(3.0, jnp.arange(8.))  # don't crash

  def test_conv_general_dilated(self):
    mesh = jtu.create_mesh((4,), ('i',))

    dot = partial(lax.conv_general_dilated, window_strides=(),
                   padding='VALID', dimension_numbers=('NC', 'IO', 'NC'))

    @shard_map(mesh=mesh, in_specs=(P(None, 'i'), P('i', None)),
               out_specs=P(None, None))
    def f(x, y):
      return lax.psum(dot(x, y), 'i')

    a = jnp.ones((16, 32))
    b = jnp.ones((32, 8))
    y = f(a, b)  # don't crash
    self.assertAllClose(y, a @ b, check_dtypes=False, atol=1e-2, rtol=1e-2)

  def test_cumsum(self):
    mesh = jtu.create_mesh((4,), ('i',))
    x = jnp.arange(8.)
    shard_map(jnp.cumsum, mesh=mesh, in_specs=P('i'), out_specs=P('i')
              )(x)  # don't crash

  def test_custom_jvp_inside_jit(self):
    mesh = jtu.create_mesh((4,), ('batch',))
    shard_map(jax.jit(jax.nn.relu),
                  mesh=mesh, in_specs=P('batch'),
                  out_specs=P('batch'))(jnp.arange(16.))  # don't crash

  def test_random_normal_rules(self):
    mesh = jtu.create_mesh((4,), ('i',))
    keys = jax.random.split(jax.random.key(0), 4)
    shard_map(lambda k: jax.random.normal(k[0], (1,)),
              mesh=mesh, in_specs=P('i'), out_specs=P('i'))(keys)  # don't crash

  def test_rng_bit_generator_vma(self):
    # https://github.com/jax-ml/jax/issues/43650
    mesh = jtu.create_mesh((4,), ('i',))
    keys = jnp.arange(16, dtype=jnp.uint32).reshape(4, 4)

    def f(key):
      new_key, bits = lax.rng_bit_generator(key, (2,), dtype=jnp.uint32)
      self.assertEqual(jax.typeof(bits).mat.varying,
                       jax.typeof(new_key).mat.varying)
      return bits

    with self.assertRaisesRegex(ValueError, 'out_specs'):
      shard_map(lambda k: f(k[0]), mesh=mesh, in_specs=P('i'),
                out_specs=P())(keys)
    shard_map(f, mesh=mesh, in_specs=P(), out_specs=P())(keys[0])  # don't crash

  def test_erf_rules(self):
    mesh = jtu.create_mesh((4,), ('i',))
    x = jnp.arange(16.)
    shard_map(jax.lax.erf,
              mesh=mesh, in_specs=P('i'), out_specs=P('i'))(x)  # don't crash

  @parameterized.product(unroll=[1, 3], varying_coeffs=[False, True])
  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_polynomial_mixed_vma(self, unroll, varying_coeffs, mesh):
    x = jax.device_put(np.linspace(-0.5, 0.5, 8), P('x'))
    c = jax.device_put(
        np.linspace(0.5, 1.5, 8 if varying_coeffs else 4),
        P('y') if varying_coeffs else P())
    out_spec = P(('x', 'y')) if varying_coeffs else P('x')

    @shard_map(in_specs=(P('x'), P('y') if varying_coeffs else P()),
               out_specs=out_spec)
    def f(x, c):
      return lax.polynomial(x, [c, 1.0, c], unroll=unroll)

    x_ref = np.asarray(x).reshape(2, 4)
    c_ref = np.asarray(c).reshape(-1, 4)
    expected = (c_ref[None, :, :] + x_ref[:, None, :]
                + c_ref[None, :, :] * x_ref[:, None, :] ** 2).ravel()
    for fun in (f, jax.jit(f)):
      self.assertAllClose(fun(x, c), expected)

    dx, dc = jax.jit(jax.grad(lambda x, c: f(x, c).sum(), (0, 1)))(x, c)
    expected_dx = (c_ref.shape[0] + 2 * x_ref * c_ref.sum(axis=0)).ravel()
    expected_dc = np.tile((1 + x_ref ** 2).sum(axis=0), c_ref.shape[0])
    self.assertAllClose(dx, expected_dx)
    self.assertAllClose(dc, expected_dc)
    with config.auto_pcast(False):
      with self.assertRaisesRegex(
          ValueError, 'requires varying manual axes to match'):
        jax.jit(f)(x, c)

  @parameterized.named_parameters(('erf', lax.erf), ('erfc', lax.erfc))
  @jtu.with_explicit_mesh((2,), 'i')
  def test_erf_derivatives_vma(self, op, mesh):
    # Regression test for https://github.com/jax-ml/jax/issues/41853.
    x = jax.device_put(np.linspace(-3.0, 3.0, 8), P('i'))
    grad = jax.grad(lambda x: op(x).sum())
    grad2 = jax.grad(lambda x: grad(x).sum())

    @jax.jit
    @shard_map(in_specs=P('i'), out_specs=(P('i'), P('i')))
    def f(x):
      return grad(x), grad2(x)

    compiled = f.lower(x).compile()
    dx, d2x = compiled(x)
    expected = 2 / np.sqrt(np.pi) * np.exp(-np.asarray(x) ** 2)
    if op is lax.erfc:
      expected = -expected
    self.assertAllClose(dx, expected)
    self.assertAllClose(d2x, -2 * np.asarray(x) * expected)
    hlo = compiled.as_text()
    for collective in ('all-reduce', 'all-gather', 'all-to-all',
                       'collective-permute'):
      self.assertNotIn(collective, hlo)

  @parameterized.product(
      fma_op=[lax.fma, lax.fmuladd], varying_c=[False, True]
  )
  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_fma_and_fmuladd_mixed_vma(self, fma_op, varying_c, mesh):
    if fma_op is lax.fma and not jtu.stablehlo_version_at_least('1.24.0'):
      self.skipTest('fma requires StableHLO >= 1.24.0')
    a = jax.device_put(np.linspace(-0.5, 0.5, 8, dtype=np.float32), P('x'))
    c = jax.device_put(
        np.linspace(0.5, 1.5, 8 if varying_c else 4, dtype=np.float32),
        P('y') if varying_c else P())
    out_spec = P(('x', 'y')) if varying_c else P('x')

    @shard_map(in_specs=(P('x'), P('y') if varying_c else P()),
               out_specs=out_spec)
    def f(a, c):
      return fma_op(fma_op(c, a, np.float32(1.0)), a, c)

    a_ref = np.asarray(a).reshape(2, 4)
    c_ref = np.asarray(c).reshape(-1, 4)
    expected = (c_ref[None, :, :] + a_ref[:, None, :]
                + c_ref[None, :, :] * a_ref[:, None, :] ** 2).ravel()
    for fun in (f, jax.jit(f)):
      self.assertAllClose(fun(a, c), expected)

    da, dc = jax.jit(jax.grad(lambda a, c: f(a, c).sum(), (0, 1)))(a, c)
    expected_da = (c_ref.shape[0] + 2 * a_ref * c_ref.sum(axis=0)).ravel()
    expected_dc = np.tile((1 + a_ref ** 2).sum(axis=0), c_ref.shape[0])
    self.assertAllClose(da, expected_da)
    self.assertAllClose(dc, expected_dc)
    with config.auto_pcast(False):
      with self.assertRaisesRegex(
          ValueError, 'requires varying manual axes to match'):
        jax.jit(f)(a, c)

  @parameterized.named_parameters(('fma', lax.fma), ('fmuladd', lax.fmuladd))
  @jtu.with_explicit_mesh((2,), 'i')
  def test_fma_and_fmuladd_derivatives_vma(self, fma_op, mesh):
    if fma_op is lax.fma and not jtu.stablehlo_version_at_least('1.24.0'):
      self.skipTest('fma requires StableHLO >= 1.24.0')
    x = jax.device_put(np.linspace(-0.5, 0.5, 8, dtype=np.float32), P('i'))
    grad = jax.grad(lambda x: fma_op(x, x, np.float32(1.5)).sum())
    grad2 = jax.grad(lambda x: grad(x).sum())

    @jax.jit
    @shard_map(in_specs=P('i'), out_specs=(P('i'), P('i')))
    def g(x):
      return grad(x), grad2(x)

    compiled = g.lower(x).compile()
    dx, d2x = compiled(x)
    self.assertAllClose(dx, 2 * np.asarray(x))
    self.assertAllClose(d2x, np.full_like(x, 2.0))
    hlo = compiled.as_text()
    for collective in ('all-reduce', 'all-gather', 'all-to-all',
                       'collective-permute'):
      self.assertNotIn(collective, hlo)

  def test_error_for_variable_num_args(self):
    mesh = jtu.create_mesh((2, 2), ('x', 'y'))

    def f(*args):
      return args[0] @ args[1]

    shard_f = shard_map(
      f, mesh=mesh, in_specs=(P('x', 'y', None), P('x', 'y', None)), out_specs=P('x', 'y'))

    with self.assertRaisesRegex(ValueError, "shard_map applied to the function 'f'"):
      shard_f(jnp.ones((8, 8)), jnp.ones((8, 8)))

  def test_custom_vjp_replication_error_message_hint(self):
    mesh = jtu.create_mesh((4,), 'i')

    @jax.custom_vjp
    def f(x):
      return jax.lax.psum(x, 'i')
    def f_fwd(x):
      return f(x), None
    def f_bwd(_, g):
      return jax.lax.psum(g, 'i'),
    f.defvjp(f_fwd, f_bwd)

    @partial(shard_map, mesh=mesh, in_specs=P('i'), out_specs=P())
    def g(x):
      return f(f(x))

    with self.assertRaisesRegex(
        ValueError,
        r'Custom VJP bwd rule attached to f.*must produce an output with the'
        ' same type'):
      jax.value_and_grad(lambda x: g(x).sum())(jnp.ones(4))

  def test_repeated_psum_allowed(self):
    # https://github.com/jax-ml/jax/issues/19175
    mesh = jtu.create_mesh((4,), 'i')

    @partial(shard_map, mesh=mesh, in_specs=P('i'), out_specs=P())
    def g(x):
      return jax.lax.psum(jax.lax.psum(x, 'i'), 'i')

    y = g(jnp.arange(4.))
    self.assertAllClose(y, jnp.arange(4.).sum(keepdims=True) * 4,
                        check_dtypes=False)

  def test_approx_top_k(self):
    mesh = Mesh(np.array(jax.devices()[:2]), ('i',))

    x = jnp.array([3.0, 1.0, 4.0, 2.0])
    _ = shard_map(lambda x: lax.approx_max_k(x, 2), mesh=mesh, in_specs=P('i'),
                  out_specs=P('i'))(x)

  def test_disable_jit(self):
    mesh = Mesh(np.array(jax.devices()[:2]), ('i',))

    @partial(shard_map, mesh=mesh, in_specs=P('i'), out_specs=P('i'))
    def f(x):
      return x

    x = jnp.arange(8.)
    with jax.disable_jit():
      f(x)  # don't crash

  @parameterized.parameters([False, True])
  def test_eager_no_recompile_on_second_call(self, disable_jit):
    mesh = jtu.create_mesh((2,), ('x',))

    @partial(shard_map, mesh=mesh, in_specs=P('x'), out_specs=P('x'))
    def f(x):
      return jnp.sin(x) * 2. + 1.

    x = jnp.arange(8.)
    with jax.disable_jit(disable_jit):
      expected = f(x)
      with jtu.count_jit_and_pmap_lowerings() as count:
        out = f(x)
    self.assertEqual(count(), 0)
    self.assertArraysEqual(out, expected)

  @jtu.with_explicit_mesh((2,), 'x')
  def test_jacrev_explicit(self, mesh):
    B, N, H = 20, 6, 8
    w = jax.device_put(jnp.arange(N * H).reshape(N, H).astype(jnp.float32), P())
    x = jax.device_put(jnp.arange(B * N).reshape(B, N).astype(jnp.float32), P('x'))

    def f(w, x):
      return jnp.sum(x @ w, axis=-1)

    @jax.jit
    @shard_map(in_specs=(P(), P('x', None)), out_specs=P('x', None))
    def f_jac_sharded(w, x):
      return jax.jacrev(f, argnums=1)(w, x)

    f_jac_sharded(w, x)  # doesn't crash

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_jacrev_explicit_complex(self, mesh):
    B, N, H = 20, 6, 8
    w = jax.device_put(np.arange(N * H).reshape(N, H).astype(jnp.float32), P())
    x = jax.device_put(jnp.arange(B * N).reshape(B, N).astype(jnp.float32), P('x'))
    y = jax.device_put(jnp.arange(B * N).reshape(B, N).astype(jnp.float32), P('y'))

    def f(w, xs):
      return jax.tree.map(lambda z: jnp.sum(z @ w, axis=-1), xs)

    @jax.jit
    @shard_map(in_specs=(P(), P('x'), P('y')),
               out_specs=(P('x'), P('y'), P('x'), P('y')))
    def f_jac_sharded(w, x, y):
      ret = jax.jacrev(f, argnums=1)(w, (x, y))
      self.assertEqual(ret[0][0].aval.mat.varying, {'x'})
      self.assertEqual(ret[0][1].aval.mat.varying, {'y'})
      self.assertEqual(ret[1][0].aval.mat.varying, {'x'})
      self.assertEqual(ret[1][1].aval.mat.varying, {'y'})
      return ret[0][0], ret[0][1], ret[1][0], ret[1][1]

    f_jac_sharded(w, x, y)  # doesn't crash

  @jtu.with_explicit_mesh((2,), 'x')
  def test_random_choice_pvary(self, mesh):
    B, C = 8, 3
    key = jax.random.key(0)
    keys = jax.device_put(jax.random.split(key, B), P('x'))
    hoppable_clusters = jax.device_put(
        jax.random.randint(key, (B, C), minval=0, maxval=2) == 1, P('x'))

    @jax.vmap
    def _update_samples(key, hoppable_clusters):
      return jax.random.choice(key, a=jnp.arange(C), p=hoppable_clusters,
                               replace=True)

    shard_map(_update_samples, in_specs=(P('x'), P('x')),
              out_specs=P('x'))(keys, hoppable_clusters)  # doesn't crash

  @parameterized.parameters(it.product(range(4), repeat=3))
  @jtu.run_on_devices("cpu")
  def test_forwarding_correctness(self, seed, num_input_fwd, num_output_fwd):
    num_args = 3
    rng = np.random.RandomState(seed)
    mesh = Mesh(np.array(jax.devices()[:1]), ('i',))

    in_perm = rng.permutation(num_args)
    out_perm = rng.permutation(num_args)

    @partial(shard_map, mesh=mesh, in_specs=P('i'), out_specs=P('i'))
    def f(inputs):
      inputs = [inputs[i] for i in in_perm]
      outputs = inputs[:num_input_fwd] + [
          jnp.exp(inputs[i]) if i < num_output_fwd else jnp.sin(inputs[i])
          for i in range(num_args - num_input_fwd)]
      return [outputs[i] for i in out_perm]

    jtu.check_grads(f, (list(jnp.arange(float(num_args))[:,None]),), order=1,
                    modes=['rev'], atol=1e-3, rtol=1e-3)

  @jtu.with_explicit_mesh((2, 2), ('data', 'seq'))
  def test_shmap_unreduced_fsdp_custom_vjp_bwd(self, mesh):
    np_inp1 = np.arange(64.).reshape(8, 4, 2)
    np_inp2 = np.arange(12.).reshape(2, 6)
    arr1 = jax.device_put(np_inp1, P('data', 'seq', None))
    arr2 = jax.device_put(np_inp2, P('seq', None))

    @jax.custom_vjp
    def f(x, y):
      @shard_map(in_specs=P('seq', None),
                 out_specs=P(None, None, reduced={'seq'}))
      def ag(a):
        self.assertEqual(a.aval.mat.varying, {'seq'})
        self.assertEqual(a.aval.mat.unreduced, frozenset())
        out = lax.all_gather(a, axis_name='seq', tiled=True, to='reduced')
        self.assertEqual(out.aval.mat.varying, frozenset())
        self.assertEqual(out.aval.mat.unreduced, frozenset())
        self.assertEqual(out.aval.mat.reduced, {'seq'})
        return out

      y2 = ag(y)
      return jnp.einsum('btd,df->btf', x, y2)

    def f_fwd(x, y):
      return f(x, y), (x, y)

    def f_bwd(res, g):
      x, y = res

      @shard_map(in_specs=P(unreduced={'data', 'seq'}),
                 out_specs=P('seq', None, unreduced={'data'}))
      def rs(a):
        self.assertEqual(a.aval.mat.varying, frozenset())
        self.assertEqual(a.aval.mat.unreduced, {'data', 'seq'})
        out = lax.psum_scatter(a, axis_name='seq', tiled=True)
        self.assertEqual(out.aval.mat.varying, {'seq'})
        self.assertEqual(out.aval.mat.unreduced, {'data'})
        return out

      @shard_map(in_specs=P('seq', None, unreduced={'data'}),
                 out_specs=P('seq', None))
      def ar(a):
        self.assertEqual(a.aval.mat.varying, {'seq'})
        self.assertEqual(a.aval.mat.unreduced, {'data'})
        out = lax.psum(a, axis_name='data')
        self.assertEqual(out.aval.mat.varying, {'seq'})
        self.assertEqual(out.aval.mat.unreduced, frozenset())
        return out

      x_bar = jnp.einsum('btf,df->btd', g, y, out_sharding=P('data', 'seq', None))
      y_bar_ = jnp.einsum('btd,btf->df', x, g,
                          out_sharding=P(None, None, unreduced={'data', 'seq'}))

      self.assertEqual(y_bar_.aval.sharding.spec.unreduced, {'data', 'seq'})
      y_bar = rs(y_bar_)

      self.assertEqual(y_bar.aval.sharding.spec.unreduced, {'data'})
      y_bar = ar(y_bar)
      self.assertEqual(y_bar.aval.sharding.spec.unreduced, frozenset())
      return (x_bar, y_bar)

    f.defvjp(f_fwd, f_bwd)
    f = jax.jit(f)

    f(arr1, arr2)  # doesn't crash

    out1, out2 = jax.jit(jax.grad(lambda x, y: jnp.sin(f(x, y).sum()),
                                  argnums=(0, 1)))(arr1, arr2)

    with jax.set_mesh(jtu.create_mesh((1,), 'x')):
      ex_out1, ex_out2 = jax.jit(jax.grad(lambda x, y: jnp.sin((x @ y).sum()),
                                          argnums=(0, 1)))(np_inp1, np_inp2)
    self.assertArraysAllClose(ex_out1, out1, rtol=2e-4)
    self.assertArraysAllClose(ex_out2, out2, rtol=2e-4)

  @jtu.with_explicit_mesh((2, 2), ('data', 'seq'))
  def test_shmap_unreduced_fsdp_grad(self, mesh):
    np_inp1 = np.arange(64.).reshape(8, 4, 2)
    np_inp2 = np.arange(12.).reshape(2, 6)
    arr1 = jax.device_put(np_inp1, P('data', 'seq', None))
    arr2 = jax.device_put(np_inp2, P('seq', None))

    @shard_map(in_specs=P('seq', None),
               out_specs=P('seq', None, reduced={'data'}))
    def preduced(a):
      self.assertEqual(a.aval.mat.varying, {'seq'})
      self.assertEqual(a.aval.mat.unreduced, frozenset())
      out = jax.lax.pcast(a, axis_name='data', to='reduced')
      self.assertEqual(out.aval.mat.varying, {'seq'})
      self.assertEqual(out.aval.mat.unreduced, frozenset())
      self.assertEqual(out.aval.mat.reduced, {'data'})
      return out

    @shard_map(in_specs=P('seq', None, reduced={'data'}),
               out_specs=P(None, None, reduced={'seq', 'data'}))
    def ag(a):
      self.assertEqual(a.aval.mat.varying, {'seq'})
      self.assertEqual(a.aval.mat.unreduced, frozenset())
      self.assertEqual(a.aval.mat.reduced, {'data'})
      out = lax.all_gather(a, axis_name='seq', tiled=True, to='reduced')
      self.assertEqual(out.aval.mat.varying, frozenset())
      self.assertEqual(out.aval.mat.unreduced, frozenset())
      self.assertEqual(out.aval.mat.reduced, {'seq', 'data'})
      return out

    @jax.jit
    def f(x, y):
      y2 = preduced(y)
      y3 = ag(y2)
      self.assertEqual(y3.aval.sharding.spec.reduced, {'seq', 'data'})
      return jnp.einsum('btd,df->btf', x, y3)

    out = f(arr1, arr2)  # doesn't crash
    self.assertEqual(out.sharding, NamedSharding(mesh, P('data', 'seq', None)))

    out1, out2 = jax.jit(jax.grad(lambda x, y: jnp.sin(f(x, y).sum()),
                                  argnums=(0, 1)))(arr1, arr2)

    jaxpr = jax.jit(jax.grad(lambda x, y: jnp.sin(f(x, y).sum()),
                             argnums=(0, 1))).trace(arr1, arr2).jaxpr
    self.assertIn('unreduced_reduce_scatter', str(jaxpr))
    self.assertIn('unreduced_psum', str(jaxpr))

    with jax.set_mesh(jtu.create_mesh((1,), 'x')):
      ex_out1, ex_out2 = jax.jit(jax.grad(lambda x, y: jnp.sin((x @ y).sum()),
                                          argnums=(0, 1)))(np_inp1, np_inp2)
    self.assertArraysAllClose(ex_out1, out1, rtol=2e-4)
    self.assertEqual(out1.sharding, NamedSharding(mesh, P('data', 'seq', None)))
    self.assertArraysAllClose(ex_out2, out2, rtol=2e-4)
    self.assertEqual(out2.sharding, NamedSharding(mesh, P('seq', None)))

  @jtu.with_explicit_mesh((2,), 'x')
  def test_unreduced_psum_fwd_preduced_bwd(self, mesh):
    np_inp1 = np.arange(8.).reshape(2, 4)
    np_inp2 = np.arange(24.).reshape(4, 6)
    arr1 = jax.device_put(np_inp1, P(None, 'x'))
    arr2 = jax.device_put(np_inp2, P('x', None))

    @shard_map(in_specs=P(unreduced={'x'}), out_specs=P())
    def ar(x):
      self.assertEqual(x.aval.mat.varying, frozenset())
      self.assertEqual(x.aval.mat.unreduced, {'x'})
      out = jax.lax.psum(x, 'x')
      self.assertEqual(out.aval.mat.varying, frozenset())
      self.assertEqual(out.aval.mat.unreduced, frozenset())
      return out

    @jax.jit
    def f(x, y):
      z = jnp.einsum('ab,bc->ac', x, y, out_sharding=P(unreduced={'x'}))
      return ar(z).sum()

    out = f(arr1, arr2)
    self.assertArraysEqual(out, np.sum(np_inp1 @ np_inp2))
    self.assertEqual(out.sharding, NamedSharding(mesh, P()))

    out1, out2 = jax.jit(jax.grad(f, argnums=(0, 1)))(arr1, arr2)
    self.assertEqual(out1.sharding, NamedSharding(mesh, P(None, 'x')))
    self.assertEqual(out2.sharding, NamedSharding(mesh, P('x', None)))

    with jax.set_mesh(jtu.create_mesh((1,), 'x')):
      ex_out1, ex_out2 = jax.jit(jax.grad(lambda x, y: (x @ y).sum(),
                                          argnums=(0, 1)))(np_inp1, np_inp2)
    self.assertArraysAllClose(ex_out1, out1, rtol=2e-4)
    self.assertArraysAllClose(ex_out2, out2, rtol=2e-4)

  @jtu.with_explicit_mesh((2,), 'x')
  def test_shmap_unreduced_scan_extensive(self, mesh):
    np_xs = np.arange(3 * 2 * 4, dtype=np.float32).reshape(3, 2, 4)
    np_w = np.arange(4 * 2, dtype=np.float32).reshape(4, 2)
    xs = jax.device_put(np_xs, P(None, None, 'x'))
    w = jax.device_put(np_w, P('x', None))

    @jax.jit
    def f(xs, w):
      u_xs = jnp.einsum('lbi,ij->lbj', xs, w, out_sharding=P(unreduced={'x'}))
      u_init = jnp.einsum('bi,ij->bj', xs[0], w, out_sharding=P(unreduced={'x'}))

      @shard_map(in_specs=(P(unreduced={'x'}), P(unreduced={'x'})),
                 out_specs=(P(unreduced={'x'}), P(unreduced={'x'})))
      def shmap_scan(init, seq):
        def body(c, x):
          self.assertEqual(c.aval.mat.unreduced, {'x'})
          self.assertEqual(x.aval.mat.unreduced, {'x'})
          c_next = c + x
          return c_next, c_next + x
        return jax.lax.scan(body, init, seq)

      c_out, ys_out = shmap_scan(u_init, u_xs)
      return jax.reshard(c_out, P()), jax.reshard(ys_out, P())

    c_out, ys_out = f(xs, w)
    xs_ref = np.einsum('lbi,ij->lbj', np_xs, np_w)
    init_ref = np_xs[0] @ np_w
    self.assertArraysAllClose(c_out, init_ref + np.sum(xs_ref, axis=0))
    self.assertArraysAllClose(ys_out, init_ref + np.cumsum(xs_ref, axis=0) + xs_ref)

  @jtu.with_explicit_mesh((2,), 'x')
  def test_preduced_fwd_unreduced_psum_bwd(self, mesh):
    np_inp1 = np.arange(8.).reshape(2, 4)
    np_inp2 = np.arange(24.).reshape(4, 6)
    arr1 = jax.device_put(np_inp1, P(None, None))
    arr2 = jax.device_put(np_inp2, P(None, 'x'))

    @shard_map(in_specs=P(), out_specs=P(reduced={'x'}))
    def pr(x):
      self.assertEqual(x.aval.mat.varying, frozenset())
      self.assertEqual(x.aval.mat.unreduced, frozenset())
      self.assertEqual(x.aval.mat.reduced, frozenset())
      out = jax.lax.pcast(x, 'x', to='reduced')
      self.assertEqual(out.aval.mat.varying, frozenset())
      self.assertEqual(out.aval.mat.unreduced, frozenset())
      self.assertEqual(out.aval.mat.reduced, {'x'})
      return out

    @jax.jit
    def f(x, y):
      x = pr(x)
      z = jnp.einsum('ab,bc->ac', x, y)
      return z.sum()

    out = f(arr1, arr2)
    self.assertArraysEqual(out, np.sum(np_inp1 @ np_inp2))
    self.assertEqual(out.sharding, NamedSharding(mesh, P()))

    out = jax.jit(jax.grad(f))(arr1, arr2)
    self.assertEqual(out.sharding, NamedSharding(mesh, P(None, None)))

    with jax.set_mesh(jtu.create_mesh((1,), 'x')):
      ex_out = jax.jit(jax.grad(lambda x, y: (x @ y).sum()))(np_inp1, np_inp2)
    self.assertArraysAllClose(ex_out, out, rtol=2e-4)

  @jtu.with_explicit_mesh((2, 2), ('data', 'seq'))
  def test_all_gather_reduced_fwd_unreduced_psum_scatter_bwd(self, mesh):
    np_inp1 = np.arange(8.).reshape(4, 2)
    np_inp2 = np.arange(12.).reshape(2, 6)
    arr1 = jax.device_put(np_inp1, P('seq', None))
    arr2 = jax.device_put(np_inp2, P('seq', None))

    @shard_map(in_specs=P('seq', None), out_specs=P(None, None, reduced={'seq'}))
    def ag(a):
      self.assertEqual(a.aval.mat.varying, {'seq'})
      self.assertEqual(a.aval.mat.unreduced, frozenset())
      out = lax.all_gather(a, axis_name='seq', tiled=True, to='reduced')
      self.assertEqual(out.aval.mat.varying, frozenset())
      self.assertEqual(out.aval.mat.unreduced, frozenset())
      self.assertEqual(out.aval.mat.reduced, {'seq'})
      return out

    @jax.jit
    def f(x, y):
      y2 = ag(y)
      z = jnp.einsum('td,df->tf', x, y2)
      return z.sum()

    out = f(arr1, arr2)
    self.assertArraysEqual(out, np.sum(np_inp1 @ np_inp2))
    self.assertEqual(out.sharding, NamedSharding(mesh, P()))

    out1, out2 = jax.jit(jax.grad(f, argnums=(0, 1)))(arr1, arr2)
    self.assertEqual(out1.sharding, NamedSharding(mesh, P('seq', None)))
    self.assertEqual(out2.sharding, NamedSharding(mesh, P('seq', None)))

    with jax.set_mesh(jtu.create_mesh((1,), 'x')):
      ex_out1, ex_out2 = jax.jit(jax.grad(lambda x, y: (x @ y).sum(),
                                          argnums=(0, 1)))(np_inp1, np_inp2)
    self.assertArraysAllClose(ex_out1, out1, rtol=2e-4)
    self.assertArraysAllClose(ex_out2, out2, rtol=2e-4)

  @jtu.with_explicit_mesh((2,), ('x',))
  def test_unreduced_psum_scatter_fwd_all_gather_reduced_bwd(self, mesh):
    np_inp1 = np.arange(8.).reshape(4, 2)
    np_inp2 = np.arange(12.).reshape(2, 6)
    arr1 = jax.device_put(np_inp1, P(None, 'x'))
    arr2 = jax.device_put(np_inp2, P('x', None))

    @shard_map(in_specs=P(unreduced={'x'}), out_specs=P('x', None))
    def rs(a):
      self.assertEqual(a.aval.mat.varying, frozenset())
      self.assertEqual(a.aval.mat.unreduced, {'x'})
      out = lax.psum_scatter(a, axis_name='x', tiled=True)
      self.assertEqual(out.aval.mat.varying, {'x'})
      self.assertEqual(out.aval.mat.unreduced, frozenset())
      return out

    @jax.jit
    def f(x, y):
      z = jnp.einsum('ab,bc->ac', x, y, out_sharding=P(unreduced={'x'}))
      return rs(z).sum()

    out = f(arr1, arr2)
    self.assertArraysEqual(out, np.sum(np_inp1 @ np_inp2))
    self.assertEqual(out.sharding, NamedSharding(mesh, P()))

    out1, out2 = jax.jit(jax.grad(f, argnums=(0, 1)))(arr1, arr2)
    self.assertEqual(out1.sharding, NamedSharding(mesh, P(None, 'x')))
    self.assertEqual(out2.sharding, NamedSharding(mesh, P('x', None)))

    with jax.set_mesh(jtu.create_mesh((1,), 'x')):
      ex_out1, ex_out2 = jax.jit(jax.grad(lambda x, y: (x @ y).sum(),
                                          argnums=(0, 1)))(np_inp1, np_inp2)
    self.assertArraysAllClose(ex_out1, out1, rtol=2e-4)
    self.assertArraysAllClose(ex_out2, out2, rtol=2e-4)

  @jtu.with_explicit_mesh((2,), 'x')
  def test_sin_unreduced_error(self, mesh):
    np_inp1 = np.arange(8.).reshape(4, 2)
    np_inp2 = np.arange(12.).reshape(2, 6)
    arr1 = jax.device_put(np_inp1, P(None, 'x'))
    arr2 = jax.device_put(np_inp2, P('x', None))

    @jax.jit
    def f(x, y):
      z = jnp.einsum('ab,bc->ac', x, y, out_sharding=P(unreduced={'x'}))
      return shard_map(lambda x: jnp.sin(x), out_specs=P())(z)

    with self.assertRaisesRegex(
        core.ShardingTypeError, "sin is a non-linear operation"):
      f(arr1, arr2)

  @jtu.with_explicit_mesh((2,), 'x')
  def test_eval_shape_vma(self, mesh):
    k1, k2 = jax.random.split(jax.random.key(123))
    p = jax.random.uniform(k1, shape=5, out_sharding=P())
    x = jax.random.uniform(k2, shape=(1024, 5), out_sharding=P('x'))

    def f(p, x):
      return jnp.einsum('i, i->', x, p)

    @shard_map(in_specs=(P(), P('x')), out_specs=P('x'))
    def g(p, x):
      def _grad(f, p, x):
        _, vjp_fun =  jax.vjp(f, p, x)
        y_eval_shape = jax.eval_shape(f, p, x)
        self.assertEqual(core.typeof(y_eval_shape).mat.varying, frozenset('x'))
        one = jax.lax.full_like(y_eval_shape, 1)
        self.assertEqual(core.typeof(one).mat.varying, frozenset('x'))
        return vjp_fun(one)
      return jax.lax.map(partial(_grad, f, p), x)

    g(p, x)  # doesn't crash
    jax.jit(g)(p, x)  # doesn't crash

  def test_psum_not_under_shmap_error(self):
    mesh = jtu.create_mesh((2,), 'x')

    @jax.jit
    def f(x):
      return jax.lax.psum(x, 'x')

    with self.assertRaisesRegex(
        NameError,
        'Found an unbound axis name: x. To fix this, please call psum under'
        ' `jax.shard_map`'):
      f(jnp.arange(8.))

    # fixes the above error
    shard_map(f, mesh=mesh, in_specs=P('x'), out_specs=P())  # doesn't crash

  def test_partial_auto(self):
    mesh = jtu.create_mesh((2, 2), ('i', 'j'))

    def g(x):
      self.assertTupleEqual(x.aval.sharding.mesh.axis_types,
                            (AxisType.Manual, AxisType.Auto))
      x = jax.lax.with_sharding_constraint(x, P(None, 'j'))
      return x * x

    @jax.jit
    def f(x):
      x = shard_map(g, mesh=mesh,
                    in_specs=P('i', None),
                    out_specs=P('i', None),
                    axis_names=frozenset({'i'}))(x)
      return jax.lax.with_sharding_constraint(
          x, jax.sharding.NamedSharding(mesh, P('i', 'j')))

    v = jnp.arange(32.).reshape(4, 8)
    v = jax.device_put(v, jax.sharding.NamedSharding(mesh, P('i', 'j')))
    self.assertIn(
        'in_shardings=[<@mesh, [{"i", ?}, {?}]>]'
        ' out_shardings=[<@mesh, [{"i", ?}, {?}]>] manual_axes={"i"}',
        f.lower(v).as_text(),
    )
    self.assertAllClose(v * v, f(v), check_dtypes=False)

  def test_partial_auto_explicit_no_set_mesh(self):
    mesh = jtu.create_mesh((2, 2), ('i', 'j'),
                           axis_types=(AxisType.Explicit,) * 2)

    def g(x):
      self.assertTupleEqual(x.aval.sharding.mesh.axis_types,
                            (AxisType.Manual, AxisType.Explicit))
      self.assertEqual(x.aval.sharding.spec, P(None, 'j'))
      out = x * x
      self.assertEqual(out.aval.sharding.spec, P(None, 'j'))
      return out

    @jax.jit
    def f(x):
      x = shard_map(g, mesh=mesh,
                    in_specs=P('i', None),
                    out_specs=P('i', None),
                    axis_names=frozenset({'i'}))(x)
      self.assertEqual(x.aval.sharding.spec, P('i', 'j'))
      return x

    v = jnp.arange(32.).reshape(4, 8)
    v = jax.device_put(v, jax.sharding.NamedSharding(mesh, P('i', 'j')))

    out = f(v)
    self.assertEqual(out.sharding, NamedSharding(mesh, P('i', 'j')))
    self.assertAllClose(v * v, out, check_dtypes=False)

  @jtu.with_explicit_mesh((2, 2), ('i', 'j'))
  def test_partial_auto_explicit(self, mesh):
    def g(x):
      self.assertTupleEqual(x.aval.sharding.mesh.axis_types,
                            (AxisType.Manual, AxisType.Explicit))
      self.assertEqual(x.aval.sharding.spec, P(None, 'j'))
      out = x * x
      self.assertEqual(out.aval.sharding.spec, P(None, 'j'))
      return out

    @jax.jit
    def f(x):
      x = jax.shard_map(g, out_specs=P('i', None), axis_names=frozenset({'i'}))(x)
      self.assertEqual(x.aval.sharding.spec, P('i', 'j'))
      return x

    v = jnp.arange(32.).reshape(4, 8)
    v = jax.device_put(v, jax.sharding.NamedSharding(mesh, P('i', 'j')))

    out = f(v)
    self.assertEqual(out.sharding, NamedSharding(mesh, P('i', 'j')))
    self.assertAllClose(v * v, out, check_dtypes=False)

    self.assertIn('<@mesh, [{}, {"j"}]>', f.lower(v).as_text())

    @jax.jit
    def h(x):
      return jnp.sum(f(x))

    jax.grad(h)(v)  # doesn't crash
    jax.jit(jax.grad(h))(v)  # doesn't crash

  @jtu.with_explicit_mesh((2, 1, 2, 2), ('i', 'j', 'k', 'l'))
  def test_partial_auto_explicit_multi_explicit(self, mesh):
    def g(x):
      self.assertTupleEqual(x.aval.sharding.mesh.axis_types,
                            (AxisType.Manual, AxisType.Manual,
                             AxisType.Explicit, AxisType.Explicit))
      self.assertEqual(x.aval.sharding.spec, P(None, None, 'k', 'l'))
      out = x.T
      self.assertEqual(out.aval.sharding.spec, P('l', 'k', None, None))
      return out

    @jax.jit
    def f(x):
      x = jax.shard_map(g, out_specs=P('i', 'j', None, None),
                     axis_names=frozenset({'i', 'j'}))(x)
      self.assertEqual(x.aval.sharding.spec, P(('i', 'l'), ('j', 'k'), None, None))
      return x

    v = jnp.arange(64.).reshape(4, 2, 2, 4)
    v = jax.device_put(v, jax.sharding.NamedSharding(mesh, P('i', 'j', 'k', 'l')))

    out = f(v)
    self.assertEqual(
        out.sharding, NamedSharding(mesh,  P(('i', 'l'), ('j', 'k'), None, None)))

  def test_partial_auto_propagate_through(self):
    mesh = jtu.create_mesh((2, 2, 2), ('i', 'j', 'k'))
    sharding = jax.sharding.NamedSharding(mesh, P('i'))

    def g(x):
      return jax.lax.with_sharding_constraint(x * x, sharding)

    @jax.jit
    def f(x):
      return shard_map(
          g,
          mesh=mesh,
          in_specs=P(),
          out_specs=P(),
          check_vma=False,
          axis_names=frozenset({'j', 'k'}),
      )(x)

    v = jnp.arange(32.0).reshape(4, 8)
    v = jax.device_put(v, sharding)
    self.assertIn(
        'in_shardings=[<@mesh, [{?}, {?}]>]'
        ' out_shardings=[<@mesh, [{?}, {?}]>] manual_axes={"j", "k"}',
        f.lower(v).as_text(),
    )
    actual = f(v)
    self.assertAllClose(v * v, actual, check_dtypes=False)
    self.assertEqual(actual.sharding, sharding)

  def test_shmap_close_over_unused_params(self):
    mesh = jtu.create_mesh((2,), ("data",))

    def loss_fn(_, batch):
      return jnp.sum(batch)

    @jax.jit
    def update_fn(params, batch):
      def grad_fn(batch):
        return jax.value_and_grad(loss_fn)(params, batch)
      return shard_map(grad_fn, mesh=mesh, in_specs=P("data"), out_specs=P(),
                       check_vma=False)(batch)

    arr_sharded = jax.device_put(jnp.arange(32.0).reshape(4, 8),
                                 NamedSharding(mesh, P()))
    params = jnp.copy(arr_sharded)
    update_fn(params, arr_sharded)  # doesn't crash

  @jtu.with_explicit_mesh((2,), ('x',))
  def test_close_over_explicit_sharded_input_error(self, mesh):
    def simple_func(w, x):
      return jnp.sum(w * x, axis=-1)

    w = jnp.ones((2, 4), dtype=np.float32)
    x = jax.device_put(jnp.ones((4, 4), dtype=np.float32), P('x'))

    shard_map(simple_func, in_specs=(P(), P('x')), out_specs=P('x'))(w, x)

    with self.assertRaisesRegex(
        NotImplementedError,
        'Closing over inputs to shard_map where the input is sharded on'
        ' `Explicit` axes is not implemented'):
      shard_map(lambda xi: simple_func(w, xi),
                in_specs=P('x'), out_specs=P('x'))(x)

  def test_close_over_input_explict_ctx_mesh(self):
    mesh = jtu.create_mesh((2,), 'x', axis_types=(AxisType.Explicit,))
    w = jnp.ones((2, 4), dtype=np.float32)
    x = jax.device_put(jnp.ones((4, 4), dtype=np.float32),
                       NamedSharding(mesh, P('x')))

    def simple_func(w, x):
      return jnp.sum(w * x, axis=-1)

    shard_map(simple_func, mesh=mesh, in_specs=(P(), P('x')),
              out_specs=P('x'))(w, x)
    shard_map(lambda xi: simple_func(w, xi), mesh=mesh,
              in_specs=P('x'), out_specs=P('x'))(x)

  def test_shmap_close_over_unused_params_vmap(self):
    mesh = jtu.create_mesh((2,), ("data",))

    def loss_fn(params, batch):
      return jnp.sum(params) + jnp.sum(batch)

    @jax.jit
    def update_fn(params, batch):
      def grad_fn(batch):
        return jax.value_and_grad(loss_fn)(params, batch)
      return shard_map(jax.vmap(grad_fn), mesh=mesh, in_specs=P("data"),
                       out_specs=P("data"), check_vma=False)(batch)

    arr_sharded = jax.device_put(jnp.arange(32.0).reshape(4, 8),
                                 NamedSharding(mesh, P()))
    params = jnp.copy(arr_sharded)
    update_fn(params, arr_sharded)  # doesn't crash

  def test_sharded_prng_with_abstract_mesh(self):
    shape = (8, 2, 2)
    mesh = jtu.create_mesh((2, 2, 2), ('x', 'y', 'z'))

    np_inp = np.arange(math.prod(shape), dtype=np.uint32).reshape(shape)
    key = prng.random_seed(np_inp, impl=threefry2x32.threefry_prng_impl)
    key = jax.device_put(key, NamedSharding(mesh, P()))

    @jax.jit
    def shard_key(key):
      return shard_map(
          lambda x: x, mesh=mesh.abstract_mesh, in_specs=P(), out_specs=P())(key)

    out = shard_key(key)
    self.assertTrue(out.sharding.is_equivalent_to(NamedSharding(mesh, P()),
                                                  out.ndim))

  def test_partial_auto_error_wsc_manual(self):
    mesh = jtu.create_mesh((2, 2), ('i', 'j'))

    def g(x):
      x = jax.lax.with_sharding_constraint(
          x, jax.sharding.NamedSharding(mesh, P('i', 'j')))
      return x * x

    @jax.jit
    def f(x):
      x = shard_map(g, mesh=mesh,
                    in_specs=P('i', None),
                    out_specs=P('i', None),
                    check_vma=False,
                    axis_names=frozenset({'i'}))(x)
      return jax.lax.with_sharding_constraint(
          x, jax.sharding.NamedSharding(mesh, P('i', 'j')))

    v = jnp.arange(32.).reshape(4, 8)
    v = jax.device_put(v, jax.sharding.NamedSharding(mesh, P('i', 'j')))
    with self.assertRaisesRegex(ValueError, "manual"):
      f(v)

  def test_partial_auto_error_invalid_auto(self):
    mesh = jtu.create_mesh((2, 2), ('i', 'j'))

    def g(x):
      x = jax.lax.with_sharding_constraint(
          x, jax.sharding.NamedSharding(mesh, P('i', 'j')))
      return x * x

    @jax.jit
    def f(x):
      x = shard_map(g, mesh=mesh,
                    in_specs=P('i', None),
                    out_specs=P('i', None),
                    check_vma=False,
                    axis_names=frozenset({'i', 'j'}))(x)
      return jax.lax.with_sharding_constraint(
          x, jax.sharding.NamedSharding(mesh, P('i', 'j')))

    v = jnp.arange(32.).reshape(4, 8)
    v = jax.device_put(v, jax.sharding.NamedSharding(mesh, P('i', 'j')))
    with self.assertRaisesRegex(ValueError, "contains a manual axes.*of mesh"):
      f(v)

  def test_partial_auto_error_wrong_in_specs(self):
    mesh = jtu.create_mesh((2, 2), ('i', 'j'))

    def g(x):
      x = jax.lax.with_sharding_constraint(
          x, jax.sharding.NamedSharding(mesh, P('i', 'j')))
      return x * x

    @jax.jit
    def f(x):
      x = shard_map(g, mesh=mesh,
                    in_specs=P('i', 'j'),
                    out_specs=P('i', None),
                    check_vma=False,
                    axis_names=frozenset({'i'}))(x)
      return jax.lax.with_sharding_constraint(
          x, jax.sharding.NamedSharding(mesh, P('i', 'j')))

    v = jnp.arange(32.).reshape(4, 8)
    v = jax.device_put(v, jax.sharding.NamedSharding(mesh, P('i', 'j')))
    with self.assertRaisesRegex(ValueError, "in_specs refers to 'j'"):
      f(v)

  def test_partial_auto_mismatch_mesh_error(self):
    mesh = jtu.create_mesh((2, 2), ('i', 'j'))
    v = jnp.arange(32.).reshape(4, 8)
    v = jax.device_put(v, jax.sharding.NamedSharding(mesh, P('i', 'j')))

    def g(x):
      return x * x

    def h(x):
      return shard_map(g, mesh=mesh, in_specs=P(None, 'j'),
                       out_specs=P(None, 'j'))(x)

    @jax.jit
    def f(x):
      return shard_map(h, mesh=mesh, in_specs=P('i', None),
                       out_specs=P('i', None), check_vma=False,
                       axis_names=frozenset({'i'}))(x)

    with self.assertRaisesRegex(
        ValueError, r"context mesh.*should match the mesh passed to shard_map"):
      self.assertAllClose(v*v, f(v), check_dtypes=False)

  def test_nested_partial_auto(self):
    mesh = jtu.create_mesh((2, 2), ('i', 'j'))
    v = jnp.arange(32.).reshape(4, 8)
    v = jax.device_put(v, jax.sharding.NamedSharding(mesh, P('i', 'j')))

    def g(x):
      return x * x

    def h(x):
      return shard_map(g, in_specs=P(None, 'j'), out_specs=P(None, 'j'))(x)

    @jax.jit
    def f(x):
      return shard_map(h, in_specs=P('i', None), out_specs=P('i', None),
                       check_vma=False, axis_names=frozenset({'i'}))(x)

    with jax.set_mesh(mesh):
      self.assertAllClose(v*v, f(v), check_dtypes=False)

  @parameterized.named_parameters(
      ('0', 'x', 'y', {'x'}, {'x', 'y'}),
      ('1', None, 'y', frozenset(), {'y'}),
      ('2', 'x', None, {'x'}, {'x'}),
      ('3', None, None, frozenset(), frozenset()),
  )
  def test_nested_partial_auto_1d(self, dim1, dim2, outer_vma, inner_vma):
    mesh = jtu.create_mesh((2, 2, 2), ('x', 'y', 'z'))
    np_inp = np.arange(32.).reshape(4, 8)
    arr = jax.device_put(np_inp, NamedSharding(mesh, P(dim1, dim2)))

    def g(x):
      self.assertEqual(get_abstract_mesh().manual_axes, ('x', 'y'))
      self.assertEqual(get_abstract_mesh().auto_axes, ('z',))
      self.assertEqual(x.aval.mat.varying, inner_vma)
      out = x * x
      self.assertEqual(out.aval.mat.varying, inner_vma)
      return out

    def h(x):
      self.assertEqual(get_abstract_mesh().manual_axes, ('x',))
      self.assertEqual(get_abstract_mesh().auto_axes, ('y', 'z'))
      self.assertEqual(x.aval.mat.varying, outer_vma)
      out = shard_map(g, in_specs=P(None, dim2),
                      out_specs=P(None, dim2), axis_names={'y'})(x)
      self.assertEqual(out.aval.mat.varying, outer_vma)
      return out

    @jax.jit
    def f(x):
      return shard_map(h, in_specs=P(dim1, None),
                       out_specs=P(dim1, None), axis_names={'x'})(x)

    with jax.set_mesh(mesh):
      out = f(arr)
      self.assertArraysEqual(out, np_inp * np_inp)

  def test_grad_nested_partial_auto(self):
    mesh = jtu.create_mesh((2, 2), ('i', 'j'))

    def g(x):
      # manual: 'i', 'j'
      return x * x

    def h(x):
      # auto: 'j', manual: 'i'
      return shard_map(g, in_specs=P(None, 'j'), out_specs=P(None, 'j'))(x)

    @jax.jit
    def f(x):
      # auto: 'i', 'j'
      return shard_map(h, in_specs=P('i', None), out_specs=P('i', None),
                       check_vma=False, axis_names=frozenset({'i'}))(x).sum()

    v = jnp.arange(32.).reshape(4, 8)
    v = jax.device_put(v, jax.sharding.NamedSharding(mesh, P('i', 'j')))
    with jax.set_mesh(mesh):
      out = jax.grad(f)(v)
      self.assertAllClose(out, v * 2, check_dtypes=False)

  def test_grad_nested_partial_auto_with_residuals(self):
    mesh = jtu.create_mesh((2, 2), ('i', 'j'))

    def g(x):
      return x * x * x

    def h(x):
      return shard_map(g, in_specs=P(None, 'j'), out_specs=P(None, 'j'))(x)

    @jax.jit
    def f(x):
      return shard_map(h, in_specs=P('i', None), out_specs=P('i', None),
                       check_vma=False, axis_names=frozenset({'i'}))(x).sum()

    v = jnp.arange(32.).reshape(4, 8)
    v = jax.device_put(v, jax.sharding.NamedSharding(mesh, P('i', 'j')))
    with jax.set_mesh(mesh):
      out = jax.grad(f)(v)
      self.assertAllClose(out, v * v * 3, check_dtypes=False)

  def test_axis_size_1_partial_auto(self):
    mesh = jtu.create_mesh((1, 2, 2), ('i', 'j', 'k'))

    def h(x):
      return x * x

    @jax.jit
    def f(x):
      return shard_map(h, mesh=mesh,
                    in_specs=P('i', None),
                    out_specs=P('i', None),
                    check_vma=False,
                    axis_names=frozenset({'i'}))(x)

    v = jnp.arange(32.).reshape(4, 8)
    v = jax.device_put(v, jax.sharding.NamedSharding(mesh, P('i', 'j')))
    self.assertAllClose(v*v, f(v), check_dtypes=False)

  def test_partial_auto_of_pjit(self):
    mesh = jtu.create_mesh((2, 2), ('i', 'j'))

    def h():
      def _make_zeros():
        return jnp.zeros(())
      s = jax.sharding.NamedSharding(mesh, P())
      y = jax.jit(_make_zeros, out_shardings=s)()
      return y.reshape((1,))

    def f():
      return shard_map(
          h, mesh=mesh, in_specs=(),
          out_specs=P('i'), check_vma=False, axis_names=frozenset({'i'}))()

    self.assertAllClose(jax.jit(f)(), jnp.zeros((2,)))

  def test_partial_auto_axis_index(self):
    mesh = jtu.create_mesh((4, 2), ('i', 'j'))
    out_sharding = NamedSharding(mesh, P('i', None))

    @jax.jit(out_shardings=out_sharding)
    def f():
      return shard_map(lambda: jax.lax.axis_index('i').reshape(1,1),
                       in_specs=P('i', None), out_specs=P('i', None),
                       check_vma=False, axis_names=frozenset({'i'}))()

    with jax.set_mesh(mesh):
      self.assertAllClose(f(), np.arange(4, dtype=np.int32).reshape(-1, 1))

  def test_partial_auto_axis_index_degenerated_axis(self):
    mesh = jtu.create_mesh((1, 2), ('i', 'j'))
    out_sharding = NamedSharding(mesh, P('i', None))

    @jax.jit(out_shardings=out_sharding)
    def f():
      return shard_map(lambda: jax.lax.axis_index('i').reshape(1, 1),
                       mesh=mesh, in_specs=P('i', None), out_specs=P('i', None),
                       check_vma=False, axis_names=frozenset({'i'}))()

    self.assertAllClose(f(), np.arange(1, dtype=np.int32).reshape(-1, 1))

  def test_partial_auto_ppermute(self):
    mesh = jtu.create_mesh((4, 2), ('i', 'j'))
    x = jnp.arange(8.)

    def g(x):
      x = jax.lax.with_sharding_constraint(x, NamedSharding(mesh, P('j')))
      return jax.lax.ppermute(x, 'i', [(0, 1), (1, 2), (2, 3), (3, 0)])

    @jax.jit
    def f(x):
      return shard_map(g,
                       mesh=mesh, in_specs=P('i'), out_specs=P('i'),
                       check_vma=False, axis_names=frozenset({'i'}))(x)

    y = f(x)  # don't crash
    self.assertAllClose(y, jnp.array([6., 7., 0., 1., 2., 3., 4., 5.]),
                        check_dtypes=False)

  # TODO(parkers,mattjj): get XLA to support this too
  # def test_partial_auto_all_to_all(self):
  #
  #   mesh = jtu.create_mesh((4, 2), ('i', 'j'))
  #   x = jnp.arange(128.).reshape(16, 8)
  #
  #   def g(x):
  #     x = jax.lax.with_sharding_constraint(x, NamedSharding(mesh, P('j')))
  #     return jax.lax.all_to_all(x, 'i', 0, 1, tiled=True)
  #
  #   @jax.jit
  #   def f(x):
  #     return shard_map(g,
  #                      mesh=mesh, in_specs=P('i', None), out_specs=P(None, 'i'),
  #                      check_vma=False, axis_names=frozenset({'i'}))(x)
  #
  #   f(x)  # don't crash

  def test_partial_auto_debug_print(self):
    raise unittest.SkipTest("shardy error")

    mesh = jtu.create_mesh((4, 2), ('i', 'j'))
    x = jnp.arange(8.)

    def g(x):
      jax.debug.print('{}', x)

    @jax.jit
    def f(x):
      return shard_map(g, mesh=mesh, in_specs=P('i'), out_specs=None,
                       check_vma=False, axis_names=frozenset({'i'}))(x)

    with jax.set_mesh(mesh):
      f(x)  # don't crash

  def test_partial_auto_of_random_keys(self):
    mesh = jtu.create_mesh((4, 2), ('i', 'j'))
    keys = jax.random.split(jax.random.key(0), 8)

    @jax.jit
    def f(x):
      return shard_map(lambda k: k,
                       mesh=mesh, in_specs=P('i'), out_specs=P('i'),
                       check_vma=False, axis_names=frozenset({'i'}))(x)

    y = f(keys)  # doesn't crash
    self.assertAllClose(jax.random.key_data(y), jax.random.key_data(keys),
                        check_dtypes=False)

  def test_constant_random_keys_shard_map(self):
    mesh = jtu.create_mesh((4, 2), ('i', 'j'))
    keys = jax.random.split(jax.random.key(0), 512).reshape(256, 2)
    assert keys.nbytes > config.embedded_constants_max_bytes.value,\
        "Key constants are hoisted as arguments"

    @jax.jit
    def f():
      return shard_map(lambda k: k,
                       mesh=mesh, in_specs=P('i'), out_specs=P('i'),
                       check_vma=False, axis_names=frozenset({'i'}))(keys)

    y = f()
    self.assertAllClose(jax.random.key_data(y), jax.random.key_data(keys),
                        check_dtypes=False)

  def test_partial_auto_of_random_keys_slice(self):
    mesh = jtu.create_mesh((4, 2), ('i', 'j'))
    keys = jax.random.split(jax.random.key(0), 8).reshape(4, 2)

    @jax.jit
    def f(x):
      return shard_map(lambda k: k[0],
                       mesh=mesh, in_specs=P('i'), out_specs=P('i'),
                       check_vma=False, axis_names=frozenset({'i'}))(x)

    f(keys)  # doesn't crash

  def test_grad_remat(self):
    mesh = jtu.create_mesh((1, 1), ('i', 'j'))
    args = [jnp.arange(6.).reshape(3, 2), jnp.arange(6.).reshape(3, 2, 1)]

    @partial(jax.remat, policy=lambda *_, **__: True)
    @shard_map(mesh=mesh, in_specs=(P('j'), P('i')), out_specs=P('i', 'j'))
    def f(x, y):
      return jnp.tensordot(x, y, axes=(-1, -2))
    jax.grad(lambda x, y: f(x, y).sum())(*args)

  def test_vmap_grad_shmap_spmd_axis_name_residuals(self):
    # https://github.com/jax-ml/jax/pull/21032
    mesh = jtu.create_mesh((4, 2), ('i', 'j'))

    @shard_map(mesh=mesh, in_specs=P('j'), out_specs=P('j'))
    def f(x):
      return jnp.sin(x)

    xs = jnp.arange(4 * 16.).reshape(4, 16)

    jax.vmap(jax.grad(lambda x: f(x).sum()), spmd_axis_name='i')(xs)  # don't crash

  def test_vmap_grad_remat_shmap_spmd_axis_name_residuals(self):
    # https://github.com/jax-ml/jax/pull/21056
    mesh = jtu.create_mesh((4, 2), ('i', 'j'))

    @partial(jax.remat, policy=lambda *_, **__: True)
    @partial(shard_map, mesh=mesh, in_specs=P('j'), out_specs=P('j'))
    def f(x):
      return jnp.sin(x)

    xs = jnp.arange(4 * 16.).reshape(4, 16)

    jax.vmap(jax.grad(lambda x: f(x).sum()), spmd_axis_name='i')(xs)  # don't crash

  def test_grad_shmap_residuals_axis_names_in_mesh_order(self):
    # https://github.com/jax-ml/jax/issues/21236
    mesh = jtu.create_mesh((4, 2, 1, 1), ('i', 'j', 'k', 'a'))
    xs = jnp.arange(16.)

    @shard_map(mesh=mesh, in_specs=P(('i', 'k')), out_specs=P(('i', 'k')))
    def f(x):
      return jnp.sin(x)

    ir_text = jax.jit(jax.grad(lambda x: f(x).sum())).lower(xs).as_text()
    self.assertIn('out_shardings=[<@mesh, [{"i", "k"}]>]', ir_text)

  def test_dynamic_slice_transpose(self):
    mesh = jtu.create_mesh((2,), ('x',))
    arr = np.arange(16., dtype=np.float32)

    @partial(shard_map, mesh=mesh, in_specs=P('x'), out_specs=P('x'))
    def f(x):
      return lax.dynamic_slice_in_dim(x, jnp.array(1, dtype=np.int32), 2)

    f(arr)  # doesn't crash
    jax.jit(f)(arr)  # doesn't crash

    def g(x):
      return jnp.sum(f(x))

    jax.grad(g)(arr)  # doesn't crash
    jax.jit(jax.grad(g))(arr)  # doesn't crash

  @parameterized.parameters([P()], [P('x')], [P(('x', 'y'))])
  def test_print_inside_shard_map(self, specs):
    mesh = jtu.create_mesh((2, 2), ('x', 'y'))
    x = jnp.arange(4.)

    @partial(shard_map, mesh=mesh, in_specs=specs, out_specs=specs)
    def f(x):
      print(x)
      return 2 * x
    f(x)  # doesn't crash

  def test_vmap_spmd_axis_name_error(self):
    mesh = jtu.create_mesh((4, 2), ('i', 'j'))

    @partial(shard_map, mesh=mesh, in_specs=P('i'), out_specs=P('i'))
    def f(x):
      return jnp.sin(x)

    xs = jnp.arange(4 * 16.).reshape(4, 16)
    with self.assertRaisesRegex(ValueError, "spmd_axis_name cannot appear"):
      jax.vmap(f, spmd_axis_name='i')(xs)

    @partial(shard_map, mesh=mesh, in_specs=P('j'), out_specs=P(('i', 'j')),
             check_vma=False)
    def g(x):
      return jnp.sin(x)

    xs = jnp.arange(4 * 16.).reshape(4, 16)
    with self.assertRaisesRegex(ValueError, "spmd_axis_name cannot appear"):
      jax.vmap(g, spmd_axis_name='i')(xs)

  def test_in_spec_none(self):
    mesh = jtu.create_mesh((4, 2), ('i', 'j'))

    x = jnp.arange(8).reshape(4, 2)

    def f(o, x):
      self.assertIs(o, obj)
      return jnp.sin(x)

    obj = object()
    y = shard_map(f, mesh=mesh, in_specs=(None, P('i')), out_specs=P('i'))(obj, x)
    self.assertAllClose(y, jnp.sin(x), check_dtypes=False)

    obj = None
    y = shard_map(f, mesh=mesh, in_specs=(None, P('i')), out_specs=P('i'))(None, x)
    self.assertAllClose(y, jnp.sin(x), check_dtypes=False)

    def f2(o, x):
      self.assertIsInstance(o, dict)
      self.assertIs(o['a'], obj['a'])
      return jnp.sin(x)

    obj = {'a': object()}
    y = shard_map(f2, mesh=mesh, in_specs=({'a': None}, P('i')), out_specs=P('i'))(obj, x)
    self.assertAllClose(y, jnp.sin(x), check_dtypes=False)

    def f3(x, o):
      self.assertIs(o, obj)
      return jnp.sin(x)

    obj = object()
    y = shard_map(f3, mesh=mesh, in_specs=(P('i'), None), out_specs=P('i'))(x, obj)
    self.assertAllClose(y, jnp.sin(x), check_dtypes=False)

    obj = None
    y = shard_map(f3, mesh=mesh, in_specs=(P('i'), None), out_specs=P('i'))(x, obj)
    self.assertAllClose(y, jnp.sin(x), check_dtypes=False)

    def f4(o1, o2, x, o3):
      self.assertIs(o1, obj1)
      self.assertIs(o2[0], obj2[0])
      self.assertIs(o2[1], obj2[1])
      self.assertIs(o3, obj3)
      return jnp.sin(x)

    obj1 = object()
    obj2 = (object(), object())
    obj3 = object()
    y = shard_map(f4, mesh=mesh, in_specs=(None, None, P('i'), None),
                  out_specs=P('i'))(obj1, obj2, x, obj3)
    self.assertAllClose(y, jnp.sin(x), check_dtypes=False)

  def test_in_spec_none_divisibility_errors(self):
    mesh = jtu.create_mesh((4, 2), ('i', 'j'))
    x = jnp.arange(4).reshape(2, 2)

    with self.assertRaisesRegex(ValueError, 'divisible'):
      shard_map(lambda *_: None, mesh=mesh, in_specs=(None, P('i')),
                out_specs=None)(object(), x)

    with self.assertRaisesRegex(ValueError, 'divisible'):
      shard_map(lambda *_: None, mesh=mesh, in_specs=(P('i'), None),
                out_specs=None)(x, object())

    with self.assertRaisesRegex(ValueError, 'divisible'):
      shard_map(lambda *_: None, mesh=mesh, in_specs=(P('i'), None),
                out_specs=None)(x, (object(), object()))

    with self.assertRaisesRegex(ValueError, 'divisible'):
      shard_map(lambda *_: None, mesh=mesh, in_specs=(P('i'), (None, None)),
                out_specs=None)(x, (object(), object()))

    with self.assertRaisesRegex(ValueError, 'divisible'):
      shard_map(lambda *_: None, mesh=mesh, in_specs=((None, None), P('i')),
                out_specs=None)((object(), object()), x)

  def test_in_spec_none_rank_errors(self):
    mesh = jtu.create_mesh((4, 2), ('i', 'j'))
    x = jnp.arange(4)

    with self.assertRaisesRegex(ValueError, 'rank'):
      shard_map(lambda *_: None, mesh=mesh, in_specs=(None, P('i', 'j')),
                out_specs=None)(object(), x)

    with self.assertRaisesRegex(ValueError, 'rank'):
      shard_map(lambda *_: None, mesh=mesh, in_specs=(P('i', 'j'), None),
                out_specs=None)(x, object())

    with self.assertRaisesRegex(ValueError, 'rank'):
      shard_map(lambda *_: None, mesh=mesh, in_specs=(P('i', 'j'), None),
                out_specs=None)(x, (object(), object()))

    with self.assertRaisesRegex(ValueError, 'rank'):
      shard_map(lambda *_: None, mesh=mesh, in_specs=(P('i', 'j'), (None, None)),
                out_specs=None)(x, (object(), object()))

    with self.assertRaisesRegex(ValueError, 'rank'):
      shard_map(lambda *_: None, mesh=mesh, in_specs=((None, None), P('i', 'j')),
                out_specs=None)((object(), object()), x)

  def test_custom_linear_solve_rep_rules(self):
    # https://github.com/jax-ml/jax/issues/20162
    mesh = jtu.create_mesh((1,), ('i',))
    a = jnp.array(1).reshape(1, 1)
    b = jnp.array(1).reshape(1)

    @partial(shard_map, mesh=mesh, in_specs=P('i'), out_specs=P('i'))
    def f(a, b):
      c = jnp.linalg.solve(a, b)
      return c

    _ = f(a, b)  # don't crash

  def test_temporary_error_suppression_flag(self):
    mesh = jtu.create_mesh((2,), ('i',))

    def f(x, y):
      z = shard_map(lambda x, y: x + jax.lax.all_gather(y, 'i', tiled=True),
                    mesh=mesh, in_specs=(P(None), P('i')), out_specs=P(None),
                    check_vma=False,
                    )(x, y)
      return z

    y = jnp.arange(8)
    xs = jnp.arange(32).reshape(4, 8)
    with self.assertRaisesRegex(ValueError, 'vmap spmd_axis_name cannot appear in'):
      _ = jax.vmap(f, in_axes=(0, None), spmd_axis_name='i')(xs, y)

    with config.disable_vmap_shmap_error():
      _ = jax.vmap(f, in_axes=(0, None), spmd_axis_name='i')(xs, y)

  def test_in_spec_none_hashability(self):
    mesh = jtu.create_mesh((2,), ('i',))

    class A:
      def __hash__(self):
        raise Exception

    @partial(shard_map, mesh=mesh, in_specs=(None,), out_specs=())
    def f(a):
      return ()

    f(A())  # don't crash

  @parameterized.named_parameters(
      ('axis_name', True),
      ('no_axis_name', False),
  )
  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_explicit_vmap_grad_shmap(self, use_axis_name, mesh):
    np_inp = np.arange(6 * 24, dtype=np.float32).reshape(6, 24)
    arr = jax.device_put(np_inp, P('x', None))

    def g(x):
      self.assertEqual(x.aval.mat.varying, frozenset())
      self.assertEqual(x.aval.sharding.spec, P(None))
      x = jax.reshard(x, P('y'))
      if use_axis_name:
        out = jax.shard_map(jnp.cos, in_specs=P('y'), out_specs=P('y'),
                            axis_names={'y'})(x)
      else:
        out = jax.shard_map(jnp.cos, in_specs=P('y'), out_specs=P('y'))(x)
      self.assertEqual(out.aval.sharding.spec, P('y'))
      return out.sum()

    out = jax.jit(jax.vmap(jax.grad(g)))(arr)
    self.assertEqual(out.sharding, NamedSharding(mesh, P('x', None)))

  def test_get_check_rep(self):
    mesh = jtu.create_mesh((2, 2), ('x', 'y'))

    def f(x, reduce_along, use_jit):
      out_spec = P(*(n for n in ('x', 'y') if n not in reduce_along))

      @partial(shard_map, mesh=mesh, in_specs=P('x', 'y'), out_specs=out_spec)
      def g(x):
        result = lax.psum(x, axis_name=reduce_along)
        self.assertEqual(result.aval.mat.varying,
                         x.aval.mat.varying - set(reduce_along))
        return result
      if use_jit:
        return jax.jit(g)(x)
      else:
        return g(x)

    for use_jit in [True, False]:
      x = np.zeros((8, 8), dtype=np.float32)
      f(x, reduce_along=('y',), use_jit=use_jit)
      f(x, reduce_along=('x',), use_jit=use_jit)
      f(x, reduce_along=('x', 'y'), use_jit=use_jit)

  def test_pmin(self):
    mesh = jtu.create_mesh((4,), ('i',))
    x = jnp.arange(8., dtype=np.float32)
    y = shard_map(lambda x: jax.lax.pmin(x, 'i'),
                  mesh=mesh, in_specs=P('i'), out_specs=P())(x)  # don't crash
    self.assertArraysEqual(y, np.array([0, 1], dtype=np.float32))

  def test_pmax(self):
    mesh = jtu.create_mesh((4,), ('i',))
    x = jnp.arange(8., dtype=np.float32)
    y = shard_map(lambda x: jax.lax.pmax(x, 'i'),
                  mesh=mesh, in_specs=P('i'), out_specs=P())(x)  # don't crash
    self.assertArraysEqual(y, np.array([6, 7], dtype=np.float32))

  def test_pmax_vma_in_types(self):
    mesh = jtu.create_mesh((4,), ('i',))
    x = jnp.arange(8., dtype=np.float32)
    f = jax.jit(shard_map(lambda x: jax.lax.pmax(x, 'i'), mesh=mesh,
                          in_specs=P(), out_specs=P()))
    jaxpr = f.trace(x).jaxpr
    self.assertIn("pvary[axes=('i',)", str(jaxpr))
    f(x)  # doesn't crash

  @parameterized.named_parameters([
      ('max', jax.lax.reduce_max, jnp.max, jax.lax.pmax, UnreducedKind.max),
      ('min', jax.lax.reduce_min, jnp.min, jax.lax.pmin, UnreducedKind.min),
  ])
  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_unreduced_max_min_nested_shard_map_add_manual_axes(
      self, lax_op, jnp_op, p_op, u_kind, mesh
  ):
    arr = jax.device_put(np.arange(16).reshape(4, 4), P('x', 'y'))
    u_spec = P(None, unreduced={'y'}, unreduced_kind=u_kind)

    @jax.jit(in_shardings=u_spec, out_shardings=u_spec)
    def g(z):
      return z

    @jax.shard_map(in_specs=u_spec, out_specs=P(), axis_names={'y'})
    def inner(z):
      return p_op(z, 'y')

    @jax.jit
    @jax.shard_map(in_specs=P('x', None), out_specs=P('x'), axis_names={'x'})
    def f(x):
      u = lax_op(x, axes=(1,), out_sharding=u_spec)
      return inner(g(u))

    self.assertArraysEqual(f(arr), jnp_op(arr, axis=1))

  def test_mul_with_vma_in_types(self):
    mesh = jtu.create_mesh((2,), ('x',))
    x = np.arange(8.)

    def f(x):
      self.assertEqual(x.aval.mat.varying, frozenset({'x'}))
      out = x * 2
      self.assertEqual(out.aval.mat.varying, frozenset({'x'}))
      return out

    f = jax.jit(shard_map(f, mesh=mesh, in_specs=P('x'), out_specs=P('x')))
    jaxpr = f.trace(x).jaxpr
    self.assertIn("pvary[axes=('x',)", str(jaxpr))
    out = f(x)
    self.assertArraysEqual(out, x * 2)

    # TODO(yashkatariya): Enable grad test which requires adding psum_p support.
    # def g(x, y):
    #   return jnp.sum(f(x, y))
    # print(jax.jit(jax.grad(g)).trace(x, y).jaxpr)

  def test_all_gather_with_vma_in_types(self):
    mesh = jtu.create_mesh((2,), ('x',))
    x = np.arange(8.)

    def f(x):
      self.assertEqual(x.aval.mat.varying, frozenset())
      out = jax.lax.all_gather(x, 'x')
      self.assertEqual(out.aval.mat.varying, frozenset({'x'}))
      return out

    f = jax.jit(shard_map(f, mesh=mesh, in_specs=P(), out_specs=P('x')))
    jaxpr = f.trace(x).jaxpr
    self.assertIn("pvary[axes=('x',)", str(jaxpr))

    f(x)  # doesn't crash

  def test_rep_none_canonicalization(self):
    # https://github.com/jax-ml/jax/issues/26621
    self.skipTest('complex values fail under shardy')
    N = 8
    xs = jnp.ones((8, N), dtype=jnp.int32)
    variables = jax.random.normal(jax.random.key(1), (N, N), jnp.complex64)
    mesh = jtu.create_mesh((2,), ('i',))
    in_specs = (P(), P("i"),)
    out_specs = P("i")

    variables = jax.lax.with_sharding_constraint(variables, NamedSharding(mesh, P()))
    xs = jax.lax.with_sharding_constraint(xs, NamedSharding(mesh, P('i')))

    def fun(v, xs):
      # Commenting this single line below makes everything work
      v = jax.scipy.linalg.expm(v)
      v = v.sum()
      return v * xs.sum(axis=-1).astype(v.dtype)

    fun(variables, xs)
    fun_shard_map = shard_map(fun, mesh=mesh, in_specs=in_specs, out_specs=out_specs)
    fun_shard_map(variables, xs)  # don't crash

  def test_rep_none_canonicalization_again(self):
    # https://github.com/jax-ml/jax/issues/24762
    mesh = jtu.create_mesh((2,), ('i',))
    def f(x):
      return jnp.insert(x, 0, 0)[None]
    f = shard_map(f, mesh=mesh, in_specs=P('i'), out_specs=P('i'))
    f(jnp.zeros(100))  # don't crash

  def test_custom_jvp_symbolic_zeros(self):
    # https://github.com/jax-ml/jax/issues/26763
    mesh = jtu.create_mesh((4,), ('i',))
    @jax.custom_jvp
    def f(a: jax.Array, b: jax.Array) -> jax.Array:
      return a + b

    @partial(f.defjvp, symbolic_zeros=True)
    def f_jvp(primals, tangents):
      a, b = primals
      a_dot, b_dot = tangents
      y = f(a, b)
      y_dot = jnp.zeros_like(y)
      if not isinstance(a_dot, SymbolicZero):
        y_dot += a_dot
      if not isinstance(b_dot, SymbolicZero):
        y_dot += b_dot
      return y, y_dot
    x = jax.random.normal(jax.random.key(0), (jax.device_count(), 20))
    A = jax.random.normal(jax.random.key(1), (jax.device_count(), 20))

    g = shard_map(f, mesh=mesh, in_specs=P('i'), out_specs=P('i'))
    jax.jvp(lambda x: g(x, A), (x,), (x,))  # don't crash

  def test_cond_pvary_errors(self):
    mesh = jtu.create_mesh((1, 1), ('x', 'y'))
    def f(x, y):
      def true_fn(x, y):
        return x
      def false_fun(x, y):
        return y
      return jax.lax.cond(True, true_fn, false_fun, x, y)
    x = jnp.arange(4.)
    with self.assertRaisesRegex(
        TypeError,
        r"applying `jax.lax.pcast\(..., \('y',\).*to the output of true_fun"):
      shard_map(f, mesh=mesh, in_specs=(P('x'), P('y')), out_specs=P(('x', 'y')))(x, x)

  def test_cond_pvary_errors_pytree(self):
    mesh = jtu.create_mesh((1, 1), ('x', 'y'))

    def f(x, y):
      def true_fn(x, y):
        return x, y
      def false_fun(x, y):
        return y, x
      return jax.lax.cond(True, true_fn, false_fun, x, y)
    x = jnp.arange(4.)
    with self.assertRaisesRegex(
        TypeError,
        r"applying `jax.lax.pcast\(..., \('y',\).*to the output of true_fun"):
      shard_map(f, mesh=mesh, in_specs=(P('x'), P('y')), out_specs=P(('x', 'y')))(x, x)

  def test_cond_pvary_errors_subset(self):
    mesh = jtu.create_mesh((1, 1), ('x', 'y'))

    def f(x, y):
      return jax.lax.cond(True, lambda x, y: x, lambda x, y: y, x, y)
    x = jnp.arange(4.)
    with self.assertRaisesRegex(
        TypeError,
        r"This might be fixed by applying `jax.lax.pcast\(..., \('y',\), "
        r"to='varying'\)` to the output of true_fun\."):
      shard_map(f, mesh=mesh, in_specs=(P('x'), P(('x', 'y'))),
                out_specs=P(('x', 'y')))(x, x)

  def test_scan_pvary_errors(self):
    mesh = jtu.create_mesh((1, 1), ('i', 'j'))
    x = jnp.arange(3.)
    y = jnp.arange(3.)

    @partial(shard_map, mesh=mesh, in_specs=(P('i'), P()), out_specs=P('i'))
    def f(x, y):
      def body(carry, _):
        c1, c2 = carry
        return (c2, c1), ()  # swap the carry
      (x_, y_), _ = jax.lax.scan(body, (x, y), (), length=2)
      return x_, y_

    with self.assertRaisesRegex(
        TypeError,
        r"This might be fixed by applying `jax.lax.pcast\(..., \('i',\).*to"
        r' the initial'):
      f(x, y)

    @partial(shard_map, mesh=mesh, in_specs=(P('i'), P()), out_specs=P('i'))
    def g(x, y):
      def body(carry, _):
        c1, c2 = carry
        return (c2, c1), ()
      y = jax.lax.pcast(y, 'i', to='varying')  # fix the issue
      (x_, y_), _ = jax.lax.scan(body, (x, y), (), length=2)
      return x_, y_

    g(x, y)  # doesn't crash

  def test_scan_pvary_errors2(self):
    mesh = jtu.create_mesh((1, 1), ('i', 'j'))
    x = jnp.arange(3.)
    y = jnp.arange(3.)
    z = jnp.arange(3.)

    @partial(shard_map, mesh=mesh, in_specs=(P('i'), P(), P(('i', 'j'))), out_specs=P(('i', 'j')))
    def f(x, y, z):
      def body(carry, _):
        c1, c2, c3 = carry
        return (c3, c1, c2), ()  # swap the carry
      carry, _ = jax.lax.scan(body, (x, y, z), (), length=2)
      return carry

    with self.assertRaisesRegex(
        TypeError,
        r'This might be fixed by:\n  \* applying `jax.lax.pcast\(...,'
        r" \('j',\)"):
      f(x, y, z)

    @partial(shard_map, mesh=mesh, in_specs=(P('i'), P(), P(('i', 'j'))), out_specs=P(('i', 'j')))
    def g(x, y, z):
      def body(carry, _):
        c1, c2, c3 = carry
        return (c3, c1, c2), ()  # swap the carry

      x = jax.lax.pcast(x, 'j', to='varying')  # fix the issue
      y = jax.lax.pcast(y, ('i', 'j'), to='varying')
      carry, _ = jax.lax.scan(body, (x, y, z), (), length=2)
      return carry

    g(x, y, z)  # doesn't crash

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_shmap_full_manual_context_explicit(self, mesh):
    np_inp = np.arange(16).reshape(8, 2)
    arr = jax.device_put(np_inp, P('x', 'y'))

    @partial(jax.shard_map, out_specs=P('x', 'y'))
    def f(x):
      self.assertEqual(get_abstract_mesh().manual_axes, ('x', 'y'))
      self.assertEqual(x.aval.mat.varying, {'x', 'y'})
      out = x * 2
      self.assertEqual(out.aval.mat.varying, {'x', 'y'})
      return out

    out = f(arr)
    self.assertArraysEqual(out, np_inp * 2)
    self.assertEqual(out.sharding, NamedSharding(mesh, P('x', 'y')))
    jax.jit(f)(arr)  # doesn't crash

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_ppermute_different_axis_order_error(self, mesh):
    inp = jax.device_put(jnp.arange(4), P(('y', 'x')))

    @jax.jit
    @shard_map(mesh=mesh, in_specs=P(('y', 'x')), out_specs=P(('y', 'x')))
    def f(x):
      perm = [(0, 1), (1, 2), (2, 3), (3, 0)]
      return lax.ppermute(x, axis_name=('y', 'x'), perm=perm)

    with self.assertRaisesRegex(
        RuntimeError, "Make sure that the axis_name passed to jax.lax.ppermute"):
      f(inp)

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_shmap_partial_manual_explicit(self, mesh):
    np_inp = np.arange(16).reshape(8, 2)
    arr = jax.device_put(np_inp, P('x', 'y'))

    @jax.jit
    @partial(jax.shard_map, axis_names=frozenset('x'), out_specs=P('x'))
    def f(x):
      self.assertEqual(get_abstract_mesh().manual_axes, ('x',))
      self.assertEqual(get_abstract_mesh().explicit_axes, ('y',))
      self.assertEqual(x.aval.sharding.spec, P(None, 'y'))
      self.assertEqual(x.aval.mat.varying, {'x'})
      out = x * 2
      self.assertEqual(out.aval.sharding.spec, P(None, 'y'))
      self.assertEqual(out.aval.mat.varying, {'x'})
      return out

    out = f(arr)
    lowered_text = f.lower(arr).as_text()
    self.assertIn('[{"x"}, {"y"}]', lowered_text)
    self.assertArraysEqual(out, np_inp * 2)
    self.assertEqual(out.sharding, NamedSharding(mesh, P('x', 'y')))

  @jtu.with_explicit_mesh((2, 2, 2), ('x', 'y', 'z'))
  def test_partial_manual_explicit_nested(self, mesh):
    np_inp = np.arange(128).reshape(8, 4, 4)
    arr = jax.device_put(np_inp, P('x', 'y', 'z'))

    @jax.shard_map(in_specs=P(None, None, 'z'), out_specs=P(None, None, 'z'))
    def h(x):
      self.assertEqual(x.aval.sharding.spec, P(None, None, None))
      self.assertEqual(x.aval.mat.varying, {'x', 'y', 'z'})
      out = jnp.cos(x)
      self.assertEqual(out.aval.sharding.spec, P(None, None, None))
      self.assertEqual(out.aval.mat.varying, {'x', 'y', 'z'})
      return out

    @jax.shard_map(in_specs=P(None, 'y'), out_specs=P(None, 'y'), axis_names={'y'})
    def g(x):
      self.assertEqual(x.aval.sharding.spec, P(None, None, 'z'))
      self.assertEqual(x.aval.mat.varying, {'x', 'y'})
      out = jnp.sin(x)
      self.assertEqual(out.aval.sharding.spec, P(None, None, 'z'))
      self.assertEqual(out.aval.mat.varying, {'x', 'y'})
      out2 = h(out)
      self.assertEqual(out2.aval.sharding.spec, P(None, None, 'z'))
      self.assertEqual(out2.aval.mat.varying, {'x', 'y'})
      return out2

    @jax.jit
    @partial(jax.shard_map, out_specs=P('x'), axis_names={'x'})
    def f(x):
      self.assertEqual(x.aval.sharding.spec, P(None, 'y', 'z'))
      self.assertEqual(x.aval.mat.varying, {'x'})
      out = x * 2
      self.assertEqual(out.aval.sharding.spec, P(None, 'y', 'z'))
      self.assertEqual(out.aval.mat.varying, {'x'})
      out2 = g(x)
      self.assertEqual(out2.aval.sharding.spec, P(None, 'y', 'z'))
      self.assertEqual(out2.aval.mat.varying, {'x'})
      return out2

    out = f(arr)
    self.assertEqual(out.sharding, NamedSharding(mesh, P('x', 'y', 'z')))

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'), axis_types=(AxisType.Auto,) * 2)
  def test_shmap_full_manual_context_auto(self, mesh):
    np_inp = np.arange(16).reshape(8, 2)
    arr = jax.device_put(np_inp, P('x', 'y'))

    @partial(jax.shard_map, in_specs=P('x', 'y'), out_specs=P('x', 'y'))
    def f(x):
      self.assertEqual(get_abstract_mesh().manual_axes, ('x', 'y'))
      self.assertEqual(x.aval.mat.varying, {'x', 'y'})
      out = x * 2
      self.assertEqual(out.aval.mat.varying, {'x', 'y'})
      return out

    out = f(arr)
    self.assertArraysEqual(out, np_inp * 2)
    self.assertEqual(out.sharding, NamedSharding(mesh, P('x', 'y')))
    jax.jit(f)(arr)  # doesn't crash

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'), axis_types=(AxisType.Auto,) * 2)
  def test_shmap_partial_manual_auto(self, mesh):
    np_inp = np.arange(16).reshape(8, 2)
    arr = jax.device_put(np_inp, P('x', 'y'))

    @partial(jax.shard_map, axis_names=frozenset('x'), in_specs=P('x'),
             out_specs=P('x'))
    def f(x):
      self.assertEqual(get_abstract_mesh().manual_axes, ('x',))
      self.assertEqual(get_abstract_mesh().auto_axes, ('y',))
      self.assertEqual(x.aval.mat.varying, {'x'})
      out = x * 2
      self.assertEqual(out.aval.mat.varying, {'x'})
      return out

    out = jax.jit(f)(arr)
    self.assertArraysEqual(out, np_inp * 2)

  def test_no_mesh_context_error(self):
    with self.assertRaisesRegex(ValueError, "The context mesh cannot be empty"):
      jax.shard_map(lambda x: x, in_specs=P(), out_specs=P())(np.arange(8))

  def test_pvary_in_shmap_of_grad(self):
    mesh = jtu.create_mesh((2,), 'x')

    def g(x):
      return jnp.mean(x ** 2)

    def f(x):
      val, grad =  jax.value_and_grad(g)(x)
      return (jnp.atleast_1d(val), jnp.atleast_1d(grad))

    jax.shard_map(f, mesh=mesh, in_specs=P('x'), out_specs=P('x')
                  )(jnp.ones(2,))  # doesn't crash

  @jtu.with_explicit_mesh((2,), ('data',))
  def test_jnp_histogram(self, mesh):
    x = jax.device_put(np.arange(8 * 4 * 2).reshape(8, 4, 2), P('data'))

    def f(x, bin_edges):
      hist, _ = jax.vmap(lambda q: jnp.histogram(q, bins=bin_edges))(x)
      return hist

    bin_edges = jnp.histogram_bin_edges(x, bins=100)
    g = jax.shard_map(f, in_specs=(P('data'), P()), out_specs=P('data'))
    g(x, bin_edges)  # doesn't crash
    jax.jit(g)(x, bin_edges)  # doesn't crash

  def test_shmap_linearize_and_linearize_transpose_error(self):
    mesh = jtu.create_mesh((2,), ('x',))

    def f(x):
      return jnp.mean(x ** 2)

    def m(p, t):
      out_p, fwd = jax.linearize(f, p)
      out_t = fwd(t)
      bwd = jax.linear_transpose(fwd, p)
      return bwd(out_t)

    with self.assertRaisesRegex(
        ValueError,
        r"applying `jax.lax.pcast\(..., \('x',\).*to the primal value passed"):
      shard_map(partial(m, jnp.array([1.])), mesh=mesh, in_specs=P('x'),
                out_specs=P('x'))(jnp.ones((2,)))  # doesn't crash

    def m2(p, t):
      p = jax.lax.pcast(p, 'x', to='varying')  # fixes the issue
      out_p, fwd = jax.linearize(f, p)
      out_t = fwd(t)
      bwd = jax.linear_transpose(fwd, p)
      return bwd(out_t)

    shard_map(partial(m2, jnp.array([1.])), mesh=mesh, in_specs=P('x'),
              out_specs=P('x'))(jnp.ones((2,)))  # doesn't crash

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'), axis_types=(AxisType.Auto,) * 2)
  def test_argmax_pvary(self, mesh):
    @jax.shard_map(in_specs=P('x', 'y'), out_specs=P('x', 'y'))
    def argmax_impl(x):
      y = x.argmax(axis=-1, keepdims=1)
      return y

    argmax_impl(jax.random.normal(jax.random.key(0), (1024, 1024)))  # doesn't crash

  @parameterized.parameters([False, True])
  def test_smap(self, jit):
    mesh = jtu.create_mesh((2, 2, 2), ('x', 'y', 'z'))
    np_inp = np.arange(32.).reshape(4, 8)
    arr = jax.device_put(np_inp, NamedSharding(mesh, P('x', 'y')))

    def g(x):
      self.assertEqual(get_abstract_mesh().manual_axes, ('x', 'y'))
      self.assertEqual(get_abstract_mesh().auto_axes, ('z',))
      self.assertEqual(x.aval.mat.varying, {'x', 'y'})
      out = x * x
      self.assertEqual(out.aval.mat.varying, {'x', 'y'})
      return out

    def h(x):
      self.assertEqual(get_abstract_mesh().manual_axes, ('x',))
      self.assertEqual(get_abstract_mesh().auto_axes, ('y', 'z'))
      self.assertEqual(x.aval.mat.varying, {'x'})
      out = jax.smap(g, in_axes=0, out_axes=0, axis_name='y')(x)
      self.assertEqual(out.aval.mat.varying, {'x'})
      return out

    def f(x):
      return jax.smap(h, in_axes=0, out_axes=0, axis_name='x')(x)

    if jit:
      f = jax.jit(f)

    with jax.set_mesh(mesh):
      out = f(arr)
      self.assertArraysEqual(out, np_inp * np_inp)

  @parameterized.parameters([False, True])
  @jtu.with_explicit_mesh((2, 2, 2), ('x', 'y', 'z'))
  def test_smap_explicit(self, jit, mesh):
    np_inp = np.arange(32.).reshape(4, 8)
    arr = jax.device_put(np_inp, P('x', 'y'))

    def g(x):
      self.assertEqual(get_abstract_mesh().manual_axes, ('x', 'y'))
      self.assertEqual(get_abstract_mesh().explicit_axes, ('z',))
      self.assertEqual(x.aval.mat.varying, {'x', 'y'})
      out = x * x
      self.assertEqual(out.aval.mat.varying, {'x', 'y'})
      return out

    def h(x):
      self.assertEqual(get_abstract_mesh().manual_axes, ('x',))
      self.assertEqual(get_abstract_mesh().explicit_axes, ('y', 'z'))
      self.assertEqual(x.aval.mat.varying, {'x'})
      out = jax.smap(g, in_axes=1, out_axes=1, axis_name='y')(x)
      self.assertEqual(out.aval.mat.varying, {'x'})
      return out

    def f(x):
      return jax.smap(h, out_axes=0, axis_name='x')(x)

    if jit:
      f = jax.jit(f)

    out = f(arr)
    self.assertArraysEqual(out, np_inp * np_inp)

  @parameterized.parameters([False, True])
  @jtu.with_explicit_mesh((2,), ('x',), axis_types=(AxisType.Auto,))
  def test_smap_replicated(self, jit, mesh):
    @jax.smap(in_axes=None, out_axes=None, axis_name='x')
    def f(x):
      return x * 2
    out = f(np.arange(8))
    self.assertArraysEqual(out, np.arange(8) * 2)
    self.assertEqual(out.sharding, NamedSharding(mesh, P()))

  @parameterized.parameters([False, True])
  @jtu.with_explicit_mesh((2,), ('data',), axis_types=(AxisType.Auto,))
  def test_smap_replicated_sharded(self, jit, mesh):
    @jax.smap(in_axes=(None, 0), out_axes=(None, 0), axis_name='data')
    def f(x, y):
      return x * 2, y * 2

    out1, out2 = f(np.arange(8), np.arange(8))
    self.assertArraysEqual(out1, np.arange(8) * 2)
    self.assertEqual(out1.sharding, NamedSharding(mesh, P()))
    self.assertArraysEqual(out2, np.arange(8) * 2)
    self.assertEqual(out2.sharding, NamedSharding(mesh, P('data')))

    @jax.smap(in_axes=(None, 0), out_axes=0, axis_name='data')
    def g(x, y):
      return x + y

    out = g(np.arange(4), np.arange(8))
    self.assertEqual(out.sharding, NamedSharding(mesh, P('data')))

  @parameterized.parameters([False, True])
  @jtu.with_explicit_mesh((2,), ('x',), axis_types=(AxisType.Auto,))
  def test_smap_auto_error(self, jit, mesh):
    with self.assertRaisesRegex(TypeError, "in_axes was not specified"):
      jax.smap(lambda x: x * 2, out_axes=0, axis_name='x')(np.arange(4))

  @parameterized.parameters([False, True])
  @jtu.with_explicit_mesh((2, 2), ('x', 'y'),
                          axis_types=(AxisType.Explicit, AxisType.Auto))
  def test_smap_auto_explicit(self, jit, mesh):
    def f(x):
      self.assertEqual(x.aval.mat.varying, {'x'})
      return x * 2

    arr = jax.device_put(np.arange(4), P('x'))
    g = jax.smap(f, out_axes=0, axis_name='x')
    if jit:
      g = jax.jit(g)
    out = g(arr)
    self.assertArraysEqual(out, np.arange(4) * 2)
    self.assertEqual(out.sharding, NamedSharding(mesh, P('x')))

    def g(x):
      self.assertEqual(x.aval.mat.varying, {'y'})
      return x * 2

    arr = jax.device_put(np.arange(4), P('y'))
    g = jax.smap(g, in_axes=0, out_axes=0, axis_name='y')
    if jit:
      g = jax.jit(g)
    out = g(arr)
    self.assertArraysEqual(out, np.arange(4) * 2)
    self.assertEqual(out.sharding, NamedSharding(mesh, P('y')))

  @config.remove_size_one_mesh_axis_from_type(True)
  @jtu.with_explicit_mesh((1,), 'x')
  def test_pvary_no_op_one_sized_mesh_axis(self, mesh):
    @jax.jit
    def f(x):
      return jax.lax.pcast(x, 'x', to='varying')

    jaxpr = f.trace(jnp.arange(8)).jaxpr
    self.assertNotIn('pvary', str(jaxpr))

  @jtu.with_explicit_mesh((2,), 'x')
  def test_eager_reduced_out(self, mesh):
    arr = jax.device_put(np.arange(8.), P('x'))

    @shard_map(out_specs=P(reduced={'x'}))
    def f(x):
      return jax.lax.all_gather(x, 'x', tiled=True, to='reduced')

    out = f(arr)
    self.assertEqual(out.sharding, NamedSharding(mesh, P(reduced={'x'})))
    self.assertArraysEqual(out, np.arange(8.))

    out_g = jax.grad(lambda x: f(x).sum())(arr)
    self.assertEqual(out_g.sharding, NamedSharding(mesh, P('x')))
    self.assertArraysEqual(out_g, jnp.ones((8,)))

  @jtu.with_explicit_mesh((2,), 'x')
  def test_eager_reduced_in(self, mesh):
    arr = jax.device_put(np.arange(8.), P(reduced={'x'}))

    @shard_map(out_specs=P('x'))
    def f(x):
      return jax.lax.pcast(x, 'x', to='varying')

    out = f(arr)
    self.assertEqual(out.sharding, NamedSharding(mesh, P('x')))
    self.assertArraysEqual(out, np.concat([np.arange(8.), np.arange(8.)]))

    out_g = jax.grad(lambda x: f(x).sum())(arr)
    self.assertEqual(out_g.sharding, NamedSharding(mesh, P(None, unreduced={'x'})))
    expected_g = jax.jit(jax.grad(lambda x: jax.jit(f)(x).sum()))(arr)
    self.assertArraysEqual(jax.reshard(out_g, P()), jax.reshard(expected_g, P()))

  @jtu.with_explicit_mesh((2,), 'x')
  def test_eager_unreduced_out(self, mesh):
    arr = jax.device_put(np.arange(8.), P('x'))

    @shard_map(out_specs=P(unreduced={'x'}))
    def f(x):
      return jax.lax.pcast(x, 'x', to='unreduced')

    out = f(arr)
    self.assertEqual(out.sharding, NamedSharding(mesh, P(unreduced={'x'})))
    self.assertArraysEqual(jax.reshard(out, P()), np.arange(4.) + np.arange(4., 8.))

    out_g = jax.grad(lambda x: f(x).sum())(arr)
    self.assertEqual(out_g.sharding, NamedSharding(mesh, P('x')))
    expected_g = jax.jit(jax.grad(lambda x: jax.jit(f)(x).sum()))(arr)
    self.assertArraysEqual(out_g, expected_g)

    @shard_map(out_specs=P(unreduced={'x'}))
    def g(x):
      out = jax.lax.pcast(x, 'x', to='unreduced')
      return jnp.sin(out)

    with self.assertRaisesRegex(
        core.ShardingTypeError, "sin is a non-linear operation"):
      g(arr)

  @jtu.with_explicit_mesh((2,), 'x')
  def test_eager_unreduced_in(self, mesh):
    arr = jax.reshard(jnp.arange(8.), P(unreduced={'x'}))

    @shard_map(out_specs=P('x'))
    def f(x):
      return jax.lax.psum_scatter(x, 'x', tiled=True)

    out = f(arr)
    self.assertEqual(out.sharding, NamedSharding(mesh, P('x')))
    self.assertArraysEqual(out, np.arange(8.))

    out_g = jax.grad(lambda x: f(x).sum())(arr)
    self.assertEqual(out_g.sharding, NamedSharding(mesh, P(None, reduced={'x'})))
    self.assertArraysEqual(out_g, jnp.ones((8,)))

  @jtu.with_explicit_mesh((2,), 'x')
  def test_ppermute_zip_error(self, mesh):
    arr = jax.device_put(np.arange(8), P('x'))
    perm = unsafe_zip([0, 1], [1, 0])

    @jax.shard_map(out_specs=P('x'))
    def f(x):
      return jax.lax.ppermute(x, 'x', perm)

    with self.assertRaisesRegex(
        TypeError, "`perm` passed to `jax.lax.ppermute` must be a list"):
      f(arr)

  @parameterized.parameters([False, True])
  @jtu.with_explicit_mesh((2, 2), ('x', 'y'),
                          axis_types=(AxisType.Explicit, AxisType.Auto))
  def test_smap_auto_explicit_nest(self, jit, mesh):
    def g(b):
      self.assertEqual(b.aval.mat.varying, {'x', 'y'})
      return jnp.sin(b)

    def f(a):
      self.assertEqual(a.aval.mat.varying, {'y'})
      b = a * 2
      b = jax.reshard(b, P(None, 'x'))
      return jax.smap(g, in_axes=1, out_axes=1, axis_name='x')(b)

    arr = jax.device_put(np.arange(16).reshape(8, 2), P('y'))
    h = jax.smap(f, in_axes=0, out_axes=0, axis_name='y')
    if jit:
      h = jax.jit(h)
    h(arr)  # doesn't crash

  @parameterized.parameters([False, True])
  @jtu.with_explicit_mesh((2, 2), ('x', 'y'),
                          axis_types=(AxisType.Explicit, AxisType.Auto))
  def test_smap_auto_explicit_nest_inner_none(self, jit, mesh):
    def g(b):
      self.assertEqual(b.aval.mat.varying, {'y'})
      return jnp.sin(b)

    def f(a):
      self.assertEqual(a.aval.mat.varying, {'y'})
      b = a * 2
      # Going manual over explicit axis `x` but in_axes is Infer and since
      # input has no sharding, it will default to None.
      return jax.smap(g, out_axes=1, axis_name='x')(b)

    arr = jax.device_put(np.arange(16).reshape(8, 2), P('y'))
    h = jax.smap(f, in_axes=0, out_axes=0, axis_name='y')
    if jit:
      h = jax.jit(h)
    h(arr)  # doesn't crash

  @parameterized.parameters([False, True])
  @jtu.with_explicit_mesh((2, 2), ('x', 'y'),
                          axis_types=(AxisType.Explicit, AxisType.Auto))
  def test_smap_auto_explicit_nest_mesh_call_time(self, jit, mesh):
    @jax.smap(in_axes=1, out_axes=1, axis_name='x')
    def g(b):
      return jnp.sin(b)

    @jax.smap(in_axes=0, out_axes=0, axis_name='y')
    def f(a):
      self.assertEqual(a.aval.mat.varying, {'y'})
      b = a * 2
      b = jax.reshard(b, P(None, 'x'))
      return g(b)

    if jit:
      f = jax.jit(f)

    arr = jax.device_put(np.arange(16).reshape(8, 2), P('y'))
    f(arr)  # doesn't crash

  @parameterized.parameters([False, True])
  @jtu.with_explicit_mesh((2, 2), ('x', 'y'),
                          axis_types=(AxisType.Auto, AxisType.Auto))
  def test_smap_nested_psum(self, jit, mesh):
    @jax.smap(axis_name='x', in_axes=0, out_axes=0)
    def f(x):
      x = jnp.sin(x)

      @jax.smap(axis_name='y', in_axes=0, out_axes=None)
      def g(x):
        self.assertEqual(jax.typeof(x).mat.varying, {'x', 'y'})
        x = jax.lax.psum(x, 'y')
        self.assertEqual(jax.typeof(x).mat.varying, {'x'})
        return x

      x = g(x)
      self.assertEqual(jax.typeof(x).mat.varying, {'x'})
      return x

    if jit:
      f = jax.jit(f)

    x = jnp.arange(4.)
    f(x)  # asserts in f

  @jtu.with_explicit_mesh((2,), 'x')
  def test_linalg_inv(self, mesh):
    key = jax.random.key(123)
    arr = jax.random.uniform(key, shape=(4,5,5), out_sharding=P('x'))

    @shard_map(out_specs=P('x'))
    def f(x):
      return jax.lax.map(jnp.linalg.inv, x)

    f(arr)  # doesn't crash

  @jtu.with_explicit_mesh((2,), 'x')
  def test_mutable_array_arg_aliased_error(self, mesh):
    x_ref = core.new_ref(jnp.zeros(4, 'float32', out_sharding=P('x')))

    @jax.jit
    def f(x_ref):
      shard_map(lambda a, b: None, in_specs=(P('x'), P('x')),
                out_specs=None)(x_ref, x_ref)

    with self.assertRaisesRegex(ValueError, "only one reference to a mutable"):
      f(x_ref)

  @jtu.with_explicit_mesh((2,), 'x')
  def test_mutable_array_arg_aliased_typecheck_error(self, mesh):
    a = core.new_ref(jnp.zeros(4, 'float32', out_sharding=P('x')))
    b = core.new_ref(jnp.zeros(4, 'float32', out_sharding=P('x')))

    def f(a, b):
      shard_map(lambda a, b: None, in_specs=(P('x'), P('x')),
                out_specs=None)(a, b)

    jaxpr = jax.make_jaxpr(f)(a, b).jaxpr
    eqn, = [e for e in jaxpr.eqns if e.primitive.name == 'shard_map']
    bad = jaxpr.replace(eqns=[eqn.replace(invars=[eqn.invars[0]] * 2)])
    with self.assertRaisesRegex(core.JaxprTypeError, "same Ref"):
      core.check_jaxpr(bad)

  @jtu.with_explicit_mesh((2,), 'x')
  def test_mutable_array_arg_basic(self, mesh):
    x_ref = core.new_ref(jnp.zeros(4, 'float32', out_sharding=P('x')))

    @jax.jit
    @shard_map(out_specs=None)
    def f(x_ref):
      x_ref[...] += jax.lax.axis_index('x').astype('float32')

    f(x_ref)

    self.assertAllClose(x_ref[...], jnp.array([0., 0., 1., 1.]),
                        check_dtypes=False)

  @jtu.with_explicit_mesh((2,), 'x')
  def test_mutable_array_internal_basic(self, mesh):
    x = jnp.arange(4, dtype='float32', out_sharding=P('x'))

    @jax.jit
    @shard_map(out_specs=P('x'))
    def f(x):
      x_ref = core.new_ref(jnp.zeros_like(x))
      x_ref[...] = x
      return x_ref[...]

    y = f(x)

    self.assertAllClose(y, x, check_dtypes=False)

  @parameterized.product(check_vma=[True, False], w_spec=[P('x'), P()])
  @jtu.with_explicit_mesh((2,), 'x')
  def test_vjp3_with_refs(self, check_vma, w_spec, mesh):
    def f(w, x):
      return shard_map(lambda w, x: jnp.sin(w).sum() * x,
                       in_specs=(w_spec, P('x')), out_specs=P('x'),
                       check_vma=check_vma)(w, x).sum()

    w = jax.device_put(jnp.arange(4.), w_spec)
    x = jax.device_put(jnp.arange(4.) + 1., P('x'))
    w_bar, x_bar = jax.grad(f, argnums=(0, 1))(w, x)

    def run(w, x):
      _, f_vjp = jax.vjp(f, w, x)
      w_ref = jax.new_ref(jnp.zeros_like(w))
      _, x_bar = f_vjp.with_refs(w_ref, jax.ad.GradValue())(1.)
      return jax.freeze(w_ref), x_bar

    if check_vma or w_spec == P('x'):
      with self.assertRaisesRegex(NotImplementedError, "Eager shard_map"):
        run(w, x)
      w_bar_, x_bar_ = jax.jit(run)(w, x)
      self.assertAllClose(w_bar_, w_bar)
      self.assertAllClose(x_bar_, x_bar)
      jaxpr = jax.make_jaxpr(run)(w, x).jaxpr
      bwd = [e for e in jaxpr.eqns if e.primitive.name == 'shard_map'][-1]
      self.assertIn('+=', str(bwd.params['jaxpr']))
      self.assertLen(bwd.outvars, 1)
    else:
      with self.assertRaisesRegex(NotImplementedError, "check_vma=False"):
        jax.jit(run)(w, x)

    def run2(w, x):
      _, f_vjp = jax.vjp(f, w, x)
      _, x_bar = f_vjp.with_refs(jax.ad.DontWant(), jax.ad.GradValue())(1.)
      return x_bar

    for run_ in [run2, jax.jit(run2)]:
      self.assertAllClose(run_(w, x), x_bar)

    jaxpr = jax.make_jaxpr(run2)(w, x).jaxpr
    bwd = [e for e in jaxpr.eqns if e.primitive.name == 'shard_map'][-1]
    self.assertLen(bwd.outvars, 1)

  @parameterized.parameters([(True, P('x')), (True, P()), (False, P('x'))])
  @jtu.with_explicit_mesh((2,), 'x')
  def test_grad_mutable_array_arg(self, check_vma, r_spec, mesh):
    @jax.jit
    def f(x):
      r = core.new_ref(jax.reshard(jnp.cos(x), r_spec))

      @shard_map(in_specs=(P('x'), r_spec), out_specs=None,
                 check_vma=check_vma)
      def g(x, r):
        s = jax.lax.psum(jnp.sin(x).sum(), 'x')
        if check_vma and r_spec == P('x'):
          s = jax.lax.pcast(s, 'x', to='varying')
        r[...] = r[...] * s

      g(x, r)
      return (r[...] ** 2).sum()

    x = jax.device_put(jnp.arange(4.) / 4, P('x'))
    x_bar = jax.grad(f)(x)
    e = lambda i: jax.device_put(jnp.eye(4)[i], P('x'))
    expected = jnp.stack([jax.jvp(f, (x,), (e(i),))[1] for i in range(4)])
    self.assertAllClose(x_bar, expected, check_dtypes=False)

    _, f_vjp = jax.vjp(f, x)
    x_ref = core.new_ref(jnp.zeros_like(x))
    f_vjp.with_refs(x_ref)(1.)
    self.assertAllClose(x_ref[...], expected, check_dtypes=False)

  @jtu.with_explicit_mesh((2,), 'x')
  def test_grad_mutable_array_arg_unmentioned_no_check_vma(self, mesh):
    @jax.jit
    def f(x):
      r = core.new_ref(jnp.zeros(()))

      @shard_map(in_specs=(P('x'), P()), out_specs=None, check_vma=False)
      def g(x, r):
        r[...] = r[...] + jax.lax.psum(x.sum(), 'x')

      g(x, r)
      return r[...]

    x = jax.device_put(jnp.arange(4.), P('x'))
    with self.assertRaises(NotImplementedError):
      jax.grad(f)(x)

  @parameterized.parameters(['same_arg', 'same_ref', 'different_specs'])
  def test_vjp3_with_refs_aliased_args(self, case):
    mesh = jtu.create_mesh((2,), 'x')
    w = jnp.arange(4.) + 1.
    if case == 'different_specs':
      in_specs, body = (P('x'), P()), lambda a, b: a * b.sum()
    else:
      in_specs, body = (P('x'), P('x')), lambda a, b: a * b
    g = shard_map(body, mesh=mesh, in_specs=in_specs, out_specs=P('x'))
    if case == 'same_ref':  # with_refs(r, r)
      f = lambda a, b: g(a, b).sum()
      args, refs = (w, 2 * w), lambda r: (r, r)
    else:  # one array passed as both arguments
      f = lambda a: g(a, a).sum()
      args, refs = (w,), lambda r: (r,)
    expected = sum(jax.grad(f, argnums=tuple(range(len(args))))(*args))

    @jax.jit
    def run(*args):
      _, f_vjp = jax.vjp(f, *args)
      r = jax.new_ref(jnp.zeros_like(args[0]))
      f_vjp.with_refs(*refs(r))(1.)
      return jax.freeze(r)

    if case == 'different_specs':
      with self.assertRaisesRegex(NotImplementedError, "different in_specs"):
        run(*args)
    else:
      self.assertAllClose(run(*args), expected)

  @jtu.with_explicit_mesh((2,), 'x')
  def test_eager_mutable_array_arg_error(self, mesh):
    @shard_map(in_specs=(P('x'), P('x')), out_specs=None)
    def g(x, r):
      r[...] += jnp.sin(x)

    x = jax.device_put(jnp.arange(4.), P('x'))
    with self.assertRaisesRegex(NotImplementedError, "Eager shard_map"):
      g(x, core.new_ref(jnp.zeros_like(x)))

  def test_random_beta_vma(self):
    mesh = jtu.create_mesh((2,), 'dp')

    rng = jax.random.key(42)
    f = shard_map(
        lambda x, y, z: jax.random.beta(jax.lax.pcast(x, ('dp',), to='varying'),
                                        y, z),
        mesh=mesh, in_specs=(P(), P('dp'), P('dp')), out_specs=P('dp'))
    res = f(rng, jnp.ones((64, 1)), jnp.ones((64, 1)))
    # explicit key resuse.
    a, b = res.reshape(2, 32)
    self.assertAllClose(a, b) # Key reuse.

    # Also works without key-reuse:
    rng = jax.random.key(42)
    f = shard_map(lambda x, y, z: jax.random.beta(x[0], y, z), mesh=mesh,
                  in_specs=(P('dp'), P('dp'), P('dp')), out_specs=P('dp'))
    f(jax.random.split(rng, 2), jnp.ones((64, 1)), jnp.ones((64, 1)))  # doesn't crash

    rng = jax.random.key(42)
    f = shard_map(lambda x, y, z: jax.random.beta(x[0], y, z), mesh=mesh,
                  in_specs=(P('dp'), P(), P()), out_specs=P('dp'))
    f(jax.random.split(rng, 2), jnp.ones((64, 1)), jnp.ones((64, 1)))  # doesn't crash

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_pcast_to_unreduced(self, mesh):
    arr1 = jax.device_put(np.arange(8).reshape(4, 2), P('x', 'y'))
    arr2 = jax.device_put(np.arange(8).reshape(2, 4), P('y', None))

    @jax.jit
    @jax.shard_map(out_specs=P('x', unreduced={'y'}))
    def f(x, y):
      z = jnp.dot(x, y)
      return jax.lax.pcast(z, 'y', to='unreduced')
    f(arr1, arr2)  # doesn't crash

    @jax.jit
    @jax.shard_map(out_specs=P('x', unreduced={'y'}))
    def f(x, y):
      z = jnp.dot(x, y)
      a = jax.lax.pcast(z, 'y', to='unreduced')
      return jax.lax.pcast(a, ('x', 'y'), to='reduced')

    with self.assertRaisesRegex(
        ValueError, "jax.lax.pcast can only accept axis_name which"):
      f(arr1, arr2)

  @parameterized.parameters(
      (P('x'), {'x'}, P(None, 'y')),
      (P(None, 'y'), {'y'}, P('x', None)),
  )
  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_partial_manual_explicit_shmap(self, out_spec, axis_name, aval_spec,
                                         mesh):
    @jax.shard_map(out_specs=out_spec, axis_names=axis_name)
    def f(x):
      self.assertEqual(jax.typeof(x).sharding.spec, aval_spec)
      return x * 2

    arr = jax.device_put(np.arange(16).reshape(8, 2), P('x', 'y'))
    out = f(arr)
    out2 = jax.jit(f)(arr)
    self.assertEqual(out.sharding, out2.sharding)

  @jtu.with_explicit_mesh((1, 2, 2), ('x', 'y', 'z'))
  def test_axis_index_explicit_mesh_eager_shmap(self, mesh):
    def f():
      return jnp.array([jax.lax.axis_index(n) for n in mesh.axis_names])

    jax.shard_map(f, out_specs=P(mesh.axis_names))()  # doesn't crash
    jax.jit(jax.shard_map(f, out_specs=P(mesh.axis_names)))()  # doesn't crash

    jax.shard_map(f, out_specs=P(), check_vma=False)()  # doesn't crash
    jax.jit(jax.shard_map(f, out_specs=P(), check_vma=False))()  # doesn't crash

  @config.remove_size_one_mesh_axis_from_type(True)
  @jtu.with_explicit_mesh((2, 1), ('x', 'y'))
  def test_remove_one_sized_mesh_axis_from_vma(self, mesh):
    np_inp = np.arange(16).reshape(8, 2)
    arr = jax.device_put(np_inp, P('x', 'y'))

    @jax.jit
    @jax.shard_map(in_specs=P('x', 'y'), out_specs=P())
    def f(x):
      self.assertEqual(x.aval.mat.varying, {'x'})
      out = jax.lax.psum(x, 'x')
      self.assertEqual(out.aval.mat.varying, frozenset())
      return out

    out = f(arr)
    self.assertEqual(out.shape, (4, 2))
    self.assertEqual(out.sharding, NamedSharding(mesh, P(None, None)))
    self.assertArraysEqual(out, np_inp[:4, :] + np_inp[4:, :])

  @jtu.with_explicit_mesh((2,), ('x',))
  def test_varargs_error(self, mesh):
    @jax.shard_map(in_specs=jax.P('x'), out_specs=())
    def f(*foos, **kwargs):
      return ()

    with self.assertRaises(ValueError):  # not AssertionError
      f(jnp.arange(3.), jnp.arange(3.), jnp.arange(3.))

  @jtu.with_explicit_mesh((2,), 'x')
  def test_reduced_vary_automatically_inserted(self, mesh):
    arr1 = jax.device_put(np.arange(8.).reshape(4, 2), P('x', None))
    arr2 = jax.device_put(np.arange(12.).reshape(2, 6),
                          P(None, None, reduced={'x'}))

    @jax.jit
    @jax.shard_map(in_specs=(P('x', None), P(None, None, reduced={'x'})),
                   out_specs=P('x', None))
    def f(x, y):
      return jnp.dot(x, y)

    out = f(arr1, arr2)
    self.assertEqual(out.sharding, NamedSharding(mesh, P('x', None)))
    self.assertArraysEqual(out, arr1 @ arr2)

    def g(x, y):
      return f(x, y).sum()

    out1, out2 = jax.jit(jax.grad(g, argnums=(0, 1)))(arr1, arr2)
    self.assertEqual(out1.sharding, arr1.sharding)
    self.assertEqual(out2.sharding,
                     NamedSharding(mesh, P(None, None, unreduced={'x'})))

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_reduced_vary_automatically_inserted_psum(self, mesh):
    arr1 = jax.device_put(np.arange(8.).reshape(4, 2), P('x', 'y'))
    arr2 = jax.device_put(np.arange(12.).reshape(2, 6),
                          P('y', None, reduced={'x'}))

    @jax.jit
    @jax.shard_map(in_specs=(P('x', 'y'), P('y', None, reduced={'x'})),
                   out_specs=P('x', None))
    def f(x, y):
      self.assertEqual(x.mat.varying, {'x', 'y'})
      self.assertEqual(y.mat.varying, {'y'})
      self.assertEqual(y.aval.mat.reduced, {'x'})
      z = jnp.dot(x, y)
      self.assertEqual(z.mat.varying, {'x', 'y'})
      return jax.lax.psum(z, axis_name='y')

    out = f(arr1, arr2)
    self.assertEqual(out.sharding, NamedSharding(mesh, P('x', None)))
    self.assertArraysEqual(out, jnp.dot(arr1, arr2, out_sharding=P('x')))

    def g(x, y):
      return f(x, y).sum()

    out1, out2 = jax.jit(jax.grad(g, argnums=(0, 1)))(arr1, arr2)
    self.assertEqual(out1.sharding, arr1.sharding)
    self.assertEqual(out2.sharding,
                     NamedSharding(mesh, P('y', None, unreduced={'x'})))

  @config.numpy_dtype_promotion('standard')
  @jtu.with_explicit_mesh((2,), 'x')
  def test_astype_reduced_fwd_unreduced_bwd_shmap(self, mesh):
    inputs = jax.device_put(np.ones((32, 64), dtype=jnp.bfloat16), P('x', None))
    params = jax.device_put(np.ones((64, 64), dtype=jnp.float32),
                            P(None, None, reduced={'x'}))
    targets = jax.device_put(np.ones((32, 64), dtype=jnp.bfloat16), P('x', None))

    @jax.shard_map(in_specs=(P('x', None), P(None, None, reduced={'x'})),
                   out_specs=P('x', None))
    def dot(inputs, params):
      self.assertEqual(params.aval.mat.reduced, {'x'})
      params = params.astype(jnp.bfloat16)
      self.assertEqual(params.aval.mat.reduced, {'x'})
      return jnp.dot(inputs.astype(jnp.bfloat16), params)

    @jax.jit
    def loss_fn(inputs, params, targets):
      out = dot(inputs, params)
      return jnp.mean(jnp.sum((out - targets) ** 2, axis=-1))

    jax.jit(jax.grad(loss_fn, argnums=1))(inputs, params, targets)  # doesn't crash

  @jtu.with_explicit_mesh((2,), 'x')
  def test_transpose_unreduced_shmap(self, mesh):
    arr1 = jax.device_put(np.arange(8.).reshape(2, 4), P(reduced={'x'}))
    arr2 = jax.device_put(np.arange(12.).reshape(2, 6), P(None, 'x'))

    @jax.shard_map(out_specs=P(None, 'x'))
    def f(x, y):
      x_ = x.T
      return jnp.dot(x_, y)

    @jax.jit
    def g(x, y):
      return f(x, y).sum()

    out = g(arr1, arr2)
    self.assertEqual(out.sharding, NamedSharding(mesh, P()))
    self.assertArraysEqual(out, (arr1.T @ arr2).sum())

    out1, out2 = jax.jit(jax.grad(g, argnums=(0, 1)))(arr1, arr2)
    self.assertEqual(out1.sharding,
                     NamedSharding(mesh, P(None, None, unreduced={'x'})))
    self.assertEqual(out2.sharding, arr2.sharding)

  @parameterized.named_parameters(
      ('mul', jax.lax.mul),
      ('add', jax.lax.add),
  )
  @jtu.with_explicit_mesh((2,), 'x')
  def test_one_input_sharded_another_reduced_shmap(self, func, mesh):
    np1 = np.arange(16.)
    np2 = np.arange(8.)
    arr1 = jax.device_put(np1, P('x'))
    arr2 = jax.device_put(np2, P(None, reduced={'x'}))

    @jax.jit
    @jax.shard_map(out_specs=P())
    def f(x, y):
      z = func(x, y)
      return jax.lax.psum(z, 'x')

    out = f(arr1, arr2)
    self.assertEqual(out.sharding, NamedSharding(mesh, P(None)))
    with jax.set_mesh(empty_concrete_mesh):
      ex_out = np.sum([func(s.data, np2) for s in arr1.addressable_shards],
                      axis=0)
    self.assertArraysEqual(out, ex_out)

    @jax.jit
    def g(x, y):
      return f(x, y).sum()

    out1, out2 = jax.jit(jax.grad(g, argnums=(0, 1)))(arr1, arr2)
    self.assertEqual(out1.sharding, NamedSharding(mesh, P('x')))
    self.assertEqual(out2.sharding,
                     NamedSharding(mesh, P(None, unreduced={'x'})))

    arr3 = jax.device_put(np2, P(None))
    ex_out1, ex_out2 = jax.jit(jax.grad(g, argnums=(0, 1)))(arr1, arr3)
    self.assertArraysEqual(out1, ex_out1)
    self.assertArraysEqual(jax.reshard(out2, P()), ex_out2)

  @jtu.with_explicit_mesh((2,), 'x')
  def test_reduced_pcast_fwd_unreduced_bwd(self, mesh):
    np1 = np.arange(8.)
    arr = jax.device_put(np1, P(None, reduced={'x'}))

    @jax.jit
    @jax.shard_map(out_specs=P('x'))
    def f(x):
      return jax.lax.pcast(x, 'x', to='varying')

    out = f(arr)
    self.assertEqual(out.sharding, NamedSharding(mesh, P('x')))
    self.assertArraysEqual(out, np.concat([np1, np1], axis=0))

    @jax.jit
    def g(x):
      return f(x).sum()

    out = jax.jit(jax.grad(g))(arr)
    self.assertEqual(out.sharding, NamedSharding(mesh, P(None, unreduced={'x'})))

    arr2 = jax.device_put(np1, P(None))
    ex_out = jax.jit(jax.grad(g))(arr2)
    self.assertArraysEqual(jax.reshard(out, P()), ex_out)

  @parameterized.named_parameters(
      ('mul', jax.lax.mul),
      ('add', jax.lax.add),
  )
  @jtu.with_explicit_mesh((2,), 'x')
  def test_one_input_sharded_another_reduced_shmap_no_psum(self, func, mesh):
    np1 = np.arange(16.)
    np2 = np.arange(8.)
    arr1 = jax.device_put(np1, P('x'))
    arr2 = jax.device_put(np2, P(None, reduced={'x'}))

    @jax.jit
    @jax.shard_map(out_specs=P('x'))
    def f(x, y):
      z = func(x, y)
      return z

    out = f(arr1, arr2)
    self.assertEqual(out.sharding, NamedSharding(mesh, P('x')))
    with jax.set_mesh(empty_concrete_mesh):
      ex_out = [func(s.data, np2) for s in arr1.addressable_shards]
    for s, e in zip(out.addressable_shards, ex_out):
      self.assertArraysEqual(s.data, e)

    @jax.jit
    def g(x, y):
      return f(x, y).sum()

    out1, out2 = jax.jit(jax.grad(g, argnums=(0, 1)))(arr1, arr2)
    self.assertEqual(out1.sharding, NamedSharding(mesh, P('x')))
    self.assertEqual(out2.sharding,
                     NamedSharding(mesh, P(None, unreduced={'x'})))

    arr3 = jax.device_put(np2, P(None))
    ex_out1, ex_out2 = jax.jit(jax.grad(g, argnums=(0, 1)))(arr1, arr3)
    self.assertArraysEqual(out1, ex_out1)
    self.assertArraysEqual(jax.reshard(out2, P()), ex_out2)

  @jtu.with_explicit_mesh((2,), 'x')
  def test_split_with_unused_result_in_shardmap(self, mesh):
    arr = jax.device_put(jnp.ones(8), P('x'))

    @jax.shard_map(in_specs=P('x'), out_specs=P('x'))
    def f(x):
      a, _ = jnp.split(x, 2, axis=0)  # Important that one result is unused.
      return a

    def g(x):
      a = f(x)
      b = 0.1 * a.mean(keepdims=True)
      return b.squeeze(0)

    jax.jit(jax.grad(g))(arr)  # doesn't crash

  @jtu.with_explicit_mesh((2,), 'x')
  def test_shmap_primal_type_match_ct_type(self, mesh):
    arr = jax.device_put(np.arange(8.), P('x'))

    @jax.jit
    @jax.shard_map(in_specs=P('x'), out_specs=P('x'))
    def f(x):
      return x * 2

    out = f(arr)
    self.assertEqual(out.sharding, NamedSharding(mesh, P('x')))

    out_g = jax.jit(jax.grad(lambda x: f(x).sum()))(arr)
    self.assertEqual(out_g.sharding, NamedSharding(mesh, P('x')))

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_mix_manual_explicit_partial(self, mesh):
    arr = jax.device_put(np.arange(16).reshape(8, 2), P(('x', 'y'), None))

    @jax.jit
    @jax.shard_map(out_specs=P('x'), axis_names={'x'})
    def f(x):
      self.assertEqual(x.shape, (4, 2))
      self.assertEqual(x.aval.sharding.spec, P('y', None))
      self.assertEqual(x.aval.mat.varying, {'x'})
      return x * 2

    out = f(arr)
    self.assertEqual(out.sharding, NamedSharding(mesh, P(('x', 'y'), None)))
    self.assertArraysEqual(out, arr * 2)

  @parameterized.named_parameters(('axis0', 0), ('axis1', 1))
  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_all_gather_untiled_partial_explicit(self, axis, mesh):
    np_inp = np.arange(16.).reshape(2, 8)
    arr = jax.device_put(np_inp, P('x', 'y'))

    @jax.jit
    @jax.shard_map(out_specs=P('x'), axis_names={'x'})
    def f(x):
      self.assertEqual(x.aval.sharding.spec, P(None, 'y'))
      y = lax.all_gather(x, 'x', axis=axis, tiled=False)
      # The new dim is inserted at `axis`; 'y' must stay on the data dim.
      self.assertEqual(y.aval.sharding.spec, P(None, None, 'y'))
      return y

    out = f(arr)
    expected = np.stack(np.split(np_inp, 2, axis=0), axis=axis)
    # Every 'x' shard holds the same gathered value.
    self.assertArraysEqual(out, np.concatenate([expected, expected]))

  @parameterized.named_parameters(('invarying', 'invarying'),
                                  ('reduced', 'reduced'))
  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_all_gather_untiled_partial_explicit_error(self, to, mesh):
    arr = jax.device_put(np.arange(16.).reshape(2, 8), P('x', 'y'))

    @jax.jit
    @jax.shard_map(out_specs=P(), axis_names={'x'})
    def f(x):
      return lax.all_gather(x, 'x', tiled=False, to=to)

    with self.assertRaisesRegex(core.ShardingTypeError,
                                'tiled=False does not support'):
      f(arr)

  @parameterized.named_parameters(
      # Scatter dim 1 is sharded on 'y'; the spec is unchanged.
      ('tiled', True, 1, P(None, 'y')),
      # Scatter dim 0 (size == axis size) is removed along with its spec entry.
      ('untiled', False, 0, P('y')),
  )
  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_psum_scatter_partial_explicit(self, tiled, scatter_dimension,
                                         out_spec, mesh):
    np_inp = np.arange(32.).reshape(4, 8)
    arr = jax.device_put(np_inp, P('x', 'y'))

    @jax.jit
    @jax.shard_map(out_specs=P('x'), axis_names={'x'})
    def f(x):
      self.assertEqual(x.aval.sharding.spec, P(None, 'y'))
      y = lax.psum_scatter(x, 'x', scatter_dimension=scatter_dimension,
                           tiled=tiled)
      self.assertEqual(y.aval.sharding.spec, out_spec)
      return y

    out = f(arr)
    s = np_inp[:2] + np_inp[2:]
    expected = (np.concatenate(np.split(s, 2, axis=scatter_dimension))
                if tiled else s.reshape(-1))
    self.assertArraysEqual(out, expected)

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_psum_scatter_untiled_sharded_dim_partial_explicit_error(self, mesh):
    # Dim 1 has size == axis size of 'x' but is sharded on explicit axis 'y'.
    arr = jax.device_put(np.arange(8.).reshape(4, 2), P('x', 'y'))

    @jax.jit
    @jax.shard_map(out_specs=P('x'), axis_names={'x'})
    def f(x):
      return lax.psum_scatter(x, 'x', scatter_dimension=1, tiled=False)

    with self.assertRaisesRegex(core.ShardingTypeError,
                                'cannot remove scatter dimension 1'):
      f(arr)

  @parameterized.named_parameters(
      ('all_gather_tiled',
       lambda x: lax.all_gather(x, 'x', axis=0, tiled=True)),
      ('all_gather_untiled',
       lambda x: lax.all_gather(x, 'x', axis=0, tiled=False)),
      ('psum_scatter_tiled',
       lambda x: lax.psum_scatter(x, 'x', scatter_dimension=1, tiled=True)),
      ('psum_scatter_untiled',
       lambda x: lax.psum_scatter(x, 'x', scatter_dimension=0, tiled=False)),
  )
  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_collective_grad_partial_explicit(self, collective, mesh):
    np_inp = np.arange(32.).reshape(4, 8)
    arr = jax.device_put(np_inp, P('x', 'y'))

    @jax.shard_map(in_specs=P('x'), out_specs=P('x'), axis_names={'x'})
    def f(x):
      return collective(x)

    def g(x):
      return (f(x) ** 2).sum()

    out = jax.jit(jax.grad(g))(arr)
    self.assertEqual(out.sharding, arr.sharding)
    # Reference: same computation with the explicit 'y' axis left unsharded.
    expected = jax.jit(jax.grad(g))(jax.device_put(np_inp, P('x')))
    self.assertAllClose(out, expected)


  @jtu.with_explicit_mesh((2,), ('x',))
  def test_zero_cotangent_sharding(self, mesh):
    @jax.custom_vjp
    def inner(x):
      return x

    def inner_fwd(x):
      return x, None

    def inner_bwd(_, g):
      return None,

    inner.defvjp(inner_fwd, inner_bwd)

    @jax.shard_map(out_specs=jax.P('x'), check_vma=False)
    def f(x):
      return inner(x)

    x = jax.device_put(jnp.arange(8.), jax.P('x'))
    jax.grad(lambda x: f(x).sum())(x)  # don't crash
    jax.jit(jax.grad(lambda x: f(x).sum()))(x)  # don't crash

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_vmap_shmap_psum(self, mesh):
    arr = jax.device_put(jnp.arange(16).reshape(2, 8), P('x', 'y'))

    @jax.shard_map(in_specs=P('y'), out_specs=P(None))
    def f(x):
      return jax.lax.psum(x, axis_name='y')

    out = jax.vmap(f)(arr)
    self.assertEqual(out.sharding, NamedSharding(mesh, P('x', None)))

    out = jax.jit(jax.vmap(f))(arr)
    self.assertEqual(out.sharding, NamedSharding(mesh, P('x', None)))

  def test_shmap_empty_mesh_error(self):
    mesh = empty_concrete_mesh

    @shard_map(mesh=mesh, in_specs=P('x'), out_specs=P('x'))
    def f(x):
      return x

    with self.assertRaisesRegex(
        ValueError, "shard_map requires a non-empty mesh"):
      f(jnp.arange(8))

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_psum_reduced_input(self, mesh):
    arr = jax.device_put(np.arange(32.).reshape(8, 4), P('x', 'y'))

    @jax.shard_map(out_specs=P(reduced={'y'}))
    def f(x):
      seq_x = jax.lax.all_gather(x, 'y', axis=1, tiled=True, to='reduced')
      complex_loss = jnp.sum(seq_x)
      return jax.lax.psum(complex_loss, 'x')

    out = jax.jit(f)(arr)
    self.assertEqual(out.sharding, NamedSharding(mesh, P(reduced={'y'})))

    gout = jax.jit(jax.grad(f))(arr)
    self.assertEqual(gout.sharding, NamedSharding(mesh, P('x', 'y')))

    expected_gout = jax.jit(jax.grad(jnp.sum))(arr)
    self.assertArraysEqual(gout, expected_gout)

  @jtu.with_explicit_mesh((2,), 'x')
  def test_axis_index_unmapped(self, mesh):
    arr = np.arange(8, dtype=np.int32)

    @jax.vmap
    def f(x):
      return jax.lax.axis_index('x')

    out = jax.jit(jax.shard_map(f, in_specs=P(), out_specs=P(),
                                check_vma=False))(arr)
    self.assertArraysEqual(out, np.zeros_like(arr, dtype=np.int32))

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_partial_manual_explicit_collectives_sharding_constraint(self, mesh):
    np_inp = np.arange(32, dtype=np.float32).reshape(4, 8)
    arr = jax.device_put(np_inp, P('x', 'y'))

    @jax.jit
    @jax.shard_map(out_specs=P('x'), axis_names={'x'})
    def f_ppermute(x):
      return lax.ppermute(x, 'x', [(0, 1), (1, 0)])

    ppermute_ir = f_ppermute.lower(arr).as_text()
    after_ppermute = (
        ppermute_ir.split('stablehlo.collective_permute')[1]
        .split('sdy.return')[0]
    )
    self.assertIn('sdy.sharding_constraint', after_ppermute)
    self.assertIn('<@mesh, [{}, {"y"}]>', after_ppermute)
    out_ppermute = f_ppermute(arr)
    self.assertEqual(out_ppermute.sharding, NamedSharding(mesh, P('x', 'y')))
    self.assertArraysEqual(out_ppermute, np.roll(np_inp, 2, axis=0))

    @jax.jit
    @jax.shard_map(out_specs=P('x'), axis_names={'x'})
    def f_all_to_all(x):
      return lax.all_to_all(x, 'x', 0, 0, tiled=True)

    a2a_ir = f_all_to_all.lower(arr).as_text()
    after_a2a = (
        a2a_ir.split('stablehlo.all_to_all')[1].split('sdy.return')[0]
    )
    self.assertIn('sdy.sharding_constraint', after_a2a)
    self.assertIn('<@mesh, [{}, {"y"}]>', after_a2a)
    out_a2a = f_all_to_all(arr)
    self.assertEqual(out_a2a.sharding, NamedSharding(mesh, P('x', 'y')))

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_partial_manual_explicit_psum_scatter_sharding_constraint(self, mesh):
    np_inp = np.arange(32, dtype=np.float32).reshape(4, 8)
    arr = jax.device_put(np_inp, P('x', 'y'))

    @jax.jit
    @jax.shard_map(out_specs=P('x'), axis_names={'x'})
    def f_psum_scatter_tiled(x):
      return lax.psum_scatter(x, 'x', scatter_dimension=0, tiled=True)

    rs_tiled_ir = f_psum_scatter_tiled.lower(arr).as_text()
    after_rs_tiled = (
        rs_tiled_ir.split('stablehlo.reduce_scatter')[1].split('sdy.return')[0]
    )
    self.assertIn('sdy.sharding_constraint', after_rs_tiled)
    self.assertIn('<@mesh, [{}, {"y"}]>', after_rs_tiled)
    out_tiled = f_psum_scatter_tiled(arr)
    self.assertEqual(out_tiled.sharding, NamedSharding(mesh, P('x', 'y')))
    self.assertArraysEqual(out_tiled, np_inp[:2] + np_inp[2:])

  @parameterized.parameters(True, False)
  @jtu.with_explicit_mesh((2,), 'x')
  def test_replicated_unreduced_bitcast_check_vma_false(self, grad, mesh):
    arr = jax.device_put(np.arange(8.), P())

    @jax.jit
    @shard_map(in_specs=P(), out_specs=P(unreduced={'x'}), check_vma=False)
    def f(x):
      return x

    out = f(arr)
    self.assertEqual(out.sharding, NamedSharding(mesh, P(None, unreduced={'x'})))
    for s in out.addressable_shards:
      self.assertArraysEqual(s.data, arr)

    if grad:
      out_g = jax.jit(jax.grad(lambda x: jax.reshard(f(x), P()).sum()))(arr)
      self.assertEqual(out_g.sharding, NamedSharding(mesh, P(None)))

    @jax.jit
    @shard_map(in_specs=P(unreduced={'x'}), out_specs=P(), check_vma=False)
    def g(x):
      self.assertEqual(x.aval.mat.unreduced, frozenset())
      return x

    out2 = g(out)
    self.assertEqual(out2.sharding, NamedSharding(mesh, P(None)))
    for s in out2.addressable_shards:
      self.assertArraysEqual(s.data, arr)

    if grad:
      out_g = jax.jit(jax.grad(lambda x: g(x).sum()))(out)
      self.assertEqual(out_g.sharding,
                       NamedSharding(mesh, P(None, reduced={'x'})))

  @parameterized.named_parameters([
      ('max', jax.lax.reduce_max, UnreducedKind.max),
      ('min', jax.lax.reduce_min, UnreducedKind.min),
  ])
  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_unreduced_max_min_local_reduce(self, lax_op, u_kind, mesh):
    np_inp = np.arange(32.).reshape(4, 2, 4)
    arr = jax.device_put(np_inp, P('x', 'y', None))

    @jax.jit
    def f(x):
      return lax_op(x, axes=(0,),
                    out_sharding=P('y', None, unreduced={'x'},
                                   unreduced_kind=u_kind))

    u = f(arr)

    @jax.jit
    @jax.shard_map(out_specs=P('y', unreduced={'x'}, unreduced_kind=u_kind))
    def g(x):
      return lax_op(x, axes=(1,))

    out_sm = g(u)
    self.assertEqual(
        out_sm.sharding,
        NamedSharding(mesh, P('y', unreduced={'x'}, unreduced_kind=u_kind)))
    self.assertArraysEqual(
        jax.reshard(out_sm, P('y')), lax_op(np_inp, axes=(0, 2)))

    @jax.jit
    def f_err(x):
      return jax.lax.reduce_sum(x, axes=(1,))

    with self.assertRaisesRegex(ValueError, 'Expected unreduced_kind='):
      f_err(u)

  @jtu.with_explicit_mesh((2,), 'x')
  def test_unreduced_replicated_bitcast(self, mesh):
    arr = jax.device_put(np.arange(4), P('x'))

    @jax.jit
    @shard_map(in_specs=P('x'), out_specs=P(unreduced={'x'}))
    def f(x):
      return jax.lax.pcast(x, 'x', to='unreduced')

    out = f(arr)
    self.assertTupleEqual(out.shape, (2,))
    self.assertEqual(out.sharding, NamedSharding(mesh, P(None, unreduced={'x'})))
    for o, a in zip(out.addressable_shards, arr.addressable_shards):
      self.assertArraysEqual(o.data, a.data)

    @jax.jit
    @shard_map(in_specs=P(unreduced={'x'}), out_specs=P())
    def g1(x):
      return jax.lax.psum(x, 'x')

    out2 = g1(out)
    self.assertTupleEqual(out2.shape, (2,))
    self.assertEqual(out2.sharding, NamedSharding(mesh, P(None)))
    for s in out2.addressable_shards:
      self.assertArraysEqual(s.data, np.array([2, 4]))

    @jax.jit
    @shard_map(in_specs=P(unreduced={'x'}), out_specs=P(), check_vma=False)
    def g2(x):
      return x

    out3 = g2(out)
    self.assertTupleEqual(out3.shape, (2,))
    self.assertEqual(out3.sharding, NamedSharding(mesh, P(None)))
    for o, a in zip(out3.addressable_shards, arr.addressable_shards):
      self.assertArraysEqual(o.data, a.data)

  @parameterized.parameters(True, False)
  @jtu.with_explicit_mesh((2,), 'x')
  def test_sharded_unreduced_roundtrip_check_vma_false(self, grad, mesh):
    arr = jax.device_put(np.arange(4.), P('x'))

    @jax.jit
    @shard_map(in_specs=P('x'), out_specs=P(unreduced={'x'}), check_vma=False)
    def f(x):
      return x

    out = f(arr)
    # Global shape decreases from (4,) -> (2,)
    self.assertTupleEqual(out.shape, (2,))
    self.assertEqual(out.sharding, NamedSharding(mesh, P(None, unreduced={'x'})))
    for o, a in zip(out.addressable_shards, arr.addressable_shards):
      self.assertArraysEqual(o.data, a.data)

    if grad:
      out_g = jax.jit(jax.grad(lambda x: jax.reshard(f(x), P()).sum()))(arr)
      self.assertEqual(out_g.sharding, NamedSharding(mesh, P('x')))

    @jax.jit
    @shard_map(in_specs=P(unreduced={'x'}), out_specs=P('x'), check_vma=False)
    def g(x):
      return x

    out2 = g(out)
    # Global shape increases from (2,) -> (4,)
    self.assertTupleEqual(out2.shape, (4,))
    self.assertEqual(out2.sharding, NamedSharding(mesh, P('x')))
    for o, a in zip(out2.addressable_shards, arr.addressable_shards):
      self.assertArraysEqual(o.data, a.data)

    if grad:
      out_g = jax.jit(jax.grad(lambda x: g(x).sum()))(out)
      self.assertEqual(out_g.sharding,
                       NamedSharding(mesh, P(None, reduced={'x'})))

  @jtu.with_explicit_mesh((2,), 'x')
  def test_pvary_eager(self, mesh):
    inp = np.arange(8.)

    def f(x):
      return jax.lax.pcast(x, 'x', to='varying')

    f_shmap = shard_map(f, in_specs=P(), out_specs=P('x'))
    out = f_shmap(inp)
    self.assertArraysEqual(out, np.concat([inp, inp]))
    self.assertEqual(out.sharding, NamedSharding(mesh, P('x')))

    jax.jit(jax.grad(lambda x: f_shmap(x).sum()))(inp)  # doesn't crash

    with self.assertRaisesRegex(
        ValueError, "pvary should be called under jax.shard_map"):
      f(inp)

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_pvary_explicit_axes_error(self, mesh):
    @jax.jit
    @shard_map(in_specs=P(), out_specs=P('x'), axis_names={'x'}, check_vma=False)
    def f(x):
      return jax.lax.pcast(x, 'y', to='varying')

    with self.assertRaisesRegex(NameError, "Found an unbound axis name"):
      f(np.arange(8))

  @parameterized.parameters(AxisType.Auto, AxisType.Explicit)
  def test_slice_oob_shmap(self, axis_type):
    mesh = jtu.create_mesh((2,), 'x', axis_types=(axis_type,))
    with jax.set_mesh(mesh):
      arr = jax.device_put(jnp.ones((32, 32)), P(None, 'x'))

      def f(x):
        return x[:, 100:116]

      out = jax.jit(jax.shard_map(f, in_specs=P(None, 'x'),
                                  out_specs=P(None, 'x')))(arr)
      self.assertEqual(out.shape, (32, 0))
      if axis_type == (AxisType.Explicit,):
        self.assertEqual(out.sharding, NamedSharding(mesh, P(None, 'x')))

      out = jax.jit(f)(arr)
      self.assertEqual(out.shape, (32, 0))
      if axis_type == (AxisType.Explicit,):
        self.assertEqual(out.sharding, NamedSharding(mesh, P(None, 'x')))

  @jtu.with_explicit_mesh((2,), 'x')
  def test_zero_unreduced(self, mesh):
    @jax.custom_vjp
    def inner(x):
      return x

    def inner_fwd(x):
      return x, None

    def inner_bwd(_, g):
      return None,

    inner.defvjp(inner_fwd, inner_bwd)

    @jax.shard_map(out_specs=jax.P(reduced={'x'}))
    def f(x):
      return inner(x)

    arr = jax.device_put(jnp.arange(8.), jax.P(reduced={'x'}))
    out = jax.jit(jax.grad(lambda x: f(x).sum()))(arr)
    self.assertEqual(out.sharding, NamedSharding(mesh, P(None, unreduced={'x'})))

  @jtu.with_explicit_mesh((1, 2, 1), ('x', 'y', 'z'))
  def test_unreduced_bwd_manual_reshard_op_shardy(self, mesh):

    w = jax.device_put(np.ones((4, 32, 16)),
                       P(None, None, 'z', reduced={'x', 'y'}))
    x = jax.device_put(np.ones((2, 2, 32)), P('y'))

    @jax.shard_map(out_specs=P('y'))
    def f(x, w):
      return jnp.einsum("btd,edh->bth", x, w)

    def loss(x, w):
      w2 = jax.reshard(w, P())
      return f(x, w2).sum()

    x_bar, w_bar = jax.jit(jax.grad(loss, argnums=(0, 1)))(x, w)
    self.assertEqual(x_bar.sharding, NamedSharding(mesh, P('y', None, None)))
    self.assertEqual(w_bar.sharding,
                     NamedSharding(mesh, P(None, None, 'z', unreduced={'x', 'y'})))

  @parameterized.parameters([AxisType.Explicit, AxisType.Auto])
  def test_vmap_shmap_spmd_axis_name_scalar(self, axis_type):
    mesh = jtu.create_mesh((2, 2), ('x', 'y'), axis_types=(axis_type,) * 2)
    with jax.set_mesh(mesh):
      arr = jax.device_put(jnp.ones((2, 4)), P('x', 'y'))
      arr2 = jax.device_put(jnp.ones((2,)), P())

      @jax.jit
      @partial(jax.vmap, in_axes=(0, None), spmd_axis_name='x')
      @shard_map(in_specs=(P('y'), P()), out_specs=P('y'))
      def f(x, y):
        return x * y

      f(arr, arr2)  # doesn't crash

      @jax.jit
      @partial(jax.vmap, spmd_axis_name='x')
      @shard_map(in_specs=P('y'), out_specs=P('y'))
      def g(x):
        return x * 2

      g(arr)  # doesn't crash

  @jtu.with_explicit_mesh((2,), 'x')
  def test_mul_shmap_unreduced(self, mesh):
    arr = jax.device_put(jnp.arange(8.), P(unreduced={'x'}))
    arr2 = jax.device_put(jnp.arange(8.), P(reduced={'x'}))

    @jax.jit
    @jax.shard_map(out_specs=P(unreduced={'x'}))
    def f(x, y):
      out = x * y
      return out.sum()

    out1, out2 = jax.jit(jax.grad(f, argnums=(0, 1)))(arr, arr2)
    self.assertEqual(out1.sharding, NamedSharding(mesh, P(None, reduced={'x'})))
    self.assertEqual(out2.sharding, NamedSharding(mesh, P(None, unreduced={'x'})))

  @jtu.with_explicit_mesh((2,), 'x')
  def test_pad_unreduced_constant_error(self, mesh):
    arr = jax.device_put(jnp.arange(4.), P(unreduced={'x'}))

    @jax.shard_map(out_specs=P(unreduced={'x'}))
    def f(x):
      return jnp.pad(x, 1, constant_values=1.)

    with self.assertRaises(core.ShardingTypeError):
      f(arr)

  @jtu.with_explicit_mesh((2,), 'x')
  def test_concat_where_unreduced_constant_error(self, mesh):
    arr = jax.device_put(jnp.arange(4.), P(unreduced={'x'}))

    @jax.shard_map(out_specs=P(unreduced={'x'}))
    def f(x):
      return jnp.concatenate([x, jnp.ones(4)])

    with self.assertRaises(core.ShardingTypeError):
      f(arr)

    @jax.shard_map(out_specs=P(unreduced={'x'}))
    def g(x):
      return jnp.where(True, 1., x)

    with self.assertRaises(core.ShardingTypeError):
      g(arr)

  @jtu.with_explicit_mesh((2,), 'x')
  def test_slice_split_reduced_grad(self, mesh):
    arr = jax.device_put(jnp.arange(4.), P(reduced={'x'}))

    @jax.shard_map(out_specs=P(reduced={'x'}))
    def f(x):
      return x[1:3]

    g = jax.jit(jax.grad(lambda x: f(x).sum()))(arr)
    self.assertArraysEqual(jax.reshard(g, P()), np.array([0., 1., 1., 0.]))

    @jax.shard_map(out_specs=P(reduced={'x'}))
    def h(x):
      return jax.lax.split(x, (2, 2))[0]

    g = jax.jit(jax.grad(lambda x: h(x).sum()))(arr)
    self.assertArraysEqual(jax.reshard(g, P()), np.array([1., 1., 0., 0.]))

  @jtu.with_explicit_mesh((2,), 'x')
  def test_full_like_unreduced(self, mesh):
    arr = jax.device_put(jnp.arange(4.), P(unreduced={'x'}))

    @jax.shard_map(out_specs=P(unreduced={'x'}))
    def f(x):
      out = jnp.full_like(x, 3.)
      self.assertEqual(jax.typeof(out).mat.unreduced, frozenset({'x'}))
      return out

    self.assertArraysEqual(jax.reshard(f(arr), P()), np.full(4, 3.))

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_full_like_unreduced_partial_fill(self, mesh):
    arr = jax.device_put(jnp.arange(4.), P(unreduced={'x', 'y'}))
    c = jax.device_put(jnp.array(3.), P(unreduced={'x'}))

    @jax.shard_map(out_specs=P(unreduced={'x', 'y'}))
    def f(x, c):
      out = jnp.full_like(x, c)  # only 'y' is newly unreduced
      self.assertEqual(jax.typeof(out).mat.unreduced, frozenset({'x', 'y'}))
      return out

    self.assertArraysEqual(jax.reshard(f(arr, c), P()), np.full(4, 3.))

  @jtu.with_explicit_mesh((2,), 'x')
  def test_grad_reduced_unreduced_loss(self, mesh):
    w = jax.device_put(np.array([3., 5.]), P(reduced={'x'}))

    @jax.shard_map(out_specs=P(unreduced={'x'}))
    def f(w):
      return jax.grad(lambda w: w[0] * w[1])(w)  # reduced loss

    self.assertArraysEqual(jax.reshard(f(w), P()), np.array([5., 3.]))

    u = jax.device_put(np.arange(4.), P(unreduced={'x'}))

    @jax.shard_map(out_specs=P(reduced={'x'}))
    def g(u):
      return jax.grad(lambda u: u.sum())(u)  # unreduced loss

    self.assertArraysEqual(g(u), np.ones(4))

  @jtu.with_explicit_mesh((2,), 'x')
  def test_cond_switch_unreduced_index_error(self, mesh):
    idx = jax.lax.reduce_sum(jax.device_put(np.arange(2), P('x')), [0],
                             out_sharding=P(unreduced={'x'}))

    @jax.shard_map(out_specs=P())
    def f(i):
      return jax.lax.switch(i, [lambda: 1., lambda: 2.])

    with self.assertRaises(core.ShardingTypeError):
      f(idx)

    @jax.shard_map(out_specs=P())
    def g(i):
      return jax.lax.cond(i, lambda: 1., lambda: 2.)

    with self.assertRaises(core.ShardingTypeError):
      g(idx)

  @jtu.with_explicit_mesh((2,), 'x')
  def test_sort_reduced_grad(self, mesh):
    w = jax.device_put(np.array([3., 1., 2.]), P(reduced={'x'}))
    c = jax.device_put(np.array([0., 1., 2.]), P(reduced={'x'}))

    @jax.shard_map(out_specs=P(reduced={'x'}))
    def sort(w):
      return jnp.sort(w)  # [1., 2., 3.] = w[[1, 2, 0]]

    self.assertArraysEqual(sort(w), np.array([1., 2., 3.]))

    g = jax.jit(jax.grad(lambda w: (sort(w) * c).sum()))(w)
    self.assertEqual(g.sharding, NamedSharding(mesh, P(None, unreduced={'x'})))
    self.assertArraysEqual(jax.reshard(g, P()), np.array([2., 0., 1.]))

  @jtu.with_explicit_mesh((2,), 'x')
  def test_scatter_add_unreduced_grad(self, mesh):
    x = jax.device_put(np.arange(4.), P(unreduced={'x'}))
    u = jax.device_put(np.array([10., 20.]), P(unreduced={'x'}))

    @jax.shard_map(out_specs=P(unreduced={'x'}))
    def f(x, u):
      out = x.at[jnp.array([1, 3])].add(u)
      self.assertEqual(jax.typeof(out).mat.unreduced, frozenset({'x'}))
      return out

    self.assertArraysEqual(
        jax.reshard(f(x, u), P()), np.array([0., 11., 2., 23.]))

    def loss(x, u):
      return f(x, u).sum()

    gx, gu = jax.jit(jax.grad(loss, argnums=(0, 1)))(x, u)
    self.assertEqual(gx.sharding, NamedSharding(mesh, P(None, reduced={'x'})))
    self.assertEqual(gu.sharding, NamedSharding(mesh, P(None, reduced={'x'})))
    self.assertArraysEqual(gx, np.ones(4))
    self.assertArraysEqual(gu, np.ones(2))

  @jtu.with_explicit_mesh((2,), 'x')
  def test_op_without_ur_rule_rejects_reduced_unreduced(self, mesh):
    w = jax.device_put(np.arange(4.), P(reduced={'x'}))
    u = jax.device_put(np.arange(4.), P(unreduced={'x'}))

    with self.assertRaises(NotImplementedError):
      jax.shard_map(jnp.flip, out_specs=P(reduced={'x'}))(w)
    with self.assertRaises(NotImplementedError):
      jax.shard_map(jnp.flip, out_specs=P(unreduced={'x'}))(u)

  @jtu.with_explicit_mesh((2,), 'x')
  def test_sort_key_val_reduced(self, mesh):
    k = jax.device_put(np.array([[1., 0.], [0., 1.]]), P('x'))
    w = jax.device_put(np.array([10., 20.]), P(reduced={'x'}))

    # Varying key: each device sorts `w` in a different order.
    @jax.shard_map(out_specs=P('x'))
    def f(k, w):
      return jax.lax.sort_key_val(k[0], w)[1][None]

    self.assertArraysEqual(f(k, w), np.array([[20., 10.], [10., 20.]]))

    # Reduced key: every device sorts the same way, so the output stays reduced.
    @jax.shard_map(out_specs=P(reduced={'x'}))
    def g(w):
      return jax.lax.sort_key_val(-w, w)[1]

    self.assertArraysEqual(g(w), np.array([20., 10.]))

  @parameterized.named_parameters(
      ('top_k', lambda w: jax.lax.top_k(w, 1), [20.], [0., 1.]),
      ('approx_max_k', lambda w: jax.lax.approx_max_k(w, 1), [20.], [0., 1.]),
      ('approx_min_k', lambda w: jax.lax.approx_min_k(w, 1), [10.], [1., 0.]),
  )
  @jtu.with_explicit_mesh((2,), 'x')
  def test_top_k_reduced_grad(self, top_k, expected_vals, expected_grad, mesh):
    w = jax.device_put(np.array([10., 20.]), P(reduced={'x'}))

    @jax.shard_map(out_specs=P(reduced={'x'}))
    def f(w):
      vals, idxs = top_k(w)
      self.assertEqual(jax.typeof(vals).mat.reduced, frozenset({'x'}))
      self.assertEqual(jax.typeof(idxs).mat.reduced, frozenset())
      return vals

    self.assertArraysEqual(f(w), np.array(expected_vals))

    g = jax.jit(jax.grad(lambda w: f(w).sum()))(w)
    self.assertEqual(g.sharding, NamedSharding(mesh, P(None, unreduced={'x'})))
    self.assertArraysEqual(jax.reshard(g, P()), np.array(expected_grad))

  @parameterized.named_parameters(
      ('top_k', lambda u: jax.lax.top_k(u, 1)),
      ('approx_max_k', lambda u: jax.lax.approx_max_k(u, 1)),
      ('approx_min_k', lambda u: jax.lax.approx_min_k(u, 1)),
  )
  @jtu.with_explicit_mesh((2,), 'x')
  def test_top_k_unreduced_error(self, top_k, mesh):
    u = jax.device_put(np.arange(4.), P(unreduced={'x'}))

    @jax.shard_map(out_specs=P(unreduced={'x'}))
    def f(u):
      return top_k(u)[0]

    with self.assertRaisesRegex(core.ShardingTypeError,
                                'cannot accept unreduced inputs'):
      f(u)

  @jtu.with_explicit_mesh((2,), 'x')
  def test_full_like_reduced(self, mesh):
    arr = jax.device_put(jnp.arange(4.), P(reduced={'x'}))

    @jax.shard_map(out_specs=P(reduced={'x'}))
    def f(x):
      out = jnp.full_like(x, 3.)
      self.assertEqual(jax.typeof(out).mat.reduced, frozenset({'x'}))
      return out

    self.assertArraysEqual(f(arr), np.full(4, 3.))

  @jtu.with_explicit_mesh((2,), 'x')
  def test_residual_reduced_preserved_via_nospec(self, mesh):
    arr = jax.device_put(jnp.arange(8.), P(reduced={'x'}))

    @jax.jit
    @jax.shard_map(out_specs=P(reduced={'x'}))
    def g(x):
      return jax.lax.sin(x).sum()

    out = jax.jit(jax.grad(g))(arr)
    self.assertEqual(out.sharding, NamedSharding(mesh, P(None, unreduced={'x'})))

  @jtu.with_explicit_mesh((2,), 'x')
  def test_reshape_reduced_fwd_unreduced_bwd(self, mesh):
    arr = jax.device_put(np.arange(8.), P(reduced={'x'}))

    @jax.jit
    @jax.shard_map(out_specs=P(reduced={'x'}))
    def f(x):
      out = jnp.reshape(x, (4, 2))
      self.assertEqual(out.aval.mat.reduced, {'x'})
      return out

    out = f(arr)
    self.assertEqual(out.sharding,
                     NamedSharding(mesh, P(None, None, reduced={'x'})))
    self.assertArraysEqual(out, np.arange(8.).reshape(4, 2))

    out_g = jax.jit(jax.grad(lambda x: f(x).sum()))(arr)
    self.assertEqual(out_g.sharding,
                     NamedSharding(mesh, P(None, unreduced={'x'})))
    for s, es in zip(out_g.addressable_shards, [np.ones((8,)), np.zeros((8,))]):
      self.assertArraysEqual(s.data, es, check_dtypes=False)

    @jax.jit
    @jax.shard_map(out_specs=P())
    def g(x):
      return jnp.reshape(x, (4, 2))

    arr2 = jax.device_put(np.arange(8.), P())
    expected_out = jax.jit(jax.grad(lambda x: g(x).sum()))(arr2)
    self.assertArraysEqual(jax.reshard(out_g, P()), expected_out)

  @jtu.with_explicit_mesh((2,), 'x')
  def test_eager_shmap_new_ref(self, mesh):
    x = jax.device_put(np.arange(8), P('x'))

    def f(x):
      x_ref = jax.new_ref(x)
      return jax.freeze(x_ref)

    with self.assertRaisesRegex(
        ValueError, "Eager shard_map cannot return a `jax.Ref`"):
      jax.shard_map(f, out_specs=P('x'), check_vma=False)(x)

    # This works because `f` is `new_ref + freeze` so it's not returning a ref.
    out = jax.shard_map(jax.jit(f), out_specs=P('x'), check_vma=False)(x)
    self.assertArraysEqual(out, x)

  @parameterized.parameters(['set', 'addupdate', 'set_idx', 'addupdate_idx'])
  @jtu.with_explicit_mesh((2,), 'x')
  def test_mutable_array_arg_write_varying_to_invariant_error(self, op, mesh):
    x = jnp.arange(4., out_sharding=P('x'))

    @jax.jit
    def f(x):
      r = core.new_ref(jnp.zeros(2))

      @shard_map(in_specs=(P('x'), P()), out_specs=None)
      def g(x, r):
        i = jax.lax.axis_index('x')
        if op == 'set':            # a device-varying value
          r[...] = x
        elif op == 'addupdate':
          jax.ref.addupdate(r, ..., x)
        elif op == 'set_idx':      # a device-varying index
          r[i] = 1.
        else:
          jax.ref.addupdate(r, i, 1.)

      g(x, r)
      return r[...]

    with self.assertRaisesRegex(
        ValueError, "requires the value's varying manual axes to match"):
      jax.make_jaxpr(f)(x)

  @parameterized.parameters(['set', 'addupdate'])
  @jtu.with_explicit_mesh((2,), 'x')
  def test_mutable_array_arg_write_invariant_to_varying(self, op, mesh):
    x = jnp.arange(1., 5., out_sharding=P('x'))

    @jax.jit
    def f(w, x):
      r = core.new_ref(jnp.zeros(4, out_sharding=P('x')))

      @shard_map(in_specs=(P(), P('x'), P('x')), out_specs=None)
      def g(w, x, r):
        if op == 'set':
          r[...] = jnp.broadcast_to(w, r.shape)
        else:
          jax.ref.addupdate(r, ..., jnp.broadcast_to(w, r.shape))
        r[...] = r[...] * x

      g(w, x, r)
      return r[...].sum()

    self.assertAllClose(f(2., x), 20., check_dtypes=False)
    self.assertIn('pvary', str(jax.make_jaxpr(f)(2., x)))

  @jtu.with_explicit_mesh((2,), 'x')
  def test_mutable_array_arg_write_at_varying_index(self, mesh):
    @jax.jit
    def f():
      r = core.new_ref(jnp.zeros(4, out_sharding=P('x')))

      @shard_map(in_specs=P('x'), out_specs=None)
      def g(r):
        r[jax.lax.axis_index('x')] = 1.

      g(r)
      return r[...]

    self.assertAllClose(f(), jnp.array([1., 0., 0., 1.]), check_dtypes=False)

  @jtu.with_explicit_mesh((2,), 'x')
  def test_mutable_array_internal_read_at_varying_index_error(self, mesh):
    @jax.jit
    @shard_map(in_specs=(), out_specs=P('x'))
    def f():
      r = core.new_ref(jnp.arange(4.))
      return r[jax.lax.axis_index('x')][None]

    with self.assertRaisesRegex(
        ValueError, "requires the index's varying manual axes to be a subset"):
      jax.make_jaxpr(f)()

  @jtu.with_explicit_mesh((2,), 'x')
  def test_mutable_array_internal_read_at_varying_index_pcast(self, mesh):
    # The workaround suggested by the error above, which is differentiable.
    @jax.jit
    @shard_map(in_specs=P(), out_specs=P('x'))
    def g(x):
      r = core.new_ref(x)
      i = jax.lax.axis_index('x')
      return jax.lax.pcast(r[...], 'x', to='varying')[i][None]

    w = jnp.array([1., 2.])  # weight each device's read differently
    y, x_bar = jax.value_and_grad(lambda x: (g(x) * w).sum())(jnp.arange(4.))
    self.assertAllClose(y, 2.)
    self.assertAllClose(x_bar, jnp.array([1., 2., 0., 0.]))

  @jtu.with_explicit_mesh((2,), 'x')
  def test_mutable_array_arg_read_at_varying_index(self, mesh):
    @jax.jit
    def f():
      r = core.new_ref(jnp.arange(4., out_sharding=P('x')))

      @shard_map(in_specs=P('x'), out_specs=P('x'))
      def g(r):
        return r[jax.lax.axis_index('x')][None]

      return g(r)

    self.assertAllClose(f(), jnp.array([0., 3.]), check_dtypes=False)

  @jtu.with_explicit_mesh((2,), 'x')
  def test_full_like_pvary_existing(self, mesh):
    @jax.shard_map(out_specs=P("x"))
    def f():
      res = jax.lax.pcast(jnp.array([10, 11]), "x", to="varying")
      fill_value = jax.lax.pcast(jnp.array(-1), "x", to="varying")
      return jnp.full_like(res, fill_value)

    f()  # doesn't crash
    jax.jit(f)()  # doesn't crash

  @jtu.with_explicit_mesh((2,), 'x')
  def test_mat_invarying(self, mesh):
    arr = jax.device_put(np.arange(8), P())
    self.assertEqual(jax.typeof(arr).mat.invarying(mesh), frozenset())

    @jax.jit
    @jax.shard_map(out_specs=P())
    def f(x):
      am = get_abstract_mesh()
      self.assertEqual(jax.typeof(x).mat.invarying(am), {'x'})
      out = x * 2
      self.assertEqual(jax.typeof(out).mat.invarying(am), {'x'})
      return out

    f(arr)  # doesn't crash

  def test_repeat_shmap_vmap_spmd_axis_names(self):
    mesh = jtu.create_mesh((4, 2), ("x", "y"))
    arr1 = np.arange(8).reshape((4, 2))
    arr2 = np.arange(8).reshape((4, 2))

    @jax.jit
    @partial(jax.vmap, spmd_axis_name="x")
    @jax.shard_map(mesh=mesh, in_specs=(P("y"), P("y")), out_specs=P("y"))
    def f(x, y):
      return jnp.repeat(x, y, total_repeat_length=10)

    f(arr1, arr2)  # doesn't crash

  @parameterized.parameters(True, False)
  @jtu.with_explicit_mesh((2,), 'i')
  def test_no_auto_pcast_config(self, jit, mesh):
    @jax.smap(in_axes=(0, None), out_axes=0, axis_name='i')
    def f(x, y):
      return x * y
    if jit:
      f = jax.jit(f)
    x = jax.device_put(jnp.zeros((2, 2)), jax.P('i', None))
    y = jax.device_put(jnp.zeros((2, 2)), jax.P())
    with self.assertRaisesRegex(
        ValueError, 'requires varying manual axes to match'):
      with config.auto_pcast(False):
        f(x, y)

  @jtu.with_explicit_mesh((2, 2, 2), ('x', 'y', 'z'),
                          axis_types=(AxisType.Auto,) * 3)
  def test_nested_shmap_innermost_no_axis_names(self, mesh):
    arr = jnp.ones((4,))

    def h(x):
      return jax.shard_map(lambda y: y * 2, in_specs=P(), out_specs=P())(x)

    def g(x):
      return jax.shard_map(h, in_specs=P(), out_specs=P(), axis_names={"y"})(x)

    @jax.jit
    def f(x):
      return jax.shard_map(g, in_specs=P(), out_specs=P(), axis_names={"x"})(x)

    out = f(arr)
    self.assertArraysEqual(out, arr * 2)

  @jtu.with_explicit_mesh((2,), 'x')
  def test_check_vma_false_reduced_fwd_no_psum_on_bwd(self, mesh):
    arr = jax.device_put(np.arange(8, dtype=np.float32), P(reduced={'x'}))

    @jax.jit
    @jax.shard_map(in_specs=P(reduced={'x'}), out_specs=P('x'), check_vma=False)
    def f(x):
      return core.reduced_vary_cast(x, 'x')

    jf = jax.jit(jax.grad(lambda x: f(x).sum()))
    jaxpr = jf.trace(arr).jaxpr
    self.assertNotIn('psum', str(jaxpr))
    out_g = jf(arr)
    self.assertEqual(out_g.sharding, NamedSharding(mesh, P(None, unreduced={'x'})))

  @jtu.with_explicit_mesh((2,), 'x')
  def test_check_vma_false_unreduced_fwd_psum_on_bwd(self, mesh):
    arr = jax.device_put(jnp.arange(8, dtype=np.float32), P(unreduced={'x'}))

    @jax.jit
    @jax.shard_map(in_specs=P(unreduced={'x'}), out_specs=P('x'), check_vma=False)
    def f(x):
      return jax.lax.psum_scatter(x, 'x', tiled=True)

    jf = jax.jit(jax.grad(lambda x: f(x).sum()))
    jaxpr = jf.trace(arr).jaxpr
    # This behaves similar to invarying where shmap adds an extra psum so that
    # numerics are correct. But we can also decide to leave it to the user and
    # not insert a psum. But for now, let's test the current behavior and we can
    # change the test later if we decide to not insert psums for reduced.
    self.assertIn('psum', str(jaxpr))
    out_g = jf(arr)
    self.assertEqual(out_g.sharding, NamedSharding(mesh, P(None, reduced={'x'})))

  @config.use_rgv3(True)
  def test_all_reduce_rgv3(self):
    mesh = jtu.create_mesh((2, 2), ('x', 'y'))

    @jax.jit
    @shard_map(mesh=mesh, in_specs=P('x', 'y'), out_specs=P('x', 'y'))
    def f(x):
      return lax.psum(x, 'x')

    x = jnp.ones((2, 2))
    out = f(x)
    self.assertArraysEqual(out, 2 * x)

    mlir = str(f.lower(x).compiler_ir())
    self.assertIn('replica_group_mesh_axes', mlir)
    self.assertIn('axes = [#stablehlo.axis_ref<name = "x">]', mlir)
    # The mesh should be cited by symbol (lifted) or inlined.
    self.assertRegex(mlir, r'mesh = (@mesh|#sdy\.mesh)')

  @config.use_rgv3(True)
  def test_all_reduce_rgv3_multiple_meshes(self):
    mesh1 = jtu.create_mesh((2, 2), ('x1', 'y1'))
    mesh2 = jtu.create_mesh((2, 2), ('x2', 'y2'))

    @jax.jit
    def f(x):
      @partial(
          shard_map,
          mesh=mesh1,
          in_specs=P('x1', 'y1'),
          out_specs=P('x1', 'y1'),
      )
      def inner1(a):
        return jax.lax.psum(a, 'x1')

      @partial(
          shard_map,
          mesh=mesh2,
          in_specs=P('x2', 'y2'),
          out_specs=P('x2', 'y2'),
      )
      def inner2(a):
        return jax.lax.psum(a, 'x2')

      return inner2(inner1(x))

    x = jnp.ones((4, 4))
    out = f(x)
    self.assertArraysEqual(out, 4 * x)

    mlir = str(f.lower(x).compiler_ir())
    # Assert there are at least two meshes defined
    self.assertRegex(mlir, r'sdy\.mesh @mesh(_[0-9]+)? = ')
    self.assertRegex(mlir, r'sdy\.mesh @mesh_[0-9]+ = ')
    # Assert that the replica_group_mesh_axes correctly point to these meshes
    self.assertRegex(
        mlir,
        r'replica_groups = #stablehlo\.replica_group_mesh_axes<mesh ='
        r' @mesh(_[0-9]+)?, axes'
        r' = \[#stablehlo\.axis_ref<name = "x1">\]>',
    )
    self.assertRegex(
        mlir,
        r'replica_groups = #stablehlo\.replica_group_mesh_axes<mesh ='
        r' @mesh_[0-9]+, axes'
        r' = \[#stablehlo\.axis_ref<name = "x2">\]>',
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='_simple',
          mesh_shape=(2, 2),
          mesh_axes=('x', 'y'),
          spec=P('x', 'y'),
          axis_name='x',
          scatter_dim=0,
          x_shape=(4, 2),
          out_shape=(2, 2),
      ),
      dict(
          testcase_name='_multidim_mesh',
          mesh_shape=(1, 1, 2, 1),
          mesh_axes=('replica', 'data', 'seq', 'model'),
          spec=P(None, 'seq', None),
          axis_name='seq',
          scatter_dim=1,
          x_shape=(1, 4, 8),
          out_shape=(1, 2, 8),
      ),
      dict(
          testcase_name='_multidim_mesh_tuple_sharding',
          mesh_shape=(1, 1, 2, 1),
          mesh_axes=('replica', 'data', 'seq', 'model'),
          spec=P(('replica', 'data'), 'seq', None),
          axis_name='seq',
          scatter_dim=1,
          x_shape=(1, 4, 8),
          out_shape=(1, 2, 8),
      ),
  )
  @config.use_rgv3(True)
  def test_reduce_scatter_rgv3(
      self, mesh_shape, mesh_axes, spec, axis_name, scatter_dim, x_shape,
      out_shape):
    mesh = jtu.create_mesh(mesh_shape, mesh_axes)

    @jax.jit
    @shard_map(mesh=mesh, in_specs=spec, out_specs=spec)
    def f(x):
      return lax.psum_scatter(
          x, axis_name, scatter_dimension=scatter_dim, tiled=True
      )

    x = jnp.ones(x_shape)
    out = f(x)
    self.assertArraysEqual(out, 2 * jnp.ones(out_shape))

    mlir = str(f.lower(x).compiler_ir())
    self.assertIn('replica_group_mesh_axes', mlir)
    self.assertIn(f'axes = [#stablehlo.axis_ref<name = "{axis_name}">]', mlir)
    self.assertRegex(mlir, r'mesh = (@mesh|#sdy\.mesh)')

  @config.use_rgv3(True)
  def test_all_gather_rgv3(self):
    mesh = jtu.create_mesh((2, 2), ('x', 'y'))

    @jax.jit
    @shard_map(mesh=mesh, in_specs=P('x', 'y'), out_specs=P(None, 'y'))
    def f(x):
      return lax.all_gather(x, 'x', tiled=True, to='invarying')

    x = jnp.ones((2, 2))
    out = f(x)
    self.assertArraysEqual(out, jnp.ones((2, 2)))

    mlir = str(f.lower(x).compiler_ir())
    self.assertIn('replica_group_mesh_axes', mlir)
    self.assertIn('axes = [#stablehlo.axis_ref<name = "x">]', mlir)
    self.assertRegex(mlir, r'mesh = (@mesh|#sdy\.mesh)')

  @config.use_rgv3(True)
  def test_all_to_all_rgv3(self):
    mesh = jtu.create_mesh((2,), ('x',))

    @jax.jit
    @shard_map(mesh=mesh, in_specs=P('x', None), out_specs=P(None, 'x'))
    def f(x):
      return lax.all_to_all(x, 'x', split_axis=1, concat_axis=1, tiled=True)

    x = jnp.ones((4, 4))
    out = f(x)
    self.assertArraysEqual(out, jnp.ones((2, 8)))

    mlir = str(f.lower(x).compiler_ir())
    self.assertIn('replica_group_mesh_axes', mlir)
    self.assertIn('axes = [#stablehlo.axis_ref<name = "x">]', mlir)
    self.assertRegex(mlir, r'mesh = (@mesh|#sdy\.mesh)')

  def test_shmap_custom_vjp_empty_mesh(self):
    @jax.custom_vjp
    def h(x):
      return x
    h.defvjp(lambda x: (x, None), lambda _, g: (g,))

    mesh = jax.make_mesh((1,), ('i',))

    @jax.jit
    @jax.shard_map(mesh=mesh, in_specs=P(), out_specs=P())
    def f(x):
      return h(jax.new_ref(0.)[...]) + jax.lax.stop_gradient(x) + x

    out = jax.grad(f)(1.)
    self.assertEqual(out.sharding, NamedSharding(mesh, P()))

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  @jax.default_matmul_precision('float32')
  def test_reduced_shmap_inside_partially_manual_shmap(self, mesh):
    np_x = np.arange(2 * 8 * 16, dtype=np.float32).reshape(2, 8, 16)
    np_w = np.arange(16 * 32, dtype=np.float32).reshape(16, 32)
    arr = jax.device_put(np_x, P('x', 'y', None))
    w = jax.device_put(np_w, P('y', None))

    @jax.jit
    @jax.shard_map(in_specs=(P('x'), P()), out_specs=P('x'), axis_names={'x'})
    def f(x, w):
      @jax.shard_map(in_specs=P('y', None), out_specs=P(reduced={'y'}))
      def ag(z):
        return jax.lax.all_gather(z, 'y', tiled=True, to='reduced')
      w_gathered = ag(w)
      return jnp.einsum('sbd,df->sbf', x, w_gathered)

    out = f(arr, w)
    self.assertArraysAllClose(out, np_x @ np_w)

    darr, dw = jax.jit(jax.grad(lambda x, w: f(x, w).sum(), argnums=(0, 1)))(arr, w)
    self.assertEqual(darr.sharding, NamedSharding(mesh, P('x', 'y', None)))
    self.assertEqual(dw.sharding, NamedSharding(mesh, P('y', None)))
    expected_darr, expected_dw = jax.jit(jax.grad(lambda x, w: (x @ w).sum(),
                                                  argnums=(0, 1)))(np_x, np_w)
    self.assertArraysAllClose(darr, expected_darr)
    self.assertArraysAllClose(dw, expected_dw)

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_unreduced_partial_manual_basic(self, mesh):
    arr = jax.device_put(jnp.arange(24).reshape(4, 6), P('x', 'y'))
    arr1 = jax.lax.reduce_sum(arr, [1], out_sharding=P('x', unreduced={'y'}))

    @jax.jit
    @jax.shard_map(out_specs=P(unreduced={'x'}), axis_names={'x'})
    def f(x):
      self.assertEqual(x.aval.sharding.spec, P(None, unreduced={'y'}))
      self.assertEqual(x.aval.mat.varying, {'x'})
      out = jax.lax.reduce_sum(x, [0])
      self.assertEqual(out.aval.sharding.spec, P(unreduced={'y'}))
      self.assertEqual(out.aval.mat.varying, {'x'})
      out2 = jax.lax.pcast(out, 'x', to='unreduced')
      self.assertEqual(out2.aval.sharding.spec, P(unreduced={'y'}))
      self.assertEqual(out2.aval.mat.varying, set())
      self.assertEqual(out2.aval.mat.unreduced, {'x'})
      return out2

    out = f(arr1)
    self.assertEqual(out.sharding, NamedSharding(mesh, P(unreduced={'x', 'y'})))
    self.assertArraysEqual(jax.reshard(out, P()), jax.lax.reduce_sum(arr, [0, 1]))

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_zeros_like_eval_shape_partial_manual_abstract_mesh(self, mesh):
    x = jax.ShapeDtypeStruct((2, 4), jnp.float32, sharding=jax.P('x', 'y'))
    pred = jax.ShapeDtypeStruct((), jnp.bool_, sharding=jax.P())

    @jax.jit
    @jax.shard_map(out_specs=jax.P('x', None), axis_names={'x'})
    def f(x, pred):
      def true_fn():
        return x + 1.0

      def false_fn():
        return jnp.zeros_like(jax.eval_shape(true_fn))

      return jax.lax.cond(pred, true_fn, false_fn)

    traced = f.trace(x, pred)
    self.assertEqual(traced.out_info.sharding.spec, P('x', 'y'))

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_all_gather_reduced_requires_all_axes_varying(self, mesh):
    x = jax.device_put(jnp.arange(16.).reshape(8, 2), P('x'))

    @jax.jit
    @jax.shard_map(in_specs=P('x'), out_specs=P(reduced={'x', 'y'}))
    def f(a):
      return jax.lax.all_gather(a, ('x', 'y'), tiled=True, to='reduced')

    with self.assertRaisesRegex(
        ValueError, 'all_gather_reduced is a Varying -> Reduced collective'):
      f(x)

  @jtu.with_explicit_mesh((1,), ('x',), axis_types=(AxisType.Auto,))
  def test_auto_reduced_unreduced_error(self, mesh):
    @shard_map(in_specs=P(reduced={'x'}), out_specs=P(reduced={'x'}))
    def f(x):
      return x

    with self.assertRaisesRegex(
        ValueError,
        "Reduced axes can only refer to mesh axes that is of type `Explicit`"):
      f(np.arange(4))

    @shard_map(in_specs=P(), out_specs=P(unreduced={'x'}))
    def g(x):
      return x

    with self.assertRaisesRegex(
        ValueError,
        "Unreduced axes can only refer to mesh axes that is of type `Explicit`"):
      g(np.arange(4))

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_token(self, mesh):
    x = jax.device_put(np.arange(16, dtype=np.float32).reshape(4, 4), P('x', 'y'))

    @jax.jit
    def f(a):
      tok = lax.create_token()
      def body(t, a_local):
        return lax.optimization_barrier((t, a_local * 2.0))
      _, out = jax.shard_map(body, out_specs=(P(), P('x', 'y')))(tok, a)
      return out

    out = f(x)
    self.assertArraysEqual(out, x * 2.0)

    def tok_id(t):
      return t

    @jax.jit
    def bad_in():
      return jax.shard_map(tok_id, in_specs=P('x'), out_specs=P())(
          lax.create_token())

    @jax.jit
    def bad_out():
      return jax.shard_map(tok_id, in_specs=P(), out_specs=P('x'))(
          lax.create_token())

    with self.assertRaisesRegex(ValueError, 'in_specs for token'):
      bad_in.lower()
    with self.assertRaisesRegex(ValueError, 'out_specs for token'):
      bad_out.lower()

  @parameterized.named_parameters(
      ('auto', AxisType.Auto),
      ('explicit', AxisType.Explicit),
  )
  def test_shard_map_reuse_across_meshes_and_empty_context(self, axis_type):
    @jax.shard_map(in_specs=P('x'), out_specs=P('x'))
    def scale(x):
      return x * 2.0

    m1 = jtu.create_mesh((2,), ('x',), axis_types=(axis_type,))
    m2 = jtu.create_mesh((4,), ('x',), axis_types=(axis_type,))
    x1 = jax.device_put(jnp.arange(8.0), NamedSharding(m1, P('x')))
    x2 = jax.device_put(jnp.arange(8.0), NamedSharding(m2, P('x')))

    with jax.set_mesh(m1):
      out1 = scale(x1)
      self.assertAllClose(out1, jnp.arange(8.0) * 2.0)
      self.assertEqual(out1.sharding, NamedSharding(m1, P('x')))
    with jax.set_mesh(m2):
      out2 = scale(x2)
      self.assertAllClose(out2, jnp.arange(8.0) * 2.0)
      self.assertEqual(out2.sharding, NamedSharding(m2, P('x')))
    with self.assertRaisesRegex(ValueError, 'context mesh cannot be empty'):
      scale(x1)

  def test_smap_reuse_across_meshes(self):
    @jax.smap(in_axes=0, out_axes=0, axis_name='x')
    def scale(x):
      return x * 2.0

    m1 = jtu.create_mesh((2,), ('x',))
    m2 = jtu.create_mesh((4,), ('x',))
    with jax.set_mesh(m1):
      x1 = jax.device_put(jnp.arange(8.0), P('x'))
      out1 = scale(x1)
      self.assertAllClose(out1, jnp.arange(8.0) * 2.0)
      self.assertEqual(out1.sharding, NamedSharding(m1, P('x')))
    with jax.set_mesh(m2):
      x2 = jax.device_put(jnp.arange(8.0), P('x'))
      out2 = scale(x2)
      self.assertAllClose(out2, jnp.arange(8.0) * 2.0)
      self.assertEqual(out2.sharding, NamedSharding(m2, P('x')))

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_shard_map_nested_and_top_level_reuse(self, mesh):
    @jax.shard_map(in_specs=P('y'), out_specs=P('y'))
    def inner(x):
      return x + 1.0

    @jax.shard_map(in_specs=P('y'), out_specs=P('y'))
    def inner_vmap(x):
      return x + 1.0

    x_2d = jax.device_put(jnp.ones((4, 4)), NamedSharding(mesh, P('x', 'y')))
    x_1d = jax.device_put(jnp.ones((4,)), NamedSharding(mesh, P('y')))

    out_nested = jax.shard_map(
        lambda a: inner(a[0])[None],
        in_specs=P('x', None),
        out_specs=P('x', None),
        axis_names={'x'},
    )(x_2d)
    self.assertAllClose(out_nested, jnp.full((2, 4), 2.0))
    self.assertAllClose(inner(x_1d), jnp.full((4,), 2.0))

    self.assertAllClose(jax.vmap(inner_vmap)(x_2d), jnp.full((4, 4), 2.0))
    jaxpr = jax.make_jaxpr(inner_vmap)(x_1d)
    self.assertEqual(
        jaxpr.eqns[0].params['newly_manual_axes'], frozenset({'x', 'y'})
    )

    # Reverse order: top-level call followed by vmap over an explicit axis.
    @jax.shard_map(in_specs=P('y'), out_specs=P('y'))
    def inner_top_then_vmap(x):
      return x + 1.0

    self.assertAllClose(inner_top_then_vmap(x_1d), jnp.full((4,), 2.0))
    self.assertAllClose(
        jax.vmap(inner_top_then_vmap)(x_2d), jnp.full((4, 4), 2.0)
    )


class FunSpec(NamedTuple):
  name: str
  num_inputs: int
  fun: Callable
  out_rep: Callable
  valid_types: Callable | None = None

fun_specs = [
    FunSpec('id', 1, lambda x: x, lambda r: r),
    FunSpec('flip', 2, lambda x, y: (y, x), lambda r_x, r_y: (r_y, r_x)),
    FunSpec('transpose', 1, lambda x: x.T, lambda r: r),
    FunSpec('ravel', 1, lambda x: x.ravel(), lambda r: r),
    FunSpec(
        'dot', 2, jnp.dot, lambda r1, r2: r1 & r2,
        lambda x1, x2: (x1.shape and x2.shape and
                        not (x1.ndim >= 2 and x2.ndim > 2) and
                        x1.shape[-1] == x2.shape[-2 if x2.ndim > 1 else 0]),
             ),
    FunSpec(
        'sin_dot_sin', 2,
        lambda x1, x2: jnp.sin(jnp.dot(jnp.sin(x1), x2)),
        lambda r1, r2: r1 & r2,
        lambda x1, x2: (x1.shape and x2.shape and
                        not (x1.ndim >= 2 and x2.ndim > 2) and
                        x1.shape[-1] == x2.shape[-2 if x2.ndim > 1 else 0])),
    FunSpec('relu', 1, lambda x: jax.nn.relu(x + 1) - 1, lambda r: r),
]

input_shapes = [
    jax.ShapeDtypeStruct(shape, jnp.dtype('float32'))
    # TODO(mattjj): 0 axis sizes lead to XLA sigfpe, file bug!
    for k in range(1, 4) for shape in it.permutations(range(1, 4), k)
    if not shape or len(set(shape)) > 1  # skip all-equal shapes, boring!
]

mesh_shapes = [
    (1,),
    (1, 1),
    (1, 2),
    (2, 2),
    (2, 4),
    (4, 2),
]

# Reference implementation of shard_map.

ShapeDtypeDuck = Any  # has shape and dtype attributes
Specs = Any  # pytree of PartitionSpec

def shmap_reference(
    body_in_types: Sequence[ShapeDtypeDuck],
    body_out_types: Sequence[ShapeDtypeDuck],
    out_types: Sequence[ShapeDtypeDuck],
    f: Callable, mesh: Mesh, in_specs: Specs, out_specs: Specs
  ) -> Callable:
  def f_shmapped(*args):
    outs = jax.tree.map(lambda y: jnp.zeros(y.shape, y.dtype), out_types)
    getters = [make_indexer(mesh, s, x) for s, x in zip(in_specs, args)]
    putters = jax.tree.map(partial(make_indexer, mesh), out_specs, outs)
    for idx in it.product(*map(range, mesh.shape.values())):
      args_shards = [x[indexer(idx)] for x, indexer in zip(args, getters)]
      assert all(x.shape == r.shape for x, r in zip(args_shards, body_in_types))
      out_shards = f(*args_shards)
      assert jax.tree.all(jax.tree.map(lambda y, r: y.shape == r.shape,
                                                 out_shards, body_out_types))
      outs = jax.tree.map(lambda y, out, indexer: out.at[indexer(idx)].set(y),
                          out_shards, outs, putters)
    return outs
  return f_shmapped

def make_indexer(mesh: Mesh, spec: P, x: Any
                 ) -> Callable[[tuple[int, ...]], tuple[slice, ...]]:
  block_shape = [d // math.prod(mesh.shape[ax] for ax in (elt or ()))
                 for d, elt in zip(x.shape, spec)]
  def indexer(idx):
    starts = [0 if el is None else
              idx[list(mesh.shape).index(el)] if type(el) is not tuple else
              sum(idx[list(mesh.shape).index(el[i])]
                  * math.prod(mesh.shape[e] for e in el[i+1:]) for i in range(len(el)))
              for el in spec]
    return tuple(slice(start * size, (start + 1) * size)
                 for start, size in zip(starts, block_shape))
  return indexer


# The code below is similar to named_cases_from_sampler in test_util.py, but it
# uses generators instead of passing a "select" function around.

# To sample test cases efficiently, we construct a generator which yields to the
# caller to choose one of an iterable's options. That is, we can read 'yield' in
# this code as 'choose one'. To call functions which themselves need to make
# choices, we use 'yield from'. That is, we can read 'yield from' in this code
# as 'call this choice-making function'.
Option = Any
CaseSpec = tuple  # first element is a string test name
Chooser = Generator[Iterable[Option], Option, CaseSpec]

def sample_shmap() -> Chooser:
  spec = yield fun_specs
  mesh_shape = yield mesh_shapes
  axis_names = ('i', 'j', 'k', 'l')[:len(mesh_shape)]
  mesh = SimpleNamespace(shape=dict(zip(axis_names, mesh_shape)),
                         axis_names=axis_names)
  in_types = (tys for tys in it.product(input_shapes, repeat=spec.num_inputs)
              if not spec.valid_types or spec.valid_types(*tys))
  body_in_types = yield in_types
  body_out_types = jax.eval_shape(spec.fun, *body_in_types)
  in_types, in_specs = yield from make_in_specs(mesh, body_in_types)
  args = [np.arange(ty.size, dtype=ty.dtype).reshape(ty.shape) / ty.size
          for ty in in_types]
  out_reps = spec.out_rep(*map(partial(unmentioned, mesh), in_specs))
  out_specs = yield from make_out_specs(mesh, body_out_types, out_reps)
  out_types = jax.tree.map(partial(dilate, mesh), out_specs, body_out_types)
  ref = partial(shmap_reference, body_in_types, body_out_types, out_types)
  in_str = '(' + ','.join(jax.core.ShapedArray(t.shape, t.dtype).str_short()
                          for t in in_types) + ')'
  jit = yield [True, False]
  name = f'{spec.name}_{mesh.shape}_jit={jit}_{in_specs}_{out_specs}_{in_str}'
  return name, spec.fun, mesh.shape, jit, in_specs, out_specs, args, ref

def unmentioned(mesh: Mesh, pspec: P) -> set[core.AxisName]:
  return set(mesh.axis_names) - {n for ns in pspec if ns is not None
                                 for n in (ns if type(ns) is tuple else [ns])}


# To drive the sampler, we have `sample` function which just runs a loop.
def sample(num: int, make_gen: Callable[[], Chooser]) -> Iterator[CaseSpec]:
  rng = np.random.RandomState(0)
  seen: set[str] = set()
  while len(seen) < num:
    name, *case = sample_one(rng, make_gen())
    if name not in seen:
      seen.add(name)
      yield case

# To sample one test spec, we run the generator, getting back sequences of
# options from it and sending in our choices from those options until finally a
# test case spec is produced.
def sample_one(rng: np.random.RandomState, gen: Chooser) -> CaseSpec:
  lst = list(next(gen))
  try:
    while True:
      choice = lst[rng.randint(len(lst))]
      lst = list(gen.send(choice))
  except StopIteration as e:
    return e.value

# Next are some choice-making functions for shard_map test specifications.

MeshDuck = Any  # same attributes as a Mesh

def make_in_specs(mesh: MeshDuck, in_types: Sequence[ShapeDtypeDuck]
                  ) -> Chooser:
  pairs = []
  for ty in in_types:
    pair = yield from make_in_spec(mesh, ty)
    pairs.append(pair)
  return tuple(zip(*pairs))

def make_in_spec(mesh: Mesh, in_type_base: ShapeDtypeDuck) -> Chooser:
  assert len(list(powerset(mesh.shape)))
  subset = yield powerset(mesh.shape)
  elts = yield partitions(subset, len(in_type_base.shape))
  partition_spec = P(*(tuple(e) if e else None for e in elts))
  new_type = dilate(mesh, partition_spec, in_type_base)
  return new_type, partition_spec

def dilate(mesh: Mesh, spec: P, shape: ShapeDtypeDuck) -> ShapeDtypeDuck:
  new_shape = tuple(d * math.prod(mesh.shape[ax] for ax in (elt or ()))
                    for d, elt in zip(shape.shape, spec))
  return jax.ShapeDtypeStruct(new_shape, shape.dtype)

def make_out_specs(
    mesh: MeshDuck, out_types: ShapeDtypeDuck | Sequence[ShapeDtypeDuck],
    out_reps: set[core.AxisName] | Sequence[set[core.AxisName]]
  ) -> Chooser:
  if type(out_types) is not tuple:
    out_spec = yield from make_out_spec(mesh, out_types, out_reps)
    return out_spec
  else:
    out_specs = []
    for ty, rep in zip(out_types, out_reps):
      out_spec = yield from make_out_spec(mesh, ty, rep)
      out_specs.append(out_spec)
    return tuple(out_specs)

def make_out_spec(
    mesh: Mesh, out_type: ShapeDtypeDuck, out_rep: set[core.AxisName]
  ) -> Chooser:
  subset = yield (s for s in powerset(mesh.shape)
                  if out_rep | set(s) == set(mesh.shape))
  elts = yield partitions(subset, len(out_type.shape))
  return P(*(tuple(e) if e else None for e in elts))

# Combinatorial helper functions

def partitions[T](s: Sequence[T], k: int) -> Iterator[list[list[T]]]:
  for indices in it.product(range(k), repeat=len(s)):
    outs: list[list[T]] = [[] for _ in range(k)]
    for i, elt in zip(indices, s):
      outs[i].append(elt)
    yield outs

def powerset[T](s: Iterable[T]) -> Iterator[Sequence[T]]:
  s = list(s)
  return it.chain.from_iterable(it.combinations(s, r) for r in range(len(s)+1))

# Vmap test helpers

Arr = Any

def sample_shmap_batched(bdim_size: int) -> Chooser:
  name, *shmap_specs, args, ref = yield from sample_shmap()
  bdims = yield all_bdims(*map(op.attrgetter('shape'), args))
  batch_args = map(partial(batchify_arg, bdim_size), bdims, args)
  return name + f'_vmap_{bdims}', bdims, *shmap_specs, batch_args, ref

def all_bdims(*shapes: tuple[int, ...]
              ) -> Iterator[Sequence[int | None]]:
  bdims = ((None, *range(len(shape) + 1)) for shape in shapes)
  return (t for t in it.product(*bdims) if not all(e is None for e in t))

def batchify_arg(size: int, bdim: int | None, x: Arr) -> Arr:
  if bdim is None:
    return x
  else:
    iota = np.arange(1, size + 1, dtype=x.dtype).reshape(
        [1 if i != bdim else -1 for i in range(len(x.shape) + 1)])
    return np.expand_dims(x, bdim) * iota

def args_slicer(args: Sequence[Arr], bdims: Sequence[int | None]
                ) -> Callable[[int], Sequence[Arr]]:
  def slicer(x, bdim):
    if bdim is None:
      return lambda _: x
    else:
      return lambda i: x.take(indices=i, axis=bdim)
  slicers = map(slicer, args, bdims)
  return lambda i: [sl(i) for sl in slicers]


class ShardMapSystematicTest(jtu.JaxTestCase):

  @staticmethod
  def make_mesh(mesh_shape):
    return jtu.create_mesh(tuple(mesh_shape.values()), tuple(mesh_shape))

  @parameterized.parameters(
      sample(jtu.NUM_GENERATED_CASES.value, sample_shmap))
  def test_eager_against_ref(self, fun, mesh, _, in_specs, out_specs, args, ref):
    mesh = self.make_mesh(mesh)
    args = map(jnp.array, args)
    out = shard_map(fun, mesh=mesh, in_specs=in_specs,
                    out_specs=out_specs)(*args)
    expected = ref(fun, mesh, in_specs, out_specs)(*args)
    self.assertAllClose(expected, out, check_dtypes=False)

  @parameterized.parameters(
      sample(jtu.NUM_GENERATED_CASES.value, sample_shmap))
  def test_jit_against_ref(self, fun, mesh, _, in_specs, out_specs, args, ref):
    mesh = self.make_mesh(mesh)
    args = map(jnp.array, args)
    out = jax.jit(shard_map(fun, mesh=mesh, in_specs=in_specs,
                            out_specs=out_specs))(*args)
    expected = ref(fun, mesh, in_specs, out_specs)(*args)
    self.assertAllClose(expected, out, check_dtypes=False)

  @parameterized.parameters(
      (*params, check_rep)
      for params in sample(jtu.NUM_GENERATED_CASES.value, sample_shmap)
      for check_rep in [True, False]
  )
  @jax.default_matmul_precision("float32")
  @jtu.skip_on_flag("jax_skip_slow_tests", True)
  def test_grads(self, fun, mesh, jit, in_specs, out_specs, args, _, check_rep):
    mesh = self.make_mesh(mesh)
    args = map(jnp.array, args)
    f = shard_map(fun, mesh=mesh, in_specs=in_specs,
                  out_specs=out_specs, check_vma=check_rep)
    if jit:
      f = jax.jit(f)
    jtu.check_grads(f, args, order=2, atol=1e-2, rtol=1e-2)

  @parameterized.parameters(
      sample(jtu.NUM_GENERATED_CASES.value, sample_shmap))
  @jax.default_matmul_precision("float32")
  @jtu.skip_on_flag("jax_skip_slow_tests", True)
  def test_grads_closure(self, fun, mesh, jit, in_specs, out_specs, args, _):
    mesh = self.make_mesh(mesh)
    no_sharding = [all(elt is None for elt in spec) for spec in in_specs]
    args, closed_over_args = partition_list(no_sharding, args)
    in_specs, _ = partition_list(no_sharding, in_specs)
    def f(x, *closed_over_args):
      @partial(shard_map, mesh=mesh, in_specs=(*in_specs,), out_specs=out_specs)
      def g(*args):
        args = [x * arg for arg in args]
        args = merge_lists(no_sharding, args, closed_over_args)
        return fun(*args)
      if jit:
        g = jax.jit(g)
      return g(*args)
    jtu.check_grads(f, (0.2, *closed_over_args), order=2, atol=1e-2, rtol=1e-2)

  @parameterized.parameters(
      sample(jtu.NUM_GENERATED_CASES.value,
             partial(sample_shmap_batched, 5)))
  def test_vmap(self, bdims, fun, mesh, jit, in_specs, out_specs, args, ref):
    mesh = self.make_mesh(mesh)
    args = map(jnp.array, args)

    f = shard_map(fun, mesh=mesh, in_specs=in_specs, out_specs=out_specs)
    if jit:
      f = jax.jit(f)
    ans = jax.vmap(f, bdims)(*args)

    args_slice = args_slicer(args, bdims)
    expected_slices = [f(*args_slice(i)) for i in range(5)]
    treedef = jax.tree.structure(ans)
    if tree_util.treedef_is_strict_leaf(treedef):
      expected = jnp.stack(expected_slices)
    else:
      slices = map(jnp.stack, zip(*expected_slices))
      expected = jax.tree.unflatten(treedef, slices)
    tol = 1e-2 if jtu.test_device_matches(['tpu', 'gpu']) else None
    self.assertAllClose(ans, expected, check_dtypes=False, atol=tol, rtol=tol)

  @parameterized.parameters(
      sample(jtu.NUM_GENERATED_CASES.value,
             partial(sample_shmap_batched, 5)))
  def test_vmap_closure(self, bdims, fun, mesh, jit, in_specs, out_specs, args, _):
    mesh = self.make_mesh(mesh)
    args = map(jnp.array, args)

    no_sharding = [all(elt is None for elt in spec) for spec in in_specs]
    args, closed_over_args = partition_list(no_sharding, args)
    in_specs, _ = partition_list(no_sharding, in_specs)
    explicit_bdims, closed_over_bdims = partition_list(no_sharding, bdims)

    def f(x, *closed_over_args):
      @partial(shard_map, mesh=mesh, in_specs=(*in_specs,), out_specs=out_specs)
      def g(*args):
        args = [x * arg for arg in args]
        args = merge_lists(no_sharding, args, closed_over_args)
        return fun(*args)
      if jit:
        g = jax.jit(g)
      if any(d is not None for d in explicit_bdims):
        return jax.vmap(g, explicit_bdims)(*args)
      else:
        return g(*args)

    xs = jnp.arange(5., dtype='float32')
    ans = jax.vmap(f, (0, *closed_over_bdims))(xs, *closed_over_args)

    args_slice = args_slicer((xs, *closed_over_args), (0, *closed_over_bdims))
    expected_slices = [f(*args_slice(i)) for i in range(5)]
    treedef = jax.tree.structure(ans)
    if tree_util.treedef_is_strict_leaf(treedef):
      expected = jnp.stack(expected_slices)
    else:
      slices = map(jnp.stack, zip(*expected_slices))
      expected = jax.tree.unflatten(treedef, slices)
    tol = 1e-2 if jtu.test_device_matches(['gpu', 'tpu']) else None
    self.assertAllClose(ans, expected, check_dtypes=False, atol=tol, rtol=tol)

@jtu.pytest_mark_if_available('multiaccelerator')
class CustomPartitionerTest(jtu.JaxTestCase):

  def skip_if_custom_partitioning_not_supported(self):
    if jtu.is_cloud_tpu():
      raise unittest.SkipTest("Custom partitioning is not supported on libtpu.")

  def test_custom_partitioning(self):
    self.skip_if_custom_partitioning_not_supported()

    mesh, a, _ = create_inputs(P('z', ('x', 'y')), P(None, None))
    assert a.addressable_data(0).shape == (4, 2)

    def partition(mesh, arg_shapes, result_shape):
      def lower_fn(x):
        return x

      return (
          mesh,
          lower_fn,
          arg_shapes[0].sharding,
          (arg_shapes[0].sharding,),
      )

    def infer_sharding_from_operands(mesh, arg_shapes, result_shape):
      return arg_shapes[0].sharding

    def propagate_user_sharding(mesh, user_shape):
      return user_shape.sharding

    @custom_partitioning
    def f(x):
      return x

    f.def_partition(
        infer_sharding_from_operands=infer_sharding_from_operands,
        partition=partition,
        propagate_user_sharding=propagate_user_sharding,
        sharding_rule='i -> i',
    )

    @jax.jit
    def fwd(a):
      c = shard_map(
          f,
          mesh=mesh,
          check_vma=False,
          in_specs=(P('z', ('x', 'y')),),
          out_specs=P('z', ('x', 'y')))(a)
      return c

    c = fwd(a)
    self.assertEqual(c.addressable_data(0).shape, (4, 2))

  def test_partially_sharded_dim_with_auto(self):
    mesh = jtu.create_mesh((4, 2), ('i', 'j'))

    def g(x):
      return jnp.sum(x)[None]

    @jax.jit
    def f(x):
      x = jax.lax.with_sharding_constraint(x, NamedSharding(mesh, P(('i', 'j'))))
      re = shard_map(g, mesh=mesh, in_specs=P('i'), out_specs=P('i'),
                     check_vma=False, axis_names={'i'})(x)
      re = jax.lax.with_sharding_constraint(re, NamedSharding(mesh, P(('i', 'j'))))
      return re

    self.assertAllClose(f(jnp.arange(8.)), jnp.array([1.,  5.,  9., 13.]))


def smap_ref(f, in_axes, out_axes, axis_name, axis_size):
  del axis_name  # no collectives
  def smapped(*args):
    split_args = zip(*[split_arg(x, d, axis_size) for x, d in zip(args, in_axes)])
    split_result = [f(*xs) for xs in split_args]
    return concat_result(split_result, out_axes)
  return smapped

def split_arg(x, d, axis_size):
  if d is None:
    x = np.tile(x, [axis_size] + [1] * (x.ndim - 1))
  return np.split(x, axis_size, d or 0)

def concat_result(results, out_axes):
  if not isinstance(results[0], (list, tuple)):
    return results[0] if out_axes is None else np.concatenate(results, out_axes)
  return [res[0] if d is None else np.concatenate(res, d)
          for res, d in zip(zip(*results), out_axes)]

def sample_smap() -> Chooser:
  spec = yield fun_specs
  mesh_shape = yield mesh_shapes
  axis_names = ('i', 'j', 'k', 'l')[:len(mesh_shape)]
  mesh = SimpleNamespace(shape=dict(zip(axis_names, mesh_shape)),
                         axis_names=axis_names)
  axis_name = yield axis_names
  body_in_types = yield (tys for tys in it.product(input_shapes, repeat=spec.num_inputs)
                         if not spec.valid_types or spec.valid_types(*tys))
  in_axes = yield from sample_in_axes(body_in_types)
  out_rep = spec.out_rep(*[ax is None for ax in in_axes])
  body_out_type = jax.eval_shape(spec.fun, *body_in_types)
  out_axes = yield from sample_out_axes(out_rep, body_out_type)
  in_str = '(' + ','.join(jax.core.ShapedArray(t.shape, t.dtype).str_short()
                          for t in body_in_types) + ')'
  name = f'{spec.name}_{mesh.shape}_{in_axes}_{out_axes}_{axis_name}_{in_str}'
  in_types = [ty.update(shape=dilate_axis(ty.shape, d, mesh.shape[axis_name]))
              for ty, d in zip(body_in_types, in_axes)]
  args = [np.arange(ty.size, dtype=ty.dtype).reshape(ty.shape) / ty.size
          for ty in in_types]
  return name, spec, mesh.shape, in_axes, out_axes, axis_name, args

def sample_in_axes(body_in_types) -> Chooser:
  in_axes = []
  for ty in body_in_types:
    in_axes.append((yield [None, *range(ty.ndim)]))
  return tuple(in_axes)

def sample_out_axes(out_rep, body_out_type) -> Chooser:
  if not isinstance(body_out_type, (list, tuple)):
    out_axes = yield [None] * out_rep + list(range(body_out_type.ndim))
  else:
    out_axes_ = []
    for ty, r in zip(body_out_type, out_rep):
      out_axes_.append((yield [None] * r + list(range(ty.ndim))))
    out_axes = tuple(out_axes_)
  return out_axes

def dilate_axis(shape: tuple[int, ...], i: int | None, size: int) -> tuple[int, ...]:
  if i is None:
    return shape
  shp = list(shape)
  shp[i] *= size
  return tuple(shp)

class SmapSystematicTest(jtu.JaxTestCase):

  @staticmethod
  def make_mesh(mesh_shape):
    return jtu.create_mesh(tuple(mesh_shape.values()), tuple(mesh_shape))

  @parameterized.parameters(
      sample(jtu.NUM_GENERATED_CASES.value, sample_smap))
  def test_against_ref(self, fun_spec, mesh_shape, in_axes, out_axes, axis_name, args):
    fun = fun_spec.fun
    mesh = self.make_mesh(mesh_shape)
    args = map(jnp.array, args)

    with jax.set_mesh(mesh):
      fun_ = jax.smap(fun, in_axes=in_axes, out_axes=out_axes,
                      axis_name=axis_name)
      out = jax.jit(fun_)(*args)

    fun_ref = smap_ref(fun, in_axes=in_axes, out_axes=out_axes, axis_name=axis_name,
                       axis_size=mesh_shape[axis_name])
    expected = fun_ref(*args)

    self.assertAllClose(out, expected, check_dtypes=False)


class SdyIntegrationTest(jtu.JaxTestCase):

  # Verify we can lower to a `ManualComputationOp`.
  def test_shardy_collective_permute(self):
    mesh = jtu.create_mesh((2,), ('x',))
    a = jax.device_put(
        jnp.arange(8 * 8).reshape((8, 8)),
        jax.sharding.NamedSharding(mesh, P('x', None)),
    )

    @jax.jit
    @partial(
        shard_map, mesh=mesh, in_specs=(P('x', None),), out_specs=P('x', None)
    )
    def fwd(a):
      axis_size = lax.axis_size('x')
      perm = [(j, (j + 1) % axis_size) for j in range(axis_size)]
      return lax.ppermute(a, 'x', perm=perm)

    self.assertIn('sdy.manual_computation', jax.jit(fwd).lower(a).as_text())


if __name__ == '__main__':
  absltest.main(testLoader=jtu.JaxTestLoader())
