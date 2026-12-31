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

import functools
import math

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import lax
from jax._src import ad_util
from jax._src import config
from jax._src import core
from jax._src import dtypes
from jax._src import test_util as jtu
from jax._src.lax import parallel
from jax._src.layout import Layout
from jax._src.ad_checkpoint import remat, checkpoint_name
from jax._src.interpreters import pxla
from jax._src.pjit import with_layout_constraint
from jax._src.random import prng
from jax._src.shard_map import shard_map_p
import jax.numpy as jnp
from jax.sharding import AxisType
from jax.sharding import NamedSharding, PartitionSpec as P
import numpy as np

config.parse_flags_with_absl()

jtu.request_cpu_devices(8)


@jtu.pytest_mark_if_available('multiaccelerator')
class ShardMapPartitioningTest(jtu.JaxTestCase):

  def setUp(self):
    super().setUp()
    self.enterContext(config.jax_partitioning(True))

  @parameterized.product(
      op=((jnp.sum, np.sum), (jnp.max, np.max), (jnp.min, np.min)),
      case=(
          (None, P('x', 'y'), P(), True),
          (0, P('x', 'y'), P('y'), True),
          (0, P(('x', 'y'), None), P(None), True),
          (1, P(('x', 'y'), None), P(('x', 'y')), False),
      ),
  )
  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_reduce(self, op, case, mesh):
    jnp_op, np_op = op
    axis, in_spec, out_spec, has_ar = case
    np_inp = np.arange(32, dtype=np.float32).reshape(4, 8)
    arr = jax.device_put(np_inp, in_spec)

    @jax.jit
    def f(x):
      y = jnp_op(x, axis=axis)
      self.assertEqual(jax.typeof(y).sharding.spec, out_spec)
      return y

    with mesh.jax_partitioning(False):
      self.assertNotIn('sdy.manual_computation', f.lower(arr).as_text())
      expected = f(arr)

    lowered_text = f.lower(arr).as_text()
    self.assertIn('sdy.manual_computation', lowered_text)
    self.assertEqual('all_reduce' in lowered_text, has_ar)

    out = f(arr)
    self.assertEqual(out.sharding, NamedSharding(mesh, out_spec))
    self.assertArraysEqual(out, np_op(np_inp, axis=axis))
    self.assertArraysEqual(out, expected)

  @parameterized.product(
      op=(
          (lax.reduce_sum, np.sum),
          (lax.reduce_max, np.max),
          (lax.reduce_min, np.min),
      ),
      case=(
          ((4, 8), P('x', None), (0,), P('x'), True, False),
          ((2, 2, 8), P('x', 'y', None), (0, 1), P(('y', 'x')), True, False),
          ((2, 8), P('x', 'y'), (0,), P(('y', 'x')), True, False),
          ((2, 2, 8), P('x', 'y', None), (0, 1), P('x'), True, True),
          ((4, 8), P('x', 'y'), (0,), P(None), False, True),
          ((4, 8), P('x', 'y'), (0,), P(('x', 'y')), True, False),
          ((4, 8), P('x', None), (0,), P(('x', 'y')), True, False),
          ((2, 2, 4, 4), P('x', 'y', None, None), (0, 1), P('x', 'y'),
           True, False),
          (
              (4, 8),
              P(None, 'y', reduced={'x'}),
              (0,),
              P('y', reduced={'x'}),
              False,
              False,
          ),
      ),
  )
  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_reduce_scatter(self, op, case, mesh):
    lax_op, np_op = op
    shape, in_spec, axes, out_spec, is_rs, has_ar = case
    np_inp = np.arange(math.prod(shape), dtype=np.float32).reshape(shape)
    arr = jax.device_put(np_inp, in_spec)
    out_s = None if out_spec.reduced else out_spec

    @jax.jit
    def f(x):
      y = lax_op(x, axes=axes, out_sharding=out_s)
      self.assertEqual(jax.typeof(y).sharding.spec, out_spec)
      return y

    with mesh.jax_partitioning(False):
      self.assertNotIn('sdy.manual_computation', f.lower(arr).as_text())
      expected = f(arr)

    lowered_text = f.lower(arr).as_text()
    self.assertIn('sdy.manual_computation', lowered_text)
    self.assertEqual('reduce_scatter' in lowered_text, is_rs)
    self.assertEqual('all_reduce' in lowered_text, has_ar)

    out = f(arr)
    self.assertEqual(out.sharding, NamedSharding(mesh, out_spec))
    self.assertArraysEqual(out, np_op(np_inp, axis=axes))
    self.assertArraysEqual(out, expected)

  @parameterized.parameters(
      (
          P(None, None),
          P(None, None, unreduced={'x'}),
          P(None, 'y'),
          ('dynamic_slice', 'all_reduce'),
          ('all_gather', 'reduce_scatter'),
      ),
      (
          P(None, None),
          P(None, None, unreduced={'x'}),
          P('x', 'y'),
          ('dynamic_slice', 'reduce_scatter'),
          ('all_gather', 'all_reduce'),
      ),
      (
          P(None, None),
          P(None, None, unreduced={'x', 'y'}),
          P('z', None),
          ('dynamic_slice', 'all_reduce'),
          ('all_gather', 'reduce_scatter'),
      ),
      (
          P('z', None),
          P('z', None, unreduced={'x'}),
          P('z', 'y'),
          ('dynamic_slice', 'all_reduce'),
          ('all_gather', 'reduce_scatter'),
      ),
      (
          P('z', None),
          P('z', None, unreduced={'x'}),
          P(('z', 'y'), None),
          ('dynamic_slice', 'all_reduce'),
          ('all_gather', 'reduce_scatter'),
      ),
      (
          P(None, None),
          P(None, None, unreduced={'x'}),
          P(('y', 'x'), None),
          ('dynamic_slice', 'reduce_scatter'),
          ('all_gather', 'all_reduce'),
      ),
      (
          P(None, 'z'),
          P(None, 'z', unreduced={'x'}),
          P(('x', 'y'), 'z'),
          ('dynamic_slice', 'reduce_scatter'),
          ('all_gather', 'all_reduce', 'collective_permute'),
      ),
      (
          P(None, None),
          P(None, None, unreduced={'x', 'z'}),
          P(('x', 'y'), None),
          ('dynamic_slice', 'reduce_scatter', 'all_reduce'),
          ('all_gather', 'collective_permute'),
      ),
      (
          P('z', None),
          P('z', None, unreduced={'x'}),
          P(('x', 'z'), None),
          ('reduce_scatter', 'collective_permute'),
          ('all_gather', 'all_reduce'),
      ),
      (
          P('z', None),
          P('z', None, unreduced={'x'}),
          P(None, 'z'),
          ('all_reduce', 'all_to_all'),
          ('all_gather', 'reduce_scatter'),
      ),
      (
          P('z', None),
          P('z', None, unreduced={'x'}),
          P(None, None),
          ('all_reduce', 'all_gather'),
          ('reduce_scatter',),
      ),
  )
  @jtu.with_explicit_mesh((2, 2, 2), ('x', 'y', 'z'))
  def test_reshard_unreduced(
      self, arg_spec, unreduced_spec, out_spec, present_ops, absent_ops, mesh):
    np_x = np.arange(16, dtype=np.float32).reshape(4, 4)
    np_w = (np.arange(16, dtype=np.float32).reshape(4, 4) + 1.0) / 16.0
    x = jax.device_put(np_x, arg_spec)
    w = jax.device_put(np_w, out_spec)

    @jax.jit
    def make_unreduced(a):
      return jax.reshard(a, unreduced_spec)

    @jax.jit
    def reshard_out(u):
      y = jax.reshard(u, out_spec)
      self.assertEqual(jax.typeof(y).sharding.spec, out_spec)
      return y

    def loss(a, weights):
      u = jax.reshard(a, unreduced_spec)
      y = jax.reshard(u, out_spec)
      return (y * weights).sum()

    grad_fn = jax.jit(jax.grad(loss))

    u = make_unreduced(x)
    lowered_text = reshard_out.lower(u).as_text()
    self.assertIn('sdy.manual_computation', lowered_text)
    for op_name in present_ops:
      self.assertIn(op_name, lowered_text)
    for op_name in absent_ops:
      self.assertNotIn(op_name, lowered_text)
    if 'dynamic_slice' in present_ops and 'all_reduce' in present_ops:
      self.assertLess(
          lowered_text.index('dynamic_slice'), lowered_text.index('all_reduce'))

    with mesh.jax_partitioning(False):
      expected = reshard_out(u)
      expected_grad = grad_fn(x, w)

    out = reshard_out(u)
    self.assertEqual(out.sharding, NamedSharding(mesh, out_spec))
    self.assertArraysEqual(out, np_x)
    self.assertArraysEqual(out, expected)

    grad_out = grad_fn(x, w)
    self.assertEqual(grad_out.sharding, NamedSharding(mesh, arg_spec))
    self.assertAllClose(grad_out, np_w)
    self.assertAllClose(grad_out, expected_grad)

  @jtu.with_explicit_mesh((2, 2, 2), ('x', 'y', 'z'))
  def test_reshard_unreduced_partial_and_unsupported(self, mesh):
    np_x = np.arange(16, dtype=np.float32).reshape(4, 4)
    x = jax.device_put(np_x, P(None, None))

    @jax.jit
    def partial_reduce(a):
      u = jax.reshard(a, P(None, None, unreduced={'x', 'z'}))
      y = jax.reshard(u, P(None, 'y', unreduced={'z'}))
      self.assertEqual(
          jax.typeof(y).sharding.spec, P(None, 'y', unreduced={'z'}))
      return jax.reshard(y, P(None, 'y'))

    with mesh.jax_partitioning(False):
      expected = partial_reduce(x)

    out = partial_reduce(x)
    self.assertEqual(out.sharding, NamedSharding(mesh, P(None, 'y')))
    self.assertArraysEqual(out, np_x)
    self.assertArraysEqual(out, expected)

    x_z = jax.device_put(np_x, P('z', None))
    @jax.jit
    def f_bad(a):
      u = jax.reshard(a, P('z', None, unreduced={'x'}))
      return jax.reshard(u, P('x', None))

    with self.assertRaises(NotImplementedError):
      f_bad.lower(x_z)

  @jtu.with_explicit_mesh((4, 2), ('x', 'y'))
  def test_reduce_scatter_asymmetric_permute(self, mesh):
    np_a = np.arange(32, dtype=np.float32).reshape(4, 8)
    a = jax.device_put(np_a, P('x', 'y'))

    @jax.jit
    def f(v):
      return lax.reduce_sum(v, (0,), out_sharding=P(('x', 'y')))

    with mesh.jax_partitioning(False):
      expected = f(a)

    hlo = f.lower(a).as_text()
    self.assertIn('reduce_scatter', hlo)
    self.assertIn('collective_permute', hlo)
    self.assertNotIn('all_reduce', hlo)

    out = f(a)
    self.assertEqual(out.sharding, NamedSharding(mesh, P(('x', 'y'))))
    self.assertArraysEqual(out, expected)

  @jtu.with_explicit_mesh((2,), ('x',))
  def test_unreduced_reshard_squeezes_without_reduce(self, mesh):
    np_inp = np.arange(8, dtype=np.float32).reshape(2, 4)
    u = jax.reshard(
        jax.device_put(np_inp, P(None, None)), P(None, None, unreduced={'x'})
    )

    @jax.jit
    def f(a):
      return jax.reshard(a, P('x', None))

    hlo = f.lower(u).as_text()
    self.assertIn('stablehlo.reshape', hlo)
    self.assertIn('stablehlo.reduce_scatter', hlo)
    self.assertNotIn('stablehlo.reduce(', hlo)
    self.assertArraysEqual(f(u), np_inp)

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_reduce_squeezes_size_one_shard(self, mesh):
    np_inp = np.arange(8, dtype=np.float32).reshape(2, 4)
    arr = jax.device_put(np_inp, P('x', 'y'))

    @jax.jit
    def f(a):
      return lax.reduce_sum(a, axes=(0,))

    hlo = f.lower(arr).as_text()
    self.assertIn('stablehlo.reshape', hlo)
    self.assertIn('stablehlo.all_reduce', hlo)
    self.assertNotIn('stablehlo.reduce(', hlo)
    self.assertArraysEqual(f(arr), np.sum(np_inp, axis=0))

  @jtu.with_explicit_mesh((2, 2), ('m', 'e'))
  def test_manual_collectives_under_partial_shard_map(self, mesh):
    np_x = np.arange(16, dtype=np.float32).reshape(2, 8)
    arr = jax.device_put(np_x, P('m', 'e'))

    @jax.jit
    @jax.shard_map(out_specs=P(None), axis_names={'m'})
    def f(x):
      y = lax.psum(x, 'm')
      z = lax.pmax(y, 'm')
      return lax.reduce_sum(z, axes=(0,))

    with mesh.jax_partitioning(False):
      expected = f(arr)

    out = f(arr)
    self.assertAllClose(out, np.sum(np_x, axis=0))
    self.assertArraysEqual(out, expected)

    @jax.jit
    @jax.shard_map(out_specs=P(), axis_names={'m'})
    def f_idx_psum():
      return lax.psum(lax.axis_index('m'), 'm')

    with mesh.jax_partitioning(False):
      expected_idx = f_idx_psum()

    out_idx = f_idx_psum()
    self.assertArraysEqual(out_idx, np.int32(1))
    self.assertArraysEqual(out_idx, expected_idx)

    @jax.jit
    @jax.shard_map(out_specs=P(None, None), axis_names={'m'})
    def f_ag_unsharded_dim(x):
      return lax.all_gather(x, 'm', axis=0, tiled=True, to='invarying')

    with mesh.jax_partitioning(False):
      expected_ag = f_ag_unsharded_dim(arr)

    out_ag = f_ag_unsharded_dim(arr)
    self.assertAllClose(out_ag, np_x)
    self.assertArraysEqual(out_ag, expected_ag)

    @jax.jit
    @jax.shard_map(out_specs=P(None, None), axis_names={'m'})
    def f_ag_const():
      c = lax.pcast(np.ones((1, 4), dtype=np.float32), 'm', to='varying')
      return lax.all_gather(c, 'm', axis=1, tiled=True, to='invarying')

    with mesh.jax_partitioning(False):
      expected_ag_const = f_ag_const()

    out_ag_const = f_ag_const()
    self.assertAllClose(out_ag_const, np.ones((1, 8), dtype=np.float32))
    self.assertArraysEqual(out_ag_const, expected_ag_const)

    @jax.jit
    @jax.shard_map(out_specs=P(None, None), axis_names={'m'})
    def f_ag_sharded_dim(x):
      return lax.all_gather(x, 'm', axis=1, tiled=True, to='invarying')

    with self.assertRaises(NotImplementedError):
      f_ag_sharded_dim.lower(arr)

  @jtu.with_explicit_mesh((2, 2), ('m', 'e'))
  def test_untiled_all_to_all_partial_shard_map(self, mesh):
    np_x = np.arange(16, dtype=np.float32).reshape(4, 4)
    arr = jax.device_put(np_x, P('m', 'e'))

    @jax.jit
    @jax.shard_map(out_specs=(P('m', None), P(None, 'm')), axis_names={'m'})
    def f(x):
      same = lax.all_to_all(x, 'm', split_axis=0, concat_axis=0, tiled=False)
      cross = lax.all_to_all(x, 'm', split_axis=0, concat_axis=1, tiled=False)
      return same, cross

    with mesh.jax_partitioning(False):
      exp_same, exp_cross = f(arr)
    out_same, out_cross = f(arr)
    self.assertArraysEqual(out_same, exp_same)
    self.assertArraysEqual(out_cross, exp_cross)

  @parameterized.product(
      jnp_op=(jnp.sin, jnp.exp, jnp.negative, jnp.round, lax.erf),
      in_spec=(P('x', 'y'), P(('x', 'y'), None), P(None, None)),
  )
  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_unop(self, jnp_op, in_spec, mesh):
    np_inp = np.arange(1, 33, dtype=np.float32).reshape(4, 8) / 8.0
    arr = jax.device_put(np_inp, in_spec)

    def f(x):
      self.assertEqual(jax.typeof(x).sharding.spec, in_spec)
      y = jnp_op(x)
      self.assertEqual(jax.typeof(y).sharding.spec, in_spec)
      return y

    with mesh.jax_partitioning(False):
      expected_np = jnp_op(np_inp)
      expected_eager = f(arr)

    out = f(arr)
    self.assertEqual(out.sharding, NamedSharding(mesh, in_spec))
    self.assertArraysEqual(out, expected_np)
    self.assertArraysEqual(out, expected_eager)

    f_jit = jax.jit(f)

    with mesh.jax_partitioning(False):
      self.assertNotIn('sdy.manual_computation', f_jit.lower(arr).as_text())
      expected_jit = f_jit(arr)

    self.assertIn('sdy.manual_computation', f_jit.lower(arr).as_text())

    out = f_jit(arr)
    self.assertEqual(out.sharding, NamedSharding(mesh, in_spec))
    self.assertArraysEqual(out, expected_np)
    self.assertArraysEqual(out, expected_jit)

    if jnp_op is jnp.negative:
      @jax.jit
      def vjp_fn(x, ct):
        return jax.vjp(f, x)[1](ct)

      with mesh.jax_partitioning(False):
        expected_grad, = vjp_fn(arr, arr)

      grad, = vjp_fn(arr, arr)
      self.assertEqual(grad.sharding, arr.sharding)
      self.assertArraysEqual(grad, -np_inp)
      self.assertArraysEqual(grad, expected_grad)

  @parameterized.parameters(
      ((4, 8), P('x', 'y'), (4, 8), P('x', 'y'), P('x', 'y'), False),
      ((4, 8), P('x', None), (4, 8), P(None, 'y'), P('x', 'y'), True),
      ((16, 4), P(None, None), (16, 4), P(('y', 'x'), None),
       P(('y', 'x'), None), True),
      ((4, 8), P('x', 'y'), (1, 8), P(None, None), P('x', 'y'), True),
      ((), P(), (4, 8), P('x', 'y'), P('x', 'y'), False),
  )
  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_binop(
      self, x_shape, x_spec, y_shape, y_spec, out_spec, has_slice, mesh):
    np_x = np.arange(math.prod(x_shape), dtype=np.float32).reshape(x_shape)
    np_y = np.arange(math.prod(y_shape), dtype=np.float32).reshape(y_shape)
    arr_x, arr_y = jax.device_put(np_x, x_spec), jax.device_put(np_y, y_spec)

    f = jax.jit(jnp.subtract)

    with mesh.jax_partitioning(False):
      self.assertNotIn('sdy.manual_computation', f.lower(arr_x, arr_y).as_text())
      expected = f(arr_x, arr_y)

    lowered = f.lower(arr_x, arr_y).as_text()
    self.assertIn('sdy.manual_computation', lowered)
    self.assertEqual('stablehlo.dynamic_slice' in lowered, has_slice)

    out = f(arr_x, arr_y)
    self.assertEqual(out.sharding, NamedSharding(mesh, out_spec))
    self.assertArraysEqual(out, np_x - np_y)
    self.assertArraysEqual(out, expected)

  @parameterized.product(
      op=(
          (parallel.pmax_scatter, np.max),
          (parallel.pmin_scatter, np.min),
      ),
      tiled=(False, True),
  )
  @jtu.with_explicit_mesh((2,), ('x',))
  def test_pmin_pmax_scatter_primitives(self, op, tiled, mesh):
    scatter_op, np_op = op
    shape = (2, 4) if tiled else (2, 2)
    np_inp = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    arr = jax.device_put(np_inp, P('x', None))

    @jax.shard_map(out_specs=P('x'))
    def f(x):
      y = jnp.squeeze(x, axis=0)
      out = scatter_op(y, 'x', scatter_dimension=0, tiled=tiled)
      return out if tiled else out[None]

    expected = np_op(np_inp, axis=0)
    f_jit = jax.jit(f)
    f_vmap = jax.vmap(f)
    batched = jax.device_put(
        np.stack([np_inp, np_inp + 10]), P(None, 'x', None))

    with mesh.jax_partitioning(False):
      expected_eager = f(arr)
      expected_jit = f_jit(arr)
      expected_vmap = f_vmap(batched)

    out_eager = f(arr)
    out_jit = f_jit(arr)
    out_vmap = f_vmap(batched)
    self.assertArraysEqual(out_eager, expected)
    self.assertArraysEqual(out_eager, expected_eager)
    self.assertArraysEqual(out_jit, expected)
    self.assertArraysEqual(out_jit, expected_jit)
    self.assertArraysEqual(out_vmap, np.stack([expected, expected + 10]))
    self.assertArraysEqual(out_vmap, expected_vmap)

  @parameterized.parameters(
      (lax.reduce_prod, np.prod, np.float32, P('x', None), (1,), P('x'), False),
      (lax.reduce_and, np.all, np.bool_, P('x', 'y'), (0,), P('y'), True),
      (lax.reduce_or, np.any, np.bool_, P('x', 'y'), (0,), P('y'), True),
      (lax.reduce_xor, np.bitwise_xor.reduce, np.int32, P('x', None), (1,),
       P('x'), False),
      (lax.reduce_xor, np.bitwise_xor.reduce, np.int32, P('x', 'y'), (0,),
       P('y'), True),
      (lax.reduce_xor, np.bitwise_xor.reduce, np.int32, P('x', 'y'), (0, 1),
       P(), True),
      (lax.reduce_xor, np.bitwise_xor.reduce, np.bool_, P('x', 'y'), (0,),
       P('y'), True),
  )
  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_reduce_prod_and_bitwise(
      self, lax_op, np_op, dtype, in_spec, axes, out_spec, has_ar, mesh):
    if dtype == np.bool_:
      np_inp = np.array([[0, 1, 0, 1], [0, 1, 1, 0],
                         [0, 1, 0, 1], [0, 1, 0, 0]], dtype=np.bool_)
    elif dtype == np.int32:
      np_inp = np.array([[1, 2, 3, 2], [2, 1, 2, 3],
                         [3, 2, 1, 2], [2, 3, 2, 1]], dtype=np.int32)
    else:
      np_inp = ((np.arange(16, dtype=np.float32) % 3) + 1).reshape(4, 4)
    arr = jax.device_put(np_inp, in_spec)

    @jax.jit
    def f(x):
      y = lax_op(x, axes=axes)
      self.assertEqual(jax.typeof(y).sharding.spec, out_spec)
      return y

    with mesh.jax_partitioning(False):
      self.assertNotIn('sdy.manual_computation', f.lower(arr).as_text())

    lowered = f.lower(arr).as_text()
    self.assertIn('sdy.manual_computation', lowered)
    self.assertEqual('all_reduce' in lowered, has_ar)
    if lax_op is lax.reduce_xor and has_ar:
      self.assertIn('stablehlo.xor', lowered)

    int_arr = jax.device_put(np.ones((4, 4), dtype=np.int32), P('x', 'y'))

    for op in (lax.reduce_prod, lax.reduce_and, lax.reduce_or):
      with self.assertRaises(NotImplementedError):
        jax.jit(lambda x, op=op: op(x, axes=(0,))).lower(int_arr)

    c_arr = jax.device_put(np.ones((4,), dtype=np.complex64), P('x'))

    with self.assertRaises(NotImplementedError):
      jax.jit(lambda x: lax.reduce_prod(x, axes=(0,))).lower(c_arr)

    if (lax_op is lax.reduce_xor and has_ar and
        jtu.test_device_matches(['cpu', 'gpu'])):
      # XLA:CPU and XLA:GPU AllReduce do not implement xor reductions.
      return

    with mesh.jax_partitioning(False):
      expected = f(arr)
    out = f(arr)
    self.assertEqual(out.sharding, NamedSharding(mesh, out_spec))
    self.assertArraysEqual(out, np_op(np_inp, axis=axes).astype(dtype))
    self.assertArraysEqual(out, expected)

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_per_shard_params(self, mesh):
    x = jax.device_put(np.arange(8, dtype=np.int32).reshape(4, 2), P('x', None))

    @jax.jit
    def f(a):
      return lax.convert_element_type_p.bind(
          a, new_dtype=np.dtype(np.float32), weak_type=False,
          sharding=NamedSharding(mesh, P('x', None)))

    y = f(x)
    self.assertArraysEqual(y, x.astype(np.float32))

    @jax.jit
    def g(a):
      return lax.reduce_sum(
          a, axes=(1,), out_sharding=NamedSharding(mesh, P('x')))

    s = g(y)
    self.assertArraysEqual(s, np.sum(x.astype(np.float32), axis=1))

  @parameterized.parameters(
      (P(None, None), P('x', 'y'), 'dynamic_slice'),
      (P('x', 'y'), P(None, None), 'all_gather'),
      (P('x', None), P(None, 'x'), 'all_to_all'),
      (P('x', 'y'), P('y', 'x'), 'collective_permute'),
      (P(('x', 'y'), None), P('x', None), 'all_gather'),
      (P(None, None, reduced={'x'}), P('x', None), 'dynamic_slice'),
      (P('x', None), P(None, None, reduced={'x'}), 'all_gather'),
      (P(('x', 'y'), None), P('x', 'y'), 'all_to_all'),
      (P('x', 'y'), P(None, ('y', 'x')), 'all_to_all'),
      (P('x', 'y', None), P(None, 'x', 'y'), 'all_to_all'),
  )
  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_reshard(self, in_spec, out_spec, expected_op, mesh):
    shape = (4,) * len(in_spec)
    np_x = np.arange(math.prod(shape), dtype=np.float32).reshape(shape)
    x = jax.device_put(np_x, in_spec)

    @jax.jit
    def f(a):
      return jax.reshard(a, out_spec)

    hlo = f.lower(x).as_text()
    self.assertIn('sdy.manual_computation', hlo)
    self.assertIn(expected_op, hlo)

    out = f(x)
    self.assertEqual(out.sharding, NamedSharding(mesh, out_spec))
    self.assertArraysEqual(out, np_x)

    with mesh.jax_partitioning(False):
      expected = f(x)
      self.assertArraysEqual(expected, out)

  @parameterized.parameters(
      # Axes move together in one all_to_all.
      (P(('x', 'y'), None), P(None, ('x', 'y')), (1, 0, 0, 0)),
      (P(('x', 'y', 'z'), None), P('x', ('y', 'z')), (1, 0, 0, 0)),
      # Axes are gathered together in one all_gather.
      (P(('x', 'y'), None), P(None, None), (0, 1, 0, 0)),
      (P(('x', 'y', 'z'), None), P('x', None), (0, 1, 0, 0)),
      # Out-of-order and buried-prefix compound-axis moves use ppermute, not AG.
      (P(('x', 'y'), 'z'), P('x', ('y', 'z')), (1, 0, 0, 1)),
      (P('x', 'z'), P(None, ('x', 'y', 'z')), (1, 0, 1, 1)),
      (P(('y', 'x'), 'z'), P(('x', 'y'), None), (0, 1, 0, 1)),
      (P(('x', 'y'), None), P('y', None), (0, 1, 0, 1)),
      (P(('x', 'y'), 'z'), P('x', 'y'), (1, 1, 0, 0)),
  )
  @jtu.with_explicit_mesh((2, 2, 2), ('x', 'y', 'z'))
  def test_reshard_collective_counts(self, in_spec, out_spec, counts, mesh):
    np_x = np.arange(64, dtype=np.float32).reshape(8, 8)
    x = jax.device_put(np_x, in_spec)

    @jax.jit
    def f(a):
      return jax.reshard(a, out_spec)

    hlo = f.lower(x).as_text()
    num_a2a, num_ag, num_slice, num_perm = counts
    self.assertEqual(hlo.count('stablehlo.all_to_all'), num_a2a)
    self.assertEqual(hlo.count('stablehlo.all_gather'), num_ag)
    self.assertEqual(hlo.count('stablehlo.dynamic_slice'), num_slice)
    self.assertEqual(hlo.count('stablehlo.collective_permute'), num_perm)

    out = f(x)
    self.assertEqual(out.sharding, NamedSharding(mesh, out_spec))
    self.assertArraysEqual(out, np_x)

  @parameterized.parameters(
      # Reorder axes within a dim.
      ((2, 4), ('x', 'y'), P(('x', 'y'), None), P(('y', 'x'), None)),
      # Swap axes between dims.
      ((2, 2), ('x', 'y'), P('x', 'y'), P('y', 'x')),
      # Swap two axes while keeping a third in place.
      ((2, 2, 2), ('x', 'y', 'z'), P('x', 'y', 'z'), P('x', 'z', 'y')),
      # Rotate three axes.
      ((2, 2, 2), ('x', 'y', 'z'), P('x', 'y', 'z'), P('z', 'x', 'y')),
  )
  def test_reshard_permute(self, mesh_shape, axis_names, in_spec, out_spec):
    mesh = jtu.create_mesh(mesh_shape, axis_names,
                           axis_types=(AxisType.Explicit,) * len(axis_names))
    shape = (8,) * len(in_spec)
    np_x = np.arange(math.prod(shape), dtype=np.float32).reshape(shape)

    @jax.jit
    def f(a):
      return jax.reshard(a, out_spec)

    with jax.set_mesh(mesh):
      x = jax.device_put(np_x, in_spec)
      hlo = f.lower(x).as_text()
      out = f(x)

      with jax.sharding.get_abstract_mesh().jax_partitioning(False):
        expected = f(x)

    self.assertEqual(hlo.count('stablehlo.collective_permute'), 1)
    for op in ('all_gather', 'all_to_all', 'dynamic_slice'):
      self.assertNotIn(op, hlo)

    self.assertEqual(out.sharding, NamedSharding(mesh, out_spec))
    self.assertArraysEqual(out, np_x)
    self.assertArraysEqual(out, expected)

  @jtu.with_explicit_mesh((2, 4), ('x', 'y'))
  def test_reshard_no_permute_when_shard_count_changes(self, mesh):
    # Dim 0 goes from 2 to 4 shards, so no device holds a whole new block:
    # f32[8@x, 8@y] -> f32[8, 8@y]    all_gather 'x'
    #               -> f32[8@y, 8]    all_to_all 'y' to dim 0
    #               -> f32[8@y, 8@x]  slice 'x'
    np_x = np.arange(64, dtype=np.float32).reshape(8, 8)
    x = jax.device_put(np_x, P('x', 'y'))
    out_spec = P('y', 'x')

    @jax.jit
    def f(a):
      return jax.reshard(a, out_spec)

    hlo = f.lower(x).as_text()
    self.assertNotIn('collective_permute', hlo)
    for op in ('all_gather', 'all_to_all', 'dynamic_slice'):
      self.assertIn(op, hlo)

    out = f(x)
    self.assertEqual(out.sharding, NamedSharding(mesh, out_spec))
    self.assertArraysEqual(out, np_x)

    with mesh.jax_partitioning(False):
      expected = f(x)

    self.assertArraysEqual(out, expected)

  @parameterized.parameters(
      # f32[8,8@(d,s),8@m] <-> f32[8@d,8,8@(s,m)]
      (P(None, ('d', 's'), 'm'), P('d', None, ('s', 'm')), (2, 1), (2, 1)),
      # f32[8,8@(s,d),8@m] <-> f32[8@d,8,8@(s,m)]
      (P(None, ('s', 'd'), 'm'), P('d', None, ('s', 'm')), (2, 1), (2, 1)),
      # f32[8,8@(d,s),8@m] <-> f32[8@d,8@s,8@m]
      (P(None, ('d', 's'), 'm'), P('d', 's', 'm'), (1, 1), (1, 1)),
      # f32[8,8@(d,s),8@m] <-> f32[8@s,8@d,8@m]
      (P(None, ('d', 's'), 'm'), P('s', 'd', 'm'), (1, 0), (1, 0)),
      # f32[8,8@(d,s),8@m] <-> f32[8@(d,s,m),8,8]
      (P(None, ('d', 's'), 'm'), P(('d', 's', 'm'), None, None),
       (2, 0), (2, 0)),
      # f32[8,8@(d,m),8@s] <-> f32[8@(d,s,m),8,8]
      (P(None, ('d', 'm'), 's'), P(('d', 's', 'm'), None, None),
       (2, 1), (3, 1)),
  )
  @jtu.with_explicit_mesh((2, 2, 2), ('d', 's', 'm'))
  def test_reshard_compound_axes_no_all_gather(
      self, in_spec, out_spec, fwd_counts, bwd_counts, mesh):
    np_x = np.arange(512, dtype=np.float32).reshape(8, 8, 8)
    x = jax.device_put(np_x, in_spec)

    @jax.jit
    def fwd(t):
      return jax.reshard(t, out_spec)

    y, vjp_fn = jax.vjp(fwd, x)
    bwd = jax.jit(vjp_fn)

    fwd_hlo = fwd.lower(x).as_text()
    self.assertEqual((fwd_hlo.count('stablehlo.all_to_all'),
                      fwd_hlo.count('stablehlo.collective_permute')),
                     fwd_counts)
    self.assertNotIn('stablehlo.all_gather', fwd_hlo)
    self.assertNotIn('stablehlo.all_reduce', fwd_hlo)

    bwd_hlo = bwd.lower(y).as_text()
    self.assertEqual((bwd_hlo.count('stablehlo.all_to_all'),
                      bwd_hlo.count('stablehlo.collective_permute')),
                     bwd_counts)
    self.assertNotIn('stablehlo.all_gather', bwd_hlo)
    self.assertNotIn('stablehlo.all_reduce', bwd_hlo)

    x_back, = bwd(y)
    self.assertEqual(y.sharding, NamedSharding(mesh, out_spec))
    self.assertEqual(x_back.sharding, NamedSharding(mesh, in_spec))
    self.assertArraysEqual(y, np_x)
    self.assertArraysEqual(x_back, np_x)

  @jtu.with_explicit_mesh((2, 4), ('d', 's'))
  def test_reshard_compound_axes_non_uniform_mesh(self, mesh):
    # f32[2,8@(d,s)] <-> f32[2@d,8@s] stays divisible on a non-uniform mesh.
    np_x = np.arange(16, dtype=np.float32).reshape(2, 8)
    x = jax.device_put(np_x, P(None, ('d', 's')))

    def fwd(t):
      return jax.reshard(t, P('d', 's'))

    @jax.jit
    def roundtrip(a):
      y, vjp_fn = jax.vjp(fwd, a)
      return y, vjp_fn(y)[0]

    hlo = roundtrip.lower(x).as_text()
    self.assertEqual(hlo.count('stablehlo.all_to_all'), 2)
    self.assertEqual(hlo.count('stablehlo.collective_permute'), 2)
    self.assertNotIn('stablehlo.all_gather', hlo)
    self.assertNotIn('stablehlo.all_reduce', hlo)

    y, x_back = roundtrip(x)
    self.assertEqual(y.sharding, NamedSharding(mesh, P('d', 's')))
    self.assertEqual(x_back.sharding, NamedSharding(mesh, P(None, ('d', 's'))))
    self.assertArraysEqual(y, np_x)
    self.assertArraysEqual(x_back, np_x)

  def test_reshard_multi_dim_within_permute(self):
    # f32[8@(a,b),16@(c,d),4] -> f32[8@(b,a),16@(d,c),4] -> f32[8@b,16@d,4@(a,c)]
    mesh = jax.sharding.AbstractMesh(
        (2, 4, 2, 4), ('a', 'b', 'c', 'd'), axis_types=(AxisType.Explicit,) * 4)
    x = jax.ShapeDtypeStruct(
        (8, 16, 4), np.float32,
        sharding=NamedSharding(mesh, P(('a', 'b'), ('c', 'd'), None)))

    @jax.jit
    def f(t):
      return jax.reshard(t, P('b', 'd', ('a', 'c')))

    with jax.sharding.use_abstract_mesh(mesh):
      hlo = f.trace(x).lower(lowering_platforms=('cpu',)).as_text()
    self.assertEqual(hlo.count('stablehlo.collective_permute'), 1)
    self.assertEqual(hlo.count('stablehlo.all_to_all'), 2)
    self.assertNotIn('stablehlo.all_gather', hlo)
    self.assertLess(hlo.index('stablehlo.collective_permute'),
                    hlo.index('stablehlo.all_to_all'))

  @parameterized.parameters(
      ((8, 12), P(('x', 'y'), None), (0, 3), (8, 11), (1, 2)),
      ((4, 10, 4), P('x', None, 'y'), (0, 1, 0), (4, 9, 4), (1, 3, 1)),
      ((8, 4), P(None, None), (2, 1), (5, 3), None),
  )
  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_slice(self, shape, in_spec, start, limit, strides, mesh):
    np_inp = np.arange(math.prod(shape), dtype=np.float32).reshape(shape)
    arr = jax.device_put(np_inp, in_spec)

    @jax.jit
    def f(x):
      return lax.slice(x, start, limit, strides)

    with mesh.jax_partitioning(False):
      self.assertNotIn('sdy.manual_computation', f.lower(arr).as_text())
      expected = f(arr)

    txt = f.lower(arr).as_text()
    self.assertIn('sdy.manual_computation', txt)
    self.assertNotIn('all_gather', txt)

    out = f(arr)
    slices = tuple(map(slice, start, limit, strides or (None,) * len(shape)))
    self.assertEqual(out.sharding, NamedSharding(mesh, in_spec))
    self.assertArraysEqual(out, np_inp[slices])
    self.assertArraysEqual(out, expected)

  @parameterized.parameters(
      (((8, 3), (8, 5)), P(('x', 'y'), None), 1),
      (((4, 3, 4), (4, 5, 4)), P('x', None, 'y'), 1),
      (((4, 0), (4, 5)), P('x', None), 1),
      (((4, 2), (4, 3)), P('x', None, reduced={'y'}), 1),
  )
  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_concatenate(self, shapes, spec, dim, mesh):
    np_inps = [np.arange(math.prod(s), dtype=np.float32).reshape(s)
               for s in shapes]
    arrs = [jax.device_put(x, spec) for x in np_inps]

    @jax.jit
    def f(*xs):
      return lax.concatenate(xs, dimension=dim)

    with mesh.jax_partitioning(False):
      self.assertNotIn('sdy.manual_computation', f.lower(*arrs).as_text())
      expected = f(*arrs)

    txt = f.lower(*arrs).as_text()
    self.assertIn('sdy.manual_computation', txt)
    self.assertNotIn('all_gather', txt)

    out = f(*arrs)
    self.assertEqual(out.sharding, NamedSharding(mesh, spec))
    self.assertArraysEqual(out, np.concatenate(np_inps, axis=dim))
    self.assertArraysEqual(out, expected)

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_concatenate_empty_mesh(self, mesh):
    np_x = np.arange(32, dtype=np.float32).reshape(8, 4)
    np_y = np.arange(40, dtype=np.float32).reshape(8, 5)
    x = jax.device_put(np_x, P('x', None))

    @jax.jit
    def f(a):
      return lax.concatenate([a, np_y], 1)

    out = f(x)
    self.assertEqual(out.sharding, NamedSharding(mesh, P('x', None)))
    self.assertArraysEqual(out, np.concatenate([np_x, np_y], axis=1))

  @jtu.with_explicit_mesh((2, 2), ('m', 'e'))
  def test_slice_concatenate_mixed_and_unsupported(self, mesh):
    np_x = np.arange(128, dtype=np.float32).reshape(4, 8, 4)
    arr = jax.device_put(np_x, NamedSharding(mesh, P('m', 'e', None)))

    @jax.jit
    @jax.shard_map(out_specs=P('m'), axis_names={'m'})
    def f(x):
      y = lax.slice(x, (0, 0, 1), (2, 8, 3))
      return lax.concatenate([y, y], dimension=2)

    with mesh.jax_partitioning(False):
      expected = f(arr)

    self.assertNotIn('all_gather', f.lower(arr).as_text())
    out = f(arr)
    self.assertEqual(out.sharding.spec, P('m', 'e', None))

    np_expected = np.concatenate([np_x[:, :, 1:3], np_x[:, :, 1:3]], axis=2)
    self.assertArraysEqual(out, np_expected)
    self.assertArraysEqual(out, expected)

    rep = jax.device_put(np.ones((2, 2), np.float32), P(None, None))
    lit = np.zeros((2, 2), np.float32)

    @jax.jit
    def lit_fn(x):
      return lax.concatenate([x, lit], 1)

    with mesh.jax_partitioning(False):
      expected_lit = lit_fn(rep)

    lit_out = lit_fn(rep)
    self.assertArraysEqual(lit_out, np.concatenate([rep, lit], 1))
    self.assertArraysEqual(lit_out, expected_lit)

    arr_e = jax.device_put(np.arange(16, dtype=np.float32).reshape(8, 2),
                           P('e', None))

    with self.assertRaises(NotImplementedError):
      jax.jit(lambda x: lax.slice(x, (2, 0), (6, 2))).lower(arr_e)

    with self.assertRaises(NotImplementedError):
      jax.jit(lambda x: lax.slice(x, (0, 0), (8, 2), (2, 1))).lower(arr_e)

  @parameterized.parameters((None,), ('x',))
  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_auto_axes_errors(self, axes, mesh):
    del mesh
    np_x = np.arange(16, dtype=np.float32).reshape(4, 4)
    x = jax.device_put(np_x, P('x', 'y'))

    def g(b):
      return b * 2

    @jax.jit
    def f(a):
      return jax.sharding.auto_axes(g, axes=axes, out_sharding=P('y', 'x'))(a)

    with self.assertRaisesRegex(ValueError, 'auto_axes'):
      f.lower(x)

  @parameterized.parameters(
      ((AxisType.Auto, AxisType.Auto), None),
      ((AxisType.Explicit, AxisType.Auto), 'y'),
      ((AxisType.Explicit, AxisType.Auto), 'x'),
  )
  def test_explicit_axes_in_auto_mesh_errors(self, axis_types, axes):
    mesh = jtu.create_mesh((2, 2), ('x', 'y'), axis_types=axis_types)
    np_x = np.arange(16, dtype=np.float32).reshape(4, 4)

    def g(b):
      return jax.reshard(b * 2, P('y', 'x'))

    @jax.jit
    def f(a):
      return jax.sharding.explicit_axes(
          g, axes=axes, in_sharding=P('x', 'y'))(a)

    with jax.set_mesh(mesh):
      x = jax.device_put(np_x, NamedSharding(mesh, P('x', 'y')))
      with self.assertRaisesRegex(ValueError, 'explicit_axes'):
        f.lower(x)

  @parameterized.parameters((None,), ('x',))
  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_explicit_axes_already_explicit(self, axes, mesh):
    np_x = np.arange(16, dtype=np.float32).reshape(4, 4)
    x = jax.device_put(np_x, P('x', 'y'))

    def g(b):
      return b * 2

    @jax.jit
    def f(a):
      return jax.sharding.explicit_axes(
          g, axes=axes, in_sharding=P('y', 'x'))(a)

    lowered_text = f.lower(x).as_text()
    self.assertIn('stablehlo.collective_permute', lowered_text)
    out = f(x)
    self.assertEqual(out.sharding, NamedSharding(mesh, P('y', 'x')))
    self.assertArraysEqual(out, np_x * 2)

  @jtu.with_explicit_mesh((2, 2, 2), ('x', 'y', 'z'))
  def test_partial_manual_auto_axes_errors(self, mesh):
    np_x = np.arange(64, dtype=np.float32).reshape(4, 4, 4)
    x = jax.device_put(np_x, P('x', 'y', 'z'))

    def auto_fn(c):
      return c * 2

    def manual_fn(b):
      b = jax.reshard(b, P(None, 'z', 'y'))
      return jax.sharding.auto_axes(
          auto_fn, axes=('y', 'z'), out_sharding=P(None, 'y', 'z'))(b)

    @jax.jit
    def f(a):
      return jax.shard_map(
          manual_fn, mesh=mesh, in_specs=P('x', None, None),
          out_specs=P('x', None, None), axis_names={'x'})(a)

    with self.assertRaisesRegex(ValueError, 'auto_axes'):
      f.lower(x)

  @parameterized.parameters(
      ((AxisType.Explicit, AxisType.Auto),),
      ((AxisType.Auto, AxisType.Auto),),
  )
  def test_auto_mesh_axes_error(self, axis_types):
    mesh = jtu.create_mesh((2, 2), ('x', 'y'), axis_types=axis_types)
    x = jax.device_put(
        np.arange(16, dtype=np.float32).reshape(4, 4),
        NamedSharding(mesh, P('x', 'y')),
    )

    @jax.jit
    def f(a):
      return jnp.sum(a * 2)

    with jax.set_mesh(mesh):
      with self.assertRaisesRegex(ValueError, 'Auto'):
        f.lower(x)

  @parameterized.parameters(
      # f32[4@x, 4] -> f32[4@x, 4@y] -> f32[4, 4@y]
      (P('x', None), P(None, 'y'), 'all_gather'),
      # f32[4@x, 4, 4] -> f32[4@x, 4, 4@y] -> f32[4, 4@x, 4@y]
      (P('x', None, None), P(None, 'x', 'y'), 'all_to_all'),
      # f32[4@x, 4@y, 4] -> f32[4@x, 4@y, 4@z] -> f32[4@y, 4@x, 4@z]
      (P('x', 'y', None), P('y', 'x', 'z'), 'collective_permute'),
  )
  @jtu.with_explicit_mesh((2, 2, 2), ('x', 'y', 'z'))
  def test_reshard_slices_before_collective(self, in_spec, out_spec,
                                            collective, mesh):
    shape = (4,) * len(in_spec)
    np_x = np.arange(math.prod(shape), dtype=np.float32).reshape(shape)
    x = jax.device_put(np_x, in_spec)

    @jax.jit
    def f(a):
      return jax.reshard(a, out_spec)

    hlo = f.lower(x).as_text()
    self.assertEqual(hlo.count('stablehlo.dynamic_slice'), 1)
    self.assertLess(hlo.index('stablehlo.dynamic_slice'),
                    hlo.index(f'stablehlo.{collective}'))

    out = f(x)
    self.assertEqual(out.sharding, NamedSharding(mesh, out_spec))
    self.assertArraysEqual(out, np_x)

  @jtu.with_explicit_mesh((2, 2, 2), ('x', 'y', 'z'))
  def test_reshard_slice_collective_slice(self, mesh):
    # f32[4@(x,y), 4, 4] -> f32[4@(x,y), 4, 4@z]  slice 'z'
    #                    -> f32[4@(y,x), 4, 4@z]  ppermute dim 0
    #                    -> f32[4@y, 4@x, 4@z]    all_to_all 'x' to dim 1
    np_x = np.arange(64, dtype=np.float32).reshape(4, 4, 4)
    x = jax.device_put(np_x, P(('x', 'y'), None, None))
    out_spec = P('y', 'x', 'z')

    @jax.jit
    def f(a):
      return jax.reshard(a, out_spec)

    hlo = f.lower(x).as_text()
    self.assertNotIn('stablehlo.all_gather', hlo)
    self.assertEqual(hlo.count('stablehlo.dynamic_slice'), 1)
    slc = hlo.index('stablehlo.dynamic_slice')
    perm = hlo.index('stablehlo.collective_permute')
    a2a = hlo.index('stablehlo.all_to_all')
    self.assertTrue(slc < perm < a2a)

    out = f(x)
    self.assertEqual(out.sharding, NamedSharding(mesh, out_spec))
    self.assertArraysEqual(out, np_x)

  @parameterized.parameters(
      ((), P(), (1, 1), None),
      ((4, 16), P('x', 'y'), (4, 2, 8), None),
      ((2, 2, 4), P('x', 'y', None), (16,), None),
      ((8, 4), P(('x', 'y'), None), (2, 4, 4), P('x', 'y', None)),
      ((4, 16), P('x', 'y'), (4, 2, 8), P('x', 'y', None)),
      ((4, 4), P('x', 'y'), (2, 2, 2, 2), P('x', None, 'y', None)),
      ((2, 2, 2, 2), P('x', None, 'y', None), (4, 4), P('x', 'y')),
      ((4, 16), P('x', None, reduced={'y'}), (4, 2, 8),
       P('x', None, None, reduced={'y'})),
  )
  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_reshape_no_collectives(
      self, in_shape, in_spec, out_shape, out_sharding, mesh):
    np_inp = np.arange(math.prod(in_shape), dtype=np.float32).reshape(in_shape)
    arr = jax.device_put(np_inp, in_spec)

    @jax.jit
    def f(x):
      return lax.reshape(x, out_shape, out_sharding=out_sharding)

    with mesh.jax_partitioning(False):
      self.assertNotIn('sdy.manual_computation', f.lower(arr).as_text())
      expected = f(arr)

    txt = f.lower(arr).as_text()
    self.assertIn('sdy.manual_computation', txt)
    self.assertNotIn('all_to_all', txt)
    self.assertNotIn('all_gather', txt)

    out = f(arr)
    self.assertEqual(out.sharding, expected.sharding)
    self.assertArraysEqual(out, expected)

  @parameterized.parameters(
      # Merge all_to_all (propagated and explicit out_sharding)
      ((4, 4), P('x', 'y'), (16,), None, P(('x', 'y')), {'all_to_all': 1}),
      ((4, 4), P('x', 'y'), (16,), P(('x', 'y')), P(('x', 'y')),
       {'all_to_all': 1}),
      ((8, 4), P('x', 'y'), (32,), None, P(('x', 'y')), {'all_to_all': 1}),
      ((2, 1, 4, 4, 3), P('z', None, 'x', 'y', None), (2, 16, 3), None,
       P('z', ('x', 'y'), None), {'all_to_all': 1}),
      ((8, 4), P('x', ('y', 'z')), (32,), None, P(('x', 'y', 'z')),
       {'all_to_all': 1}),
      ((2, 4, 4), P('x', 'y', 'z'), (32,), None, P(('x', 'y', 'z')),
       {'all_to_all': 1}),
      ((4, 2, 4), P('x', 'y', 'z'), (32,), None, P(('x', 'y', 'z')),
       {'all_to_all': 2}),
      ((8, 4, 4), P('x', 'y', 'z'), (128,), None, P(('x', 'y', 'z')),
       {'all_to_all': 2}),
      ((4, 4), P('x', 'y', reduced={'z'}), (16,), None,
       P(('x', 'y'), reduced={'z'}), {'all_to_all': 1}),
      # Merge with unsharded gap
      ((4, 2, 2), P('x', None, 'y'), (16,), P(('x', 'y')), P(('x', 'y')),
       {'all_to_all': 1}),
      # Split all_to_all and split + move
      ((16,), P(('x', 'y')), (4, 4), P('x', 'y'), P('x', 'y'),
       {'all_to_all': 1}),
      ((4, 4), P('x', 'y'), (4, 2, 2), P('x', None, 'y'), P('x', None, 'y'),
       {'all_to_all': 1}),
      ((4, 8), P('x', 'y'), (4, 2, 4), P('x', None, 'y'), P('x', None, 'y'),
       {'all_to_all': 1}),
      ((4, 8), P('x', None), (2, 2, 8), P(None, 'x', None), P(None, 'x', None),
       {'all_to_all': 1}),
      # Multi-axis split and merge with collectives
      ((4, 4), P('x', 'y'), (2, 2, 2, 2), P(None, 'x', None, 'y'),
       P(None, 'x', None, 'y'), {'all_to_all': 2}),
      ((2, 2, 2, 2), P(None, 'x', None, 'y'), (4, 4), P('x', 'y'),
       P('x', 'y'), {'all_to_all': 2}),
      ((4, 4, 1, 2, 2), P('x', 'y', None, None, 'z'), (16, 1, 4),
       P(('x', 'y'), None, 'z'), P(('x', 'y'), None, 'z'), {'all_to_all': 2}),
      ((4, 4, 2, 2), P('x', 'y', 'z', None), (16, 4), P('x', 'z'),
       P('x', 'z'), {'all_gather': 1}),
      ((16, 4), P('x', 'z'), (4, 4, 2, 2), P('x', 'y', None, 'z'),
       P('x', 'y', None, 'z'), {'all_to_all': 1, 'dynamic_slice': 1}),
      # Axis drop (all_gather) and axis add (dynamic_slice)
      ((4, 4), P('x', 'y'), (16,), P('x'), P('x'), {'all_gather': 1}),
      ((16,), P('x'), (4, 4), P('x', 'y'), P('x', 'y'), {'dynamic_slice': 1}),
      # Prefer non-all_gather collectives when step counts tie
      ((2, 2, 4), P('x', None, None), (4, 4), P(('y', 'x'), None),
       P(('y', 'x'), None), {'dynamic_slice': 1, 'collective_permute': 1}),
      ((2, 2, 4), P('x', 'y', None), (4, 4), P('y', None), P('y', None),
       {'collective_permute': 1, 'all_gather': 1}),
      # Axis swap (collective_permute)
      ((2, 2, 4), P('x', None, 'y'), (4, 4), P('y', 'x'), P('y', 'x'),
       {'collective_permute': 1}),
      ((2, 2, 4), P('x', 'y', None), (4, 4), P(('y', 'x'), None),
       P(('y', 'x'), None), {'collective_permute': 1}),
      ((4, 4), P('x', 'y'), (16,), P(('y', 'x')), P(('y', 'x')),
       {'all_to_all': 1, 'collective_permute': 1}),
  )
  @jtu.with_explicit_mesh((2, 2, 2), ('x', 'y', 'z'))
  def test_reshape_collectives(
      self, in_shape, in_spec, out_shape, out_spec, expected_spec,
      expected_collectives, mesh):
    np_inp = np.arange(math.prod(in_shape), dtype=np.float32).reshape(in_shape)
    arr = jax.device_put(np_inp, in_spec)

    @jax.jit
    def f(x):
      y = lax.reshape(x, out_shape, out_sharding=out_spec)
      self.assertEqual(jax.typeof(y).sharding.spec, expected_spec)
      return y

    lowered_txt = f.lower(arr).as_text()
    self.assertIn('sdy.manual_computation', lowered_txt)

    for op in ('all_to_all', 'all_gather', 'dynamic_slice',
               'collective_permute'):
      self.assertEqual(
          lowered_txt.count(f'stablehlo.{op}'), expected_collectives.get(op, 0),
          msg=op)

    with mesh.jax_partitioning(False):
      self.assertNotIn('sdy.manual_computation', f.lower(arr).as_text())
      expected = f(arr)

    out = f(arr)
    self.assertEqual(out.sharding, NamedSharding(mesh, expected_spec))
    self.assertArraysEqual(out, np_inp.reshape(out_shape))
    self.assertArraysEqual(out, expected)

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_reshape_collectives_vjp(self, mesh):
    np_inp = np.arange(16, dtype=np.float32).reshape(4, 4)
    arr = jax.device_put(np_inp, P('x', 'y'))

    def reshape_fn(x):
      return lax.reshape(x, (16,))

    @jax.jit
    def f(x):
      y, vjp_fn = jax.vjp(reshape_fn, x)
      dx, = vjp_fn(y * 2)
      return y, dx

    with mesh.jax_partitioning(False):
      expected_y, expected_dx = f(arr)

    txt = f.lower(arr).as_text()
    self.assertIn('sdy.manual_computation', txt)
    self.assertEqual(txt.count('stablehlo.all_to_all'), 2)

    out_y, out_dx = f(arr)
    self.assertEqual(out_y.sharding, NamedSharding(mesh, P(('x', 'y'))))
    self.assertEqual(out_dx.sharding, NamedSharding(mesh, P('x', 'y')))
    self.assertArraysEqual(out_y, expected_y)
    self.assertArraysEqual(out_dx, expected_dx)

  @parameterized.parameters(
      ((4, 6), P('x', 'y'), (1, 0), (6, 2, 2), P('y', 'x', None)),
      ((4, 6), P('x', 'y'), None, (3, 8), P(None, 'x')),
      ((2, 2, 8), P('x', None, 'y'), None, (4, 2, 4), P('x', None, 'y')),
  )
  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_reshape_unsupported_raises(
      self, shape, in_spec, dims, out_shape, out_spec, mesh):
    arr = jax.device_put(np.zeros(shape, dtype=np.float32), in_spec)

    @jax.jit
    def f(x):
      return lax.reshape(x, out_shape, dimensions=dims, out_sharding=out_spec)

    with self.assertRaises(NotImplementedError):
      f(arr)

  @parameterized.parameters(
      (
          (8, 4),
          P('x', None),
          (4, 8),
          P(None, 'y'),
          (((1,), (0,)), ((), ())),
          None,
      ),
      (
          (8, 4),
          P(('x', 'y'), None),
          (4, 8),
          P(None, None),
          (((1,), (0,)), ((), ())),
          P(('x', 'y'), None),
      ),
      (
          (4, 8, 4),
          P('x', None, None),
          (4, 4, 8),
          P('x', None, None),
          (((2,), (1,)), ((0,), (0,))),
          None,
      ),
      (
          (4, 2, 4, 4),
          P('x', 'y', 'z', None),
          (2, 4, 4, 4),
          P('y', 'x', None, None),
          (((3,), (3,)), ((0, 1), (1, 0))),
          P('x', 'y', 'z', None),
      ),
      (
          (0, 4),
          P('x', None),
          (4, 8),
          P(None, 'y'),
          (((1,), (0,)), ((), ())),
          None,
      ),
      (
          (4, 4),
          P('x', None, reduced={'z'}),
          (4, 8),
          P(None, 'y'),
          (((1,), (0,)), ((), ())),
          None,
      ),
  )
  @jtu.with_explicit_mesh((2, 2, 2), ('x', 'y', 'z'))
  def test_dot_general_no_collectives(
      self, lhs_shape, lhs_spec, rhs_shape, rhs_spec, dnums, out_spec, mesh
  ):
    np_lhs = np.arange(math.prod(lhs_shape), dtype=np.float32).reshape(
        lhs_shape
    )
    np_rhs = np.arange(math.prod(rhs_shape), 0, -1, dtype=np.float32).reshape(
        rhs_shape
    )
    lhs = jax.device_put(np_lhs, lhs_spec)
    rhs = jax.device_put(np_rhs, rhs_spec)

    @jax.jit
    def f(a, b):
      return lax.dot_general(
          a, b, dnums, precision=lax.Precision.HIGHEST, out_sharding=out_spec
      )

    with mesh.jax_partitioning(False):
      self.assertNotIn('sdy.manual_computation', f.lower(lhs, rhs).as_text())
      expected = f(lhs, rhs)

    self.assertIn('sdy.manual_computation', f.lower(lhs, rhs).as_text())

    out = f(lhs, rhs)
    self.assertEqual(out.sharding, expected.sharding)
    self.assertArraysEqual(out, expected)

  @parameterized.parameters(
      ((8, 8), (((1,), (0,)), ((), ())), P(None, 'x'), P(None, None), None),
      ((8, 8), (((1,), (0,)), ((), ())), P(None, None), P('x', None), None),
      ((8, 8), (((1,), (0,)), ((), ())), P('x', None), P('x', None), None),
      ((4, 4, 4), (((2,), (1,)), ((0,), (0,))), P('x', None, None),
       P(None, None, None), P('x', None, None)),
      ((8, 8), (((1,), (0,)), ((), ())), P('x', None), P(None, 'x'),
       P('x', None)),
      ((8, 8), (((1,), (0,)), ((), ())), P('x', None), P(None, None),
       P(('x', 'y'), None)),
  )
  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_dot_general_collectives_needed_raises(
      self, shape, dnums, lhs_spec, rhs_spec, out_spec, mesh):
    z = np.zeros(shape, dtype=np.float32)
    lhs = jax.device_put(z, lhs_spec)
    rhs = jax.device_put(z, rhs_spec)

    @jax.jit
    def f(a, b):
      return lax.dot_general(a, b, dnums, out_sharding=out_spec)

    with self.assertRaises(NotImplementedError):
      f.lower(lhs, rhs)

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_layout_constraint(self, mesh):
    np_x = np.arange(64, dtype=np.float32).reshape(8, 8)
    x = jax.device_put(np_x, P('x', 'y'))

    @jax.jit
    def f(a):
      return with_layout_constraint(a * 2, Layout(major_to_minor=(1, 0)))

    with mesh.jax_partitioning(False):
      self.assertNotIn('sdy.manual_computation', f.lower(x).as_text())
      expected = f(x)

    hlo = f.lower(x).as_text()
    self.assertIn('sdy.manual_computation', hlo)
    self.assertIn('LayoutConstraint', hlo)

    out = f(x)
    self.assertEqual(out.sharding, expected.sharding)
    self.assertEqual(out.format.layout.major_to_minor, (1, 0))
    self.assertArraysEqual(out, expected)

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_broadcast_in_dim(self, mesh):
    x = jax.device_put(
        np.arange(16, dtype=np.float32).reshape(4, 4), P('x', 'y'))
    row = jax.device_put(
        np.arange(4, dtype=np.float32).reshape(1, 4), P(None, 'y'))
    rep = jax.device_put(
        np.arange(16, dtype=np.float32).reshape(4, 4), P(None, 'x'))
    vec = jax.device_put(np.arange(4, dtype=np.float32), P(None))
    args = (x, row, rep, vec)

    @jax.jit
    def f(x, row, rep, vec):
      b0 = lax.broadcast_in_dim(
          row, (4, 3, 4), (0, 2), out_sharding=P('x', None, 'y'))
      b1 = lax.broadcast_in_dim(
          x, (4, 3, 4), (0, 2), out_sharding=P('x', None, 'y'))
      b2 = lax.broadcast_in_dim(
          rep, (4, 3, 4), (2, 0), out_sharding=P('x', None, 'y'))
      b3 = lax.broadcast_in_dim(
          vec, (4, 2), (0,), out_sharding=P(('y', 'x'), None))
      return b0, b1, b2, b3

    with mesh.jax_partitioning(False):
      self.assertNotIn('sdy.manual_computation', f.lower(*args).as_text())
      expected = f(*args)

    self.assertIn('sdy.manual_computation', f.lower(*args).as_text())

    for out, exp in zip(f(*args), expected):
      self.assertEqual(out.sharding, exp.sharding)
      self.assertArraysEqual(out, exp)

    for bad_spec in (P(None, None, 'y'), P(None, 'y', 'x')):
      with self.assertRaises(NotImplementedError):
        jax.jit(lambda a: lax.broadcast_in_dim(
            a, (2, 4, 4), (1, 2), out_sharding=bad_spec)).lower(x)

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_squeeze(self, mesh):
    x = jax.device_put(
        np.arange(16, dtype=np.float32).reshape(4, 1, 4), P('x', None, 'y'))

    @jax.jit
    def f(a):
      return lax.squeeze(a, dimensions=(1,))

    with mesh.jax_partitioning(False):
      expected = f(x)

    out = f(x)
    self.assertEqual(out.sharding, expected.sharding)
    self.assertArraysEqual(out, expected)

    with self.assertRaises(ValueError):
      jax.jit(lambda a: lax.squeeze(a, dimensions=(0,))).lower(x)

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_transpose(self, mesh):
    x = jax.device_put(
        np.arange(48, dtype=np.float32).reshape(4, 2, 6), P('x', None, 'y'))
    y = jax.device_put(
        np.arange(24, dtype=np.float32).reshape(8, 3), P(('x', 'y'), None))

    @jax.jit
    def f(a, b):
      return lax.transpose(a, (2, 0, 1)), lax.transpose(b, (1, 0))

    with mesh.jax_partitioning(False):
      exp0, exp1 = f(x, y)

    out0, out1 = f(x, y)
    self.assertEqual(out0.sharding, exp0.sharding)
    self.assertEqual(out1.sharding, exp1.sharding)
    self.assertArraysEqual(out0, exp0)
    self.assertArraysEqual(out1, exp1)

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_split(self, mesh):
    x = jax.device_put(
        np.arange(24, dtype=np.float32).reshape(4, 6), P('x', None))

    @jax.jit
    def f(a):
      return lax.split(a, (2, 4), axis=1)

    with mesh.jax_partitioning(False):
      exp0, exp1 = f(x)

    out0, out1 = f(x)
    self.assertEqual(out0.sharding, exp0.sharding)
    self.assertEqual(out1.sharding, exp1.sharding)
    self.assertArraysEqual(out0, exp0)
    self.assertArraysEqual(out1, exp1)

    xy = jax.device_put(
        np.arange(24, dtype=np.float32).reshape(4, 6), P('x', 'y'))

    with self.assertRaises(NotImplementedError):
      jax.jit(lambda a: lax.split(a, (2, 2), axis=0)).lower(xy)

    with self.assertRaises(core.ShardingTypeError):
      jax.jit(lambda a: lax.split(a, (1, 3), axis=0)).lower(xy)

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_stack(self, mesh):
    x = jax.device_put(
        np.arange(16, dtype=np.float32).reshape(4, 4), P('x', 'y'))
    y = jax.device_put(
        np.arange(16, 32, dtype=np.float32).reshape(4, 4), P('x', 'y'))

    @jax.jit
    def f(a, b):
      return jnp.stack([a, b], axis=1)

    with mesh.jax_partitioning(False):
      expected = f(x, y)

    out = f(x, y)
    self.assertEqual(out.sharding, expected.sharding)
    self.assertArraysEqual(out, expected)

    bad_y = jax.device_put(np.zeros((4, 4), np.float32), P('y', 'x'))

    with self.assertRaises(core.ShardingTypeError):
      jax.jit(lambda a, b: jnp.stack([a, b], axis=0)).lower(x, bad_y)

    np_c = np.arange(100, 116, dtype=np.float32).reshape(4, 4)

    @jax.jit
    def stack_const(a):
      return jnp.stack([a, np_c, a], axis=0)

    out_const = stack_const(x)
    self.assertEqual(out_const.sharding, NamedSharding(mesh, P(None, 'x', 'y')))
    self.assertArraysEqual(out_const, np.stack([x, np_c, x], axis=0))

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_unstack(self, mesh):
    x = jax.device_put(
        np.arange(48, dtype=np.float32).reshape(4, 3, 4), P('x', None, 'y'))

    @jax.jit
    def f(a):
      return jnp.unstack(a, axis=1)

    with mesh.jax_partitioning(False):
      expected = f(x)

    for out, exp in zip(f(x), expected):
      self.assertEqual(out.sharding, exp.sharding)
      self.assertArraysEqual(out, exp)

    with self.assertRaises(core.ShardingTypeError):
      jax.jit(lambda a: jnp.unstack(a, axis=0)).lower(x)

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_pad(self, mesh):
    x = jax.device_put(
        np.arange(32, dtype=np.float32).reshape(4, 2, 4), P('x', None, 'y'))

    @jax.jit
    def f(a):
      return lax.pad(a, jnp.float32(0.0), ((0, 0, 0), (1, 2, 1), (0, 0, 0)))

    with mesh.jax_partitioning(False):
      self.assertNotIn('sdy.manual_computation', f.lower(x).as_text())
      expected = f(x)

    self.assertIn('sdy.manual_computation', f.lower(x).as_text())

    out = f(x)
    self.assertEqual(out.sharding, expected.sharding)
    self.assertArraysEqual(out, expected)

    with self.assertRaises(NotImplementedError):
      jax.jit(lambda a: lax.pad(
          a, jnp.float32(0.0), ((2, 0, 0), (0, 0, 0), (0, 0, 0)))).lower(x)

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_tile(self, mesh):
    x = jax.device_put(
        np.arange(32, dtype=np.float32).reshape(4, 2, 4), P('x', None, 'y'))

    @jax.jit
    def f(a):
      return lax.tile(a, (1, 2, 1))

    with mesh.jax_partitioning(False):
      expected = f(x)

    out = f(x)
    self.assertEqual(out.sharding, expected.sharding)
    self.assertArraysEqual(out, expected)

    with self.assertRaises(core.ShardingTypeError):
      jax.jit(lambda a: lax.tile(a, (2, 1, 1))).lower(x)

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_clamp(self, mesh):
    x = jax.device_put(
        np.arange(16, dtype=np.float32).reshape(4, 4), P('x', 'y'))
    lo = jax.device_put(
        np.full((4, 4), 3.0, dtype=np.float32), P(None, 'y'))

    @jax.jit
    def f(a, l):
      return lax.clamp(l, a, jnp.float32(12.0))

    with mesh.jax_partitioning(False):
      expected = f(x, lo)

    out = f(x, lo)
    self.assertEqual(out.sharding, expected.sharding)
    self.assertArraysEqual(out, expected)

    with self.assertRaises(NotImplementedError):
      jax.jit(lambda a: lax.clamp(a, np.ones(a.shape, np.float32), a)).lower(x)

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_select_n(self, mesh):
    x = jax.device_put(
        np.arange(16, dtype=np.float32).reshape(4, 4), P('x', 'y'))
    c = np.full((4, 4), -1.0, dtype=np.float32)

    @jax.jit
    def f(a):
      return lax.select_n(a > 7.0, a * 2, c)

    with mesh.jax_partitioning(False):
      expected = f(x)

    out = f(x)
    self.assertEqual(out.sharding, expected.sharding)
    self.assertArraysEqual(out, expected)

    with self.assertRaises(NotImplementedError):
      jax.jit(lambda a: lax.select_n(
          a > 0, np.zeros(a.shape, np.float32),
          np.ones(a.shape, np.float32))).lower(x)

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_add_any(self, mesh):
    x = jax.device_put(
        np.arange(16, dtype=np.float32).reshape(4, 4), P('x', 'y'))
    y = jax.device_put(
        np.ones((4, 4), dtype=np.float32), P('x', 'y'))

    @jax.jit
    def f(a, b):
      _, vjp_fn = jax.vjp(lambda u: (u * 2.0, u * 3.0), a)
      (g,) = vjp_fn((b, b))
      return ad_util.add_jaxvals_p.bind(g, b)

    with mesh.jax_partitioning(False):
      expected = f(x, y)

    out = f(x, y)
    self.assertEqual(out.sharding, expected.sharding)
    self.assertArraysEqual(out, expected)

  @parameterized.parameters(
      ((4, 3, 4), 1, np.int32, P('x', None, 'y')),
      ((4, 4), 0, np.int32, P('x', 'y')),
      ((4, 8), 1, np.float32, P(None, ('x', 'y'))),
      ((4,), 0, np.int32, P('x', reduced={'y'})),
      ((0, 4), 0, np.int32, P('x', 'y')),
  )
  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_iota(self, shape, dimension, dtype, spec, mesh):
    @jax.jit
    def f():
      return lax.broadcasted_iota(dtype, shape, dimension, out_sharding=spec)

    with mesh.jax_partitioning(False):
      self.assertNotIn('sdy.manual_computation', f.lower().as_text())
      expected = f()

    self.assertIn('sdy.manual_computation', f.lower().as_text())

    out = f()
    self.assertEqual(out.sharding, expected.sharding)
    self.assertArraysEqual(out, expected)

  @parameterized.parameters(
      ((4, 4), P('x', None), 1, 3),
      ((4, 4), P('x', None), 0, 3),
      ((4, 4), P('x', 'y'), -1, 2),
      ((4, 4), P('x', 'y'), -1, 3),
      ((4, 4), P('x', 'y'), -1, 0),
      ((2, 4, 2), P('x', 'y', None), 1, 3),
      ((16,), P(('x', 'y')), 0, 5),
      ((16,), P(('y', 'x')), -1, 6),
  )
  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_top_k(self, shape, spec, axis, k, mesh):
    vals = np.array(
        [5, 8, 5, 1, 8, 2, 5, 8, 3, 9, 3, 9, 4, 4, 4, 4], dtype=np.float32
    ).reshape(shape)
    x = jax.device_put(vals, spec)

    @jax.jit
    def f(a):
      return lax.top_k(a, k=k, axis=axis)

    with mesh.jax_partitioning(False):
      exp_v, exp_i = f(x)

    out_v, out_i = f(x)
    self.assertEqual(out_v.sharding, exp_v.sharding)
    self.assertEqual(out_i.sharding, exp_i.sharding)
    self.assertArraysEqual(out_v, exp_v)
    self.assertArraysEqual(out_i, exp_i)

    distinct = np.array(
        [3, 14, 9, 0, 2, 11, 5, 1, 8, 15, 6, 7, 12, 4, 13, 10],
        dtype=np.float32).reshape(shape)
    xd = jax.device_put(distinct, spec)
    w_shape = [1] * len(shape)
    w_shape[axis] = k
    w = np.arange(1, k + 1, dtype=np.float32).reshape(w_shape)

    def loss(a):
      return (lax.top_k(a, k=k, axis=axis)[0] * w).sum()

    exp_g = jax.grad(loss)(distinct)
    with mesh.jax_partitioning(False):
      sdy_g = jax.jit(jax.grad(loss))(xd)
    self.assertEqual(sdy_g.sharding, xd.sharding)
    self.assertArraysEqual(sdy_g, exp_g)

    @jax.jit
    def step_aux(a):
      return jax.value_and_grad(
          lambda z: ((z * z).sum(), lax.top_k(z, k=k, axis=axis)[0]),
          has_aux=True)(a)

    (_, aux), vag_g = step_aux(xd)
    self.assertEqual(aux.sharding, exp_v.sharding)
    self.assertEqual(vag_g.sharding, xd.sharding)
    self.assertArraysEqual(vag_g, 2 * distinct)

    out_g = jax.jit(jax.grad(loss))(xd)
    self.assertEqual(out_g.sharding, xd.sharding)
    self.assertArraysEqual(out_g, exp_g)

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_reduce_precision(self, mesh):
    x = jax.device_put(
        (np.arange(16, dtype=np.float32).reshape(4, 4) + 0.12345),
        P('x', 'y'))

    @jax.jit
    def f(a):
      return lax.reduce_precision(a, exponent_bits=8, mantissa_bits=7)

    with mesh.jax_partitioning(False):
      expected = f(x)

    out = f(x)
    self.assertEqual(out.sharding, expected.sharding)
    self.assertArraysEqual(out, expected)

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_threefry_and_iota_2x32(self, mesh):
    from jax._src.random import prng, threefry2x32

    k = jax.device_put(
        np.arange(4, dtype=np.uint32).reshape(4, 1), P('x', None))
    c_sharded = jax.device_put(
        np.arange(16, dtype=np.uint32).reshape(4, 4), P('x', None))

    @jax.jit
    def f(k, cs):
      c0, c1 = prng.iota_2x32_shape((4, 4))
      r0, r1 = threefry2x32.threefry2x32_p.bind(
          k, k + np.uint32(1), c0 + cs, c1)
      return r0, r1

    with mesh.jax_partitioning(False):
      exp0, exp1 = f(k, c_sharded)

    out0, out1 = f(k, c_sharded)
    self.assertEqual(out0.sharding, exp0.sharding)
    self.assertEqual(out1.sharding, exp1.sharding)
    self.assertArraysEqual(out0, exp0)
    self.assertArraysEqual(out1, exp1)

  @parameterized.parameters(
      ((4, 6), P('x', 'y'), np.uint32, None),
      ((8, 6), P(('x', 'y'), 'z'), np.uint8, 2),
  )
  @jtu.with_explicit_mesh((2, 2, 2), ('x', 'y', 'z'))
  def test_random_bits_out_sharding(self, shape, spec, dtype, ns, mesh):
    key = jax.random.key(123)

    @jax.jit
    def f(k):
      return jax.random.bits(
          k, shape, dtype=dtype, num_streams=ns, out_sharding=spec)

    with mesh.jax_partitioning(False):
      expected = f(key)
    self.assertIn('sdy.manual_computation', f.lower(key).as_text())
    out = f(key)
    for o, e in zip((out,) if ns is None else out,
                    (expected,) if ns is None else expected):
      self.assertEqual(o.sharding, NamedSharding(mesh, spec))
      self.assertArraysEqual(o, e)

  def test_random_prng_size_one_and_auto_context_mesh(self):
    key = jax.random.key(42)
    mesh_1slice = jtu.create_mesh(
        (1, 2, 2), ('dcn', 'data', 'model'),
        axis_types=(AxisType.Explicit,) * 3)
    spec_1s = P(('dcn', 'data'), 'model')
    exp_1s = NamedSharding(mesh_1slice, P('data', 'model'))

    @jax.jit
    def split_and_bits_1s(k):
      return (
          prng.random_split(k, (4,), out_sharding=spec_1s),
          prng.random_bits(k, 32, (4,), out_sharding=spec_1s)[0],
      )

    for s2 in (False, True):
      with (mesh_1slice.jax_partitioning(s2),
            jax.remove_size_one_mesh_axis_from_type(True),
            jax.set_mesh(mesh_1slice)):
        keys_1s = jax.device_put(
            jax.random.split(key, 4), P(('dcn', 'data')))
        out_split, out_bits = split_and_bits_1s(keys_1s)
        self.assertEqual(out_split.sharding, exp_1s)
        self.assertEqual(out_bits.sharding, exp_1s)

    auto_mesh = jtu.create_mesh(
        (2, 2), ('x', 'y'), axis_types=(AxisType.Auto,) * 2)
    with self.assertRaisesRegex(
        ValueError, 'requires all mesh `axis_types` to be `Explicit` or `Manual`'
    ):
      with auto_mesh.jax_partitioning(True):
        pass
    with self.assertRaisesRegex(
        ValueError, 'requires all mesh `axis_types` to be `Explicit` or `Manual`'
    ):
      with jax.sharding.get_abstract_mesh().jax_partitioning(True):
        pass
    ctx_mesh = jax.sharding.AbstractMesh(
        (2, 2), ('x', 'y'), axis_types=(AxisType.Auto,) * 2)
    keys_auto = jax.device_put(
        jax.random.split(key, 4), NamedSharding(auto_mesh, P('x')))

    @jax.jit
    def f_auto_prng(ks):
      with jax.sharding.use_abstract_mesh(ctx_mesh):
        return (
            prng.random_split(ks, (4,), out_sharding=P()),
            prng.random_bits(ks, 32, (4,), out_sharding=P())[0],
        )

    with self.assertRaisesRegex(ValueError, 'Auto'):
      f_auto_prng.lower(keys_auto)

    with config.jax_partitioning(False):
      f_auto_prng(keys_auto)  # doesn't crash

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_random_bits_and_iota_2x32_cases(self, mesh):
    key = jax.random.key(42)
    s2d = NamedSharding(mesh, P('x', 'y'))

    @jax.jit
    def iota_fn():
      return prng.iota_2x32_shape((4, 6), out_sharding=P('x', 'y'))

    lowered_iota = iota_fn.lower().as_text()
    self.assertIn('sdy.manual_computation', lowered_iota)
    self.assertNotIn('4x6xui64', lowered_iota)
    self.assertNotIn('0xui', lowered_iota)
    self.assertNotIn('shift_right_logical', lowered_iota)

    def replicated_iota():
      return prng.iota_2x32_shape((4, 6))

    @jax.jit
    def short_spec_iota():
      return prng.iota_2x32_shape((4, 6), out_sharding=P('x'))

    replicated = jax.jit(replicated_iota)
    manual = jax.jit(jax.shard_map(replicated_iota, out_specs=P()))
    with mesh.jax_partitioning(False):
      expected = replicated()
    self.assertNotIn('4x6xui64', replicated.lower().as_text())
    self.assertNotIn('4x6xui64', manual.lower().as_text())
    self.assertArraysEqual(replicated(), expected)
    short_out = short_spec_iota()
    self.assertEqual(short_out[1].sharding, NamedSharding(mesh, P('x', None)))
    self.assertArraysEqual(short_out, expected)
    self.assertArraysEqual(manual(), expected)

    @jax.jit
    def f(k):
      return jax.random.bits(
          k, (4, 6), dtype=jnp.uint32, out_sharding=P('x', 'y'))

    hlo = f.lower(key).compile().as_text()
    assert hlo is not None
    self.assertNotIn('Sharding', hlo)
    self.assertIn('u32[2,3]', hlo)
    self.assertNotIn('u32[4,6]', hlo)

    with jax.enable_x64(True):
      @jax.jit
      def f64(k):
        return jax.random.bits(
            k, (4, 6), dtype=jnp.uint64, out_sharding=P('x', 'y'))

      with mesh.jax_partitioning(False):
        exp64 = f64(key)
      self.assertArraysEqual(f64(key), exp64)

    @jax.jit
    @jax.shard_map(mesh=mesh, in_specs=P(), out_specs=P('x', None),
                   axis_names={'x'})
    def partial_shmap(k):
      return jax.random.bits(
          jax.random.fold_in(k, lax.axis_index('x')), (2, 6),
          dtype=jnp.uint32, out_sharding=P(None, 'y'))

    with mesh.jax_partitioning(False):
      exp_partial = partial_shmap(key)
    out_partial = partial_shmap(key)
    self.assertEqual(out_partial.sharding, s2d)
    self.assertArraysEqual(out_partial, exp_partial)

    sh_keys = jax.device_put(jax.random.split(key, 2), P('x'))

    def bits_1d(k):
      return jax.random.bits(k, (4,), dtype=jnp.uint32, out_sharding=P('y'))

    f_vmap = jax.jit(jax.vmap(bits_1d))
    with mesh.jax_partitioning(False):
      exp_vmap = f_vmap(sh_keys)
    self.assertArraysEqual(f_vmap(sh_keys), exp_vmap)

    with jax.enable_x64(False):
      s = (4, (1 << 16) + 1, (1 << 16) - 1)

      @jax.jit
      def large_iota():
        return prng.iota_2x32_shape(s, out_sharding=P('x', None, None))

      lowered_large = large_iota.lower().as_text()
      self.assertNotIn('ui64', lowered_large)
      self.assertNotIn('mulhi', lowered_large)

      a = np.array([0, 1, 0xFFFF, 0x10000, 0x9E3779B9, 0xFFFFFFFF], np.uint32)
      cs = (0, 1, 0xFFFF, 0x10001, 0xD2511F53, 0xFFFFFFFF)

      @jax.jit
      def mulhi_all(x):
        return tuple(prng._mulhi_u32_const(x, c) for c in cs)

      for out_c, c in zip(mulhi_all(a), cs):
        self.assertArraysEqual(
            out_c,
            np.uint32((a.astype(np.uint64) * np.uint64(c)) >> np.uint64(32)))

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_random_samplers_out_sharding(self, mesh):
    key = jax.random.key(17)
    p_sh = jax.device_put(
        jnp.linspace(0.5, 1.5, 16).reshape(4, 4), P('x', None))
    p_1d = jnp.linspace(0.1, 0.9, 4)
    arr_x = jax.device_put(
        jnp.arange(16, dtype=jnp.int32).reshape(4, 4), P('x', None))
    logits_x = jax.device_put(
        jnp.linspace(0.0, 2.0, 24).reshape(4, 6), P('x', None))

    @jax.jit
    def f(k, p2d, p1d, ax, lx):
      return (
          jax.random.uniform(
              k, (4, 4), minval=p2d, maxval=2.0, out_sharding=P('x', 'y')),
          jax.random.rayleigh(k, p1d, (4, 4), out_sharding=P('x', 'y')),
          jax.random.gamma(
              k, p2d, (4, 4), method='approximate', out_sharding=P('x', 'y')),
          jax.random.permutation(
              k, ax, axis=1, independent=True, out_sharding=P('x', 'y')),
          jax.random.categorical(
              k, lx, shape=(2, 4), replace=True, out_sharding=P('y', 'x')),
      )

    with mesh.jax_partitioning(False):
      expected = f(key, p_sh, p_1d, arr_x, logits_x)

    self.assertIn(
        'sdy.manual_computation',
        f.lower(key, p_sh, p_1d, arr_x, logits_x).as_text(),
    )
    outs = f(key, p_sh, p_1d, arr_x, logits_x)
    expected_specs = (
        P('x', 'y'), P('x', 'y'), P('x', 'y'), P('x', 'y'), P('y', 'x'))
    for out, exp, spec in zip(outs, expected, expected_specs):
      self.assertEqual(out.sharding, NamedSharding(mesh, spec))
      if jnp.issubdtype(out.dtype, jnp.inexact):
        self.assertAllClose(out, exp, atol=1e-6, rtol=1e-6)
      else:
        self.assertArraysEqual(out, exp)

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_random_unsupported_samplers_not_implemented(self, mesh):
    del mesh
    key = jax.random.key(0)

    @jax.jit
    def rbg_bits(k):
      return jax.random.bits(k, (4, 4), out_sharding=P('x', 'y'))

    @jax.jit
    def urbg_gamma(k):
      return jax.random.gamma(k, 2.0, (4, 4), out_sharding=P('x', 'y'))

    @jax.jit
    def ortho_fn(k):
      return jax.random.orthogonal(k, 4, shape=(4,), out_sharding=P('x', None, None))

    @jax.jit
    def mvn_fn(k):
      return jax.random.multivariate_normal(
          k, jnp.zeros(4), jnp.eye(4), shape=(4,), out_sharding=P('x', None))

    with self.assertRaises(NotImplementedError):
      rbg_bits.lower(jax.random.key(7, impl='rbg'))
    with self.assertRaises(NotImplementedError):
      urbg_gamma.lower(jax.random.key(0, impl='unsafe_rbg'))
    with self.assertRaises(NotImplementedError):
      ortho_fn.lower(key)
    with self.assertRaises(NotImplementedError):
      mvn_fn.lower(key)

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_edtype_casts(self, mesh):
    dt = dtypes.primal_tangent_dtype(jnp.int8, jnp.float32)
    x = jax.device_put(
        np.arange(16, dtype=np.int8).reshape(4, 4), P('x', 'y'))

    @jax.jit
    def f(a):
      return a.astype(dt).astype(jnp.int8)

    with mesh.jax_partitioning(False):
      self.assertNotIn('sdy.manual_computation', f.lower(x).as_text())
      expected = f(x)

    self.assertIn('sdy.manual_computation', f.lower(x).as_text())
    out = f(x)
    self.assertEqual(out.sharding, expected.sharding)
    self.assertArraysEqual(out, expected)

  @parameterized.parameters(
      ((4, 8), P('x', 'y')),
      ((8, 3), P(('x', 'y'), None)),
      ((2, 2), P(None, None)),
      ((), None),
  )
  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_empty(self, shape, spec, mesh):
    @jax.jit
    def f():
      return lax.empty(shape, jnp.float32, out_sharding=spec)

    with mesh.jax_partitioning(False):
      self.assertNotIn('sdy.manual_computation', f.lower().as_text())
      expected = f()

    self.assertIn('sdy.manual_computation', f.lower().as_text())

    # lax.empty returns uninitialized memory, so compare typeof and sharding.
    out = f()
    self.assertEqual(jax.typeof(out), jax.typeof(expected))
    self.assertEqual(out.sharding, expected.sharding)
    expected_spec = P() if spec is None else spec
    self.assertEqual(out.sharding, NamedSharding(mesh, expected_spec))

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_passthrough_and_composite_primitives(self, mesh):
    from jax.ad_checkpoint import checkpoint_name
    from jax.experimental import xla_metadata

    x = jax.device_put(
        np.arange(16, dtype=np.float32).reshape(4, 4), P('x', 'y')
    )
    y = jax.device_put(np.arange(4, dtype=np.int32), P('x'))

    def f(x, y):
      x = xla_metadata.set_xla_metadata(x + x, test_attr='keep_me')
      x = checkpoint_name(lax.stop_gradient(x), 'act')
      x, y = lax.optimization_barrier((x, y))
      k1, k2 = jax.random.split(jax.random.key(0))
      k1 = jax.random.clone(jax.random.fold_in(k1, 1))
      bits = jax.random.bits(k2, (4,))
      return x, y, jax.random.key_data(k1), bits

    f_jit = jax.jit(f)

    with mesh.jax_partitioning(False):
      self.assertNotIn('sdy.manual_computation', f_jit.lower(x, y).as_text())
      expected = f_jit(x, y)

    lowered = f_jit.lower(x, y).as_text()
    self.assertIn('sdy.manual_computation', lowered)
    self.assertIn('keep_me', lowered)

    for out, exp in zip(f_jit(x, y), expected):
      self.assertEqual(out.sharding, exp.sharding)
      self.assertArraysEqual(out, exp)

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_remat_opt(self, mesh):
    x = jax.device_put(
        np.arange(1, 17, dtype=np.float32).reshape(4, 4), P('x', 'y'))

    g = jax.custom_vjp(jnp.sin)
    g.defvjp(lambda u: (jnp.sin(u), jnp.cos(u)), lambda c, ct: (c * ct,),
             optimize_remat=True)

    @jax.jit
    def f(a):
      _, vjp_fn = jax.vjp(jax.checkpoint(g), a)
      (grad_a,) = vjp_fn(a)
      return grad_a

    with mesh.jax_partitioning(False):
      expected = f(x)

    out = f(x)
    self.assertEqual(out.sharding, expected.sharding)
    self.assertArraysEqual(out, expected)

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_linear_call(self, mesh):
    from jax._src import custom_derivatives

    x = jax.device_put(
        np.arange(1, 17, dtype=np.float32).reshape(4, 4), P('x', 'y'))

    @jax.jit
    def f(a):
      def h(u):
        return custom_derivatives.linear_call(
            lambda r, v: r * v, lambda r, ct: r * ct, jnp.float32(3.0), u)

      _, vjp_fn = jax.vjp(h, a)
      (grad_a,) = vjp_fn(a)
      return grad_a

    with mesh.jax_partitioning(False):
      expected = f(x)

    out = f(x)
    self.assertEqual(out.sharding, expected.sharding)
    self.assertArraysEqual(out, expected)

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_integer_pow(self, mesh):
    x = jax.device_put(
        np.arange(16, dtype=np.float32).reshape(4, 4), P('x', 'y'))

    @jax.jit
    def f(a):
      return a ** 3

    with mesh.jax_partitioning(False):
      expected = f(x)

    out = f(x)
    self.assertEqual(out.sharding, expected.sharding)
    self.assertArraysEqual(out, expected)

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_copy(self, mesh):
    x = jax.device_put(
        np.arange(16, dtype=np.float32).reshape(4, 4), P('x', 'y'))

    @jax.jit
    def f(a):
      return jnp.copy(a)

    with mesh.jax_partitioning(False):
      self.assertNotIn('sdy.manual_computation', f.lower(x).as_text())
      expected = f(x)

    self.assertEmpty(pxla.partition_jaxpr(jax.make_jaxpr(jnp.copy)(x)).eqns)
    self.assertNotIn('sdy.manual_computation', f.lower(x).as_text())
    out = f(x)
    self.assertEqual(out.sharding, expected.sharding)
    self.assertArraysEqual(out, expected)

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_call_exported(self, mesh):
    x = jax.device_put(
        np.arange(16, dtype=np.float32).reshape(4, 4), P('x', 'y'))

    @jax.jit
    def g(a):
      return jnp.sum(a * 2, axis=0)

    with mesh.jax_partitioning(False):
      ref_exported = jax.export.export(g)(x)
      expected = ref_exported.call(x)

    exported = jax.export.export(g)(x)
    out = jax.jit(exported.call)(x)
    self.assertEqual(out.sharding, expected.sharding)
    self.assertArraysEqual(out, expected)
    self.assertArraysEqual(jax.jit(ref_exported.call)(x), expected)

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_bitcast_convert_type(self, mesh):
    x32 = jax.device_put(
        np.arange(16, dtype=np.int32).reshape(4, 4), P('x', 'y'))
    x16 = jax.device_put(
        np.arange(8, dtype=np.int16).reshape(4, 2), P('x', None))

    @jax.jit
    def f(a32, a16):
      same = lax.bitcast_convert_type(a32, np.float32)
      narrow = lax.bitcast_convert_type(a32, np.int16)
      wide = lax.bitcast_convert_type(a16, np.int32)
      return same, narrow, wide

    with mesh.jax_partitioning(False):
      expected = f(x32, x16)

    for out, exp in zip(f(x32, x16), expected):
      self.assertEqual(out.sharding, exp.sharding)
      self.assertArraysEqual(out, exp)

    bad_x16 = jax.device_put(
        np.arange(8, dtype=np.int16).reshape(4, 2), P('x', 'y'))

    with self.assertRaises(NotImplementedError):
      jax.jit(lambda a: lax.bitcast_convert_type(a, np.int32)).lower(bad_x16)

  @parameterized.parameters(
      ((4, 4), P('x', None), 1),
      ((4, 4), P('x', None), 0),
      ((4, 4), P('x', 'y'), 1),
      ((2, 4, 2), P('x', 'y', None), 1),
      ((16,), P(('x', 'y')), 0),
      ((16,), P(('y', 'x')), 0),
  )
  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_argmin_and_argmax(self, shape, spec, axis, mesh):
    vals = np.array(
        [3, 1, 9, 0, 2, 9, 5, 1, 8, 0, 9, 7, 6, 4, 3, 0], dtype=np.float32
    ).reshape(shape)
    x = jax.device_put(vals, spec)

    @jax.jit
    def f(a):
      return jnp.argmin(a, axis=axis), jnp.argmax(a, axis=axis)

    with mesh.jax_partitioning(False):
      exp_min, exp_max = f(x)

    out_min, out_max = f(x)
    self.assertEqual(out_min.sharding, exp_min.sharding)
    self.assertEqual(out_max.sharding, exp_max.sharding)
    self.assertArraysEqual(out_min, exp_min)
    self.assertArraysEqual(out_max, exp_max)

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_sort(self, mesh):
    keys = jax.device_put(
        np.array([[3, 1, 4, 0], [2, 9, 5, 1], [8, 0, 2, 7], [6, 4, 3, 5]],
                 dtype=np.float32),
        P('x', None))
    vals = jax.device_put(
        np.arange(16, dtype=np.int32).reshape(4, 4), P('x', None))

    @jax.jit
    def f(k, v):
      return lax.sort(k, dimension=1), lax.sort((k, v), dimension=1, num_keys=1)

    with mesh.jax_partitioning(False):
      exp_s, (exp_k, exp_v) = f(keys, vals)

    out_s, (out_k, out_v) = f(keys, vals)
    for out, exp in ((out_s, exp_s), (out_k, exp_k), (out_v, exp_v)):
      self.assertEqual(out.sharding, exp.sharding)
      self.assertArraysEqual(out, exp)

    with self.assertRaises(core.ShardingTypeError):
      jax.jit(lambda k: lax.sort(k, dimension=0)).lower(keys)

    const_vals = np.arange(100, 116, dtype=np.int32).reshape(4, 4)

    @jax.jit
    def sort_const(k):
      return lax.sort((k, const_vals), dimension=1, num_keys=1)

    out_ck, out_cv = sort_const(keys)
    self.assertEqual(out_cv.sharding, NamedSharding(mesh, P('x', None)))
    self.assertArraysEqual(out_ck, np.sort(keys, axis=1))
    self.assertArraysEqual(
        out_cv,
        np.take_along_axis(const_vals, np.argsort(keys, axis=1), axis=1))

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_cumred(self, mesh):
    x = jax.device_put(
        np.arange(1, 17, dtype=np.float32).reshape(4, 4), P('x', None))

    @jax.jit
    def f(a):
      return jnp.cumsum(a, axis=1), jnp.cumprod(a, axis=1)

    with mesh.jax_partitioning(False):
      exp_sum, exp_prod = f(x)

    out_sum, out_prod = f(x)
    self.assertEqual(out_sum.sharding, exp_sum.sharding)
    self.assertEqual(out_prod.sharding, exp_prod.sharding)
    self.assertArraysEqual(out_sum, exp_sum)
    self.assertArraysEqual(out_prod, exp_prod)

    with self.assertRaises(core.ShardingTypeError):
      jax.jit(lambda a: jnp.cumsum(a, axis=0)).lower(x)

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_dynamic_slice(self, mesh):
    x = jax.device_put(
        np.arange(48, dtype=np.float32).reshape(4, 3, 4), P('x', None, 'y'))
    off = jax.device_put(np.int32(1), P())

    @jax.jit
    def f(a, i):
      return lax.dynamic_slice(a, (i, i, i), (4, 1, 4))

    with mesh.jax_partitioning(False):
      self.assertNotIn('sdy.manual_computation', f.lower(x, off).as_text())
      expected = f(x, off)

    self.assertIn('sdy.manual_computation', f.lower(x, off).as_text())

    out = f(x, off)
    self.assertEqual(out.sharding, expected.sharding)
    self.assertArraysEqual(out, expected)

    with self.assertRaises(NotImplementedError):
      jax.jit(lambda a: lax.dynamic_slice(a, (1, 0, 0), (2, 2, 4))).lower(x)

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_dynamic_update_slice(self, mesh):
    x = jax.device_put(
        np.arange(48, dtype=np.float32).reshape(4, 3, 4), P('x', None, 'y'))
    upd = jax.device_put(
        np.ones((4, 1, 4), dtype=np.float32), P('x', None, 'y'))
    off = jax.device_put(np.int32(1), P())

    @jax.jit
    def f(a, u, i):
      return lax.dynamic_update_slice(a, u, (i, i, i))

    with mesh.jax_partitioning(False):
      expected = f(x, upd, off)

    out = f(x, upd, off)
    self.assertEqual(out.sharding, expected.sharding)
    self.assertArraysEqual(out, expected)

    bad_upd = jax.device_put(
        np.zeros((2, 3, 4), dtype=np.float32), P('x', None, 'y'))

    with self.assertRaises(NotImplementedError):
      jax.jit(
          lambda a, u: lax.dynamic_update_slice(a, u, (0, 0, 0))
      ).lower(x, bad_upd)

    rep_upd = jax.device_put(
        np.zeros((4, 1, 4), dtype=np.float32), P(None, None, None))

    with self.assertRaises(core.ShardingTypeError):
      jax.jit(
          lambda a, u: lax.dynamic_update_slice(a, u, (0, 0, 0))
      ).lower(x, rep_upd)

    # lax.scan allocates its output buffer via lax.empty2 and writes via
    # dynamic_update_slice.
    c0 = jax.device_put(
        np.arange(8, dtype=np.float32).reshape(2, 4), P('x', 'y'))

    @jax.jit
    def run_scan(c):
      def body(carry, _):
        return carry + 1, carry * 2

      return lax.scan(body, c, None, length=3)

    with mesh.jax_partitioning(False):
      expected_carry, expected_ys = run_scan(c0)

    carry, ys = run_scan(c0)
    self.assertEqual(carry.sharding, expected_carry.sharding)
    self.assertEqual(ys.sharding, expected_ys.sharding)
    self.assertArraysEqual(carry, expected_carry)
    self.assertArraysEqual(ys, expected_ys)

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_gather(self, mesh):
    x = jax.device_put(
        np.arange(48, dtype=np.float32).reshape(4, 3, 4), P('x', None, 'y'))
    table = jax.device_put(
        np.arange(32, dtype=np.float32).reshape(8, 4), P(None, 'y'))
    sharded_idx = jax.device_put(
        np.array([2, 0, 5, 1], dtype=np.int32), P('x'))
    idx = jax.device_put(np.array([2, 0], dtype=np.int32), P(None))

    xy_vec = jax.device_put(
        np.arange(16, dtype=np.float32).reshape(8, 2), P(('x', 'y'), None))

    @jax.jit
    def f(a, tbl, xy, s_idx, i):
      vds = jax.vmap(
          lambda r, j: lax.dynamic_slice(r, (j, np.int32(0)), (1, 4))
      )(a, s_idx)
      emb = tbl.at[s_idx].get(out_sharding=P('x', 'y'))
      sh_col = a.at[i].get(out_sharding=P(None, None, 'y'))
      sh_2d = a.at[i, i].get(out_sharding=P(None, 'y'))
      sh_bool = (a > 20).at[i].get(out_sharding=P(None, None, 'y'))
      sh_xy = xy.at[i].get(out_sharding=P(None, None))
      taa = jnp.take_along_axis(
          a, i[:, None, None], axis=0, mode='promise_in_bounds',
          out_sharding=P(None, None, 'y'))
      return vds, emb, tbl[i], sh_col, sh_2d, sh_bool, sh_xy, taa

    with mesh.jax_partitioning(False):
      expected = f(x, table, xy_vec, sharded_idx, idx)

    for out, exp in zip(f(x, table, xy_vec, sharded_idx, idx), expected):
      self.assertEqual(out.sharding, exp.sharding)
      self.assertArraysEqual(out, exp)

    with self.assertRaises(NotImplementedError):
      jax.jit(
          lambda t: t.at[idx].get(out_sharding=P(None, None))
      ).lower(table)

    with self.assertRaises(NotImplementedError):
      jax.jit(
          lambda a, s_idx: a.at[s_idx].get(out_sharding=P('x', None, 'y'))
      ).lower(x, sharded_idx)

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_gather_fill_nan(self, mesh):
    x = jax.device_put(np.arange(8., dtype=np.float32).reshape(4, 2), P('x', 'y'))
    idx = jax.device_put(np.array([[1], [2], [-1], [5]], dtype=np.int32), P())

    @jax.jit
    def f(x, idx):
      return jnp.take_along_axis(
          x, idx, axis=0, wrap_negative_indices=False, out_sharding=P(None, 'y'))

    out = f(x, idx)
    expected = np.array(
        [[2., 3.], [4., 5.], [np.nan, np.nan], [np.nan, np.nan]], dtype=np.float32)
    self.assertEqual(out.sharding, NamedSharding(mesh, P(None, 'y')))
    self.assertArraysEqual(out, expected)
    self.assertEqual(f.lower(x, idx).as_text().count('stablehlo.all_reduce'), 1)

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_gather_fill_grad(self, mesh):
    x = jax.device_put(np.arange(8., dtype=np.float32).reshape(2, 4),
                       P('x', 'y'))
    idx = jax.device_put(np.array([[1, 5], [2, -1]], dtype=np.int32), P('x'))

    @jax.jit
    def f(x, idx):
      y = jnp.take_along_axis(x, idx, axis=-1, wrap_negative_indices=False,
                              out_sharding=P('x', None))
      return jnp.sum(y ** 2)

    g = jax.grad(f)(x, idx)
    expected = np.array([[0., 2., 0., 0.], [0., 0., 12., 0.]], dtype=np.float32)
    self.assertEqual(g.sharding, NamedSharding(mesh, P('x', 'y')))
    self.assertArraysEqual(g, expected)

  @jtu.with_explicit_mesh((2,), 'x')
  def test_gather_fill_bool(self, mesh):
    np_inp = np.array(
        [[False, True], [False, False], [True, False], [False, False]])
    x = jax.device_put(np_inp, P('x'))
    idx = jax.device_put(np.array([[1], [2], [4]], dtype=np.int32), P())

    @jax.jit
    def f(x, idx):
      return jnp.take_along_axis(x, idx, axis=0, out_sharding=P(None, None))

    out = f(x, idx)
    expected = np.array([[False, False], [True, False], [True, True]])
    self.assertEqual(out.sharding, NamedSharding(mesh, P(None, None)))
    self.assertArraysEqual(out, expected)

  @jtu.with_explicit_mesh((2,), 'x')
  def test_gather_fill_multidim(self, mesh):
    x = jax.device_put(np.arange(12, dtype=np.int32).reshape(4, 3), P('x'))
    rows = jax.device_put(np.array([1, 2, 5, 0], dtype=np.int32), P())
    cols = jax.device_put(np.array([2, 0, 1, 4], dtype=np.int32), P())

    @jax.jit
    def f(x, rows, cols):
      return x.at[rows, cols].get(
          mode='fill', fill_value=-1, out_sharding=P(None))

    out = f(x, rows, cols)
    self.assertEqual(out.sharding, NamedSharding(mesh, P(None)))
    self.assertArraysEqual(out, np.array([5, 6, -1, -1], dtype=np.int32))

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_gather_fill_reduced(self, mesh):
    x = jax.device_put(
        np.arange(8., dtype=np.float32).reshape(4, 2),
        P('x', None, reduced={'y'}))
    idx = jax.device_put(np.array([[1], [2], [5]], dtype=np.int32), P())

    @jax.jit
    def f(x, idx):
      return jnp.take_along_axis(
          x, idx, axis=0, out_sharding=P(None, None, reduced={'y'}))

    out = f(x, idx)
    expected = np.array([[2., 3.], [4., 5.], [np.nan, np.nan]],
                        dtype=np.float32)
    self.assertEqual(
        out.sharding, NamedSharding(mesh, P(None, None, reduced={'y'})))
    self.assertArraysEqual(out, expected)

  @jtu.with_explicit_mesh((2,), 'x')
  def test_gather_float8_e8m0fnu_raises(self, mesh):
    x = jax.device_put(np.ones((4, 2), dtype=jnp.float8_e8m0fnu), P('x'))
    idx = jax.device_put(np.array([[1], [2]], dtype=np.int32), P())

    @jax.jit
    def f(x, idx):
      return jnp.take_along_axis(x, idx, axis=0, out_sharding=P(None, None))

    with self.assertRaises(NotImplementedError):
      f.lower(x, idx)

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_scatter(self, mesh):
    x = jax.device_put(
        np.arange(16, dtype=np.float32).reshape(4, 4), P(None, 'y'))
    upd = jax.device_put(
        np.arange(8, dtype=np.float32).reshape(2, 4), P(None, 'y'))
    idx = jax.device_put(np.array([3, 1], dtype=np.int32), P(None))
    bx = jax.device_put(
        np.arange(48, dtype=np.float32).reshape(4, 3, 4), P('x', None, 'y'))
    bupd = jax.device_put(np.ones((4, 4), dtype=np.float32), P('x', 'y'))
    bidx = jax.device_put(np.array([2, 0, 1, 2], dtype=np.int32), P('x'))

    full_upd = jax.device_put(np.ones((4, 4), dtype=np.float32), P(None, 'y'))
    full_dnums = lax.ScatterDimensionNumbers(
        update_window_dims=(0, 1),
        inserted_window_dims=(),
        scatter_dims_to_operand_dims=(0, 1),
    )

    xy = jax.device_put(
        np.arange(16, dtype=np.float32).reshape(4, 4), P('x', 'y'))
    xy_vec = jax.device_put(
        np.arange(16, dtype=np.float32).reshape(8, 2), P(('x', 'y'), None))
    # Unsorted index map with 2 sharded dims; the last 2 rows are dropped.
    raw_idx = np.array([[1, 3], [2, 0], [-1, 0], [0, 9]], dtype=np.int32)
    rev_dnums = lax.ScatterDimensionNumbers(
        update_window_dims=(),
        inserted_window_dims=(0, 1),
        scatter_dims_to_operand_dims=(1, 0),
    )

    @jax.jit
    def f(a, u, i, ba, bu, bi, fu, xy, xy_vec):
      s_set = a.at[i].set(u)
      s_add = a.at[i].add(u, out_sharding=P(None, 'y'))
      s_max = a.at[i].max(u)
      s_vmap = jax.vmap(lambda r, j, v: r.at[j].add(v))(ba, bi, bu)
      s_clip = lax.scatter(
          a, jnp.array([0, 1], dtype=np.int32), fu, full_dnums, mode='clip')
      sh_set = xy.at[i].set(u, out_sharding=P('x', 'y'))
      sh_add = xy.at[i].add(
          u, mode='promise_in_bounds', out_sharding=P('x', 'y'))
      sh_2d = lax.scatter_add(
          xy, raw_idx, jnp.arange(4, dtype=np.float32), rev_dnums,
          out_sharding=P('x', 'y'))
      sh_xy = xy_vec.at[i].add(1.0, out_sharding=P(('x', 'y'), None))
      sh_row0 = xy_vec.at[(0, slice(0, 2, 1))].add(
          1.0, out_sharding=P(('x', 'y'), None))
      return (s_set, s_add, s_max, s_vmap, s_clip,
              sh_set, sh_add, sh_2d, sh_xy, sh_row0)

    args = (x, upd, idx, bx, bupd, bidx, full_upd, xy, xy_vec)

    with mesh.jax_partitioning(False):
      expected = f(*args)

    for out, exp in zip(f(*args), expected):
      self.assertEqual(out.sharding, exp.sharding)
      self.assertArraysEqual(out, exp)

    # Indices must stay 64-bit: int32 would wrap 2**32 + 1 to 1.
    with jax.enable_x64(True):
      @jax.jit
      def add_big(a, i):
        return lax.scatter_add(
            a, i, jnp.ones(2, dtype=np.float32), rev_dnums,
            out_sharding=P('x', 'y'))

      big_idx = np.array([[2**32 + 1, 0], [1, 2]], dtype=np.int64)
      with config.jax_partitioning(False):
        expected_big = add_big(xy, big_idx)
      self.assertArraysEqual(add_big(xy, big_idx), expected_big)

    with self.assertRaises(core.ShardingTypeError):
      jax.jit(lambda a: a.at[idx].add(upd)).lower(xy)

    with self.assertRaises(NotImplementedError):
      jax.jit(
          lambda a: a.at[idx].add(upd, mode='clip', out_sharding=P('x', 'y'))
      ).lower(xy)

    # The sharded inserted dim 0 has no index component.
    no_idx_dnums = lax.ScatterDimensionNumbers(
        update_window_dims=(0,),
        inserted_window_dims=(0,),
        scatter_dims_to_operand_dims=(1,),
    )
    with self.assertRaises(NotImplementedError):
      jax.jit(lambda a, u: lax.scatter_add(
          a, np.zeros(1, np.int32), u, no_idx_dnums,
          mode='promise_in_bounds', out_sharding=P('x', 'y'))).lower(xy, upd[0])

    with self.assertRaises(NotImplementedError):
      jax.jit(lambda a: a.at[idx].add(upd, out_sharding=P(None, None))).lower(x)

    op_nx = jax.device_put(np.zeros((2, 2), dtype=np.float32), P(None, 'x'))
    idx_xn = jax.device_put(np.zeros((2, 1), dtype=np.int32), P('x', None))
    batch_dnums = lax.ScatterDimensionNumbers(
        update_window_dims=(1,),
        inserted_window_dims=(),
        scatter_dims_to_operand_dims=(1,),
        operand_batching_dims=(0,),
        scatter_indices_batching_dims=(0,),
    )

    with self.assertRaises(NotImplementedError):
      jax.jit(lambda a, i: lax.scatter_add(
          a, i, a, batch_dnums, out_sharding=P(None, 'x')
      )).lower(op_nx, idx_xn)

    rep1d = jax.device_put(np.ones((4,), dtype=np.float32), P(None))

    with self.assertRaises(NotImplementedError):
      jax.jit(lambda r: r.at[0].apply(lambda v: v + 1.0)).lower(rep1d)

    with self.assertRaises(NotImplementedError):
      jax.jit(lambda a: lax.scatter(
          a, jnp.array([0, 1], dtype=np.int32), full_upd, full_dnums,
          mode='fill')).lower(x)

  @parameterized.parameters(
      ((4, 4), P('x', None), 1, 3),
      ((4, 4), P('x', None), 0, 3),
      ((4, 4), P('x', 'y'), -1, 2),
      ((4, 4), P('x', 'y'), -1, 3),
      ((2, 4, 2), P('x', 'y', None), 1, 3),
      ((16,), P(('x', 'y')), 0, 5),
      ((16,), P(('y', 'x')), -1, 6),
  )
  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_approx_top_k(self, shape, spec, axis, k, mesh):
    vals = np.array(
        [3, 14, 9, 0, 2, 11, 5, 1, 8, 15, 6, 7, 12, 4, 13, 10],
        dtype=np.float32,
    ).reshape(shape)
    x = jax.device_put(vals, spec)

    @jax.jit
    def f(a):
      max_v, max_i = lax.approx_max_k(a, k=k, reduction_dimension=axis)
      min_v, min_i = lax.approx_min_k(a, k=k, reduction_dimension=axis)
      return max_v, max_i, min_v, min_i

    with mesh.jax_partitioning(False):
      expected = f(x)

    for out, exp in zip(f(x), expected):
      self.assertEqual(out.sharding, exp.sharding)
      self.assertArraysEqual(out, exp)

    w_shape = [1] * len(shape)
    w_shape[axis] = k
    w = np.arange(1, k + 1, dtype=np.float32).reshape(w_shape)

    def loss(a):
      max_v, _ = lax.approx_max_k(a, k=k, reduction_dimension=axis)
      min_v, _ = lax.approx_min_k(a, k=k, reduction_dimension=axis)
      return ((max_v - 2 * min_v) * w).sum()

    exp_g = jax.grad(loss)(vals)
    with mesh.jax_partitioning(False):
      sdy_g = jax.jit(jax.grad(loss))(x)
    self.assertEqual(sdy_g.sharding, x.sharding)
    self.assertArraysEqual(sdy_g, exp_g)

    @jax.jit
    def step_aux(a):
      return jax.value_and_grad(
          lambda z: (
              (z * z).sum(),
              lax.approx_max_k(z, k=k, reduction_dimension=axis)[0],
          ),
          has_aux=True)(a)

    (_, aux), vag_g = step_aux(x)
    self.assertEqual(aux.sharding, expected[0].sharding)
    self.assertEqual(vag_g.sharding, x.sharding)
    self.assertArraysEqual(vag_g, 2 * vals)

    out_g = jax.jit(jax.grad(loss))(x)
    self.assertEqual(out_g.sharding, x.sharding)
    self.assertArraysEqual(out_g, exp_g)

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_approx_top_k_partial_reduce(self, mesh):
    big = jax.device_put(
        np.sin(np.arange(1, 2049, dtype=np.float32)).reshape(2, 1024),
        P(None, ('x', 'y')))
    f10 = jax.jit(lambda a: lax.approx_max_k(a, k=10))
    with mesh.jax_partitioning(False):
      exp_v, exp_i = f10(big)
    out_v, out_i = f10(big)
    self.assertArraysEqual(out_v, exp_v)
    self.assertArraysEqual(out_i, exp_i)

    # k=200 > per-shard cand_size=128 (shard_size=256, N=1024).
    v200, i200 = jax.jit(lambda a: lax.approx_max_k(a, k=200))(big)
    self.assertEqual(v200.shape, (2, 200))
    self.assertEqual(i200.shape, (2, 200))

    # k=400 > shard_size=256 with cand_size >= shard_size (exact branch).
    f400 = jax.jit(lambda a: lax.approx_max_k(a, k=400, recall_target=0.5))
    self.assertNotIn(
        'PartialReduce',
        f400.trace(big).lower(lowering_platforms=('tpu',)).as_text('hlo'))
    with mesh.jax_partitioning(False):
      exp400_v, exp400_i = f400(big)
    out400_v, out400_i = f400(big)
    self.assertArraysEqual(out400_v, exp400_v)
    self.assertArraysEqual(out400_i, exp400_i)

    # num_shards * cand_size (4 * 128 = 512) < k=600 uses exact branch.
    f600 = jax.jit(lambda a: lax.approx_max_k(a, k=600, recall_target=0.1))
    self.assertNotIn(
        'PartialReduce',
        f600.trace(big).lower(lowering_platforms=('tpu',)).as_text('hlo'))
    exp600_v, exp600_i = lax.top_k(big, k=600)
    out600_v, out600_i = f600(big)
    self.assertArraysEqual(out600_v, exp600_v)
    self.assertArraysEqual(out600_i, exp600_i)

  @jtu.with_explicit_mesh((2, 2, 2), ('x', 'y', 'z'))
  def test_reduce_and_gather_all_reduce_axis_order(self, mesh):
    expected_axes = (
        'axes = [#stablehlo.axis_ref<name = "x">,'
        ' #stablehlo.axis_ref<name = "y">, #stablehlo.axis_ref<name = "z">]'
    )
    np_f32 = np.arange(64, dtype=np.float32).reshape(4, 2, 8)
    np_bool = (np_f32 % 7) == 0
    arr_f32 = jax.device_put(np_f32, P(('y', 'x'), 'z', None))
    arr_bool = jax.device_put(np_bool, P(('y', 'x'), 'z', None))

    sum_fn = jax.jit(jnp.sum)
    self.assertIn(expected_axes, sum_fn.lower(arr_f32).as_text())
    self.assertAllClose(sum_fn(arr_f32), np_f32.sum())

    any_fn = jax.jit(jnp.any)
    self.assertIn(expected_axes, any_fn.lower(arr_bool).as_text())
    self.assertArraysEqual(any_fn(arr_bool), np_bool.any())

    @jax.jit
    def gather_fn(a, rows, cols):
      return a.at[rows, cols].get(
          mode='promise_in_bounds', out_sharding=P(None, None))

    rows = np.array([0, 3, 1], dtype=np.int32)
    cols = np.array([1, 0, 1], dtype=np.int32)
    for arr, ref in ((arr_f32, np_f32), (arr_bool, np_bool)):
      self.assertIn(expected_axes, gather_fn.lower(arr, rows, cols).as_text())
      self.assertArraysEqual(gather_fn(arr, rows, cols), ref[rows, cols])

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_call_wrappers_and_token_passthrough(self, mesh):
    from jax._src.compute_on import compute_on
    from jax._src.program_order import program_order
    from jax._src.xla_metadata import xla_metadata_call2

    np_x = np.arange(16, dtype=np.float32).reshape(4, 4) / 16.0
    np_y = (np.arange(16, dtype=np.float32).reshape(4, 4) + 1.0) / 16.0
    x = jax.device_put(np_x, P('x', None))
    y = jax.device_put(np_y, P(None, 'y'))

    def inner_fn(a, b):
      return jnp.sin(a) + (a @ b)

    closed_jaxpr = jax.make_jaxpr(inner_fn)(x, y)

    @jax.jit
    def f_eval_jaxpr(a, b):
      out, = core.eval_jaxpr_p.bind(a, b, call_jaxpr=closed_jaxpr)
      return out

    @jax.jit
    @program_order(enforce=False)
    def f_program_order_loose(a, b):
      tok = lax.create_token()
      _, a = lax.optimization_barrier((tok, a * 2.0))
      return a @ (b + 1.0)

    @jax.jit
    @program_order(enforce=True, strict_in_out=True)
    def f_program_order_strict(a, b):
      u = a * 2.0
      v = b + 1.0
      return u @ v

    @xla_metadata_call2({'scheduling_group': 'g1'})
    def tagged(a, b):
      return jnp.cos(a @ b) * 2.0

    @jax.jit
    def f_metadata(a, b):
      return tagged(a, b)

    @compute_on(
        compute_type='device_host', out_memory_spaces=jax.memory.Space.Device)
    def on_host(a):
      return a * 3.0

    @jax.jit
    def f_compute_on(a, b):
      return on_host(a) @ b

    for name, fn in (
        ('eval_jaxpr', f_eval_jaxpr),
        ('program_order_loose', f_program_order_loose),
        ('program_order_strict', f_program_order_strict),
        ('xla_metadata_call', f_metadata),
        ('compute_on', f_compute_on),
    ):
      with self.subTest(case=name):
        with mesh.jax_partitioning(False):
          expected = fn(x, y)
        self.assertIn('sdy.manual_computation', fn.lower(x, y).as_text())
        out = fn(x, y)
        self.assertEqual(out.sharding, expected.sharding)
        self.assertAllClose(out, expected)

    @xla_metadata_call2({'scheduling_group': 'g2'})
    def tagged_elem(a, b):
      return jnp.cos(a) * b + a

    def metadata_loss(a, b):
      return tagged_elem(a, b).sum()

    x_xy = jax.device_put(np_x, P('x', 'y'))
    y_xy = jax.device_put(np_y, P('x', 'y'))
    grad_fn = jax.jit(jax.grad(metadata_loss, argnums=(0, 1)))
    with mesh.jax_partitioning(False):
      exp_gx, exp_gy = grad_fn(x_xy, y_xy)
    self.assertIn('sdy.manual_computation', grad_fn.lower(x_xy, y_xy).as_text())
    out_gx, out_gy = grad_fn(x_xy, y_xy)
    self.assertEqual(out_gx.sharding, exp_gx.sharding)
    self.assertEqual(out_gy.sharding, exp_gy.sharding)
    self.assertAllClose(out_gx, exp_gx)
    self.assertAllClose(out_gy, exp_gy)

  @parameterized.parameters('philox4x32', 'philox2x32', 'threefry4x32')
  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_prng_4x32_and_philox(self, impl, mesh):
    seeds = jax.device_put(np.arange(4, dtype=np.int32), P('x'))

    def sample_one(seed):
      key = jax.random.key(seed, impl=impl)
      return jax.random.bits(key, (8,))

    sample = jax.jit(jax.vmap(sample_one))

    with mesh.jax_partitioning(False):
      expected = sample(seeds)

    self.assertIn('sdy.manual_computation', sample.lower(seeds).as_text())
    out = sample(seeds)
    self.assertEqual(out.sharding, expected.sharding)
    self.assertArraysEqual(out, expected)

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_philox_and_threefry4x32_broadcast_bind(self, mesh):
    from jax._src.random import philox2x32, philox4x32, threefry4x32

    k = jax.device_put(
        np.arange(4, dtype=np.uint32).reshape(4, 1), P('x', None))
    c_xy = jax.device_put(
        np.arange(16, dtype=np.uint32).reshape(4, 4), P('x', 'y'))
    c_rep = np.uint32(7)

    @jax.jit
    def run_all(k_in, c_in):
      p2 = philox2x32.philox2x32_p.bind(k_in, c_in, c_in + c_rep)
      p4 = philox4x32.philox4x32_p.bind(
          k_in, k_in + c_rep, c_in, c_in + np.uint32(1), c_rep, c_in)
      t4 = threefry4x32.threefry4x32_p.bind(
          k_in, k_in + np.uint32(1), c_rep, c_rep,
          c_in, c_in + np.uint32(2), c_rep, c_in)
      return p2[0] ^ p4[0] ^ t4[0]

    with mesh.jax_partitioning(False):
      expected = run_all(k, c_xy)

    out = run_all(k, c_xy)
    self.assertEqual(out.sharding, expected.sharding)
    self.assertArraysEqual(out, expected)

  @parameterized.parameters(
      ((4, 6), P('x', None), (), False),
      ((4, 6), P('x', None), (1,), False),
      ((4, 6), P('x', None), (0,), True),
      ((4, 6), P('x', 'y'), (0, 1), True),
      ((8, 4), P(('y', 'x'), 'z'), (0,), True),
      ((4, 4, 2), P('y', 'x', 'z'), (0, 2), True),
  )
  @jtu.with_explicit_mesh((2, 2, 2), ('x', 'y', 'z'))
  def test_rev(self, shape, spec, dims, has_permute, mesh):
    np_x = np.arange(math.prod(shape), dtype=np.float32).reshape(shape)
    x = jax.device_put(np_x, spec)

    @jax.jit
    def f(a):
      return lax.rev(a, dims)

    with mesh.jax_partitioning(False):
      expected = f(x)

    lowered_text = f.lower(x).as_text()
    self.assertIn('sdy.manual_computation', lowered_text)
    self.assertEqual('collective_permute' in lowered_text, has_permute)
    if has_permute:
      self.assertLess(
          lowered_text.index('collective_permute'),
          lowered_text.index('stablehlo.reverse'))

    out = f(x)
    self.assertEqual(out.sharding, expected.sharding)
    self.assertArraysEqual(out, expected)

    w = np.arange(1, math.prod(shape) + 1, dtype=np.float32).reshape(shape)

    def loss(a):
      return (lax.rev(a, dims) * w).sum()

    with mesh.jax_partitioning(False):
      exp_grad = jax.jit(jax.grad(loss))(x)

    out_grad = jax.jit(jax.grad(loss))(x)
    self.assertEqual(out_grad.sharding, exp_grad.sharding)
    self.assertArraysEqual(out_grad, exp_grad)

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_optimization_barrier(self, mesh):
    np_x = np.arange(16, dtype=np.float32).reshape(4, 4) / 16.0
    np_y = (np.arange(16, dtype=np.float32).reshape(4, 4) + 1.0) / 16.0
    x = jax.device_put(np_x, P('x', 'y'))
    y = jax.device_put(np_y, P('x', None))

    @jax.jit
    def f_arrays(a, b):
      u, v = lax.optimization_barrier((a, b))
      return u + v

    with mesh.jax_partitioning(False):
      expected = f_arrays(x, y)

    lowered_text = f_arrays.lower(x, y).as_text()
    self.assertIn('sdy.manual_computation', lowered_text)
    self.assertIn('stablehlo.optimization_barrier', lowered_text)
    self.assertIn(': tensor<2x2xf32>, tensor<2x4xf32>', lowered_text)

    out = f_arrays(x, y)
    self.assertEqual(out.sharding, expected.sharding)
    self.assertAllClose(out, expected)

    def loss(a, b):
      return f_arrays(a, b).sum()

    grad_fn = jax.jit(jax.grad(loss, argnums=(0, 1)))

    with mesh.jax_partitioning(False):
      exp_gx, exp_gy = grad_fn(x, y)

    out_gx, out_gy = grad_fn(x, y)
    self.assertEqual(out_gx.sharding, exp_gx.sharding)
    self.assertEqual(out_gy.sharding, exp_gy.sharding)
    self.assertAllClose(out_gx, exp_gx)
    self.assertAllClose(out_gy, exp_gy)

    @jax.jit
    def f_token(a):
      tok = lax.create_token()
      _, a2 = lax.optimization_barrier((tok, a))
      return a2

    with mesh.jax_partitioning(False):
      exp_tok = f_token(x)

    tok_lowered_text = f_token.lower(x).as_text()
    self.assertIn('sdy.manual_computation', tok_lowered_text)
    self.assertIn('stablehlo.optimization_barrier', tok_lowered_text)
    self.assertIn(': !stablehlo.token, tensor<2x2xf32>', tok_lowered_text)
    out_tok = f_token(x)
    self.assertEqual(out_tok.sharding, exp_tok.sharding)
    self.assertAllClose(out_tok, exp_tok)

    ref_aval = jax._src.state.types.AbstractRef(
        jax._src.core.ShapedArray((4,), np.float32))
    with self.assertRaisesRegex(
        NotImplementedError, 'Partitioning rule for `optimization_barrier`'):
      jax._src.lax.lax._optimization_barrier_collective_rule([ref_aval], [])

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_remat_prevent_cse(self, mesh):
    np_x = np.arange(16, dtype=np.float32).reshape(4, 4) / 16.0
    np_y = (np.arange(16, dtype=np.float32).reshape(4, 4) + 1.0) / 16.0
    x = jax.device_put(np_x, P('x', 'y'))
    y = jax.device_put(np_y, P('x', None))

    @functools.partial(remat, prevent_cse=True)
    def step(a, b):
      return jnp.sin(a) * jnp.cos(b)

    def loss(a, b):
      return step(a, b).sum()

    grad_fn = jax.jit(jax.grad(loss, argnums=(0, 1)))
    with mesh.jax_partitioning(False):
      exp_gx, exp_gy = grad_fn(x, y)

    lowered_text = grad_fn.lower(x, y).as_text()
    self.assertEqual(lowered_text.count('stablehlo.optimization_barrier'), 1)
    self.assertIn(
        ': tensor<2x2xf32>, tensor<2x4xf32>, tensor<2x2xf32>', lowered_text)

    out_gx, out_gy = grad_fn(x, y)
    self.assertEqual(out_gx.sharding, exp_gx.sharding)
    self.assertEqual(out_gy.sharding, exp_gy.sharding)
    self.assertAllClose(out_gx, exp_gx)
    self.assertAllClose(out_gy, exp_gy)

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_device_put_passthrough(self, mesh):
    np_x = np.arange(16, dtype=np.float32).reshape(4, 4)
    np_y = (np.arange(16, dtype=np.float32).reshape(4, 4) + 1.0)
    x = jax.device_put(np_x, P('x', 'y'))
    y_host = jax.device_put(
        np_y, NamedSharding(mesh, P('x', None), memory_kind='pinned_host'))
    const_np = np.arange(4, dtype=np.float32).reshape(1, 4)

    @jax.jit
    def f(a, b_host):
      a_host, b_dev = jax.device_put(
          (a, b_host), (jax.memory.Space.Host, jax.memory.Space.Device))
      b_dev2 = jax.device_put(
          b_host, NamedSharding(mesh, P('x', None), memory_kind='device'))
      c_rep = jax.device_put(const_np, NamedSharding(mesh, P()))
      return a_host, b_dev + b_dev2 + c_rep

    with mesh.jax_partitioning(False):
      exp_host, exp_dev = f(x, y_host)

    out_host, out_dev = f(x, y_host)
    self.assertEqual(
        out_host.sharding,
        NamedSharding(mesh, P('x', 'y'), memory_kind='pinned_host'))
    self.assertEqual(
        out_dev.sharding,
        NamedSharding(mesh, P('x', None), memory_kind='device'))
    self.assertAllClose(out_host, exp_host)
    self.assertAllClose(out_dev, exp_dev)

    lowered_tpu = f.trace(x, y_host).lower(lowering_platforms=('tpu',))
    self.assertIn('annotate_device_placement', lowered_tpu.as_text())

    def loss(a, b_host):
      a_host = jax.device_put(a, jax.memory.Space.Host)
      a_back = jax.device_put(a_host, jax.memory.Space.Device)
      b_dev = jax.device_put(
          b_host, NamedSharding(mesh, P('x', None), memory_kind='device'))
      return (a_back * 2.0).sum() + (b_dev * 3.0).sum()

    grad_fn = jax.jit(jax.grad(loss, argnums=(0, 1)))

    with mesh.jax_partitioning(False):
      exp_ga, exp_gb = grad_fn(x, y_host)

    out_ga, out_gb = grad_fn(x, y_host)
    self.assertEqual(out_ga.sharding, exp_ga.sharding)
    self.assertEqual(out_gb.sharding, exp_gb.sharding)
    self.assertAllClose(out_ga, exp_ga)
    self.assertAllClose(out_gb, exp_gb)

    policy = jax.checkpoint_policies.save_and_offload_only_these_names(
        names_which_can_be_saved=[],
        names_which_can_be_offloaded=['offloaded'],
        offload_src='device',
        offload_dst='pinned_host',
    )

    @functools.partial(remat, policy=policy)
    def remat_step(a):
      h = checkpoint_name(a * 2.0, 'offloaded')
      return jnp.sin(h)

    def remat_loss(a):
      return remat_step(a).sum()

    remat_grad_fn = jax.jit(jax.grad(remat_loss))
    with mesh.jax_partitioning(False):
      exp_remat_grad = remat_grad_fn(x)

    out_remat_grad = remat_grad_fn(x)
    self.assertEqual(out_remat_grad.sharding, exp_remat_grad.sharding)
    self.assertAllClose(out_remat_grad, exp_remat_grad)

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_device_put_reshard_raises(self, mesh):
    x = jax.device_put(np.arange(16, dtype=np.float32).reshape(4, 4), P('x', None))

    @jax.jit
    def reshard_on_device(a):
      return jax.device_put(a, NamedSharding(mesh, P(None, 'y')))

    with self.assertRaisesRegex(
        NotImplementedError, 'Resharding via `jax.device_put`'):
      reshard_on_device.lower(x)

    @jax.jit
    def reshard_to_host(a):
      return jax.device_put(
          a, NamedSharding(mesh, P(None, 'y'), memory_kind='pinned_host'))

    with self.assertRaisesRegex(
        NotImplementedError, 'Resharding via `jax.device_put`'):
      reshard_to_host.lower(x)

    @jax.jit
    def shard_constant():
      return jax.device_put(
          jnp.arange(8, dtype=np.float32), NamedSharding(mesh, P('x')))

    with self.assertRaisesRegex(
        NotImplementedError, 'Resharding via `jax.device_put`'):
      shard_constant.lower()

    other_mesh = jax.sharding.Mesh(
        mesh.devices.reshape(4), ('z',), axis_types=(AxisType.Explicit,))

    @jax.jit
    def put_other_mesh(a):
      return jax.device_put(a, NamedSharding(other_mesh, P()))

    with self.assertRaisesRegex(
        NotImplementedError, 'Resharding via `jax.device_put`'):
      put_other_mesh.lower(x)

    gspmd_rep = jax._src.sharding_impls.GSPMDSharding.get_replicated(
        list(mesh.devices.flat))

    @jax.jit
    def put_gspmd(a):
      return jax.device_put(a, gspmd_rep)

    with self.assertRaises(NotImplementedError):
      put_gspmd.lower(x)

  @parameterized.named_parameters(
      ('stop_gradient', lax.stop_gradient, 'float_arr'),
      (
          'checkpoint_name',
          functools.partial(checkpoint_name, name='act'),
          'float_arr',
      ),
      ('random_seed', jax.vmap(jax.random.key), 'seeds'),
      ('random_wrap', jax.random.wrap_key_data, 'raw_key_data'),
      ('random_unwrap', jax.random.key_data, 'keys'),
      ('random_clone', jax.random.clone, 'keys'),
      ('raw_bits', functools.partial(prng.raw_bits, shape=(3,)), 'keys'),
      (
          'raw_bits_4x32',
          functools.partial(prng.raw_bits, shape=(3,)),
          'keys_4x32',
      ),
  )
  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_first_order_noop_and_prng_partitioning_rules(
      self, fn, arg_kind, mesh
  ):
    if arg_kind == 'float_arr':
      arg = jax.device_put(
          np.arange(16, dtype=np.float32).reshape(4, 4), P('x', 'y')
      )
    elif arg_kind == 'seeds':
      arg = jax.device_put(np.arange(4, dtype=np.int32), P('x'))
    elif arg_kind == 'raw_key_data':
      arg = jax.device_put(
          np.arange(8, dtype=np.uint32).reshape(4, 2), P('x', None)
      )
    elif arg_kind == 'keys':
      raw_key_data = jax.device_put(
          np.arange(8, dtype=np.uint32).reshape(4, 2), P('x', None)
      )
      with mesh.jax_partitioning(False):
        arg = jax.random.wrap_key_data(raw_key_data)
    else:
      assert arg_kind == 'keys_4x32'
      seeds = jax.device_put(np.arange(4, dtype=np.int32), P('x'))
      with mesh.jax_partitioning(False):
        arg = jax.vmap(
            functools.partial(jax.random.key, impl='threefry4x32')
        )(seeds)

    f_jit = jax.jit(fn)

    with mesh.jax_partitioning(False):
      self.assertNotIn('sdy.manual_computation', f_jit.lower(arg).as_text())
      expected = f_jit(arg)

    if arg_kind == 'float_arr' or fn is jax.random.clone:
      self.assertNotIn('sdy.manual_computation', f_jit.lower(arg).as_text())
    else:
      self.assertIn('sdy.manual_computation', f_jit.lower(arg).as_text())
    out = f_jit(arg)
    out_leaves, out_treedef = jax.tree.flatten(out)
    exp_leaves, exp_treedef = jax.tree.flatten(expected)
    self.assertEqual(out_treedef, exp_treedef)
    for out_leaf, exp_leaf in zip(out_leaves, exp_leaves):
      self.assertEqual(out_leaf.sharding, exp_leaf.sharding)
      if jax.dtypes.issubdtype(out_leaf.dtype, jax.dtypes.prng_key):
        self.assertArraysEqual(
            jax.random.key_data(out_leaf), jax.random.key_data(exp_leaf)
        )
      else:
        self.assertArraysEqual(out_leaf, exp_leaf)

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_custom_vmap(self, mesh):
    x = jax.device_put(
        np.arange(16, dtype=np.float32).reshape(4, 4), P('x', 'y')
    )

    @jax.custom_batching.custom_vmap
    def f(a):
      return jnp.sum(a * 2.0, axis=-1)

    @f.def_vmap
    def f_vmap(axis_size, in_batched, a):
      del axis_size
      (batched,) = in_batched
      if not batched:
        return f(a), False
      return jnp.sum(a * 2.0, axis=-1), True

    @jax.jit
    def call_direct(a):
      return f(a)

    @jax.jit
    def call_vmapped(a):
      return jax.vmap(f)(a)

    @jax.jit
    def call_jvp(a):
      return jax.jvp(f, (a,), (jnp.ones_like(a),))

    for fn in (call_direct, call_vmapped):
      with mesh.jax_partitioning(False):
        self.assertNotIn('sdy.manual_computation', fn.lower(x).as_text())
        expected = fn(x)
      self.assertIn('sdy.manual_computation', fn.lower(x).as_text())
      out = fn(x)
      self.assertEqual(out.sharding, expected.sharding)
      self.assertArraysEqual(out, expected)

    with mesh.jax_partitioning(False):
      self.assertNotIn('sdy.manual_computation', call_jvp.lower(x).as_text())
      exp_p, exp_t = call_jvp(x)
    self.assertIn('sdy.manual_computation', call_jvp.lower(x).as_text())
    out_p, out_t = call_jvp(x)
    self.assertEqual(out_p.sharding, exp_p.sharding)
    self.assertEqual(out_t.sharding, exp_t.sharding)
    self.assertArraysEqual(out_p, exp_p)
    self.assertArraysEqual(out_t, exp_t)

    x_seq = jax.device_put(
        np.arange(32, dtype=np.float32).reshape(2, 4, 4), P(None, 'x', 'y')
    )

    @jax.jit
    def call_seq_vmap(a):
      return jax.vmap(jax.custom_batching.sequential_vmap(jnp.sin))(a)

    with mesh.jax_partitioning(False):
      self.assertNotIn(
          'sdy.manual_computation', call_seq_vmap.lower(x_seq).as_text()
      )
      exp_seq = call_seq_vmap(x_seq)
    self.assertIn(
        'sdy.manual_computation', call_seq_vmap.lower(x_seq).as_text()
    )
    out_seq = call_seq_vmap(x_seq)
    self.assertEqual(out_seq.sharding, exp_seq.sharding)
    self.assertArraysEqual(out_seq, exp_seq)

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_platform_dependent(self, mesh):
    x = jax.device_put(
        np.arange(16, dtype=np.float32).reshape(4, 4), P('x', 'y')
    )

    @jax.jit
    def f(a):
      return lax.platform_dependent(
          a, tpu=lambda y: y + 1.0, default=lambda y: y + 2.0
      )

    with mesh.jax_partitioning(False):
      self.assertNotIn('sdy.manual_computation', f.lower(x).as_text())
      expected = f(x)

    lowered_text = f.lower(x).as_text()
    self.assertIn('sdy.manual_computation', lowered_text)
    out = f(x)
    self.assertEqual(out.sharding, expected.sharding)
    self.assertAllClose(out, expected)

    tpu_mlir = f.trace(x).lower(lowering_platforms=('tpu',)).as_text()
    self.assertIn('sdy.manual_computation', tpu_mlir)
    self.assertIn('stablehlo.add', tpu_mlir)

    exported = jax.export.export(f, platforms=('cpu', 'tpu'))(x)
    self.assertIn('sdy.manual_computation', exported.mlir_module())
    self.assertIn('stablehlo.case', exported.mlir_module())

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_partition_jaxpr(self, mesh):
    x = jax.device_put(
        np.arange(16, dtype=np.float32).reshape(4, 4), P('x', 'y')
    )
    c = jax.device_put(np.ones((4, 4), dtype=np.float32), P('x', 'y'))

    def true_fn(a):
      return jnp.sum(a + c, axis=1)

    def false_fn(a):
      return jnp.sum(a, axis=1)

    def f(pred, a):
      return lax.cond(pred, true_fn, false_fn, a)

    partitioned = pxla.partition_jaxpr(jax.make_jaxpr(f)(True, x))
    self.assertLen(partitioned.eqns, 2)
    self.assertIs(partitioned.eqns[0].primitive, shard_map_p)
    self.assertIs(partitioned.eqns[1].primitive, lax.cond_p)
    false_branch, true_branch = partitioned.eqns[1].params['branches']
    self.assertIs(false_branch.eqns[0].primitive, shard_map_p)
    self.assertIs(true_branch.eqns[0].primitive, shard_map_p)
    out = core.eval_jaxpr(partitioned, partitioned.consts, True, x)[0]
    self.assertArraysEqual(
        out, np.array([10.0, 26.0, 42.0, 58.0], dtype=np.float32)
    )

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_remat_random_gamma(self, mesh):
    key = jax.random.key(0)
    a = jax.device_put(np.ones((4, 4), dtype=np.float32), P('x', 'y'))

    @jax.jit
    @remat
    def f(k, alpha):
      return jax.random.gamma(k, alpha)

    with mesh.jax_partitioning(False):
      expected = f(key, a)
    out = f(key, a)
    self.assertEqual(out.sharding, NamedSharding(mesh, P('x', 'y')))
    self.assertAllClose(out, expected)

  @jtu.with_explicit_mesh((2, 2), ('m', 'e'))
  def test_partial_shard_map_vma_and_reduced(self, mesh):
    x = jax.device_put(
        np.arange(16, dtype=np.float32).reshape(4, 4), P('m', 'e')
    )

    def identity(a):
      return a

    def branch(pred, a):
      y = lax.cond(pred, identity, jnp.sin, a)
      r = lax.pcast(lax.psum(y, 'm'), 'm', to='reduced')
      return jax.reshard(r, P(None, None))

    @jax.jit
    def f(pred, a):
      return jax.shard_map(
          functools.partial(branch, pred),
          mesh=mesh,
          in_specs=P('m', None),
          out_specs=P(None, None, reduced={'m'}),
          axis_names={'m'},
      )(a)

    partitioned = pxla.partition_jaxpr(jax.make_jaxpr(f)(True, x))
    self.assertNotIn('pvary', str(partitioned))
    with mesh.jax_partitioning(False):
      expected = f(True, x)
    out = f(True, x)
    self.assertEqual(out.sharding, expected.sharding)
    self.assertArraysEqual(out, expected)

  @jtu.with_explicit_mesh((2,), ('x',))
  def test_partition_jaxpr_drops_noop_primitives(self, mesh):
    x = jax.device_put(np.arange(2, dtype=np.float32), P(None))

    def body(a):
      a = lax.stop_gradient(checkpoint_name(a, 'inner'))
      v = lax.pcast(a, 'x', to='varying')
      r = lax.pcast(a, 'x', to='reduced')
      rv = lax.pcast(r, 'x', to='varying')
      return v, r, rv

    def f(a):
      a = lax.stop_gradient(checkpoint_name(a, 'outer'))
      return jax.shard_map(
          body,
          in_specs=P(None),
          out_specs=(P('x'), P(None, reduced={'x'}), P('x')),
      )(a)

    partitioned = pxla.partition_jaxpr(jax.make_jaxpr(f)(x))
    self.assertLen(partitioned.eqns, 1)
    self.assertEmpty(partitioned.eqns[0].params['jaxpr'].eqns)
    v, r, rv = jax.jit(f)(x)
    self.assertArraysEqual(v, np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float32))
    self.assertArraysEqual(r, np.array([0.0, 1.0], dtype=np.float32))
    self.assertArraysEqual(rv, np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float32))

    k = jax.random.key(0)
    self.assertEmpty(
        pxla.partition_jaxpr(jax.make_jaxpr(jax.random.clone)(k)).eqns)

    @jax.jit
    def clone_twice(key):
      g = jax.jit(jax.random.bits)
      return g(key), g(jax.random.clone(key))

    with jax.debug_key_reuse(True), jax.enable_checks(True):
      b0, b1 = clone_twice(jax.random.key(0))
    self.assertArraysEqual(b0, b1)

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_partition_jaxpr_drops_noop_primitives_partial_manual(self, mesh):
    x = jax.device_put(
        np.arange(4, dtype=np.float32).reshape(2, 2), P(None, 'y')
    )

    def body(a):
      a = lax.stop_gradient(checkpoint_name(a, 'inner'))
      v = lax.pcast(a, 'x', to='varying')
      r = lax.pcast(a, 'x', to='reduced')
      rv = lax.pcast(r, 'x', to='varying')
      return v, r, rv

    def f(a):
      a = lax.stop_gradient(checkpoint_name(a, 'outer'))
      return jax.shard_map(
          body,
          in_specs=P(None, None),
          out_specs=(
              P('x', None),
              P(None, None, reduced={'x'}),
              P('x', None),
          ),
          axis_names={'x'},
      )(a)

    partitioned = pxla.partition_jaxpr(jax.make_jaxpr(f)(x))
    self.assertLen(partitioned.eqns, 1)
    self.assertEmpty(partitioned.eqns[0].params['jaxpr'].eqns)
    v, r, rv = jax.jit(f)(x)
    expected_v = np.array(
        [[0.0, 1.0], [2.0, 3.0], [0.0, 1.0], [2.0, 3.0]], dtype=np.float32
    )
    self.assertArraysEqual(v, expected_v)
    self.assertArraysEqual(r, x)
    self.assertArraysEqual(rv, expected_v)

  @jtu.with_explicit_mesh((2,), 'x')
  def test_partition_jaxpr_rewrites_vma_collectives(self, mesh):
    x = jax.device_put(np.arange(4, dtype=np.float32), P('x'))

    @jax.shard_map(out_specs=(P(None), P(None, reduced={'x'}), P(None)))
    def f(a):
      return (lax.all_gather(a, 'x', tiled=True, to='invarying'),
              lax.all_gather(a, 'x', tiled=True, to='reduced'),
              lax.psum(a, 'x'))

    jaxpr = pxla.partition_jaxpr(jax.make_jaxpr(f)(x))
    e0, e1, e2 = jaxpr.eqns[0].params['jaxpr'].eqns
    self.assertEqual((e0.primitive.name, e1.primitive.name, e2.primitive.name),
                     ('all_gather', 'all_gather', 'psum'))
    inv, red, s = jax.jit(f)(x)
    self.assertArraysEqual(inv, x)
    self.assertArraysEqual(red, x)
    self.assertArraysEqual(s, np.array([2., 4.], dtype=np.float32))

  @jtu.with_explicit_mesh((2, 2), ('m', 'e'))
  def test_partition_jaxpr_rewrites_vma_collectives_partial_manual(self, mesh):
    x = jax.device_put(np.arange(8, dtype=np.float32).reshape(4, 2), P('m', 'e'))

    @jax.shard_map(
        out_specs=(P(None, None), P(None, None, reduced={'m'}), P(None, None)),
        axis_names=frozenset({'m'}))
    def f(a):
      return (lax.all_gather(a, 'm', tiled=True, to='invarying'),
              lax.all_gather(a, 'm', tiled=True, to='reduced'),
              lax.psum(a, 'm'))

    jaxpr_str = str(pxla.partition_jaxpr(jax.make_jaxpr(f)(x)))
    self.assertNotIn('all_gather_invariant', jaxpr_str)
    self.assertNotIn('all_gather_reduced', jaxpr_str)
    self.assertNotIn('psum_invariant', jaxpr_str)
    inv, red, s = jax.jit(f)(x)
    self.assertArraysEqual(inv, x)
    self.assertArraysEqual(red, x)
    self.assertArraysEqual(s, np.array([[4., 6.], [8., 10.]], dtype=np.float32))

  @jtu.with_explicit_mesh((2, 2), ('m', 'e'))
  def test_psum_preserves_aval_metadata(self, mesh):
    x = jax.device_put(np.arange(4, dtype=np.float32), P('m', reduced={'e'}))

    @jax.jit
    @jax.shard_map(out_specs=P('m'), axis_names=frozenset({'m'}))
    def f(a):
      return lax.psum(a, 'm') + a

    out = f(x)
    self.assertEqual(out.sharding, NamedSharding(mesh, P('m', reduced={'e'})))
    self.assertArraysEqual(out, np.array([2., 5., 4., 7.], dtype=np.float32))

  @jtu.with_explicit_mesh((2,), ('x',))
  def test_result_info_and_xla_metadata_isolation(self, mesh):
    x = jax.device_put(np.arange(4, dtype=np.float32), P('x'))

    @jax.jit
    def inner(a):
      with config.UserContext(config.xla_metadata_context_manager, None):
        return a + 1.0

    @jax.jit
    def f(a):
      with jax._src.xla_metadata.set_xla_metadata(_test_outer='yes'):
        y = inner(a)
      return {'out': y}

    mlir_text = f.lower(x).as_text()
    self.assertIn('jax.result_info = "result[\'out\']"', mlir_text)
    self.assertEqual(mlir_text.count('_test_outer'), 1)

  @jtu.with_explicit_mesh((2,), ('x',))
  def test_all_manual_shard_map_runs_partition_fun(self, mesh):
    x = jax.device_put(np.arange(4, dtype=np.float32), P('x'))

    def step(carry, elem):
      s = carry + lax.psum(elem, 'x')
      return s, s

    def per_shard(local_x):
      _, ys = lax.scan(step, np.float32(0.0), local_x)
      return ys

    def f(a):
      return jax.shard_map(per_shard, out_specs=P('x'))(a)

    partitioned = pxla.partition_jaxpr(jax.make_jaxpr(f)(x))
    body_str = str(partitioned.eqns[0].params['jaxpr'])
    self.assertIn('while[', body_str)
    self.assertNotIn('scan[', body_str)
    self.assertNotIn('shard_map', body_str)
    self.assertArraysEqual(
        jax.jit(f)(x), np.array([2.0, 6.0, 2.0, 6.0], dtype=np.float32)
    )

  @jtu.with_explicit_mesh((2,), ('x',))
  def test_partition_fun_discharges_internal_refs(self, mesh):
    ref_add_p = core.Primitive('test_partition_fun_ref_add')

    def ref_add_impl(a):
      ref = jax.new_ref(a)
      ref[...] = ref[...] + 1.0
      return jax.ref.freeze(ref)

    def ref_add_abstract_eval(a):
      return a

    ref_add_p.def_abstract_eval(ref_add_abstract_eval)
    core.decompose_partition_rules[ref_add_p] = pxla.partition_fun(
        ref_add_impl, multiple_results=False
    )

    x = jax.device_put(np.arange(4, dtype=np.float32), P('x'))
    out = jax.jit(ref_add_p.bind)(x)
    self.assertArraysEqual(
        out, np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    )

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_local_jax_partitioning_false(self, mesh):
    @jax.jit
    def f(a):
      b = a + 1.0
      with mesh.jax_partitioning(False):
        return jnp.sum(b)

    x = jax.device_put(np.ones((4, 4), dtype=np.float32), P('x', 'y'))
    hlo = f.lower(x).as_text()
    self.assertEqual(hlo.count('sdy.manual_computation'), 1)
    self.assertNotIn('all_reduce', hlo)
    self.assertArraysEqual(f(x), np.float32(32.0))

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_local_jax_partitioning_false_auto_axes(self, mesh):
    @jax.jit
    def f(a):
      b = a + 1.0
      with mesh.jax_partitioning(False):
        return jax.sharding.auto_axes(jnp.sum, out_sharding=P())(b)

    x = jax.device_put(np.ones((4, 4), dtype=np.float32), P('x', 'y'))
    self.assertEqual(f.lower(x).as_text().count('sdy.manual_computation'), 1)
    self.assertArraysEqual(f(x), np.float32(32.0))

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_local_jax_partitioning_false_nested_jit(self, mesh):
    @jax.jit
    def inner(b):
      return jnp.sum(b)

    @jax.jit
    def f(a):
      b = a + 1.0
      with mesh.jax_partitioning(False):
        return inner(b)

    x = jax.device_put(np.ones((4, 4), dtype=np.float32), P('x', 'y'))
    self.assertEqual(f.lower(x).as_text().count('sdy.manual_computation'), 1)
    self.assertArraysEqual(f(x), np.float32(32.0))

  @jtu.with_explicit_mesh((2,), ('x',))
  def test_local_jax_partitioning_false_with_jax_to_pallas_errors(self, mesh):
    def f(a):
      with mesh.jax_partitioning(False):
        return a + 1.0

    x = jax.device_put(np.arange(4, dtype=np.float32), P('x'))
    with jax.jax_to_pallas(True):
      with self.assertRaisesRegex(
          ValueError,
          'Cannot lower `add` in `partition_eval_jaxpr` with'
          ' `jax_to_pallas=True` when `jax_partitioning` is not enabled',
      ):
        jax.jit(f).lower(x)

  @jtu.with_explicit_mesh((2,), ('x',))
  def test_while_cond_ordered_effects(self, mesh):
    seen = []

    def record(v):
      seen.append(int(v))

    def emit(v):
      jax._src.callback.io_callback(record, None, v, ordered=True)

    def cond(x):
      s = jnp.sum(x)
      jax.shard_map(emit, out_specs=None)(s)
      return s < 10.0

    def body(x):
      return x + 1.0

    def f(x):
      return lax.while_loop(cond, body, x)

    x = jax.device_put(np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float32), P('x'))
    out = jax.jit(f)(x)
    self.assertArraysEqual(
        out, np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    )
    self.assertEqual(seen, [6, 6, 10, 10])

  @jtu.with_explicit_mesh((2,), ('x',))
  def test_all_manual_shard_map_skips_fop_collective_rule(self, mesh):
    def per_shard(a):
      return jnp.bitwise_or.reduce(a, keepdims=True)

    def f(a):
      return jax.shard_map(per_shard, out_specs=P('x'))(a)

    x = jax.device_put(np.array([1, 2, 4, 8], dtype=np.int32), P('x'))
    self.assertArraysEqual(jax.jit(f)(x), np.array([3, 12], dtype=np.int32))

  def test_empty_outer_mesh_recurses_into_inner_explicit_jit(self):
    mesh = jtu.create_mesh((2,), ('x',), axis_types=(AxisType.Explicit,))
    x = jax.device_put(
        np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32),
        NamedSharding(mesh, P('x')),
    )

    @jax.jit
    def inner(a):
      with jax.sharding.use_abstract_mesh(mesh.abstract_mesh):
        return jnp.sum(a)

    @jax.jit
    def outer(a):
      return inner(a)

    with config.jax_partitioning(True):
      self.assertIn('sdy.manual_computation', outer.lower(x).as_text())
      self.assertArraysEqual(outer(x), np.float32(10.0))

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_partition_cache_reuse(self, mesh):
    @jax.jit
    def layer(a):
      return lax.sin(a)

    def f(a):
      with jax.named_scope('first'):
        a = lax.sin(a)
      with jax.named_scope('second'):
        a = remat(layer)(layer(a))
      return lax.add(lax.add(a, np.float32(1.0)), np.float32(2.0))

    x = jax.device_put(np.arange(4, dtype=np.float32).reshape(2, 2), P('x', 'y'))
    with (jtu.count_jit_tracing_cache_miss() as count,
          jtu.collect_lowered_jaxprs() as lowered):
      ir_text = jax.jit(f).lower(x).as_text(debug_info=True)
    # 1 each for f, layer, remat, sin shard_map, add shard_map, plus 3 for
    # partition_jaxpr tracing f, layer, and remat via trace_to_jaxpr_nocache
    # (which fires test_event("trace_to_jaxpr"), unlike trace_to_jaxpr_dynamic).
    self.assertEqual(count(), 8)
    self.assertIn('first', ir_text)
    self.assertIn('second', ir_text)

    (pj, _), = lowered
    core.check_jaxpr(pj)
    sin_e, jit_e, remat_e, add1_e, add2_e = pj.eqns
    sin_body = sin_e.params['jaxpr']
    self.assertEmpty(sin_body.eqns[0].source_info.traceback.frames)
    self.assertIs(jit_e.params['jaxpr'].eqns[0].params['jaxpr'], sin_body)
    self.assertIs(remat_e.params['jaxpr'].eqns[0].params['jaxpr'],
                  jit_e.params['jaxpr'])
    self.assertIs(add1_e.params['jaxpr'], add2_e.params['jaxpr'])

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_partition_cache_context_separation(self, mesh):
    def inner(a):
      return jnp.sin(jnp.sin(a))

    def f(a):
      a = jnp.sin(a)
      with jax._src.xla_metadata.set_xla_metadata(tag='m1'):
        a = inner(a)
      return jax.shard_map(inner, out_specs=P('x', None), axis_names={'x'})(a)

    x = jax.device_put(np.arange(4, dtype=np.float32).reshape(2, 2), P('x', 'y'))
    top_e, m0, m1, shmap_e = pxla.partition_jaxpr(jax.make_jaxpr(f)(x)).eqns
    s0, s1 = shmap_e.params['jaxpr'].eqns
    self.assertIsNot(m0.params['jaxpr'], top_e.params['jaxpr'])
    self.assertIs(m1.params['jaxpr'], m0.params['jaxpr'])
    self.assertEqual(m0.params['jaxpr'].eqns[0].ctx.xla_metadata, {'tag': 'm1'})
    self.assertIs(s0.params['jaxpr'], s1.params['jaxpr'])
    self.assertIsNot(s0.params['jaxpr'], top_e.params['jaxpr'])

  @jtu.with_explicit_mesh((2,), ('x',))
  def test_batched_while_sharded_predicate_not_implemented(self, mesh):
    def cond(c):
      return c < 3

    def body(c):
      return c + 1

    def step(c):
      return lax.while_loop(cond, body, c)

    x = jax.device_put(np.array([0, 1, 2, 4], dtype=np.int32), P('x'))
    with self.assertRaisesRegex(
        NotImplementedError, r'sharded non-scalar predicate.*bool\[4@x\]'
    ):
      jax.jit(jax.vmap(step)).lower(x)

  @jtu.with_explicit_mesh((2,), ('x',))
  def test_batched_while_unsharded_predicate(self, mesh):
    def cond(c):
      return c < 3

    def body(c):
      return c + 1

    def step(c):
      return lax.while_loop(cond, body, c)

    x = jax.device_put(np.array([0, 1, 2, 4], dtype=np.int32), P(None))
    out = jax.jit(jax.vmap(step))(x)
    self.assertArraysEqual(out, np.array([3, 3, 3, 4], dtype=np.int32))

  @jtu.with_explicit_mesh((2,), ('x',))
  def test_partition_jaxpr_discharges_run_state(self, mesh):
    def stateful(x_ref):
      x_ref[...] = x_ref[...] + np.float32(1.0)

    def f(x):
      return jax._src.state.discharge.run_state(stateful)(x)

    x = jax.device_put(np.array([1.0, 2.0], dtype=np.float32), P('x'))
    shmap_f = jax.shard_map(f, out_specs=P('x'))
    part = pxla.partition_jaxpr(jax.make_jaxpr(f)(x))
    shmap_part = pxla.partition_jaxpr(jax.make_jaxpr(shmap_f)(x))
    self.assertNotIn('run_state', str(part))
    self.assertNotIn('run_state', str(shmap_part))
    self.assertArraysEqual(jax.jit(f)(x), np.array([2.0, 3.0], np.float32))
    self.assertArraysEqual(jax.jit(shmap_f)(x), np.array([2.0, 3.0], np.float32))

  @jtu.with_explicit_mesh((2,), ('x',))
  def test_partition_jaxpr_drops_all_manual_reshard(self, mesh):
    def per_shard(x):
      return jax.reshard(x, P())

    fn = jax.shard_map(per_shard, out_specs=P('x'))
    x = jax.device_put(np.array([False, True, False, True]), P('x'))
    jaxpr = jax.make_jaxpr(fn)(x)
    self.assertIn('reshard', str(jaxpr))
    self.assertNotIn('reshard', str(pxla.partition_jaxpr(jaxpr)))
    self.assertArraysEqual(jax.jit(fn)(x), x)

  @jtu.with_explicit_mesh((2,), 'x')
  def test_partition_jaxpr_decomposes_all_manual_random(self, mesh):
    def per_shard(a):
      k = jax.random.fold_in(jax.random.key(0), lax.axis_index('x'))
      k1, k2, k3 = jax.random.split(k, 3)
      bits = jax.random.bits(k1, (2,), dtype=jnp.uint32)
      g = jax.random.gamma(k2, a)
      p = jax.random.poisson(k3, a)
      return bits, g, p

    fn = jax.shard_map(per_shard, out_specs=(P('x'), P('x'), P('x')))
    x = jax.device_put(np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32), P('x'))
    part_str = str(pxla.partition_jaxpr(jax.make_jaxpr(fn)(x)))
    self.assertNotIn('random_seed', part_str)
    self.assertNotIn('random_fold_in', part_str)
    self.assertNotIn('random_split', part_str)
    self.assertNotIn('random_bits', part_str)
    self.assertNotIn('random_gamma', part_str)
    self.assertNotIn('random_poisson', part_str)
    with mesh.jax_partitioning(False):
      exp_bits, exp_g, exp_p = jax.jit(fn)(x)
    out_bits, out_g, out_p = jax.jit(fn)(x)
    self.assertArraysEqual(out_bits, exp_bits)
    self.assertArraysEqual(out_g, exp_g)
    self.assertArraysEqual(out_p, exp_p)

  @jtu.with_explicit_mesh((2,), 'x')
  def test_partition_jaxpr_reverse_scan_keeps_mesh(self, mesh):
    def rev_scan(a):
      def step(c, v):
        return c + v, None
      return lax.scan(step, np.float32(0.0), a, reverse=True)[0]

    z = jax.device_put(np.array([1.0, 2.0, 3.0], dtype=np.float32), P())
    rs = jax.jit(rev_scan)
    self.assertEqual(rs.lower(z).as_text().count('sdy.manual_computation'), 7)
    self.assertArraysEqual(rs(z), np.float32(6.0))

  @jtu.with_explicit_mesh((2,), 'x')
  def test_partition_jaxpr_vmap_where_keeps_mesh(self, mesh):
    def masked(a):
      return jnp.where(a > 0.0, a, 1.0)

    vmapped = jax.jit(jax.vmap(masked))
    y = jax.device_put(np.array([1.0, -2.0, 3.0, -4.0], dtype=np.float32), P())
    self.assertEqual(
        vmapped.lower(y).as_text().count('sdy.manual_computation'), 4)
    self.assertArraysEqual(
        vmapped(y), np.array([1.0, 1.0, 3.0, 1.0], dtype=np.float32))


if __name__ == '__main__':
  absltest.main(testLoader=jtu.JaxTestLoader())
