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

from __future__ import annotations

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import lax
from jax._src import reduction_order as ro
import jax._src.test_util as jtu
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P
import numpy as np

jax.config.parse_flags_with_absl()
jtu.request_cpu_devices(8)


def _eqns_by_name(closed_jaxpr, name: str):
  jaxpr = closed_jaxpr.jaxpr if hasattr(closed_jaxpr, "jaxpr") else closed_jaxpr
  return [e for e in jtu.iter_eqns(jaxpr) if e.primitive.name == name]


_MAT_DNUMS = (((1,), (0,)), ((), ()))

_OP_CASES = (
    ("jnp_sum", "reduce_sum", lambda a, _, kw: jnp.sum(a, axis=1, **kw)),
    ("jnp_max", "reduce_max", lambda a, _, kw: jnp.max(a, axis=1, **kw)),
    ("jnp_dot", "dot_general", lambda a, b, kw: jnp.dot(a, b, **kw)),
    ("jnp_matmul", "dot_general", lambda a, b, kw: jnp.matmul(a, b, **kw)),
    ("jnp_einsum_sum", "reduce_sum",
     lambda a, _, kw: jnp.einsum("ij->i", a, **kw)),
    ("jnp_einsum_dot", "dot_general",
     lambda a, b, kw: jnp.einsum("ij,jk->ik", a, b, **kw)),
    ("lax_reduce_sum", "reduce_sum",
     lambda a, _, kw: lax.reduce_sum(a, (1,), **kw)),
    ("lax_reduce_max", "reduce_max",
     lambda a, _, kw: lax.reduce_max(a, (1,), **kw)),
    ("lax_dot", "dot_general", lambda a, b, kw: lax.dot(a, b, **kw)),
    ("lax_dot_general", "dot_general",
     lambda a, b, kw: lax.dot_general(a, b, _MAT_DNUMS, **kw)),
)


class ReductionOrderTest(jtu.JaxTestCase):

  @parameterized.parameters(
      (None, None),
      ("unordered", ro.ReductionOrder.unordered),
      ("linear", ro.ReductionOrder.linear),
      ("unreduced", ro.ReductionOrder.unreduced),
      (ro.Intrinsic("tpu_v7_mxu_256"), ro.Intrinsic("tpu_v7_mxu_256")),
      (ro.Tile(4), ro.Tile(4, ro.ReductionOrder.linear,
                           ro.ReductionOrder.linear, ro.Split.block,
                           ro.PadVal.zero)),
      (ro.Tile(128, split="strided", pad="absent"),
       ro.Tile(128, ro.ReductionOrder.linear, ro.ReductionOrder.linear,
               ro.Split.strided, ro.PadVal.absent)),
      (ro.Pad(8, "unordered", pad="absent"),
       ro.Pad(8, ro.ReductionOrder.unordered, ro.PadVal.absent)),
      (ro.Cast("bfloat16", "linear"),
       ro.Cast(np.dtype(jnp.bfloat16), ro.ReductionOrder.linear)),
      (ro.Ring(), ro.Ring(ro.RingDir.bidir, split_axis=None)),
      (ro.Cut(ro.Coord(0, 2, 4), 3, "linear", "unordered"),
       ro.Cut(ro.Coord(0, 2, 4), 3, ro.ReductionOrder.linear,
              ro.ReductionOrder.unordered)),
      (ro.Rot(1, ro.Coord(0, 4, 4), "desc", 0, "linear"),
       ro.Rot(1, ro.Coord(0, 4, 4), ro.RingDir.desc, 0,
              ro.ReductionOrder.linear)),
      (ro.Rot(1, ro.Coord(0, 4, 4), (0, 2, 3, 1), 1, "linear"),
       ro.Rot(1, ro.Coord(0, 4, 4), (0, 2, 3, 1), 1, ro.ReductionOrder.linear)),
      (ro.Swap(1, 2, 3, "unordered"),
       ro.Swap(1, 2, 3, ro.ReductionOrder.unordered)),
  )
  def test_normalize_order_valid(self, order, expected):
    self.assertEqual(ro.normalize_order(order), expected)
    self.assertEqual(hash(ro.normalize_order(order)), hash(expected))

  def test_enums_and_leaf_classification(self):
    self.assertEqual(repr(ro.ReductionOrder.linear), "linear")
    self.assertEqual(repr(ro.RingDir.bidir), "bidir")
    self.assertTrue(ro.is_leaf_order(None))
    self.assertTrue(ro.is_leaf_order(ro.ReductionOrder.unordered))
    self.assertTrue(ro.is_leaf_order(ro.ReductionOrder.linear))
    self.assertTrue(ro.is_leaf_order(ro.Intrinsic("hw")))
    self.assertFalse(ro.is_leaf_order(ro.ReductionOrder.unreduced))
    self.assertFalse(ro.is_leaf_order(ro.Tile(4)))
    self.assertFalse(ro.is_leaf_order(ro.Cut(ro.Coord(0, 1, 2), 1)))
    self.assertFalse(ro.is_leaf_order(ro.Rot(1, ro.Coord(0, 1, 2))))
    self.assertFalse(ro.is_leaf_order(ro.Swap(1, 2, 2)))

  @parameterized.parameters(
      ("",), ("tree",), (123,), (["linear"],),
      (lambda: ro.Intrinsic(""),), (lambda: ro.Intrinsic(42),),
      (lambda: ro.Tile(4, split="diagonal"),),
      (lambda: ro.Tile(4, pad="bogus"),),
      (lambda: ro.Pad(4, pad=None),),
      (lambda: ro.Ring("clockwise"),),
  )
  def test_normalize_order_invalid(self, bad_order):
    with self.assertRaises(ValueError):
      ro.normalize_order(bad_order() if callable(bad_order) else bad_order)

  @parameterized.parameters(*_OP_CASES)
  def test_jaxpr_default_omits_reduction_order(self, _, prim, op_fn):
    a, b = jnp.ones((3, 4), jnp.float32), jnp.ones((4, 5), jnp.float32)
    for kw in ({}, {"reduction_order": None}):
      eqns = _eqns_by_name(jax.make_jaxpr(lambda x, y: op_fn(x, y, kw))(a, b),
                           prim)
      self.assertLen(eqns, 1)
      self.assertNotIn("reduction_order", eqns[0].params)

  @parameterized.product(
      op_case=_OP_CASES,
      reduction_order=(
          "unordered",
          "linear",
          ro.Intrinsic("tpu_v7_mxu_256"),
          ro.Tile(2, "linear", "linear"),
          ro.Cut(ro.Coord(0, 1, 3), 1, "linear", ro.Swap(1, 2, 2, "linear")),
          ro.Rot(1, ro.Coord(0, 1, 3), "desc", 1, "linear"),
      ),
  )
  def test_jaxpr_explicit_reduction_order_param(self, op_case, reduction_order):
    _, prim, op_fn = op_case
    a, b = jnp.ones((3, 4), jnp.float32), jnp.ones((4, 5), jnp.float32)
    fn = lambda x, y: op_fn(x, y, {"reduction_order": reduction_order})
    eqns = _eqns_by_name(jax.make_jaxpr(fn)(a, b), prim)
    self.assertLen(eqns, 1)
    self.assertEqual(
        eqns[0].params["reduction_order"], ro.normalize_order(reduction_order))

  @parameterized.parameters(*_OP_CASES)
  def test_unordered_lowering_matches_default(self, _, __, op_fn):
    rng = jtu.rand_default(self.rng())
    a, b = rng((3, 4), np.float32), rng((4, 5), np.float32)
    want = jax.jit(lambda x, y: op_fn(x, y, {}))(a, b)
    got = jax.jit(
        lambda x, y: op_fn(x, y, {"reduction_order": "unordered"}))(a, b)
    self.assertArraysEqual(got, want, check_dtypes=True)

  @parameterized.product(
      op_case=_OP_CASES,
      reduction_order=("linear", ro.Tile(2, "linear", "linear")),
  )
  def test_pinned_orders_raise_not_implemented_on_xla(
      self, op_case, reduction_order):
    _, _, op_fn = op_case
    a, b = jnp.ones((3, 4), jnp.float32), jnp.ones((4, 5), jnp.float32)
    fn = lambda x, y: op_fn(x, y, {"reduction_order": reduction_order})
    with self.assertRaises(NotImplementedError):
      jax.jit(fn)(a, b)

  def test_vmap_and_ad_staging(self):
    order = ro.Cut(
        ro.Coord(0, 2, 4), 1,
        ro.Rot(1, ro.Coord(1, 3, 2), "desc", 0, ro.Swap(1, 2, 2, "linear")),
        ro.Tile(2, ro.Ring("asc", split_axis=1), "linear"),
    )
    expected_shifted = ro.Cut(
        ro.Coord(1, 2, 4), 1,
        ro.Rot(1, ro.Coord(2, 3, 2), "desc", 0, ro.Swap(1, 2, 2, "linear")),
        ro.Tile(2, ro.Ring("asc", split_axis=2), "linear"),
    )
    self.assertEqual(
        ro.shift_order_for_vmap(order, out_bdim=0, old_out_ndim=2),
        expected_shifted,
    )
    x = jnp.ones((3, 4, 8, 6), jnp.float32)
    vm_sum = jax.make_jaxpr(
        jax.vmap(lambda z: jnp.sum(z, axis=0, reduction_order=order)))(x)
    self.assertEqual(
        [e.params["reduction_order"] for e in _eqns_by_name(vm_sum, "reduce_sum")],
        [expected_shifted],
    )
    vm_max = jax.make_jaxpr(
        jax.vmap(lambda z: jnp.max(z, axis=0, reduction_order=order)))(x)
    self.assertEqual(
        [e.params["reduction_order"] for e in _eqns_by_name(vm_max, "reduce_max")],
        [expected_shifted],
    )
    jvp_jp = jax.make_jaxpr(
        lambda z, t: jax.jvp(
            lambda u: jnp.sum(u, axis=0, reduction_order="linear"), (z,), (t,)
        ))(x[0], x[0])
    self.assertEqual(
        [e.params.get("reduction_order")
         for e in _eqns_by_name(jvp_jp, "reduce_sum")],
        [ro.ReductionOrder.linear, ro.ReductionOrder.linear],
    )
    grad_jp = jax.make_jaxpr(
        jax.grad(lambda z: jnp.sum(
            jnp.dot(z, z.T, reduction_order=ro.Tile(2, "linear", "linear")))))(
                jnp.ones((4, 4), jnp.float32))
    dot_orders = [e.params.get("reduction_order")
                  for e in _eqns_by_name(grad_jp, "dot_general")]
    self.assertEqual(dot_orders[0], ro.Tile(2, "linear", "linear"))
    self.assertTrue(all(o is None for o in dot_orders[1:]))

  def test_ragged_dot_staging_and_not_implemented(self):
    lhs = jnp.ones((4, 6), jnp.float32)
    rhs = jnp.ones((2, 6, 3), jnp.float32)
    gs = jnp.array([1, 3], jnp.int32)
    order = ro.Tile(2, "linear", ro.Rot(1, ro.Coord(1, 1, 3)))
    fn = lambda l, r, s: lax.ragged_dot(
        l, r, s, preferred_element_type=jnp.float32, reduction_order=order)
    jp = jax.make_jaxpr(fn)(lhs, rhs, gs)
    self.assertEqual(
        [e.params["reduction_order"]
         for e in _eqns_by_name(jp, "ragged_dot_general")],
        [order],
    )
    with self.assertRaises(NotImplementedError):
      jax.jit(fn)(lhs, rhs, gs)

  @jtu.with_explicit_mesh((2, 4), ("dp", "tp"))
  def test_sharded_staging_vmap_and_not_implemented(self, mesh):
    del mesh
    x = jax.device_put(np.ones((8, 16), np.float32), P("tp", None))
    a = jax.device_put(np.ones((4, 16), np.float32), P("dp", "tp"))
    b = jax.device_put(np.ones((16, 8), np.float32), P("tp", None))

    order = ro.Tile(2, "linear", ro.Rot(1, ro.Coord(0, 4, 4), "desc"))
    sum_fn = lambda z: jnp.sum(
        z, axis=0, out_sharding=P("tp"), reduction_order=order)
    sum_jp = jax.make_jaxpr(sum_fn)(x)
    self.assertEqual(
        [e.params["reduction_order"]
         for e in _eqns_by_name(sum_jp, "reduce_sum")],
        [order],
    )
    with self.assertRaises(NotImplementedError):
      jax.jit(sum_fn)(x)

    dot_order = ro.Tile(4, ro.Intrinsic("tpu_v7_mxu_256"), "unreduced")
    ring_order = ro.Cut(
        ro.Coord(1, 1, 2), 1,
        ro.Rot(1, ro.Coord(1, 2, 4), "asc"),
        ro.Rot(1, ro.Coord(1, 2, 4), "desc"),
    )
    def rs_fn(lhs, rhs):
      u = jnp.dot(lhs, rhs, out_sharding=P("dp", None, unreduced={"tp"}),
                  reduction_order=dot_order)
      return jax.sharding.reshard(u, P("dp", "tp"), reduction_order=ring_order)
    rs_jp = jax.make_jaxpr(rs_fn)(a, b)
    self.assertEqual(
        [e.params["reduction_order"]
         for e in _eqns_by_name(rs_jp, "dot_general")],
        [dot_order],
    )
    self.assertEqual(
        [e.params["reduction_order"] for e in _eqns_by_name(rs_jp, "reshard")],
        [ring_order],
    )
    with self.assertRaises(NotImplementedError):
      jax.jit(rs_fn)(a, b)
    with self.assertRaises(NotImplementedError):
      jax.jit(lambda l, r: jnp.dot(
          l, r, out_sharding=P("dp", None, unreduced={"tp"}),
          reduction_order="linear"))(a, b)

    # Unordered reshard still lowers and runs normally on XLA.
    def unord_fn(z):
      u = jnp.sum(z, axis=0, out_sharding=P(None, unreduced={"tp"}))
      return jax.sharding.reshard(u, P(), reduction_order="unordered")
    self.assertArraysAllClose(
        jax.jit(unord_fn)(x), np.full((16,), 8.0, np.float32))
    default_rs_jp = jax.make_jaxpr(lambda z: jax.sharding.reshard(z, P()))(x)
    self.assertIsNone(default_rs_jp.jaxpr.eqns[0].params["reduction_order"])

    # vmap over reshard shifts Coord.axis.
    bx = jax.device_put(np.ones((2, 8, 16), np.float32), P("dp", "tp", None))
    def vm_rs(z):
      u = jnp.sum(z, axis=0, out_sharding=P(None, unreduced={"tp"}))
      return jax.sharding.reshard(
          u, P("tp"), reduction_order=ro.Rot(1, ro.Coord(0, 4, 4)))
    vm_jp = jax.make_jaxpr(jax.vmap(vm_rs))(bx)
    self.assertEqual(
        [e.params["reduction_order"] for e in _eqns_by_name(vm_jp, "reshard")],
        [ro.Rot(1, ro.Coord(1, 4, 4))],
    )


if __name__ == "__main__":
  absltest.main(testLoader=jtu.JaxTestLoader())
