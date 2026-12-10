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

from absl.testing import absltest
import jax
from jax._src import reduction_order as ro
from jax._src import test_util as jtu
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P
import numpy as np

jax.config.parse_flags_with_absl()
jtu.request_cpu_devices(8)


class ReductionOrderShardingTest(jtu.JaxTestCase):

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
        [e.params["reduction_order"] for e in jtu.iter_eqns(sum_jp.jaxpr)
         if e.primitive.name == "reduce_sum"],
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
        [e.params["reduction_order"] for e in jtu.iter_eqns(rs_jp.jaxpr)
         if e.primitive.name == "dot_general"],
        [dot_order],
    )
    self.assertEqual(
        [e.params["reduction_order"] for e in jtu.iter_eqns(rs_jp.jaxpr)
         if e.primitive.name == "reshard"],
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
        [e.params["reduction_order"] for e in jtu.iter_eqns(vm_jp.jaxpr)
         if e.primitive.name == "reshard"],
        [ro.Rot(1, ro.Coord(1, 4, 4))],
    )


if __name__ == "__main__":
  absltest.main(testLoader=jtu.JaxTestLoader())
