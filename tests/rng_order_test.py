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
from jax._src import rng_order as ro
from jax._src.pallas.fuser import block_spec
from jax._src.pallas.mosaic import core as tpu_core
from jax._src.pallas.mosaic import lowering as mosaic_lowering
from jax._src.random import prng
import jax._src.test_util as jtu
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P
import numpy as np

jax.config.parse_flags_with_absl()
jtu.request_cpu_devices(4)


def _random_bits_eqns(closed_jaxpr):
  return [
      e for e in jtu.iter_eqns(closed_jaxpr.jaxpr)
      if e.primitive is prng.random_bits_p
  ]


class RngOrderTest(jtu.JaxTestCase):

  def test_normalize_and_tiled_validation_across_ranks(self):
    self.assertIsNone(ro.normalize_order(None))
    self.assertEqual(ro.normalize_order("unordered"), "unordered")
    t = ro.tiled([np.int64(8), 16], [0])
    self.assertIs(ro.normalize_order(t), t)
    self.assertEqual(t.block, (8, 16))
    self.assertEqual(t.fold_axes, (0,))
    self.assertIsNone(t.loops)
    t_loops = ro.Tiled([8, 16], [1, 0], [(1, 2), (0, 1)])
    self.assertEqual(t_loops.loops, ((1, 2), (0, 1)))
    self.assertEqual(
        hash(t_loops), hash(ro.Tiled((8, 16), (1, 0), ((1, 2), (0, 1))))
    )
    for bad in ("linear", "", 3, True, ()):
      with self.assertRaises(ValueError):
        ro.normalize_order(bad)

    # Valid schedules across ranks 0..4 (including zero-sized shapes, empty
    # loops, and unit-grid fold_axes).
    self.assertTrue(ro.Tiled(()).valid_for_shape(()))
    self.assertTrue(ro.Tiled((), (), ()).valid_for_shape(()))
    self.assertTrue(ro.Tiled((8,), (0,)).valid_for_shape((19,)))
    self.assertTrue(ro.Tiled((5, 17), (0, 1)).valid_for_shape((9, 20)))
    self.assertTrue(
        ro.Tiled((2, 4, 16), (2, 0), ((2, 1), (0, 2), (1, 1), (2, 2)))
        .valid_for_shape((4, 4, 30))
    )
    self.assertTrue(
        ro.Tiled((2, 3, 8, 16), (1, 3)).valid_for_shape((2, 5, 7, 32))
    )
    self.assertTrue(ro.Tiled((4, 8)).valid_for_shape((0, 8)))
    self.assertTrue(ro.Tiled((4, 8), (), ()).valid_for_shape((4, 8)))
    self.assertTrue(ro.Tiled((4, 8), (0, 1)).valid_for_shape((4, 8)))

    # Invalid Tiled schedules.
    self.assertFalse(ro.Tiled((4,)).valid_for_shape((4, 8)))  # rank mismatch
    self.assertFalse(ro.Tiled((0, 8)).valid_for_shape((0, 8)))  # zero block
    self.assertFalse(ro.Tiled((-4, 8)).valid_for_shape((4, 8)))  # neg block
    self.assertFalse(ro.Tiled((4, 8)).valid_for_shape((8, 8)))  # missing fold
    self.assertFalse(ro.Tiled((4, 8), (0, 0)).valid_for_shape((8, 8)))  # dup
    self.assertFalse(ro.Tiled((4, 8), (2,)).valid_for_shape((4, 8)))  # oob fold
    self.assertFalse(ro.Tiled((4, 8), (-1,)).valid_for_shape((4, 8)))  # neg
    self.assertFalse(ro.Tiled((), (), ((0, 1),)).valid_for_shape(()))
    self.assertFalse(ro.Tiled((4, 8), (), ((0, 0),)).valid_for_shape((4, 8)))
    self.assertFalse(
        ro.Tiled((4, 8), (), ((0, -1), (0, -1))).valid_for_shape((4, 8))
    )
    self.assertFalse(ro.Tiled((4, 8), (), ((2, 1),)).valid_for_shape((4, 8)))
    self.assertFalse(ro.Tiled((4, 8), (), ((-1, 1),)).valid_for_shape((4, 8)))

    for bad_args in (
        ((True, 8),),
        ((np.bool_(False), 8),),
        ((4.5, 8),),
        ((4, 8), (True,)),
        ((4, 8), (), ((0, True),)),
    ):
      with self.assertRaises(TypeError):
        ro.Tiled(*bad_args)  # type: ignore[arg-type]
    with self.assertRaises(ValueError):
      ro.Tiled((4, 8)).valid_for_shape((-1, 8))
    with self.assertRaises(TypeError):
      ro.Tiled((4, 8)).valid_for_shape((True, 8))  # type: ignore[arg-type]

  def test_make_jaxpr_preserves_order_and_default_omits_param(self):
    tf_key = jax.random.key(0, impl="threefry2x32")
    pl_key = pltpu.to_pallas_key(tf_key)
    j_default = jax.make_jaxpr(
        lambda k: jax.random.bits(k, (4, 8), jnp.uint32)
    )(tf_key)
    eqns_default = _random_bits_eqns(j_default)
    self.assertLen(eqns_default, 1)
    self.assertNotIn("order", eqns_default[0].params)

    tiled = ro.Tiled((4, 8), (0,), ((1, 2), (0, 1)))
    for key in (tf_key, pl_key):
      for order in ("unordered", tiled):
        j_ord = jax.make_jaxpr(
            lambda k, o=order: jax.random.bits(k, (8, 8), jnp.uint32, order=o)
        )(key)
        eqns = _random_bits_eqns(j_ord)
        self.assertLen(eqns, 1)
        self.assertEqual(eqns[0].params["order"], order)

  @parameterized.named_parameters(
      ("scalar", ()),
      ("rank1", (19,)),
      ("rank2", (7, 13)),
      ("zero_dim", (0, 8)),
  )
  def test_unordered_falls_through(self, shape):
    key = jax.random.key(17, impl="threefry2x32")
    want = jax.random.bits(key, shape, jnp.uint32)
    got_eager = jax.random.bits(key, shape, jnp.uint32, order="unordered")
    got_jit = jax.jit(
        lambda k: jax.random.bits(k, shape, jnp.uint32, order="unordered")
    )(key)
    (s0,) = jax.random.bits(
        key, shape, jnp.uint32, num_streams=1, order="unordered"
    )
    self.assertEqual(got_eager.dtype, jnp.uint32)
    self.assertArraysEqual(got_eager, want)
    self.assertArraysEqual(got_jit, want)
    self.assertArraysEqual(s0, want)

    keys = jax.random.split(key, 3)
    want_vmap = jax.vmap(lambda k: jax.random.bits(k, shape, jnp.uint32))(keys)
    got_vmap = jax.jit(
        jax.vmap(
            lambda k: jax.random.bits(k, shape, jnp.uint32, order="unordered")
        )
    )(keys)
    self.assertArraysEqual(got_vmap, want_vmap)

  def test_tiled_trace_only_transforms_and_not_implemented(self):
    key = jax.random.key(23, impl="threefry2x32")
    pl_key = pltpu.to_pallas_key(key)
    keys = jax.random.split(key, 3)
    order = ro.Tiled((4, 8), (0,))

    for shape, sched in (
        ((), ro.Tiled(())),
        ((0, 8), ro.Tiled((4, 8))),
        ((6, 7), order),
        ((3, 7, 16), ro.Tiled((2, 8, 16), (0,), ((2, 2), (0, 2), (1, 1)))),
    ):
      out_sds = jax.eval_shape(
          lambda k, s=shape, o=sched: jax.random.bits(
              k, s, jnp.uint32, order=o
          ),
          key,
      )
      self.assertEqual((out_sds.shape, out_sds.dtype), (shape, jnp.uint32))
      for k in (key, pl_key):
        with self.assertRaisesRegex(NotImplementedError, "trace-only"):
          jax.random.bits(k, shape, jnp.uint32, order=sched)
        with self.assertRaisesRegex(NotImplementedError, "trace-only"):
          jax.jit(
              lambda ki, s=shape, o=sched: jax.random.bits(
                  ki, s, jnp.uint32, order=o
              )
          )(k)

    # Nested jit traces without lowering and preserves order=.
    nested = jax.make_jaxpr(
        lambda k: jax.jit(
            lambda ki: jax.random.bits(ki, (6, 7), jnp.uint32, order=order)
        )(k)
    )(key)
    self.assertEqual(_random_bits_eqns(nested)[0].params["order"], order)

    # vmap (batched and unbatched key) traces cleanly and fails on execution.
    vmap_fn = jax.vmap(
        lambda k: jax.random.bits(k, (6, 7), jnp.uint32, order=order)
    )
    vmap_jaxpr = jax.make_jaxpr(vmap_fn)(keys)
    self.assertEqual(_random_bits_eqns(vmap_jaxpr)[0].params["order"], order)
    self.assertEqual(jax.eval_shape(vmap_fn, keys).shape, (3, 6, 7))
    with self.assertRaisesRegex(NotImplementedError, "trace-only"):
      vmap_fn(keys)

    xs = jnp.ones((3, 6, 7), dtype=jnp.float32)
    unbatched_jaxpr = jax.make_jaxpr(
        jax.vmap(
            lambda x, k: x
            + jax.random.bits(k, (6, 7), jnp.uint32, order=order).astype(
                jnp.float32
            ),
            in_axes=(0, None),
        )
    )(xs, key)
    self.assertEqual(
        _random_bits_eqns(unbatched_jaxpr)[0].params["order"], order
    )

    # Forward- and reverse-mode AD trace cleanly and preserve order= on primal.
    def loss(w, k):
      mask = (
          jax.random.bits(k, w.shape, jnp.uint32, order=order) & np.uint32(1)
      ).astype(w.dtype)
      return jnp.sum(w * mask)

    w = jnp.ones((6, 7), dtype=jnp.float32)
    jvp_jaxpr = jax.make_jaxpr(
        lambda x, dx, k: jax.jvp(lambda a: loss(a, k), (x,), (dx,))
    )(w, w, key)
    self.assertEqual(_random_bits_eqns(jvp_jaxpr)[0].params["order"], order)
    grad_jaxpr = jax.make_jaxpr(jax.grad(loss))(w, key)
    self.assertEqual(_random_bits_eqns(grad_jaxpr)[0].params["order"], order)
    self.assertEqual(jax.eval_shape(jax.grad(loss), w, key).shape, w.shape)

    # Under order="unordered", grad executes and matches order=None.
    got_grad = jax.jit(
        jax.grad(
            lambda x, k: jnp.sum(
                x
                * (
                    jax.random.bits(k, x.shape, jnp.uint32, order="unordered")
                    & np.uint32(1)
                ).astype(x.dtype)
            )
        )
    )(w, key)
    want_grad = (
        jax.random.bits(key, w.shape, jnp.uint32) & np.uint32(1)
    ).astype(jnp.float32)
    self.assertArraysEqual(got_grad, want_grad)

  @jtu.with_explicit_mesh((2, 2), ("x", "y"))
  def test_explicit_out_sharding_and_vmap(self, mesh):
    key = jax.random.key(31, impl="threefry2x32")
    keys = jax.device_put(jax.random.split(key, 2), P("x"))

    # order="unordered" executes with explicit out_sharding (and under vmap).
    want = jax.random.bits(key, (8, 16), jnp.uint32, out_sharding=P("x", "y"))
    got_eager = jax.random.bits(
        key, (8, 16), jnp.uint32, out_sharding=P("x", "y"), order="unordered"
    )
    got = jax.jit(
        lambda k: jax.random.bits(
            k, (8, 16), jnp.uint32, out_sharding=P("x", "y"), order="unordered"
        )
    )(key)
    self.assertEqual(got_eager.sharding, NamedSharding(mesh, P("x", "y")))
    self.assertEqual(got.sharding, NamedSharding(mesh, P("x", "y")))
    self.assertArraysEqual(got_eager, want)
    self.assertArraysEqual(got, want)

    want_vm = jax.vmap(
        lambda k: jax.random.bits(
            k, (8, 16), jnp.uint32, out_sharding=P(None, "y")
        )
    )(keys)
    got_vm = jax.jit(
        jax.vmap(
            lambda k: jax.random.bits(
                k,
                (8, 16),
                jnp.uint32,
                out_sharding=P(None, "y"),
                order="unordered",
            )
        )
    )(keys)
    self.assertEqual(got_vm.sharding, NamedSharding(mesh, P("x", None, "y")))
    self.assertArraysEqual(got_vm, want_vm)

    # order=Tiled(...) propagates explicit shardings at trace time and rejects
    # execution.
    order = ro.Tiled((4, 8), (0, 1))
    sh_fn = lambda k: jax.random.bits(
        k, (8, 16), jnp.uint32, out_sharding=P("x", "y"), order=order
    )
    sh_sds = jax.eval_shape(sh_fn, key)
    self.assertEqual(
        sh_sds.sharding, NamedSharding(mesh.abstract_mesh, P("x", "y"))
    )
    self.assertEqual(
        _random_bits_eqns(jax.make_jaxpr(sh_fn)(key))[0].params["order"], order
    )
    with self.assertRaisesRegex(NotImplementedError, "trace-only"):
      sh_fn(key)
    with self.assertRaisesRegex(NotImplementedError, "trace-only"):
      jax.jit(sh_fn)(key)

    vm_fn = jax.vmap(
        lambda k: jax.random.bits(
            k, (8, 16), jnp.uint32, out_sharding=P(None, "y"), order=order
        )
    )
    vm_sds = jax.eval_shape(vm_fn, keys)
    self.assertEqual(
        vm_sds.sharding, NamedSharding(mesh.abstract_mesh, P("x", None, "y"))
    )
    self.assertEqual(
        _random_bits_eqns(jax.make_jaxpr(vm_fn)(keys))[0].params["order"], order
    )

  def test_errors_invalid_order_num_streams_and_bit_width(self):
    key = jax.random.key(0, impl="threefry2x32")
    for bad in (
        "linear",
        ro.Tiled((4,)),  # rank mismatch
        ro.Tiled((0, 8)),  # non-positive block
        ro.Tiled((4, 8)),  # missing fold axis 0 for shape (8, 8)
        ro.Tiled((4, 8), (0, 0)),  # duplicate fold axis
        ro.Tiled((8, 8), (2,)),  # out-of-bounds fold axis
        ro.Tiled((8, 8), (), ((0, 0),)),  # non-positive trip
        ro.Tiled((8, 8), (), ((2, 1),)),  # out-of-bounds loop axis
    ):
      with self.assertRaisesRegex(ValueError, "Invalid rng order"):
        jax.random.bits(key, (8, 8), jnp.uint32, order=bad)  # type: ignore[arg-type]
      with self.assertRaisesRegex(ValueError, "Invalid rng order"):
        jax.make_jaxpr(
            lambda k, b=bad: jax.random.bits(k, (8, 8), jnp.uint32, order=b)  # type: ignore[arg-type]
        )(key)

    for order in ("unordered", ro.Tiled((4, 8))):
      with self.assertRaisesRegex(ValueError, "num_streams=1"):
        jax.make_jaxpr(
            lambda k, o=order: jax.random.bits(
                k, (4, 8), jnp.uint32, num_streams=2, order=o
            )
        )(key)
      for dt in (jnp.uint8, jnp.uint16):
        with self.assertRaisesRegex(NotImplementedError, "32-bit"):
          jax.make_jaxpr(
              lambda k, d=dt, o=order: jax.random.bits(k, (4, 8), d, order=o)
          )(key)
      with jax.enable_x64(True):
        with self.assertRaisesRegex(NotImplementedError, "32-bit"):
          jax.make_jaxpr(
              lambda k, o=order: jax.random.bits(
                  k, (4, 8), jnp.uint64, order=o
              )
          )(key)
        sds = jax.eval_shape(
            lambda k, o=order: jax.random.bits(k, (4, 8), jnp.uint32, order=o),
            key,
        )
        self.assertEqual(sds.dtype, jnp.uint32)
        if order == "unordered":
          out = jax.random.bits(key, (4, 8), jnp.uint32, order="unordered")
          self.assertEqual(out.dtype, jnp.uint32)

  def test_pallas_mosaic_and_fuser_reject_order(self):
    key = jax.random.key(0, impl="threefry2x32")
    mosaic_rule = mosaic_lowering.lowering_rules[tpu_core.CoreType.TC][
        prng.random_bits_p
    ]
    fuser_eval_rule = block_spec.eval_rules[prng.random_bits_p]
    out_bs = pl.BlockSpec((4, 8), lambda i: (i, 0))
    for order in ("unordered", ro.Tiled((4, 8), (0,))):
      with self.assertRaisesRegex(
          NotImplementedError, "not supported in Pallas"
      ):
        mosaic_rule(
            None,  # type: ignore[arg-type]
            key,
            bit_width=32,
            shape=(8, 8),
            num_streams=1,
            out_sharding=None,
            order=order,
        )
      with self.assertRaisesRegex(
          NotImplementedError, "not supported in Pallas fuser"
      ):
        block_spec.pull_block_spec(
            lambda k, o=order: jax.random.bits(k, (8, 8), jnp.uint32, order=o),
            out_bs,
            grid_len=1,
        )(key)
      with self.assertRaisesRegex(
          NotImplementedError, "not supported in Pallas fuser"
      ):
        fuser_eval_rule(
            None, key, 32, (8, 8), 1, None, order=order  # type: ignore[arg-type]
        )


if __name__ == "__main__":
  absltest.main(testLoader=jtu.JaxTestLoader())
