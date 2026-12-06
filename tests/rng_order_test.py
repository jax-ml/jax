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

import itertools
import math

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax._src import rng_order as ro
from jax._src.random import prng
import jax._src.test_util as jtu
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P
import numpy as np

jax.config.parse_flags_with_absl()
jtu.request_cpu_devices(4)

_MOCK_NAME = "_rng_order_test_mock"
_MOCK_1D_NAME = "_rng_order_test_1d"
_MOCK_TILE = (4, 8)
_U32_MASK = 0xFFFFFFFF


def _mock_fold_in(key: jax.Array, data: jax.Array) -> jax.Array:
  d = jnp.uint32(data)
  k0 = key[0] * jnp.uint32(1664525) + d + jnp.uint32(1013904223)
  k1 = (key[1] ^ d) * jnp.uint32(22695477) + k0
  return jnp.stack([k0, k1])


def _mock_seed(key: jax.Array) -> jax.Array:
  rows = jnp.arange(_MOCK_TILE[0], dtype=jnp.uint32)[:, None]
  cols = jnp.arange(_MOCK_TILE[1], dtype=jnp.uint32)[None, :]
  idx = rows * jnp.uint32(_MOCK_TILE[1]) + cols
  return (
      (key[0] + idx * jnp.uint32(2654435761))
      ^ (key[1] * jnp.uint32(2246822519) + idx)
  )


def _mock_step(state: jax.Array) -> tuple[jax.Array, jax.Array]:
  nxt = state * jnp.uint32(1664525) + jnp.uint32(1013904223)
  out = nxt ^ (nxt >> jnp.uint32(11))
  return nxt, out


def _mock_seed_key(seed: jax.Array) -> jax.Array:
  s = jnp.uint32(seed)
  return jnp.stack([s, s ^ jnp.uint32(0x9E3779B9)])


def _mock_split(key: jax.Array, shape: tuple[int, ...]) -> jax.Array:
  n = math.prod(shape)
  flat = jax.vmap(lambda i: _mock_fold_in(key, i))(
      jnp.arange(n, dtype=np.uint32)
  )
  return flat.reshape((*shape, 2))


def _mock_unscheduled_bits(key, bit_width, shape):
  del key, bit_width, shape
  raise NotImplementedError("mock impl requires order=")


_MOCK_IMPL = prng.PRNGImpl(
    key_shape=(2,),
    seed=_mock_seed_key,
    split=_mock_split,
    random_bits=_mock_unscheduled_bits,
    fold_in=_mock_fold_in,
    name=_MOCK_NAME,
    tag="_rotm",
)
prng.register_prng(_MOCK_IMPL)

_MOCK_SPEC = ro.StreamSpec(
    tile_shape=_MOCK_TILE,
    fold_in=_mock_fold_in,
    seed=_mock_seed,
    step=_mock_step,
)
ro.register_stream(_MOCK_NAME, _MOCK_SPEC)

prng.register_prng(
    prng.PRNGImpl(
        key_shape=(2,),
        seed=_mock_seed_key,
        split=_mock_split,
        random_bits=_mock_unscheduled_bits,
        fold_in=_mock_fold_in,
        name=_MOCK_1D_NAME,
        tag="_rot1",
    )
)
ro.register_stream(
    _MOCK_1D_NAME,
    ro.StreamSpec(
        tile_shape=(8,),
        fold_in=_mock_fold_in,
        seed=lambda k: (
            (k[0] + jnp.arange(8, dtype=np.uint32) * np.uint32(2654435761))
            ^ (k[1] * np.uint32(2246822519) + jnp.arange(8, dtype=np.uint32))
        ),
        step=_mock_step,
    ),
)


def _loop_step(loops: tuple[tuple[int, int], ...], v_idx: list[int]) -> int:
  v = list(v_idx)
  step, stride = 0, 1
  for ax, trip in reversed(loops):
    step += (v[ax] % trip) * stride
    v[ax] //= trip
    stride *= trip
  return step


def _ref_eval_mock(
    raw_key: tuple[int, int],
    shape: tuple[int, ...],
    order: ro.Tiled | str,
    tile_shape: tuple[int, ...] = _MOCK_TILE,
) -> np.ndarray:
  """Explicit Python loop reference for `_MOCK_SPEC`."""
  tiled = (
      ro.Tiled(tuple(max(d, 1) for d in shape))
      if order == "unordered" else order
  )
  assert isinstance(tiled, ro.Tiled)
  assert tiled.valid_for(shape, tile_shape)
  if 0 in shape:
    return np.zeros(shape, dtype=np.uint32)

  loops = tiled.resolve_loops(tile_shape)
  total_draws = math.prod(t for _, t in loops)
  r, k = len(shape), len(tile_shape)
  spans = tuple(ro.tile_span(r, i, tile_shape) for i in range(r))

  def fold_py(k0: int, k1: int, d: int) -> tuple[int, int]:
    d &= _U32_MASK
    nk0 = (k0 * 1664525 + d + 1013904223) & _U32_MASK
    nk1 = (((k1 ^ d) * 22695477) + nk0) & _U32_MASK
    return nk0, nk1

  cache: dict[tuple[int, ...], list[np.ndarray]] = {}

  def get_draws(folded_pids: tuple[int, ...]) -> list[np.ndarray]:
    if folded_pids not in cache:
      k0, k1 = int(raw_key[0]) & _U32_MASK, int(raw_key[1]) & _U32_MASK
      for p in folded_pids:
        k0, k1 = fold_py(k0, k1, p)
      idx = np.arange(math.prod(tile_shape), dtype=np.uint64).reshape(
          tile_shape
      )
      st = (
          ((k0 + idx * 2654435761) & _U32_MASK)
          ^ ((k1 * 2246822519 + idx) & _U32_MASK)
      ).astype(np.uint32)
      seq: list[np.ndarray] = []
      for _ in range(total_draws):
        st = (
            (st.astype(np.uint64) * 1664525 + 1013904223) & _U32_MASK
        ).astype(np.uint32)
        seq.append(st ^ (st >> np.uint32(11)))
      cache[folded_pids] = seq
    return cache[folded_pids]

  out = np.empty(shape, dtype=np.uint32)
  for idx in itertools.product(*(range(d) for d in shape)):
    pids = tuple(idx[a] // tiled.block[a] for a in tiled.fold_axes)
    offs = tuple(idx[i] % tiled.block[i] for i in range(r))
    v_idx = [offs[i] // spans[i] for i in range(r)]
    step = _loop_step(loops, v_idx)
    padded_offs = (0,) * max(0, k - r) + offs
    tile_idx = tuple(
        padded_offs[len(padded_offs) - k + j] % tile_shape[j]
        for j in range(k)
    )
    out[idx] = get_draws(pids)[step][tile_idx]
  return out


def _random_bits_eqns(closed_jaxpr):
  return [
      e for e in jtu.iter_eqns(closed_jaxpr.jaxpr)
      if e.primitive is prng.random_bits_p
  ]


class RngOrderTest(jtu.JaxTestCase):

  def test_normalize_and_tiled_validation_across_ranks(self):
    self.assertIsNone(ro.normalize_order(None))
    self.assertEqual(ro.normalize_order("unordered"), "unordered")
    t = ro.tiled([8, 16], [0])
    self.assertIs(ro.normalize_order(t), t)
    self.assertEqual(t.block, (8, 16))
    self.assertEqual(t.fold_axes, (0,))
    self.assertIsNone(t.loops)
    self.assertEqual(t.resolve_loops((4, 8)), ((0, 2), (1, 2)))
    self.assertEqual(t.resolve_loops((8, 128)), ((0, 1), (1, 1)))
    for bad in ("linear", 3, True):
      with self.assertRaises(ValueError):
        ro.normalize_order(bad)

    # tile_span and resolve_loops across ranks 0..4 (leading unit axes).
    ts = (4, 8)
    self.assertEqual(ro.Tiled(()).resolve_loops(ts), ())
    self.assertTrue(ro.Tiled(()).valid_for((), ts))
    self.assertEqual(ro.Tiled((19,)).resolve_loops(ts), ((0, 3),))
    self.assertTrue(ro.Tiled((8,), (0,)).valid_for((19,), ts))
    self.assertEqual(ro.Tiled((5, 17)).resolve_loops(ts), ((0, 2), (1, 3)))
    self.assertTrue(ro.Tiled((5, 17), (0, 1)).valid_for((9, 20), ts))
    self.assertEqual(
        ro.Tiled((3, 5, 17)).resolve_loops(ts), ((0, 3), (1, 2), (2, 3))
    )
    self.assertTrue(
        ro.Tiled((2, 4, 16), (2, 0), ((2, 1), (0, 2), (1, 1), (2, 2)))
        .valid_for((4, 4, 30), ts)
    )
    self.assertEqual(
        ro.Tiled((2, 3, 8, 16)).resolve_loops(ts),
        ((0, 2), (1, 3), (2, 2), (3, 2)),
    )
    self.assertTrue(
        ro.Tiled((2, 3, 8, 16), (1, 3)).valid_for((2, 5, 7, 32), ts)
    )
    # Verify (8, 128) spans across ranks 0..4 as well.
    ts_wide = (8, 128)
    self.assertEqual(ro.Tiled(()).resolve_loops(ts_wide), ())
    self.assertEqual(ro.Tiled((260,)).resolve_loops(ts_wide), ((0, 3),))
    self.assertEqual(
        ro.Tiled((16, 256)).resolve_loops(ts_wide), ((0, 2), (1, 2))
    )
    self.assertEqual(
        ro.Tiled((3, 16, 256)).resolve_loops(ts_wide), ((0, 3), (1, 2), (2, 2))
    )
    self.assertEqual(
        ro.Tiled((4, 3, 16, 1024)).resolve_loops(ts_wide),
        ((0, 4), (1, 3), (2, 2), (3, 8)),
    )
    # Zero-sized output shape validates cleanly when block is positive.
    self.assertTrue(ro.Tiled((4, 8)).valid_for((0, 8), ts))
    # Empty loops valid when every axis has a single tile.
    self.assertTrue(ro.Tiled((4, 8), (), ()).valid_for((4, 8), ts))
    # Unit-grid axis in fold_axes is allowed.
    self.assertTrue(ro.Tiled((4, 8), (0, 1)).valid_for((4, 8), ts))

    # Invalid Tiled schedules.
    self.assertFalse(ro.Tiled((4,)).valid_for((4, 8), ts))  # rank mismatch
    self.assertFalse(ro.Tiled((0, 8)).valid_for((0, 8), ts))  # non-pos block
    self.assertFalse(ro.Tiled((4, 8)).valid_for((8, 8), ts))  # missing fold ax
    self.assertFalse(ro.Tiled((4, 8), (0, 0)).valid_for((8, 8), ts))  # dup fold
    self.assertFalse(ro.Tiled((4, 8), (2,)).valid_for((4, 8), ts))  # oob fold
    self.assertFalse(ro.Tiled((4, 8), (-1,)).valid_for((4, 8), ts))  # neg fold
    self.assertFalse(
        ro.Tiled((4, 16), (), ((0, 1), (1, 3))).valid_for((4, 16), ts)
    )  # wrong trip product
    self.assertFalse(
        ro.Tiled((4, 8), (), ((0, -1), (0, -1), (1, 1))).valid_for((4, 8), ts)
    )  # negative trips with positive product
    self.assertFalse(
        ro.Tiled((4, 8), (), ((2, 1),)).valid_for((4, 8), ts)
    )  # oob loop axis

    for bad_ts in ((), (0, 8), (-4, 8)):
      with self.assertRaises(ValueError):
        ro.StreamSpec(bad_ts, _mock_fold_in, _mock_seed, _mock_step)
    with self.assertRaises(TypeError):
      ro.Tiled((True, 8))  # type: ignore[arg-type]
    with self.assertRaises(ValueError):
      ro.register_stream("", _MOCK_SPEC)
    with self.assertRaises(TypeError):
      ro.register_stream("bad", "not_a_spec")  # type: ignore[arg-type]

  @parameterized.named_parameters(
      ("rank0_scalar", (), ro.Tiled(())),
      ("rank0_unordered", (), "unordered"),
      ("rank1_single_block_tail", (19,), ro.Tiled((19,))),
      ("rank1_multi_block", (19,), ro.Tiled((6,), (0,))),
      ("rank1_unit_fold", (5,), ro.Tiled((8,), (0,))),
      ("rank2_unordered", (7, 13), "unordered"),
      ("rank2_exact", (8, 16), ro.Tiled((4, 8), (0, 1))),
      ("rank2_fold_order_swap", (8, 16), ro.Tiled((4, 8), (1, 0))),
      (
          "rank2_tails_and_perm",
          (9, 21),
          ro.Tiled((6, 16), (0, 1), ((1, 2), (0, 2))),
      ),
      ("rank2_unit_grid_fold", (4, 8), ro.Tiled((4, 8), (0, 1))),
      ("rank2_zero_dim", (0, 12), ro.Tiled((4, 8), (1,))),
      (
          "rank3_subtiled_loops",
          (3, 7, 29),
          ro.Tiled((2, 8, 32), (0, 2), ((2, 2), (0, 2), (1, 2), (2, 2))),
      ),
      (
          "rank4_subtiled_and_tails",
          (2, 3, 6, 25),
          ro.Tiled(
              (2, 2, 8, 32),
              (1, 0),
              ((3, 2), (1, 2), (0, 2), (2, 2), (3, 2)),
          ),
      ),
  )
  def test_stream_matches_reference(self, shape, order):
    key = jax.random.key(17, impl=_MOCK_NAME)
    raw = tuple(int(v) for v in np.asarray(jax.random.key_data(key)))
    want = _ref_eval_mock(raw, shape, order)
    got_eager = jax.random.bits(key, shape, jnp.uint32, order=order)
    got_jit = jax.jit(
        lambda k: jax.random.bits(k, shape, jnp.uint32, order=order)
    )(key)
    self.assertEqual(got_eager.dtype, jnp.uint32)
    self.assertArraysEqual(got_eager, want)
    self.assertArraysEqual(got_jit, want)

  def test_fold_axes_and_loops_affect_output(self):
    key = jax.random.key(5, impl=_MOCK_NAME)
    # Unit-grid fold_in(0) differs from empty fold_axes=().
    b_nofold = jax.random.bits(key, (4, 8), jnp.uint32, order=ro.Tiled((4, 8)))
    b_fold0 = jax.random.bits(
        key, (4, 8), jnp.uint32, order=ro.Tiled((4, 8), (0,))
    )
    self.assertFalse(np.array_equal(b_nofold, b_fold0))
    # fold_axes=(0, 1) differs from fold_axes=(1, 0).
    b_01 = jax.random.bits(
        key, (8, 16), jnp.uint32, order=ro.Tiled((4, 8), (0, 1))
    )
    b_10 = jax.random.bits(
        key, (8, 16), jnp.uint32, order=ro.Tiled((4, 8), (1, 0))
    )
    self.assertFalse(np.array_equal(b_01, b_10))
    # Permuted loops differ from default major-to-minor loops.
    b_maj = jax.random.bits(
        key, (8, 16), jnp.uint32, order=ro.Tiled((8, 16))
    )
    b_min = jax.random.bits(
        key, (8, 16), jnp.uint32, order=ro.Tiled((8, 16), (), ((1, 2), (0, 2)))
    )
    self.assertFalse(np.array_equal(b_maj, b_min))

  def test_rank1_tile_shape(self):
    key = jax.random.key(9, impl=_MOCK_1D_NAME)
    raw = tuple(int(v) for v in np.asarray(jax.random.key_data(key)))
    order = ro.Tiled((2, 16), (0,), ((1, 2), (0, 2)))
    got = jax.jit(
        lambda k: jax.random.bits(k, (3, 13), jnp.uint32, order=order)
    )(key)
    self.assertArraysEqual(got, _ref_eval_mock(raw, (3, 13), order, (8,)))

  def test_make_jaxpr_preserves_order_and_default_omits_param(self):
    default_key = jax.random.key(0)
    j_default = jax.make_jaxpr(
        lambda k: jax.random.bits(k, (4, 8), jnp.uint32)
    )(default_key)
    eqns_default = _random_bits_eqns(j_default)
    self.assertLen(eqns_default, 1)
    self.assertNotIn("order", eqns_default[0].params)

    key = jax.random.key(0, impl=_MOCK_NAME)
    for order in ("unordered", ro.Tiled((4, 8), (0,))):
      j_ord = jax.make_jaxpr(
          lambda k, o=order: jax.random.bits(k, (8, 8), jnp.uint32, order=o)
      )(key)
      eqns = _random_bits_eqns(j_ord)
      self.assertLen(eqns, 1)
      self.assertEqual(eqns[0].params["order"], order)

  def test_vmap_and_grad(self):
    key = jax.random.key(23, impl=_MOCK_NAME)
    keys = jax.random.split(key, 3)
    order = ro.Tiled((4, 8), (0,))

    got_vmap = jax.jit(
        jax.vmap(lambda k: jax.random.bits(k, (6, 7), jnp.uint32, order=order))
    )(keys)
    want_vmap = jnp.stack([
        jax.random.bits(keys[i], (6, 7), jnp.uint32, order=order)
        for i in range(3)
    ])
    self.assertArraysEqual(got_vmap, want_vmap)

    # Unbatched key under vmap.
    xs = jnp.arange(3 * 6 * 7, dtype=jnp.float32).reshape(3, 6, 7)
    got_unbatched = jax.vmap(
        lambda x, k: x + (
            jax.random.bits(k, (6, 7), jnp.uint32, order=order)
            & np.uint32(0xFF)
        ).astype(jnp.float32),
        in_axes=(0, None),
    )(xs, key)
    b_single = (
        jax.random.bits(key, (6, 7), jnp.uint32, order=order) & np.uint32(0xFF)
    ).astype(jnp.float32)
    self.assertArraysAllClose(got_unbatched, xs + b_single[None])

    # Reverse-mode AD differentiates cleanly and preserves order= on primal.
    def loss(w, k):
      mask = (
          jax.random.bits(k, w.shape, jnp.uint32, order=order) & np.uint32(1)
      ).astype(w.dtype)
      return jnp.sum(w * mask)

    w = jnp.ones((6, 7), dtype=jnp.float32)
    grad_jaxpr = jax.make_jaxpr(jax.grad(loss))(w, key)
    self.assertEqual(_random_bits_eqns(grad_jaxpr)[0].params["order"], order)
    got_grad = jax.jit(jax.grad(loss))(w, key)
    want_grad = (
        jax.random.bits(key, w.shape, jnp.uint32, order=order) & np.uint32(1)
    ).astype(jnp.float32)
    self.assertArraysEqual(got_grad, want_grad)

  @jtu.with_explicit_mesh((2, 2), ("x", "y"))
  def test_explicit_out_sharding_and_vmap(self, mesh):
    key = jax.random.key(31, impl=_MOCK_NAME)
    order = ro.Tiled((4, 8), (0, 1))
    want = jax.random.bits(key, (8, 16), jnp.uint32, order=order)
    got = jax.jit(
        lambda k: jax.random.bits(
            k, (8, 16), jnp.uint32, out_sharding=P("x", "y"), order=order
        )
    )(key)
    self.assertEqual(got.sharding, NamedSharding(mesh, P("x", "y")))
    self.assertArraysEqual(got, want)

    keys = jax.device_put(jax.random.split(key, 2), P("x"))
    want_vm = jax.vmap(
        lambda k: jax.random.bits(k, (8, 16), jnp.uint32, order=order)
    )(keys)
    got_vm = jax.jit(
        jax.vmap(
            lambda k: jax.random.bits(
                k, (8, 16), jnp.uint32, out_sharding=P(None, "y"), order=order
            )
        )
    )(keys)
    self.assertEqual(got_vm.sharding, NamedSharding(mesh, P("x", None, "y")))
    self.assertArraysEqual(got_vm, want_vm)

  def test_errors_invalid_order_and_unregistered_impl(self):
    key = jax.random.key(0, impl=_MOCK_NAME)
    bad = ro.Tiled((4, 8))  # missing fold axis 0 for shape (8, 8)
    with self.assertRaisesRegex(ValueError, "Invalid rng order"):
      jax.random.bits(key, (8, 8), jnp.uint32, order=bad)
    with self.assertRaisesRegex(ValueError, "Invalid rng order"):
      jax.make_jaxpr(
          lambda k: jax.random.bits(k, (8, 8), jnp.uint32, order=bad)
      )(key)
    with self.assertRaisesRegex(ValueError, "num_streams=1"):
      jax.random.bits(
          key, (4, 8), jnp.uint32, num_streams=2, order="unordered"
      )
    for dt in (jnp.uint8, jnp.uint16):
      with self.assertRaisesRegex(NotImplementedError, "32-bit"):
        jax.random.bits(key, (4, 8), dt, order="unordered")
    with jax.enable_x64(True):
      with self.assertRaisesRegex(NotImplementedError, "32-bit"):
        jax.random.bits(key, (4, 8), jnp.uint64, order="unordered")
      out = jax.random.bits(
          key, (8, 8), jnp.uint32, order=ro.Tiled((4, 8), (0,))
      )
      self.assertEqual(out.dtype, jnp.uint32)

    # num_streams=1 returns a 1-tuple.
    (s0,) = jax.random.bits(
        key, (4, 8), jnp.uint32, num_streams=1, order="unordered"
    )
    self.assertArraysEqual(
        s0, jax.random.bits(key, (4, 8), jnp.uint32, order="unordered")
    )

    # Unregistered PRNG implementations trace cleanly but fail on execution.
    tf_key = jax.random.key(0, impl="threefry2x32")
    j_tf = jax.make_jaxpr(
        lambda k: jax.random.bits(k, (4, 8), jnp.uint32, order="unordered")
    )(tf_key)
    self.assertEqual(_random_bits_eqns(j_tf)[0].params["order"], "unordered")
    with self.assertRaisesRegex(
        NotImplementedError, "no registered rng_order stream"
    ):
      jax.random.bits(tf_key, (4, 8), jnp.uint32, order="unordered")
    with self.assertRaisesRegex(
        NotImplementedError, "no registered rng_order stream"
    ):
      jax.jit(
          lambda k: jax.random.bits(k, (4, 8), jnp.uint32, order="unordered")
      )(tf_key)

    from jax.experimental.pallas import tpu as pltpu  # pylint: disable=g-import-not-at-top
    if ro.get_stream("pallas_tpu") is None:
      pl_key = pltpu.to_pallas_key(tf_key)
      j_pl = jax.make_jaxpr(
          lambda k: jax.random.bits(k, (8, 128), jnp.uint32, order="unordered")
      )(pl_key)
      self.assertEqual(_random_bits_eqns(j_pl)[0].params["order"], "unordered")
      with self.assertRaisesRegex(
          NotImplementedError, "no registered rng_order stream"
      ):
        jax.random.bits(pl_key, (8, 128), jnp.uint32, order="unordered")


if __name__ == "__main__":
  absltest.main(testLoader=jtu.JaxTestLoader())
