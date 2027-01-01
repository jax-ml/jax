# Copyright 2024 The JAX Authors.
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

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax._src import test_util as jtu
from jax._src import hypothesis_test_util as htu
import jax.experimental.pallas.ops.tpu.megablox as mblx
from jax.experimental.pallas.ops.tpu.megablox.gmm import (
    gmm as raw_gmm,
    make_group_metadata,
    tgmm,
)
import jax.numpy as jnp
import numpy as np

import hypothesis as hp
import hypothesis.strategies as hps

jax.config.parse_flags_with_absl()

P = jax.sharding.PartitionSpec

partial = functools.partial

htu.setup_hypothesis(max_examples=10)

@hps.composite
def group_strategy(
    draw: hps.DrawFn,
    max_groups: int = 32,
    max_stride: int = 32,
    min_groups: int = 1,
) -> tuple[int, int]:
  assert max_stride <= max_groups

  # Sample the number of groups owned by each shard.
  group_stride = draw(hps.integers(min_value=1, max_value=max_stride))

  # Sample the number of groups as a multiple of the stride to ensure that we
  # have an equal number of groups per shard. Round down s.t. num_groups <=
  # max_groups.
  num_groups = group_stride * draw(
      hps.integers(min_value=min_groups, max_value=max_groups // group_stride)
  )
  return num_groups, group_stride

@hps.composite
def group_sizes_strategy(
    draw: hps.DrawFn, m: int, num_groups: int
) -> jnp.ndarray:
  # Randomly sample the ends of the groups in the m-dimension. Let the fuzzer
  # sample with replacement so that it's possible to get zero-sized groups. Get
  # 'num_groups - 1' run ends. The final group will end at 'm'.
  ends_no_final = np.sort(
      np.array(
          [
              draw(hps.integers(min_value=0, max_value=m))
              for _ in range(num_groups - 1)
          ],
          dtype=np.int32,
      ),
  )
  ends = np.concatenate([ends_no_final, np.array([m], dtype=np.int32)])

  # Calculate the run starts by shifting ends 1 to the right. The first run
  # starts at zero.
  starts = np.concatenate([np.zeros(1, dtype=np.int32), ends_no_final])
  return jnp.array(ends - starts, dtype=jnp.int32)

GROUPED_MATMUL_TESTS = (
    (128, 128, 128),  # Small
    (512, 2048, 256),  # Big
    (128, 8, 16),  # Test partial tiles.
)

def random_dense(
    rng: np.random.RandomState,
    shape: tuple[int, ...],
    dtype: jax.typing.DTypeLike,
    limit: int | None = None,
) -> jnp.ndarray:
  if limit is None:
    limit = 1 / np.prod(shape)
  x = jtu.rand_uniform(rng, low=-limit, high=limit)(shape, dtype)
  return jnp.asarray(x).astype(jnp.bfloat16).astype(dtype)

def dot(
    lhs: jnp.ndarray,
    rhs: jnp.ndarray,
    transpose_lhs: bool = False,
    transpose_rhs: bool = False,
    preferred_element_type: jax.typing.DTypeLike = jnp.float32,
) -> jnp.ndarray:
  lhs = jnp.transpose(lhs) if transpose_lhs else lhs
  rhs = jnp.transpose(rhs) if transpose_rhs else rhs
  return jax.lax.dot(lhs, rhs, preferred_element_type=preferred_element_type)

@jax.jit(
    static_argnames=("group_sizes", "preferred_element_type"),
)
def reference_gmm(
    lhs: jnp.ndarray,
    rhs: jnp.ndarray,
    group_sizes: tuple[int, ...],
    preferred_element_type: jax.typing.DTypeLike = jnp.float32,
) -> jnp.ndarray:

  start = 0
  out = []
  for i, size in enumerate(group_sizes):
    result = dot(
        lhs[start : start + size, :],
        rhs[i, :, :],
        preferred_element_type=preferred_element_type,
    )

    out.append(result)
    start += group_sizes[i]
  return jnp.concatenate(out, axis=0)

def tolerances(
    lhs_dtype: jax.typing.DTypeLike,
    rhs_dtype: jax.typing.DTypeLike,
    out_dtype: jax.typing.DTypeLike,
) -> tuple[float, float]:
  if (
      lhs_dtype == jnp.bfloat16
      or rhs_dtype == jnp.bfloat16
      or out_dtype == jnp.bfloat16
  ):
    if jtu.is_device_tpu(7):
      return 2e-2, 1e-2
    return 1e-3, 1e-2  # atol, rtol
  return 1e-3, 1e-5  # atol, rtol

# TODO(tgale): Fix errors with strict dtype promotion.
@jtu.with_config(jax_numpy_dtype_promotion="standard")
@jtu.thread_unsafe_test_class(condition=not htu.hypothesis_is_thread_safe())
class GroupedMatmulTest(jtu.JaxTestCase):

  def setUp(self):
    if not jtu.test_device_matches(["tpu"]):
      self.skipTest("Test requires TPU device.")

    super().setUp()

  def assert_allclose(
      self,
      out: jnp.ndarray,
      expected_out: jnp.ndarray,
      *,
      atol: float = 1e-5,
      rtol: float = 1e-5,
  ):
    self.assertEqual(out.dtype, expected_out.dtype)
    np.testing.assert_allclose(
        out.astype(jnp.float32),
        expected_out.astype(jnp.float32),
        atol=atol,
        rtol=rtol,
    )

  def gmm_test(
      self,
      m: int,
      k: int,
      n: int,
      data: hps.SearchStrategy[hps.DataObject],
      interpret: bool = False,
  ):
    num_groups, _ = data.draw(group_strategy(max_stride=1))
    lhs_dtype, rhs_dtype, out_dtype = (
        data.draw(hps.sampled_from([jnp.float32, jnp.bfloat16]))
        for _ in range(3)
    )
    transpose_rhs = data.draw(hps.booleans())

    lhs = random_dense(self.rng(), (m, k), lhs_dtype, limit=1)
    rhs = random_dense(self.rng(), (num_groups, k, n), rhs_dtype, limit=1)
    group_sizes = data.draw(group_sizes_strategy(m=m, num_groups=num_groups))

    out, vjpfun = jax.vjp(
        jax.jit(
            partial(
                mblx.gmm,
                preferred_element_type=out_dtype,
                transpose_rhs=transpose_rhs,
                interpret=interpret,
            )
        ),
        lhs,
        rhs.swapaxes(1, 2) if transpose_rhs else rhs,
        group_sizes,
    )

    def reference_fn(lhs, rhs, group_sizes, preferred_element_type):
      rhs = rhs.swapaxes(1, 2) if transpose_rhs else rhs
      return reference_gmm(
          lhs, rhs, group_sizes, preferred_element_type=preferred_element_type
      )

    expected_out, reference_vjpfun = jax.vjp(
        partial(reference_fn, preferred_element_type=out_dtype),
        lhs,
        rhs.swapaxes(1, 2) if transpose_rhs else rhs,
        tuple(int(x) for x in group_sizes),
    )
    self.assertEqual(out.dtype, out_dtype)
    self.assertEqual(expected_out.dtype, out_dtype)

    atol, rtol = tolerances(lhs_dtype, rhs_dtype, out_dtype)
    self.assert_allclose(out, expected_out, atol=atol, rtol=rtol)

    cotangent = random_dense(self.rng(), (m, n), out_dtype, limit=1)
    grad_lhs, grad_rhs, *_ = vjpfun(cotangent)
    expected_grad_lhs, expected_grad_rhs, *_ = reference_vjpfun(cotangent)
    self.assert_allclose(grad_lhs, expected_grad_lhs, atol=atol, rtol=rtol)
    self.assert_allclose(grad_rhs, expected_grad_rhs, atol=atol, rtol=rtol)

  @parameterized.parameters(*GROUPED_MATMUL_TESTS)
  @hp.given(hps.data())
  def test_gmm(
      self,
      m: int,
      k: int,
      n: int,
      data: hps.SearchStrategy[hps.DataObject],
  ):
    self.gmm_test(m, k, n, data)

  # NOTE: Run fewer tests with interpret mode. We just want to sanity check that
  # changes do not break running these kernels with interpret=True.
  @parameterized.parameters(*GROUPED_MATMUL_TESTS[0:1])
  @hp.given(hps.data())
  def test_gmm_interpret(
      self,
      m: int,
      k: int,
      n: int,
      data: hps.SearchStrategy[hps.DataObject],
  ):
    self.gmm_test(
        m,
        k,
        n,
        data=data,
        interpret=True,
    )

  @parameterized.parameters(*GROUPED_MATMUL_TESTS)
  @hp.given(hps.data())
  def test_gmm_sharded_groups(
      self,
      m: int,
      k: int,
      n: int,
      data: hps.SearchStrategy[hps.DataObject],
  ):
    num_groups, group_stride = data.draw(group_strategy())
    lhs_dtype, rhs_dtype, out_dtype = (
        data.draw(hps.sampled_from([jnp.float32, jnp.bfloat16]))
        for _ in range(3)
    )

    lhs = random_dense(self.rng(), (m, k), lhs_dtype, limit=1)
    rhs = random_dense(self.rng(), (num_groups, k, n), rhs_dtype, limit=1)
    group_sizes = data.draw(group_sizes_strategy(m=m, num_groups=num_groups))

    @jax.jit
    def run_sharded_gmm(lhs, rhs, group_sizes, cotangent):
      out, shard_vjpfun = jax.vjp(
          partial(mblx.gmm, preferred_element_type=out_dtype),
          lhs,
          rhs[0:group_stride],
          group_sizes,
      )
      vjpfuns = [shard_vjpfun]
      for group_offset in range(group_stride, num_groups, group_stride):
        out, shard_vjpfun = jax.vjp(
            lambda lhs, rhs, group_sizes, out, go=group_offset: mblx.gmm(
                lhs,
                rhs,
                group_sizes,
                out_dtype,
                group_offset=jnp.array(go, dtype=jnp.int32),
                existing_out=out,
            ),
            lhs,
            rhs[group_offset : group_offset + group_stride],
            group_sizes,
            out,
        )
        vjpfuns.append(shard_vjpfun)

      shard_grad_lhs, shard_grad_rhs, *_ = vjpfuns[0](cotangent)
      grad_lhs = shard_grad_lhs
      grad_rhs = [shard_grad_rhs]
      for i in range(len(vjpfuns) - 1):
        shard_grad_lhs, shard_grad_rhs, *_ = vjpfuns[i + 1](cotangent)
        grad_lhs += shard_grad_lhs
        grad_rhs.append(shard_grad_rhs)
      grad_rhs = jnp.concatenate(grad_rhs, axis=0)

      return out, grad_lhs, grad_rhs

    expected_out, reference_vjpfun = jax.vjp(
        partial(reference_gmm, preferred_element_type=out_dtype),
        lhs,
        rhs,
        tuple(int(x) for x in group_sizes),
    )

    cotangent = random_dense(self.rng(), (m, n), out_dtype, limit=1)
    out, grad_lhs, grad_rhs = run_sharded_gmm(lhs, rhs, group_sizes, cotangent)

    self.assertEqual(out.dtype, out_dtype)
    self.assertEqual(expected_out.dtype, out_dtype)
    atol, rtol = tolerances(lhs_dtype, rhs_dtype, out_dtype)
    self.assert_allclose(out, expected_out, atol=atol, rtol=rtol)

    expected_grad_lhs, expected_grad_rhs, *_ = reference_vjpfun(cotangent)
    self.assert_allclose(grad_lhs, expected_grad_lhs, atol=atol, rtol=rtol)
    self.assert_allclose(grad_rhs, expected_grad_rhs, atol=atol, rtol=rtol)


  @parameterized.parameters(
      (jnp.bfloat16, (128, 128, 128)),
      (jnp.float32, (128, 128, 128)),
      (jnp.bfloat16, (128, 128, 256)),
  )
  def test_tgmm_full_partial_and_nan_safety(self, dtype, tiling):
    m, k, n = 512, 256, 256
    # Group 0: [0, 256) full tiles; Group 1: [256, 300) partial;
    # Group 2: [300, 512) partial + full.
    group_sizes = jnp.array([256, 44, 212], dtype=jnp.int32)
    lhs = random_dense(self.rng(), (k, m), dtype, limit=1)
    rhs = random_dense(self.rng(), (m, n), dtype, limit=1)

    out = tgmm(lhs, rhs, group_sizes, dtype, tiling)
    expected = jnp.stack([
        dot(lhs[:, :256], rhs[:256, :], preferred_element_type=dtype),
        dot(lhs[:, 256:300], rhs[256:300, :], preferred_element_type=dtype),
        dot(lhs[:, 300:512], rhs[300:512, :], preferred_element_type=dtype),
    ])
    atol, rtol = tolerances(dtype, dtype, dtype)
    self.assert_allclose(out, expected, atol=atol, rtol=rtol)

    # Inject NaNs into Group 2 rows that share tile 2 ([256, 384)) with Group 1
    # and verify NaNs do not leak into Group 1's partial-tile accumulation.
    lhs_nan = lhs.at[:, 300:384].set(jnp.nan)
    rhs_nan = rhs.at[300:384, :].set(jnp.nan)
    out_nan = tgmm(lhs_nan, rhs_nan, group_sizes, dtype, tiling)
    self.assertFalse(bool(jnp.isnan(out_nan[0]).any()))
    self.assertFalse(bool(jnp.isnan(out_nan[1]).any()))
    self.assert_allclose(out_nan[1], expected[1], atol=atol, rtol=rtol)

  @parameterized.parameters(
      ([0, 0, 0, 0], False),
      ([0, 0, 0, 0], True),
      ([128, 0, 64, 64], False),
      ([0, 256, 0, 0], False),
  )
  def test_tgmm_existing_out_empty_groups(self, sizes, interpret):
    m, k, n = 256, 128, 128
    dtype = jnp.bfloat16
    group_sizes = jnp.array(sizes, dtype=jnp.int32)
    lhs = random_dense(self.rng(), (k, m), dtype, limit=1)
    rhs = random_dense(self.rng(), (m, n), dtype, limit=1)
    existing_out = random_dense(
        self.rng(), (len(sizes), k, n), dtype, limit=1
    )

    out = tgmm(
        lhs,
        rhs,
        group_sizes,
        dtype,
        (128, 128, 128),
        existing_out=existing_out,
        interpret=interpret,
    )
    expected = []
    start = 0
    for i, sz in enumerate(sizes):
      if sz == 0:
        expected.append(existing_out[i])
      else:
        acc = dot(
            lhs[:, start : start + sz],
            rhs[start : start + sz, :],
            preferred_element_type=jnp.float32,
        )
        expected.append(
            (acc + existing_out[i].astype(jnp.float32)).astype(dtype)
        )
      start += sz
    expected_out = jnp.stack(expected)
    atol, rtol = tolerances(dtype, dtype, dtype)
    self.assert_allclose(out, expected_out, atol=atol, rtol=rtol)

  @parameterized.parameters(
      (512, 128, 128, (128, 128, 128), False),
      (256, 300, 192, (128, 128, 128), False),
      (512, 256, 128, (128, 128, 128), True),
  )
  def test_gmm_full_tiles_krem_and_existing_out(
      self, m, k, n, tiling, use_existing_out
  ):
    dtype = jnp.bfloat16
    group_sizes = jnp.array([m // 2, m // 4, m - 3 * (m // 4)], dtype=jnp.int32)
    lhs = random_dense(self.rng(), (m, k), dtype, limit=1)
    rhs = random_dense(self.rng(), (3, k, n), dtype, limit=1)
    existing_out = (
        random_dense(self.rng(), (m, n), dtype, limit=1)
        if use_existing_out
        else None
    )

    out = raw_gmm(
        lhs,
        rhs,
        group_sizes,
        dtype,
        tiling,
        existing_out=existing_out,
    )
    expected = reference_gmm(
        lhs, rhs, tuple(int(x) for x in group_sizes), dtype
    )
    atol, rtol = tolerances(dtype, dtype, dtype)
    self.assert_allclose(out, expected, atol=atol, rtol=rtol)

  @parameterized.parameters(
      (256, 128, 256, (128, 128, 256)),
      (256, 256, 128, (128, 256, 128)),
      (384, 192, 320, (128, 128, 256)),
  )
  def test_ops_gmm_vjp_transpose_rhs_nonsquare(self, m, k, n, tiling):
    dtype = jnp.bfloat16
    num_groups = 4
    group_sizes = jnp.array([64, 128, 0, m - 192], dtype=jnp.int32)
    lhs = random_dense(self.rng(), (m, k), dtype, limit=1)
    rhs_t = random_dense(self.rng(), (num_groups, n, k), dtype, limit=1)
    cotangent = random_dense(self.rng(), (m, n), dtype, limit=1)

    out, vjpfun = jax.vjp(
        jax.jit(
            partial(
                mblx.gmm,
                preferred_element_type=dtype,
                tiling=tiling,
                transpose_rhs=True,
            )
        ),
        lhs,
        rhs_t,
        group_sizes,
    )
    grad_lhs, grad_rhs, *_ = vjpfun(cotangent)

    def ref_fn(a, b, gs):
      return reference_gmm(a, b.swapaxes(1, 2), gs, dtype)

    expected_out, ref_vjpfun = jax.vjp(
        ref_fn, lhs, rhs_t, tuple(int(x) for x in group_sizes)
    )
    expected_grad_lhs, expected_grad_rhs, *_ = ref_vjpfun(cotangent)

    atol, rtol = tolerances(dtype, dtype, dtype)
    self.assertEqual(grad_rhs.shape, rhs_t.shape)
    self.assert_allclose(out, expected_out, atol=atol, rtol=rtol)
    self.assert_allclose(grad_lhs, expected_grad_lhs, atol=atol, rtol=rtol)
    self.assert_allclose(grad_rhs, expected_grad_rhs, atol=atol, rtol=rtol)


@jtu.with_config(jax_numpy_dtype_promotion="standard")
class MakeGroupMetadataTest(jtu.JaxTestCase):
  """CPU-runnable tests for the group metadata plan (no TPU required)."""

  @parameterized.parameters(6000, 7000, 10000)
  def test_large_tiles_m_group_start_tile_is_visited(self, tiles_m):
    # Regression test: counting partial tile ids with a float32 histogram
    # miscounted for large tiles_m, so a group starting inside a tile near
    # the end never visited that tile and its rows there were skipped.
    tm = 1024
    m = tiles_m * tm
    tile = tiles_m - 2
    start = tile * tm + tm // 2
    group_sizes = jnp.array([start, m - start], jnp.int32)
    (_, group_ids, m_tile_ids), num_tiles = (
        make_group_metadata(
            group_sizes=group_sizes,
            m=m,
            tm=tm,
            start_group=jnp.int32(0),
            num_nonzero_groups=2,
        )
    )
    n = int(num_tiles)
    visits = set(
        zip(
            np.asarray(group_ids)[:n].tolist(),
            np.asarray(m_tile_ids)[:n].tolist(),
        )
    )
    self.assertIn((1, tile), visits)
    # Every tile is visited, and the shared tile exactly twice.
    self.assertEqual(n, tiles_m + 1)
    self.assertEqual(
        sorted(t for _, t in visits), sorted([*range(tiles_m), tile])
    )


if __name__ == "__main__":
  absltest.main(testLoader=jtu.JaxTestLoader())
