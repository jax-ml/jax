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

import unittest
from unittest import mock

import jax
from jax import lax
from jax import numpy as jnp
from jax._src import test_util as jtu
from jax._src.tpu.linalg import eigh as lax_eigh
import numpy as np

from absl.testing import absltest

jax.config.parse_flags_with_absl()


linear_sizes = [16, 97, 128]


class LaxScipySpectralDacTest(jtu.JaxTestCase):

  @jtu.sample_product(
    linear_size=linear_sizes,
    dtype=jtu.dtypes.floating + jtu.dtypes.complex,
    termination_size=[1, 19],
  )
  def test_spectral_dac_eigh(self, linear_size, dtype, termination_size):
    if not jtu.test_device_matches(["tpu"]) and termination_size != 1:
      raise unittest.SkipTest(
          "Termination sizes greater than 1 only work on TPU")

    rng = self.rng()
    H = rng.randn(linear_size, linear_size)
    H = jnp.array(0.5 * (H + H.conj().T)).astype(dtype)
    if jnp.dtype(dtype).name in ("bfloat16", "float16"):
      self.assertRaises(
        NotImplementedError, lax_eigh.eigh, H)
      return
    evs, V = lax_eigh.eigh(H, termination_size=termination_size)
    ev_exp, _ = jnp.linalg.eigh(H)
    HV = jnp.dot(H, V, precision=lax.Precision.HIGHEST)
    vV = evs.astype(V.dtype)[None, :] * V
    eps = jnp.finfo(H.dtype).eps
    atol = jnp.linalg.norm(H) * eps
    self.assertAllClose(ev_exp, jnp.sort(evs), atol=20 * atol)
    self.assertAllClose(
        HV, vV, atol=atol * (140 if jnp.issubdtype(dtype, jnp.complexfloating)
                             else 40))

  @jtu.sample_product(
      dtype=jtu.dtypes.floating + jtu.dtypes.complex,
      shift=[0.0, 5.0],
  )
  def test_eigenvalue_at_diagonal_median(self, dtype, shift):
    # https://github.com/jax-ml/jax/issues/43429
    half = 32
    n = 2 * half
    a = np.zeros((n, n), dtype=dtype)
    if np.issubdtype(dtype, np.complexfloating):
      a[:half, half:] = 1j
      a[half:, :half] = -1j
    else:
      a[:half, half:] = 1.0
      a[half:, :half] = 1.0
    a += shift * np.eye(n, dtype=dtype)
    termination_size = 19 if jtu.test_device_matches(["tpu"]) else 1
    evs, V = lax_eigh.eigh(jnp.asarray(a), termination_size=termination_size)
    expected = np.r_[shift - half, np.full(n - 2, shift), shift + half].astype(
        evs.dtype
    )
    eps = np.finfo(dtype).eps
    norm_a = np.linalg.norm(a)
    self.assertAllClose(evs, expected, atol=40 * eps * norm_a)
    V_np = np.asarray(V)
    self.assertAllClose(
        V_np.conj().T @ V_np, np.eye(n, dtype=dtype), atol=2 * n * eps
    )
    self.assertLessEqual(
        np.linalg.norm(a @ V_np - V_np * np.asarray(evs)[None, :]),
        100 * eps * norm_a,
    )

  def test_sparse_rank_one(self):
    termination_size = 19 if jtu.test_device_matches(["tpu"]) else 1
    rng = np.random.default_rng(0)
    n = 64
    v = np.zeros((n, 1), dtype=np.float32)
    v[:20, 0] = rng.standard_normal(20).astype(np.float32)
    for sign in (1.0, -1.0):
      a = (sign * (v @ v.T)).astype(np.float32)
      evs, V = lax_eigh.eigh(jnp.asarray(a), termination_size=termination_size)
      expected = np.linalg.eigvalsh(a.astype(np.float64)).astype(np.float32)
      eps = np.finfo(np.float32).eps
      norm_a = np.linalg.norm(a)
      self.assertAllClose(evs, expected, atol=40 * eps * norm_a)
      V_np = np.asarray(V)
      self.assertLessEqual(
          np.linalg.norm(a @ V_np - V_np * np.asarray(evs)[None, :]),
          100 * eps * norm_a,
      )

  @jtu.sample_product(
      dtype=jtu.dtypes.floating + jtu.dtypes.complex,
      kind=["nan_diag", "nan_offdiag", "all_nan", "inf_diag", "inf_offdiag"],
  )
  def test_nonfinite_inputs(self, dtype, kind):
    # https://github.com/jax-ml/jax/issues/43429
    n = 32
    a = np.eye(n, dtype=dtype)
    if kind == "nan_diag":
      a[0, 0] = np.nan
    elif kind == "nan_offdiag":
      a[1, 0] = a[0, 1] = np.nan
    elif kind == "all_nan":
      a[:] = np.nan
    elif kind == "inf_diag":
      a[0, 0] = np.inf
    elif kind == "inf_offdiag":
      a[:] = 0
      a[1, 0] = a[0, 1] = -np.inf
    termination_size = 19 if jtu.test_device_matches(["tpu"]) else 1
    evs, V = lax_eigh.eigh(jnp.asarray(a), termination_size=termination_size)
    self.assertTrue(np.all(np.isnan(np.asarray(evs))))
    V_np = np.asarray(V)
    self.assertTrue(np.all(np.isnan(V_np.real)))
    if np.issubdtype(dtype, np.complexfloating):
      self.assertTrue(np.all(np.isnan(V_np.imag)))

  def test_nonfinite_vmap_and_padding(self):
    termination_size = 19 if jtu.test_device_matches(["tpu"]) else 1
    n = 32
    good = np.eye(n, dtype=np.float32)
    bad = good.copy()
    bad[0, 0] = np.nan
    batch = jnp.asarray(np.stack([good, bad], axis=0))
    evs, V = jax.vmap(
        lambda h: lax_eigh.eigh(h, termination_size=termination_size)
    )(batch)
    self.assertAllClose(evs[0], np.ones(n, dtype=np.float32))
    self.assertTrue(np.all(np.isnan(np.asarray(evs[1]))))
    self.assertTrue(np.all(np.isnan(np.asarray(V[1]))))

    # Non-finite values strictly outside the dynamic shape (n, n) are ignored.
    padded = np.full((n, n), np.nan, dtype=np.float32)
    padded[:24, :24] = np.eye(24, dtype=np.float32)
    evs_p, _ = lax_eigh.eigh(
        jnp.asarray(padded), n=24, termination_size=termination_size
    )
    self.assertAllClose(evs_p[:24], np.ones(24, dtype=np.float32))
    self.assertTrue(np.all(np.isnan(np.asarray(evs_p[24:]))))

  @jtu.thread_unsafe_test()  # Patches lax_eigh.split_spectrum.
  def test_failed_split_returns_nan_and_keeps_best(self):
    a8 = np.zeros((8, 8), dtype=np.float32)
    a8[:4, 4:] = a8[4:, :4] = 1.0

    def no_split(H, b, split_point, V0=None):
      del b, split_point, V0
      z = jnp.zeros_like(H)
      return z, z, z, z, jnp.array(0, np.int32), jnp.array(0.0, np.float32)

    lax_eigh._eigh_work.clear_cache()
    try:
      with mock.patch.object(lax_eigh, "split_spectrum", no_split):
        evs, V = lax_eigh.eigh(jnp.asarray(a8), termination_size=1)
      self.assertTrue(np.all(np.isnan(np.asarray(evs))))
      self.assertTrue(np.all(np.isnan(np.asarray(V))))
    finally:
      lax_eigh._eigh_work.clear_cache()

    # When every attempt exceeds split_tol, keep the lowest-error non-trivial
    # split instead of returning NaN.
    a10 = np.zeros((10, 10), dtype=np.float32)
    a10[:5, 5:] = a10[5:, :5] = 1.0
    real_split = lax_eigh.split_spectrum

    def inflated_error_split(H, b, split_point, V0=None):
      hm, vm, hp, vp, rank, err = real_split(H, b, split_point, V0=V0)
      return hm, vm, hp, vp, rank, err + jnp.array(1.0, err.dtype)

    try:
      with mock.patch.object(
          lax_eigh, "split_spectrum", inflated_error_split
      ):
        evs, _ = lax_eigh.eigh(jnp.asarray(a10), termination_size=1)
      expected = np.r_[-5.0, np.zeros(8), 5.0].astype(np.float32)
      self.assertAllClose(evs, expected, atol=1e-4)
    finally:
      lax_eigh._eigh_work.clear_cache()


if __name__ == "__main__":
  absltest.main(testLoader=jtu.JaxTestLoader())
