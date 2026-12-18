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
"""Tests for Pallas MPMD kernels."""

import dataclasses
import functools
import json
import math
import re
import warnings

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import pallas as pl
from jax._src import config
from jax._src import core as jax_core
from jax._src import hijax
from jax._src import test_util as jtu
from jax._src import tpu_custom_call
from jax._src.lib.mlir import ir
from jax._src.pallas.fuser import fusible_dtype
from jax._src.state import primitives as state_primitives
import jax.ad_checkpoint
import jax.numpy as jnp
from jax.pallas import fuser
from jax.pallas import tpu as pltpu
from jax.pallas import tpu_sc as plsc
import numpy as np


jax.config.parse_flags_with_absl()

TC = pltpu.CoreType.TC
SCV = pltpu.CoreType.SC_VECTOR_SUBCORE
SCS = pltpu.CoreType.SC_SCALAR_SUBCORE

# First libtpu release in which TensorCore memory space assignment (MSA) places
# the VMEM operands and results of SparseCore kernels. Older releases need MSA
# disabled for `MpmdAsyncTest`.
_MIN_LIBTPU_VERSION_FOR_MPMD_ASYNC_MSA = "0.0.54"

_MIN_LIBTPU_VERSION_FOR_MIXED_TC_SC = "0.0.55"


def from_core_type(core_type):
  match core_type:
    case pltpu.CoreType.TC:
      return pltpu.TensorCoreMesh(axis_name="tc_core", num_cores=1)
    case pltpu.CoreType.SC_VECTOR_SUBCORE:
      return plsc.VectorSubcoreMesh(
          core_axis_name="s_core",
          subcore_axis_name="subcore",
          num_cores=1,
          num_subcores=1,
      )
    case pltpu.CoreType.SC_SCALAR_SUBCORE:
      return plsc.ScalarSubcoreMesh(
          axis_name="s_core",
          num_cores=1,
      )
    case _:
      raise ValueError(f"Unsupported core type: {core_type}")


def _tpu_custom_call_configs(lowered) -> list[dict[str, object]]:
  """Returns the parsed ``backend_config`` of every tpu_custom_call."""
  configs = []

  def visit(op: ir.Operation) -> ir.WalkResult:
    if op.name == "stablehlo.custom_call" and (
        ir.StringAttr(op.attributes["call_target_name"]).value
        == "tpu_custom_call"
    ):
      configs.append(
          json.loads(ir.StringAttr(op.attributes["backend_config"]).value)
      )
    return ir.WalkResult.ADVANCE

  lowered.compiler_ir().operation.walk(visit)
  return configs


# TODO(rdyro): A temporary workaround to avoid flakiness.
@jtu.thread_unsafe_test_class()
class PallasSCTest(jtu.JaxTestCase):
  USE_TC_TILING = False

  def setUp(self):
    if not jtu.is_device_tpu(5, "p") and not jtu.is_device_tpu_at_least(6):
      self.skipTest("SparseCore only supported on TPU v5p+")
    super().setUp()
    self.enter_context(
        jtu.ignore_warning(category=plsc.SparseCorePushStreamWarning)
    )

  @property
  def num_lanes(self) -> int:
    return plsc.get_sparse_core_info().num_lanes

  @property
  def sc_info(self):
    return plsc.get_sparse_core_info()


# TODO(rdyro): A temporary workaround to avoid flakiness.
@jtu.thread_unsafe_test_class()
class MpmdAsyncTest(jtu.JaxTestCase):
  # MSA is left at its default (enabled) here; the generated variants below
  # also run every test with MSA explicitly enabled and disabled.
  sc_mpmd_compiler_options = dict(
      xla_mosaic_unsafe_allow_multicore_remote_dma=True,
  )

  def setUp(self):
    if not jtu.is_device_tpu(5, "p") and not jtu.is_device_tpu_at_least(6):
      self.skipTest("SparseCore only supported on TPU v5p+")
    if self.sc_mpmd_compiler_options.get(
        "xla_msa_enable", True
    ) and not jtu.is_libtpu_at_least(_MIN_LIBTPU_VERSION_FOR_MPMD_ASYNC_MSA):
      self.skipTest(
          "MSA with SparseCore VMEM operands requires libtpu >="
          f" {_MIN_LIBTPU_VERSION_FOR_MPMD_ASYNC_MSA}"
      )
    super().setUp()
    self.enter_context(
        jtu.ignore_warning(category=plsc.SparseCorePushStreamWarning)
    )

  @parameterized.product(
      sc_core_type=[SCS, SCV],
      source=[pltpu.HBM, pltpu.VMEM_SHARED],
  )
  def test_async_sc_tc_prefetch_vmem(self, sc_core_type, source):
    mesh = from_core_type(sc_core_type)
    tc_mesh = pltpu.TensorCoreMesh(axis_name="tc", num_cores=1)
    x = jnp.arange(8 * 128).reshape(8, 128)

    def sc_fn(x_ref, out_tc_vmem_ref, tc_sem, sem, *scratch):
      if source == pltpu.VMEM_SHARED:
        (sc_vmem_ref,) = scratch
        pltpu.sync_copy(x_ref, sc_vmem_ref)
        src_ref = sc_vmem_ref
      else:
        src_ref = x_ref
      pltpu.async_remote_copy(
          src_ref, out_tc_vmem_ref, sem, tc_sem, device_id={"tc": 0}
      ).wait_send()

    def tc_fn(x_ref, out_tc_vmem_ref, tc_sem):
      pltpu.make_async_copy(x_ref, out_tc_vmem_ref, tc_sem).wait()
      out_tc_vmem_ref[...] += 1

    scratch_types = [pltpu.SemaphoreType.DMA(())]
    if source == pltpu.VMEM_SHARED:
      scratch_types.append(pltpu.VMEM_SHARED(x.shape, x.dtype))

    @jax.jit(compiler_options=self.sc_mpmd_compiler_options)
    def f(x):
      x_ref = jax.new_ref(x)
      out, sem = pl.kernel(
          mesh=mesh,
          out_type=(
              pltpu.VMEM(x.shape, x.dtype) @ tc_mesh,
              pltpu.SemaphoreType.DMA(()) @ tc_mesh,
          ),
          scratch_types=scratch_types,
          name=f"sc_copy_start_{x.shape[0]}",
      )(sc_fn)(x_ref)
      out_ref = jax.new_ref(out, memory_space=pltpu.VMEM @ tc_mesh)
      sem_ref = jax.new_ref(sem, memory_space=pltpu.SEMAPHORE @ tc_mesh)
      pl.kernel(
          mesh=tc_mesh,
          name=f"tc_copy_end_{x.shape[0]}",
      )(tc_fn)(x_ref, out_ref, sem_ref)
      return jax.freeze(out_ref)

    configs = _tpu_custom_call_configs(f.lower(x))
    self.assertLen(configs, 2)
    # Both kernels return an array in VMEM followed by a DMA semaphore, and the
    # discharge rule must preserve those memory spaces.
    expected_colors = [
        {"color": tpu_custom_call.MemorySpace.VMEM.color, "shape_index": [0]},
        {
            "color": tpu_custom_call.MemorySpace.SEMAPHORE_MEM.color,
            "shape_index": [1],
        }
    ]

    for cfg in configs:
      custom_call_config = cfg["custom_call_config"]
      assert isinstance(custom_call_config, dict)
      self.assertEqual(
          custom_call_config.get("output_memory_space_colors"),
          expected_colors,
      )
    out = f(x)
    np.testing.assert_array_equal(out, x + 1)

  def test_tc_vmem_to_sc_vmem_shared(self):
    mesh = from_core_type(SCV)
    tc_mesh = pltpu.TensorCoreMesh(axis_name="tc", num_cores=1)

    def tc_fn(x_ref, tc_vmem_ref):
      pltpu.sync_copy(x_ref, tc_vmem_ref)

    def vector_subcore_fn(tc_vmem_ref, out_ref, sc_vmem_ref, local_vmem_ref):
      pltpu.sync_copy(tc_vmem_ref, sc_vmem_ref)
      pltpu.sync_copy(sc_vmem_ref, local_vmem_ref)
      local_vmem_ref[...] += 1
      pltpu.sync_copy(local_vmem_ref, out_ref)

    @jax.jit(compiler_options=self.sc_mpmd_compiler_options)
    def f(x):
      tc_vmem = pl.kernel(
          mesh=tc_mesh,
          out_type=pltpu.VMEM(x.shape, x.dtype) @ tc_mesh,
          name=f"tc_stage_{x.shape[0]}",
      )(tc_fn)(x)
      tc_vmem = state_primitives.with_memory_space_constraint(
          tc_vmem, pltpu.VMEM @ tc_mesh
      )
      return pl.kernel(
          mesh=mesh,
          out_type=jax.ShapeDtypeStruct(x.shape, x.dtype),
          scratch_types=[
              pltpu.VMEM_SHARED(x.shape, x.dtype),
              pltpu.VMEM(x.shape, x.dtype),
          ],
          name=f"sc_stage_{x.shape[0]}",
      )(vector_subcore_fn)(tc_vmem)

    x = jnp.arange(8 * 128).reshape(8, 128)
    out = f(x)
    np.testing.assert_array_equal(out, x + 1)

  def test_crosscore_tc_to_sc_semaphore_signal(self):
    num_tc = pltpu.get_tpu_info().num_cores
    tc_mesh = pltpu.TensorCoreMesh(axis_name="tc", num_cores=num_tc)
    sc_mesh = plsc.ScalarSubcoreMesh(axis_name="sc", num_cores=1)
    x = jnp.arange(8 * 128, dtype=jnp.int32).reshape(8, 128)

    def tc_fn(x_ref, sc_sem_ref, tc_dma_sem_ref, out_ref, tc_vmem_ref):
      pltpu.async_copy(x_ref, tc_vmem_ref, tc_dma_sem_ref).wait()
      tc_vmem_ref[...] = tc_vmem_ref[...] + 1
      pltpu.async_copy(tc_vmem_ref, out_ref, tc_dma_sem_ref).wait()

      @pl.when(jax.lax.axis_index("tc") == 0)
      def _signal_sc():
        pl.semaphore_signal(sc_sem_ref, 1, device_id={"sc": 0})

    def sc_fn(sc_sem_ref, sc_dma_sem_ref, sc_out_ref, sc_smem_ref):
      pl.semaphore_wait(sc_sem_ref, 1)
      sc_smem_ref[0, 0] = jnp.int32(42)
      pltpu.async_copy(sc_smem_ref, sc_out_ref, sc_dma_sem_ref).wait()

    @jax.jit(compiler_options=self.sc_mpmd_compiler_options)
    def f(x):
      tc_dma_sem = pl.kernel(
          lambda *_: None,
          mesh=tc_mesh,
          out_type=pltpu.SemaphoreType.DMA(()) @ tc_mesh,
          name="alloc_tc_sem",
      )()
      sc_sem, sc_dma_sem = pl.kernel(
          lambda *_: None,
          mesh=sc_mesh,
          out_type=(
              pltpu.SemaphoreType.REGULAR(()) @ sc_mesh,
              pltpu.SemaphoreType.DMA(()) @ sc_mesh,
          ),
          name="alloc_sc_sems",
      )()
      tc_dma_sem_ref = jax.new_ref(
          tc_dma_sem, memory_space=pltpu.SEMAPHORE @ tc_mesh
      )
      sc_sem_ref = jax.new_ref(sc_sem, memory_space=pltpu.SEMAPHORE @ sc_mesh)
      sc_dma_sem_ref = jax.new_ref(
          sc_dma_sem, memory_space=pltpu.SEMAPHORE @ sc_mesh
      )

      tc_out = pl.kernel(
          mesh=tc_mesh,
          out_type=jax.ShapeDtypeStruct(x.shape, x.dtype),
          scratch_types=[pltpu.VMEM(x.shape, x.dtype)],
          name="tc_signal_sc",
      )(tc_fn)(x, sc_sem_ref, tc_dma_sem_ref)
      sc_out = pl.kernel(
          mesh=sc_mesh,
          out_type=jax.ShapeDtypeStruct((1, 128), jnp.int32),
          scratch_types=[pltpu.SMEM((1, 128), jnp.int32)],
          name="sc_wait_tc",
      )(sc_fn)(sc_sem_ref, sc_dma_sem_ref)
      return tc_out, sc_out

    tc_out, sc_out = f(x)
    np.testing.assert_array_equal(tc_out, x + 1)
    self.assertEqual(int(sc_out[0, 0]), 42)

  @parameterized.parameters([TC, SCS])
  def test_async_copy_unsafe_no_write_effect(self, core_type):
    mesh = from_core_type(core_type)
    mem = pltpu.VMEM if core_type == TC else pltpu.SMEM
    x = jnp.arange(8 * 128, dtype=jnp.int32).reshape(8, 128)

    def body(x_ref, out_ref, scratch_ref, sem):
      pltpu.async_copy(
          x_ref, scratch_ref, sem, _unsafe_no_write_effect=True
      ).wait()
      pltpu.async_copy(scratch_ref, out_ref, sem).wait()

    jaxpr = jax.make_jaxpr(
        lambda s, d: pltpu.async_copy(s, d, _unsafe_no_write_effect=True).wait()
    )(jax.new_ref(x), jax.new_ref(x))
    self.assertTrue(all("Read" in str(e) for e in jaxpr.effects))
    out = jax.jit(
        pl.kernel(
            body,
            mesh=mesh,
            out_type=jax.ShapeDtypeStruct(x.shape, x.dtype),
            scratch_types=[mem(x.shape, x.dtype), pltpu.SemaphoreType.DMA(())],
        ),
        compiler_options=self.sc_mpmd_compiler_options,
    )(x)
    np.testing.assert_array_equal(out, x)

  @parameterized.parameters([TC, SCS])
  def test_semaphore_unsafe_no_write_effect(self, core_type):
    mesh = from_core_type(core_type)
    sem_aval = pltpu.SemaphoreType.REGULAR(()).get_ref_aval()

    signal_jaxpr = jax.make_jaxpr(
        lambda s: pl.semaphore_signal(s, 1, _unsafe_no_write_effect=True)
    )(sem_aval)
    self.assertFalse(any("Write" in str(e) for e in signal_jaxpr.effects))
    self.assertTrue(any("Read" in str(e) for e in signal_jaxpr.effects))

    wait_jaxpr = jax.make_jaxpr(
        lambda s: pl.semaphore_wait(s, 1, _unsafe_no_write_effect=True)
    )(sem_aval)
    self.assertFalse(any("Write" in str(e) for e in wait_jaxpr.effects))
    self.assertTrue(any("Read" in str(e) for e in wait_jaxpr.effects))

    mem = pltpu.VMEM if core_type == TC else pltpu.SMEM
    x = jnp.arange(8 * 128, dtype=jnp.int32).reshape(8, 128)

    def body(x_ref, out_ref, scratch_ref, dma_sem, sem):
      pltpu.async_copy(x_ref, scratch_ref, dma_sem).wait()
      pl.semaphore_signal(sem, 1, _unsafe_no_write_effect=True)
      pl.semaphore_wait(sem, 1, _unsafe_no_write_effect=True)
      pltpu.async_copy(scratch_ref, out_ref, dma_sem).wait()

    out = pl.kernel(
        body,
        mesh=mesh,
        out_type=jax.ShapeDtypeStruct(x.shape, x.dtype),
        scratch_types=[
            mem(x.shape, x.dtype),
            pltpu.SemaphoreType.DMA(()),
            pltpu.SemaphoreType.REGULAR(()),
        ],
    )(x)
    np.testing.assert_array_equal(out, x)


def _make_mpmd_async_variant(
    enable_msa: bool,
    scavenging_mode: str,
):
  """Returns an MpmdAsyncTest subclass with the given MSA and VMEM scavenging options."""
  msa_label = "Msa" if enable_msa else "NoMsa"
  mode = scavenging_mode.title().replace("_", "")
  cls = type(
      f"MpmdAsync{msa_label}Scavenging{mode}Test",
      (MpmdAsyncTest,),
      dict(
          __doc__=(
              f"Runs MpmdAsyncTest with xla_msa_enable={enable_msa} and "
              f"xla_tpu_vmem_scavenging_mode={scavenging_mode}."
          ),
          sc_mpmd_compiler_options=dict(
              MpmdAsyncTest.sc_mpmd_compiler_options,
              xla_msa_enable=enable_msa,
              xla_tpu_vmem_scavenging_mode=scavenging_mode,
          ),
      ),
  )
  # TODO(rdyro): A temporary workaround to avoid flakiness.
  return jtu.thread_unsafe_test_class()(cls)


# Runs MpmdAsyncTest with MSA enabled and disabled, each combined with every
# explicit VMEM scavenging mode.
for _enable_msa in (True, False):
  for _scavenging_mode in (
      "NONE",
      "SAFE_IFF_KERNEL_REQUIRED",
      "SAFE",
      "AGGRESSIVE",
  ):
    _variant = _make_mpmd_async_variant(_enable_msa, _scavenging_mode)
    globals()[_variant.__name__] = _variant
del _enable_msa, _scavenging_mode, _variant


# TODO(rdyro): A temporary workaround to avoid flakiness.
@jtu.thread_unsafe_test_class()
class MpmdTest(PallasSCTest):

  @staticmethod
  def from_core_type(core_type):
    match core_type:
      case pltpu.CoreType.TC:
        return pltpu.TensorCoreMesh(axis_name="tc_core", num_cores=1)
      case pltpu.CoreType.SC_VECTOR_SUBCORE:
        return plsc.VectorSubcoreMesh(
            core_axis_name="s_core",
            subcore_axis_name="subcore",
            num_cores=1,
            num_subcores=1,
        )
      case pltpu.CoreType.SC_SCALAR_SUBCORE:
        return plsc.ScalarSubcoreMesh(
            axis_name="s_core",
            num_cores=1,
        )
      case _:
        raise ValueError(f"Unsupported core type: {core_type}")

  def test_mismatched_core_axis_name(self):
    v_mesh = plsc.VectorSubcoreMesh(
        core_axis_name="wrong_core", subcore_axis_name="subcore", num_cores=1
    )
    s_mesh = plsc.ScalarSubcoreMesh(axis_name="s_core", num_cores=1)

    with self.assertRaisesRegex(
        ValueError,
        r".*(Vector|Scalar)SubcoreMesh.*should have the same core axis name .*"
    ):
      pl.kernel(
          body=[lambda *_: None, lambda *_: None],
          mesh=[v_mesh, s_mesh],
          out_type=jax.ShapeDtypeStruct([], jnp.int32),
      )()

  @parameterized.parameters([TC, SCS, SCV])
  def test_mpmd_capture_scalar(self, core_type):
    mesh = from_core_type(core_type)
    axis_name = list(mesh.shape.keys())[0]
    def f(x, i):
      def body(x_ref, out_ref):
        idx = jax.lax.axis_index(axis_name)
        pltpu.sync_copy(x_ref.at[i], out_ref.at[idx])

      return pl.kernel(
          body=body,
          mesh=mesh,
          out_type=jax.ShapeDtypeStruct((1, *x.shape[1:]), jnp.int32),
      )(x)

    x = jnp.arange(4 * 8 * 128, dtype=jnp.int32).reshape((4, 8, 128))
    for i in range(x.shape[0]):
      out = jax.jit(f)(x, i)
      np.testing.assert_array_equal(out[0], x[i])

  def test_mpmd_with_name_arg(self):
    @jax.jit
    def f(x):
      x_ref = jax.new_ref(x, memory_space=pltpu.HBM)
      out_ref = jax.empty_ref(jax.typeof(x), memory_space=pltpu.HBM)
      def f_scs(scratch):
        del scratch
        pltpu.sync_copy(x_ref, out_ref)
      def f_scv(scratch):
        scratch[pl.ds(pltpu.get_tpu_info().sparse_core.num_lanes)] = jnp.zeros(
            pltpu.get_tpu_info().sparse_core.num_lanes, dtype=jnp.int32
        )

      scv_mesh = from_core_type(SCV)
      pl.kernel(
          body=(f_scs, f_scv),
          mesh=(from_core_type(SCS), scv_mesh),
          scratch_types=[pltpu.VMEM([128], jnp.int32) @ scv_mesh],
          name="test_mpmd_with_name_arg",
      )()
      return jax.freeze(out_ref)

    x = jnp.arange(4 * 8 * 128, dtype=jnp.int32).reshape((4, 8, 128))
    np.testing.assert_array_equal(f(x), x)

  def test_mpmd_with_dup_fn_names(self):
    @jax.jit
    def f(x):
      x_ref = jax.new_ref(x, memory_space=pltpu.HBM)
      out_ref = jax.empty_ref(jax.typeof(x), memory_space=pltpu.HBM)
      def f_scs(scratch):
        del scratch
        pltpu.sync_copy(x_ref, out_ref)
      def f_scv(scratch):
        scratch[pl.ds(pltpu.get_tpu_info().sparse_core.num_lanes)] = jnp.zeros(
            pltpu.get_tpu_info().sparse_core.num_lanes, dtype=jnp.int32
        )
      def wrapper_fn(fn, scratch):
        return fn(scratch)

      scv_mesh = from_core_type(SCV)
      pl.kernel(
          body=(functools.partial(wrapper_fn, f_scs),
                functools.partial(wrapper_fn, f_scv)),
          mesh=(from_core_type(SCS), scv_mesh),
          scratch_types=[pltpu.VMEM([128], jnp.int32) @ scv_mesh],
      )()
      return jax.freeze(out_ref)

    x = jnp.arange(4 * 8 * 128, dtype=jnp.int32).reshape((4, 8, 128))
    np.testing.assert_array_equal(f(x), x)

  def test_mpmd_capture_multiple_scalars(self):
    mesh = pltpu.TensorCoreMesh(axis_name="x", num_cores=1)

    def f(x, i, j):
      def body(x_ref, out_ref):
        idx = jax.lax.axis_index("x")
        pltpu.sync_copy(x_ref.at[i + j], out_ref.at[idx])

      return pl.kernel(
          body=body,
          mesh=mesh,
          out_type=jax.ShapeDtypeStruct((1, *x.shape[1:]), jnp.int32),
      )(x)

    x = jnp.arange(4 * 8 * 128, dtype=jnp.int32).reshape((4, 8, 128))
    out = jax.jit(f)(x, 1, 2)
    np.testing.assert_array_equal(out[0], x[3])

  def test_mpmd_capture_scalar_indexing(self):
    mesh = pltpu.TensorCoreMesh(axis_name="x", num_cores=1)
    def f(x, i):
      def body(x_ref, out_ref):
        idx = jax.lax.axis_index("x")
        pltpu.sync_copy(x_ref.at[i], out_ref.at[idx])

      return pl.kernel(
          body=body,
          mesh=mesh,
          out_type=jax.ShapeDtypeStruct((1, *x.shape[1:]), jnp.int32),
      )(x)

    x = jnp.arange(4 * 8 * 128, dtype=jnp.int32).reshape((4, 8, 128))
    out = f(x, 1)
    np.testing.assert_array_equal(out[0], x[1])

  def test_mpmd_capture_scalar_and_ref(self):
    mesh = pltpu.TensorCoreMesh(axis_name="x", num_cores=1)
    @jax.jit
    def f(x, i):
      y = jnp.arange(8 * 128, dtype=jnp.int32).reshape(8, 128)
      y_ref = jax.new_ref(y, memory_space=pl.ANY)
      def body(x_ref, out_ref):
        idx = jax.lax.axis_index("x")
        pltpu.sync_copy(x_ref.at[i], out_ref.at[idx])
        vmem_buf = jax.empty_ref(
            jax.typeof(y_ref).inner_aval, memory_space=pltpu.MemorySpace.VMEM
        )
        pltpu.sync_copy(y_ref, vmem_buf)

      return pl.kernel(
          body=body,
          mesh=mesh,
          out_type=jax.ShapeDtypeStruct((1, *x.shape[1:]), jnp.int32),
      )(x)

    x = jnp.arange(4 * 8 * 128, dtype=jnp.int32).reshape((4, 8, 128))
    out = f(x, 1)
    np.testing.assert_array_equal(out[0], x[1])

  @parameterized.product(use_tc_tiling=[False, True],
                         scratch_structure=[tuple, dict])
  def test_parallel_subkernels(self, use_tc_tiling, scratch_structure):
    v_mesh = plsc.VectorSubcoreMesh(
        core_axis_name="s_core",
        subcore_axis_name="subcore",
        num_cores=self.sc_info.num_cores,
    )
    s_mesh = plsc.ScalarSubcoreMesh(
        axis_name="s_core", num_cores=self.sc_info.num_cores
    )

    x = jnp.arange(128 if use_tc_tiling else self.num_lanes, dtype=jnp.int32)

    def vector_subcore_fn(x_hbm_ref, out_hbm_ref,
                          scratch_vmem_shd_ref, nested_in_dict):
      pltpu.sync_copy(x_hbm_ref, scratch_vmem_shd_ref)
      pltpu.sync_copy(x_hbm_ref, nested_in_dict["vmshd"])
      scratch_ref = jax.empty_ref(jax.typeof(x), memory_space=pltpu.VMEM)
      pltpu.sync_copy(scratch_vmem_shd_ref, scratch_ref)

      @pl.loop(0, x.size, step=self.num_lanes)
      def _(i):
        s = pl.ds(i, self.num_lanes)
        scratch_ref[s] += 2 * scratch_ref[s]

      pltpu.sync_copy(scratch_ref, out_hbm_ref.at[:x.size])

    def scalar_subcore_fn(x_hbm_ref, out_hbm_ref,
                          scratch_vmem_shd_ref, nested_in_dict):
      del scratch_vmem_shd_ref, nested_in_dict
      scratch_ref = jax.empty_ref(jax.typeof(x), memory_space=pltpu.SMEM)
      pltpu.sync_copy(x_hbm_ref, scratch_ref)

      @pl.loop(0, x.size)
      def _(i):
        scratch_ref[i] += 3 * scratch_ref[i]

      pltpu.sync_copy(scratch_ref, out_hbm_ref.at[x.size:])

    if scratch_structure is dict:
      scratch_shapes = dict(
          scratch_vmem_shd_ref=pltpu.VMEM_SHARED(x.shape, x.dtype),
          nested_in_dict=dict(vmshd=pltpu.VMEM_SHARED(x.shape, x.dtype)))
    else:
      scratch_shapes = (pltpu.VMEM_SHARED(x.shape, x.dtype),
                        dict(vmshd=pltpu.VMEM_SHARED(x.shape, x.dtype)))
    out = pl.kernel(
        body=[vector_subcore_fn, scalar_subcore_fn],
        mesh=[v_mesh, s_mesh],
        out_type=jax.ShapeDtypeStruct([x.size * 2], x.dtype),
        scratch_types=scratch_shapes,
        compiler_params=pltpu.CompilerParams(
            use_tc_tiling_on_sc=use_tc_tiling,
        ),
    )(x)
    np.testing.assert_array_equal(out[:x.size], x + 2 * x)
    np.testing.assert_array_equal(out[x.size:], x + 3 * x)

  @parameterized.product(use_tc_tiling=[False, True])
  def test_parallel_subkernels_with_kernel(self, use_tc_tiling):
    v_mesh = plsc.VectorSubcoreMesh(
        core_axis_name="s_core",
        subcore_axis_name="subcore",
        num_cores=self.sc_info.num_cores,
    )
    s_mesh = plsc.ScalarSubcoreMesh(
        axis_name="s_core", num_cores=self.sc_info.num_cores
    )

    x = jnp.arange(128 if use_tc_tiling else self.num_lanes, dtype=jnp.int32)

    def vector_subcore_fn(x_hbm_ref, out_hbm_ref, scratch_vmem_shd_ref):
      pltpu.sync_copy(x_hbm_ref, scratch_vmem_shd_ref)
      scratch_ref = jax.empty_ref(jax.typeof(x), memory_space=pltpu.VMEM)
      pltpu.sync_copy(scratch_vmem_shd_ref, scratch_ref)

      @pl.loop(0, x.size, step=self.num_lanes)
      def _(i):
        s = pl.ds(i, self.num_lanes)
        scratch_ref[s] += 2 * scratch_ref[s]

      pltpu.sync_copy(scratch_ref, out_hbm_ref.at[:x.size])

    def scalar_subcore_fn(x_hbm_ref, out_hbm_ref, scratch_vmem_shd_ref):
      del scratch_vmem_shd_ref
      scratch_ref = jax.empty_ref(jax.typeof(x), memory_space=pltpu.SMEM)
      pltpu.sync_copy(x_hbm_ref, scratch_ref)

      @pl.loop(0, x.size)
      def _(i):
        scratch_ref[i] += 3 * scratch_ref[i]

      pltpu.sync_copy(scratch_ref, out_hbm_ref.at[x.size:])

    scratch_shapes = (pltpu.VMEM_SHARED(x.shape, x.dtype),)

    out = pl.kernel(
        body=[vector_subcore_fn, scalar_subcore_fn],
        mesh=[v_mesh, s_mesh],
        out_type=jax.ShapeDtypeStruct([x.size * 2], x.dtype),
        scratch_types=scratch_shapes,
        compiler_params=pltpu.CompilerParams(
            use_tc_tiling_on_sc=use_tc_tiling,
        ),
    )(x)
    np.testing.assert_array_equal(out[:x.size], x + 2 * x)
    np.testing.assert_array_equal(out[x.size:], x + 3 * x)

  @parameterized.parameters([TC, SCS, SCV])
  def test_passing_in_refs(self, core_type):
    mesh = from_core_type(core_type)
    x = jnp.arange(8 * 128, dtype=jnp.int32).reshape(8, 128)

    @jax.jit
    def f(x):
      x_ref = jax.new_ref(x)
      o_ref = jax.empty_ref(jax.typeof(x))
      pl.kernel(body=pltpu.sync_copy, mesh=mesh)(x_ref, o_ref)
      return jax.freeze(o_ref)

    np.testing.assert_array_equal(x, f(x))

  @parameterized.parameters([TC, SCS, SCV])
  def test_all_semaphores_support(self, core_type):
    mesh = from_core_type(core_type)
    x = jnp.arange(8 * 128, dtype=jnp.int32).reshape(8, 128)

    @jax.jit
    def f(x):
      @pl.kernel(
          mesh=mesh,
          compiler_params=pltpu.CompilerParams(has_side_effects=True),
          out_type=[
              pltpu.HBM((8, 128), jnp.int32),
              pltpu.SemaphoreType.DMA(()) @ mesh,
              pltpu.SemaphoreType.REGULAR(()) @ mesh,
          ],
      )
      def body(x_ref, out_ref, dma_sem, regular_sem):
        pltpu.async_copy(x_ref, out_ref, dma_sem).wait()
        pl.semaphore_signal(regular_sem, 1)
        pl.semaphore_wait(regular_sem, 1)

      out, _, _ = body(x)
      return out

    np.testing.assert_array_equal(x, f(x))

  @parameterized.parameters([TC, SCS])
  def test_passing_in_multiple_refs(self, core_type):
    mesh = from_core_type(core_type)
    x = jnp.arange(8 * 128, dtype=jnp.int32).reshape(8, 128)
    y = jnp.zeros_like(x)

    @jax.jit
    def f(x, y):
      x_ref = jax.new_ref(x)
      y_ref = jax.new_ref(y)

      def fn(x_ref, y_ref, scratch_x, scratch_y):
        pltpu.sync_copy(x_ref, scratch_x)
        pltpu.sync_copy(y_ref, scratch_y)
        pltpu.sync_copy(scratch_x, y_ref)
        pltpu.sync_copy(scratch_y, x_ref)

      pl.kernel(
          body=fn,
          mesh=mesh,
          scratch_types=(
              pltpu.SMEM(x.shape, x.dtype),
              pltpu.SMEM(y.shape, y.dtype),
          ),
      )(x_ref, y_ref)
      return jax.freeze(x_ref), jax.freeze(y_ref)

    out_x, out_y = f(x, y)
    np.testing.assert_array_equal(out_x, y)
    np.testing.assert_array_equal(out_y, x)

  @parameterized.parameters([TC, SCV])
  def test_mixed_outputs_and_refs(self, core_type):
    mesh = from_core_type(core_type)
    x = jnp.arange(8 * 128, dtype=jnp.int32).reshape(8, 128)
    num_lanes = pltpu.get_tpu_info().sparse_core.num_lanes

    @jax.jit
    def f(x):
      x_ref = jax.new_ref(x)

      def fn(x_ref, out_ref, scratch_ref):
        pltpu.sync_copy(x_ref, out_ref)
        pltpu.sync_copy(x_ref, scratch_ref)
        scratch_ref[0, :num_lanes] += jnp.ones(num_lanes, dtype=jnp.int32)
        pltpu.sync_copy(scratch_ref, x_ref)

      out = pl.kernel(
          body=fn,
          mesh=mesh,
          out_type=jax.typeof(x),
          scratch_types=(pltpu.VMEM(x.shape, x.dtype),),
      )(x_ref)
      return out, jax.freeze(x_ref)

    out, mutated_x = f(x)
    np.testing.assert_array_equal(out, x)
    np.testing.assert_array_equal(mutated_x, x.at[0, :num_lanes].add(1))

  @parameterized.parameters([TC, SCS, SCV])
  def test_passing_in_refs_read_only(self, core_type):
    mesh = from_core_type(core_type)
    x = jnp.arange(8 * 128, dtype=jnp.int32).reshape(8, 128)

    @jax.jit
    def f(x):
      x_ref = jax.new_ref(x)

      def fn(_):
        pass

      pl.kernel(
          body=fn,
          mesh=mesh,
          compiler_params=pltpu.CompilerParams(has_side_effects=True),
      )(x_ref)
      return jax.freeze(x_ref)

    np.testing.assert_array_equal(x, f(x))

  @parameterized.parameters([TC, SCS])
  def test_passing_in_refs_with_scratch(self, core_type):
    mesh = from_core_type(core_type)
    x = jnp.arange(8 * 128, dtype=jnp.int32).reshape(8, 128)

    @jax.jit
    def f(x):
      x_ref = jax.new_ref(x)
      o_ref = jax.empty_ref(jax.typeof(x))

      def fn(x_hbm_ref, out_hbm_ref, scratch_ref):
        pltpu.sync_copy(x_hbm_ref, scratch_ref)
        pltpu.sync_copy(scratch_ref, out_hbm_ref)

      pl.kernel(
          body=fn,
          mesh=mesh,
          scratch_types=(pltpu.SMEM(x.shape, x.dtype),),
      )(x_ref, o_ref)
      return jax.freeze(o_ref)

    np.testing.assert_array_equal(x, f(x))

  @parameterized.parameters([TC, SCS, SCV])
  def test_passing_in_duplicate_refs_errors(self, core_type):
    mesh = from_core_type(core_type)
    x = jnp.arange(8 * 128, dtype=jnp.int32).reshape(8, 128)

    @jax.jit
    def f(x):
      x_ref = jax.new_ref(x)
      pl.kernel(body=lambda *_: None, mesh=mesh)(x_ref, x_ref)

    with self.assertRaisesRegex(
        NotImplementedError,
        "Cannot pass the same ref into a mpmd map multiple times",
    ):
      f(x)

  @parameterized.parameters([TC, SCS, SCV])
  def test_closed_over_refs(self, core_type):
    mesh = from_core_type(core_type)
    x = jnp.arange(8 * 128, dtype=jnp.int32).reshape(8, 128)

    @jax.jit
    def f(x):
      x_ref = jax.new_ref(x)
      o_ref = jax.empty_ref(jax.typeof(x))

      @pl.kernel(mesh=mesh)
      def fn():
        pltpu.sync_copy(x_ref, o_ref)
      fn()

      return jax.freeze(o_ref)

    np.testing.assert_array_equal(x, f(x))

  @parameterized.parameters([TC, SCS, SCV])
  def test_closed_over_refs_with_scratch(self, core_type):
    mesh = from_core_type(core_type)
    x = jnp.arange(8 * 128, dtype=jnp.int32).reshape(8, 128)

    @jax.jit
    def f(x):
      x_ref = jax.new_ref(x)
      o_ref = jax.empty_ref(jax.typeof(x))

      mem_type = pltpu.SMEM if core_type == SCS else pltpu.VMEM
      @pl.kernel(
          mesh=mesh,
          scratch_types=(mem_type(x.shape, x.dtype),),
      )
      def fn(scratch_ref):
        pltpu.sync_copy(x_ref, scratch_ref)
        pltpu.sync_copy(scratch_ref, o_ref)
      fn()

      return jax.freeze(o_ref)

    np.testing.assert_array_equal(x, f(x))

  def test_vmap(self):

    @pl.kernel(mesh=from_core_type(SCV))
    def kernel(x_hbm_ref):
      pltpu.touch(x_hbm_ref)

    x = jnp.arange(self.sc_info.num_lanes, dtype=jnp.int32)
    _ = jax.vmap(lambda x: kernel(jax.new_ref(x)))(x[jnp.newaxis])

  def test_vmap_captured_scalar_error(self):
    def run_kernel(zero):

      @pl.kernel(mesh=from_core_type(SCV))
      def kernel(x_hbm_ref):
        x_hbm_ref[...] = jnp.broadcast_to(zero, x_hbm_ref.shape)

      x = jnp.arange(self.sc_info.num_lanes, dtype=jnp.int32)
      kernel(x)

    with self.assertRaisesRegex(
        ValueError,
        "Closed-over scalar constants cannot be batched"
    ):
      jax.vmap(run_kernel)(jnp.int32(0)[jnp.newaxis])

  def test_vmap_with_refs(self):
    def run_kernel(x):
      x_hbm_ref = jax.new_ref(x)

      @pl.kernel(
          mesh=from_core_type(SCV),
          scratch_types=(pltpu.VMEM.like(x),),
      )
      def kernel(scratch_ref):
        pltpu.sync_copy(x_hbm_ref, scratch_ref)
        scratch_ref[...] += 1
        pltpu.sync_copy(scratch_ref, x_hbm_ref)

      _ = kernel()
      return jax.freeze(x_hbm_ref)

    x = jnp.arange(self.sc_info.num_lanes, dtype=jnp.int32)
    out = jax.vmap(run_kernel)(x[jnp.newaxis])
    np.testing.assert_array_equal(out, x[jnp.newaxis] + 1)

  def test_vmap_emit_pipeline(self):
    with config.use_emit_pipeline_primitive(True):
      def pipeline_body(step, x_ref, o_ref):
        del step  # Unused.
        o_ref[...] = x_ref[...] + 1

      @pl.kernel(
          out_type=jax.ShapeDtypeStruct((16 * 8, 128), jnp.int32),
          mesh=from_core_type(SCV),
      )
      def kernel(x_hbm_ref, o_hbm_ref):
        pltpu.emit_pipeline(
            pipeline_body,
            grid=(16,),
            in_specs=pl.BlockSpec((8, 128), lambda i: (i, 0)),
            out_specs=pl.BlockSpec((8, 128), lambda i: (i, 0)),
            _explicit_indices=True,
        )(x_hbm_ref, o_hbm_ref)

      x = jnp.arange(8 * 16 * 8 * 128, dtype=jnp.int32).reshape(8, 16 * 8, 128)
      out = jax.vmap(kernel)(x)
      np.testing.assert_array_equal(out, x + 1)

  def test_vmap_emit_pipeline_with_scratch(self):
    with config.use_emit_pipeline_primitive(True):
      @pl.kernel(
          out_type=jax.ShapeDtypeStruct((16 * 8, 128), jnp.int32),
          scratch_types=(pltpu.VMEM((8, 128), jnp.int32),),
          mesh=from_core_type(SCV),
      )
      def kernel(x_hbm_ref, o_hbm_ref, scratch_ref):
        assert x_hbm_ref.shape == (16 * 8, 128)
        assert scratch_ref.shape == (8, 128)  # used inside pipeline
        def pipeline_body(step, x_ref, o_ref):
          del step  # Unused.
          scratch_ref[...] = x_ref[...] + 1
          o_ref[...] = scratch_ref[...]
        pltpu.emit_pipeline(
            pipeline_body,
            grid=(16,),
            in_specs=pl.BlockSpec((8, 128), lambda i: (i, 0)),
            out_specs=pl.BlockSpec((8, 128), lambda i: (i, 0)),
            _explicit_indices=True,
        )(x_hbm_ref, o_hbm_ref)

      x = jnp.arange(8 * 16 * 8 * 128, dtype=jnp.int32).reshape(8, 16 * 8, 128)
      out = jax.vmap(kernel)(x)
      np.testing.assert_array_equal(out, x + 1)

  def test_vmap_emit_pipeline_unbatched_scalar_prefetch(self):
    with config.use_emit_pipeline_primitive(True):
      def pipeline_body(step, x_ref, o_ref):
        del step  # Unused.
        o_ref[...] = x_ref[...]

      s = jnp.array([4, 3, 2, 5, 3, 5, 2, 7], jnp.int32)
      s_hbm_ref = jax.new_ref(s)
      x = jnp.arange(2 * 8 * 8 * 128, dtype=jnp.int32).reshape((2, 8 * 8, 128))

      @pl.kernel(
          out_type=jax.ShapeDtypeStruct((8 * 8, 128), jnp.int32),
          scratch_types=(
              pltpu.SMEM(s.shape, s.dtype),
              pltpu.SemaphoreType.DMA(()),
          ),
          mesh=from_core_type(TC),
      )
      def kernel(x_hbm_ref, o_hbm_ref, s_smem_ref, dma_sem):
        pltpu.async_copy(s_hbm_ref, s_smem_ref, dma_sem).wait()
        pltpu.emit_pipeline(
            pipeline_body,
            grid=(8,),
            in_specs=pl.BlockSpec((8, 128), lambda i: (s_smem_ref[i], 0)),
            out_specs=pl.BlockSpec((8, 128), lambda i: (i, 0)),
            _explicit_indices=True,
        )(x_hbm_ref, o_hbm_ref)

      out = jax.vmap(kernel)(x)
      np.testing.assert_allclose(
          out, x.reshape((2, 8, 8, -1))[:, s].reshape(x.shape)
      )

  def test_vmap_emit_pipeline_batched_scalar_prefetch(self):
    with config.use_emit_pipeline_primitive(True):
      def pipeline_body(step, x_ref, o_ref):
        del step  # Unused.
        o_ref[...] = x_ref[...]

      def fn(s, x):
        @pl.kernel(
            out_type=jax.ShapeDtypeStruct((8 * 8, 128), jnp.int32),
            mesh=from_core_type(TC),
        )
        def kernel(s_smem_ref, x_hbm_ref, o_hbm_ref):
          pltpu.emit_pipeline(
              pipeline_body,
              grid=(8,),
              in_specs=pl.BlockSpec((8, 128), lambda i: (s_smem_ref[i], 0)),
              out_specs=pl.BlockSpec((8, 128), lambda i: (i, 0)),
              _explicit_indices=True,
          )(x_hbm_ref, o_hbm_ref)

        s_smem = pltpu.with_memory_space_constraint(s, pltpu.SMEM)
        return kernel(s_smem, x)

      s = jnp.array([
          [4, 3, 2, 5, 3, 5, 2, 7],
          [1, 2, 3, 4, 5, 6, 7, 0],
      ], jnp.int32)
      x = jnp.arange(2 * 8 * 8 * 128, dtype=jnp.int32).reshape((2, 8 * 8, 128))

      out = jax.jit(jax.vmap(fn, in_axes=(0, 0)))(s, x)
      expected = jnp.stack([
          x[0].reshape((8, 8, 128))[s[0]].reshape((8 * 8, 128)),
          x[1].reshape((8, 8, 128))[s[1]].reshape((8 * 8, 128)),
      ])
      np.testing.assert_allclose(out, expected)

  def test_remat_with_checkpoint(self):
    mesh = pltpu.TensorCoreMesh(axis_name="tc", num_cores=1)

    kernel_impl = pl.kernel(
        pltpu.sync_copy,
        mesh=mesh,
        out_type=jax.ShapeDtypeStruct((8, 128), jnp.float32),
    )

    # NOTE: ``mpmd_map`` does not yet have a general purpose jvp rule, so we
    # need to use ``custom_vjp`` to define one.
    @jax.custom_vjp
    def kernel(x):
      return kernel_impl(x)

    kernel.defvjp(lambda x: (kernel_impl(x), ()), lambda res, g: (g,))

    def f(x):
      def block(x):
        y = jax.ad_checkpoint.checkpoint_name(x * 2.0, name="y")
        return kernel(y)
      policy = jax.checkpoint_policies.save_only_these_names("y")
      return jax.remat(block, policy=policy)(x).sum()

    x = jnp.ones((8, 128), dtype=jnp.float32)
    np.testing.assert_array_equal(jax.grad(f)(x), jnp.full_like(x, 2.0))

  def test_passing_in_transformed_refs(self):
    mesh = pltpu.TensorCoreMesh(axis_name="tc", num_cores=1)
    x = jnp.arange(16 * 8 * 128, dtype=jnp.int32).reshape(16 * 8, 128)

    @pl.kernel(mesh=mesh)
    def kernel(x_ref):
      @functools.partial(
          pl.run_scoped, scratch_ref=pltpu.VMEM(x_ref.shape, x_ref.dtype)
      )
      def _(scratch_ref):
        pltpu.sync_copy(x_ref, scratch_ref)
        scratch_ref[...] += 1
        pltpu.sync_copy(scratch_ref, x_ref)

    @jax.jit
    def fn(x):
      x_ref = jax.new_ref(x)
      kernel(x_ref.reshape((-1, 128)))  # pyrefly: ignore[missing-attribute]
      return jax.freeze(x_ref)

    np.testing.assert_array_equal(fn(x), x + 1)

  def test_passing_in_transformed_refs_with_dynamic_values(self):
    mesh = pltpu.TensorCoreMesh(axis_name="tc", num_cores=1)
    x = jnp.arange(16 * 8 * 128, dtype=jnp.int32).reshape(16 * 8, 128)

    @pl.kernel(mesh=mesh)
    def kernel(x_ref):
      @functools.partial(
          pl.run_scoped, scratch_ref=pltpu.VMEM(x_ref.shape, x_ref.dtype)
      )
      def _(scratch_ref):
        pltpu.sync_copy(x_ref, scratch_ref)
        scratch_ref[...] += 1
        pltpu.sync_copy(scratch_ref, x_ref)

    @jax.jit
    def fn(x):
      x_ref = jax.new_ref(x)
      def body(i, _):
        kernel(x_ref.at[i])

      jax.lax.fori_loop(0, 16, body, None)
      return jax.freeze(x_ref)

    np.testing.assert_array_equal(fn(x)[0, ...], (x + 1)[0, ...])

  @parameterized.product(
      use_tc_tiling=(False, True), full_core_spec=(True, False),
      signalling_direction=("scs_to_tec", "tec_to_scs", "both"),
      subcores=(2, 16))
  def test_parallel_subkernels_semaphores(
      self, use_tc_tiling, full_core_spec, signalling_direction, subcores
  ):
    v_mesh = plsc.VectorSubcoreMesh(
        core_axis_name="s_core",
        subcore_axis_name="subcore",
        num_cores=self.sc_info.num_cores,
        num_subcores=min(self.sc_info.num_subcores, subcores),
    )
    s_mesh = plsc.ScalarSubcoreMesh(
        axis_name="s_core", num_cores=self.sc_info.num_cores
    )

    def vector_subcore_fn(_, tec_sem, scs_sem):
      device_id = ({"s_core": jax.lax.axis_index("s_core")} if full_core_spec
                   else None)
      if signalling_direction in ("tec_to_scs", "both"):
        pl.semaphore_signal(scs_sem, 1, device_id=device_id)
      if signalling_direction in ("scs_to_tec", "both"):
        pl.semaphore_wait(tec_sem, 1)

    def scalar_subcore_fn(_, tec_sem, scs_sem):
      if signalling_direction in ("scs_to_tec", "both"):
        for i in range(jax.lax.axis_size("subcore")):
          device_id = {"subcore": i}
          if full_core_spec:
            device_id |= {"s_core": jax.lax.axis_index("s_core")}
          pl.semaphore_signal(tec_sem, device_id=device_id)
      if signalling_direction in ("tec_to_scs", "both"):
        pl.semaphore_wait(scs_sem, jax.lax.axis_size("subcore"))

    def test_mpmd_map():
      jax.jit(
          pl.kernel(
              body=[vector_subcore_fn, scalar_subcore_fn],
              mesh=[v_mesh, s_mesh],
              out_type=jax.ShapeDtypeStruct([256], jnp.int32),
              compiler_params=pltpu.CompilerParams(
                  use_tc_tiling_on_sc=use_tc_tiling,
              ),
              scratch_types=[
                  # SCS -> TEC
                  pltpu.SemaphoreType.REGULAR(()) @ v_mesh,
                  # TEC -> SCS
                  pltpu.SemaphoreType.REGULAR(()) @ s_mesh,
              ],
          )
      )()

    jax.block_until_ready(test_mpmd_map())

  def test_copy_with_cross_core_signaling(self):
    v_mesh = plsc.VectorSubcoreMesh(
        core_axis_name="core", subcore_axis_name="subcore",
        num_cores=self.sc_info.num_cores,
        num_subcores=self.sc_info.num_subcores,
    )
    s_mesh = plsc.ScalarSubcoreMesh(
        axis_name="core", num_cores=self.sc_info.num_cores
    )
    num_cores = v_mesh.num_cores
    num_subcores = v_mesh.num_subcores
    x1 = jnp.arange(
        num_cores * num_subcores * 8 * 128, dtype=jnp.int32
    ).reshape(num_cores, num_subcores, 8, 128)
    x2 = jnp.arange(num_cores * 8 * 128, dtype=jnp.int32).reshape(
        num_cores, 8, 128
    )

    def _barrier(my_sem, scs_sem, tec_sem):
      num_cores = jax.lax.axis_size("core")
      num_subcores = jax.lax.axis_size("subcore")
      for i in range(num_cores):
        pl.semaphore_signal(scs_sem, device_id={"core": i})
        for j in range(num_subcores):
          pl.semaphore_signal(tec_sem, device_id={"core": i, "subcore": j})
      pl.semaphore_wait(my_sem, num_cores + num_cores * num_subcores)

    def vector_subcore_fn(x1_ref, x2_ref, o1_ref, o2_ref, tec_sem, scs_sem):
      del x2_ref, o2_ref
      num_cores = jax.lax.axis_size("core")
      _barrier(tec_sem, scs_sem, tec_sem)

      # Wait for scalar cores to tell us that we can start.
      pl.semaphore_wait(tec_sem, num_cores)

      # Copy from x1 to o1.
      i, j = jax.lax.axis_index("core"), jax.lax.axis_index("subcore")
      pltpu.sync_copy(x1_ref.at[i, j], o1_ref.at[i, j])

      # Tell scalar cores they can start
      for i in range(jax.lax.axis_size("core")):
        pl.semaphore_signal(scs_sem, device_id={"core": i})

      # Wait for scalar cores to tell us they are done.
      pl.semaphore_wait(tec_sem, num_cores)

    def scalar_subcore_fn(x1_ref, x2_ref, o1_ref, o2_ref, tec_sem, scs_sem):
      del x1_ref, o1_ref
      num_cores = jax.lax.axis_size("core")
      num_subcores = jax.lax.axis_size("subcore")

      _barrier(scs_sem, scs_sem, tec_sem)

      # Tell vector subcores to start.
      for i in range(num_cores):
        for j in range(num_subcores):
          pl.semaphore_signal(tec_sem, device_id={"core": i, "subcore": j})

      # Wait for vector subcores to tell us they are done.
      pl.semaphore_wait(scs_sem, num_cores * num_subcores)

      # Copy from x2 to o2.
      i = jax.lax.axis_index("core")
      pltpu.sync_copy(x2_ref.at[i], o2_ref.at[i])

      # Tell vector cores we are done.
      for i in range(num_cores):
        for j in range(num_subcores):
          pl.semaphore_signal(tec_sem, device_id={"core": i, "subcore": j})

    @jax.jit
    def f(x1, x2):
      return pl.kernel(
          body=[vector_subcore_fn, scalar_subcore_fn],
          mesh=[v_mesh, s_mesh],
          out_type=(jax.typeof(x1), jax.typeof(x2)),
          scratch_types=[
              # SCS -> TEC
              pltpu.SemaphoreType.REGULAR(()) @ v_mesh,
              # TEC -> SCS
              pltpu.SemaphoreType.REGULAR(()) @ s_mesh,
          ],
      )(x1, x2)

    o1, o2 = f(x1, x2)
    np.testing.assert_array_equal(o1, x1)
    np.testing.assert_array_equal(o2, x2)

  @parameterized.parameters([False, True])
  def test_scs_dma_to_vmem_shared(self, reverse):
    num_cores = self.sc_info.num_cores
    num_subcores = self.sc_info.num_subcores
    v_mesh = plsc.VectorSubcoreMesh(
        core_axis_name="s_core",
        subcore_axis_name="subcore",
        num_cores=num_cores,
        num_subcores=num_subcores,
    )
    s_mesh = plsc.ScalarSubcoreMesh(
        axis_name="s_core", num_cores=num_cores
    )
    shape = (num_cores, num_subcores, self.num_lanes)
    x = jnp.arange(math.prod(shape), dtype=jnp.int32).reshape(shape)
    scratch_shape = (num_subcores, self.num_lanes)

    def vector_subcore_fn(x_ref, out_ref, scratch_vmem_shd, dma_sem, tec_sem, scs_sem):
      core_id = jax.lax.axis_index("s_core")
      subcore_id = jax.lax.axis_index("subcore")
      if reverse:
        del out_ref, dma_sem, tec_sem
        pltpu.sync_copy(x_ref.at[core_id, subcore_id], scratch_vmem_shd.at[subcore_id])
        pl.semaphore_signal(scs_sem, device_id={"s_core": core_id})
      else:
        del x_ref, dma_sem, scs_sem
        pl.semaphore_wait(tec_sem, 1)
        pltpu.sync_copy(scratch_vmem_shd.at[subcore_id], out_ref.at[core_id, subcore_id])

    def scalar_subcore_fn(x_ref, out_ref, scratch_vmem_shd, dma_sem, tec_sem, scs_sem):
      core_id = jax.lax.axis_index("s_core")
      if reverse:
        del x_ref, tec_sem
        pl.semaphore_wait(scs_sem, num_subcores)
        pltpu.async_copy(scratch_vmem_shd, out_ref.at[core_id], dma_sem).wait()
      else:
        del out_ref, scs_sem
        pltpu.async_copy(x_ref.at[core_id], scratch_vmem_shd, dma_sem).wait()
        for i in range(num_subcores):
          pl.semaphore_signal(tec_sem, device_id={"s_core": core_id, "subcore": i})

    @jax.jit
    def f(x):
      return pl.kernel(
          body=[vector_subcore_fn, scalar_subcore_fn],
          mesh=[v_mesh, s_mesh],
          out_type=jax.ShapeDtypeStruct(shape, x.dtype),
          scratch_types=[
              pltpu.VMEM_SHARED(scratch_shape, x.dtype),
              pltpu.SemaphoreType.DMA(()) @ s_mesh,
              pltpu.SemaphoreType.REGULAR(()) @ v_mesh,
              pltpu.SemaphoreType.REGULAR(()) @ s_mesh,
          ],
      )(x)

    np.testing.assert_array_equal(f(x), x)

  def test_parallel_subkernels_semaphores_missing_subcore_axis(self):
    v_mesh = plsc.VectorSubcoreMesh(
        core_axis_name="s_core",
        subcore_axis_name="subcore",
        num_cores=self.sc_info.num_cores,
    )
    s_mesh = plsc.ScalarSubcoreMesh(
        axis_name="s_core", num_cores=self.sc_info.num_cores
    )

    def vector_subcore_fn(_, tec_sem):
      pl.semaphore_wait(tec_sem, 1)

    def scalar_subcore_fn(_, tec_sem):
      pl.semaphore_signal(
          tec_sem, device_id={"s_core": jax.lax.axis_index("s_core")})

    device_mesh = jax.make_mesh((jax.device_count(),), axis_names=("x",))

    @functools.partial(jax.shard_map, out_specs=None, check_vma=False)
    def test_mpmd_map():
      pl.kernel(
          body=[vector_subcore_fn, scalar_subcore_fn],
          mesh=[v_mesh, s_mesh],
          out_type=jax.ShapeDtypeStruct([8], jnp.int32),
          scratch_types=[pltpu.SemaphoreType.REGULAR(()) @ v_mesh],
      )()
    with self.assertRaisesRegex(
        ValueError,
        re.compile(
            r"When addressing SC_VECTOR_SUBCORE from SC_SCALAR_SUBCORE and"
            r" specifying .* the following axes are missing from the mesh:"
            r" \{'subcore'\}",
            re.IGNORECASE,
        ),
    ):
      with jax.sharding.set_mesh(device_mesh):
        test_mpmd_map()

  def test_mpmd_map_semaphore_mesh_enforcement(self):
    v_mesh = plsc.VectorSubcoreMesh(
        core_axis_name="s_core", subcore_axis_name="subcore", num_cores=1,
        num_subcores=1)
    s_mesh = plsc.ScalarSubcoreMesh(axis_name="s_core", num_cores=1)

    dummy_fn = lambda *_: None

    # Case 1: MPMD with 1 mesh and semaphore WITHOUT mesh should PASS
    pl.kernel(
        body=[dummy_fn],
        mesh=[v_mesh],
        out_type=jax.ShapeDtypeStruct([self.num_lanes], jnp.int32),
        scratch_types=[pltpu.SemaphoreType.REGULAR(())],
    )()

    # Case 2: MPMD with 2 meshes and semaphore WITHOUT mesh should FAIL
    with self.assertRaisesRegex(
        NotImplementedError,
        r"MPMD map with more than one mesh requires scratch_type to have",
    ):
      pl.kernel(
          body=[dummy_fn, dummy_fn],
          mesh=[v_mesh, s_mesh],
          out_type=jax.ShapeDtypeStruct([self.num_lanes], jnp.int32),
          scratch_types=[pltpu.SemaphoreType.REGULAR(())],
      )()

  @parameterized.named_parameters(
      ("bulk_wait_read", False, "wait_read"),
      ("individual_wait_read", True, "wait_read"),
      ("clean_hbm_retirement_wait", False, "wait"),
      ("clean_hbm_retirement_wait_write", False, "wait_write"),
      ("individual_src_sem_and_retirement", True, "wait"),
  )
  def test_async_copy_push_stream_modes(self, use_src_sem, wait_method):
    v_mesh = plsc.VectorSubcoreMesh(
        core_axis_name="c", subcore_axis_name="s", num_cores=1, num_subcores=1
    )
    x = jnp.arange(self.num_lanes, dtype=jnp.int32)

    @pl.kernel(
        mesh=v_mesh,
        out_type=jax.ShapeDtypeStruct(x.shape, x.dtype),
        scratch_types=[
            pltpu.VMEM.like(x),
            pltpu.SemaphoreType.DMA(()) @ v_mesh,
        ],
    )
    def kernel(x_ref, out_ref, vmem_ref, dma_sem):
      pltpu.async_copy(x_ref, vmem_ref, dma_sem).wait()
      src_sem = dma_sem if use_src_sem else None
      copy = pltpu.async_copy(vmem_ref, out_ref, sem=None, src_sem=src_sem)
      getattr(copy, wait_method)()
      if use_src_sem:
        # Verify that dma_sem was properly drained back to 0 by reusing it.
        vmem_ref[...] = vmem_ref[...] + 1
        c2 = pltpu.async_copy(vmem_ref, out_ref, sem=None, src_sem=dma_sem)
        getattr(c2, wait_method)()

    expected = x + 1 if use_src_sem else x
    np.testing.assert_array_equal(kernel(x), expected)

  @parameterized.named_parameters(
      ("individual_wait", True, "wait"),
      ("individual_wait_write", True, "wait_write"),
      ("bulk_wait", False, "wait"),
      ("bulk_wait_write", False, "wait_write"),
  )
  def test_async_copy_pull_stream_modes(self, use_dst_sem, wait_method):
    v_mesh = plsc.VectorSubcoreMesh(
        core_axis_name="c", subcore_axis_name="s", num_cores=1, num_subcores=1
    )
    x = jnp.arange(self.num_lanes, dtype=jnp.int32)

    @pl.kernel(
        mesh=v_mesh,
        out_type=jax.ShapeDtypeStruct(x.shape, x.dtype),
        scratch_types=[
            pltpu.VMEM(x.shape, x.dtype),
            pltpu.SemaphoreType.DMA(()) @ v_mesh,
        ],
    )
    def kernel(x_ref, out_ref, vmem_ref, dma_sem):
      sem = dma_sem if use_dst_sem else None
      copy = pltpu.async_copy(x_ref, vmem_ref, sem=sem)
      getattr(copy, wait_method)()
      pltpu.async_copy(vmem_ref, out_ref, sem=None).wait()

    np.testing.assert_array_equal(kernel(x), x)

  @parameterized.named_parameters(
      ("individual_wait", True, "wait"),
      ("individual_wait_write", True, "wait_write"),
      ("bulk_wait", False, "wait"),
      ("bulk_wait_write", False, "wait_write"),
  )
  def test_async_copy_scs_vmem_shared_to_smem_stream(
      self, use_dst_sem, wait_method
  ):
    s_mesh = plsc.ScalarSubcoreMesh(axis_name="c", num_cores=1)
    shape = (32,)
    x = jnp.arange(32, dtype=jnp.int32)

    @pl.kernel(
        mesh=s_mesh,
        out_type=jax.ShapeDtypeStruct(shape, x.dtype),
        scratch_types=[
            pltpu.VMEM_SHARED(shape, x.dtype),
            pltpu.SMEM(shape, x.dtype),
            pltpu.SemaphoreType.DMA(()) @ s_mesh,
        ],
    )
    def kernel(x_ref, out_ref, vmem_shd_ref, smem_ref, dma_sem):
      pltpu.async_copy(x_ref, vmem_shd_ref, dma_sem).wait()
      sem = dma_sem if use_dst_sem else None
      copy = pltpu.async_copy(vmem_shd_ref, smem_ref, sem=sem)
      getattr(copy, wait_method)()
      # Reuses `dma_sem` (verifying it was drained when `use_dst_sem=True`).
      pltpu.async_copy(smem_ref, out_ref, dma_sem).wait()

    np.testing.assert_array_equal(kernel(x), x)

  def test_async_copy_error_indirect_sem_none(self):
    x = jnp.zeros((self.num_lanes,), dtype=jnp.int32)

    @pl.kernel(
        mesh=plsc.VectorSubcoreMesh(core_axis_name="c", subcore_axis_name="s",
                                    num_cores=1, num_subcores=1),
        out_type=jax.ShapeDtypeStruct(x.shape, x.dtype),
        scratch_types=[
            pltpu.VMEM(x.shape, x.dtype),
            pltpu.HBM(x.shape, x.dtype),
        ],
    )
    def body(_, out_ref, src_ref, dst_ref):
      del out_ref
      pltpu.async_copy(
          src_ref, dst_ref.at[jnp.arange(src_ref.shape[0])], sem=None
      )

    with self.assertRaisesRegex(
        NotImplementedError, "not yet implemented for scatters/gathers"
    ):
      body(x)

  def test_async_copy_error_scs_non_stream_sem_none(self):
    x = jnp.zeros((self.num_lanes,), dtype=jnp.int32)

    @pl.kernel(
        mesh=plsc.ScalarSubcoreMesh(axis_name="c", num_cores=1),
        out_type=jax.ShapeDtypeStruct(x.shape, x.dtype),
        scratch_types=[
            pltpu.VMEM_SHARED(x.shape, x.dtype),
            pltpu.HBM(x.shape, x.dtype),
        ],
    )
    def body(_, out_ref, src_ref, dst_ref):
      del out_ref
      pltpu.async_copy(src_ref, dst_ref, sem=None)

    with self.assertRaisesRegex(
        jax.errors.JaxRuntimeError,
        "DMA transfers require target sflag to be specified",
    ):
      body(x)

  def test_async_copy_error_tc_sem_none(self):
    x = jnp.zeros((self.num_lanes,), dtype=jnp.int32)

    @pl.kernel(
        mesh=pltpu.TensorCoreMesh(axis_name="c", num_cores=1),
        out_type=jax.ShapeDtypeStruct(x.shape, x.dtype),
        scratch_types=[
            pltpu.VMEM(x.shape, x.dtype),
            pltpu.HBM(x.shape, x.dtype),
        ],
    )
    def body(_, out_ref, src_ref, dst_ref):
      del out_ref
      pltpu.async_copy(src_ref, dst_ref, sem=None)

    with self.assertRaisesRegex(
        NotImplementedError, "DMA semaphore cannot be None on TensorCore"
    ):
      body(x)

  @parameterized.product(
      is_wait_read=[True, False],
      spaces=[(pltpu.HBM, pltpu.VMEM), (pltpu.VMEM_SHARED, pltpu.SMEM)],
  )
  def test_async_copy_error_sc_vector_subcore_pull_stream(
      self, is_wait_read, spaces
  ):
    src_space, dst_space = spaces
    mesh = plsc.VectorSubcoreMesh(
        core_axis_name="c", subcore_axis_name="s", num_cores=1, num_subcores=1
    )
    x = jnp.zeros((self.num_lanes,), dtype=jnp.int32)

    @pl.kernel(
        mesh=mesh,
        out_type=jax.ShapeDtypeStruct(x.shape, x.dtype),
        scratch_types=[
            src_space.like(x),
            dst_space.like(x),
            pltpu.SemaphoreType.DMA(()) @ mesh,
        ],
    )
    def body(_, out_ref, src_ref, dst_ref, sem):
      del out_ref
      if is_wait_read:
        pltpu.make_async_copy(src_ref, dst_ref).wait_read()
      else:
        pltpu.async_copy(src_ref, dst_ref, src_sem=sem)

    with self.assertRaisesRegex(ValueError, "only supported for push streams"):
      body(x)

  @parameterized.product(
      is_wait_read=[True, False],
      spaces=[(pltpu.SMEM, pltpu.SMEM), (pltpu.VMEM_SHARED, pltpu.SMEM)],
  )
  def test_async_copy_error_sc_scalar_subcore_non_stream(
      self, is_wait_read, spaces
  ):
    src_space, dst_space = spaces
    mesh = plsc.ScalarSubcoreMesh(axis_name="c", num_cores=1)
    x = jnp.zeros((self.num_lanes,), dtype=jnp.int32)

    @pl.kernel(
        mesh=mesh,
        out_type=jax.ShapeDtypeStruct(x.shape, x.dtype),
        scratch_types=[
            src_space.like(x),
            dst_space.like(x),
            pltpu.SemaphoreType.DMA(()) @ mesh,
        ],
    )
    def body(_, out_ref, src_ref, dst_ref, sem):
      del out_ref
      if is_wait_read:
        pltpu.make_async_copy(src_ref, dst_ref).wait_read()
      else:
        pltpu.async_copy(src_ref, dst_ref, src_sem=sem)

    with self.assertRaisesRegex(ValueError, "only supported for push streams"):
      body(x)

  def test_async_copy_error_indirect_gather_wait_read(self):
    mesh = plsc.VectorSubcoreMesh(
        core_axis_name="c", subcore_axis_name="s", num_cores=1, num_subcores=1
    )
    x = jnp.zeros((self.num_lanes,), dtype=jnp.int32)

    @pl.kernel(
        mesh=mesh,
        out_type=jax.ShapeDtypeStruct(x.shape, x.dtype),
        scratch_types=[
            pltpu.VMEM.like(x),
            pltpu.HBM.like(x),
            pltpu.SemaphoreType.DMA(()) @ mesh,
        ],
    )
    def body(_, out_ref, vmem_ref, hbm_ref, sem):
      del out_ref
      indices = jnp.arange(x.shape[0])
      pltpu.make_async_copy(hbm_ref.at[indices], vmem_ref, sem).wait_read()

    with self.assertRaisesRegex(
        ValueError, "only supported for scatters, not gathers"
    ):
      body(x)

  def test_async_copy_error_indirect_src_sem(self):
    mesh = plsc.VectorSubcoreMesh(
        core_axis_name="c", subcore_axis_name="s", num_cores=1, num_subcores=1
    )
    x = jnp.zeros((self.num_lanes,), dtype=jnp.int32)

    @pl.kernel(
        mesh=mesh,
        out_type=jax.ShapeDtypeStruct(x.shape, x.dtype),
        scratch_types=[
            pltpu.VMEM.like(x),
            pltpu.HBM.like(x),
            pltpu.SemaphoreType.DMA(()) @ mesh,
        ],
    )
    def body(_, out_ref, vmem_ref, hbm_ref, sem):
      del out_ref
      indices = jnp.arange(x.shape[0])
      pltpu.async_copy(vmem_ref, hbm_ref.at[indices], sem=sem, src_sem=sem)

    with self.assertRaisesRegex(
        NotImplementedError, "not yet implemented for scatters/gathers"
    ):
      body(x)

  def test_async_copy_scatter_wait_read(self):
    mesh = plsc.VectorSubcoreMesh(
        core_axis_name="c", subcore_axis_name="s", num_cores=1, num_subcores=1
    )
    x = jnp.arange(self.num_lanes, dtype=jnp.int32)
    indices = jax.random.permutation(jax.random.key(42), self.num_lanes)

    @pl.kernel(
        mesh=mesh,
        out_type=jax.ShapeDtypeStruct(x.shape, x.dtype),
        scratch_types=[
            pltpu.VMEM.like(x),
            pltpu.VMEM.like(indices),
            pltpu.SemaphoreType.DMA(()) @ mesh,
        ],
    )
    def kernel(x_ref, indices_ref, out_ref, vmem_ref, indices_vmem_ref, sem):
      pltpu.async_copy(x_ref, vmem_ref, sem).wait()
      pltpu.async_copy(indices_ref, indices_vmem_ref, sem).wait()
      # A scatter's semaphore tracks the read of the local source, so this is
      # the point at which `vmem_ref` may be reused. The write to `out_ref` is
      # retired by the fence at kernel exit.
      pltpu.async_copy(
          vmem_ref, out_ref.at[indices_vmem_ref[...]], sem
      ).wait_read()

    np.testing.assert_array_equal(
        kernel(x, indices), jnp.zeros_like(x).at[indices].set(x)
    )

  @parameterized.named_parameters(
      ("wait_read", True, "`wait_read`"),
      ("src_sem", False, "Source semaphore \\(`src_sem`\\)"),
  )
  def test_async_copy_error_tc_local(self, is_wait_read, error_prefix):
    mesh = pltpu.TensorCoreMesh(axis_name="c", num_cores=1)
    x = jnp.zeros((self.num_lanes,), dtype=jnp.int32)

    @pl.kernel(
        mesh=mesh,
        out_type=jax.ShapeDtypeStruct(x.shape, x.dtype),
        scratch_types=[
            pltpu.VMEM.like(x),
            pltpu.HBM.like(x),
            pltpu.SemaphoreType.DMA(()) @ mesh,
        ],
    )
    def body(_, out_ref, src_ref, dst_ref, sem):
      del out_ref
      if is_wait_read:
        pltpu.make_async_copy(src_ref, dst_ref, sem=sem).wait_read()
      else:
        pltpu.async_copy(src_ref, dst_ref, sem=sem, src_sem=sem)

    with self.assertRaisesRegex(
        NotImplementedError,
        f"{error_prefix} on a local copy without device_id is not implemented"
        " on TensorCore",
    ):
      body(x)

  def test_async_copy_error_remote_dst_sem_none(self):
    mesh = plsc.VectorSubcoreMesh(
        core_axis_name="c", subcore_axis_name="s", num_cores=1, num_subcores=1
    )
    x = jnp.zeros((self.num_lanes,), dtype=jnp.int32)

    @pl.kernel(
        mesh=mesh,
        out_type=jax.ShapeDtypeStruct(x.shape, x.dtype),
        scratch_types=[
            pltpu.VMEM(x.shape, x.dtype),
            pltpu.HBM(x.shape, x.dtype),
            pltpu.SemaphoreType.DMA(()) @ mesh,
        ],
    )
    def body(_, out_ref, src_ref, dst_ref, sem):
      del out_ref
      pltpu.make_async_remote_copy(
          src_ref, dst_ref, send_sem=sem, recv_sem=None,
          device_id={"c": 0, "s": 0},
      )

    with self.assertRaisesRegex(
        ValueError,
        "Both `src_sem` and `dst_sem` .* must be set when `device_id` is set",
    ):
      body(x)

  def test_scalar_to_vector_subcore_remote_copy_prefetch(self):
    v_mesh = plsc.VectorSubcoreMesh(
        core_axis_name="s_core",
        subcore_axis_name="subcore",
        num_cores=1,
        num_subcores=1,
    )
    s_mesh = plsc.ScalarSubcoreMesh(axis_name="s_core", num_cores=1)
    shape = (1, 1, self.num_lanes)
    x = jnp.arange(self.num_lanes, dtype=jnp.int32).reshape(shape)

    def scalar_fn(x_ref, out_ref, vmem_shd_ref, s_sem, v_sem):
      del out_ref
      c = pltpu.make_async_remote_copy(
          x_ref.at[0, 0],
          vmem_shd_ref,
          s_sem,
          v_sem,
          device_id={"s_core": 0, "subcore": 0},
      )
      c.start()
      c.wait_send()

    def vector_fn(x_ref, out_ref, vmem_shd_ref, s_sem, v_sem):
      c = pltpu.make_async_remote_copy(
          x_ref.at[0, 0],
          vmem_shd_ref,
          s_sem,
          v_sem,
          device_id={"s_core": 0, "subcore": 0},
      )
      c.wait_recv()
      pltpu.async_copy(vmem_shd_ref, out_ref.at[0, 0], v_sem).wait()

    out = pl.kernel(
        body=[scalar_fn, vector_fn],
        mesh=[s_mesh, v_mesh],
        out_type=jax.ShapeDtypeStruct(shape, x.dtype),
        scratch_types=[
            pltpu.VMEM_SHARED((self.num_lanes,), x.dtype),
            pltpu.SemaphoreType.DMA(()) @ s_mesh,
            pltpu.SemaphoreType.DMA(()) @ v_mesh,
        ],
    )(x)
    np.testing.assert_array_equal(out, x)

  def test_push_stream_warning_and_sem_none(self):
    v_mesh = plsc.VectorSubcoreMesh(
        core_axis_name="c", subcore_axis_name="s", num_cores=1, num_subcores=1
    )
    shape = (1, 1, self.num_lanes)
    x = jnp.arange(math.prod(shape), dtype=jnp.int32).reshape(shape)

    @pl.kernel(
          mesh=v_mesh,
          out_type=jax.ShapeDtypeStruct(shape, x.dtype),
          scratch_types=[
              pltpu.VMEM((self.num_lanes,), x.dtype),
              pltpu.SemaphoreType.DMA(()) @ v_mesh,
          ],
    )
    def body_warns(in_ref, out_ref, vmem_ref, dma_sem):
      del in_ref
      pltpu.async_copy(vmem_ref, out_ref.at[0, 0], sem=dma_sem).wait()

    with self.assertWarnsRegex(
        plsc.SparseCorePushStreamWarning,
        "Destination semaphore is ignored for push streams",
    ):
      body_warns(x)

    @pl.kernel(
          mesh=v_mesh,
          out_type=jax.ShapeDtypeStruct(shape, x.dtype),
          scratch_types=[pltpu.VMEM((self.num_lanes,), x.dtype)],
    )
    def body_no_warn(in_ref, out_ref, vmem_ref):
      del in_ref
      pltpu.async_copy(vmem_ref, out_ref.at[0, 0], sem=None).wait()

    with warnings.catch_warnings(record=True) as record:
      warnings.simplefilter("always", plsc.SparseCorePushStreamWarning)
      body_no_warn(x)

    push_warnings = [
        w
        for w in record
        if issubclass(w.category, plsc.SparseCorePushStreamWarning)
    ]
    self.assertEmpty(push_warnings)

  def test_cross_subcore_handover_race(self):
    # Stress-test SparseCore producer-consumer handoffs between vector
    # subcores and the scalar subcore. Waiting on a push stream without a
    # destination semaphore waits for all HBM writes to retire, so the data is
    # visible to the consumer before `scs_sem` is signaled.
    num_iters = 50000
    num_cores = self.sc_info.num_cores
    tile_size = 128
    v_mesh = plsc.VectorSubcoreMesh(
        core_axis_name="s_core",
        subcore_axis_name="subcore",
        num_cores=num_cores,
        num_subcores=2,
    )
    s_mesh = plsc.ScalarSubcoreMesh(
        axis_name="s_core", num_cores=num_cores
    )
    slot_shape = (num_cores, 64, tile_size)
    SDS = jax.ShapeDtypeStruct

    def vector_subcore_fn(out_ref, hbm, s_dma, tec_sem, scs_sem):
      del out_ref, s_dma
      core_id = jax.lax.axis_index("s_core")
      subcore_id = jax.lax.axis_index("subcore")
      vmem_buf = jax.empty_ref(SDS((tile_size,), jnp.float32), pltpu.VMEM)

      pl.semaphore_signal(
          tec_sem.at[subcore_id],
          device_id={"s_core": core_id, "subcore": subcore_id}
      )

      @pl.loop(0, num_iters)
      def _(it):
        slot = it % 64
        tag_scale = jnp.where(subcore_id == 0, 10.0, 20.0)
        tag_val = jnp.float32((it + 1) * tag_scale)
        vmem_buf[pl.ds(0, tile_size)] = jnp.full((tile_size,), tag_val)

        pl.semaphore_wait(tec_sem.at[subcore_id], 1)
        pltpu.sync_copy(vmem_buf, hbm.at[subcore_id, core_id, slot])
        pl.semaphore_signal(
            scs_sem.at[subcore_id], device_id={"s_core": core_id}
        )

    def scalar_subcore_fn(out_ref, hbm, s_dma, tec_sem, scs_sem):
      core_id = jax.lax.axis_index("s_core")
      smem = jax.empty_ref(SDS((2, tile_size), jnp.float32), pltpu.SMEM)
      errs = jax.empty_ref(SDS((8,), jnp.int32), pltpu.SMEM)
      errs[0] = 0

      @pl.loop(0, num_iters)
      def _(it):
        slot = it % 64
        for i in range(2):
          pl.semaphore_wait(scs_sem.at[i], 1)

        for i in range(2):
          pltpu.async_copy(hbm.at[i, core_id, slot], smem.at[i], s_dma.at[i])
        for i in range(2):
          pltpu.make_async_copy(
              hbm.at[i, core_id, slot], smem.at[i], s_dma.at[i]
          ).wait()

        bad0 = jnp.abs(smem[0, 0] - jnp.float32((it + 1) * 10.0)) > 0.1
        bad1 = jnp.abs(smem[1, 0] - jnp.float32((it + 1) * 20.0)) > 0.1
        errs[0] = errs[0] + jnp.where(bad0 | bad1, 1, 0)

        @pl.when(it + 1 < num_iters)
        def _():
          for i in range(2):
            pl.semaphore_signal(
                tec_sem.at[i], device_id={"s_core": core_id, "subcore": i}
            )

      pltpu.sync_copy(errs, out_ref.at[core_id])

    @jax.jit
    def run():
      return pl.kernel(
          body=[vector_subcore_fn, scalar_subcore_fn],
          mesh=[v_mesh, s_mesh],
          out_type=SDS((num_cores, 8), jnp.int32),
          scratch_types=[
              pltpu.HBM((2,) + slot_shape, jnp.float32),
              pltpu.SemaphoreType.DMA((2,)) @ s_mesh,
              pltpu.SemaphoreType.REGULAR((2,)) @ v_mesh,
              pltpu.SemaphoreType.REGULAR((2,)) @ s_mesh,
          ],
      )()

    mismatches = np.array(run())
    total_mismatches = int(np.sum(mismatches[:, 0]))
    np.testing.assert_equal(total_mismatches, 0)

  def test_scv_unqualified_semaphore_output(self):
    scv_mesh = from_core_type(SCV)
    x = jnp.arange(self.num_lanes, dtype=jnp.int32)

    @jax.jit
    def run(x):
      @pl.kernel(mesh=scv_mesh, out_type=pltpu.SemaphoreType.REGULAR(()))
      def produce_sem(sem_ref):
        pl.semaphore_signal(sem_ref, 1)

      sem_ref = jax.new_ref(produce_sem(), memory_space=pltpu.SEMAPHORE)

      @pl.kernel(
          mesh=scv_mesh,
          out_type=jax.ShapeDtypeStruct(x.shape, x.dtype),
          scratch_types=[pltpu.VMEM.like(x)],
      )
      def consume_sem(x_ref, semaphore_ref, out_ref, vmem_ref):
        pl.semaphore_wait(semaphore_ref, 1)
        pltpu.sync_copy(x_ref, vmem_ref)
        vmem_ref[...] += 1
        pltpu.sync_copy(vmem_ref, out_ref)

      return consume_sem(x, sem_ref)

    np.testing.assert_array_equal(run(x), x + 1)


@dataclasses.dataclass(frozen=True)
class WeirdTuple:
  x0: jax.Array
  x1: jax.Array


@dataclasses.dataclass(frozen=True)
class WeirdTupleTy(hijax.HiType):
  x0_aval: jax_core.ShapedArray
  x1_aval: jax_core.ShapedArray

  @property
  def shape(self) -> tuple[int, ...]:
    return self.x0_aval.shape

  @property
  def dtype(self) -> jnp.dtype:
    return self.x0_aval.dtype

  def lo_ty(self) -> list[jax_core.AbstractValue]:
    return [self.x0_aval, self.x1_aval]

  def lower_val(self, hi_val: WeirdTuple) -> list[jax.Array]:
    assert isinstance(hi_val, WeirdTuple), f"Expected WeirdTuple, got {type(hi_val)}"
    return [hi_val.x0, hi_val.x1]

  def raise_val(self, *lo_vals) -> WeirdTuple:
    x0, x1 = lo_vals
    return WeirdTuple(x0, x1)

  def get_ref_aval(self):
    from jax._src import state

    return state.AbstractRef(
        self, memory_space=self.memory_space  # pyrefly: ignore[missing-attribute]
    )

  def dma_start(
      self,
      src_ref,
      dst_ref,
      src_sem,
      dst_sem,
      device_id,
      device_id_type,
      priority,
      add,
  ) -> None:
    assert device_id is None
    assert src_sem is None
    src_x0_ref = src_ref._refs.x0
    src_x1_ref = src_ref._refs.x1
    dst_x0_ref = dst_ref._refs.x0
    dst_x1_ref = dst_ref._refs.x1

    desc_x0 = pltpu.make_async_copy(src_x0_ref, dst_x0_ref, dst_sem)
    desc_x0.start(priority=priority, add=add)

    desc_x1 = pltpu.make_async_copy(src_x1_ref, dst_x1_ref, dst_sem)
    desc_x1.start(priority=priority, add=add)

  def dma_wait(
      self, src_ref, dst_ref, src_sem, dst_sem, device_id, device_id_type
  ):
    assert device_id is None
    assert src_sem is None

    src_x0_ref = src_ref._refs.x0
    src_x1_ref = src_ref._refs.x1
    dst_x0_ref = dst_ref._refs.x0
    dst_x1_ref = dst_ref._refs.x1

    desc_x0 = pltpu.make_async_copy(src_x0_ref, dst_x0_ref, dst_sem)
    desc_x0.wait()

    desc_x1 = pltpu.make_async_copy(src_x1_ref, dst_x1_ref, dst_sem)
    desc_x1.wait()

hijax.register_hitype(
    WeirdTuple, lambda t: WeirdTupleTy(jax.typeof(t.x0), jax.typeof(t.x1))
)

unpack_p = jax_core.Primitive("unpack")
unpack = unpack_p.bind
unpack_p.multiple_results = True
unpack_p.is_high = lambda *_: True
unpack_p.def_abstract_eval(lambda x: [x.x0_aval, x.x1_aval])
unpack_p.to_lojax = lambda x: [x.x0, x.x1]

pack_p = jax_core.Primitive("pack")
pack = pack_p.bind
pack_p.is_high = lambda *_: True
pack_p.def_abstract_eval(lambda x0, x1: WeirdTupleTy(x0, x1))
pack_p.to_lojax = lambda x0, x1: WeirdTuple(x0, x1)


# TODO(rdyro): A temporary workaround to avoid flakiness.
@jtu.thread_unsafe_test_class()
class MpmdHijaxTest(jtu.JaxTestCase):

  def setUp(self):
    if not jtu.is_device_tpu():
      self.skipTest("Only works on TPU.")
    super().setUp()
    self.enter_context(
        jtu.ignore_warning(category=plsc.SparseCorePushStreamWarning)
    )

  def test_pass_weird_tuple_into_mpmd_map(self):
    xt = WeirdTuple(
        x0=jnp.ones((8, 8), dtype=jnp.int32),
        x1=jnp.zeros((8,), dtype=jnp.int32),
    )

    def kernel(xt_ref, ot_ref, xt_vmem_ref, ot_vmem_ref):
      pltpu.sync_copy(xt_ref, xt_vmem_ref)
      ot_vmem_ref[...] = xt_vmem_ref[...]
      pltpu.sync_copy(ot_vmem_ref, ot_ref)

    mesh = pltpu.TensorCoreMesh(axis_name="tc_core", num_cores=1)

    ot = pl.kernel(
        body=kernel,
        mesh=mesh,
        out_type=jax.typeof(xt),
        scratch_types=(
            pltpu.VMEM.like(WeirdTupleTy(jax.typeof(xt.x0), jax.typeof(xt.x1))),
            pltpu.VMEM.like(WeirdTupleTy(jax.typeof(xt.x0), jax.typeof(xt.x1))),
        ),
    )(xt)

    self.assertArraysEqual(ot.x0, xt.x0)
    self.assertArraysEqual(ot.x1, xt.x1)

  def test_mpmd_map_hijax_input_output_aliasing(self):
    xt = WeirdTuple(
        x0=jnp.ones((8, 8), dtype=jnp.int32),
        x1=jnp.zeros((8,), dtype=jnp.int32),
    )
    mesh = pltpu.TensorCoreMesh(axis_name="tc_core", num_cores=1)

    def kernel(xt_ref_inner, scratch_vmem_ref):
      pltpu.sync_copy(xt_ref_inner, scratch_vmem_ref)
      x0, x1 = unpack(scratch_vmem_ref[...])
      scratch_vmem_ref[...] = pack(x0 + 1, x1)
      pltpu.sync_copy(scratch_vmem_ref, xt_ref_inner)

    @jax.jit
    def f(xt):
      xt_ref = jax.new_ref(xt)
      pl.kernel(
          body=kernel,
          mesh=mesh,
          scratch_types=(pltpu.VMEM.like(jax.typeof(xt)),),
      )(xt_ref)
      return jax.freeze(xt_ref)

    x1 = f(xt)
    self.assertArraysEqual(x1.x0, xt.x0 + 1)
    self.assertArraysEqual(x1.x1, xt.x1)

  def test_parallel_subkernels_hijax(self):
    if pltpu.get_tpu_info().sparse_core is None:
      self.skipTest("Test needs a TPU with a sparse core")
    xt = WeirdTuple(
        x0=jnp.ones((8, 128), dtype=jnp.int32),
        x1=jnp.zeros((8,), dtype=jnp.int32),
    )
    v_mesh = plsc.VectorSubcoreMesh(
        core_axis_name="s_core",
        subcore_axis_name="subcore",
        num_cores=1,
        num_subcores=1,
    )
    s_mesh = plsc.ScalarSubcoreMesh(
        axis_name="s_core",
        num_cores=1,
    )

    def scalar_subcore_fn(x_ref, os_ref, ov_ref):
      del ov_ref
      pltpu.sync_copy(x_ref, os_ref)

    def vector_subcore_fn(x_ref, os_ref, ov_ref):
      del os_ref
      pltpu.sync_copy(x_ref, ov_ref)

    ot_s, ot_v = pl.kernel(
        body=[vector_subcore_fn, scalar_subcore_fn],
        mesh=[v_mesh, s_mesh],
        out_type=[jax.typeof(xt), jax.typeof(xt)],
    )(xt)
    self.assertArraysEqual(ot_s.x0, xt.x0)
    self.assertArraysEqual(ot_s.x1, xt.x1)
    self.assertArraysEqual(ot_v.x0, xt.x0)
    self.assertArraysEqual(ot_v.x1, xt.x1)

  def test_closed_over_hijax_refs(self):
    xt = WeirdTuple(
        x0=jnp.ones((8, 8), dtype=jnp.int32),
        x1=jnp.zeros((8,), dtype=jnp.int32),
    )
    mesh = pltpu.TensorCoreMesh(axis_name="tc_core", num_cores=1)

    @jax.jit
    def f(xt_in):
      xt_ref = jax.new_ref(xt_in)
      ot_ref = jax.empty_ref(jax.typeof(xt_in))

      def kernel(xt_vmem_ref, ot_vmem_ref):
        pltpu.sync_copy(xt_ref, xt_vmem_ref)
        ot_vmem_ref[...] = xt_vmem_ref[...]
        pltpu.sync_copy(ot_vmem_ref, ot_ref)

      pl.kernel(
          body=kernel,
          mesh=mesh,
          scratch_types=(
              pltpu.VMEM.like(
                  WeirdTupleTy(jax.typeof(xt.x0), jax.typeof(xt.x1))
              ),
              pltpu.VMEM.like(
                  WeirdTupleTy(jax.typeof(xt.x0), jax.typeof(xt.x1))
              ),
          ),
      )()
      return jax.freeze(ot_ref)

    ot = f(xt)
    self.assertArraysEqual(ot.x0, xt.x0)
    self.assertArraysEqual(ot.x1, xt.x1)

  @parameterized.parameters(True, False)
  @jtu.with_explicit_mesh((2,), "x")
  def test_mpmd_map_shard_map_unreduced(self, check_vma, mesh):
    x_np = np.arange(8 * 128, dtype=np.float32).reshape(8, 128)
    acc = jax.device_put(x_np, jax.P(unreduced={"x"}))

    @jax.jit
    @jax.shard_map(mesh=mesh, out_specs=jax.P(unreduced={"x"}))
    def f(acc):
      with config._check_vma(check_vma):
        @pl.kernel(
            out_type=jax.typeof(acc),
            mesh=pltpu.TensorCoreMesh(axis_name="tc_core", num_cores=1),
            scratch_types=(pltpu.VMEM(acc.shape, acc.dtype),),
        )
        def add_one_kernel(in_ref, out_ref, vmem_ref):
          pltpu.sync_copy(in_ref, vmem_ref)
          vmem_ref[...] = vmem_ref[...] + 1.0
          pltpu.sync_copy(vmem_ref, out_ref)

        return add_one_kernel(acc)

    out = f(acc)
    self.assertEqual(out.sharding.spec, jax.P(None, None, unreduced={"x"}))
    self.assertArraysEqual(jax.reshard(out, jax.P()), x_np + 2.0)


# TODO(rdyro): A temporary workaround to avoid flakiness.
@jtu.thread_unsafe_test_class()
class MpmdPhysicalizeTest(jtu.JaxTestCase):

  def setUp(self):
    if not jtu.is_device_tpu():
      self.skipTest("Only works on TPU.")
    super().setUp()

  def test_mpmd_map_physicalize(self):

    @dataclasses.dataclass(frozen=True)
    class SimpleFusionDType(fusible_dtype.FusionDType):

      def __str__(self):
        return "simple_fusion_dtype"

      def abstract_unpack(self, x):
        if isinstance(x, jax_core.ShapedArray):
          return (x.update(dtype=jnp.float32), x.update(dtype=jnp.float32))
        raise NotImplementedError(type(x))

      def abstract_pack(self, *xs):
        x, y = xs
        del y
        if isinstance(x, jax_core.ShapedArray):
          return x.update(dtype=self)
        raise NotImplementedError(type(x))

      def pull_block_spec_one_step(self, aval_out, block_spec):
        return block_spec, block_spec

      def unpack_push_block_spec(self, aval_in, block_spec):
        return block_spec, block_spec

      def unpack_pull_block_spec(self, aval_in, block_spec1, block_spec2):
        return (block_spec1,)

      def pack_eval_rule(self, eval_ctx, x, y):
        return fusible_dtype.pack_dtype_p.bind(x, y, dtype=self)

      def unpack_eval_rule(self, eval_ctx, x):
        return fusible_dtype.unpack(x)

    mesh = pltpu.TensorCoreMesh(axis_name="tc_core", num_cores=1)

    def subkernel(x_ref, y_ref, out_ref, x_vmem, y_vmem, out_vmem):
      pltpu.sync_copy(x_ref, x_vmem)
      pltpu.sync_copy(y_ref, y_vmem)
      packed = fusible_dtype.pack(
          x_vmem[...], y_vmem[...], dtype=SimpleFusionDType()
      )
      x_val, y_val = fusible_dtype.unpack(packed)
      out_vmem[...] = x_val + y_val
      pltpu.sync_copy(out_vmem, out_ref)

    @fuser.fusible
    def mpmd_f(x_fn, y_fn, z_fn):
      x = x_fn()
      y = y_fn()
      out = pl.kernel(
          body=subkernel,
          mesh=mesh,
          out_type=jax.ShapeDtypeStruct.like(x),
          scratch_types=(
              pltpu.VMEM(x.shape, x.dtype),
              pltpu.VMEM(x.shape, x.dtype),
              pltpu.VMEM(x.shape, x.dtype),
          ),
      )(x, y)
      if z_fn is None:
        z_fn = lambda x: x
      return z_fn(out)

    x = jnp.ones((8, 8), dtype=jnp.float32)
    y = jnp.ones((8, 8), dtype=jnp.float32)

    physicalized_f = fusible_dtype.physicalize(mpmd_f)
    res = physicalized_f(x, y)
    np.testing.assert_allclose(res, x + y)


class _MpmdLoweringTestCase(jtu.JaxTestCase):
  """Shared AOT TPU lowering test setup using an abstract TPU mesh."""

  _X_SPEC = jax.ShapeDtypeStruct((8, 128), jnp.float32)

  def setUp(self):
    super().setUp()
    if not jtu.test_device_matches(["tpu", "cpu"]):
      self.skipTest("Test only works on TPU or CPU.")
    self.enter_context(self._abstract_tpu_mesh())
    self.tc_mesh = from_core_type(TC)
    self.scs_mesh = from_core_type(SCS)
    self.scv_mesh = from_core_type(SCV)

  def _abstract_tpu_mesh(
      self, device_kind="TPU7x", *, shape=(), axis_names=()
  ):
    device = jax.sharding.AbstractDevice(device_kind, 1, "tpu")
    return jax.sharding.use_abstract_mesh(
        jax.sharding.AbstractMesh(shape, axis_names, abstract_device=device)
    )

  def _lower_tpu(self, fn, *args):
    return jax.jit(fn).trace(*args).lower(lowering_platforms=("tpu",))


class MpmdCrossCoreLoweringValidationTest(_MpmdLoweringTestCase):
  """AOT lowering tests for cross-core ref, semaphore, and DMA validation."""

  @parameterized.parameters(
      (False, "loading from"),
      (True, "storing to"),
  )
  def test_sc_direct_access_to_foreign_memory_rejected(
      self, is_store, expected
  ):
    @pl.kernel(
        mesh=self.scv_mesh,
        out_type=(),
        compiler_params=pltpu.CompilerParams(has_side_effects=True),
    )
    def kernel(foreign_ref):
      if is_store:
        foreign_ref[...] = jnp.zeros((8, 128), jnp.float32)
      else:
        _ = foreign_ref[...]

    def run():
      kernel(jax.empty_ref(self._X_SPEC, pltpu.VMEM @ self.tc_mesh))

    with self.assertRaisesRegex(NotImplementedError, expected):
      self._lower_tpu(run)

  @parameterized.parameters(
      (TC, SCV, "Cannot allocate a Ref in"),
      (SCV, TC, "Cannot allocate a Ref in"),
      (
          TC,
          None,
          r"Cannot allocate a semaphore in .*; expected SEMAPHORE\.",
      ),
  )
  def test_invalid_empty_ref_rejected(
      self, kernel_core_type, foreign, expected
  ):
    @pl.kernel(
        mesh=from_core_type(kernel_core_type),
        out_type=(),
        compiler_params=pltpu.CompilerParams(has_side_effects=True),
    )
    def kernel():
      if foreign is None:
        sem_spec = jax.ShapeDtypeStruct((), pltpu.SemaphoreType.REGULAR.dtype)
        jax.empty_ref(sem_spec, pltpu.VMEM)
      else:
        jax.empty_ref(self._X_SPEC, pltpu.VMEM @ from_core_type(foreign))

    with self.assertRaisesRegex(ValueError, expected):
      self._lower_tpu(kernel)

  @parameterized.parameters(
      (False, "Cannot read semaphore in"),
      (True, "Cannot wait on semaphore in"),
  )
  def test_foreign_semaphore_read_or_wait_rejected(self, is_wait, expected):
    @pl.kernel(
        mesh=self.tc_mesh,
        out_type=(),
        compiler_params=pltpu.CompilerParams(has_side_effects=True),
    )
    def kernel(sem_ref):
      if is_wait:
        pl.semaphore_wait(sem_ref, 1)
      else:
        pl.semaphore_read(sem_ref)

    sem_type = pltpu.SemaphoreType.REGULAR(()) @ self.scs_mesh

    def run():
      kernel(pl.empty_ref_like(sem_type))

    with self.assertRaisesRegex(ValueError, expected):
      self._lower_tpu(run)

  @parameterized.parameters(
      (TC, SCV, False, "Indices .* must be in VMEM"),
      (
          SCV,
          TC,
          False,
          r"Scatter/gather to or from a remote device or different core"
          r" via `pltpu\.async_copy` is not supported\.",
      ),
      (
          SCV,
          TC,
          True,
          r"Scatter/gather to or from a remote device or different core"
          r" via `pltpu\.async_copy` is not supported\.",
      ),
  )
  def test_sc_scatter_gather_errors(
      self, idx_core, sem_core, wait_only, expected
  ):
    x_spec = jax.ShapeDtypeStruct((128,), jnp.int32)
    idx_spec = jax.ShapeDtypeStruct(
        (plsc.get_sparse_core_info().num_lanes,), jnp.int32
    )
    idx_mesh = from_core_type(idx_core)
    sem_mesh = from_core_type(sem_core)

    @pl.kernel(
        mesh=self.scv_mesh,
        out_type=(),
        compiler_params=pltpu.CompilerParams(has_side_effects=True),
    )
    def kernel(x_ref, idx_ref, sem_ref):
      dst_ref = jax.empty_ref(idx_spec, pltpu.VMEM)
      copy = pltpu.make_async_copy(x_ref.at[idx_ref], dst_ref, sem_ref)
      if wait_only:
        copy.wait()
      else:
        copy.start()

    def run(x):
      kernel(
          x,
          jax.empty_ref(idx_spec, pltpu.VMEM @ idx_mesh),
          pl.empty_ref_like(pltpu.SemaphoreType.DMA(()) @ sem_mesh),
      )

    with self.assertRaisesRegex(NotImplementedError, expected):
      self._lower_tpu(run, x_spec)

  def test_tc_cross_core_wait_recv_omits_source_semaphore(self):
    @pl.kernel(
        mesh=self.tc_mesh,
        out_type=(),
        compiler_params=pltpu.CompilerParams(has_side_effects=True),
    )
    def kernel(src_ref, dst_ref, sc_send_sem, tc_recv_sem):
      pltpu.make_async_remote_copy(
          src_ref,
          dst_ref,
          sc_send_sem.at[0],
          tc_recv_sem,
          device_id={"tc_core": jnp.int32(0)},
      ).wait_recv()

    def run(src):
      kernel(
          src,
          jax.empty_ref(self._X_SPEC, pltpu.VMEM @ self.tc_mesh),
          pl.empty_ref_like(pltpu.SemaphoreType.DMA((1,)) @ self.scs_mesh),
          pl.empty_ref_like(pltpu.SemaphoreType.DMA(()) @ self.tc_mesh),
      )

    self._lower_tpu(run, self._X_SPEC)

  def test_tc_cross_core_wait_read_requires_source_semaphore(self):
    @pl.kernel(
        mesh=self.tc_mesh,
        out_type=(),
        compiler_params=pltpu.CompilerParams(has_side_effects=True),
    )
    def kernel(src_ref, dst_ref, sc_recv_sem):
      pltpu.make_async_copy(src_ref, dst_ref, sem=sc_recv_sem).wait_read()

    def run(src):
      kernel(
          src,
          jax.empty_ref(self._X_SPEC, pltpu.HBM),
          pl.empty_ref_like(pltpu.SemaphoreType.DMA(()) @ self.scs_mesh),
      )

    with self.assertRaisesRegex(
        NotImplementedError,
        r"Source semaphore \(`src_sem`\) cannot be None"
        r".*`wait_read`/`wait_send`\.",
    ):
      self._lower_tpu(run, self._X_SPEC)

  @parameterized.parameters(
      ("TPU7x", False),
      ("TPU8i", True),
  )
  def test_scv_to_tc_vmem_copy_push_stream_warning(
      self, device_kind, expect_warning
  ):
    @pl.kernel(
        mesh=self.scv_mesh,
        out_type=(),
        compiler_params=pltpu.CompilerParams(has_side_effects=True),
    )
    def kernel(tc_vmem_ref):
      sem_ref = jax.empty_ref(
          pltpu.SemaphoreType.DMA(()).get_array_aval(), pltpu.SEMAPHORE
      )
      local_ref = jax.empty_ref(self._X_SPEC, pltpu.VMEM)
      pltpu.async_copy(local_ref, tc_vmem_ref, sem_ref).wait()

    def run():
      kernel(jax.empty_ref(self._X_SPEC, pltpu.VMEM @ self.tc_mesh))

    with self._abstract_tpu_mesh(device_kind):
      if expect_warning:
        with self.assertWarns(plsc.SparseCorePushStreamWarning):
          self._lower_tpu(run)
      else:
        with self.assertNoWarnings():
          self._lower_tpu(run)

  def test_bool_kernel_xla_metadata_tags_custom_call(self):
    from jax._src import xla_metadata

    def noop_kernel(in_ref, out_ref):
      del in_ref, out_ref

    def noop_kernel_0():
      pass

    def scalar_bool_kernel(x):
      with xla_metadata.set_xla_metadata(_custom_call_attribute="test_tag"):
        return pl.kernel(
            noop_kernel,
            out_type=jax.ShapeDtypeStruct((1,), jnp.bool_),
            mesh=self.tc_mesh,
        )(x)

    def void_kernel():
      with xla_metadata.set_xla_metadata(_custom_call_attribute="void_tag"):
        return pl.kernel(
            noop_kernel_0,
            out_type=(),
            mesh=self.tc_mesh,
            compiler_params=pltpu.CompilerParams(has_side_effects=True),
        )()

    with self._abstract_tpu_mesh("TPU7x"):
      hlo = self._lower_tpu(
          scalar_bool_kernel, jax.ShapeDtypeStruct((), jnp.bool_)
      ).as_text()
      void_hlo = self._lower_tpu(void_kernel).as_text()
    self.assertRegex(
        hlo, r'custom_call @tpu_custom_call.*_custom_call_attribute = "test_tag"'
    )
    self.assertNotRegex(
        hlo, r'stablehlo\.broadcast_in_dim.*_custom_call_attribute'
    )
    self.assertNotRegex(
        hlo, r'stablehlo\.convert.*_custom_call_attribute.*-> tensor<.*i32>'
    )
    self.assertRegex(
        void_hlo,
        r'custom_call @tpu_custom_call.*_custom_call_attribute = "void_tag"',
    )

  def test_multicore_tc_vmem_io_validation(self):
    tc_mesh = pltpu.TensorCoreMesh(axis_name="tc_core", num_cores=2)

    @pl.kernel(
        mesh=tc_mesh,
        out_type=(),
        compiler_params=pltpu.CompilerParams(has_side_effects=True),
    )
    def kernel(vmem_ref):
      del vmem_ref

    def run_qualified():
      kernel(jax.empty_ref(self._X_SPEC, pltpu.VMEM @ tc_mesh))

    def run_unqualified():
      kernel(jax.empty_ref(self._X_SPEC, pltpu.VMEM))

    self._lower_tpu(run_qualified)
    with self.assertRaisesRegex(
        NotImplementedError,
        "TensorCoreMesh does not support VMEM inputs/outputs when there are"
        " >1 cores",
    ):
      self._lower_tpu(run_unqualified)


class MpmdMixedTcScLoweringTest(_MpmdLoweringTestCase):
  """AOT lowering and gating tests for mixed TC+SC MPMD kernels."""

  def setUp(self):
    super().setUp()
    if not jtu.is_libtpu_at_least(_MIN_LIBTPU_VERSION_FOR_MIXED_TC_SC):
      self.skipTest(
          "Mixed TensorCore and SparseCore kernels require libtpu >="
          f" {_MIN_LIBTPU_VERSION_FOR_MIXED_TC_SC}"
      )

  @staticmethod
  def _noop(*args):
    del args

  def _noop_kernel(self, meshes=None, *, out_type=None, **kernel_kwargs):
    meshes = meshes or [self.tc_mesh, self.scs_mesh]
    return pl.kernel(
        [self._noop for _ in meshes],
        mesh=meshes,
        out_type=self._X_SPEC if out_type is None else out_type,
        **kernel_kwargs,
    )

  @parameterized.parameters(
      (1, {"tiling": "TILING_COMPACT", "core_ids": ["0"]}),
      (2, {"tiling": "TILING_COMPACT"}),
  )
  def test_sc_only_active_core_count(self, num_sc_cores, expected):
    scs_mesh = plsc.ScalarSubcoreMesh(
        axis_name="s_core", num_cores=num_sc_cores
    )
    kernel = self._noop_kernel([scs_mesh, self.tc_mesh])
    [config] = _tpu_custom_call_configs(self._lower_tpu(kernel, self._X_SPEC))
    self.assertEqual(config["sparse_core_config"], expected)

  @parameterized.parameters(
      (
          True,
          None,
          pltpu.CompilerParams(),
          r"SparseCore scalar subcore.*get_barrier_semaphore\(\)",
      ),
      (True, None, pltpu.CompilerParams(skip_device_barrier=True), None),
      (True, SCS, pltpu.CompilerParams(collective_id=0), None),
      (
          False,
          TC,
          pltpu.CompilerParams(collective_id=0),
          r"get_barrier_semaphore\(\).*SparseCore scalar subcore",
      ),
      (
          False,
          SCV,
          pltpu.CompilerParams(collective_id=0),
          r"get_barrier_semaphore\(\).*SparseCore scalar subcore",
      ),
  )
  def test_tc_cross_chip_comm_barrier_rules(
      self, tc_remote, barrier_core, compiler_params, expected
  ):
    with self._abstract_tpu_mesh(shape=(2,), axis_names=("x",)):
      mesh = jax.sharding.get_abstract_mesh()

      def tc_fn(sem_ref):
        if barrier_core == TC:
          pltpu.get_barrier_semaphore()
        if tc_remote:
          neighbor = (jax.lax.axis_index("x") + 1) % 2
          pl.semaphore_signal(sem_ref, 1, device_id={"x": neighbor})

      def sc_fn(sem_ref):
        del sem_ref
        if barrier_core in (SCS, SCV):
          pltpu.get_barrier_semaphore()

      sc_mesh = self.scv_mesh if barrier_core == SCV else self.scs_mesh
      kernel = pl.kernel(
          [tc_fn, sc_fn],
          mesh=[self.tc_mesh, sc_mesh],
          out_type=pltpu.SemaphoreType.REGULAR(()) @ self.tc_mesh,
          compiler_params=compiler_params,
      )
      sharded = jax.shard_map(
          kernel,
          mesh=mesh,
          in_specs=(),
          out_specs=jax.P(),
          check_vma=False,
      )
      if expected is None:
        self._lower_tpu(sharded)
      else:
        with self.assertRaisesRegex(NotImplementedError, expected):
          self._lower_tpu(sharded)

  @parameterized.parameters(
      (NotImplementedError, "multi-core TensorCoreMesh", 2, {}),
      (
          NotImplementedError,
          "scratch_types=",
          1,
          dict(scratch_types=[pltpu.HBM((8, 128), jnp.float32)]),
      ),
      (
          NotImplementedError,
          "vmem_limit_bytes=",
          1,
          dict(compiler_params=pltpu.CompilerParams(vmem_limit_bytes=1024)),
      ),
      (
          ValueError,
          "needs_layout_passes=False",
          1,
          dict(
              compiler_params=pltpu.CompilerParams(needs_layout_passes=False)
          ),
      ),
      (
          ValueError,
          r"Tiling\.SPARSE_CORE",
          1,
          dict(
              compiler_params=pltpu.CompilerParams(use_tc_tiling_on_sc=False)
          ),
      ),
  )
  def test_unsupported_kernel_options_rejected(
      self, exc, expected, tc_num_cores, kernel_kwargs
  ):
    tc_mesh = pltpu.TensorCoreMesh(
        axis_name="tc_core", num_cores=tc_num_cores
    )
    kernel = self._noop_kernel([tc_mesh, self.scs_mesh], **kernel_kwargs)
    with self.assertRaisesRegex(exc, expected):
      self._lower_tpu(kernel, self._X_SPEC)

  @parameterized.parameters(
      (pltpu.VMEM, "Memory space .*VMEM.* is not supported", SCV),
      (pltpu.VMEM, "Size-1", TC, (1,)),
      (pltpu.VMEM, "@ mesh", None, (8, 128), ValueError),
  )
  def test_unsupported_io_memory_space_rejected(
      self,
      space,
      expected,
      owner=None,
      shape=(8, 128),
      exc=NotImplementedError,
  ):
    sc_mesh = self.scv_mesh if owner == SCV else self.scs_mesh
    out_type = space(shape, jnp.float32)
    if owner is not None:
      out_type = out_type @ (self.tc_mesh if owner == TC else sc_mesh)
    kernel = self._noop_kernel([self.tc_mesh, sc_mesh], out_type=out_type)
    with self.assertRaisesRegex(exc, expected):
      self._lower_tpu(kernel, self._X_SPEC)

  @parameterized.parameters(False, True)
  def test_incompatible_external_mesh_ref_rejected(self, closed_over):
    colliding_scs_mesh = plsc.ScalarSubcoreMesh(
        axis_name=self.tc_mesh.axis_name, num_cores=1
    )
    sem_type = pltpu.SemaphoreType.REGULAR(()) @ colliding_scs_mesh

    def run():
      sem_ref = pl.empty_ref_like(sem_type)
      if closed_over:
        @pl.kernel(mesh=self.tc_mesh, out_type=())
        def closed_kernel():
          pl.semaphore_read(sem_ref)

        closed_kernel()
      else:
        @pl.kernel(mesh=self.tc_mesh, out_type=())
        def arg_kernel(arg_sem_ref):
          del arg_sem_ref

        arg_kernel(sem_ref)

    with self.assertRaisesRegex(ValueError, "different axis name"):
      self._lower_tpu(run)

  def test_mixed_tc_sc_forward_compat_rejected(self):
    kernel = self._noop_kernel()
    with self.assertRaisesRegex(NotImplementedError, "forward-compatibility"):
      with config.export_ignore_forward_compatibility(False):
        jax.export.export(jax.jit(kernel), platforms=["tpu"])(self._X_SPEC)


class MpmdMixedTcScKernelTest(PallasSCTest):
  _SPEC = jax.ShapeDtypeStruct((8, 128), jnp.int32)
  _SMEM_SLICE_LEN = 8

  def setUp(self):
    super().setUp()
    if pltpu.get_tpu_info().is_megacore:
      self.skipTest("Mixed TC+SC MPMD is not supported in Megacore mode.")
    if not jtu.is_libtpu_at_least(_MIN_LIBTPU_VERSION_FOR_MIXED_TC_SC):
      self.skipTest(
          "Mixed TC+SC MPMD requires libtpu >="
          f" {_MIN_LIBTPU_VERSION_FOR_MIXED_TC_SC}"
      )
    self.tc_mesh = from_core_type(TC)
    self.scs_mesh = from_core_type(SCS)
    self.scv_mesh = from_core_type(SCV)

  @classmethod
  def _local_map(cls, src_ref, dst_ref, memory_space, transform_fn):
    local_ref = jax.empty_ref(
        jax.ShapeDtypeStruct(src_ref.shape, src_ref.dtype), memory_space
    )
    pltpu.sync_copy(src_ref, local_ref)
    if memory_space == pltpu.SMEM:
      @pl.loop(0, cls._SMEM_SLICE_LEN)
      def _(col_idx):
        local_ref[0, col_idx] = transform_fn(local_ref[0, col_idx])
    else:
      local_ref[...] = transform_fn(local_ref[...])
    pltpu.sync_copy(local_ref, dst_ref)

  @parameterized.named_parameters(
      dict(testcase_name="scs", sc_core_type=SCS),
      dict(testcase_name="scv", sc_core_type=SCV),
  )
  def test_hbm_pingpong(self, sc_core_type):
    num_sc_cores = self.sc_info.num_cores
    target_sc_core = num_sc_cores - 1
    if sc_core_type == SCS:
      sc_mesh = plsc.ScalarSubcoreMesh(
          axis_name="s_core", num_cores=num_sc_cores
      )
      sc_device_id = {"s_core": jnp.int32(target_sc_core)}
    else:
      num_subcores = min(2, self.sc_info.num_subcores)
      sc_mesh = plsc.VectorSubcoreMesh(
          core_axis_name="s_core",
          subcore_axis_name="subcore",
          num_cores=num_sc_cores,
          num_subcores=num_subcores,
      )
      sc_device_id = {
          "s_core": jnp.int32(target_sc_core),
          "subcore": jnp.int32(num_subcores - 1),
      }

    def tc_fn(x_ref, buffer_ref, tc_sem, sc_sem, out_ref):
      self._local_map(x_ref, buffer_ref, pltpu.VMEM, lambda value: value + 1)
      pl.semaphore_signal(sc_sem.at[1], 1, device_id=sc_device_id)
      pl.semaphore_wait(tc_sem, 1)
      self._local_map(buffer_ref, out_ref, pltpu.VMEM, lambda value: value - 3)

    def sc_fn(x_ref, buffer_ref, tc_sem, sc_sem, out_ref):
      del x_ref, out_ref
      is_target = jax.lax.axis_index("s_core") == target_sc_core
      if sc_core_type == SCV:
        is_target = is_target & (
            jax.lax.axis_index("subcore") == sc_device_id["subcore"]
        )

      @pl.when(is_target)
      def _():
        pl.semaphore_wait(sc_sem.at[1], 1)
        memory_space = pltpu.SMEM if sc_core_type == SCS else pltpu.VMEM
        self._local_map(
            buffer_ref, buffer_ref, memory_space, lambda value: value * 2
        )
        pl.semaphore_signal(tc_sem, 1, device_id={"tc_core": jnp.int32(0)})

    @jax.jit
    def run(x):
      return pl.kernel(
          [tc_fn, sc_fn], mesh=[self.tc_mesh, sc_mesh], out_type=self._SPEC
      )(
          x,
          jax.empty_ref(self._SPEC),
          pl.empty_ref_like(pltpu.SemaphoreType.REGULAR(()) @ self.tc_mesh),
          pl.empty_ref_like(pltpu.SemaphoreType.REGULAR((2,)) @ sc_mesh),
      )

    x = jnp.arange(8 * 128, dtype=jnp.int32).reshape(8, 128)
    mid = (
        (x + 1).at[0, :self._SMEM_SLICE_LEN].multiply(2)
        if sc_core_type == SCS
        else 2 * (x + 1)
    )
    np.testing.assert_array_equal(run(x), mid - 3)

  def test_shared_vmem(self):
    def tc_fn(readonly_ref, shared_ref, tc_sem, sc_sem, out_vmem_ref):
      shared_ref[...] = readonly_ref[...] + 1
      pl.semaphore_signal(
          sc_sem, 1, device_id={"s_core": jnp.int32(0), "subcore": jnp.int32(0)}
      )
      pl.semaphore_wait(tc_sem, 1)
      out_vmem_ref[...] = shared_ref[...]

    def sc_fn(readonly_ref, shared_ref, tc_sem, sc_sem, out_vmem_ref):
      del out_vmem_ref
      pl.semaphore_wait(sc_sem, 1)
      local_ref = jax.empty_ref(self._SPEC, pltpu.VMEM)
      readonly_local_ref = jax.empty_ref(self._SPEC, pltpu.VMEM)
      pltpu.sync_copy(shared_ref, local_ref)
      pltpu.sync_copy(readonly_ref, readonly_local_ref)
      local_ref[...] += readonly_local_ref[...] + 10
      pltpu.sync_copy(local_ref, shared_ref)
      pl.semaphore_signal(tc_sem, 1, device_id={"tc_core": jnp.int32(0)})

    @jax.jit
    def run(x):
      vmem_tc = pltpu.VMEM.like(x) @ self.tc_mesh

      @pl.kernel(mesh=self.tc_mesh, out_type=vmem_tc)
      def tc_produce(x_ref, out_vmem_ref):
        pltpu.sync_copy(x_ref, out_vmem_ref)
        out_vmem_ref[...] += 5

      return pl.kernel(
          [sc_fn, tc_fn], mesh=[self.scv_mesh, self.tc_mesh], out_type=vmem_tc
      )(
          jax.new_ref(tc_produce(x), memory_space=pltpu.VMEM @ self.tc_mesh),
          jax.empty_ref(self._SPEC, pltpu.VMEM @ self.tc_mesh),
          pl.empty_ref_like(pltpu.SemaphoreType.REGULAR(()) @ self.tc_mesh),
          pl.empty_ref_like(pltpu.SemaphoreType.REGULAR(()) @ self.scv_mesh),
      )

    x = jnp.arange(8 * 128, dtype=jnp.int32).reshape(8, 128)
    np.testing.assert_array_equal(run(x), 2 * (x + 5) + 11)

  def test_cross_core_remote_copy(self):
    def tc_fn(
        x_ref,
        shared_ref,
        sc_send_sem,
        tc_recv_sem,
        tc_send_sem,
        sc_recv_sem,
        out_ref,
    ):
      pltpu.make_async_remote_copy(
          x_ref,
          shared_ref,
          sc_send_sem,
          tc_recv_sem,
          device_id={"tc_core": jnp.int32(0)},
      ).wait_recv()
      shared_ref[...] += 1
      pltpu.async_remote_copy(
          shared_ref,
          out_ref,
          tc_send_sem,
          sc_recv_sem,
          device_id={"s_core": jnp.int32(0)},
      ).wait_send()

    def sc_fn(
        x_ref,
        shared_ref,
        sc_send_sem,
        tc_recv_sem,
        tc_send_sem,
        sc_recv_sem,
        out_ref,
    ):
      pltpu.async_remote_copy(
          x_ref,
          shared_ref,
          sc_send_sem,
          tc_recv_sem,
          device_id={"tc_core": jnp.int32(0)},
      ).wait_send()
      pltpu.make_async_remote_copy(
          shared_ref,
          out_ref,
          tc_send_sem,
          sc_recv_sem,
          device_id={"s_core": jnp.int32(0)},
      ).wait_recv()
      self._local_map(
          out_ref, out_ref, pltpu.SMEM, lambda value: value + 2
      )

    @jax.jit
    def run(x):
      semaphores = [
          pl.empty_ref_like(pltpu.SemaphoreType.DMA(()) @ mesh)
          for mesh in (
              self.scs_mesh, self.tc_mesh, self.tc_mesh, self.scs_mesh
          )
      ]
      return pl.kernel(
          [tc_fn, sc_fn],
          mesh=[self.tc_mesh, self.scs_mesh],
          out_type=self._SPEC,
      )(x, jax.empty_ref(self._SPEC, pltpu.VMEM @ self.tc_mesh), *semaphores)

    x = jnp.arange(8 * 128, dtype=jnp.int32).reshape(8, 128)
    np.testing.assert_array_equal(
        run(x), (x + 1).at[0, :self._SMEM_SLICE_LEN].add(2)
    )

  def test_tc_mxu_dot_and_closed_over_scalars(self):
    spec_ab = jax.ShapeDtypeStruct((128, 128), jnp.bfloat16)
    spec_c = jax.ShapeDtypeStruct((128, 128), jnp.float32)

    @jax.jit
    def run(a, b, x):
      scalar_sum = jnp.sum(x[0, :4], dtype=jnp.int32)

      def tc_fn(a_ref, b_ref, x_ref, tc_out_ref, scs_out_ref, scv_out_ref):
        del x_ref, scs_out_ref, scv_out_ref
        a_vmem = jax.empty_ref(spec_ab, pltpu.VMEM)
        b_vmem = jax.empty_ref(spec_ab, pltpu.VMEM)
        c_vmem = jax.empty_ref(spec_c, pltpu.VMEM)
        pltpu.sync_copy(a_ref, a_vmem)
        pltpu.sync_copy(b_ref, b_vmem)
        c_vmem[...] = jnp.dot(
            a_vmem[...], b_vmem[...], preferred_element_type=jnp.float32
        ) + scalar_sum.astype(jnp.float32)
        pltpu.sync_copy(c_vmem, tc_out_ref)

      def scs_fn(a_ref, b_ref, x_ref, tc_out_ref, scs_out_ref, scv_out_ref):
        del a_ref, b_ref, tc_out_ref, scv_out_ref
        self._local_map(
            x_ref, scs_out_ref, pltpu.SMEM, lambda value: value + scalar_sum
        )

      def scv_fn(a_ref, b_ref, x_ref, tc_out_ref, scs_out_ref, scv_out_ref):
        del a_ref, b_ref, tc_out_ref, scs_out_ref
        self._local_map(
            x_ref, scv_out_ref, pltpu.VMEM, lambda value: value + 2 * scalar_sum
        )

      return pl.kernel(
          [tc_fn, scs_fn, scv_fn],
          mesh=[self.tc_mesh, self.scs_mesh, self.scv_mesh],
          out_type=(spec_c, self._SPEC, self._SPEC),
      )(a, b, x)

    key = jax.random.key(0)
    a = jax.random.normal(key, (128, 128), dtype=jnp.bfloat16)
    b = jax.random.normal(jax.random.fold_in(key, 1), (128, 128), jnp.bfloat16)
    x = jnp.arange(8 * 128, dtype=jnp.int32).reshape(8, 128)
    expected_sum = jnp.sum(x[0, :4], dtype=jnp.int32)
    tc_out, scs_out, scv_out = run(a, b, x)
    np.testing.assert_array_equal(
        tc_out,
        jnp.dot(a, b, preferred_element_type=jnp.float32)
        + expected_sum.astype(jnp.float32),
    )
    np.testing.assert_array_equal(
        scs_out, x.at[0, :self._SMEM_SLICE_LEN].add(expected_sum)
    )
    np.testing.assert_array_equal(scv_out, x + 2 * expected_sum)


if __name__ == "__main__":
  absltest.main(testLoader=jtu.JaxTestLoader())
