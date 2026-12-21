# Copyright 2025 The JAX Authors.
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
"""Tests for Pallas on SparseCore."""

import collections
from collections.abc import Mapping, Sequence
import functools
import itertools
import math
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import hypothesis as hp
import hypothesis.strategies as hps
import jax
from jax import lax
from jax import pallas as pl
from jax._src import hypothesis_test_util as htu
from jax._src import test_util as jtu
from jax._src.pallas import core as pallas_core
from jax._src.pallas import mpmd
from jax._src.pallas.mosaic import sc_core
from jax._src.pallas.mosaic import tpu_info
from jax.experimental.mosaic.dialects import tpu
import jax.numpy as jnp
from jax.pallas import tpu as pltpu
from jax.pallas import tpu_sc as plsc
import numpy as np


htu.setup_hypothesis()
jax.config.parse_flags_with_absl()

TC = pltpu.CoreType.TC
SCV = pltpu.CoreType.SC_VECTOR_SUBCORE
SCS = pltpu.CoreType.SC_SCALAR_SUBCORE


class PallasSCMeshTest(jtu.JaxTestCase):

  def setUp(self):
    if not jtu.is_device_tpu(5, "p") and not jtu.is_device_tpu_at_least(6):
      self.skipTest("SparseCore only supported on TPU v5p+")
    super().setUp()
    self.enter_context(
        jtu.ignore_warning(category=plsc.SparseCorePushStreamWarning)
    )

  def test_scalar_subcore_mesh(self):
    sc_info = plsc.get_sparse_core_info()
    mesh = sc_core.ScalarSubcoreMesh(axis_name="x", num_cores=sc_info.num_cores)
    self.assertEqual(
        mesh.shape, collections.OrderedDict({"x": sc_info.num_cores})
    )
    self.assertEqual(mesh.dimension_semantics, [pltpu.CORE_PARALLEL])
    self.assertEqual(mesh.default_memory_space, pltpu.MemorySpace.HBM)

  def test_vector_subcore_mesh(self):
    sc_info = plsc.get_sparse_core_info()
    num_cores = sc_info.num_cores
    mesh = sc_core.VectorSubcoreMesh(
        core_axis_name="x",
        num_cores=num_cores,
        num_subcores=1,
        subcore_axis_name="y",
    )
    self.assertEqual(
        mesh.shape,
        collections.OrderedDict({"x": num_cores, "y": 1}),
    )
    self.assertEqual(
        mesh.dimension_semantics, [pltpu.CORE_PARALLEL, pltpu.SUBCORE_PARALLEL]
    )
    self.assertEqual(mesh.default_memory_space, pltpu.MemorySpace.HBM)


class PallasSCTest(jtu.JaxTestCase):
  USE_TC_TILING = False

  @property
  def num_lanes(self) -> int:
    return self.sc_info.num_lanes

  def setUp(self):
    if not jtu.is_device_tpu(5, "p") and not jtu.is_device_tpu_at_least(6):
      self.skipTest("SparseCore only supported on TPU v5p+")
    super().setUp()
    self.enter_context(
        jtu.ignore_warning(category=plsc.SparseCorePushStreamWarning)
    )

  @property
  def sc_info(self):
    return plsc.get_sparse_core_info()

  def vector_subcore_kernel(
      self,
      *,
      out_shape,
      scratch_shapes=(),
      grid=None,
      in_specs=None,
      out_specs=None,
      compiler_params=pltpu.CompilerParams(),
      mesh=None,
      debug=False,
  ):
    if compiler_params.dimension_semantics is not None:
      raise NotImplementedError(
          "pltpu.CompilerParams(dimension_semantics=) is not supported. Use"
          " pl.kernel and pltpu.emit_pipeline directly instead."
      )
    compiler_params = compiler_params.replace(
        use_tc_tiling_on_sc=self.USE_TC_TILING,
    )
    if mesh is None:
      mesh = plsc.VectorSubcoreMesh(
          core_axis_name="core",
          subcore_axis_name="subcore",
          num_cores=1,
      )

    num_scratch = 0
    if isinstance(scratch_shapes, Sequence):
      num_scratch = len(scratch_shapes)
    elif not isinstance(scratch_shapes, Mapping):
      num_scratch = 1

    def decorator(fn):
      @functools.wraps(fn)
      def wrapper(*args, **kwargs):
        if num_scratch > 0:
          args_hbm = args[:-len(scratch_shapes)]
          scratch_args = args[-len(scratch_shapes):]
        else:
          args_hbm = args
          scratch_args = ()

        pipeline_grid = (1,) if grid is None else grid

        @functools.partial(
            pltpu.emit_pipeline,
            grid=pipeline_grid,
            in_specs=[pl.BlockSpec()] * (
                len(args_hbm) - len(jax.tree.leaves(out_shape))
            )
            if in_specs is None
            else in_specs,
            out_specs=jax.tree.map(lambda _: pl.BlockSpec(), out_shape)
            if out_specs is None
            else out_specs,
            _explicit_indices=True,
        )
        def pipeline(step, *args):
          with pallas_core.grid_env(
              list(map(pallas_core.GridAxis, step.index, pipeline_grid))
          ):
            fn(*args, *scratch_args, **kwargs)

        pipeline(*args_hbm)

      return pl.kernel(
          wrapper,
          out_type=out_shape,
          mesh=mesh,
          scratch_types=scratch_shapes,
          compiler_params=compiler_params,
          debug=debug,
      )

    return decorator

  def _is_supported_on_tpu_version(self, kernel_kwargs):
    if jtu.is_device_tpu(8, "i"):
      mesh = kernel_kwargs.get("mesh", None)
      if isinstance(mesh, plsc.ScalarSubcoreMesh):
        return False
      scratch_types = kernel_kwargs.get("scratch_types", None)
      for scratch_type in jax.tree.leaves(scratch_types):
        if scratch_type.memory_space == pltpu.VMEM_SHARED:
          return False
    return True

  def kernel(self, compiler_params=pltpu.CompilerParams(), **kwargs):
    if not self._is_supported_on_tpu_version(kwargs):
      self.skipTest(f"Test is not supported on TPU v{jtu.get_tpu_version()}.")

    return functools.partial(
        pl.kernel,
        compiler_params=compiler_params.replace(
            use_tc_tiling_on_sc=self.USE_TC_TILING
        ),
        **kwargs,
    )

  def skip_if_tc_tiling(self, reason: str = ""):
    if self.USE_TC_TILING:
      self.skipTest(f"TC tiling is not supported. {reason}")


@jtu.skip_under_pytest(
    "Requires pytest -s (no capture) to pass, which is not enabled in CI"
)
class NamedLocationsTest(PallasSCTest):

  @jtu.thread_unsafe_test()
  def test_vector_subcore(self):
    @self.vector_subcore_kernel(
        out_shape=jax.ShapeDtypeStruct((self.num_lanes,), jnp.int32),
        scratch_shapes=(pltpu.VMEM((self.num_lanes,), jnp.int32),),
        debug=True,
    )
    def f(o_hbm_ref, scratch_ref):
      del o_hbm_ref, scratch_ref

    with jtu.capture_stdout() as get_output:
      jax.block_until_ready(f())

    output = get_output()
    self.assertIn("%o_hbm_ref", output)
    self.assertIn("%scratch_ref", output)

  @jtu.thread_unsafe_test()
  def test_scalar_subcore(self):
    @self.kernel(
        out_type=jax.ShapeDtypeStruct((self.num_lanes,), jnp.int32),
        mesh=plsc.ScalarSubcoreMesh(
            axis_name="x", num_cores=self.sc_info.num_cores
        ),
        debug=True,
    )
    def f(o_hbm_ref):
      del o_hbm_ref

    with jtu.capture_stdout() as get_output:
      jax.block_until_ready(f())

    self.assertIn("%o_hbm_ref", get_output())

  @parameterized.parameters(jnp.int4, jnp.uint4)
  def test_subbyte_kernel_compilation(self, dtype):
    mesh = plsc.VectorSubcoreMesh(
        num_cores=self.sc_info.num_cores,
        num_subcores=self.sc_info.num_subcores,
        core_axis_name="core",
        subcore_axis_name="subcore",
    )
    kernel = pl.kernel(
        lambda x_ref, o_ref: None,
        out_type=jax.ShapeDtypeStruct((8, 128), dtype),
        mesh=mesh,
    )
    jax.jit(kernel).lower(jax.ShapeDtypeStruct((8, 128), dtype)).compile()


@jtu.skip_under_pytest(
    "Requires pytest -s (no capture) to pass, which is not enabled in CI"
)
@jtu.thread_unsafe_test_class()  # Overrides stderr.
class DebugPrintTest(PallasSCTest):

  def setUp(self):
    if jtu.is_cloud_tpu():
      # TODO(slebedev): Investigate this and remove the skip.
      self.skipTest("Fails on Cloud TPUs")

    super().setUp()

  @parameterized.product(dtype=[jnp.int32, jnp.float32])
  def test_vector_subcore(self, dtype):
    if jtu.is_device_tpu(8, "i"):
      self.skipTest("TODO(b/535267274): Fix logger.")
    x = jnp.arange(self.num_lanes, dtype=dtype)
    debug_int = 1234552
    debug_float = 12344.625

    @self.vector_subcore_kernel(out_shape=x)
    def kernel(x_hbm_ref, _):
      pl.debug_print("Memref", x_hbm_ref)
      pl.debug_print("Sliced memref", x_hbm_ref.at[:self.num_lanes // 2])
      x = x_hbm_ref[...] + 100
      pl.debug_print("Vector value", x)
      masks = x < 103
      pl.debug_print("Masks", masks)
      pl.debug_print("Single int", debug_int)
      pl.debug_print("Single float", debug_float)
      pl.debug_print("No values")

    compiled_kernel = jax.jit(kernel)
    with jtu.capture_stderr() as get_output:
      jax.block_until_ready(compiled_kernel(x))
    self.assertIn("Memref", get_output())
    self.assertIn(", ".join(map(str, range(self.num_lanes))), get_output())
    self.assertIn("Sliced memref", get_output())
    self.assertIn(", ".join(map(str, range(self.num_lanes // 2))), get_output())
    self.assertIn("Vector value", get_output())
    self.assertIn(
        ", ".join(map(str, range(100, 100 + self.num_lanes))), get_output()
    )
    self.assertIn("Masks", get_output())
    masks = [1] * 3 + [0] * (self.num_lanes - 3)
    self.assertIn(", ".join(map(str, masks)), get_output())
    self.assertIn("Single int, data: s32[1]", get_output())
    self.assertIn(str(debug_int), get_output())
    self.assertIn("Single float, data: f32[1]", get_output())
    self.assertIn(str(debug_float), get_output())
    self.assertIn("No values", get_output())

  @parameterized.product(dtype=[jnp.int32, jnp.float32])
  def test_vector_subcore_multi_vreg_and_unaligned(self, dtype):
    if jtu.is_device_tpu(8, "i"):
      self.skipTest("TODO(b/535267274): Fix logger.")
    nl = self.num_lanes
    x_1d = jnp.arange(4 * nl, dtype=dtype)
    x_2d = jnp.arange(3 * (2 * nl + 3), dtype=dtype).reshape(3, 2 * nl + 3)

    @self.vector_subcore_kernel(out_shape=x_1d)
    def kernel(x_1d_ref, x_2d_ref, o_ref):
      v_1d = x_1d_ref[...] + 10
      pl.debug_print("Multi-vreg 1D", v_1d)
      pl.debug_print("Sliced unaligned 1D", v_1d[3 : 2 * nl - 1])
      pl.debug_print("Multi-vreg mask", v_1d < 15)
      v_2d = x_2d_ref[...] + 100
      pl.debug_print("Multi-vreg unaligned 2D", v_2d)
      pl.debug_print("Sliced unaligned 2D", v_2d[1:, 2 : nl + 5])
      o_ref[...] = v_1d

    compiled_kernel = jax.jit(kernel)
    with jtu.capture_stderr() as get_output:
      jax.block_until_ready(compiled_kernel(x_1d, x_2d))
    output = get_output()
    dtype_str = "s32" if dtype == jnp.int32 else "f32"
    self.assertIn(f"Multi-vreg 1D, data: {dtype_str}[{4 * nl}]", output)
    self.assertIn(", ".join(map(str, range(10, 10 + 4 * nl))), output)
    slice_len = 2 * nl - 4
    self.assertIn(
        f"Sliced unaligned 1D, data: {dtype_str}[{slice_len}]", output
    )
    self.assertIn(
        "{" + ", ".join(map(str, range(13, 13 + slice_len))) + "}", output
    )
    self.assertIn(f"Multi-vreg mask, data: s32[{4 * nl}]", output)
    expected_mask = [1] * 5 + [0] * (4 * nl - 5)
    self.assertIn(", ".join(map(str, expected_mask)), output)
    self.assertIn(
        f"Multi-vreg unaligned 2D, data: {dtype_str}[3,{2 * nl + 3}]", output
    )
    for row in range(3):
      start = 100 + row * (2 * nl + 3)
      self.assertIn(
          "{ " + ", ".join(map(str, range(start, start + 2 * nl + 3))) + " }",
          output,
      )
    self.assertIn(
        f"Sliced unaligned 2D, data: {dtype_str}[2,{nl + 3}]", output
    )
    for row in range(1, 3):
      start = 100 + row * (2 * nl + 3) + 2
      self.assertIn(
          "{ " + ", ".join(map(str, range(start, start + nl + 3))) + " }",
          output,
      )

  @parameterized.product(dtype=[jnp.int16, jnp.bfloat16, jnp.int8])
  def test_vector_subcore_narrow_dtypes(self, dtype):
    if jtu.is_device_tpu(8, "i"):
      self.skipTest("TODO(b/535267274): Fix logger.")
    nl = self.num_lanes
    packing = 4 // jnp.dtype(dtype).itemsize
    vreg_elems = nl * packing
    np_1d = np.arange(2 * vreg_elems, dtype=np.int32) % 97
    np_2d = (
        np.arange(3 * 2 * vreg_elems, dtype=np.int32).reshape(3, 2 * vreg_elems)
        % 97
    )
    x_1d = jnp.asarray(np_1d, dtype=dtype)
    x_2d = jnp.asarray(np_2d, dtype=dtype)

    @self.vector_subcore_kernel(out_shape=x_1d)
    def kernel(x_1d_ref, x_2d_ref, o_ref):
      v_1d = x_1d_ref[...]
      pl.debug_print("Narrow 1D", v_1d)
      pl.debug_print("Narrow 1D slice", v_1d[5 : vreg_elems + 7])
      v_2d = x_2d_ref[...]
      pl.debug_print("Narrow 2D", v_2d)
      pl.debug_print("Narrow 2D slice", v_2d[1:, 6 : vreg_elems + 7])
      o_ref[...] = v_1d

    compiled_kernel = jax.jit(kernel)
    with jtu.capture_stderr() as get_output:
      jax.block_until_ready(compiled_kernel(x_1d, x_2d))
    output = get_output()
    dtype_str = {
        jnp.int16: "s16",
        jnp.bfloat16: "bf16",
        jnp.int8: "s8",
    }[dtype]
    self.assertIn(f"Narrow 1D, data: {dtype_str}[{2 * vreg_elems}]", output)
    self.assertIn("{" + ", ".join(map(str, np_1d)) + "}", output)
    self.assertIn(
        f"Narrow 1D slice, data: {dtype_str}[{vreg_elems + 2}]", output
    )
    self.assertIn(
        "{" + ", ".join(map(str, np_1d[5 : vreg_elems + 7])) + "}", output
    )
    self.assertIn(f"Narrow 2D, data: {dtype_str}[3,{2 * vreg_elems}]", output)
    for row in np_2d:
      self.assertIn("{ " + ", ".join(map(str, row)) + " }", output)
    self.assertIn(
        f"Narrow 2D slice, data: {dtype_str}[2,{vreg_elems + 1}]", output
    )
    for row in np_2d[1:, 6 : vreg_elems + 7]:
      self.assertIn("{ " + ", ".join(map(str, row)) + " }", output)

  def test_scalar_subcore(self):
    nl = self.num_lanes
    int32s = jnp.arange(512, dtype=jnp.int32).reshape(-1, nl)
    int16s = jnp.arange(512, dtype=jnp.int16).reshape(-1, 2 * nl)
    int8s = jnp.arange(512, dtype=jnp.int8).reshape(-1, 4 * nl)
    debug_int = 1234552
    debug_float = 12344.625

    @self.kernel(
        out_type=int32s,
        mesh=plsc.ScalarSubcoreMesh(
            axis_name="x", num_cores=self.sc_info.num_cores
        ),
    )
    def kernel(int32s_hbm_ref, int16s_hbm_ref, int8s_hbm_ref, o_hbm_ref):
      @functools.partial(
          pl.run_scoped,
          tmp_ref=pltpu.VMEM_SHARED(int32s.shape, int32s.dtype),
          sem=pltpu.SemaphoreType.DMA,
      )
      def _(tmp_ref, sem):
        @pl.when(lax.axis_index("x") == 0)
        def _():
          pltpu.async_copy(int32s_hbm_ref, tmp_ref, sem).wait()
          pltpu.async_copy(tmp_ref, o_hbm_ref, sem).wait()
          pl.debug_print("s32 array", tmp_ref)
          pl.debug_print("s16 array", int16s_hbm_ref)
          pl.debug_print("s8 array", int8s_hbm_ref)
          pl.debug_print("Single int", debug_int)
          pl.debug_print("Single float", debug_float)
          pl.debug_print("No values")

    compiled_kernel = jax.jit(
        kernel,
        compiler_options={
            # TODO(slebedev): This should not be necessary.
            "xla_sc_force_aligned_buffers": "false",
        },
    )
    with jtu.capture_stderr() as get_output:
      jax.block_until_ready(compiled_kernel(int32s, int16s, int8s))
    self.assertIn("s32 array, data: s32", get_output())
    self.assertIn(
        "{ " + ", ".join(map(str, range(nl, 2 * nl))) + " }", get_output()
    )
    self.assertIn("s16 array, data: s16", get_output())
    self.assertIn(
        "{ " + ", ".join(map(str, range(2 * nl, 4 * nl))) + " }", get_output()
    )
    self.assertIn("s8 array, data: s8", get_output())
    self.assertIn(
        "{ " + ", ".join(map(str, range(4 * nl, 8 * nl))) + " }", get_output()
    )
    self.assertIn("Single int", get_output())
    self.assertIn(str(debug_int), get_output())
    self.assertIn("Single float", get_output())
    self.assertIn(str(debug_float), get_output())
    self.assertIn("No values", get_output())

  def test_mpmd_print(self):
    if jtu.is_device_tpu(8, "i"):
      self.skipTest("Scalar subcore mesh is not supported on TPU v8i.")
    v_mesh = plsc.VectorSubcoreMesh(
        core_axis_name="core",
        subcore_axis_name="subcore",
        num_cores=self.sc_info.num_cores,
    )
    s_mesh = plsc.ScalarSubcoreMesh(
        axis_name="core", num_cores=self.sc_info.num_cores
    )

    nl = self.num_lanes
    x = jnp.arange(nl, dtype=jnp.int32)

    def vector_subcore_fn(x_hbm_ref, out_hbm_ref):
      del x_hbm_ref, out_hbm_ref
      pl.debug_print("From SCV")

    def scalar_subcore_fn(x_hbm_ref, out_hbm_ref):
      del x_hbm_ref, out_hbm_ref
      pl.debug_print("From SCS")

    def kernel(x):
      return mpmd.mpmd_map(
          [(v_mesh, vector_subcore_fn), (s_mesh, scalar_subcore_fn)],
          out_types=jax.ShapeDtypeStruct.like(x),
      )(x)

    compiled_kernel = jax.jit(kernel)

    with jtu.capture_stderr() as get_output:
      jax.block_until_ready(compiled_kernel(x))

    self.assertIn("From SCV", get_output())
    self.assertIn("From SCS", get_output())

  @parameterized.parameters(1, 2, 4)
  def test_subcore_parallel_logging(self, num_subcores):
    if jtu.is_device_tpu(8, "i"):
      self.skipTest("TODO(b/535267274): Fix logger.")
    nl = self.num_lanes
    x = jnp.arange(num_subcores * nl, dtype=jnp.int32).reshape(-1, nl)

    @jax.jit
    @self.vector_subcore_kernel(
        out_shape=x,
        mesh=plsc.VectorSubcoreMesh(
            core_axis_name="core",
            subcore_axis_name="subcore",
            num_cores=1,
            num_subcores=num_subcores,
        ),
    )
    def kernel(in_ref, out_ref):
      del in_ref, out_ref  # Unused.
      pl.debug_print("Executing subcore")

    with jtu.capture_stderr() as get_output:
      jax.block_until_ready(kernel(x))

    self.assertEqual(get_output().count("Executing subcore"), num_subcores)


class VectorSubcoreTest(PallasSCTest):

  # Used for testing masked loads and stores below
  MASK_FNS = [lambda x: x < 4, lambda x: x >= 4, lambda x: x % 2 == 0]

  @parameterized.product(
      dtype=[jnp.int32, jnp.float32], op=[jnp.add, jnp.subtract]
  )
  def test_add_sub_one(self, dtype, op):
    x = jnp.arange(self.num_lanes, dtype=dtype)

    @self.vector_subcore_kernel(out_shape=x)
    def kernel(x_ref, o_ref):
      x = x_ref[...]
      o_ref[...] = op(x, 1)

    np.testing.assert_array_equal(kernel(x), op(x, 1))

  def test_float_ne_nan(self):
    x = jnp.resize(jnp.array([jnp.nan, 1.0, jnp.nan, 2.0]), self.num_lanes)
    y = jnp.resize(jnp.array([jnp.nan, jnp.nan, 1.0, 2.0]), self.num_lanes)

    @self.vector_subcore_kernel(
        out_shape=jax.ShapeDtypeStruct(x.shape, jnp.int32)
    )
    def kernel(x_ref, y_ref, o_ref):
      o_ref[...] = jnp.where(x_ref[...] != y_ref[...], 1, 0)

    np.testing.assert_array_equal(kernel(x, y), jnp.where(x != y, 1, 0))

  def test_add_one_block_specs(self):
    num_steps = 4
    size = 128 if self.USE_TC_TILING else self.num_lanes
    x = jnp.arange(num_steps * size, dtype=jnp.int32)

    @self.vector_subcore_kernel(
        out_shape=x,
        grid=(num_steps,),
        out_specs=pl.BlockSpec([size], lambda i: i),
        in_specs=[pl.BlockSpec([size], lambda i: i)],
    )
    def kernel(x_ref, o_ref):
      @pl.loop(0, x_ref.size, step=self.num_lanes)
      def _(i):
        s = pl.ds(i, self.num_lanes)
        o_ref[s] = x_ref[s] + 1

    np.testing.assert_array_equal(kernel(x), x + 1)

  @parameterized.product(
      dtype=[
          # fmt: off
          "int32", "uint32", "float32", "int16", "uint16", "float16",
          "bfloat16", "int8", "uint8"
          # fmt: on
      ]
  )
  @jtu.thread_unsafe_test(condition=not htu.hypothesis_is_thread_safe())
  @hp.given(hps.data())
  def test_slicing(self, dtype, data):
    self.skip_if_tc_tiling()
    out_shape = data.draw(
        hps.sampled_from(sc_core.supported_shapes(dtype)), label="out_shape"
    )
    minor_scale = data.draw(hps.sampled_from([1, 2, 4]), label="minor_scale")

    out_minor = out_shape[-1]
    in_minor = out_minor * minor_scale
    in_shape = (*out_shape[:-1], in_minor)
    indices = [
        slice(i * out_minor, (i + 1) * out_minor) for i in range(minor_scale)
    ]

    @self.vector_subcore_kernel(
        out_shape=jax.ShapeDtypeStruct(shape=out_shape, dtype=dtype),
    )
    def kernel(x_ref, o_ref):
      o_ref[...] = sum(x_ref[..., idx] for idx in indices)

    x = jnp.arange(math.prod(in_shape), dtype=dtype).reshape(in_shape)
    np.testing.assert_array_equal(
        kernel(x), sum(x[..., idx] for idx in indices)
    )

  def test_odd_load_store(self):
    @self.vector_subcore_kernel(
        out_shape=jax.ShapeDtypeStruct(shape=(100,), dtype=jnp.int32)
    )
    def kernel(x_ref, o_ref):
      o_ref[...] = x_ref[...]

    x = jnp.arange(100)
    np.testing.assert_array_equal(kernel(x), x)

  @parameterized.product(major_dim=[2, 3, 4])
  def test_get_index(self, major_dim):
    @self.vector_subcore_kernel(
        out_shape=jax.ShapeDtypeStruct(shape=(self.num_lanes,), dtype=jnp.int32)
    )
    def kernel(x_ref, o_ref):
      o_ref[...] = lax.fori_loop(
          1, major_dim, lambda i, acc: acc + x_ref[i], x_ref[0]
      )

    x = jnp.arange(self.num_lanes * major_dim).reshape(major_dim, self.num_lanes)
    np.testing.assert_array_equal(kernel(x), x.sum(axis=0))

  def test_get_multi_index(self):
    @self.vector_subcore_kernel(
        out_shape=jax.ShapeDtypeStruct(shape=(self.num_lanes,), dtype=jnp.int32)
    )
    def kernel(x_ref, o_ref):
      o_ref[...] = jnp.zeros_like(o_ref)
      for i, j in itertools.product(*map(range, x_ref.shape[:-1])):
        o_ref[...] += x_ref.at[i][j]

    x = jnp.arange(3 * 4 * self.num_lanes).reshape(3, 4, self.num_lanes)
    np.testing.assert_array_equal(kernel(x), x.sum(axis=(0, 1)))

  @jtu.thread_unsafe_test(condition=not htu.hypothesis_is_thread_safe())
  @hp.given(hps.data())
  @hp.settings(
      suppress_health_check=[
          *hp.settings.default.suppress_health_check,
          hp.HealthCheck.filter_too_much,
      ]
  )
  def test_block_spec_untiled_slicing(self, data):
    self.skipTest(
        "Test uncovers a bug: @reproduce_failure('6.80.0', b'AAEBAQAAAAA=')"
    )
    slice_shape = data.draw(
        hps.lists(
            hps.integers(1, 3), min_size=(1 + self.USE_TC_TILING), max_size=4
        )
    )
    if self.USE_TC_TILING:
      slice_shape[-2] *= self.num_lanes
      slice_shape[-1] *= 128
    else:
      slice_shape[-1] *= self.num_lanes
    max_elems = 12000 if jtu.is_device_tpu(6, "e") else 25000
    hp.assume(math.prod(slice_shape) <= max_elems)  # Avoid OOMs.
    rank = len(slice_shape)
    offsets = data.draw(
        hps.lists(hps.integers(0, 4), min_size=rank, max_size=rank)
    )
    full_shape = tuple(s * (o + 2) for s, o in zip(slice_shape, offsets))

    def nd_loop(bounds, body, *, _idxs = ()):
      if not bounds:
        body(*_idxs)
        return
      bound, *other_bounds = bounds
      def _loop_body(i, _):
        nd_loop(other_bounds, body, _idxs=(*_idxs, i))
      jax.lax.fori_loop(0, bound, _loop_body, None)

    @self.vector_subcore_kernel(
        out_shape=jax.ShapeDtypeStruct(shape=slice_shape, dtype=jnp.int32),
        in_specs=[pl.BlockSpec(slice_shape, lambda: offsets)],
    )
    def kernel(x_ref, o_ref):
      slice_vec_shape = (
          *slice_shape[:-1],
          slice_shape[-1] // self.num_lanes,
      )

      def copy(*idxs):
        idxs = (*idxs[:-1], pl.ds(idxs[-1] * self.num_lanes, self.num_lanes))
        o_ref[idxs] = x_ref[idxs]

      nd_loop(slice_vec_shape, copy)

    x = jnp.arange(math.prod(full_shape)).reshape(full_shape)
    np_slc = tuple(slice(o * s, (o + 1) * s) for o, s in zip(offsets, slice_shape))
    np.testing.assert_array_equal(kernel(x), x[np_slc])

  @parameterized.product(major_dim=[2, 3, 4])
  def test_swap_index(self, major_dim):
    @self.vector_subcore_kernel(
        out_shape=jax.ShapeDtypeStruct(
            shape=(major_dim, self.num_lanes), dtype=jnp.int32
        ),
    )
    def kernel(x_ref, o_ref):
      @pl.loop(0, major_dim)
      def _(i):
        o_ref[major_dim - 1 - i] = x_ref[i]

    x = jnp.arange(major_dim * self.num_lanes).reshape(major_dim, self.num_lanes)
    np.testing.assert_array_equal(kernel(x), x[::-1])

  @parameterized.product(
      shape_type=["vector", "2vector", "matrix", "2matrix", "3d"]
  )
  def test_scatter_major(self, shape_type):
    if jtu.is_device_tpu(8, "i"):
      self.skipTest("HBM4B is not supported on TPU v8i.")
    nl = self.num_lanes
    shape = {
        "vector": (nl,),
        "2vector": (2 * nl,),
        "matrix": (nl, nl),
        "2matrix": (2 * nl, nl),
        "3d": (nl, 2 * nl, nl),
    }[shape_type]
    self.skip_if_tc_tiling()
    x = jnp.arange(math.prod(shape)).reshape(shape)
    major_dim, *_ = shape
    indices = jax.random.permutation(jax.random.key(42), jnp.arange(major_dim))

    @self.vector_subcore_kernel(
        out_shape=x, out_specs=pl.BlockSpec(memory_space=pltpu.HBM)
    )
    def kernel(x_ref, indices_ref, o_hbm_ref):
      @functools.partial(pl.run_scoped, sem=pltpu.SemaphoreType.DMA)
      def _(sem):
        pltpu.async_copy(x_ref, o_hbm_ref.at[indices_ref], sem).wait()

    np.testing.assert_array_equal(
        kernel(x, indices), jnp.empty_like(x).at[indices].set(x)
    )

  @parameterized.parameters(0, -3, 3)
  def test_scatter_1d_array(self, delta):
    if delta and not jtu.is_libtpu_at_least("0.0.54"):
      self.skipTest("Requires libtpu >= 0.0.54")
    if jtu.is_device_tpu(8, "i"):
      self.skipTest("HBM4B is not supported on TPU v8i.")
    nl = self.num_lanes
    n = nl + delta
    x = jnp.arange(2 * nl if delta else nl, dtype=jnp.int32)
    indices = jax.random.permutation(jax.random.key(42), x)

    @self.vector_subcore_kernel(
        out_shape=x, out_specs=pl.BlockSpec(memory_space=pltpu.HBM)
    )
    def kernel(x_ref, indices_ref, o_hbm_ref):
      pltpu.sync_copy(x_ref.at[:n], o_hbm_ref.at[indices_ref[:n]])

    np.testing.assert_array_equal(kernel(x, indices)[indices[:n]], x[:n])

  def test_addupdate_scatter_core_memory_space(self):

    # Regression test ensuring that we can addupdate_scatter into a VMEM ref
    # associated to a vector subcore memory space.
    mesh = plsc.VectorSubcoreMesh(core_axis_name="core",
                                  subcore_axis_name="subcore",
                                  num_cores=1)
    info = plsc.get_sparse_core_info()
    shape = (info.num_lanes,)
    dtype = jnp.int32
    @pl.kernel(
        out_type=jax.ShapeDtypeStruct(shape, dtype),
        mesh=mesh,
        scratch_types=[pltpu.VMEM(shape, dtype) @ mesh],
    )
    def kernel(output_ref, scratch):
      scratch[...] = jnp.zeros_like(scratch)
      plsc.addupdate_scatter(
          scratch, [jnp.arange(info.num_lanes)], jnp.ones(info.num_lanes, dtype)
      )
      pltpu.sync_copy(scratch, output_ref)

    np.testing.assert_array_equal(kernel(), jnp.ones(shape, dtype))

  def test_scatter_1d_array_from_transformed_src(self):
    if jtu.is_device_tpu(8, "i"):
      self.skipTest("HBM4B is not supported on TPU v8i.")
    x = jnp.arange(2 * self.num_lanes).reshape(2, -1)
    indices = jax.random.permutation(jax.random.key(42), jnp.arange(self.num_lanes))

    @self.vector_subcore_kernel(
        out_shape=x[0], out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
    )
    def kernel(x_ref, indices_ref, o_hbm_ref):
      pltpu.sync_copy(x_ref.at[0], o_hbm_ref.at[indices_ref[...]])

    np.testing.assert_array_equal(
        kernel(x, indices), jnp.empty_like(x[0]).at[indices].set(x[0])
    )

  @parameterized.parameters(
      ("ref", 0), ("array", 0), ("array", -3), ("array", 3)
  )
  def test_gather_1d(self, kind, delta):
    if delta and not jtu.is_libtpu_at_least("0.0.54"):
      self.skipTest("Requires libtpu >= 0.0.54")
    if jtu.is_device_tpu(8, "i"):
      self.skipTest("HBM4B is not supported on TPU v8i.")
    nl = self.num_lanes
    n = nl + delta
    x = jnp.arange(2 * nl if delta else nl, dtype=jnp.int32)
    indices = jax.random.permutation(jax.random.key(42), x)

    @self.vector_subcore_kernel(
        out_shape=x,
        in_specs=(
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
        ),
    )
    def kernel(x_hbm_ref, indices_ref, o_ref):
      indices = indices_ref if kind == "ref" else indices_ref[:n]
      pltpu.sync_copy(x_hbm_ref.at[indices], o_ref.at[:n])

    np.testing.assert_array_equal(kernel(x, indices)[:n], x[indices[:n]])

  def test_gather_1d_with_filter(self):
    if jtu.is_device_tpu(8, "i"):
      self.skipTest("HBM4B is not supported on TPU v8i.")
    x = jnp.arange(self.num_lanes)
    indices = jax.random.permutation(jax.random.key(42), x)

    @self.vector_subcore_kernel(
        out_shape=x,
        in_specs=(
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
        ),
    )
    def kernel(x_hbm_ref, indices_ref, o_ref):
      o_ref[...] = lax.broadcast(-100_000, o_ref.shape)
      pltpu.sync_copy(
          x_hbm_ref.at[plsc.Indices(indices_ref, ignored_value=4)], o_ref
      )

    expected = x[indices].at[indices == 4].set(-100_000)
    np.testing.assert_array_equal(kernel(x, indices), expected)

  @parameterized.product(kind=["ref", "array"])
  def test_gather_1d_to_transformed_dst(self, kind):
    if jtu.is_device_tpu(8, "i"):
      self.skipTest("HBM4B is not supported on TPU v8i.")
    x = jnp.arange(self.num_lanes)
    indices = jax.random.permutation(jax.random.key(42), x)

    @self.vector_subcore_kernel(
        out_shape=jax.ShapeDtypeStruct(
            shape=(2, self.num_lanes), dtype=jnp.int32
        ),
        in_specs=(
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
        ),
    )
    def kernel(x_hbm_ref, indices_ref, o_ref):
      indices = indices_ref if kind == "ref" else indices_ref[...]
      pltpu.sync_copy(x_hbm_ref.at[indices], o_ref.at[0])

    np.testing.assert_array_equal(kernel(x, indices)[0], x[indices])

  def test_large_gather_1d(self):
    if jtu.is_device_tpu(8, "i"):
      self.skipTest("HBM4B is not supported on TPU v8i.")

    x = jnp.arange(1024)
    indices = jax.random.permutation(jax.random.key(42), x)

    @self.vector_subcore_kernel(
        out_shape=jax.ShapeDtypeStruct(shape=x.shape, dtype=x.dtype),
        in_specs=(
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
        ),
    )
    def kernel(x_hbm_ref, indices_ref, o_ref):
      pltpu.sync_copy(x_hbm_ref.at[indices_ref], o_ref)

    np.testing.assert_array_equal(kernel(x, indices), x[indices])

  def test_gather_1d_with_indexing(self):
    if jtu.is_device_tpu(8, "i"):
      self.skipTest("HBM4B is not supported on TPU v8i.")
    self.skip_if_tc_tiling("Small 1d gather does not work on TC tiling.")
    x = jnp.arange(4 * 4 * self.num_lanes).reshape(4, 4, self.num_lanes)
    indices = jax.random.permutation(
        jax.random.key(42), jnp.arange(self.num_lanes)
    )

    @self.vector_subcore_kernel(
        out_shape=jax.ShapeDtypeStruct(shape=(self.num_lanes,), dtype=jnp.int32),
        in_specs=(
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
        ),
    )
    def kernel(x_hbm_ref, indices_ref, o_ref):
      pltpu.sync_copy(x_hbm_ref.at[1, 2].at[indices_ref], o_ref)

    np.testing.assert_array_equal(kernel(x, indices), x[1, 2, indices])

  def test_gather_2d_with_indexing(self):
    x = jnp.arange(4 * 16 * 128).reshape(4, 16, 128)
    indices = jax.random.permutation(jax.random.key(42), jnp.arange(8))

    @self.vector_subcore_kernel(
        out_shape=jax.ShapeDtypeStruct(shape=(8, 128,), dtype=jnp.int32),
        in_specs=(
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
        ),
    )
    def kernel(x_hbm_ref, indices_ref, o_ref):
      pltpu.sync_copy(x_hbm_ref.at[1, pl.ds(8, 8), :].at[indices_ref], o_ref)

    np.testing.assert_array_equal(kernel(x, indices), x[1, 8:][indices])

  @parameterized.parameters(None, 20, 12, 7, 25)
  def test_gather_2d_with_col_slice(self, n_indices):
    if not self.USE_TC_TILING:
      self.skipTest("Test only works under TC tiling.")

    n_indices = self.num_lanes if n_indices is None else n_indices
    x = jnp.arange(n_indices * 4096, dtype=jnp.int32).reshape(n_indices, 4096)
    indices = jax.random.permutation(jax.random.key(42), jnp.arange(n_indices))

    @self.vector_subcore_kernel(
        out_shape=jax.ShapeDtypeStruct(
            shape=(n_indices, 1024), dtype=jnp.int32
        ),
        in_specs=(
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
        ),
    )
    def kernel(x_hbm_ref, indices_ref, o_ref):
      pltpu.sync_copy(x_hbm_ref.at[indices_ref, pl.ds(128, 1024)], o_ref)

    np.testing.assert_array_equal(kernel(x, indices), x[indices, 128:1152])

  @parameterized.parameters(None, 20, 12, 7, 25)
  def test_scatter_2d_with_col_slice(self, n_indices):
    if not self.USE_TC_TILING:
      self.skipTest("Test only works under TC tiling.")
    n_indices = self.num_lanes if n_indices is None else n_indices
    x = jnp.arange(n_indices * 1024, dtype=jnp.int32).reshape(n_indices, 1024)
    indices = jax.random.permutation(jax.random.key(42), jnp.arange(n_indices))

    @self.vector_subcore_kernel(
        out_shape=jax.ShapeDtypeStruct(
            shape=(n_indices, 4096), dtype=jnp.int32
        ),
        in_specs=(
            pl.BlockSpec(memory_space=pltpu.VMEM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
        ),
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
    )
    def kernel(x_ref, indices_ref, o_hbm_ref):
      pltpu.sync_copy(x_ref, o_hbm_ref.at[indices_ref, pl.ds(128, 1024)])

    np.testing.assert_array_equal(
        kernel(x, indices)[:, 128:1152],
        jnp.empty_like(x).at[indices].set(x),
    )

  def test_gather_1d_with_indexed_ref(self):
    if jtu.is_device_tpu(8, "i"):
      self.skipTest("HBM4B is not supported on TPU v8i.")
    x = jnp.arange(16)
    indices = jax.random.permutation(jax.random.key(42), jnp.arange(16))

    @self.vector_subcore_kernel(
        out_shape=jax.ShapeDtypeStruct(shape=(8,), dtype=jnp.int32),
        in_specs=(
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
        ),
    )
    def kernel(x_hbm_ref, indices_ref, o_ref):
      pltpu.sync_copy(x_hbm_ref.at[indices_ref.at[:indices.size // 2]], o_ref)

    np.testing.assert_array_equal(
        kernel(x, indices), x[indices[:indices.size // 2]]
    )

  def test_gather_1d_with_dynamically_sized_ref(self):
    if jtu.is_device_tpu(8, "i"):
      self.skipTest("HBM4B is not supported on TPU v8i.")
    self.skip_if_tc_tiling()
    x = jnp.arange(16)
    indices = jax.random.permutation(jax.random.key(42), jnp.arange(16))

    @self.vector_subcore_kernel(
        out_shape=jax.ShapeDtypeStruct(shape=(8,), dtype=jnp.int32),
        grid=(1,),
        in_specs=(
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
        ),
    )
    def kernel(x_hbm_ref, indices_ref, o_ref):
      pid = pl.program_id(0)  # Always zero.
      num_indices = pid + indices_ref.size // 2
      pltpu.sync_copy(
          x_hbm_ref.at[indices_ref.at[pl.ds(num_indices)]],
          o_ref.at[pl.ds(0, num_indices)],
      )

    np.testing.assert_array_equal(
        kernel(x, indices), x[indices[: indices.size // 2]]
    )

  def test_gather_1d_with_dynamically_sized_2d_ref(self):
    if jtu.is_device_tpu(8, "i"):
      self.skipTest("HBM4B is not supported on TPU v8i.")
    self.skip_if_tc_tiling()

    x = jnp.arange(16)
    indices = jax.random.permutation(
        jax.random.key(42), jnp.arange(2 * 16).reshape(2, -1), axis=1
    )

    @self.vector_subcore_kernel(
        out_shape=jax.ShapeDtypeStruct(
            shape=(indices.size // 4,), dtype=jnp.int32
        ),
        grid=(1,),
        in_specs=(
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
        ),
    )
    def kernel(x_hbm_ref, indices_ref, o_ref):
      pid = pl.program_id(0)  # Always zero.
      num_indices = pid + indices_ref.size // 4
      pltpu.sync_copy(
          x_hbm_ref.at[indices_ref.at[pid, pl.ds(0, num_indices)]],
          o_ref.at[pl.ds(0, num_indices)],
      )

    np.testing.assert_array_equal(
        kernel(x, indices), x[indices[0, : indices.size // 4]]
    )

  def test_invalid_gather_nd_indices(self):
    if not self.USE_TC_TILING:
      self.skipTest("Test only works under TC tiling.")

    x = jax.ShapeDtypeStruct((16, 1024), dtype=jnp.int32)
    indices = jax.ShapeDtypeStruct((1, 32), dtype=jnp.int32)

    @self.vector_subcore_kernel(
        out_shape=jax.ShapeDtypeStruct(shape=(1, 32, 1024), dtype=jnp.int32),
        in_specs=(
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
        ),
    )
    def kernel(x_hbm_ref, indices_ref, o_ref):
      pltpu.sync_copy(x_hbm_ref.at[indices_ref], o_ref)

    msg = "Only 1D indices are supported by scatter/gather"
    with self.assertRaisesRegex(NotImplementedError, msg):
      jax.jit(kernel).lower(x, indices)

  def test_invalid_gather_1d_with_extra_transforms(self):
    x = jnp.arange(8)
    indices = jax.random.permutation(jax.random.key(42), x)

    @self.vector_subcore_kernel(
        out_shape=jax.ShapeDtypeStruct(shape=x.shape, dtype=jnp.int32),
        in_specs=(
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
        ),
    )
    def kernel(x_hbm_ref, indices_ref, o_ref):
      pltpu.sync_copy(x_hbm_ref.at[indices_ref].reshape(o_ref.size), o_ref)

    with self.assertRaisesRegex(
        NotImplementedError, "cannot have any transforms following the indexer"
    ):
      kernel(x, indices)

  def test_invalid_gather_1d_with_indexed_destination(self):
    x = jnp.arange(8)
    indices = jax.random.permutation(jax.random.key(42), x)

    @self.vector_subcore_kernel(
        out_shape=jax.ShapeDtypeStruct(shape=x.shape, dtype=jnp.int32),
        in_specs=(
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
        ),
    )
    def kernel(x_hbm_ref, indices_ref, o_ref):
      pltpu.sync_copy(x_hbm_ref.at[indices_ref], o_ref.at[indices_ref])

    with self.assertRaisesRegex(ValueError, "source ref can be indexed"):
      kernel(x, indices)

  def test_invalid_gather_1d_memory_space(self):
    x = jnp.arange(8)
    indices = jax.random.permutation(jax.random.key(42), x)

    @self.vector_subcore_kernel(
        out_shape=jax.ShapeDtypeStruct(shape=x.shape, dtype=jnp.int32),
        in_specs=(
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
        ),
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
    )
    def kernel(x_hbm_ref, indices_ref, o_ref):
      pltpu.sync_copy(x_hbm_ref.at[indices_ref], o_ref)

    with self.assertRaisesRegex(
        NotImplementedError, "from HBM to HBM is not supported"
    ):
      kernel(x, indices)

  def test_invalid_gather_1d_offsets_memory_space(self):
    x = jnp.arange(8)
    indices = jax.random.permutation(jax.random.key(42), x)

    @self.vector_subcore_kernel(
        out_shape=jax.ShapeDtypeStruct(shape=x.shape, dtype=jnp.int32),
        in_specs=(
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ),
    )
    def kernel(x_hbm_ref, indices_ref, o_ref):
      pltpu.sync_copy(x_hbm_ref.at[indices_ref], o_ref)

    with self.assertRaisesRegex(NotImplementedError, "must be in VMEM, got HBM"):
      kernel(x, indices)

  @parameterized.parameters(False, True)
  def test_load_gather_1d(self, use_core_memory_space):
    x = jnp.arange(self.num_lanes)
    indices = jax.random.permutation(
        jax.random.key(42), jnp.arange(self.num_lanes)
    )
    mesh = plsc.VectorSubcoreMesh(
        core_axis_name="core", subcore_axis_name="subcore", num_cores=1
    )
    scratch = pltpu.VMEM.like(x)
    if use_core_memory_space:
      scratch = scratch @ mesh

    @self.vector_subcore_kernel(
        out_shape=x, mesh=mesh, scratch_shapes=[scratch]
    )
    def kernel(x_ref, indices_ref, o_ref, scratch_ref):
      scratch_ref[...] = x_ref[...]
      o_ref[...] = plsc.load_gather(scratch_ref, [indices_ref[...]])

    np.testing.assert_array_equal(kernel(x, indices), x[indices])

  def test_load_gather_2d(self):
    x = jnp.arange(self.num_lanes * self.num_lanes).reshape(self.num_lanes, -1)
    indices0 = indices1 = jax.random.permutation(
        jax.random.key(42), jnp.arange(self.num_lanes)
    )

    @self.vector_subcore_kernel(
        out_shape=jax.ShapeDtypeStruct((self.num_lanes,), x.dtype),
    )
    def kernel(x_ref, indices0_ref, indices1_ref, o_ref):
      o_ref[...] = plsc.load_gather(
          x_ref, [indices0_ref[...], indices1_ref[...]]
      )

    np.testing.assert_array_equal(
        kernel(x, indices0, indices1), x[indices0, indices1]
    )

  def test_load_gather_with_indexing(self):
    num_steps = 4
    x = jnp.arange(num_steps * self.num_lanes).reshape(num_steps, self.num_lanes)
    indices = jax.random.permutation(
        jax.random.key(42), jnp.arange(self.num_lanes)
    )

    @self.vector_subcore_kernel(
        out_shape=x,
    )
    def kernel(x_ref, indices_ref, o_ref):
      indices = indices_ref[...]
      for i in range(num_steps):
        o_ref[i] = plsc.load_gather(x_ref.at[i], [indices])

    out = kernel(x, indices)
    for i in range(num_steps):
      np.testing.assert_array_equal(out[i], x[i][indices])

  @parameterized.parameters(*MASK_FNS)
  def test_load_gather_masked(self, mask_fn):
    x = jnp.arange(self.num_lanes)
    indices = jax.random.permutation(
        jax.random.key(42), jnp.arange(self.num_lanes)
    )

    @self.vector_subcore_kernel(
        out_shape=x,
    )
    def kernel(x_ref, indices_ref, o_ref):
      o_ref[...] = plsc.load_gather(
          x_ref, [indices_ref[...]], mask=mask_fn(x_ref[...])
      )

    mask = mask_fn(x)
    np.testing.assert_array_equal(kernel(x, indices)[mask], x[indices][mask])

  def test_load_gather_invalid_mask_dtype(self):
    x = jnp.arange(self.num_lanes)
    indices = jax.random.permutation(
        jax.random.key(42), jnp.arange(self.num_lanes)
    )

    @self.vector_subcore_kernel(out_shape=x)
    def kernel(x_ref, indices_ref, o_ref):
      o_ref[...] = plsc.load_gather(
          x_ref, [indices_ref[...]], mask=x_ref[...]
      )

    with self.assertRaisesRegex(TypeError, "Mask must be a boolean array"):
      kernel(x, indices)

  def test_store_scatter(self):
    x = jnp.arange(self.num_lanes)
    indices = jax.random.permutation(
        jax.random.key(42), jnp.arange(self.num_lanes)
    )

    @self.vector_subcore_kernel(
        out_shape=x,
    )
    def kernel(x_ref, indices_ref, o_ref):
      plsc.store_scatter(o_ref, [indices_ref[...]], x_ref[...])

    np.testing.assert_array_equal(
        kernel(x, indices), jnp.zeros_like(x).at[indices].set(x)
    )

  @parameterized.parameters(*MASK_FNS)
  def test_store_scatter_masked(self, mask_fn):
    x = jnp.arange(self.num_lanes)
    indices = jax.random.permutation(
        jax.random.key(42), jnp.arange(self.num_lanes)
    )

    @self.vector_subcore_kernel(
        out_shape=x,
    )
    def kernel(x_ref, indices_ref, o_ref):
      x = x_ref[...]
      o_ref[...] = jnp.zeros_like(o_ref)
      plsc.store_scatter(o_ref, [indices_ref[...]], x, mask=mask_fn(x))

    mask = mask_fn(x)
    np.testing.assert_array_equal(
        kernel(x, indices),
        jnp.zeros_like(x).at[indices[mask]].set(x[mask]),
    )

  def test_store_scatter_invalid_mask_dtype(self):
    x = jnp.arange(self.num_lanes)
    indices = jax.random.permutation(
        jax.random.key(42), jnp.arange(self.num_lanes)
    )

    @self.vector_subcore_kernel(out_shape=x)
    def kernel(x_ref, indices_ref, o_ref):
      plsc.store_scatter(o_ref, [indices_ref[...]], x_ref[...], mask=x_ref[...])

    with self.assertRaisesRegex(TypeError, "Mask must be a boolean array"):
      kernel(x, indices)

  def test_store_scatter_2d(self):
    num_steps = 4
    x = jnp.arange(num_steps * self.num_lanes).reshape(num_steps, self.num_lanes)
    indices = jax.random.permutation(
        jax.random.key(42), jnp.arange(self.num_lanes)
    )

    @self.vector_subcore_kernel(
        out_shape=x,
    )
    def kernel(x_ref, indices_ref, o_ref):
      indices = indices_ref[...]
      for i in range(num_steps):
        plsc.store_scatter(
            o_ref, [jnp.full(indices.shape, i), indices], x_ref[i])

    out = kernel(x, indices)
    for i in range(num_steps):
      np.testing.assert_array_equal(
          out[i], jnp.zeros_like(x[i]).at[indices].set(x[i])
      )

  @parameterized.parameters(*MASK_FNS)
  def test_addupdate_scatter(self, mask_fn):

    x = jnp.arange(self.num_lanes)
    indices = jax.random.permutation(
        jax.random.key(42), jnp.arange(self.num_lanes)
    )

    @self.vector_subcore_kernel(out_shape=x)
    def kernel(x_ref, indices_ref, o_ref):
      x = x_ref[...]
      o_ref[...] = jnp.ones_like(o_ref)
      plsc.addupdate_scatter(o_ref, [indices_ref[...]], x, mask=mask_fn(x))

    mask = mask_fn(x)
    np.testing.assert_array_equal(
        kernel(x, indices),
        jnp.ones_like(x).at[indices[mask]].add(x[mask]),
    )

  def _skip_if_no_vector_load_store_idx_add(self):
    if not hasattr(tpu, "VectorLoadStoreIdxAddOp"):
      self.skipTest(
          "Test requires a jaxlib with tpu.vector_load_store_idx_add."
      )
    if not jtu.is_libtpu_at_least("0.0.56"):
      self.skipTest("fetch_and_add_scatter requires libtpu >= 0.0.56.")
    if not jtu.is_device_tpu_at_least(6):
      self.skipTest("fetch_and_add_scatter requires TPU v6e+.")

  @parameterized.product(
      mask_fn=MASK_FNS,
      dtype=[jnp.int32, jnp.float32],
      needs_layout_passes=[False, True],
  )
  def test_fetch_and_add_scatter(self, mask_fn, dtype, needs_layout_passes):
    self._skip_if_no_vector_load_store_idx_add()
    init = (jnp.arange(self.num_lanes) + 10).astype(dtype)
    x = (jnp.arange(self.num_lanes) + 1).astype(dtype)
    indices = jax.random.permutation(
        jax.random.key(42), jnp.arange(self.num_lanes, dtype=jnp.int32)
    )

    @self.vector_subcore_kernel(
        out_shape=(x, x),
        compiler_params=pltpu.CompilerParams(
            needs_layout_passes=needs_layout_passes
        ),
    )
    def kernel(init_ref, x_ref, indices_ref, updated_ref, old_ref):
      val = x_ref[...]
      idx = indices_ref[...]
      updated_ref[...] = init_ref[...]
      old_ref[...] = plsc.fetch_and_add_scatter(
          updated_ref.at[idx], val, mask=mask_fn(idx)
      )

    mask = mask_fn(indices)
    updated, old = kernel(init, x, indices)
    np.testing.assert_array_equal(updated, init.at[indices[mask]].add(x[mask]))
    np.testing.assert_array_equal(old[mask], init[indices][mask])

  @staticmethod
  def _fetch_and_add_scatter_ref(init, indices, x, mask):
    expected_updated = np.array(init)
    expected_old = np.zeros_like(expected_updated)
    for i, (idx_val, add_val, active) in enumerate(
        zip(np.asarray(indices), np.asarray(x), np.asarray(mask))
    ):
      if active:
        expected_old[i] = expected_updated[idx_val]
        expected_updated[idx_val] += add_val
    return expected_updated, expected_old

  @parameterized.product(mask_fn=MASK_FNS, dtype=[jnp.int32, jnp.float32])
  def test_fetch_and_add_scatter_duplicate_indices(self, mask_fn, dtype):
    self._skip_if_no_vector_load_store_idx_add()
    positions = jnp.arange(self.num_lanes, dtype=jnp.int32)
    init = (positions + 40).astype(dtype)
    x = (positions + 1).astype(dtype)
    indices = (positions // 2) % 2

    @self.vector_subcore_kernel(out_shape=(x, x))
    def kernel(init_ref, x_ref, indices_ref, updated_ref, old_ref):
      pos = jnp.arange(self.num_lanes, dtype=jnp.int32)
      updated_ref[...] = init_ref[...]
      old_ref[...] = plsc.fetch_and_add_scatter(
          updated_ref.at[indices_ref[...]], x_ref[...], mask=mask_fn(pos)
      )

    mask = mask_fn(positions)
    updated, old = kernel(init, x, indices)
    expected_updated, expected_old = self._fetch_and_add_scatter_ref(
        init, indices, x, mask
    )
    np.testing.assert_array_equal(updated, expected_updated)
    np.testing.assert_array_equal(old[mask], expected_old[mask])

  def test_scatter_uint32_indices(self):
    init = jnp.arange(self.num_lanes, dtype=jnp.int32) + 10
    x = jnp.arange(self.num_lanes, dtype=jnp.int32) + 1
    indices = jax.random.permutation(
        jax.random.key(9), jnp.arange(self.num_lanes, dtype=jnp.uint32)
    )

    @self.vector_subcore_kernel(out_shape=init)
    def addupdate_kernel(init_ref, x_ref, indices_ref, out_ref):
      out_ref[...] = init_ref[...]
      plsc.addupdate_scatter(out_ref, [indices_ref[...]], x_ref[...])

    np.testing.assert_array_equal(
        addupdate_kernel(init, x, indices), init.at[indices].add(x)
    )

    self._skip_if_no_vector_load_store_idx_add()

    @self.vector_subcore_kernel(out_shape=(init, x))
    def fetch_add_kernel(init_ref, x_ref, indices_ref, updated_ref, old_ref):
      updated_ref[...] = init_ref[...]
      old_ref[...] = plsc.fetch_and_add_scatter(
          updated_ref.at[indices_ref[...]], x_ref[...]
      )

    updated, old = fetch_add_kernel(init, x, indices)
    np.testing.assert_array_equal(updated, init.at[indices].add(x))
    np.testing.assert_array_equal(old, init[indices])

  @parameterized.parameters(False, True)
  def test_fetch_and_add_scatter_2d(self, broadcast_row_idx):
    self._skip_if_no_vector_load_store_idx_add()
    num_steps = 4
    init = (
        jnp.arange(num_steps * self.num_lanes, dtype=jnp.int32).reshape(
            num_steps, self.num_lanes
        )
        + 100
    )
    x = jnp.arange(num_steps * self.num_lanes, dtype=jnp.int32).reshape(
        num_steps, self.num_lanes
    )
    indices = jax.random.permutation(
        jax.random.key(42), jnp.arange(self.num_lanes, dtype=jnp.int32)
    )

    @self.vector_subcore_kernel(out_shape=(x, x))
    def kernel(init_ref, x_ref, indices_ref, updated_ref, old_ref):
      idx = indices_ref[...]
      updated_ref[...] = init_ref[...]
      for i in range(num_steps):
        row_idx = (
            jnp.int32(i)
            if broadcast_row_idx
            else jnp.full(idx.shape, i, dtype=jnp.int32)
        )
        old_ref[i] = plsc.fetch_and_add_scatter(
            updated_ref.at[row_idx, idx], x_ref[i]
        )

    updated, old = kernel(init, x, indices)
    for i in range(num_steps):
      np.testing.assert_array_equal(updated[i], init[i].at[indices].add(x[i]))
      np.testing.assert_array_equal(old[i], init[i][indices])

  def test_fetch_and_add_scatter_core_memory_space(self):
    self._skip_if_no_vector_load_store_idx_add()
    mesh = plsc.VectorSubcoreMesh(
        core_axis_name="core", subcore_axis_name="subcore", num_cores=1
    )
    shape = (self.num_lanes,)
    dtype = jnp.int32

    @pl.kernel(
        out_type=(
            jax.ShapeDtypeStruct(shape, dtype),
            jax.ShapeDtypeStruct(shape, dtype),
        ),
        mesh=mesh,
        scratch_types=[
            pltpu.VMEM(shape, dtype) @ mesh,
            pltpu.VMEM(shape, dtype) @ mesh,
        ],
    )
    def kernel(updated_out_ref, old_out_ref, buf_ref, old_ref):
      buf_ref[...] = jnp.full(shape, 5, dtype)
      idx = jnp.arange(self.num_lanes, dtype=jnp.int32)
      old_ref[...] = plsc.fetch_and_add_scatter(
          buf_ref.at[idx], jnp.ones(shape, dtype)
      )
      pltpu.sync_copy(buf_ref, updated_out_ref)
      pltpu.sync_copy(old_ref, old_out_ref)

    updated, old = kernel()
    np.testing.assert_array_equal(updated, jnp.full(shape, 6, dtype))
    np.testing.assert_array_equal(old, jnp.full(shape, 5, dtype))

  @parameterized.parameters(*MASK_FNS)
  def test_fetch_and_add_scatter_multi_vreg(self, mask_fn):
    self._skip_if_no_vector_load_store_idx_add()
    size = 2 * self.num_lanes
    positions = jnp.arange(size, dtype=jnp.int32)
    init = positions + 20
    x = positions + 1
    indices = (positions // 2) % (self.num_lanes // 2)

    @self.vector_subcore_kernel(
        out_shape=(x, x),
        compiler_params=pltpu.CompilerParams(needs_layout_passes=True),
    )
    def kernel(init_ref, x_ref, indices_ref, updated_ref, old_ref):
      pos = jnp.arange(size, dtype=jnp.int32)
      updated_ref[...] = init_ref[...]
      old_ref[...] = plsc.fetch_and_add_scatter(
          updated_ref.at[indices_ref[...]], x_ref[...], mask=mask_fn(pos)
      )

    mask = mask_fn(positions)
    updated, old = kernel(init, x, indices)
    expected_updated, expected_old = self._fetch_and_add_scatter_ref(
        init, indices, x, mask
    )
    np.testing.assert_array_equal(updated, expected_updated)
    np.testing.assert_array_equal(old[mask], expected_old[mask])

  def test_fetch_and_add_scatter_transformed_ref(self):
    self._skip_if_no_vector_load_store_idx_add()
    init = (
        jnp.arange(2 * self.num_lanes, dtype=jnp.int32).reshape(
            2, self.num_lanes
        )
        + 30
    )
    x = jnp.arange(self.num_lanes, dtype=jnp.int32) + 1
    indices = jax.random.permutation(
        jax.random.key(11), jnp.arange(self.num_lanes, dtype=jnp.int32)
    )

    @self.vector_subcore_kernel(out_shape=(init, x))
    def kernel(init_ref, x_ref, indices_ref, updated_ref, old_ref):
      updated_ref[...] = init_ref[...]
      old_ref[...] = plsc.fetch_and_add_scatter(
          updated_ref.at[1].at[indices_ref[...]], x_ref[...]
      )

    updated, old = kernel(init, x, indices)
    np.testing.assert_array_equal(updated[0], init[0])
    np.testing.assert_array_equal(updated[1], init[1].at[indices].add(x))
    np.testing.assert_array_equal(old, init[1][indices])

  def test_fetch_and_add_scatter_invalid_args(self):
    x = jnp.arange(self.num_lanes, dtype=jnp.int32)
    indices = jnp.arange(self.num_lanes, dtype=jnp.int32)

    @self.vector_subcore_kernel(out_shape=x)
    def untransformed_ref(x_ref, o_ref):
      o_ref[...] = plsc.fetch_and_add_scatter(o_ref, x_ref[...])

    with self.assertRaisesRegex(TypeError, "must be a TransformedRef"):
      untransformed_ref(x)

    @self.vector_subcore_kernel(out_shape=x)
    def slice_index(x_ref, o_ref):
      o_ref[...] = plsc.fetch_and_add_scatter(o_ref.at[:], x_ref[...])

    with self.assertRaisesRegex(ValueError, "does not support slice indices"):
      slice_index(x)

    @self.vector_subcore_kernel(out_shape=x)
    def scalar_index(x_ref, o_ref):
      o_ref[...] = plsc.fetch_and_add_scatter(o_ref.at[0], x_ref[...])

    with self.assertRaisesRegex(ValueError, "requires 1-D array indices"):
      scalar_index(x)

    @self.vector_subcore_kernel(out_shape=x)
    def rank2_index(x_ref, o_ref):
      idx_2d = jnp.zeros((2, self.num_lanes), dtype=jnp.int32)
      o_ref[...] = plsc.fetch_and_add_scatter(o_ref.at[idx_2d], x_ref[...])

    with self.assertRaisesRegex(ValueError, "requires 1-D array indices"):
      rank2_index(x)

    @self.vector_subcore_kernel(out_shape=x)
    def ref_index(x_ref, indices_ref, o_ref):
      o_ref[...] = plsc.fetch_and_add_scatter(
          o_ref.at[indices_ref], x_ref[...]
      )

    with self.assertRaisesRegex(TypeError, "does not support Ref indices"):
      ref_index(x, indices)

    x_2d = jnp.zeros((2, self.num_lanes), dtype=jnp.int32)

    @self.vector_subcore_kernel(out_shape=(x_2d, x))
    def chained_indirect(x_ref, indices_ref, buf_ref, o_ref):
      idx = indices_ref[...]
      o_ref[...] = plsc.fetch_and_add_scatter(
          buf_ref.at[idx % 2].at[idx], x_ref[...]
      )

    with self.assertRaisesRegex(
        ValueError, "does not support chained indirect indexing"
    ):
      chained_indirect(x, indices)

    @self.vector_subcore_kernel(out_shape=x)
    def bad_mask_dtype(x_ref, indices_ref, o_ref):
      o_ref[...] = plsc.fetch_and_add_scatter(
          o_ref.at[indices_ref[...]], x_ref[...], mask=x_ref[...]
      )

    with self.assertRaisesRegex(TypeError, "Mask must be a boolean array"):
      bad_mask_dtype(x, indices)

    @self.vector_subcore_kernel(out_shape=x)
    def bad_mask_shape(x_ref, indices_ref, o_ref):
      o_ref[...] = plsc.fetch_and_add_scatter(
          o_ref.at[indices_ref[...]], x_ref[...], mask=jnp.ones((1,), jnp.bool)
      )

    with self.assertRaisesRegex(ValueError, "does not match expected shape"):
      bad_mask_shape(x, indices)

    @self.vector_subcore_kernel(out_shape=x)
    def bad_index_dtype(x_ref, o_ref):
      o_ref[...] = plsc.fetch_and_add_scatter(
          o_ref.at[jnp.zeros(x.shape, dtype=jnp.float32)], x_ref[...]
      )

    with self.assertRaisesRegex(
        TypeError, "Indices must be int32 or uint32 arrays"
    ):
      bad_index_dtype(x)

    @self.vector_subcore_kernel(out_shape=x)
    def bad_x_dtype(x_ref, indices_ref, o_ref):
      o_ref[...] = plsc.fetch_and_add_scatter(
          o_ref.at[indices_ref[...]], x_ref[...].astype(jnp.float32)
      )

    with self.assertRaisesRegex(TypeError, "val.dtype="):
      bad_x_dtype(x, indices)

    @self.vector_subcore_kernel(out_shape=x)
    def bad_x_shape(indices_ref, o_ref):
      o_ref[...] = plsc.fetch_and_add_scatter(
          o_ref.at[indices_ref[...]],
          jnp.ones((2 * self.num_lanes,), dtype=jnp.int32),
      )

    with self.assertRaisesRegex(ValueError, "does not match expected shape"):
      bad_x_shape(indices)

    bf16_x = jnp.zeros((self.num_lanes,), dtype=jnp.bfloat16)

    @self.vector_subcore_kernel(out_shape=bf16_x)
    def bad_ref_dtype(indices_ref, o_ref):
      o_ref[...] = plsc.fetch_and_add_scatter(
          o_ref.at[indices_ref[...]], jnp.zeros_like(bf16_x)
      )

    with self.assertRaisesRegex(TypeError, "must be int32 or float32"):
      bad_ref_dtype(indices)

    if not jtu.is_device_tpu_at_least(6):
      @self.vector_subcore_kernel(out_shape=x)
      def unsupported_generation(x_ref, indices_ref, o_ref):
        o_ref[...] = plsc.fetch_and_add_scatter(
            o_ref.at[indices_ref[...]], x_ref[...]
        )

      with self.assertRaisesRegex(
          NotImplementedError, r"only supported on TPU v6e\+"
      ):
        unsupported_generation(x, indices)
      return

    @self.vector_subcore_kernel(
        out_shape=x,
        scratch_shapes=[pltpu.SMEM((self.num_lanes,), jnp.int32)],
    )
    def bad_memory_space(x_ref, indices_ref, o_ref, smem_ref):
      o_ref[...] = plsc.fetch_and_add_scatter(
          smem_ref.at[indices_ref[...]], x_ref[...]
      )

    with self.assertRaisesRegex(ValueError, "only supports VMEM refs"):
      bad_memory_space(x, indices)

    multi_x = jnp.arange(2 * self.num_lanes, dtype=jnp.int32)

    @self.vector_subcore_kernel(
        out_shape=multi_x,
        compiler_params=pltpu.CompilerParams(needs_layout_passes=False),
    )
    def bad_multi_vreg_no_layout(o_ref):
      zeros = jnp.zeros((2 * self.num_lanes,), dtype=jnp.int32)
      _ = plsc.fetch_and_add_scatter(o_ref.at[zeros], zeros)

    with self.assertRaisesRegex(
        NotImplementedError, "Fetch and add scatter"
    ):
      bad_multi_vreg_no_layout()

  @parameterized.product(mask_fn=MASK_FNS, needs_layout_passes=[False, True])
  def test_load_expanded(self, mask_fn, needs_layout_passes):
    @self.vector_subcore_kernel(
        out_shape=jax.ShapeDtypeStruct(
            shape=(self.num_lanes,), dtype=jnp.int32
        ),
        compiler_params=pltpu.CompilerParams(
            needs_layout_passes=needs_layout_passes
        ),
    )
    def kernel(x_ref, o_ref):
      o_ref[...] = plsc.load_expanded(x_ref.at[...], mask=mask_fn(x_ref[...]))

    x = jnp.arange(self.num_lanes)
    mask = mask_fn(x)
    np.testing.assert_array_equal(kernel(x)[mask], x[: mask.sum()])

  @parameterized.parameters(*MASK_FNS)
  def test_load_expanded_2d(self, mask_fn):
    shape = (2, self.num_lanes)

    @self.vector_subcore_kernel(
        out_shape=jax.ShapeDtypeStruct(shape=shape, dtype=jnp.int32)
    )
    def kernel(x_ref, o_ref):
      o_ref[...] = plsc.load_expanded(x_ref.at[...], mask=mask_fn(x_ref[...]))

    x = jnp.arange(math.prod(shape), dtype=jnp.int32).reshape(shape)
    mask = mask_fn(x)
    out = kernel(x)
    # Every row is expanded independently of the others.
    for row in range(shape[0]):
      np.testing.assert_array_equal(
          out[row][mask[row]], x[row, : mask[row].sum()]
      )

  @parameterized.product(mask_fn=MASK_FNS, needs_layout_passes=[False, True])
  def test_store_compressed(self, mask_fn, needs_layout_passes):
    @self.vector_subcore_kernel(
        out_shape=jax.ShapeDtypeStruct(
            shape=(self.num_lanes,), dtype=jnp.int32
        ),
        compiler_params=pltpu.CompilerParams(
            needs_layout_passes=needs_layout_passes
        ),
    )
    def kernel(x_ref, o_ref):
      x = x_ref[...]
      plsc.store_compressed(o_ref.at[...], x, mask=mask_fn(x))

    x = jnp.arange(self.num_lanes)
    mask = mask_fn(x)
    np.testing.assert_array_equal(kernel(x)[: mask.sum()], x[mask])

  @parameterized.parameters(*MASK_FNS)
  def test_store_compressed_2d(self, mask_fn):
    shape = (2, self.num_lanes)

    @self.vector_subcore_kernel(
        out_shape=jax.ShapeDtypeStruct(shape=shape, dtype=jnp.int32)
    )
    def kernel(x_ref, o_ref):
      o_ref[...] = jnp.zeros_like(o_ref)
      x = x_ref[...]
      plsc.store_compressed(o_ref.at[...], x, mask=mask_fn(x))

    x = jnp.arange(math.prod(shape), dtype=jnp.int32).reshape(shape)
    mask = mask_fn(x)
    out = kernel(x)
    # Every row is compacted independently of the others.
    for row in range(shape[0]):
      np.testing.assert_array_equal(
          out[row, : mask[row].sum()], x[row][mask[row]]
      )

  def test_addupdate(self):
    @self.vector_subcore_kernel(
        out_shape=jax.ShapeDtypeStruct(
            shape=(self.num_lanes,), dtype=jnp.int32
        )
    )
    def kernel(o_ref):
      o_ref[...] = jnp.zeros_like(o_ref)
      for i in range(self.num_lanes):
        plsc.addupdate(o_ref.at[...], lax.broadcast(i, o_ref.shape))

    np.testing.assert_array_equal(
        kernel(),
        jnp.full(self.num_lanes, jnp.arange(self.num_lanes).sum()),
    )

  @parameterized.product(mask_fn=MASK_FNS, needs_layout_passes=[False, True])
  def test_addupdate_compressed(self, mask_fn, needs_layout_passes):
    @self.vector_subcore_kernel(
        out_shape=jax.ShapeDtypeStruct(
            shape=(self.num_lanes,), dtype=jnp.int32
        ),
        compiler_params=pltpu.CompilerParams(
            needs_layout_passes=needs_layout_passes
        ),
    )
    def kernel(x_ref, o_ref):
      o_ref[...] = jnp.zeros_like(o_ref)
      for i in range(self.num_lanes):
        plsc.addupdate_compressed(
            o_ref.at[...],
            lax.broadcast(i, o_ref.shape),
            mask=mask_fn(x_ref[...]),
        )

    x = jnp.arange(self.num_lanes)
    mask = mask_fn(x)
    np.testing.assert_array_equal(
        kernel(x)[: mask.sum()],
        jnp.full(mask.sum(), jnp.arange(self.num_lanes).sum()),
    )

  @parameterized.product(
      dtype=[jnp.int32],
      new_dtype=[jnp.int8, jnp.int16, jnp.float32],
      needs_layout_passes=[False, True],
  )
  def test_plsc_bitcast(self, dtype, new_dtype, needs_layout_passes):
    self.skip_if_tc_tiling(
        "Fails due to incorrectly inferred tiling in tpu.memref_squeeze"
    )
    self.enter_context(
        jtu.ignore_warning(
            category=DeprecationWarning,
            message="plsc.bitcast is deprecated",
        )
    )
    new_shape = (
        self.num_lanes * jnp.dtype(dtype).itemsize // jnp.dtype(new_dtype).itemsize,
    )

    @self.vector_subcore_kernel(
        out_shape=jax.ShapeDtypeStruct(shape=new_shape, dtype=new_dtype),
        compiler_params=pltpu.CompilerParams(
            needs_layout_passes=needs_layout_passes
        ),
    )
    def kernel(x_ref, o_ref):
      o_ref[...] = pltpu.bitcast(x_ref[...], o_ref.dtype, dim=-1)

    x = jnp.arange(self.num_lanes, dtype=dtype)
    np.testing.assert_array_equal(kernel(x), x.view(new_dtype))

  BITCAST_DTYPES = [
      jnp.float32,
      jnp.bfloat16,
      jnp.int32,
      jnp.int16,
      jnp.int8,
  ]

  @parameterized.product(
      from_dtype=BITCAST_DTYPES,
      to_dtype=BITCAST_DTYPES,
  )
  def test_pltpu_bitcast(self, from_dtype, to_dtype):
    # This is similar to test_bitcast in tpu_ops_test.py
    if from_dtype == to_dtype:
      self.skipTest("No bitcast needed")

    def body(x_ref, y_ref):
      y_ref[...] = pltpu.bitcast(x_ref[...], to_dtype)

    m, n = (1, 64)
    in_packing = 32 // jax.dtypes.itemsize_bits(from_dtype)
    out_packing = 32 // jax.dtypes.itemsize_bits(to_dtype)
    in_shape = (m * in_packing, n)
    out_shape = (m * out_packing, n)
    inp = np.arange(np.prod(in_shape), dtype=from_dtype).reshape(in_shape)
    out = self.vector_subcore_kernel(
        out_shape=jax.ShapeDtypeStruct(out_shape, to_dtype),
    )(body)(inp)
    out_interpret = pl.pallas_call(
        body,
        out_shape=jax.ShapeDtypeStruct(out_shape, to_dtype),
        interpret=True,
    )(inp)
    # Do not use np.testing.assert_array_equal as it does not handle bfloat16
    # nans correctly (per the function documentation, nan == nan should be true)
    self.assertAllClose(out, out_interpret)

  @parameterized.product(
      from_dtype=BITCAST_DTYPES,
      to_dtype=BITCAST_DTYPES,
      leading_shape=[(), (2,)],
  )
  def test_pltpu_bitcast_minormost(self, from_dtype, to_dtype, leading_shape):
    self.skip_if_tc_tiling(
        "Fails due to incorrectly inferred tiling in tpu.memref_squeeze"
    )
    if from_dtype == to_dtype:
      self.skipTest("No bitcast needed")

    def body(x_ref, y_ref):
      y_ref[...] = pltpu.bitcast(x_ref[...], to_dtype, dim=-1)

    in_packing = 32 // jax.dtypes.itemsize_bits(from_dtype)
    out_packing = 32 // jax.dtypes.itemsize_bits(to_dtype)
    in_shape = (*leading_shape, self.num_lanes * in_packing)
    out_shape = (*leading_shape, self.num_lanes * out_packing)
    # Number of 16-bit bfloat16 elements needed to fill the input buffer.
    num_bf16 = (
        math.prod(in_shape)
        * jnp.dtype(from_dtype).itemsize
        // jnp.dtype(jnp.bfloat16).itemsize
    )
    # Initialize the buffer with positive bfloat16 values (1.0, 2.0, ...) to
    # ensure non-zero exponent bits across all bitcast types. This guarantees
    # no subnormal floats are generated, preventing TPU hardware flush-to-zero
    # (FTZ) mismatches when comparing raw bits.
    # TODO: b/565826801 - simplify.
    inp = (
        np.arange(1, num_bf16 + 1, dtype=jnp.bfloat16)
        .view(from_dtype)
        .reshape(in_shape)
    )
    out = self.vector_subcore_kernel(
        out_shape=jax.ShapeDtypeStruct(out_shape, to_dtype),
    )(body)(inp)
    expected = inp.view(to_dtype)
    if to_dtype == jnp.bfloat16:
      # Compare raw bit representations for bfloat16 to avoid NaN mismatch
      # issues, because ml_dtypes.bfloat16 is a custom dtype where
      # assert_array_equal does not evaluate NaN == NaN as True.
      out = out.view(np.uint16)
      expected = expected.view(np.uint16)
    np.testing.assert_array_equal(out, expected)

  def test_lax_bitcast(self):
    @self.vector_subcore_kernel(
        out_shape=jax.ShapeDtypeStruct((self.num_lanes,), jnp.uint32),
    )
    def kernel(x_ref, o_ref):
      o_ref[...] = x_ref[...].view(o_ref.dtype)

    x = jnp.arange(self.num_lanes, dtype=jnp.float32)
    np.testing.assert_array_equal(kernel(x), x.view(np.uint32))

  def test_load_from_bitcast(self):
    @self.vector_subcore_kernel(
        out_shape=jax.ShapeDtypeStruct((1, self.num_lanes), jnp.uint32),
    )
    def kernel(x_ref, o_ref):
      o_ref[0] = x_ref.bitcast(o_ref.dtype)[0]

    x = jnp.arange(self.num_lanes, dtype=jnp.float32)[None]
    np.testing.assert_array_equal(kernel(x), x.view(np.uint32))

  def test_store_to_bitcast(self):
    @self.vector_subcore_kernel(
        out_shape=jax.ShapeDtypeStruct(
            shape=(1, self.num_lanes), dtype=jnp.int32
        ),
    )
    def kernel(o_ref):
      o_ref_i16 = o_ref.bitcast(jnp.int16)
      o_ref_i16[...] = jnp.ones_like(o_ref_i16)

    out = kernel()
    expected = jnp.full((1, self.num_lanes), 65537, dtype=jnp.int32)
    np.testing.assert_array_equal(out, expected)

  @parameterized.product(
      pack_format=[*plsc.PackFormat],
      dtypes=[
          (jnp.float32, None),
          (jnp.int32, None),
          (jnp.uint32, jnp.uint16),
      ],
  )
  def test_pack_unpack(self, pack_format, dtypes):
    dtype, packed_dtype = dtypes
    shape = (self.num_lanes,)

    @self.vector_subcore_kernel(
        out_shape=(jax.ShapeDtypeStruct((self.num_lanes,), dtype),) * 2,
        compiler_params=pltpu.CompilerParams(needs_layout_passes=False),
    )
    def kernel(a_ref, b_ref, oa_ref, ob_ref):
      ab = plsc.pack(
          a_ref[...],
          b_ref[...],
          format=pack_format,
          preferred_element_type=packed_dtype,
      )
      oa_ref[...], ob_ref[...] = plsc.unpack(
          ab,
          format=pack_format,
          preferred_element_type=dtype if packed_dtype is not None else None,
      )

    a = jnp.arange(math.prod(shape), dtype=dtype).reshape(shape)
    b = -a
    out_a, out_b = kernel(a, b)
    if packed_dtype is not None:
      a = a.astype(packed_dtype).astype(dtype)
      b = b.astype(packed_dtype).astype(dtype)
    np.testing.assert_array_equal(out_a, a)
    np.testing.assert_array_equal(out_b, b)

  def test_pack_unsupported_with_layout_passes(self):
    @self.vector_subcore_kernel(
        out_shape=jax.ShapeDtypeStruct((2 * self.num_lanes,), jnp.bfloat16),
        compiler_params=pltpu.CompilerParams(needs_layout_passes=True),
    )
    def kernel(a_ref, b_ref, o_ref):
      o_ref[...] = plsc.pack(
          a_ref[...], b_ref[...], format=plsc.PackFormat.INTERLEAVED
      )

    a = jnp.arange(self.num_lanes, dtype=jnp.float32)
    with self.assertRaisesRegex(
        NotImplementedError,
        "plsc.pack is not supported with needs_layout_passes=True",
    ):
      kernel(a, a)

  def test_unpack_unsupported_with_layout_passes(self):
    @self.vector_subcore_kernel(
        out_shape=(jax.ShapeDtypeStruct((self.num_lanes,), jnp.float32),) * 2,
        compiler_params=pltpu.CompilerParams(needs_layout_passes=True),
    )
    def kernel(ab_ref, oa_ref, ob_ref):
      oa_ref[...], ob_ref[...] = plsc.unpack(
          ab_ref[...], format=plsc.PackFormat.INTERLEAVED
      )

    ab = jnp.arange(2 * self.num_lanes, dtype=jnp.bfloat16)
    with self.assertRaisesRegex(
        NotImplementedError,
        "plsc.unpack is not supported with needs_layout_passes=True",
    ):
      kernel(ab)

  @parameterized.parameters(jnp.int32, jnp.float32)
  def test_scan_count(self, dtype):
    if jtu.is_device_tpu(8, "i"):
      self.skipTest("scan is not supported on TPU v8i.")
    shape = [self.num_lanes]

    @self.vector_subcore_kernel(
        out_shape=(
            jax.ShapeDtypeStruct(shape, jnp.int32),
            jax.ShapeDtypeStruct(shape, jnp.int32),
        ),
    )
    def kernel(x_ref, counts_ref, mask_ref):
      counts_ref[...], mask = plsc.scan_count(x_ref[...])
      mask_ref[...] = mask.astype(jnp.int32)

    key = jax.random.key(42)
    x = jax.random.randint(key, shape, 0, 10, dtype=jnp.int32).astype(dtype)
    counts, mask = kernel(x)
    expected_counts = []
    expected_mask = []
    c = collections.Counter()
    for item in x:
      item = int(item)
      c[item] += 1
      expected_counts.append(c[item])
    for item in x:
      item = int(item)
      c[item] -= 1
      expected_mask.append(c[item] == 0)
    np.testing.assert_array_equal(counts, expected_counts)
    np.testing.assert_array_equal(mask, expected_mask)

  def test_population_count(self):
    key = jax.random.key(42)
    x = jax.random.randint(key, [self.num_lanes], 0, 100)

    @self.vector_subcore_kernel(
        out_shape=x,
        compiler_params=pltpu.CompilerParams(needs_layout_passes=False),
    )
    def kernel(x_ref, o_ref):
      mask = x_ref[...] < 50
      # TODO: b/434208146 - Test with reduce!=1 when we support v6e packed masks
      o_ref[...] = plsc.all_reduce_population_count(mask)

    np.testing.assert_array_equal(
        kernel(x), np.broadcast_to(np.count_nonzero(x < 50), x.shape)
    )

  def test_population_count_invalid_reduce(self):
    x = jnp.arange(self.num_lanes)

    @self.vector_subcore_kernel(out_shape=x)
    def kernel_zero(x_ref, o_ref):
      o_ref[...] = plsc.all_reduce_population_count(x_ref[...] < 50, reduce=0)

    with self.assertRaisesRegex(ValueError, "reduce must be >=1"):
      kernel_zero(x)

    @self.vector_subcore_kernel(out_shape=x)
    def kernel_indivisible(x_ref, o_ref):
      o_ref[...] = plsc.all_reduce_population_count(x_ref[...] < 50, reduce=3)

    with self.assertRaisesRegex(
        ValueError, "reduce=3 must divide the dimension size"
    ):
      kernel_indivisible(x)

  @parameterized.product(
      (
          dict(shape=(64,), dimension=0),
          dict(shape=(4, 64), dimension=0),
          dict(shape=(4, 64), dimension=1),
          dict(shape=(2, 3, 16), dimension=1),
      ),
      dtype=(jnp.int32, jnp.uint32),
  )
  def test_iota(self, shape, dimension, dtype):
    @self.vector_subcore_kernel(out_shape=jax.ShapeDtypeStruct(shape, dtype))
    def kernel(o_ref):
      o_ref[...] = lax.broadcasted_iota(dtype, shape, dimension)

    np.testing.assert_array_equal(
        kernel(), lax.broadcasted_iota(dtype, shape, dimension)
    )

  def test_write_to_transformed_ref(self):
    x = jnp.arange(2 * self.num_lanes)

    @self.vector_subcore_kernel(out_shape=x)
    def kernel(x_ref, o_ref):
      plsc.store_compressed(
          o_ref.at[pl.ds(5, self.num_lanes)],
          x_ref[pl.ds(2, self.num_lanes)],
          mask=jnp.ones(self.num_lanes, jnp.bool),
      )

    np.testing.assert_array_equal(
        kernel(x)[5 : 5 + self.num_lanes], x[2 : 2 + self.num_lanes]
    )

  @parameterized.product(needs_layout_passes=[False, True])
  def test_load_transformed_ref(self, needs_layout_passes):
    x = jnp.arange(2 * self.num_lanes)

    @self.vector_subcore_kernel(
        out_shape=x,
        compiler_params=pltpu.CompilerParams(
            needs_layout_passes=needs_layout_passes
        ),
    )
    def kernel(x_ref, o_ref):
      o_ref[pl.ds(5, self.num_lanes)] = plsc.load_expanded(
          x_ref.at[pl.ds(2, self.num_lanes)],
          mask=jnp.arange(self.num_lanes) % 2 == 0,
      )

    np.testing.assert_array_equal(
        kernel(x)[5 : 5 + self.num_lanes : 2], x[2 : 2 + self.num_lanes // 2]
    )

  @parameterized.product(i=[0, 4, 9, 13])
  def test_scalar_load_emulated(self, i):
    x = jnp.arange(32, dtype=jnp.int32)

    @self.vector_subcore_kernel(
        out_shape=jax.ShapeDtypeStruct.like(x),
    )
    def kernel(x_ref, o_ref):
      num_lanes = self.num_lanes
      x = x_ref[pl.ds(i, num_lanes)]
      o_ref[pl.ds(i, num_lanes)] = lax.broadcast(x[0], (num_lanes,))

    np.testing.assert_array_equal(kernel(x)[i], lax.full_like(x, x[i]))

  def test_scalar_load_vmem(self):
    x = jnp.arange(self.num_lanes, dtype=jnp.int32)

    @self.vector_subcore_kernel(
        out_shape=jax.ShapeDtypeStruct.like(x),
    )
    def kernel(x_ref, o_ref):
      o_ref[...] = lax.broadcast(x_ref[0], o_ref.shape)

    with self.assertRaisesRegex(
        NotImplementedError, ".*To load a scalar from VMEM"
    ):
      _ = kernel(x)

  def test_scalar_load_hbm(self):
    x = jnp.arange(self.num_lanes, dtype=jnp.int32)

    @self.vector_subcore_kernel(
        in_specs=(pl.BlockSpec(memory_space=pltpu.HBM),),
        out_shape=jax.ShapeDtypeStruct.like(x),
    )
    def kernel(x_ref, o_ref):
      o_ref[...] = lax.broadcast(x_ref[0], o_ref.shape)

    with self.assertRaisesRegex(
        NotImplementedError, "Get does not support .* HBM"
    ):
      _ = kernel(x)

  def test_scalar_store_vmem(self):
    @self.vector_subcore_kernel(
        out_shape=jax.ShapeDtypeStruct((self.num_lanes,), jnp.int32),
    )
    def kernel(o_ref):
      o_ref[0] = 1

    with self.assertRaisesRegex(
        NotImplementedError, ".*Trying to swap .* in VMEM"
    ):
      _ = kernel()

  def test_scalar_store_hbm(self):
    @self.vector_subcore_kernel(
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
        out_shape=jax.ShapeDtypeStruct((self.num_lanes,), jnp.int32),
    )
    def kernel(o_ref):
      o_ref[0] = 1

    with self.assertRaisesRegex(
        NotImplementedError, "Swap does not support .* HBM"
    ):
      _ = kernel()

  @parameterized.product(
      case=["mixed", "all_zero", "all_one"],
      needs_layout_passes=[False, True],
  )
  def test_ffs(self, case, needs_layout_passes):
    if needs_layout_passes:
      if not jtu.is_libtpu_at_least("0.0.55"):
        self.skipTest("Requires libtpu >= 0.0.55")
    nl = self.num_lanes
    if case == "mixed":
      data = [0, 0, 1] + [0] * (nl - 3)
      expected = 2
    elif case == "all_zero":
      data = [0] * nl
      expected = nl
    elif case == "all_one":
      data = [1] * nl
      expected = 0
    else:
      raise NotImplementedError("Unsupported case")
    x = jnp.array(data)

    @self.vector_subcore_kernel(
        out_shape=x,
        compiler_params=pltpu.CompilerParams(
            needs_layout_passes=needs_layout_passes
        ),
    )
    def kernel(x_ref, o_ref):
      mask = x_ref[...] == 1
      # TODO: b/434208146 - Test with reduce!=1 when we support v6e packed masks
      o_ref[...] = plsc.all_reduce_ffs(mask)

    np.testing.assert_array_equal(kernel(x), np.broadcast_to(expected, x.shape))

  @parameterized.parameters(
      (2, 0, 1),
      (3, 0, 1),
      (0, 5, 1),
      (2, 3, 1),
      (3, 3, 1),
      (2, 0, 2),
      (2, 2, 2),
  )
  def test_ffs_multi_vreg(self, num_vregs, remainder, reduce):
    if not jtu.is_libtpu_at_least("0.0.55"):
      self.skipTest("Requires libtpu >= 0.0.55")
    size = num_vregs * self.num_lanes + remainder
    out_size = size // reduce
    in_block_size = math.ceil(size / self.num_lanes) * self.num_lanes
    out_block_size = math.ceil(out_size / self.num_lanes) * self.num_lanes
    rows = size + 1
    r = np.arange(rows, dtype=np.int32)[:, None]
    # Row i has its first set bit at i. The last row has no set bits within
    # [:size] and expects size. Padding columns past size are set and must be
    # ignored. E.g. for num_lanes=8, size=5 (in_block_size=8, rows=6):
    #   [[1 1 1 1 1 | 1 1 1]   -> 0
    #    [0 1 1 1 1 | 1 1 1]   -> 1
    #    [0 0 1 1 1 | 1 1 1]   -> 2
    #    [0 0 0 1 1 | 1 1 1]   -> 3
    #    [0 0 0 0 1 | 1 1 1]   -> 4
    #    [0 0 0 0 0 | 1 1 1]]  -> 5
    data = (np.arange(in_block_size) >= r).astype(np.int32)
    expected = np.broadcast_to(r, (rows, out_size))

    @self.vector_subcore_kernel(
        out_shape=jax.ShapeDtypeStruct((rows, out_block_size), jnp.int32),
        grid=(rows,),
        in_specs=[pl.BlockSpec((None, in_block_size), lambda i: (i, 0))],
        out_specs=pl.BlockSpec((None, out_block_size), lambda i: (i, 0)),
        compiler_params=pltpu.CompilerParams(needs_layout_passes=True),
    )
    def kernel(x_ref, o_ref):
      o_ref[:out_size] = plsc.all_reduce_ffs(x_ref[:size] > 0, reduce=reduce)

    np.testing.assert_array_equal(kernel(data)[:, :out_size], expected)

  def test_fetch_and_add(self):
    self.skip_if_tc_tiling("Needs a rewrite to support TC tiling")
    n = self.sc_info.num_subcores
    dim = self.num_lanes

    @self.kernel(
        out_type=(
            jax.ShapeDtypeStruct((n * dim,), jnp.int32),
            jax.ShapeDtypeStruct((n * dim,), jnp.int32),
        ),
        mesh=plsc.VectorSubcoreMesh(
            core_axis_name="core", subcore_axis_name="subcore", num_cores=1
        ),
        scratch_types=dict(
            old_val_ref=pltpu.VMEM((dim,), jnp.int32),
            new_val_ref=pltpu.VMEM((dim,), jnp.int32),
            smem_ref=pltpu.SMEM([1], jnp.int32),
        ),
    )
    def kernel(
        old_val_hbm_ref, new_val_hbm_ref, *, old_val_ref, new_val_ref, smem_ref
    ):
      my_id = lax.axis_index("subcore")
      smem_ref[0] = my_id
      plsc.subcore_barrier()
      neighbor_id = (my_id + 1) % n
      old_val = plsc.fetch_and_add(
          smem_ref.at[0], 10, subcore_id=neighbor_id
      )
      plsc.subcore_barrier()
      new_val = smem_ref[0]
      old_val_ref[...] = jax.lax.broadcast(old_val, old_val_ref.shape)
      new_val_ref[...] = jax.lax.broadcast(new_val, new_val_ref.shape)
      pltpu.sync_copy(
          (old_val_ref, new_val_ref),
          (
              old_val_hbm_ref.at[pl.ds(my_id * dim, dim)],
              new_val_hbm_ref.at[pl.ds(my_id * dim, dim)],
          ),
      )

    old, new = kernel()
    old = old.reshape(n, dim)
    new = new.reshape(n, dim)

    # old_val comes from the neighbor, which is (my_id + 1) % n.
    expected_old = (np.arange(n) + 1) % n
    # new_val is my_id + 10, since the neighbor added 10 to me.
    expected_new = np.arange(n) + 10
    np.testing.assert_array_equal(old[:, 0], expected_old)
    np.testing.assert_array_equal(new[:, 1], expected_new)

  def test_run_scoped(self):
    x = jnp.arange(self.num_lanes)

    @self.vector_subcore_kernel(
        out_shape=x, out_specs=pl.BlockSpec(memory_space=pltpu.HBM)
    )
    def kernel(x_ref, o_hbm_ref):
      pltpu.sync_copy(x_ref, o_hbm_ref)

    np.testing.assert_array_equal(kernel(x), x)

  @parameterized.parameters(pltpu.VMEM, pltpu.SMEM)
  def test_empty_ref(self, memory_space):
    @self.vector_subcore_kernel(
        out_shape=jax.ShapeDtypeStruct((self.num_lanes,), jnp.float32),
    )
    def kernel(y_ref):
      x_ref = jax.empty_ref(
          jax.ShapeDtypeStruct(y_ref.shape, y_ref.dtype),
          memory_space=memory_space,
      )
      s = ... if memory_space == pltpu.VMEM else 0
      x_ref[s] = jnp.ones_like(x_ref) if memory_space == pltpu.VMEM else 1.
      y_ref[...] = jnp.broadcast_to(4 * x_ref[s], y_ref.shape)

    o = kernel()
    np.testing.assert_allclose(o, 4 * np.ones_like(o))

  @parameterized.product(sizes=[[1, 1], [2, 2], [1, 1, 1, 1]])
  def test_split_concatenate(self, sizes):
    shape = (sum(sizes), self.num_lanes)
    x = jnp.arange(math.prod(shape)).reshape(-1, self.num_lanes)

    @self.vector_subcore_kernel(out_shape=x)
    def kernel(x_ref, o_ref):
      chunks = lax.split(x_ref[...], sizes, 0)
      o_ref[...] = lax.concatenate(chunks, 0)

    np.testing.assert_array_equal(kernel(x), x)

  def test_scratch(self):
    x = jnp.arange(self.num_lanes)

    @self.vector_subcore_kernel(
        out_shape=x,
        scratch_shapes=(pltpu.VMEM([self.num_lanes], jnp.float32),),
    )
    def kernel(x_ref, o_ref, scratch_ref):
      scratch_ref[...] = x_ref[...].astype(jnp.float32)
      o_ref[...] = scratch_ref[...].astype(x.dtype)

    np.testing.assert_array_equal(kernel(x), x)

  def test_scratch_with_core_type(self):
    x = jnp.arange(self.num_lanes)

    @self.vector_subcore_kernel(
        out_shape=x,
        scratch_shapes=(pltpu.VMEM([self.num_lanes], jnp.float32),),
    )
    def kernel(x_ref, o_ref, scratch_ref):
      scratch_ref[...] = x_ref[...].astype(jnp.float32)
      o_ref[...] = scratch_ref[...].astype(x.dtype)

    np.testing.assert_array_equal(kernel(x), x)

  def test_scratch_tc_vmem(self):

    x = jnp.arange(self.num_lanes, dtype=jnp.int32)
    tc_mesh = pltpu.TensorCoreMesh(axis_name="tc", num_cores=1)
    scv_mesh = plsc.VectorSubcoreMesh(
        core_axis_name="core",
        subcore_axis_name="subcore",
        num_cores=1,
        num_subcores=1,
    )

    @pl.kernel(
        mesh=scv_mesh,
        out_type=x,
        scratch_types=[pltpu.VMEM(x.shape, x.dtype) @ tc_mesh],
    )
    def kernel(x_ref, o_ref, scratch_ref):
      pltpu.sync_copy(x_ref, scratch_ref)
      pltpu.sync_copy(scratch_ref, o_ref)

    # TC VMEM scratch on SparseCore is only supported on TPU v8i.
    if jtu.is_device_tpu(8, "i"):
      out = jax.jit(kernel)(x)
      np.testing.assert_array_equal(out, x)
    else:
      with self.assertRaisesRegex(
          jax.errors.JaxRuntimeError,
          r"(RESOURCE_EXHAUSTED|exceeds the legitimate user allocatable"
          r" offset|Ran out of memory|exceed memory|Targeting VMEM on MegaCore"
          r" targets is ambiguous)",
      ):
        jax.jit(kernel)(x)

  def test_pl_kernel_in_shmap_explicit_mesh(self):
    num_subcores = self.sc_info.num_subcores
    mesh = jax.make_mesh((jax.device_count(), 1), ('x', 'y'))
    with jax.set_mesh(mesh):
      np_arr = np.arange(num_subcores * self.num_lanes, dtype=jnp.int32).reshape(
          -1, self.num_lanes
      )
      arr = jax.device_put(np_arr, jax.P('x', 'y'))

      def k(x_ref, o_ref):
        subcore_id = lax.axis_index("subcore")
        pltpu.sync_copy(x_ref.at[subcore_id], o_ref.at[subcore_id])

      @jax.jit
      @jax.shard_map(in_specs=jax.P('x', 'y'), out_specs=jax.P('x', 'y'))
      def f(arr):
        self.assertEqual(arr.aval.mat.varying, {'x', 'y'})
        out = pl.kernel(
            k,
            out_type=jax.ShapeDtypeStruct(
                shape=(num_subcores, self.num_lanes),
                dtype=jnp.int32,
                sharding=jax.typeof(arr).sharding,
                manual_axis_type=jax.typeof(arr).manual_axis_type,
            ),
            mesh=plsc.VectorSubcoreMesh(
                core_axis_name="core",
                subcore_axis_name="subcore",
                num_cores=1,
                num_subcores=num_subcores,
            ),
            compiler_params=pltpu.CompilerParams(
                use_tc_tiling_on_sc=self.USE_TC_TILING
            ),
        )(arr)
        self.assertEqual(out.aval.mat.varying, {'x', 'y'})
        return out

      out = f(arr)
      self.assertEqual(out.sharding, jax.NamedSharding(mesh, jax.P('x', 'y')))

  @parameterized.parameters(1, 2, None)
  def test_subcore_parallel(self, num_subcores):
    if num_subcores is None:
      num_subcores = self.sc_info.num_subcores

    @self.kernel(
        out_type=jax.ShapeDtypeStruct(
            shape=(num_subcores, self.num_lanes), dtype=jnp.int32
        ),
        mesh=plsc.VectorSubcoreMesh(
            core_axis_name="core",
            subcore_axis_name="subcore",
            num_cores=1,
            num_subcores=num_subcores,
        ),
    )
    def kernel(x_ref, o_ref):
      subcore_id = lax.axis_index("subcore")
      pltpu.sync_copy(x_ref.at[subcore_id], o_ref.at[subcore_id])

    x = jnp.arange(num_subcores * self.num_lanes, dtype=jnp.int32).reshape(
        -1, self.num_lanes
    )
    np.testing.assert_array_equal(kernel(x), x)

  @parameterized.parameters(128, 256)
  def test_tiled_dma_hbm_vmem_shared(self, n_pad):
    mesh = plsc.VectorSubcoreMesh(
        core_axis_name="core", subcore_axis_name="subcore", num_cores=1
    )
    vec_dim = plsc.get_sparse_core_info().num_lanes
    n = 2
    x = jnp.arange(mesh.num_subcores * n * vec_dim).reshape(-1, n * vec_dim) // 4
    x_pad = jnp.pad(x, ((0, 0), (0, n_pad - n * vec_dim)), mode="empty")

    @self.kernel(
        out_type=x_pad,
        mesh=mesh,
        scratch_types=(
            pltpu.VMEM(x_pad.shape[1:], x.dtype),
            pltpu.VMEM_SHARED(x_pad.shape, jnp.int32),
        ),
    )
    def kernel(x_ref, o_ref, scratch_vmem, scratch_shared):
      subcore_id = lax.axis_index("subcore")

      @pl.when(subcore_id == 0)
      def _():
        pltpu.sync_copy(x_ref, scratch_shared)
      plsc.subcore_barrier()
      pltpu.sync_copy(scratch_shared.at[subcore_id], scratch_vmem)

      @plsc.parallel_loop(0, x.shape[-1], vec_dim)
      def _(i):
        scratch_vmem[pl.ds(i, vec_dim)] += 1

      pltpu.sync_copy(scratch_vmem, scratch_shared.at[subcore_id])
      plsc.subcore_barrier()

      @pl.when(subcore_id == 0)
      def _():
        pltpu.sync_copy(scratch_shared, o_ref)

    actual = kernel(x_pad)[..., :x.shape[-1]]
    np.testing.assert_array_equal(actual, x + 1)

  @parameterized.named_parameters(
      ("vmem_shared_and_hbm_no_wait_between", "vmem_shared", False),
      ("vmem_shared_and_hbm_wait_between", "vmem_shared", True),
      ("hbm_and_hbm_no_wait_between", "hbm", False),
  )
  def test_concurrent_push_streams(self, first_dst, wait_between):
    # Regression test for b/575914970: each vector subcore starts two push
    # streams out of its tile memory back to back, the first one to
    # ``first_dst`` (VMEM_SHARED or HBM) and the second one to HBM, each with
    # its own DMA semaphore, and only then waits for both.
    num_subcores = self.sc_info.num_subcores
    rows_a = 64  # Rows of ``num_lanes`` words in the first stream.
    words_b = 32  # Words in the second stream.
    lanes = self.num_lanes
    mesh = plsc.VectorSubcoreMesh(
        core_axis_name="core",
        subcore_axis_name="subcore",
        num_cores=1,
        num_subcores=num_subcores,
    )

    @self.kernel(
        out_type=(
            jax.ShapeDtypeStruct((num_subcores * rows_a, lanes), jnp.uint32),
            jax.ShapeDtypeStruct((num_subcores * words_b,), jnp.uint32),
        ),
        mesh=mesh,
        scratch_types=[
            pltpu.VMEM((rows_a, lanes), jnp.uint32),
            pltpu.VMEM((words_b,), jnp.uint32),
            pltpu.VMEM_SHARED((num_subcores * rows_a, lanes), jnp.uint32),
            pltpu.SemaphoreType.DMA((2,)),
        ],
        compiler_params=pltpu.CompilerParams(has_side_effects=True),
    )
    def kernel(xa, xb, pa, pb, out_a, out_b, bank_a, bank_b, spm, sem):
      u = lax.axis_index("subcore")
      rows = pl.ds(pl.multiple_of(u * rows_a, 8), rows_a)
      words = pl.ds(pl.multiple_of(u * words_b, 8), words_b)
      dst_a = spm.at[rows] if first_dst == "vmem_shared" else out_a.at[rows]
      dst_b = out_b.at[words]
      # Write a fill word over both destinations.
      pltpu.sync_copy(pa, bank_a)
      pltpu.sync_copy(bank_a, dst_a)
      pltpu.sync_copy(pb, bank_b)
      pltpu.sync_copy(bank_b, dst_b)
      # Load the data into tile memory.
      pltpu.sync_copy(xa.at[rows], bank_a)
      pltpu.sync_copy(xb.at[words], bank_b)
      copy_a = pltpu.make_async_copy(bank_a, dst_a, sem.at[0])
      copy_b = pltpu.make_async_copy(bank_b, dst_b, sem.at[1])

      @pl.loop(0, 1)
      def _(_):
        if wait_between:
          copy_a.start()
          copy_a.wait()
          copy_b.start()
          copy_b.wait()
        else:
          # Back to back, no wait between.
          copy_a.start()
          copy_b.start()
          copy_a.wait()
          copy_b.wait()

      if first_dst == "vmem_shared":
        plsc.subcore_barrier()
        # VMEM_SHARED back to HBM for the check.
        pltpu.sync_copy(dst_a, out_a.at[rows])

    fill = np.uint32(0xDEADBEEF)
    pa = jnp.full((rows_a, lanes), fill, jnp.uint32)
    pb = jnp.full((words_b,), fill, jnp.uint32)
    for c in range(3):
      rng = np.random.default_rng(100 + c)
      xa = rng.integers(
          1, 1 << 31, size=(num_subcores * rows_a, lanes), dtype=np.uint64
      ).astype(np.uint32)
      xb = rng.integers(
          1, 1 << 31, size=(num_subcores * words_b,), dtype=np.uint64
      ).astype(np.uint32)
      a, b = kernel(xa, xb, pa, pb)
      np.testing.assert_array_equal(a, xa)
      np.testing.assert_array_equal(b, xb)

  def test_smem_vmem_store_literals(self):
    num_subcores = self.sc_info.num_subcores

    @self.kernel(
        out_type=jax.ShapeDtypeStruct(
            shape=(num_subcores, self.num_lanes), dtype=jnp.float32
        ),
        mesh=plsc.VectorSubcoreMesh(
            core_axis_name="core", subcore_axis_name="subcore", num_cores=1
        ),
        scratch_types=(
            pltpu.SMEM([1], jnp.float32),
            pltpu.VMEM([self.num_lanes], jnp.float32),
        ),
    )
    def kernel(x_ref, o_ref, scratch_scalar_ref, scratch_vec_ref):
      subcore_id = lax.axis_index("subcore")
      scratch_scalar_ref[0] = 7.0
      pltpu.sync_copy(x_ref.at[subcore_id], scratch_vec_ref)
      scratch_vec_ref[...] = jnp.where(
          subcore_id < 3, scratch_scalar_ref[0], scratch_vec_ref[...]
      )
      pltpu.sync_copy(scratch_vec_ref, o_ref.at[subcore_id])

    x = jnp.arange(num_subcores * self.num_lanes, dtype=jnp.float32).reshape(
        -1, self.num_lanes
    )
    expected = jnp.where(
        jnp.arange(num_subcores)[:, jnp.newaxis] < 3,
        jnp.full((num_subcores, self.num_lanes), 7.0),
        x,
    )
    np.testing.assert_array_equal(kernel(x), expected)

  @parameterized.named_parameters(
      ("barrier", lambda _: plsc.subcore_barrier()),
      ("debug_print", lambda vec: pl.debug_print("test", vec)),
  )
  def test_effect_discharge(self, effectful_op):
    x = jnp.arange(self.sc_info.num_lanes)
    mesh = plsc.VectorSubcoreMesh(
        core_axis_name="core", subcore_axis_name="subcore", num_cores=1
    )

    @pl.kernel(
        mesh=mesh,
        out_type=x,
        scratch_types=[pltpu.VMEM(x.shape, x.dtype)],
    )
    def body(x_ref, o_ref, scratch_ref):
      pltpu.sync_copy(x_ref, scratch_ref)
      scratch_ref[...] = scratch_ref[...] + 1
      effectful_op(scratch_ref[...])
      pltpu.sync_copy(scratch_ref, o_ref)

    out = jax.jit(body)(x)
    np.testing.assert_array_equal(out, x + 1)

  def test_parallel_loop_effects(self):
    chunk_size = self.num_lanes

    @self.kernel(
        mesh=plsc.ScalarSubcoreMesh(axis_name="core", num_cores=1),
        out_type=jax.ShapeDtypeStruct((chunk_size,), jnp.uint32),
        scratch_types=(pltpu.SMEM((chunk_size,), jnp.uint32),),
    )
    def kernel(o_ref, scratch_vmem):
      @plsc.parallel_loop(0, chunk_size)
      def body(i):
        scratch_vmem[i] = i.astype(jnp.uint32)

      pltpu.sync_copy(scratch_vmem, o_ref)

    out = kernel()
    np.testing.assert_array_equal(out, jnp.arange(chunk_size, dtype=jnp.uint32))

  def test_parallel_loop_effects_closed_over_ref(self):
    chunk_size = self.num_lanes

    @jax.jit
    def f():
      o_ref = jax.empty_ref(jax.core.ShapedArray((chunk_size,), jnp.uint32))

      @self.kernel(
          mesh=plsc.ScalarSubcoreMesh(axis_name="core", num_cores=1),
          scratch_types=(pltpu.SMEM((chunk_size,), jnp.uint32),),
      )
      def kernel(scratch_vmem):
        @plsc.parallel_loop(0, chunk_size)
        def body(i):
          scratch_vmem[i] = i.astype(jnp.uint32)

        pltpu.sync_copy(scratch_vmem, o_ref)

      kernel()
      return jax.freeze(o_ref)

    out = f()
    np.testing.assert_array_equal(out, jnp.arange(chunk_size, dtype=jnp.uint32))

  @parameterized.parameters(
      ((8, 80), (4, 160), jnp.float32),
      ((2, 160), (2, 10, 16), jnp.bfloat16),
      ((2, 10, 16), (2, 160), jnp.bfloat16),
  )
  def test_reshape(self, in_shape, out_shape, dtype):

    @self.vector_subcore_kernel(
        out_shape=jax.ShapeDtypeStruct(out_shape, dtype)
    )
    def kernel(x_ref, o_ref):
      o_ref[...] = (
          x_ref[...].reshape(out_shape)
      )

    x = jnp.arange(math.prod(in_shape), dtype=dtype).reshape(in_shape)
    np.testing.assert_array_equal(kernel(x), x.reshape(out_shape))

  @parameterized.product(dtype=[jnp.int32, jnp.float32])
  def test_cumsum(self, dtype):
    if jtu.is_device_tpu(8, "i"):
      self.skipTest("scan is not supported on TPU v8i.")
    x = jnp.arange(self.sc_info.num_lanes, dtype=dtype)

    @self.vector_subcore_kernel(
        out_shape=x,
        compiler_params=pltpu.CompilerParams(needs_layout_passes=False),
    )
    def kernel(x_ref, o_ref):
      o_ref[...] = jnp.cumsum(x_ref[...])

    np.testing.assert_array_equal(kernel(x), np.cumsum(x))

  @parameterized.product(dtype=[jnp.uint32, jnp.int32, jnp.float32],
                         op=[jnp.sum, jnp.max, jnp.min])
  def test_reductions(self, dtype, op):
    if jtu.is_device_tpu(8, "i"):
      self.skipTest("scan is not supported on TPU v8i.")
    x = jnp.arange(self.sc_info.num_lanes, dtype=dtype)
    @self.vector_subcore_kernel(
        out_shape=x,
        compiler_params=pltpu.CompilerParams(needs_layout_passes=False),
    )
    def kernel(x_ref, o_ref):
      o_ref[...] = jnp.full(o_ref.shape, op(x_ref[...]))
    np.testing.assert_array_equal(kernel(x)[0], op(x))
    np.testing.assert_array_equal(kernel(x[::-1])[0], op(x[::-1]))
    if dtype != jnp.uint32:
      np.testing.assert_array_equal(kernel(-x)[0], op(-x))
      np.testing.assert_array_equal(kernel(-x[::-1])[0], op(-x[::-1]))

  @parameterized.product(dtype=[jnp.bool], op=[jnp.all, jnp.any])
  def test_binary_reductions(self, dtype, op):
    if jtu.is_device_tpu(8, "i"):
      self.skipTest("scan is not supported on TPU v8i.")
    x = jnp.ones(self.sc_info.num_lanes, dtype=dtype)
    @self.vector_subcore_kernel(
        out_shape=x.astype(jnp.int32),
        compiler_params=pltpu.CompilerParams(needs_layout_passes=False),
    )
    def kernel(x_ref, o_ref):
      o_ref[...] = jnp.full(o_ref.shape, op(x_ref[...] != 0)).astype(jnp.int32)
    np.testing.assert_array_equal(
        kernel(x.astype(jnp.int32))[0].astype(dtype), op(x))

  @parameterized.product(dtype=[jnp.int32, jnp.float32])
  def test_cumsum_2d_not_supported(self, dtype):
    x = jnp.arange(self.sc_info.num_lanes, dtype=dtype)

    with self.assertRaisesRegex(NotImplementedError, r"must be rank 1"):

      @self.vector_subcore_kernel(out_shape=x)
      def kernel(x_ref, o_ref):
        o_ref[...] = (
            jnp.cumsum(x_ref[...].reshape(4, self.num_lanes // 4), axis=0)
            .reshape(-1)
        )

      kernel(x)

  @parameterized.product(dtype=[jnp.int32, jnp.float32])
  def test_masked_cumsum(self, dtype):
    if jtu.is_device_tpu(8, "i"):
      self.skipTest("scan is not supported on TPU v8i.")
    x = jnp.arange(self.sc_info.num_lanes, dtype=dtype)

    @self.vector_subcore_kernel(
        out_shape=x,
        compiler_params=pltpu.CompilerParams(needs_layout_passes=False),
    )
    def kernel(x_ref, o_ref):
      o_ref[...] = plsc.cumsum(x_ref[...], mask=(x_ref[...] % 2) == 1)

    np.testing.assert_array_equal(kernel(x), np.cumsum(x * (x % 2)))

  @parameterized.product(dtype=[jnp.int32, jnp.float32])
  def test_masked_cummax(self, dtype):
    if jtu.is_device_tpu(8, "i"):
      self.skipTest("scan is not supported on TPU v8i.")
    x = np.arange(self.sc_info.num_lanes, dtype=dtype)
    np.random.shuffle(x)

    @self.vector_subcore_kernel(
        out_shape=x,
        compiler_params=pltpu.CompilerParams(needs_layout_passes=False),
    )
    def kernel(x_ref, o_ref):
      o_ref[...] = plsc.cummax(x_ref[...], mask=(x_ref[...] % 2) == 1)

    row = np.arange(self.sc_info.num_lanes)[:, np.newaxis]
    col = np.arange(self.sc_info.num_lanes)[np.newaxis, :]
    mask = x % 2
    expected = (x * mask * (col <= row)).max(axis=1)
    has_valid_value_so_far = np.cumsum(mask) > 0
    expected = np.where(has_valid_value_so_far, expected, x)
    np.testing.assert_array_equal(kernel(x), expected)

  @parameterized.parameters(lax.sqrt, lax.rsqrt, lax.tanh, lax.log, lax.round)
  def test_unary_math_ops(self, op):
    if jtu.is_device_tpu(8, "i"):
      self.skipTest("math ops not supported on TPU v8i.")
    x = jnp.arange(1, 1 + self.num_lanes, dtype=jnp.float32)   # positive domain

    @self.vector_subcore_kernel(out_shape=x)
    def kernel(x_ref, o_ref):
      o_ref[...] = op(x_ref[...])

    np.testing.assert_allclose(kernel(x), op(x))

  def test_parallel_loop_with_carry(self):
    self.skip_if_tc_tiling("The test assumes SC tiling")

    chunk_size = self.num_lanes
    nchunks = 4
    per_step_increment = 10
    sentinel_multiplier = 1000
    nsubcores = self.sc_info.num_subcores
    x = jnp.arange(nsubcores * chunk_size * nchunks, dtype=np.int32)

    @self.vector_subcore_kernel(
        out_shape=x,
        grid=(nsubcores,),
        in_specs=[pl.BlockSpec([chunk_size * nchunks], lambda i: (i,))],
        out_specs=pl.BlockSpec([chunk_size * nchunks], lambda i: (i,)),
    )
    def kernel(x_ref, o_ref):
      @pl.when(pl.program_id(0) < nsubcores)
      def _():
        init = (
            jnp.zeros([], x_ref.dtype),  # scalar
            jnp.zeros([chunk_size], x_ref.dtype),  # vector
        )

        def for_each_chunk(i, carry):
          incr, running_sum = carry
          incr += per_step_increment
          o_ref[pl.ds(i, chunk_size)] = x_ref[pl.ds(i, chunk_size)] + incr
          return incr, running_sum + x_ref[pl.ds(i, chunk_size)]

        result = plsc.parallel_loop(0, x_ref.shape[0], chunk_size, carry=init)(
            for_each_chunk)
        o_ref[pl.ds(0, chunk_size)] = jnp.where(
            jnp.arange(chunk_size) == 0,
            result[0] * sentinel_multiplier,
            result[1])

    output = kernel(x)
    expected = np.array(x).reshape(nsubcores, nchunks, chunk_size)
    # Check that the increment was properly applied.
    expected += 10 * np.arange(1, 5)[:, None]
    # Check the final carry values:
    # - Scalar in 0th position.
    expected[:, 0, 0] = sentinel_multiplier * per_step_increment * nchunks
    # - Vector in 1:chunk_size-1 positions.
    expected[:, 0, 1:] = x.reshape(nsubcores, nchunks, chunk_size).sum(1)[
        :, 1:
    ]
    np.testing.assert_array_equal(output, expected.reshape(-1))

  @parameterized.parameters(
      (lambda x_ref: x_ref, r"may not be.*Ref<\w+>\{"),
      (lambda x_ref: x_ref.at[pl.ds(0, 8)], r"TransformedRefs are not allowed"),
  )
  def test_parallel_loop_disallows_ref_carries(self, carry_fn, expected_regex):
    x = jnp.arange(2 * self.num_lanes, dtype=jnp.int32)

    with self.assertRaisesRegex(TypeError, expected_regex):

      @self.vector_subcore_kernel(
          out_shape=x)
      def kernel(x_ref, o_ref):
        @plsc.parallel_loop(0, 1, carry=carry_fn(x_ref))
        def _(i, carry):
          del i  # Unused.
          x_ref[...] = o_ref[...]
          return carry

      kernel(x)

  def test_parallel_loop_wrong_carry_return(self):
    x = jnp.arange(2 * self.num_lanes, dtype=jnp.int32)

    with self.assertRaisesRegex(ValueError, "should have same structure"):

      @self.vector_subcore_kernel(out_shape=x)
      def kernel(x_ref, o_ref):
        init = dict(x=jnp.zeros([]), y=jnp.ones([self.num_lanes]))

        @plsc.parallel_loop(0, 1, carry=init)
        def _(i, carry):
          del i  # Unused.
          x_ref[...] = o_ref[...]
          return carry["x"]

      kernel(x)

  def test_multiple_of(self):
    x = jnp.arange(2 * self.num_lanes)

    @self.vector_subcore_kernel(out_shape=x)
    def kernel(x_ref, o_ref):
      @pl.loop(0, 2 * self.num_lanes, step=self.num_lanes)
      def _(i):
        i = pl.multiple_of(i, self.num_lanes)
        o_ref[pl.ds(i, self.num_lanes)] = x_ref[pl.ds(i, self.num_lanes)] + 1

    np.testing.assert_array_equal(kernel(x), x + 1)

  def test_barrier(self):
    if jtu.is_device_tpu(8, "i"):
      self.skipTest("TODO(b/535737855): Enable when fixed.")
    mesh = plsc.VectorSubcoreMesh(
        core_axis_name="core", subcore_axis_name="subcore", num_cores=1
    )
    vec_dim = self.sc_info.num_lanes
    @self.kernel(
        out_type=jax.ShapeDtypeStruct(
            shape=(mesh.num_subcores, vec_dim), dtype=jnp.uint32
        ),
        mesh=mesh,
        scratch_types=[pltpu.VMEM((mesh.num_subcores, vec_dim), jnp.uint32)],
    )
    def kernel(o_ref, vmem_ref):
      subcore_id = lax.axis_index("subcore")
      @pl.loop(0, 2 * subcore_id + 1)
      def _(i):
        vmem_ref[subcore_id] = jnp.full(vec_dim, i, dtype=jnp.uint32)
        pltpu.sync_copy(vmem_ref.at[subcore_id], o_ref.at[subcore_id])
      plsc.subcore_barrier()
      pltpu.sync_copy(o_ref.at[(subcore_id + 1) % mesh.num_subcores],
                      vmem_ref.at[subcore_id])
      plsc.subcore_barrier()
      pltpu.sync_copy(vmem_ref.at[subcore_id], o_ref.at[subcore_id])
    expected = 2 * jnp.roll(jnp.arange(mesh.num_subcores), -1)
    expected = jnp.broadcast_to(expected[:, None], (mesh.num_subcores, vec_dim))
    np.testing.assert_array_equal(kernel(), expected)

  @parameterized.product(
      dtype=[jnp.int32, jnp.float32], trailing_shape=[(), (128,), (256,)]
  )
  def test_gather_add(self, dtype, trailing_shape):
    if not trailing_shape and jtu.is_device_tpu(8, "i"):
      self.skipTest("Sub-32-byte HBM gather is not supported on TPU v8i")

    shape = (self.sc_info.num_subcores, 64, *trailing_shape)
    x = jnp.arange(math.prod(shape), dtype=dtype).reshape(*shape)

    @self.kernel(
        out_type=x[:, : self.num_lanes],
        mesh=plsc.VectorSubcoreMesh(
            core_axis_name="core", subcore_axis_name="subcore", num_cores=1
        ),
        scratch_types=dict(
            indices_vmem=pltpu.VMEM([self.num_lanes], jnp.int32),
            scratch_ref=pltpu.VMEM([self.num_lanes, *trailing_shape], dtype),
        ),
    )
    def kernel(x_ref, indices_ref, o_ref, indices_vmem, scratch_ref):
      subcore_id = lax.axis_index("subcore")
      pltpu.sync_copy(indices_ref, indices_vmem)
      # Initialize scratch space.
      pltpu.sync_copy(x_ref.at[subcore_id, pl.ds(0, self.num_lanes)], scratch_ref)
      # Gather-add selected indices to scratch.
      # TODO(selebedev): Allow mixing array and ref indexers in ``.at``.
      pltpu.sync_copy(
          x_ref.at[subcore_id].at[indices_vmem], scratch_ref, add=True
      )
      pltpu.sync_copy(scratch_ref, o_ref.at[subcore_id])

    indices = jnp.arange(self.num_lanes) * (64 // self.num_lanes)
    np.testing.assert_array_equal(kernel(x, indices), x[:, :self.num_lanes] + x[:, indices])

  @parameterized.product(
      dtype=[jnp.int32, jnp.float32], trailing_shape=[(), (256,)]
  )
  def test_scatter_add(self, dtype, trailing_shape):

    shape = (self.sc_info.num_subcores, 32, *trailing_shape)
    x = jnp.arange(math.prod(shape), dtype=dtype).reshape(*shape)

    mesh = plsc.VectorSubcoreMesh(
        core_axis_name="core", subcore_axis_name="subcore", num_cores=1
    )
    @self.kernel(
        out_type=jax.ShapeDtypeStruct(shape[1:], dtype),
        mesh=mesh,
        scratch_types=dict(
            shared_scratch_ref=pltpu.VMEM_SHARED(shape[1:], dtype),
            scratch_ref=pltpu.VMEM(shape[1:], dtype),
            indices_ref=pltpu.VMEM([32], jnp.int32),
        ),
    )
    def kernel(
        x_hbm_ref,
        indices_hbm_ref,
        o_ref,
        *,
        shared_scratch_ref,
        scratch_ref,
        indices_ref,
    ):
      subcore_id = lax.axis_index("subcore")
      pltpu.sync_copy(
          (indices_hbm_ref, x_hbm_ref.at[subcore_id]),
          (indices_ref, scratch_ref),
      )

      # Subcore 0 to init shared scratch.
      @pl.when(subcore_id == 0)
      def _():
        pltpu.sync_copy(scratch_ref, shared_scratch_ref)
      plsc.subcore_barrier()
      # All cores to add their slice to shared scratch.
      pltpu.sync_copy(scratch_ref, shared_scratch_ref.at[indices_ref], add=True)
      plsc.subcore_barrier()
      # Subcore 0 to copy shared scratch to output.
      @pl.when(subcore_id == 0)
      def _():
        pltpu.sync_copy(shared_scratch_ref, scratch_ref)
        pltpu.sync_copy(scratch_ref, o_ref)

    indices = 31 - jnp.arange(32)
    np.testing.assert_array_equal(kernel(x, indices), x[0] + x.sum(0)[::-1])

  def test_scatter_add_hbm(self):
    @self.vector_subcore_kernel(
        out_shape=jax.ShapeDtypeStruct((8, 128), jnp.int32),
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
    )
    def kernel(src_ref, idx_ref, out_hbm_ref):
      pltpu.sync_copy(src_ref, out_hbm_ref.at[idx_ref], add=True)

    x = jnp.ones((8, 128), dtype=jnp.int32)
    indices = jnp.arange(8, dtype=jnp.int32)
    with self.assertRaisesRegex(
        ValueError,
        "Scatter .* is only supported when the destination is in VMEM_SHARED",
    ):
      jax.jit(kernel).lower(x, indices)

  def test_shared_scratch(self):
    mesh = plsc.VectorSubcoreMesh(
        core_axis_name="core", subcore_axis_name="subcore", num_cores=1
    )
    shape = (mesh.num_subcores, 8, self.num_lanes)
    x = jnp.arange(math.prod(shape), dtype=jnp.int32).reshape(*shape)

    @self.kernel(
        out_type=x,
        mesh=mesh,
        scratch_types=(
            pltpu.VMEM_SHARED(shape[1:], jnp.int32),
            pltpu.VMEM_SHARED(shape, jnp.int32),
        ),
    )
    def kernel(x_ref, o_ref, shared_scratch_ref, shared_scratch_ref2):
      subcore_id = lax.axis_index("subcore")
      @pl.when(subcore_id == 0)
      def _():
        pltpu.sync_copy(
            x_ref.at[subcore_id], shared_scratch_ref2.at[subcore_id])
        pltpu.sync_copy(x_ref.at[subcore_id], shared_scratch_ref)
        pltpu.sync_copy(shared_scratch_ref, o_ref.at[subcore_id])

    np.testing.assert_array_equal(kernel(x)[0], x[0])

  @parameterized.parameters(128, 256)
  def test_tiled_dma_hbm_vector_subcore_vmem(self, n_pad):
    if jtu.is_device_tpu(8, "i"):
      self.skipTest(
          "DMAs to vector subcore VMEM on the same chip are not supported on "
          "v8i."
      )
    mesh = plsc.VectorSubcoreMesh(
        core_axis_name="core", subcore_axis_name="subcore", num_cores=1
    )
    m = 8
    shape = (mesh.num_subcores * m, n_pad)
    x = jnp.arange(math.prod(shape), dtype=jnp.int32).reshape(shape)

    @self.kernel(
        out_type=x,
        mesh=mesh,
        scratch_types=(
            pltpu.VMEM(x.shape, jnp.int32),
            pltpu.SemaphoreType.DMA(()),
            pltpu.SemaphoreType.DMA(()),
        ),
    )
    def kernel(x_ref, o_ref, scratch_vmem, send_sem, recv_sem):
      subcore_id = lax.axis_index("subcore")
      core_id = lax.axis_index("core")
      is_primary = jnp.logical_and(subcore_id == 0, core_id == 0)
      sl = pl.ds(subcore_id * m, m)

      @pl.when(is_primary)
      def _go_primary():
        # Copy slice 0 locally
        pltpu.sync_copy(x_ref.at[sl, :], scratch_vmem.at[sl, :])

        # Wait for the non-primary cores to push their slice.
        @pl.loop(1, mesh.num_subcores)
        def _(s):
          dma = pltpu.make_async_remote_copy(
              x_ref.at[pl.ds(s * m, m), :],
              scratch_vmem.at[pl.ds(s * m, m), :],
              send_sem,
              recv_sem,
              device_id={"core": 0, "subcore": 0},
          )
          dma.wait_recv()

        # Copy the completed VMEM buffer back to HBM output.
        pltpu.sync_copy(scratch_vmem, o_ref)

      @pl.when(~is_primary)
      def _go_non_primary():
        pltpu.async_remote_copy(
            x_ref.at[sl, :],
            scratch_vmem.at[sl, :],
            send_sem,
            recv_sem,
            device_id={"core": 0, "subcore": 0},
        ).wait_send()

    actual = kernel(x)
    np.testing.assert_array_equal(actual, x)

  @parameterized.product(
      dtype=[jnp.int32, jnp.bfloat16],
      leading_dims=[(8,), (4, 4)],
  )
  def test_shared_scratch_slice_to_vmem(self, dtype, leading_dims):
    mesh = plsc.VectorSubcoreMesh(
        core_axis_name="core", subcore_axis_name="subcore", num_cores=1
    )
    num_subcores = self.sc_info.num_subcores
    bytes_per_word = 4
    stripe_size = self.sc_info.dma_granule_size_bytes // bytes_per_word
    if not self.USE_TC_TILING:
      packing = bytes_per_word // jnp.dtype(dtype).itemsize
      stripe_size *= packing
    shared_shape = (*leading_dims, num_subcores * stripe_size)

    x = jnp.arange(math.prod(shared_shape), dtype=dtype).reshape(*shared_shape)

    @self.kernel(
        out_type=x,
        mesh=mesh,
        scratch_types=(pltpu.VMEM_SHARED(shared_shape, dtype),),
    )
    def kernel(x_ref, o_ref, shared_scratch_ref):
      subcore_id = lax.axis_index("subcore")

      @pl.when(subcore_id == 0)
      def _():
        pltpu.sync_copy(x_ref, shared_scratch_ref)

      plsc.subcore_barrier()
      vmem_slice_ref = plsc.slice_subcore_vmem_from_shared(shared_scratch_ref)
      vmem_slice_ref[...] = vmem_slice_ref[...] + 10
      plsc.subcore_barrier()

      @pl.when(subcore_id == 0)
      def _():
        pltpu.sync_copy(shared_scratch_ref, o_ref)

    np.testing.assert_array_equal(kernel(x), x + 10)

  @parameterized.parameters(jnp.int32, jnp.bfloat16)
  def test_shared_scratch_reduce_scatter_3d(self, dtype):
    mesh = plsc.VectorSubcoreMesh(
        core_axis_name="core", subcore_axis_name="subcore", num_cores=1
    )
    n1, n2 = 2, 4
    num_subcores = self.sc_info.num_subcores
    bytes_per_word = 4
    stripe_size = self.sc_info.dma_granule_size_bytes // bytes_per_word
    if not self.USE_TC_TILING:
      packing = bytes_per_word // jnp.dtype(dtype).itemsize
      stripe_size *= packing
    shared_shape = (n1, n2, num_subcores * stripe_size)
    slice_shape = (n1, n2, stripe_size)
    total_shape = (num_subcores, *shared_shape)
    out_shape = (num_subcores, *slice_shape)

    x = (jnp.arange(
        math.prod(total_shape), dtype=dtype) % 7 + 1).reshape(*total_shape)

    @self.kernel(
        out_type=jax.ShapeDtypeStruct(out_shape, dtype),
        mesh=mesh,
        scratch_types=dict(
            shared_scratch_ref=pltpu.VMEM_SHARED(shared_shape, dtype),
            accum_ref=pltpu.VMEM(slice_shape, dtype),
        ),
    )
    def kernel(
        x_hbm_ref,
        o_ref,
        *,
        shared_scratch_ref,
        accum_ref,
    ):
      subcore_id = lax.axis_index("subcore")
      vmem_slice_ref = plsc.slice_subcore_vmem_from_shared(shared_scratch_ref)

      accum_ref[...] = jnp.zeros(slice_shape, dtype=dtype)

      for i in range(num_subcores):

        @pl.when(subcore_id == i)
        def _():
          pltpu.sync_copy(x_hbm_ref.at[i], shared_scratch_ref)

        plsc.subcore_barrier()
        accum_ref[...] = accum_ref[...] + vmem_slice_ref[...]
        plsc.subcore_barrier()

      pltpu.sync_copy(accum_ref, o_ref.at[subcore_id])

    expected = jnp.stack(
        jnp.split(jnp.sum(x, axis=0), num_subcores, axis=-1), axis=0
    )
    np.testing.assert_array_equal(kernel(x), expected)

  @parameterized.parameters(jnp.int32, jnp.bfloat16)
  def test_shared_scratch_slice_with_reshape(self, dtype):
    if not self.USE_TC_TILING:
      self.skipTest("MemRefReshapeOp only supports 2D (TC) tiling.")
    mesh = plsc.VectorSubcoreMesh(
        core_axis_name="core", subcore_axis_name="subcore", num_cores=1
    )
    n1, n2 = 2, 4
    num_subcores = self.sc_info.num_subcores
    bytes_per_word = 4
    stripe_size = self.sc_info.dma_granule_size_bytes // bytes_per_word
    shared_shape_3d = (n1, n2, num_subcores * stripe_size)
    shared_shape_2d = (n1 * n2, num_subcores * stripe_size)
    slice_shape_2d = (n1 * n2, stripe_size)
    slice_shape_3d = (n1, n2, stripe_size)

    x = jnp.arange(math.prod(shared_shape_3d), dtype=dtype).reshape(
        *shared_shape_3d
    )

    @self.kernel(
        out_type=x,
        mesh=mesh,
        scratch_types=(
            pltpu.VMEM_SHARED(shared_shape_3d, dtype),
            pltpu.VMEM(slice_shape_3d, dtype),
        ),
    )
    def kernel(x_ref, o_ref, shared_scratch_ref, vmem_scratch_ref):
      subcore_id = lax.axis_index("subcore")
      s = pl.ds(subcore_id * stripe_size, stripe_size)

      @pl.when(subcore_id == 0)
      def _():
        pltpu.sync_copy(x_ref, shared_scratch_ref)

      plsc.subcore_barrier()

      reshaped_shared = shared_scratch_ref.reshape(*shared_shape_2d)
      vmem_scratch_ref.reshape(*slice_shape_2d)[...] = (
          plsc.slice_subcore_vmem_from_shared(reshaped_shared)[...] + 10
      )
      pltpu.sync_copy(vmem_scratch_ref, o_ref.at[..., s])

    np.testing.assert_array_equal(kernel(x), x + 10)

  @parameterized.named_parameters(
      (
          "indivisible_shape",
          lambda num_subcores: pltpu.VMEM_SHARED(
              (8, num_subcores * 8 + 1), jnp.int32
          ),
          "must be divisible by the total number of physical subcores",
      ),
      (
          "wrong_memory_space",
          lambda num_subcores: pltpu.VMEM((8, num_subcores * 8), jnp.int32),
          "requires a VMEM_SHARED reference",
      ),
  )
  def test_shared_scratch_slice_error(self, scratch_type_fn, expected_error):
    mesh = plsc.VectorSubcoreMesh(
        core_axis_name="core", subcore_axis_name="subcore", num_cores=1
    )
    scratch_type = scratch_type_fn(self.sc_info.num_subcores)
    x = jnp.zeros(scratch_type.shape, dtype=jnp.int32)

    @self.kernel(
        out_type=x,
        mesh=mesh,
        scratch_types=(scratch_type,),
    )
    def kernel(x_ref, o_ref, scratch_ref):
      plsc.slice_subcore_vmem_from_shared(scratch_ref)

    with self.assertRaisesRegex(ValueError, expected_error):
      kernel(x)

  def test_copy_in_shard_map(self):
    num_devices = len(jax.devices())
    mesh = jtu.create_mesh((num_devices,), ("x",))

    rng = np.random.default_rng(0)
    x = rng.integers(512, size=(num_devices * 128, 16), dtype=np.int32)

    # The test ensures that JAX-level memory space for ``x`` is not propagated
    # into Pallas, since Pallas cannot use it.
    x = jax.device_put(x, jax.sharding.NamedSharding(mesh, jax.P("x", None)))
    self.assertEqual(jax.typeof(x).memory_space, jax.memory.Space.Device)

    @functools.partial(
        jax.shard_map,
        in_specs=(jax.P("x", None),),
        out_specs=jax.P("x", None),
        mesh=mesh,
        check_vma=True,
    )
    def f(x):
      @self.kernel(
          out_type=jax.ShapeDtypeStruct(
              x.shape,
              x.dtype,
              sharding=jax.typeof(x).sharding,
              manual_axis_type=jax.sharding.ManualAxisType(varying={"x"}),
          ),
          mesh=plsc.VectorSubcoreMesh(
              core_axis_name="core", subcore_axis_name="subcore", num_cores=1
          ),
          scratch_types=(pltpu.VMEM(x.shape, x.dtype),),
      )
      def kernel(in_ref, o_ref, scratch_ref):
        pltpu.sync_copy(in_ref, scratch_ref)
        pltpu.sync_copy(scratch_ref, o_ref)

      return kernel(x)

    np.testing.assert_array_equal(f(x), x)

  @parameterized.named_parameters(
      ("exp", jnp.exp), ("neg", lambda x: -x), ("abs", jnp.abs)
  )
  def test_unary_ops(self, op):
    if jtu.is_device_tpu(8, "i") and op == jnp.exp:
      self.skipTest("exp is not supported on TPU v8i.")
    x = jnp.arange(self.num_lanes, dtype=jnp.float32)

    @self.vector_subcore_kernel(out_shape=x)
    def kernel(x_ref, o_ref):
      o_ref[...] = op(x_ref[...])

    np.testing.assert_array_equal(kernel(x), op(x))

  @parameterized.product(dtype=[np.int32, np.float32])
  def test_vector_gather(self, dtype):
    vec_dim = self.sc_info.num_lanes
    x = np.arange(vec_dim, dtype=dtype)
    indices = np.random.randint(0, vec_dim, size=vec_dim, dtype=np.int32)
    indices[[0, -2]] = 2  # Verify non-unique works.
    indices[1] = -2  # Verify negative indices work.

    @self.vector_subcore_kernel(out_shape=x)
    def kernel(x_ref, indices_ref, out_ref):
      out_ref[...] = x_ref[...][indices_ref[...]]

    np.testing.assert_array_equal(kernel(x, indices), x[indices])

  @parameterized.product(dim=[0, 1, 2], dtype=[np.int32, np.float32])
  def test_take_along_axis(self, dim, dtype):
    shape = (2, 8, 64)
    key = jax.random.key(1234)
    x = np.arange(math.prod(shape), dtype=dtype).reshape(shape)
    indices = jax.random.randint(key, shape, 0, shape[dim], dtype=np.int32)

    @self.vector_subcore_kernel(out_shape=x)
    def kernel(x_ref, indices_ref, out_ref):
      out_ref[...] = jnp.take_along_axis(
          x_ref[...], indices_ref[...], axis=dim, mode="promise_in_bounds"
      )

    np.testing.assert_array_equal(
        kernel(x, indices), jnp.take_along_axis(x, indices, axis=dim)
    )

  @parameterized.product(
      (
          dict(shape=(64,), slice_sizes=(16,), starts=(3,)),
          dict(shape=(64,), slice_sizes=(16,), starts=(np.uint32(0xFFFFFFFF),)),
          dict(shape=(4, 64), slice_sizes=(2, 64), starts=(1, 0)),
          dict(shape=(4, 64), slice_sizes=(4, 16), starts=(0, 3)),
          dict(shape=(4, 64), slice_sizes=(4, 1), starts=(0, 63)),
          dict(shape=(4, 8, 64), slice_sizes=(2, 3, 16), starts=(1, -100, 100)),
      ),
      dtype=(jnp.int32, jnp.float32),
  )
  def test_dynamic_slice(self, shape, slice_sizes, starts, dtype):
    x = jnp.arange(math.prod(shape), dtype=dtype).reshape(shape)
    starts = jnp.array(starts)

    @self.vector_subcore_kernel(
        out_shape=jax.ShapeDtypeStruct(slice_sizes, dtype)
    )
    def kernel(starts_ref, x_ref, out_ref):
      s = starts_ref[...]
      idx = tuple(pl.ds(s[i], size) for i, size in enumerate(slice_sizes))
      out_ref[...] = x_ref[...][idx]

    padded_starts = jnp.pad(starts, (0, self.num_lanes - len(starts)))
    np.testing.assert_array_equal(
        kernel(padded_starts, x), lax.dynamic_slice(x, starts, slice_sizes)
    )

  @parameterized.product(
      keys_dtype=[np.uint32, np.int32, np.float32],
      values_dtype=[np.int32, np.float32],
      use_mask=[False, True],
      descending=[False, True],
  )
  def test_sort_key_val(self, keys_dtype, values_dtype, use_mask, descending):
    if jtu.is_device_tpu(8, "i"):
      self.skipTest("sort is not supported on TPU v8i.")
    vec_dim = self.sc_info.num_lanes
    keys = (np.arange(vec_dim) - vec_dim // 2).astype(keys_dtype)
    np.random.shuffle(keys)
    keys[3] = keys[1]  # Verify sort stability.
    values = np.arange(vec_dim, dtype=values_dtype)
    np.random.shuffle(values)
    mask = np.random.choice([True, False], size=vec_dim) if use_mask else None
    maybe_mask_arg = (mask.astype(jnp.int32),) if use_mask else ()

    @self.vector_subcore_kernel(
        out_shape=(keys, values, *maybe_mask_arg),
    )
    def kernel(*args):
      if use_mask:
        mask_ref, *args, o_mask_ref = args
        mask = mask_ref[...].astype(jnp.bool)
      else:
        mask, o_mask_ref = None, None
      keys_ref, values_ref, o_keys_ref, o_vals_ref = args
      o_keys_ref[...], o_vals_ref[...], *maybe_out_mask = plsc.sort_key_val(
          keys_ref[...], values_ref[...], mask=mask, descending=descending)
      if use_mask:
        [out_mask] = maybe_out_mask
        o_mask_ref[...] = out_mask.astype(jnp.int32)

    out_keys, out_values, *maybe_out_mask = kernel(
        *maybe_mask_arg, keys, values)

    keys_arg = keys.copy()
    if keys.dtype == np.uint32:
      keys_arg = keys_arg.astype(np.int64)
    if descending:
      keys_arg = -keys_arg
    if use_mask:
      sentinel = int(np.max(keys_arg)) + 1
      keys_arg = np.where(mask, keys_arg, sentinel)
    sort_indices = np.argsort(keys_arg, kind='stable')
    gt_keys = keys[sort_indices]
    gt_values = values[sort_indices]
    if use_mask:
      [out_mask] = maybe_out_mask
      gt_out_mask = jnp.arange(vec_dim) < mask.sum()
      np.testing.assert_array_equal(out_mask, gt_out_mask.astype(jnp.int32))
    np.testing.assert_array_equal(out_keys, gt_keys)
    np.testing.assert_array_equal(out_values, gt_values)

  @parameterized.product(dtype=[np.int32, np.float32])
  def test_rev_and_sort_desc(self, dtype):
    if jtu.is_device_tpu(8, "i"):
      self.skipTest("sort is not supported on TPU v8i.")
    vec_dim = self.sc_info.num_lanes
    keys = np.arange(-vec_dim // 2, vec_dim // 2, dtype=dtype)
    np.random.shuffle(keys)

    @self.vector_subcore_kernel(out_shape=(keys, keys))
    def kernel(x_ref, o1_ref, o2_ref):
      o1_ref[...] = jnp.sort(x_ref[...], descending=True)
      o2_ref[...] = jnp.flip(x_ref[...], axis=-1)

    sorted_desc, reversed_keys = kernel(keys)
    np.testing.assert_array_equal(
        sorted_desc, jnp.arange(-vec_dim // 2, vec_dim // 2, dtype=dtype)[::-1]
    )
    np.testing.assert_array_equal(reversed_keys, keys[::-1])

  @parameterized.product(
      keys_dtype=[np.int32, np.uint32, np.float32],
      values_dtypes=[(), (np.int32,), (np.float32, np.int32)],
  )
  def test_sort(self, keys_dtype, values_dtypes):
    if jtu.is_device_tpu(8, "i"):
      self.skipTest("sort is not supported on TPU v8i.")
    vec_dim = self.sc_info.num_lanes
    if np.issubdtype(keys_dtype, np.unsignedinteger):
      keys = np.arange(vec_dim, dtype=keys_dtype)
    else:
      keys = np.arange(-vec_dim // 2, vec_dim // 2, dtype=keys_dtype)
    np.random.shuffle(keys)
    values = [np.arange(vec_dim, dtype=dtype) for dtype in values_dtypes]
    _ = [np.random.shuffle(v) for v in values]

    @self.vector_subcore_kernel(out_shape=(keys, *values))
    def kernel(*args):
      keys_ref, *values_refs = args[: len(args) // 2]
      keys_out, *all_values_out = jax.lax.sort(
          (keys_ref[...], *(ref[...] for ref in values_refs))
      )
      keys_out_ref, *values_out_refs = args[len(args) // 2 :]
      keys_out_ref[...] = keys_out
      for values_out_ref, values_out in zip(
          values_out_refs, all_values_out, strict=True
      ):
        values_out_ref[...] = values_out

    perm = np.argsort(keys)
    keys_result, *values_results = kernel(keys, *values)
    np.testing.assert_array_equal(keys_result, keys[perm])
    for values_result, values_in in zip(values_results, values, strict=True):
      np.testing.assert_array_equal(values_result, values_in[perm])

  def test_2d_vmem_row_write(self):
    """Verify that row-writes to a 2D VMEM scratch work correctly."""
    num_lanes = self.num_lanes
    nrows = 4
    mesh = plsc.VectorSubcoreMesh(
        core_axis_name="core", subcore_axis_name="subcore", num_cores=1,
    )

    @self.kernel(
        out_type=jax.ShapeDtypeStruct((nrows, num_lanes), jnp.int32),
        mesh=mesh,
        scratch_types=dict(
            in_s=pltpu.VMEM((num_lanes,), jnp.int32),
            out_s=pltpu.VMEM((nrows, num_lanes), jnp.int32),
        ),
    )
    def kernel(in_ref, out_ref, in_s, out_s):
      pltpu.sync_copy(in_ref, in_s)
      # Write the same vector to each row of the 2D scratch.
      for i in range(nrows):
        out_s[i, :] = in_s[...] + i
      pltpu.sync_copy(out_s, out_ref)

    x = jnp.arange(num_lanes, dtype=jnp.int32)
    result = np.asarray(kernel(x))
    for i in range(nrows):
      expected_row = np.arange(num_lanes, dtype=np.int32) + i
      np.testing.assert_allclose(result[i], expected_row, rtol=1e-5)

  def test_2d_vmem_column_write(self):
    nrows = self.num_lanes
    ncols = 4
    mesh = plsc.VectorSubcoreMesh(
        core_axis_name="core", subcore_axis_name="subcore", num_cores=1,
    )

    @self.kernel(
        out_type=jax.ShapeDtypeStruct((nrows, ncols), jnp.int32),
        mesh=mesh,
        scratch_types=dict(
            in_s=pltpu.VMEM((nrows,), jnp.int32),
            out_s=pltpu.VMEM((nrows, ncols), jnp.int32),
        ),
    )
    def kernel(in_ref, out_ref, in_s, out_s):
      pltpu.sync_copy(in_ref, in_s)
      # Write the vector into each column of the 2D scratch.
      for i in range(ncols):
        out_s[:nrows, i] = in_s[...] + i
      pltpu.sync_copy(out_s, out_ref)

    x = jnp.arange(nrows, dtype=jnp.int32)
    with self.assertRaisesRegex(
        NotImplementedError,
        "Integer indexing of refs that follows a non-trivial slice",
    ):
      kernel(x)

  @parameterized.parameters(65, 128)
  def test_large_grid_mul(self, grid):
    """Regression test: SC pipeline with grid > 64 previously deadlocked."""
    n = self.num_lanes * grid

    @self.vector_subcore_kernel(
        out_shape=jax.ShapeDtypeStruct((n,), jnp.float32),
        grid=(grid,),
        in_specs=[pl.BlockSpec([self.num_lanes], lambda i: i)],
        out_specs=pl.BlockSpec([self.num_lanes], lambda i: i),
    )
    def kernel(x_ref, o_ref):
      o_ref[...] = 2.0 * x_ref[...]

    x = jnp.ones(n, dtype=jnp.float32)
    got = jax.block_until_ready(kernel(x))
    np.testing.assert_array_equal(got, 2.0 * x)

  @jtu.ignore_warning(
      category=DeprecationWarning, message="jax.pallas.select_ref is deprecated"
  )
  def test_select_ref(self):
    num_refs = 4

    @self.vector_subcore_kernel(
        in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)] * num_refs,
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
        out_shape=jax.ShapeDtypeStruct((8 * num_refs, 128), jnp.int32),
    )
    def kernel(*hbm_refs):
      *x_hbm_refs, y_hbm_ref = hbm_refs

      def body(sem):
        @pl.loop(0, num_refs)
        def _(i):
          pltpu.async_copy(
              pl.select_ref(i, *x_hbm_refs),
              y_hbm_ref.at[pl.ds(8 * i, 8)],
              pl.select_ref(i % 2, sem.at[0], sem.at[1]),
          ).wait()

      pl.run_scoped(body, pltpu.SemaphoreType.DMA(2))

    x = jnp.arange(8 * num_refs * 128).reshape((8 * num_refs, 128), order="C")
    xs = jnp.split(x, num_refs)
    y = kernel(*xs)
    np.testing.assert_array_equal(y, x)

  @parameterized.parameters(
      (jnp.int32, (16,), 42),
      (jnp.int16, (32,), 42),
      (jnp.int16, (2, 16), 42),
      (jnp.int8, (64,), 42),
      (jnp.int8, (4, 16), 42),
      (jnp.float32, (16,), 42.0),
      (jnp.bfloat16, (32,), 42.0),
      (jnp.bfloat16, (2, 16), 42.0),
      (jnp.float8_e5m2, (64,), 7.0),
      (jnp.float8_e5m2, (4, 16), 7.0),
  )
  def test_store_splat_constant(self, dtype, shape, val):
    if len(shape) == 1 and jax.dtypes.itemsize_bits(dtype) < 32:
      self.skipTest("Load/store for interleaved-minor-128 unsupported")

    @self.vector_subcore_kernel(out_shape=jax.ShapeDtypeStruct(shape, dtype))
    def kernel(o_ref):
      o_ref[...] = jnp.full(shape, val, dtype=dtype)

    expected = jnp.full(shape, val, dtype=dtype)
    np.testing.assert_array_equal(kernel(), expected)

  # TODO(anlunx): Allow compiling with O{0,1}.
  @parameterized.parameters(
      jax.experimental.mosaic.OptLevel.O2,
      jax.experimental.mosaic.OptLevel.O3,
  )
  def test_opt_levels(self, opt_level):
    x = jnp.arange(self.num_lanes, dtype=jnp.int32)

    @self.vector_subcore_kernel(
        out_shape=x,
        compiler_params=pltpu.CompilerParams(opt_level=opt_level),
    )
    def kernel(x_ref, o_ref):
      o_ref[...] = x_ref[...]

    np.testing.assert_array_equal(kernel(x), x)

  @parameterized.parameters(jnp.int32, jnp.bfloat16, jnp.int16, jnp.int8)
  def test_broadcast_scalar_bool_mask(self, dtype):
    packing = 32 // jax.dtypes.itemsize_bits(dtype)
    if self.USE_TC_TILING:
      shape = (8 * packing, 128)
    else:
      shape = (self.num_lanes,) if packing == 1 else (packing, self.num_lanes)
    x = jnp.arange(math.prod(shape), dtype=dtype).reshape(shape)
    flag_true = jnp.zeros((self.num_lanes,), dtype=jnp.int32)
    flag_false = jnp.ones((self.num_lanes,), dtype=jnp.int32)

    @self.vector_subcore_kernel(out_shape=x)
    def kernel(x_ref, flag_ref, o_ref):
      val = x_ref[...]
      cond = flag_ref[...][0] == 0
      mask = jnp.broadcast_to(cond, shape)
      o_ref[...] = jnp.where(mask, val, jnp.zeros_like(val))

    np.testing.assert_array_equal(kernel(x, flag_true), x)
    np.testing.assert_array_equal(kernel(x, flag_false), jnp.zeros_like(x))


class VectorSubcoreTestWithTCTiling(VectorSubcoreTest):
  USE_TC_TILING = True


class ScalarSubcoreTest(PallasSCTest):

  def setUp(self):
    super().setUp()
    if jtu.is_device_tpu(8, "i"):
      self.skipTest("Scalar subcore mesh is not supported on TPU v8i.")

  def test_copy(self):
    x = jnp.arange(self.num_lanes)

    @self.kernel(
        out_type=x,
        mesh=plsc.ScalarSubcoreMesh(
            axis_name="x", num_cores=self.sc_info.num_cores
        ),
    )
    def kernel(x_ref, o_ref):
      lax.cond(
          lax.axis_index("x") == lax.axis_size("x") - 1,
          lambda: pltpu.sync_copy(x_ref, o_ref),
          lambda: None,
      )

    np.testing.assert_array_equal(kernel(x), x)

  def test_sliced_copy(self):
    x = jnp.arange(self.sc_info.num_cores * self.num_lanes).reshape(
        self.sc_info.num_cores, -1
    )

    @self.kernel(
        out_type=x,
        mesh=plsc.ScalarSubcoreMesh(
            axis_name="x", num_cores=self.sc_info.num_cores
        ),
    )
    def kernel(x_ref, o_ref):
      @functools.partial(pl.run_scoped, sems=pltpu.SemaphoreType.DMA(4))
      def _(sems):
        core_id = lax.axis_index("x")
        pltpu.async_copy(
            x_ref.at[core_id], o_ref.at[core_id], sems.at[core_id]
        ).wait()

    np.testing.assert_array_equal(kernel(x), x)

  def test_scalar_load_store(self):
    x = jnp.arange(self.num_lanes)

    @self.kernel(
        out_type=x, mesh=plsc.ScalarSubcoreMesh(axis_name="core", num_cores=1)
    )
    def kernel(x_ref, o_ref):
      @functools.partial(
          pl.run_scoped,
          tmp_ref=pltpu.SMEM(x.shape, x.dtype),
          sem=pltpu.SemaphoreType.DMA,
      )
      def _(tmp_ref, sem):
        pltpu.async_copy(x_ref, tmp_ref, sem).wait()

        @pl.loop(1, *x.shape)
        def _(i):
          tmp_ref[i] += tmp_ref[i - 1]

        pltpu.async_copy(tmp_ref, o_ref, sem).wait()

    np.testing.assert_array_equal(kernel(x), jnp.cumsum(x))

  @parameterized.product(
      first_parallel=[False, True], second_parallel=[False, True]
  )
  def test_parallel_loop(self, first_parallel, second_parallel):
    x = jnp.arange(self.num_lanes * self.num_lanes).reshape(
        self.num_lanes, self.num_lanes
    )

    loop = lambda start, end, parallel, **kwargs: (
        plsc.parallel_loop(start, end, **kwargs)
        if parallel
        else pl.loop(start, end, **kwargs)
    )

    @self.kernel(
        out_type=x,
        mesh=plsc.ScalarSubcoreMesh(axis_name="core", num_cores=1),
        scratch_types=(
            pltpu.SMEM(x.shape, x.dtype),
            pltpu.SemaphoreType.DMA,
        ),
    )
    def kernel(x_ref, o_ref, tmp_ref, sem):
      pltpu.async_copy(x_ref, tmp_ref, sem).wait()

      @loop(0, tmp_ref.shape[0], first_parallel)
      def _(i):
        @loop(0, tmp_ref.shape[1], second_parallel, unroll=tmp_ref.shape[1])
        def _(j):
          tmp_ref[i, j] += 1

      pltpu.async_copy(tmp_ref, o_ref, sem).wait()

    np.testing.assert_array_equal(kernel(x), x + 1)

  def test_parallel_loop_with_carry(self):
    x = jnp.arange(self.num_lanes * self.num_lanes).reshape(
        self.num_lanes, self.num_lanes
    )

    @self.kernel(
        out_type=x,
        mesh=plsc.ScalarSubcoreMesh(axis_name="core", num_cores=1),
        scratch_types=(
            pltpu.SMEM(x.shape, x.dtype),
            pltpu.SemaphoreType.DMA,
        ),
    )
    def kernel(x_ref, o_ref, tmp_ref, sem):
      pltpu.async_copy(x_ref, tmp_ref, sem).wait()

      @plsc.parallel_loop(0, tmp_ref.shape[0], carry=jnp.zeros([], x.dtype))
      def _(i, carry):
        carry += 1
        @plsc.parallel_loop(0, tmp_ref.shape[1], unroll=2)
        def _(j):
          tmp_ref[i, j] += carry
        return carry

      pltpu.async_copy(tmp_ref, o_ref, sem).wait()

    np.testing.assert_array_equal(
        kernel(x), x + jnp.arange(1, self.num_lanes + 1)[:, None]
    )

  def test_dma_memory_space(self):
    x = jnp.arange(self.num_lanes)

    @self.kernel(
        out_type=x,
        mesh=plsc.ScalarSubcoreMesh(axis_name="core", num_cores=1),
        scratch_types=(pltpu.SemaphoreType.DMA,),
    )
    def kernel(x_ref, o_hbm_ref, sem):
      pltpu.async_copy(x_ref, o_hbm_ref, sem).wait()

    np.testing.assert_array_equal(kernel(x), x)

  def test_host_to_hbm_dma(self):
    x = jnp.arange(8 * 128, dtype=jnp.int32).reshape(8, 128)
    mesh = jax.sharding.Mesh(jax.devices()[:1], "x")
    x = jax.device_put(
        x,
        jax.sharding.NamedSharding(
            mesh,
            jax.sharding.PartitionSpec(),
            memory_kind="pinned_host",
        ),
    )

    @jax.jit
    def foo(x):
      sc_mesh = plsc.ScalarSubcoreMesh(axis_name="core", num_cores=1)

      y_ref = pl.empty_ref_like(pltpu.HBM(x.shape, x.dtype))
      x_device = pltpu.with_memory_space_constraint(x, pl.HOST)
      x_ref = jax.new_ref(x_device, memory_space=pl.HOST)

      pl.kernel(
          lambda: pltpu.sync_copy(x_ref, y_ref),
          mesh=sc_mesh,
          compiler_params=pltpu.CompilerParams(
              use_tc_tiling_on_sc=self.USE_TC_TILING,
          ),
      )()

      return y_ref[...]

    o = jax.block_until_ready(foo(x))
    np.testing.assert_array_equal(o, x)

  def test_hbm_to_host_dma(self):
    x = jnp.arange(8 * 128, dtype=jnp.int32).reshape(8, 128)

    mesh = jax.sharding.Mesh(jax.devices()[:1], "x")
    host_sharding = jax.sharding.NamedSharding(
        mesh,
        jax.sharding.PartitionSpec(),
        memory_kind="pinned_host",
    )

    @jax.jit(out_shardings=host_sharding)
    def foo(x):
      sc_mesh = plsc.ScalarSubcoreMesh(axis_name="core", num_cores=1)

      @pl.kernel(
          mesh=sc_mesh,
          out_type=pl.MemoryRef(
              jax.core.ShapedArray(x.shape, x.dtype), pl.HOST
          ),
          compiler_params=pltpu.CompilerParams(
              use_tc_tiling_on_sc=self.USE_TC_TILING,
          ),
      )
      def kernel(x_ref, y_ref):
        pltpu.sync_copy(x_ref, y_ref)

      return pltpu.with_memory_space_constraint(kernel(x), pl.HOST)

    o = jax.block_until_ready(foo(x))
    np.testing.assert_array_equal(o, x)


class ScalarSubcoreTestWithTCTiling(ScalarSubcoreTest):
  USE_TC_TILING = True


class PipelineTest(PallasSCTest):

  def test_basic(self):
    if self.num_lanes != 8:
      # TODO(b/478865387): Remove the skip once the bug is fixed.
      self.skipTest(
          f"This test requires SC to have 8 lanes, but got {self.num_lanes}"
      )

    num_steps = 16
    x = jnp.arange(num_steps * self.num_lanes).reshape(-1, 8)

    @self.vector_subcore_kernel(
        out_shape=x,
        in_specs=(pl.BlockSpec(memory_space=pltpu.HBM),),
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
    )
    def kernel(x_hbm_ref, o_hbm_ref):

      @functools.partial(
          pltpu.emit_pipeline,
          tiling=pltpu.Tiling.SPARSE_CORE,
          grid=(num_steps,),
          in_specs=pl.BlockSpec(
              (pl.Squeezed(), self.num_lanes), lambda i: (i, 0)
          ),
          out_specs=pl.BlockSpec(
              (pl.Squeezed(), self.num_lanes), lambda i: (i, 0)
          ),
          _explicit_indices=True,
      )
      def pipeline(step, x_ref, o_ref):
        del step  # Unused.
        o_ref[...] = x_ref[...] + 1

      pipeline(x_hbm_ref, o_hbm_ref)

    np.testing.assert_array_equal(kernel(x), x + 1)

  def test_gather_with_emit(self):
    if jtu.is_device_tpu(8, "i"):
      self.skipTest("TODO(b/537940379): Enable when fixed.")
    self.skip_if_tc_tiling()
    sc_mesh = sc_core.VectorSubcoreMesh(
        core_axis_name="core",
        num_cores=self.sc_info.num_cores,
        num_subcores=2,
        subcore_axis_name="subcore",
    )
    sc_cm_size = sc_mesh.num_cores * sc_mesh.num_subcores

    batch_size = 32
    num_steps = 4
    num_indices = 8 * sc_cm_size * num_steps
    data = jnp.arange(batch_size * 128).reshape(batch_size, 128)
    indices = jax.random.randint(
        jax.random.key(0), (num_indices,), 0, batch_size, jnp.int32
    )

    @jax.jit
    def gather_emit(x, indices):
      num_indices = indices.shape[0]
      indices = indices.reshape((1, num_indices))

      @self.kernel(
          out_type=jax.ShapeDtypeStruct((num_indices, 128), x.dtype),
          mesh=sc_mesh,
      )
      def kernel(x_hbm, i_hbm, o_hbm):
        def body(step, i_vmem, o_vmem):
          del step  # Unused.
          pltpu.sync_copy(x_hbm.at[i_vmem.at[0]], o_vmem)  # The gather op

        pltpu.emit_pipeline(
            body,
            grid=(num_indices // 8,),
            in_specs=[pl.BlockSpec((1, 8), lambda i: (0, i))],
            out_specs=[pl.BlockSpec((8, 128), lambda i: (i, 0))],
            core_axis_name="subcore",
            dimension_semantics=(pltpu.PARALLEL,),
            _explicit_indices=True,
        )(i_hbm, o_hbm)

      return kernel(x, indices)

    y = gather_emit(data, indices)
    np.testing.assert_array_equal(y, jnp.take(data, indices, axis=0))

  @parameterized.parameters(
      *(
          dict(kind=k, buffer_count=b, num_steps=4)
          for k, b in itertools.product(["ref", "array"], [2, 3])
      ),
      # Fewer grid steps than buffers.
      dict(kind="ref", buffer_count=3, num_steps=1),
  )
  def test_gather_via_indirect(self, kind, buffer_count, num_steps):
    self.skip_if_tc_tiling()
    if plsc.get_sparse_core_info().num_cores < 2:
      self.skipTest("Test requires at least 2 SparseCores, but got "
                    f"{plsc.get_sparse_core_info().num_cores}.")

    sc_mesh = plsc.VectorSubcoreMesh(
        core_axis_name="core", subcore_axis_name="subcore", num_cores=2
    )
    num_rows = 32
    x = jnp.arange(num_rows * self.num_lanes).reshape(num_rows, self.num_lanes)
    keys = jax.random.split(jax.random.key(42), num_steps)
    indices = jax.vmap(
        lambda k: jax.random.permutation(
            k, jnp.arange(num_rows, dtype=jnp.int32)
        )[: self.num_lanes]
    )(keys)

    @self.kernel(
        mesh=sc_mesh,
        out_type=jax.ShapeDtypeStruct(
            shape=(num_steps, self.num_lanes, self.num_lanes), dtype=jnp.int32
        ),
        scratch_types=dict(
            indices_ref=pltpu.VMEM(indices.shape, indices.dtype),
        ),
    )
    def kernel(x_hbm_ref, indices_hbm_ref, o_hbm_ref, *, indices_ref):
      pltpu.sync_copy(indices_hbm_ref, indices_ref)

      @functools.partial(
          pltpu.emit_pipeline,
          grid=(num_steps,),
          in_specs=(
              pl.BlockSpec(
                  (pl.Indirect(self.num_lanes), self.num_lanes),
                  lambda i: (
                      indices_ref.at[i] if kind == "ref" else indices_ref[i],
                      0,
                  ),
                  pipeline_mode=pl.Buffered(buffer_count),
              ),
          ),
          out_specs=pl.BlockSpec(
              (pl.Squeezed(), self.num_lanes, self.num_lanes),
              lambda i: (i, 0, 0),
          ),
          tiling=pltpu.Tiling.SPARSE_CORE,
          _explicit_indices=True,
      )
      def pipeline(step, x_ref, o_ref):
        del step  # Unused.

        @pl.loop(0, self.num_lanes)
        def _(j):
          o_ref[j] = x_ref[j]

      pipeline(x_hbm_ref, o_hbm_ref)

    np.testing.assert_array_equal(
        kernel(x, indices), jnp.take(x, indices, axis=0)
    )

  @parameterized.product(async_prefetch=[False, True])
  def test_explicit_sc_tiling_1d(self, async_prefetch):
    self.skip_if_tc_tiling("The test uses SC tiling.")

    num_steps = 4
    x = jnp.arange(num_steps * self.num_lanes)

    @self.vector_subcore_kernel(
        out_shape=x,
        in_specs=(pl.BlockSpec(memory_space=pltpu.HBM),),
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
    )
    def kernel(x_hbm_ref, o_hbm_ref):
      spec = pl.BlockSpec((self.num_lanes,), lambda i: (i,))

      def body(step, x_ref, o_ref):
        del step  # Unused.
        o_ref[...] = x_ref[...] + 1

      kwargs = dict(
          grid=(num_steps,),
          out_specs=spec,
          tiling=pltpu.Tiling.SPARSE_CORE,
          _explicit_indices=True,
      )
      if async_prefetch:
        in_spec = pl.BlockSpec(
            (self.num_lanes,),
            lambda i: (i,),
            pipeline_mode=pl.Buffered(buffer_count=2, prefetched_count=1),
        )
        pipeline, prefetch = pltpu.emit_pipeline_with_async_prefetch(
            body, in_specs=[in_spec], **kwargs
        )
        allocations = prefetch(x_hbm_ref)
        pipeline(x_hbm_ref, o_hbm_ref, allocations=allocations)
      else:
        pltpu.emit_pipeline(body, in_specs=spec, **kwargs)(x_hbm_ref, o_hbm_ref)

    np.testing.assert_array_equal(kernel(x), x + 1)

  def test_explicit_sc_tiling_2d(self):
    self.skip_if_tc_tiling("The test uses SC tiling.")

    num_steps = 16
    x = jnp.arange(num_steps * 8 * 128).reshape(-1, 8, 128)

    @self.vector_subcore_kernel(
        out_shape=x,
        in_specs=(pl.BlockSpec(memory_space=pltpu.HBM),),
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
    )
    def kernel(x_hbm_ref, o_hbm_ref):
      spec = pl.BlockSpec((pl.Squeezed(), 8, 128), lambda i: (i, 0, 0))

      @functools.partial(
          pltpu.emit_pipeline,
          grid=(num_steps,),
          in_specs=[spec],
          out_specs=[spec],
          tiling=pltpu.Tiling.SPARSE_CORE,
          _explicit_indices=True,
      )
      def pipeline(step, x_ref, o_ref):
        del step  # Unused.
        @pl.loop(0, 8)
        def _(i):
          @pl.loop(0, 128, step=self.num_lanes)
          def _(j):
            js = pl.ds(j, self.num_lanes)
            o_ref[i, js] = x_ref[i, js] + 1

      pipeline(x_hbm_ref, o_hbm_ref)

    np.testing.assert_array_equal(kernel(x), x + 1)

  def test_manual(self):
    if plsc.get_sparse_core_info().num_cores < 2:
      self.skipTest("Test requires at least 2 SparseCores, but got "
                    f"{plsc.get_sparse_core_info().num_cores}.")
    num_subcores = 16
    sc_mesh = plsc.VectorSubcoreMesh(
        core_axis_name="core", subcore_axis_name="subcore", num_cores=2
    )
    chunk_size = self.num_lanes
    core_map_size = num_subcores * sc_mesh.num_cores

    num_steps = 8      # Num of pipeline steps
    num_buffers = 3
    window_size = 128  # Size of one VMEM copy
    x_shape = (core_map_size, 128 * num_steps)
    x = jnp.arange(np.prod(x_shape), dtype=jnp.int32).reshape(core_map_size, -1)

    @jax.jit
    @pl.kernel(
        out_type=jax.ShapeDtypeStruct(shape=x.shape, dtype=x.dtype),
        mesh=sc_mesh,
        scratch_types=[
            pltpu.VMEM((num_buffers, window_size), jnp.int32),
            pltpu.VMEM((num_buffers, window_size), jnp.int32),
            pltpu.SemaphoreType.DMA((sc_mesh.num_cores, num_buffers)),
            pltpu.SemaphoreType.DMA((sc_mesh.num_cores, num_buffers)),
        ],
    )
    def add_one_kernel(x_hbm, o_hbm, x_vmem, o_vmem, in_sem, out_sem):
      core_id = jax.lax.axis_index("core")
      subcore_id = jax.lax.axis_index("subcore")
      idx = core_id * sc_mesh.num_subcores + subcore_id

      def copy_in(iter_idx, buf_idx):
        ds = pl.ds(iter_idx * window_size, window_size)
        return pltpu.make_async_copy(
            x_hbm.at[idx, ds],
            x_vmem.at[buf_idx],
            in_sem.at[core_id, buf_idx],
        )

      def copy_out(iter_idx, buf_idx):
        ds = pl.ds(iter_idx * window_size, window_size)
        return pltpu.make_async_copy(
            o_vmem.at[buf_idx],
            o_hbm.at[idx, ds],
            out_sem.at[core_id, buf_idx],
        )

      def compute(x_vmem, o_vmem, cur_buf):
        @pl.loop(0, window_size, step=chunk_size)
        def _reg_loop(c):
          indices = (cur_buf, pl.ds(c, chunk_size))
          o_vmem.at[indices][...] = x_vmem.at[indices][...] + 1

      def loop_body(i, _):
        cur_buf = i % num_buffers
        # wait current copy-in
        copy_in(i, cur_buf).wait()
        # wait last copy-out on this buffer
        @pl.when(i >= num_buffers)
        def _():
          copy_out(i - num_buffers, cur_buf).wait()
        compute(x_vmem, o_vmem, cur_buf)  # Using x and o's cur_buf slot
        # start current copy-out
        copy_out(i, cur_buf).start()
        # start next copy-in on this buffer
        @pl.when(i + num_buffers < num_steps)
        def _():
          copy_in(i + num_buffers, cur_buf).start()

      for i in range(num_buffers):
        copy_in(i, i).start()
      jax.lax.fori_loop(0, num_steps, loop_body, None)
      for i in range(num_buffers):
        copy_out(num_steps - num_buffers + i, i).wait()

    y = add_one_kernel(x)
    np.testing.assert_array_equal(y, x + 1)


class PipelineTestWithTCTiling(PipelineTest):
  USE_TC_TILING = True


class PallasSparsecoreAsyncTest(PallasSCTest):

  @parameterized.product(
      shape=[
          (8, 128),
          (8, 256),
          (8, 512),
          (8, 1024),
          (16, 128),
          (16, 256),
          (16, 512),
          (16, 1024),
          # TODO(sharadmv): These shapes fail right now.
          # (64, 8),
      ],
      dtype=[jnp.int32, jnp.float32, jnp.bfloat16],
  )
  def test_basic_async_kernel(self, shape, dtype):
    x = jnp.arange(shape[0] * shape[1], dtype=dtype).reshape(shape)

    @jax.jit
    def foo(x):
      sc_mesh = plsc.ScalarSubcoreMesh(axis_name="core", num_cores=1)

      sem = self.kernel(out_type=pltpu.SemaphoreType.DMA(()), mesh=sc_mesh)(
          lambda _: None
      )()

      sem_ref = jax.new_ref(sem, memory_space=pltpu.SEMAPHORE)
      y_ref = pl.empty_ref_like(pltpu.HBM(x.shape, x.dtype))
      x_ref = jax.new_ref(x)

      pl.kernel(
          lambda: pltpu.make_async_copy(x_ref, y_ref, sem_ref).start(),
          mesh=sc_mesh,
          compiler_params=pltpu.CompilerParams(
              use_tc_tiling_on_sc=self.USE_TC_TILING,
          ),
      )()

      pl.kernel(
          lambda: pltpu.make_async_copy(x_ref, y_ref, sem_ref).wait(),
          mesh=sc_mesh,
          compiler_params=pltpu.CompilerParams(
              use_tc_tiling_on_sc=self.USE_TC_TILING,
          ),
      )()

      return y_ref[...]

    o = jax.block_until_ready(foo(x))
    np.testing.assert_array_equal(o, x)

  def test_memory_space_annotations_aliased_input_kernel(self):
    if jtu.is_device_tpu(8, "i"):
      self.skipTest("Scalar subcore mesh is not supported on TPU v8i.")
    @jax.jit
    def f(x, y):
      mesh =  plsc.ScalarSubcoreMesh(axis_name='core', num_cores=1)
      x_ref = jax.new_ref(x, memory_space=pltpu.HBM)
      y_ref = jax.new_ref(y, memory_space=pltpu.HBM)
      index_ref = jax.new_ref(
          jnp.zeros([8], jnp.int32), memory_space=pltpu.SMEM
      )
      sem = pl.kernel(
          lambda *_: None,
          out_type=pltpu.SemaphoreType.DMA(()),
          mesh=mesh,
          name="sem_alloc",
      )()
      sem_ref = jax.new_ref(sem, memory_space=pltpu.SEMAPHORE)

      @pl.kernel(mesh=mesh)
      def dma1():
        pltpu.async_copy(x_ref.at[index_ref[0]], y_ref, sem_ref).wait()
      dma1()
      index_ref[0] += 1  # TODO(b/487587946): unable to put this inside dma1

      y1 = jax.freeze(y_ref)
      y_ref = jax.new_ref(y1)

      @pl.kernel(mesh=mesh)
      def dma2():
        pltpu.async_copy(x_ref.at[index_ref[0]], y_ref, sem_ref).wait()
      dma2()

      y2 = jax.freeze(y_ref)
      # Transpose tests jnp op on result of core_map, verifying we don't leak
      # ShapedArrayWithMemorySpace.
      return y1.T, y2.T

    x = jnp.arange(2 * 8 * 128.0).reshape(2, 8, 128)
    y = -x[0]
    y1, y2 = f(x, y)
    np.testing.assert_array_equal(y1, x[0].T)
    np.testing.assert_array_equal(y2, x[1].T)

  @parameterized.product(dtype=[jnp.int32, jnp.bfloat16])
  def test_remote_dma_to_vector_subcore_vmem(self, dtype):
    if jtu.is_device_tpu(8, "i"):
      self.skipTest("Scalar subcore mesh is not supported on TPU v8i.")

    P = jax.P
    shape = (8, 128)
    mesh = jax.sharding.Mesh(jax.devices(), axis_names="x")

    num_cores = 1
    num_subcores = 1

    scs_mesh = plsc.ScalarSubcoreMesh(axis_name="core", num_cores=num_cores)
    scv_mesh = plsc.VectorSubcoreMesh(
        core_axis_name="core",
        subcore_axis_name="subcore",
        num_cores=num_cores,
        num_subcores=num_subcores,
    )

    @jax.shard_map(
        mesh=mesh, in_specs=P("x"), out_specs=P("x"), check_vma=False
    )
    @jax.jit
    def f(x):
      # Scalar subcore sends to remote VMEM.
      def go_scs(
          x_ref,
          recv_ref,
          *,
          vmem,
          send_dma_sem,
          recv_dma_sem,
      ):
        del recv_ref
        my_id = lax.axis_index("x")
        axis_size = lax.axis_size("x")
        neighbor = lax.rem(my_id + 1, axis_size)
        core_id = lax.axis_index("core")

        dma = pltpu.make_async_remote_copy(
            x_ref,
            vmem,
            send_dma_sem,
            recv_dma_sem,
            device_id={"x": neighbor, "core": core_id, "subcore": 0},
        )
        dma.start()
        dma.wait_send()

      # Vector subcore copies from local vmem to hbm output.
      def go_scv(
          x_ref,
          recv_ref,
          *,
          vmem,
          send_dma_sem,
          recv_dma_sem,
      ):
        my_id = lax.axis_index("x")
        core_id = lax.axis_index("core")

        pltpu.make_async_remote_copy(
            x_ref,
            vmem,
            send_dma_sem,
            recv_dma_sem,
            device_id={"x": my_id, "core": core_id, "subcore": 0},
        ).wait_recv()
        pltpu.sync_copy(vmem, recv_ref)

      result = self.kernel(
          mesh=[scs_mesh, scv_mesh],
          out_type=jax.ShapeDtypeStruct(x.shape, x.dtype),
          scratch_types=dict(
              vmem=pltpu.VMEM(shape, dtype) @ scv_mesh,
              send_dma_sem=pltpu.SemaphoreType.DMA(()) @ scs_mesh,
              recv_dma_sem=pltpu.SemaphoreType.DMA(()) @ scv_mesh,
          ),
      )([go_scs, go_scv])(x)
      return result

    num_devices = jax.device_count()
    x = jnp.arange(num_devices * math.prod(shape), dtype=dtype).reshape(
        (-1, shape[-1])
    )
    y = jax.block_until_ready(f(x))
    expected = jnp.concatenate([x[-8:], x[:-8]])
    np.testing.assert_array_equal(y, expected)


class PallasSparsecoreAsyncTestWithTCTiling(PallasSparsecoreAsyncTest):
  USE_TC_TILING = True


class PallasTpuSparseCoreLoweringErrorTest(jtu.JaxTestCase):

  def setUp(self):
    super().setUp()
    if not jtu.test_device_matches(["tpu", "cpu"]):
      self.skipTest("Test only works on TPU or CPU.")

  def mock_sc_scalar_subcore_mesh(self):
    mesh = mock.MagicMock()
    mesh.axis_names = ("x",)
    mesh.axis_sizes = {"x": 1}
    mesh.shape = {"x": 1}
    mesh.core_type = pltpu.CoreType.SC_SCALAR_SUBCORE
    mesh.dimension_semantics = [pltpu.GridDimensionSemantics.PARALLEL]
    mesh.default_memory_space = pltpu.SMEM
    return mesh

  def test_sparsecore_availability_check(self):
    @jax.jit
    @pl.kernel(
        out_type=jax.ShapeDtypeStruct((8,), jnp.float32),
        mesh=self.mock_sc_scalar_subcore_mesh(),
    )
    def kernel(o_hbm_ref):
      del o_hbm_ref  # Unused.

    if tpu_info.is_tpu_device():
      if tpu_info.get_tpu_info().sparse_core is None:
        with self.assertRaisesRegex(
            ValueError, "SparseCore is not available on the current device"
        ):
          kernel.lower().compile()
      else:
        # Should work on devices with SparseCore
        hlo = kernel.lower().as_text("hlo")
        self.assertIn("custom-call", hlo)
    else:
      with self.assertRaisesRegex(
          ValueError,
          "Only interpret mode is supported on CPU",
      ):
        kernel.lower().compile()

  def test_mpmd_map_sparsecore_availability_check(self):
    @jax.jit
    def run_mpmd(x):
      return mpmd.mpmd_map(
          [(self.mock_sc_scalar_subcore_mesh(), lambda *_: None)],
          out_types=jax.ShapeDtypeStruct.like(x),
      )(x)

    x = jnp.ones((8,), dtype=jnp.bfloat16)

    if tpu_info.is_tpu_device():
      if tpu_info.get_tpu_info().sparse_core is None:
        with self.assertRaisesRegex(
            ValueError, "SparseCore is not available on the current device"
        ):
          run_mpmd.lower(x).compile()
      else:
        # Should work on devices with SparseCore
        hlo = run_mpmd.lower(x).as_text("hlo")
        self.assertIn("custom-call", hlo)
    else:
      with self.assertRaisesRegex(
          ValueError,
          "Only interpret mode is supported on CPU",
      ):
        run_mpmd.lower(x).compile()


class LoweringCacheTest(jtu.JaxTestCase):

  def setUp(self):
    super().setUp()
    if not jtu.test_device_matches(["tpu", "cpu"]):
      self.skipTest("Test only works on TPU or CPU.")
    tpu7x = jax.sharding.AbstractDevice(
        device_kind="TPU7x", num_cores=1, platform="tpu"
    )
    self.enter_context(
        jax.sharding.use_abstract_mesh(
            jax.sharding.AbstractMesh((), (), abstract_device=tpu7x)
        )
    )

  def test_needs_layout_passes_in_lowering_cache_key(self):
    num_lanes = plsc.get_sparse_core_info().num_lanes
    scv_mesh = plsc.VectorSubcoreMesh(
        core_axis_name="core",
        subcore_axis_name="subcore",
        num_cores=1,
        num_subcores=1,
    )
    scratch = (
        pltpu.VMEM((num_lanes,), jnp.float32),
        pltpu.VMEM((2 * num_lanes,), jnp.bfloat16),
    )

    def kernel(a_vmem, o_vmem):
      o_vmem[...] = plsc.pack(
          a_vmem[...], a_vmem[...], format=plsc.PackFormat.INTERLEAVED
      )

    k_false = pl.kernel(
        kernel,
        mesh=scv_mesh,
        scratch_types=scratch,
        compiler_params=pltpu.CompilerParams(
            needs_layout_passes=False, has_side_effects=True
        ),
    )
    k_true = pl.kernel(
        kernel,
        mesh=scv_mesh,
        scratch_types=scratch,
        compiler_params=pltpu.CompilerParams(
            needs_layout_passes=True, has_side_effects=True
        ),
    )
    with self.assertRaisesRegex(
        NotImplementedError,
        "plsc.pack is not supported with needs_layout_passes=True",
    ):
      jax.jit(lambda: (k_false(), k_true())).trace().lower(
          lowering_platforms=("tpu",)
      )


if __name__ == "__main__":
  absltest.main(testLoader=jtu.JaxTestLoader())
