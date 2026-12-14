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

"""Tests for the JAX Jaxpr embedding and Jaxpr-to-MLIR translator of `thunky`."""

import inspect
import re
import textwrap

from absl.testing import absltest
import jax
from jax._src import config
from jax._src import core
from jax._src import test_util as jtu
from jax._src.state import discharge as state_discharge
from jax._src.state.types import AbstractRef, ReadEffect, WriteEffect
from jax._src.executor import executor
from jax.experimental.pallas import mosaic_gpu as plgpu
import jax.numpy as jnp
from jax.sharding import Mesh
import numpy as np

config.parse_flags_with_absl()


def _normalize_mlir(mlir_text: str) -> str:
  text = re.sub(
      r'(asm_text|binary|ptx|thunk_proto|kernel_hash|module)\s*=\s*"[^"]*"',
      r'\1 = "..."',
      mlir_text,
  )
  text = re.sub(r'name\s*=\s*"[^"]*"', 'name = "..."', text)
  return text.strip()


def _trace_jaxpr(fn, *args) -> core.Jaxpr:
  avals = [
      AbstractRef(
          core.ShapedArray(tuple(int(d) for d in a.shape), np.dtype(a.dtype))
      )
      for a in args
  ]
  outer = jax.make_jaxpr(fn)(*avals)
  return outer.jaxpr.eqns[-1].params["jaxpr"]


def _lower_to_mlir(fn, *args):
  return executor.jaxpr_to_mlir(_trace_jaxpr(fn, *args))


ADD_ONE_PTX = """
.version 7.0
.target sm_80
.address_size 64

.visible .entry add_one_kernel(
    .param .u64 in_ptr,
    .param .u64 out_ptr
)
{
    .reg .u64 %rd<3>;
    .reg .u32 %r1;
    .reg .f32 %f<2>;

    ld.param.u64 %rd1, [in_ptr];
    ld.param.u64 %rd2, [out_ptr];

    mov.u32 %r1, %tid.x;
    mul.wide.u32 %rd0, %r1, 4;
    add.u64 %rd1, %rd1, %rd0;
    add.u64 %rd2, %rd2, %rd0;

    ld.global.f32 %f0, [%rd1];
    add.f32 %f1, %f0, 0f3F800000;
    st.global.f32 [%rd2], %f1;
    ret;
}
"""


class ThunkyJaxTest(jtu.JaxTestCase):

  def setUp(self):
    super().setUp()
    if jax.default_backend() != "gpu":
      self.skipTest("ThunkyJaxTest requires a GPU backend")
    if jtu.test_device_matches(
        ["cuda"]
    ) and not jtu.is_cuda_compute_capability_at_least("8.0"):
      self.skipTest("Only works on GPU with capability >= sm80")

  # ============================================================================
  # Core Primitives & Scratch Buffers
  # ============================================================================

  def test_basic_primitives_and_scratch(self):
    """Traces and lowers a thunky Jaxpr program using primitive wrappers."""
    if jtu.test_device_matches(["rocm", "oneapi"]):
      self.skipTest("thunky.ptx_kernel takes PTX, which ROCm and oneAPI cannot load.")

    @executor.jit(scratch_shapes=jax.ShapeDtypeStruct((4,), jnp.float32))
    def prog(in_buf, out_buf, tmp):
      executor.memzero(tmp)
      executor.copy(in_buf, tmp)
      executor.ptx_kernel(
          tmp,
          out_buf,
          written=[False, True],
          kernel_name="add_one_kernel",
          ptx=ADD_ONE_PTX,
          grid_dim=(1, 1, 1),
          block_dim=(4, 1, 1),
      )

    x = jnp.array([10.0, 20.0, 30.0, 40.0], dtype=jnp.float32)
    out = jnp.zeros_like(x)

    closed_jaxpr = _trace_jaxpr(prog, x, out)
    prim_names = [eqn.primitive.name for eqn in closed_jaxpr.jaxpr.eqns]
    self.assertEqual(
        prim_names,
        [
            "thunky.memzero",
            "thunky.copy",
            "thunky.ptx_kernel",
        ],
    )

    mlir_mod = _lower_to_mlir(prog, x, out)
    self.assertEqual(
        _normalize_mlir(str(mlir_mod)),
        textwrap.dedent("""\
            module {
              func.func @main(%arg0: !thunky.buffer<16>, %arg1: !thunky.buffer<16>, %arg2: !thunky.buffer<16>) {
                thunky.memzero %arg2 : <16>
                thunky.copy %arg0, %arg2 : <16>, <16>
                thunky.ptx_kernel %arg2, %arg1 : !thunky.buffer<16>, !thunky.buffer<16> name = "..." <ptx = "...", grid_dim = [1, 1, 1], block_dim = [4, 1, 1], written = [false, true], shmem_bytes = 0>
                return
              }
            }"""),
    )

    out_ref = jax.new_ref(out)
    prog(x, out_ref)
    np.testing.assert_allclose(
        np.asarray(out_ref[...]),
        np.array([11.0, 21.0, 31.0, 41.0], dtype=np.float32),
    )

  def test_call_jax_splicing(self):
    """Verifies thunky.call_jax compiles and splices jitted JAX functions."""

    def scale_and_bias(a_ref, b_ref, out_ref):
      out_ref[...] = a_ref[...] * 2.0 + b_ref[...]

    def square_and_sub(a_ref, b_ref, out_ref):
      out_ref[...] = a_ref[...] * a_ref[...] - b_ref[...]

    @executor.jit(
        scratch_shapes=(
            jax.ShapeDtypeStruct((4,), jnp.float32),
            jax.ShapeDtypeStruct((4,), jnp.float32),
        )
    )
    def pipeline(x_buf, y_buf, out_buf, const_buf, mid_buf):
      executor.memset(const_buf, np.float32(3.0))
      executor.call_jax(scale_and_bias, x_buf, const_buf, mid_buf)
      executor.call_jax(square_and_sub, mid_buf, y_buf, out_buf)

    x = jnp.array([1.0, 2.0, 3.0, 4.0], dtype=jnp.float32)
    y = jnp.array([0.5, 1.5, 2.5, 3.5], dtype=jnp.float32)
    out = jnp.zeros_like(x)

    closed_jaxpr = _trace_jaxpr(pipeline, x, y, out)
    prim_names = [eqn.primitive.name for eqn in closed_jaxpr.jaxpr.eqns]
    self.assertEqual(
        prim_names,
        [
            "thunky.memset",
            "thunky.call_jax",
            "thunky.call_jax",
        ],
    )

    self.assertEqual(
        _normalize_mlir(str(_lower_to_mlir(pipeline, x, y, out))),
        textwrap.dedent("""\
            module {
              func.func @main(%arg0: !thunky.buffer<16>, %arg1: !thunky.buffer<16>, %arg2: !thunky.buffer<16>, %arg3: !thunky.buffer<16>, %arg4: !thunky.buffer<16>, %arg5: !thunky.buffer<24>, %arg6: !thunky.buffer<24>) {
                thunky.memset32 %arg3, 1077936128 : <16>
                thunky.call_thunk_proto %arg3, %arg0, %arg4 : !thunky.buffer<16>, !thunky.buffer<16>, !thunky.buffer<16> name = "..." <thunk_proto = "...", asm_text = "...", binary = "...">
                thunky.call_thunk_proto %arg1, %arg4, %arg2 : !thunky.buffer<16>, !thunky.buffer<16>, !thunky.buffer<16> name = "..." <thunk_proto = "...", asm_text = "...", binary = "...">
                return
              }
            }"""),
    )

    out_ref = jax.new_ref(out)
    pipeline(x, y, out_ref)
    expected = (np.asarray(x) * 2.0 + 3.0) ** 2 - np.asarray(y)
    np.testing.assert_allclose(np.asarray(out_ref[...]), expected, rtol=1e-5)

  def test_call_jax_in_place_mutation(self):
    """Verifies in-place Ref read-modify-write via call_jax elides self-copies and infers ReadEffect/WriteEffect."""

    def accum_kernel(x_ref, y_ref):
      y_ref[...] += x_ref[...] * 2.0

    @executor.jit
    def accum_thunky(x_buf, y_buf):
      executor.call_jax(accum_kernel, x_buf, y_buf)

    closed_jaxpr = _trace_jaxpr(
        accum_thunky,
        jax.ShapeDtypeStruct((8,), jnp.float32),
        jax.ShapeDtypeStruct((8,), jnp.float32),
    )
    x_var, y_var = closed_jaxpr.jaxpr.invars
    self.assertIn(ReadEffect(x_var), closed_jaxpr.jaxpr.effects)
    self.assertNotIn(WriteEffect(x_var), closed_jaxpr.jaxpr.effects)
    self.assertIn(ReadEffect(y_var), closed_jaxpr.jaxpr.effects)
    self.assertIn(WriteEffect(y_var), closed_jaxpr.jaxpr.effects)

    mlir_mod = _lower_to_mlir(
        accum_thunky,
        jax.ShapeDtypeStruct((8,), jnp.float32),
        jax.ShapeDtypeStruct((8,), jnp.float32),
    )
    self.assertNotIn("thunky.copy", str(mlir_mod))

    x = jnp.arange(8, dtype=jnp.float32)
    y = jnp.ones(8, dtype=jnp.float32) * 10.0
    y_ref = jax.new_ref(y)
    accum_thunky(x, y_ref)
    np.testing.assert_allclose(
        np.asarray(y_ref[...]),
        np.ones(8, dtype=np.float32) * 10.0 + np.asarray(x) * 2.0,
        rtol=1e-5,
    )

  def test_call_jax_aliasing_value_inputs_and_returned_refs(self):
    """Verifies call_jax supports in-place Ref aliasing, read-only value inputs, and returned new Refs."""
    expected_const = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float32)

    def _set_const(r):
      r[...] = jnp.array(expected_const)

    @executor.jit
    def set_constant_in_place(x_ref):
      executor.call_jax(_set_const, x_ref)

    @jax.jit
    def run_set_constant():
      r = jax.new_ref(jnp.zeros((4,), dtype=jnp.float32))
      set_constant_in_place(r)
      return r[...]

    np.testing.assert_allclose(np.asarray(run_set_constant()), expected_const)

    # In-place GEMM (`r[...] = r[...] @ r[...]`) and Ref slices (`x_ref.at[:]`)
    def _square_mat(r):
      r[...] = r[...] @ r[...]

    @executor.jit
    def square_in_place(mat_ref):
      executor.call_jax(_square_mat, mat_ref.at[:])

    @jax.jit
    def run_square(m):
      r = jax.new_ref(m)
      square_in_place(r)
      return r[...]

    m_np = np.arange(1, 17, dtype=np.float32).reshape(4, 4)
    np.testing.assert_allclose(
        np.asarray(run_square(jnp.array(m_np))), m_np @ m_np, rtol=1e-5
    )

    # Value inputs (`x_ref[:]`) passed to `fn` as read-only `jax.Array`
    @executor.jit
    def value_in_ref_out(x_ref, y_ref):
      def _scale(x_val, y_r):
        self.assertNotIsInstance(x_val, jax._src.state.types.AbstractRef)
        y_r[...] = x_val * 3.0 + 1.0

      executor.call_jax(_scale, x_ref[:], y_ref.at[:])

    @jax.jit
    def run_value_in_ref_out(x):
      rx = jax.new_ref(x)
      ry = jax.new_ref(jnp.zeros_like(x))
      value_in_ref_out(rx, ry)
      return ry[...]

    x_np = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    np.testing.assert_allclose(
        np.asarray(run_value_in_ref_out(jnp.array(x_np))), x_np * 3.0 + 1.0
    )

    # `fn` returning a value (or pytree of values) creates new Refs in the enclosing program
    def _add_five(r):
      r[...] = r[...] + 5.0

    @executor.jit
    def matmul_returning_new_ref(a_ref, b_ref, out_ref):
      c_ref = executor.call_jax(lambda a, b: a @ b, a_ref[:], b_ref[:])
      executor.call_jax(_add_five, c_ref)
      executor.copy(c_ref, out_ref)

    @jax.jit
    def run_matmul_new_ref(a, b):
      ra = jax.new_ref(a)
      rb = jax.new_ref(b)
      rout = jax.new_ref(jnp.zeros_like(a))
      matmul_returning_new_ref(ra, rb, rout)
      return rout[...]

    a_np = np.arange(1, 17, dtype=np.float32).reshape(4, 4)
    b_np = np.eye(4, dtype=np.float32) * 2.0
    np.testing.assert_allclose(
        np.asarray(run_matmul_new_ref(jnp.array(a_np), jnp.array(b_np))),
        (a_np @ b_np) + 5.0,
        rtol=1e-5,
    )

  def test_closed_over_constants_in_call_jax_and_thunky_jit(self):
    """Verifies closed-over array constants in call_jax and @thunky.jit preserve parameter effect indices and lower cleanly."""
    c = jnp.array([1.0, 2.0, 3.0, 4.0], dtype=jnp.float32)

    def _add_const(x, y):
      y[...] = x[...] + c

    @executor.jit
    def prog_with_call_jax_const(x_ref, y_ref):
      executor.call_jax(_add_const, x_ref, y_ref)

    aval = AbstractRef(core.ShapedArray((4,), np.dtype(jnp.float32)))
    closed_jaxpr = _trace_jaxpr(prog_with_call_jax_const, aval, aval)
    write_indices = {
        eff.input
        if isinstance(eff.input, int)
        else closed_jaxpr.jaxpr.invars.index(eff.input)
        for eff in closed_jaxpr.jaxpr.effects
        if isinstance(eff, jax._src.state.types.WriteEffect)
    }
    self.assertIn(1, write_indices)
    self.assertNotIn(0, write_indices)

    @jax.jit
    def run_call_jax_const(x):
      rx = jax.new_ref(x)
      ry = jax.new_ref(jnp.zeros_like(x))
      prog_with_call_jax_const(rx, ry)
      return ry[...]

    x_np = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float32)
    self.assertArraysAllClose(
        np.asarray(run_call_jax_const(jnp.array(x_np))),
        x_np + np.asarray(c),
    )

    @executor.jit
    def prog_with_direct_jax_op(x_ref, y_ref):
      y_ref[...] = x_ref[...] + c

    with self.assertRaisesRegex(ValueError, "Unsupported primitive 'add'"):
      _lower_to_mlir(prog_with_direct_jax_op, aval, aval)

  def test_eager_execution_rejects_mutating_immutable_jax_array(self):
    """Verifies calling a mutating @thunky.jit function eagerly with an immutable jax.Array raises TypeError."""

    @executor.jit
    def zero_buffer(x_ref):
      executor.memzero(x_ref)

    x = jnp.ones((4,), dtype=jnp.float32)
    with self.assertRaises(TypeError):
      zero_buffer(x)

  # ============================================================================
  # Buffer Views, Slicing & Direct `Ref` Indexing
  # ============================================================================

  def test_buffer_slicing_and_ref_indexing(self):
    """Verifies zero-copy buffer slicing via Ref.at[...] views and Ref[...] = ...

    assignment.
    """

    def add_one_ref(x_ref, out_ref):
      out_ref[...] = x_ref[...] + 1.0

    def accum_kernel(x_ref, y_ref):
      y_ref[...] += x_ref[...] * 2.0

    @executor.jit
    def sliced_writes_fn(in_buf, out_buf):
      # Slice input and output buffers along axis 0 using Ref.at[...] views
      in_top = in_buf.at[:4]
      in_bot = in_buf.at[4:]
      out_top = out_buf.at[:4]
      out_bot = out_buf.at[4:]

      # Write to top half via call_jax, copy bottom half directly
      executor.call_jax(add_one_ref, in_top, out_top)
      executor.copy(in_bot, out_bot)

    @executor.jit
    def sliced_accum_fn(x_buf, y_buf):
      executor.call_jax(accum_kernel, x_buf.at[:4], y_buf.at[:4])
      executor.call_jax(accum_kernel, x_buf.at[4:], y_buf.at[4:])

    @executor.jit
    def ref_assignment_fn(in_buf, out_buf):
      # Direct Ref indexing and assignment lowered via get_p / swap_p
      executor.call_jax(add_one_ref, in_buf.at[:4], out_buf.at[:4])
      out_buf[4:] = in_buf[4:]

    x_np = np.arange(32, dtype=np.float32).reshape((8, 4))
    expected = np.concatenate([x_np[:4] + 1.0, x_np[4:]], axis=0)

    x = jnp.asarray(x_np)
    out1 = jnp.zeros((8, 4), dtype=jnp.float32)

    self.assertEqual(
        _normalize_mlir(str(_lower_to_mlir(sliced_writes_fn, x, out1))),
        textwrap.dedent("""\
            module {
              func.func @main(%arg0: !thunky.buffer<128>, %arg1: !thunky.buffer<128>, %arg2: !thunky.buffer<16>) {
                %0 = thunky.slice_buffer %arg0 offset = 0 : <128> -> <64>
                %1 = thunky.slice_buffer %arg1 offset = 0 : <128> -> <64>
                thunky.call_thunk_proto %0, %1 : !thunky.buffer<64>, !thunky.buffer<64> name = "..." <thunk_proto = "...", asm_text = "...", binary = "...">
                %2 = thunky.slice_buffer %arg0 offset = 64 : <128> -> <64>
                %3 = thunky.slice_buffer %arg1 offset = 64 : <128> -> <64>
                thunky.copy %2, %3 : <64>, <64>
                return
              }
            }"""),
    )

    out1_ref = jax.new_ref(out1)
    sliced_writes_fn(x, out1_ref)
    np.testing.assert_allclose(np.asarray(out1_ref[...]), expected, rtol=1e-5)

    out2 = jnp.zeros((8, 4), dtype=jnp.float32)
    out2_ref = jax.new_ref(out2)
    ref_assignment_fn(x, out2_ref)
    np.testing.assert_allclose(np.asarray(out2_ref[...]), expected, rtol=1e-5)

    x_1d = jnp.arange(8, dtype=jnp.float32)
    y_1d = jnp.ones(8, dtype=jnp.float32) * 10.0
    y_1d_ref = jax.new_ref(y_1d)
    sliced_accum_fn(x_1d, y_1d_ref)
    np.testing.assert_allclose(
        np.asarray(y_1d_ref[...]),
        np.ones(8, dtype=np.float32) * 10.0 + np.asarray(x_1d) * 2.0,
        rtol=1e-5,
    )

    # Verify Jaxpr effects record ReadEffect and WriteEffect on base buffers
    closed_jaxpr = _trace_jaxpr(
        sliced_writes_fn,
        jax.ShapeDtypeStruct((8, 4), jnp.float32),
        jax.ShapeDtypeStruct((8, 4), jnp.float32),
    )
    in_var, out_var = closed_jaxpr.jaxpr.invars
    self.assertIn(ReadEffect(in_var), closed_jaxpr.jaxpr.effects)
    self.assertIn(WriteEffect(out_var), closed_jaxpr.jaxpr.effects)

  def test_buffer_slice_bounds_and_negative_start_index(self):
    """Verifies partial trailing dimension slices raise ValueError and negative start indices normalize cleanly."""

    @executor.jit
    def partial_trailing_slice(buf_ref):
      executor.memzero(buf_ref.at[:2, :4])

    aval = AbstractRef(core.ShapedArray((4, 8), np.dtype(jnp.float32)))
    with self.assertRaises(ValueError):
      _lower_to_mlir(partial_trailing_slice, aval)

    @executor.jit
    def negative_start_slice(buf_ref):
      executor.memzero(buf_ref.at[-2:])

    module = _lower_to_mlir(negative_start_slice, aval)
    main_func = [
        op.operation
        for op in module.body.operations
        if op.operation.name == "func.func"
    ][0]
    slice_ops = [
        op.operation
        for op in main_func.regions[0].blocks[0].operations
        if op.operation.name == "thunky.slice_buffer"
    ]
    self.assertNotEmpty(slice_ops)
    offset_val = int(slice_ops[0].attributes["offset"])
    self.assertEqual(offset_val, 64)

  def test_subbyte_dtype_buffer_sizing_and_slicing(self):
    """Verifies sub-byte dtypes (jnp.int4) compute packed byte sizes and byte-aligned slice offsets."""

    @executor.jit
    def slice_int4_fn(in_buf, out_buf):
      executor.copy(in_buf.at[8:16], out_buf.at[:8])

    in_aval = AbstractRef(core.ShapedArray((16,), np.dtype(jnp.int4)))
    out_aval = AbstractRef(core.ShapedArray((16,), np.dtype(jnp.int4)))
    mlir_mod = _lower_to_mlir(slice_int4_fn, in_aval, out_aval)
    self.assertEqual(
        _normalize_mlir(str(mlir_mod)),
        textwrap.dedent("""\
            module {
              func.func @main(%arg0: !thunky.buffer<8>, %arg1: !thunky.buffer<8>) {
                %0 = thunky.slice_buffer %arg0 offset = 4 : <8> -> <4>
                %1 = thunky.slice_buffer %arg1 offset = 0 : <8> -> <4>
                thunky.copy %0, %1 : <4>, <4>
                return
              }
            }"""),
    )

    @executor.jit
    def unaligned_int4_slice(buf_ref):
      executor.memzero(buf_ref.at[1:3])

    with self.assertRaisesRegex(ValueError, "not byte-aligned"):
      _lower_to_mlir(unaligned_int4_slice, in_aval)

  # ============================================================================
  # Composition (Nested `@thunky.jit`)
  # ============================================================================

  def test_nested_thunky_jit(self):
    """Verifies calling one @thunky.jit function inside another, effect propagation, and scratch buffer hoisting."""

    @executor.jit(scratch_shapes=jax.ShapeDtypeStruct((4,), jnp.float32))
    def inner_thunky(src_ref, dst_ref, inner_scratch_ref):
      def scale_and_shift(x_ref, s_ref):
        s_ref[...] = x_ref[...] * 2.0 + 1.0

      def add_to_dst(s_ref, d_ref):
        d_ref[...] = d_ref[...] + s_ref[...]

      executor.call_jax(scale_and_shift, src_ref, inner_scratch_ref)
      executor.call_jax(add_to_dst, inner_scratch_ref, dst_ref)

    @executor.jit(scratch_shapes=jax.ShapeDtypeStruct((8,), jnp.float32))
    def outer_thunky(x_ref, out_ref, outer_scratch_ref):
      executor.memzero(outer_scratch_ref)
      inner_thunky(x_ref.at[0:4], outer_scratch_ref.at[0:4])
      inner_thunky(x_ref.at[4:8], outer_scratch_ref.at[4:8])
      executor.copy(outer_scratch_ref, out_ref)

    closed_jaxpr = _trace_jaxpr(
        outer_thunky,
        jax.ShapeDtypeStruct((8,), jnp.float32),
        jax.ShapeDtypeStruct((8,), jnp.float32),
    )
    nested_eqns = [
        eqn
        for eqn in closed_jaxpr.jaxpr.eqns
        if eqn.primitive is executor.call_executor_p
    ]
    self.assertLen(nested_eqns, 2)
    for eqn in nested_eqns:
      self.assertIn(jax._src.state.types.ReadEffect(eqn.invars[0]), eqn.effects)
      self.assertIn(
          jax._src.state.types.WriteEffect(eqn.invars[1]), eqn.effects
      )

    x_np = np.arange(8, dtype=np.float32)
    expected = x_np * 2.0 + 1.0

    x = jnp.asarray(x_np)
    out = jnp.zeros((8,), dtype=jnp.float32)
    self.assertEqual(
        _normalize_mlir(str(_lower_to_mlir(outer_thunky, x, out))),
        textwrap.dedent("""\
            module {
              func.func @main(%arg0: !thunky.buffer<32>, %arg1: !thunky.buffer<32>, %arg2: !thunky.buffer<32>, %arg3: !thunky.buffer<16>, %arg4: !thunky.buffer<16>, %arg5: !thunky.buffer<16>, %arg6: !thunky.buffer<16>, %arg7: !thunky.buffer<16>, %arg8: !thunky.buffer<16>) {
                thunky.memzero %arg2 : <32>
                %0 = thunky.slice_buffer %arg0 offset = 0 : <32> -> <16>
                %1 = thunky.slice_buffer %arg2 offset = 0 : <32> -> <16>
                thunky.call_thunk_proto %0, %arg3 : !thunky.buffer<16>, !thunky.buffer<16> name = "..." <thunk_proto = "...", asm_text = "...", binary = "...">
                thunky.call_thunk_proto %1, %arg3 : !thunky.buffer<16>, !thunky.buffer<16> name = "..." <thunk_proto = "...", asm_text = "...", binary = "...">
                %2 = thunky.slice_buffer %arg0 offset = 16 : <32> -> <16>
                %3 = thunky.slice_buffer %arg2 offset = 16 : <32> -> <16>
                thunky.call_thunk_proto %2, %arg6 : !thunky.buffer<16>, !thunky.buffer<16> name = "..." <thunk_proto = "...", asm_text = "...", binary = "...">
                thunky.call_thunk_proto %3, %arg6 : !thunky.buffer<16>, !thunky.buffer<16> name = "..." <thunk_proto = "...", asm_text = "...", binary = "...">
                thunky.copy %arg2, %arg1 : <32>, <32>
                return
              }
            }"""),
    )
    out_ref = jax.new_ref(out)
    outer_thunky(x, out_ref)
    np.testing.assert_allclose(np.asarray(out_ref[...]), expected, rtol=1e-5)

  def test_nested_embedded_thunk_preserves_kernel_binary_and_constant_offsets(
      self,
  ):
    """Verifies native CustomKernelThunk and thunky.constant preserve CUBIN/PTX binaries and constants across nested call_jax splicing."""
    const_vec = jnp.arange(16, dtype=jnp.float32) + 10.0

    def _add_const(r):
      r[...] = r[...] + const_vec

    @executor.jit
    def inner_thunky(x_ref):
      executor.call_jax(_add_const, x_ref)

    def mid_jax(x_ref):
      inner_thunky(x_ref)

    @executor.jit
    def outer_thunky(x_ref):
      executor.call_jax(mid_jax, x_ref)

    @jax.jit
    def run_nested(x):
      r = jax.new_ref(x)
      outer_thunky(r)
      return r[...]

    x = jnp.ones(16, dtype=jnp.float32)
    res = run_nested(x)
    self.assertArraysAllClose(np.asarray(res), np.asarray(x + const_vec))

    compiled = run_nested.lower(x).compile()
    with executor.make_ir_context():
      mlir_mod = executor.jax_executable_to_mlir(compiled)
    main_func = [
        op.operation
        for op in mlir_mod.body.operations
        if op.operation.name == "func.func"
    ][0]
    const_ops = [
        op.operation
        for op in main_func.regions[0].blocks[0].operations
        if op.operation.name == "thunky.constant"
    ]
    self.assertNotEmpty(const_ops)
    call_proto_ops = [
        op.operation
        for op in main_func.regions[0].blocks[0].operations
        if op.operation.name == "thunky.call_thunk_proto"
    ]
    self.assertNotEmpty(call_proto_ops)
    for cop in call_proto_ops:
      asm_text = jax._src.lib.mlir.ir.StringAttr(
          cop.attributes["asm_text"]
      ).value
      binary = jax._src.lib.mlir.ir.StringAttr(
          cop.attributes["binary"]
      ).value_bytes
      self.assertTrue(len(asm_text) > 0 or len(binary) > 0)

  def test_executable_to_mlir_constant_filtering(self):
    """Verifies jax_executable_to_mlir only attaches constant buffers to CallThunkProtoOps that reference them."""
    lut_mat = np.eye(64, dtype=np.float32) * 2.0

    @jax.jit
    def two_stage_fn(x, y):
      out1 = x @ jnp.asarray(lut_mat)
      out2 = y @ y
      return out1, out2

    compiled = two_stage_fn.lower(
        jax.ShapeDtypeStruct((64, 64), jnp.float32),
        jax.ShapeDtypeStruct((16, 16), jnp.float32),
    ).compile()
    with executor.make_ir_context():
      mlir_mod = executor.jax_executable_to_mlir(compiled)

    main_func = [
        op.operation
        for op in mlir_mod.body.operations
        if op.operation.name == "func.func"
    ][0]
    call_ops = [
        op.operation
        for op in main_func.regions[0].blocks[0].operations
        if op.operation.name == "thunky.call_thunk_proto"
    ]
    self.assertGreaterEqual(len(call_ops), 2)
    y_gemm_ops = [
        op
        for op in call_ops
        if any("!thunky.buffer<1024>" in str(v.type) for v in op.operands)
    ]
    self.assertNotEmpty(y_gemm_ops)
    for op in y_gemm_ops:
      operand_types = [str(v.type) for v in op.operands]
      self.assertNotIn("!thunky.buffer<16384>", operand_types)

    x_val = jnp.ones((64, 64), dtype=jnp.float32)
    y_val = jnp.ones((16, 16), dtype=jnp.float32) * 3.0
    out1, out2 = two_stage_fn(x_val, y_val)
    np.testing.assert_allclose(
        np.asarray(out1), np.ones((64, 64)) * 2.0, rtol=1e-5
    )
    np.testing.assert_allclose(
        np.asarray(out2), np.ones((16, 16)) * 144.0, rtol=1e-5
    )

  # ============================================================================
  # Control Flow (`cond`, `switch`, `while_loop`)
  # ============================================================================

  def test_cond_and_switch(self):
    """Verifies thunky.cond and thunky.switch lower to XLA:GPU ConditionalThunk and execute branches."""

    def true_branch_jax(a_ref, out_ref):
      out_ref[...] = a_ref[...] * 10.0

    def false_branch_jax(a_ref, out_ref):
      out_ref[...] = a_ref[...] + 5.0

    @executor.jit
    def cond_thunky_fn(pred_buf, x_buf, out_buf):
      def on_true():
        executor.call_jax(true_branch_jax, x_buf, out_buf)

      def on_false():
        executor.call_jax(false_branch_jax, x_buf, out_buf)

      executor.cond(pred_buf, on_true, on_false)

    x = jnp.array([1.0, 2.0, 3.0, 4.0], dtype=jnp.float32)

    out_true = jnp.zeros_like(x)
    self.assertEqual(
        _normalize_mlir(
            str(_lower_to_mlir(cond_thunky_fn, jnp.array(True), x, out_true))
        ),
        textwrap.dedent("""\
            module {
              func.func @main(%arg0: !thunky.buffer<1>, %arg1: !thunky.buffer<16>, %arg2: !thunky.buffer<16>, %arg3: !thunky.buffer<16>, %arg4: !thunky.buffer<16>) {
                thunky.cond %arg0 : <1> {
                  thunky.call_thunk_proto %arg1, %arg2 : !thunky.buffer<16>, !thunky.buffer<16> name = "..." <thunk_proto = "...", asm_text = "...", binary = "...">
                }, {
                  thunky.call_thunk_proto %arg1, %arg2 : !thunky.buffer<16>, !thunky.buffer<16> name = "..." <thunk_proto = "...", asm_text = "...", binary = "...">
                }
                return
              }
            }"""),
    )

    @jax.jit
    def run_cond(pred, x):
      out_ref = jax.new_ref(jnp.zeros_like(x))
      cond_thunky_fn(pred, x, out_ref)
      return out_ref[...]

    np.testing.assert_allclose(
        np.asarray(run_cond(jnp.array(True), x)),
        np.asarray(x) * 10.0,
        rtol=1e-5,
    )
    np.testing.assert_allclose(
        np.asarray(run_cond(jnp.array(False), x)),
        np.asarray(x) + 5.0,
        rtol=1e-5,
    )

    # Also verify multi-way branching via thunky.switch
    def branch0_jax(a_ref, out_ref):
      out_ref[...] = a_ref[...] + 1.0

    def branch1_jax(a_ref, out_ref):
      out_ref[...] = a_ref[...] + 2.0

    def branch2_jax(a_ref, out_ref):
      out_ref[...] = a_ref[...] + 3.0

    @executor.jit
    def switch_thunky_fn(idx_buf, x_buf, out_buf):
      executor.switch(
          idx_buf,
          [
              lambda: executor.call_jax(branch0_jax, x_buf, out_buf),
              lambda: executor.call_jax(branch1_jax, x_buf, out_buf),
              lambda: executor.call_jax(branch2_jax, x_buf, out_buf),
          ],
      )

    @jax.jit
    def run_switch(idx, x):
      out_ref = jax.new_ref(jnp.zeros_like(x))
      switch_thunky_fn(idx, x, out_ref)
      return out_ref[...]

    for idx_val, offset in [(0, 1.0), (1, 2.0), (2, 3.0)]:
      np.testing.assert_allclose(
          np.asarray(run_switch(jnp.int32(idx_val), x)),
          np.asarray(x) + offset,
          rtol=1e-5,
      )

  def test_while_loop(self):
    """Verifies thunky.while_loop lowers to XLA:GPU WhileThunk and iterates."""

    def check_cond_jax(i_ref, cond_ref):
      cond_ref[...] = i_ref[...] < 3

    def step_acc_jax(acc_ref):
      acc_ref[...] += 2.0

    def step_i_jax(i_ref):
      i_ref[...] += jnp.int32(1)

    @executor.jit(
        scratch_shapes=(
            jax.ShapeDtypeStruct((), jnp.int32),
            jax.ShapeDtypeStruct((), jnp.bool_),
        )
    )
    def while_thunky_fn(x_buf, out_buf, i_buf, cond_buf):
      executor.memzero(i_buf)
      executor.copy(x_buf, out_buf)

      def cond_fn():
        executor.call_jax(check_cond_jax, i_buf, cond_buf)

      def body_fn():
        executor.call_jax(step_acc_jax, out_buf)
        executor.call_jax(step_i_jax, i_buf)

      executor.while_loop(cond_buf, cond_fn, body_fn)

    x = jnp.array([1.0, 2.0, 3.0, 4.0], dtype=jnp.float32)
    out = jnp.zeros_like(x)
    self.assertEqual(
        _normalize_mlir(str(_lower_to_mlir(while_thunky_fn, x, out))),
        textwrap.dedent("""\
            module {
              func.func @main(%arg0: !thunky.buffer<16>, %arg1: !thunky.buffer<16>, %arg2: !thunky.buffer<4>, %arg3: !thunky.buffer<1>, %arg4: !thunky.buffer<16>) {
                thunky.memzero %arg2 : <4>
                thunky.copy %arg0, %arg1 : <16>, <16>
                thunky.while %arg3 : <1> cond {
                  thunky.call_thunk_proto %arg2, %arg3 : !thunky.buffer<4>, !thunky.buffer<1> name = "..." <thunk_proto = "...", asm_text = "...", binary = "...">
                } body {
                  thunky.call_thunk_proto %arg1 : !thunky.buffer<16> name = "..." <thunk_proto = "...", asm_text = "...", binary = "...">
                  thunky.call_thunk_proto %arg2 : !thunky.buffer<4> name = "..." <thunk_proto = "...", asm_text = "...", binary = "...">
                }
                return
              }
            }"""),
    )

    @jax.jit
    def run_while(x):
      out_ref = jax.new_ref(jnp.zeros_like(x))
      while_thunky_fn(x, out_ref)
      return out_ref[...]

    expected = np.asarray(x) + 6.0
    np.testing.assert_allclose(np.asarray(run_while(x)), expected, rtol=1e-5)

  # ============================================================================
  # Multi-Stream Concurrency (`async_start` & `async_done`)
  # ============================================================================

  def test_parallel_streams(self):
    """Verifies parallel execution across two computation streams using async_start and async_done."""

    def stream0_kernel(a_ref, out_ref):
      out_ref[...] = a_ref[...] * 3.0 + 1.0

    def stream1_kernel(b_ref, out_ref):
      out_ref[...] = b_ref[...] * 5.0 - 2.0

    @executor.jit
    def parallel_streams_fn(x_buf, y_buf, out0_buf, out1_buf):
      def stream0_work():
        executor.call_jax(stream0_kernel, x_buf, out0_buf)

      def stream1_work():
        executor.call_jax(stream1_kernel, y_buf, out1_buf)

      tok0 = executor.async_start(stream0_work, stream_id=0)
      tok1 = executor.async_start(stream1_work, stream_id=1)
      executor.async_done(tok0)
      executor.async_done(tok1)

    x = jnp.array([1.0, 2.0, 3.0, 4.0], dtype=jnp.float32)
    y = jnp.array([10.0, 20.0, 30.0, 40.0], dtype=jnp.float32)
    out0 = jnp.zeros_like(x)
    out1 = jnp.zeros_like(y)

    self.assertEqual(
        _normalize_mlir(
            str(_lower_to_mlir(parallel_streams_fn, x, y, out0, out1))
        ),
        textwrap.dedent("""\
            module {
              func.func @main(%arg0: !thunky.buffer<16>, %arg1: !thunky.buffer<16>, %arg2: !thunky.buffer<16>, %arg3: !thunky.buffer<16>, %arg4: !thunky.buffer<16>, %arg5: !thunky.buffer<16>) {
                %0 = thunky.async_start stream = 0 {
                  thunky.call_thunk_proto %arg0, %arg2 : !thunky.buffer<16>, !thunky.buffer<16> name = "..." <thunk_proto = "...", asm_text = "...", binary = "...">
                } : !thunky.token
                %1 = thunky.async_start stream = 1 {
                  thunky.call_thunk_proto %arg1, %arg3 : !thunky.buffer<16>, !thunky.buffer<16> name = "..." <thunk_proto = "...", asm_text = "...", binary = "...">
                } : !thunky.token
                thunky.async_done %0 : !thunky.token
                thunky.async_done %1 : !thunky.token
                return
              }
            }"""),
    )

    out0_ref = jax.new_ref(out0)
    out1_ref = jax.new_ref(out1)
    parallel_streams_fn(x, y, out0_ref, out1_ref)
    expected0 = np.asarray(x) * 3.0 + 1.0
    expected1 = np.asarray(y) * 5.0 - 2.0
    np.testing.assert_allclose(np.asarray(out0_ref[...]), expected0, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(out1_ref[...]), expected1, rtol=1e-5)

  # ============================================================================
  # Calling `@thunky.jit` from `@jax.jit` (State Discharge)
  # ============================================================================

  def test_calling_thunky_from_jax_jit(self):
    """Verifies calling a thunky program from @jax.jit folds thunks directly into XLA's ThunkSequence."""
    if jtu.test_device_matches(["rocm", "oneapi"]):
      self.skipTest("thunky.ptx_kernel takes PTX, which ROCm and oneAPI cannot load.")

    @executor.jit(scratch_shapes=jax.ShapeDtypeStruct((4,), jnp.float32))
    def thunky_add_one(in_buf, out_buf, scratch):
      executor.memzero(scratch)
      executor.copy(in_buf, scratch)
      executor.ptx_kernel(
          scratch,
          out_buf,
          written=[False, True],
          kernel_name="add_one_kernel",
          ptx=ADD_ONE_PTX,
          grid_dim=(1, 1, 1),
          block_dim=(4, 1, 1),
      )

    @jax.jit
    def outer_fn(x):
      y = x * 2.0
      z_ref = jax.new_ref(jnp.zeros_like(x))
      thunky_add_one(y, z_ref)
      return z_ref[...] + 5.0

    x = jnp.array([1.0, 2.0, 3.0, 4.0], dtype=jnp.float32)
    result = outer_fn(x)
    expected = (np.asarray(x) * 2.0 + 1.0) + 5.0
    np.testing.assert_allclose(np.asarray(result), expected, rtol=1e-5)

    # Verify XLA lowers the thunky program via thunky.inline_module
    compiled = outer_fn.lower(x).compile()
    self.assertIn("thunky.inline_module", compiled.as_text())

    # Verify passing a non-Ref array for a mutated parameter inside @jax.jit raises TypeError
    @jax.jit
    def bad_call(val, out_arr):
      thunky_add_one(val, out_arr)

    with self.assertRaisesRegex(TypeError, "must be passed as a Ref"):
      bad_call(x, jnp.zeros_like(x))

    # Verify state discharge with multiple slices of the same base Ref
    def accum_kernel(x_ref, y_ref):
      y_ref[...] += x_ref[...] * 2.0

    @jax.jit
    def run_in_place_sliced(x_arr, y_init):
      @executor.jit
      def prog(x_buf, y_init_buf, y_out_buf):
        executor.copy(y_init_buf, y_out_buf)
        executor.call_jax(accum_kernel, x_buf.at[:4], y_out_buf.at[:4])
        executor.call_jax(accum_kernel, x_buf.at[4:], y_out_buf.at[4:])

      y_out = jax.new_ref(jnp.zeros_like(y_init))
      prog(x_arr, y_init, y_out)
      return y_out[...]

    x_8 = jnp.arange(8, dtype=jnp.float32)
    y_8 = jnp.ones(8, dtype=jnp.float32) * 10.0
    res_sliced = run_in_place_sliced(x_8, y_8)
    np.testing.assert_allclose(
        np.asarray(res_sliced),
        np.asarray(y_8) + np.asarray(x_8) * 2.0,
        rtol=1e-5,
    )

  def test_jax_calls_thunky_calls_jax(self):
    """Verifies multi-level composition (@jax.jit -> @thunky.jit -> call_jax / nested @thunky.jit / control flow / streams)."""

    # 1. @jax.jit -> @thunky.jit -> call_jax
    def inner_jax_fn(a_ref, b_ref, out_ref):
      out_ref[...] = a_ref[...] * 3.0 + b_ref[...]

    @executor.jit(scratch_shapes=jax.ShapeDtypeStruct((4,), jnp.float32))
    def middle_thunky_fn(x_buf, y_buf, out_buf, scratch):
      executor.memzero(scratch)
      executor.call_jax(inner_jax_fn, x_buf, y_buf, scratch)
      executor.copy(scratch, out_buf)

    @jax.jit
    def outer_jax_fn(x, y):
      pre_x = x * 2.0
      mid_ref = jax.new_ref(jnp.zeros_like(x))
      middle_thunky_fn(pre_x, y, mid_ref)
      return mid_ref[...] - 1.0

    x = jnp.array([1.0, 2.0, 3.0, 4.0], dtype=jnp.float32)
    y = jnp.array([0.5, 1.5, 2.5, 3.5], dtype=jnp.float32)
    result = outer_jax_fn(x, y)
    expected = ((np.asarray(x) * 2.0) * 3.0 + np.asarray(y)) - 1.0
    np.testing.assert_allclose(np.asarray(result), expected, rtol=1e-5)

    compiled = outer_jax_fn.lower(x, y).compile()
    self.assertIn("thunky.inline_module", compiled.as_text())

    # 2. @jax.jit -> nested @thunky.jit
    @executor.jit(scratch_shapes=jax.ShapeDtypeStruct((4,), jnp.float32))
    def inner_nested(src_ref, dst_ref, scratch_ref):
      def scale_shift(a_ref, s_ref):
        s_ref[...] = a_ref[...] * 2.0 + 1.0

      executor.call_jax(scale_shift, src_ref, scratch_ref)
      executor.copy(scratch_ref, dst_ref)

    @executor.jit
    def outer_nested(in_ref, out_ref):
      inner_nested(in_ref.at[:4], out_ref.at[:4])
      inner_nested(in_ref.at[4:], out_ref.at[4:])

    @jax.jit
    def run_nested_folded(val):
      out_ref = jax.new_ref(jnp.zeros_like(val))
      outer_nested(val, out_ref)
      return out_ref[...]

    x_8 = jnp.arange(8, dtype=jnp.float32)
    np.testing.assert_allclose(
        np.asarray(run_nested_folded(x_8)),
        np.asarray(x_8) * 2.0 + 1.0,
        rtol=1e-5,
    )

    # 3. @jax.jit -> thunky.cond (verifying conditional_thunk in XLA executable)
    def _cond_true(a, o):
      o[...] = a[...] * 10.0

    def _cond_false(a, o):
      o[...] = a[...] + 5.0

    @executor.jit
    def cond_thunky(pred_buf, x_buf, out_buf):
      executor.cond(
          pred_buf,
          lambda: executor.call_jax(_cond_true, x_buf, out_buf),
          lambda: executor.call_jax(_cond_false, x_buf, out_buf),
      )

    @jax.jit
    def outer_cond(pred, val):
      out_ref = jax.new_ref(jnp.zeros_like(val))
      cond_thunky(pred, val, out_ref)
      return out_ref[...]

    np.testing.assert_allclose(
        np.asarray(outer_cond(jnp.array(True), x)),
        np.asarray(x) * 10.0,
        rtol=1e-5,
    )
    compiled = outer_cond.lower(jnp.array(True), x).compile()
    self.assertIn("thunky.inline_module", compiled.as_text())

    # 4. @jax.jit -> thunky.while_loop (verifying while_thunk in XLA executable)
    def _while_cond(i, c):
      c[...] = i[...] < 3

    def _while_add(acc):
      acc[...] = acc[...] + 2.0

    def _while_inc(i):
      i[...] = i[...] + jnp.int32(1)

    @executor.jit(
        scratch_shapes=(
            jax.ShapeDtypeStruct((), jnp.int32),
            jax.ShapeDtypeStruct((), jnp.bool_),
        )
    )
    def while_thunky(x_buf, out_buf, i_buf, cond_buf):
      executor.memzero(i_buf)
      executor.copy(x_buf, out_buf)
      executor.while_loop(
          cond_buf,
          lambda: executor.call_jax(_while_cond, i_buf, cond_buf),
          lambda: (
              executor.call_jax(_while_add, out_buf),
              executor.call_jax(_while_inc, i_buf),
          ),
      )

    @jax.jit
    def outer_while(val):
      out_ref = jax.new_ref(jnp.zeros_like(val))
      while_thunky(val, out_ref)
      return out_ref[...]

    np.testing.assert_allclose(
        np.asarray(outer_while(x)), np.asarray(x) + 6.0, rtol=1e-5
    )
    compiled = outer_while.lower(x).compile()
    self.assertIn("thunky.inline_module", compiled.as_text())

    # 5. @jax.jit -> thunky.async_start / async_done (verifying async_start_thunk)
    def _stream0_fn(a, o):
      o[...] = a[...] * 3.0 + 1.0

    def _stream1_fn(b, o):
      o[...] = b[...] * 5.0 - 2.0

    @executor.jit
    def parallel_thunky(a_buf, b_buf, out0_buf, out1_buf):
      tok0 = executor.async_start(
          lambda: executor.call_jax(_stream0_fn, a_buf, out0_buf),
          stream_id=0,
      )
      tok1 = executor.async_start(
          lambda: executor.call_jax(_stream1_fn, b_buf, out1_buf),
          stream_id=1,
      )
      executor.async_done(tok0)
      executor.async_done(tok1)

    @jax.jit
    def outer_parallel(a, b):
      out0_ref = jax.new_ref(jnp.zeros_like(a))
      out1_ref = jax.new_ref(jnp.zeros_like(b))
      parallel_thunky(a, b, out0_ref, out1_ref)
      return out0_ref[...], out1_ref[...]

    res0, res1 = outer_parallel(x, y)
    np.testing.assert_allclose(
        np.asarray(res0), np.asarray(x) * 3.0 + 1.0, rtol=1e-5
    )
    np.testing.assert_allclose(
        np.asarray(res1), np.asarray(y) * 5.0 - 2.0, rtol=1e-5
    )
    compiled = outer_parallel.lower(x, y).compile()
    self.assertIn("thunky.inline_module", compiled.as_text())

  def test_discharge_read_only_thunky_program(self):
    """Verifies state discharge of a read-only @thunky.jit function emits a non-empty dummy FFI output shape."""

    @executor.jit
    def read_only_thunky(x_ref):
      executor.ptx_kernel(
          x_ref,
          written=(False,),
          kernel_name="noop_read",
          ptx=(
              ".version 8.0\n.target sm_80\n.address_size 64\n"
              ".visible .entry noop_read(.param .u64 p0) { ret; }\n"
          ),
          grid_dim=(1, 1, 1),
          block_dim=(1, 1, 1),
          shmem_bytes=0,
      )

    def state_body(x_ref):
      read_only_thunky(x_ref)

    aval = AbstractRef(core.ShapedArray((4,), np.dtype(jnp.float32)))
    closed_jaxpr = jax.make_jaxpr(state_body)(aval)
    discharged_jaxpr = state_discharge.discharge_state(closed_jaxpr.jaxpr)
    ffi_eqns = [
        eqn for eqn in discharged_jaxpr.eqns if eqn.primitive.name == "ffi_call"
    ]
    self.assertNotEmpty(ffi_eqns)
    self.assertGreaterEqual(len(ffi_eqns[0].outvars), 1)

  # ============================================================================
  # XLA FFI Custom Call Thunks (`thunky.custom_call`) & Custom Hopper Kernels
  # ============================================================================

  def test_ffi_custom_call_thunk_direct_and_extracted_from_jax(self):
    """Verifies typed XLA FFI CustomCallThunk lowering (thunky.custom_call) and extraction from jax.ffi.ffi_call."""
    self.skipTest("No FFI handler registered for thunky.test_concat_rows_f32")
    shape = (4, 8)
    x = jnp.arange(32, dtype=jnp.float32).reshape(shape)
    y = (jnp.arange(32, dtype=jnp.float32) + 100.0).reshape(shape)

    # 1. Direct thunky.custom_call with typed 2D f32 shapes and backend_config
    @executor.jit
    def direct_ffi_prog(x_ref, y_ref, out_ref):
      executor.custom_call(
          "thunky.test_concat_rows_f32",
          operands=[x_ref, y_ref],
          results=[out_ref],
          backend_config={"split_row": 2},
      )

    out1 = jnp.zeros(shape, dtype=jnp.float32)
    mlir_text_1 = str(_lower_to_mlir(direct_ffi_prog, x, y, out1))
    self.assertIn("thunky.custom_call", mlir_text_1)
    self.assertIn("operand_shapes = [tensor<4x8xf32>, tensor<4x8xf32>]", mlir_text_1)
    self.assertIn("result_shapes = [tensor<4x8xf32>]", mlir_text_1)

    out1_ref = jax.new_ref(out1)
    direct_ffi_prog(x, y, out1_ref)
    expected_1 = jnp.concatenate([x[:2], y[2:]], axis=0)
    self.assertArraysAllClose(np.asarray(out1_ref[...]), np.asarray(expected_1))

    # 2. CustomCallThunk extracted by executable_to_mlir from jax.ffi.ffi_call inside thunky.call_jax
    def jax_ffi_concat(a_ref, b_ref, out_r):
      res = jax.ffi.ffi_call(
          "thunky.test_concat_rows_f32",
          jax.ShapeDtypeStruct(shape, jnp.float32),
      )(a_ref[...], b_ref[...], split_row=np.int64(3))
      out_r[...] = res

    @executor.jit
    def extracted_ffi_prog(a_val, b_val, out_ref):
      executor.call_jax(jax_ffi_concat, a_val, b_val, out_ref)

    out2 = jnp.zeros(shape, dtype=jnp.float32)
    mlir_text_2 = str(_lower_to_mlir(extracted_ffi_prog, x, y, out2))
    self.assertIn("thunky.custom_call", mlir_text_2)
    self.assertIn('target = "thunky.test_concat_rows_f32"', mlir_text_2)
    self.assertIn("operand_shapes = [tensor<4x8xf32>, tensor<4x8xf32>]", mlir_text_2)
    self.assertIn("result_shapes = [tensor<4x8xf32>]", mlir_text_2)

    out2_ref = jax.new_ref(out2)
    extracted_ffi_prog(x, y, out2_ref)
    expected_2 = jnp.concatenate([x[:3], y[3:]], axis=0)
    self.assertArraysAllClose(np.asarray(out2_ref[...]), np.asarray(expected_2))

  def test_cusolver_potrf_ffi_custom_call(self):
    """Verifies calling JAX's registered cusolver_potrf_ffi handler via thunky.custom_call."""
    # Ensure gpu_solver FFI custom calls (including cusolver_potrf_ffi) are registered.
    _ = jnp.linalg.cholesky

    m = jnp.array(
        [
            [4.0, 12.0, -16.0],
            [12.0, 37.0, -43.0],
            [-16.0, -43.0, 98.0],
        ],
        dtype=jnp.float32,
    )

    @executor.jit(scratch_shapes=jax.ShapeDtypeStruct((), jnp.int32))
    def cholesky_in_place(a_ref, info_ref):
      if jtu.test_device_matches(["oneapi"]):
        target_name = "oneapisolver_potrf_ffi"
      elif jtu.test_device_matches(["rocm"]):
        target_name = "hipsolver_potrf_ffi"
      else:
        target_name = "cusolver_potrf_ffi"

      # Because a_ref is symmetric in memory and cuSOLVER expects column-major,
      # lower=False computes the column-major upper triangle, which is the
      # row-major lower triangle L such that A = L @ L.T.
      executor.custom_call(
          target_name,
          operands=[a_ref],
          results=[a_ref, info_ref],
          backend_config={"lower": False},
      )

    @jax.jit
    def run_cholesky(a):
      a_ref = jax.new_ref(a)
      cholesky_in_place(a_ref)
      return jnp.tril(a_ref[...])

    res = run_cholesky(m)
    expected = jnp.linalg.cholesky(m)
    self.assertArraysAllClose(np.asarray(res), np.asarray(expected), rtol=1e-5)

  def test_pallas_gpu_interleaved_with_call_jax(self):
    """Combines a Pallas Mosaic GPU kernel (TMA async copies + barriers) and standard JAX via thunky.call_jax, both standalone and folded inside @jax.jit."""
    if not jtu.is_cuda_compute_capability_at_least("9.0"):
      self.skipTest("Pallas Mosaic GPU TMA test requires Hopper (sm_90+) GPU")

    shape = (128, 128)
    dtype = jnp.float32

    @plgpu.kernel(
        scratch_types=[
            plgpu.SMEM(shape, dtype),
            plgpu.Barrier(),
        ],
    )
    def tma_copy_kernel(src_ref, dst_ref, smem_ref, barrier_ref):
      plgpu.copy_gmem_to_smem(src_ref, smem_ref, barrier_ref)
      plgpu.barrier_wait(barrier_ref)
      plgpu.copy_smem_to_gmem(smem_ref, dst_ref)
      plgpu.wait_smem_to_gmem(0)

    def postprocess(a_ref, out_ref):
      out_ref[...] = a_ref[...] * 3.0 + 1.0

    @executor.jit(scratch_shapes=jax.ShapeDtypeStruct(shape, dtype))
    def combined_prog(in_buf, out_buf, copied_buf):
      executor.call_jax(tma_copy_kernel, in_buf, copied_buf)
      executor.call_jax(postprocess, copied_buf, out_buf)

    # 1. Standalone execution
    x = jnp.arange(128 * 128, dtype=jnp.float32).reshape(shape)
    out = jax.new_ref(jnp.zeros_like(x))
    combined_prog(x, out)
    expected = np.asarray(x) * 3.0 + 1.0
    np.testing.assert_allclose(np.asarray(out[...]), expected, rtol=1e-5)

    # 2. Folded inside @jax.jit
    @jax.jit
    def outer_jax_fn(val):
      pre = val + 1.0
      mid_ref = jax.new_ref(jnp.zeros(shape, dtype))
      combined_prog(pre, mid_ref)
      return mid_ref[...] - 2.0

    folded_out = outer_jax_fn(x)
    expected_folded = ((np.asarray(x) + 1.0) * 3.0 + 1.0) - 2.0
    np.testing.assert_allclose(
        np.asarray(folded_out), expected_folded, rtol=1e-5
    )

  # ============================================================================
  # Collectives & Mesh Lowering (Single-GPU / AbstractMesh)
  # ============================================================================

  def test_all_to_all_split_dimension_and_buffer_sequences(self):
    """Verifies all_to_all validates has_split_dimension=False on single buffers and supports sequences of buffers per rank."""

    @executor.jit
    def bad_all_to_all(src_ref, dst_ref):
      executor.all_to_all(
          src_ref,
          dst_ref,
          "x",
          has_split_dimension=False,
      )

    aval = AbstractRef(core.ShapedArray((4,), np.dtype(jnp.float32)))
    abstract_mesh = jax.sharding.AbstractMesh(
        (2,), ("x",), axis_types=(jax.sharding.AxisType.Manual,)
    )
    with jax.sharding.use_abstract_mesh(abstract_mesh):
      with self.assertRaises(ValueError):
        _trace_jaxpr(bad_all_to_all, aval, aval)

    @executor.jit
    def tuple_all_to_all(src0_ref, src1_ref, dst0_ref, dst1_ref):
      executor.all_to_all(
          (src0_ref, src1_ref),
          (dst0_ref, dst1_ref),
          "x",
          has_split_dimension=False,
      )

    with jax.sharding.use_abstract_mesh(abstract_mesh):
      _trace_jaxpr(tuple_all_to_all, aval, aval, aval, aval)
      _lower_to_mlir(tuple_all_to_all, aval, aval, aval, aval)

  def test_collective_permute_with_non_participating_ranks(self):
    """Verifies thunky.collective_permute supports axis_name and axis_index_groups including non-participating ranks."""
    sig = inspect.signature(executor.collective_permute)
    self.assertIn("axis_name", sig.parameters)
    self.assertIn("axis_index_groups", sig.parameters)

    @executor.jit
    def permute_subset(src_ref, dst_ref):
      executor.collective_permute(
          src_ref,
          dst_ref,
          "x",
          source_target_pairs=((0, 1),),
      )

    aval = AbstractRef(core.ShapedArray((4,), np.dtype(jnp.float32)))
    abstract_mesh_4 = jax.sharding.AbstractMesh(
        (4,), ("x",), axis_types=(jax.sharding.AxisType.Manual,)
    )
    with jax.sharding.use_abstract_mesh(abstract_mesh_4):
      module = _lower_to_mlir(permute_subset, aval, aval)
    main_func = [
        op.operation
        for op in module.body.operations
        if op.operation.name == "func.func"
    ][0]
    cp_ops = [
        op.operation
        for op in main_func.regions[0].blocks[0].operations
        if op.operation.name == "thunky.collective_permute"
    ]
    self.assertLen(cp_ops, 1)
    self.assertIn("replica_groups", cp_ops[0].attributes)
    self.assertIn(
        "[array<i64: 0, 1, 2, 3>]", str(cp_ops[0].attributes["replica_groups"])
    )

    # Also verify 2D mesh and axis_index_groups resolution
    @executor.jit
    def ar_2d_and_subgroups(src_ref, dst_ref):
      executor.all_reduce(src_ref, dst_ref, "x")
      executor.all_reduce(
          src_ref, dst_ref, ("x", "y"), axis_index_groups=((0, 1), (2, 3))
      )

    abstract_mesh_2x2 = jax.sharding.AbstractMesh(
        (2, 2),
        ("x", "y"),
        axis_types=(
            jax.sharding.AxisType.Manual,
            jax.sharding.AxisType.Manual,
        ),
    )
    with jax.sharding.use_abstract_mesh(abstract_mesh_2x2):
      mod_2x2 = str(_lower_to_mlir(ar_2d_and_subgroups, aval, aval))
    self.assertIn("[array<i64: 0, 2>, array<i64: 1, 3>]", mod_2x2)
    self.assertIn("[array<i64: 0, 1>, array<i64: 2, 3>]", mod_2x2)

  def test_call_jax_with_large_abstract_mesh(self):
    """Verifies call_jax lowers using AbstractMesh directly even when mesh size exceeds local device count."""
    large_abstract_mesh = jax.sharding.AbstractMesh(
        (16,), ("x",), axis_types=(jax.sharding.AxisType.Manual,)
    )

    def _add_one(r):
      r[...] = r[...] + 1.0

    @executor.jit
    def prog(x_ref):
      executor.call_jax(_add_one, x_ref)

    aval = AbstractRef(core.ShapedArray((4,), np.dtype(jnp.float32)))
    with jax.sharding.use_abstract_mesh(large_abstract_mesh):
      _lower_to_mlir(prog, aval)

  def test_non_manual_mesh_raises_error(self):
    """Verifies calling a thunky function in a non-manual mesh environment raises ValueError."""
    mesh = Mesh(np.array(jax.devices()[:1]), ("x",))

    @executor.jit
    def kernel(a_ref, out_ref):
      executor.copy(a_ref, out_ref)

    x = jnp.ones((1, 4), dtype=jnp.float32)
    with self.assertRaisesRegex(ValueError, "manual mode"):
      with jax.set_mesh(mesh):
        out_ref = jax.new_ref(jnp.zeros_like(x))
        kernel(x, out_ref)

  # ============================================================================
  # Nested Control Flow & Inner jax.jit Control Flow
  # ============================================================================

  def test_nested_cond_in_cond(self):
    """Tests nested thunky.cond inside thunky.cond across all branch combinations."""

    def add_val(val):
      def _fn(buf):
        buf[...] = buf[...] + val

      return _fn

    @executor.jit
    def nested_cond_prog(p0_buf, p1_buf, x_buf, out_buf):
      executor.copy(x_buf, out_buf)
      executor.cond(
          p0_buf,
          lambda: executor.cond(
              p1_buf,
              lambda: executor.call_jax(add_val(10.0), out_buf),
              lambda: executor.call_jax(add_val(20.0), out_buf),
          ),
          lambda: executor.cond(
              p1_buf,
              lambda: executor.call_jax(add_val(30.0), out_buf),
              lambda: executor.call_jax(add_val(40.0), out_buf),
          ),
      )

    @jax.jit
    def run_nested_cond(p0, p1, x):
      out_ref = jax.new_ref(jnp.zeros_like(x))
      nested_cond_prog(p0, p1, x, out_ref)
      return out_ref[...]

    x = jnp.array([1.0, 2.0, 3.0, 4.0], dtype=jnp.float32)
    cases = [
        (True, True, 10.0),
        (True, False, 20.0),
        (False, True, 30.0),
        (False, False, 40.0),
    ]
    for p0, p1, expected_offset in cases:
      res = run_nested_cond(jnp.array(p0), jnp.array(p1), x)
      np.testing.assert_allclose(
          np.asarray(res), np.asarray(x) + expected_offset, rtol=1e-5
      )

    mlir_mod = _lower_to_mlir(
        nested_cond_prog, jnp.array(True), jnp.array(True), x, x
    )
    mlir_str = str(mlir_mod)
    self.assertEqual(mlir_str.count("thunky.cond"), 3)

    compiled = run_nested_cond.lower(
        jnp.array(True), jnp.array(True), x
    ).compile()
    self.assertIn("thunky.inline_module", compiled.as_text())

  def test_nested_while_in_while(self):
    """Tests a nested thunky.while_loop inside another thunky.while_loop."""

    def check_lt(limit):
      def _fn(idx_ref, cond_ref):
        cond_ref[...] = idx_ref[...] < jnp.int32(limit)

      return _fn

    def inc_int(idx_ref):
      idx_ref[...] = idx_ref[...] + jnp.int32(1)

    def add_product(i_ref, j_ref, out_ref):
      factor = (i_ref[...] + 1).astype(jnp.float32) * (j_ref[...] + 1).astype(
          jnp.float32
      )
      out_ref[...] = out_ref[...] + factor

    @executor.jit(
        scratch_shapes=(
            jax.ShapeDtypeStruct((), jnp.int32),
            jax.ShapeDtypeStruct((), jnp.int32),
            jax.ShapeDtypeStruct((), jnp.bool_),
            jax.ShapeDtypeStruct((), jnp.bool_),
        )
    )
    def nested_while_prog(x_buf, out_buf, i_buf, j_buf, cond_i_buf, cond_j_buf):
      executor.copy(x_buf, out_buf)
      executor.memzero(i_buf)

      def outer_body():
        executor.memzero(j_buf)
        executor.while_loop(
            cond_j_buf,
            lambda: executor.call_jax(check_lt(3), j_buf, cond_j_buf),
            lambda: (
                executor.call_jax(add_product, i_buf, j_buf, out_buf),
                executor.call_jax(inc_int, j_buf),
            ),
        )
        executor.call_jax(inc_int, i_buf)

      executor.while_loop(
          cond_i_buf,
          lambda: executor.call_jax(check_lt(2), i_buf, cond_i_buf),
          outer_body,
      )

    @jax.jit
    def run_nested_while(x):
      out_ref = jax.new_ref(jnp.zeros_like(x))
      nested_while_prog(x, out_ref)
      return out_ref[...]

    x = jnp.array([5.0, 10.0, 15.0, 20.0], dtype=jnp.float32)
    res = run_nested_while(x)
    # Sum over i in {0, 1}, j in {0, 1, 2} of (i+1)*(j+1) = (1 + 2) * (1 + 2 + 3) = 3 * 6 = 18.0
    np.testing.assert_allclose(np.asarray(res), np.asarray(x) + 18.0, rtol=1e-5)

    mlir_str = str(_lower_to_mlir(nested_while_prog, x, x))
    self.assertEqual(mlir_str.count("thunky.while"), 2)

    compiled = run_nested_while.lower(x).compile()
    self.assertIn("thunky.inline_module", compiled.as_text())

  def test_nested_cond_and_while_mixtures(self):
    """Tests cond inside while_loop and while_loop inside cond."""

    def check_lt(limit):
      def _fn(idx_ref, cond_ref):
        cond_ref[...] = idx_ref[...] < jnp.int32(limit)

      return _fn

    def is_even(idx_ref, pred_ref):
      pred_ref[...] = (idx_ref[...] % jnp.int32(2)) == jnp.int32(0)

    def inc_int(idx_ref):
      idx_ref[...] = idx_ref[...] + jnp.int32(1)

    def add_const(c):
      def _fn(buf):
        buf[...] = buf[...] + c

      return _fn

    def mul_const(c):
      def _fn(buf):
        buf[...] = buf[...] * c

      return _fn

    # Mixture 1: cond inside while_loop (4 steps: step 0->+3, step 1->*2, step 2->+3, step 3->*2)
    @executor.jit(
        scratch_shapes=(
            jax.ShapeDtypeStruct((), jnp.int32),
            jax.ShapeDtypeStruct((), jnp.bool_),
            jax.ShapeDtypeStruct((), jnp.bool_),
        )
    )
    def cond_in_while_prog(
        x_buf, out_buf, step_buf, loop_cond_buf, branch_pred_buf
    ):
      executor.copy(x_buf, out_buf)
      executor.memzero(step_buf)

      def loop_body():
        executor.call_jax(is_even, step_buf, branch_pred_buf)
        executor.cond(
            branch_pred_buf,
            lambda: executor.call_jax(add_const(3.0), out_buf),
            lambda: executor.call_jax(mul_const(2.0), out_buf),
        )
        executor.call_jax(inc_int, step_buf)

      executor.while_loop(
          loop_cond_buf,
          lambda: executor.call_jax(check_lt(4), step_buf, loop_cond_buf),
          loop_body,
      )

    # Mixture 2: while_loop inside cond
    @executor.jit(
        scratch_shapes=(
            jax.ShapeDtypeStruct((), jnp.int32),
            jax.ShapeDtypeStruct((), jnp.bool_),
        )
    )
    def while_in_cond_prog(mode_buf, x_buf, out_buf, idx_buf, loop_cond_buf):
      executor.copy(x_buf, out_buf)
      executor.memzero(idx_buf)
      executor.cond(
          mode_buf,
          lambda: executor.while_loop(
              loop_cond_buf,
              lambda: executor.call_jax(check_lt(3), idx_buf, loop_cond_buf),
              lambda: (
                  executor.call_jax(add_const(5.0), out_buf),
                  executor.call_jax(inc_int, idx_buf),
              ),
          ),
          lambda: executor.while_loop(
              loop_cond_buf,
              lambda: executor.call_jax(check_lt(2), idx_buf, loop_cond_buf),
              lambda: (
                  executor.call_jax(mul_const(3.0), out_buf),
                  executor.call_jax(inc_int, idx_buf),
              ),
          ),
      )

    @jax.jit
    def run_mixtures(mode, x):
      mid_ref = jax.new_ref(jnp.zeros_like(x))
      out_ref = jax.new_ref(jnp.zeros_like(x))
      cond_in_while_prog(x, mid_ref)
      while_in_cond_prog(mode, mid_ref, out_ref)
      return out_ref[...]

    x = jnp.array([1.0, 2.0, 3.0, 4.0], dtype=jnp.float32)
    # After cond_in_while(x):
    # step 0 (even): x + 3
    # step 1 (odd): (x + 3) * 2
    # step 2 (even): (x + 3) * 2 + 3
    # step 3 (odd): ((x + 3) * 2 + 3) * 2 = 4*x + 18
    mid_expected = 4.0 * np.asarray(x) + 18.0

    # When mode=True: adds 5.0 three times -> mid_expected + 15.0
    res_true = run_mixtures(jnp.array(True), x)
    np.testing.assert_allclose(
        np.asarray(res_true), mid_expected + 15.0, rtol=1e-5
    )

    # When mode=False: multiplies by 3.0 twice -> mid_expected * 9.0
    res_false = run_mixtures(jnp.array(False), x)
    np.testing.assert_allclose(
        np.asarray(res_false), mid_expected * 9.0, rtol=1e-5
    )

    compiled = run_mixtures.lower(jnp.array(True), x).compile()
    self.assertIn("thunky.inline_module", compiled.as_text())

  def test_collatz_while_and_cond(self):
    """Computes Collatz stopping time using nested thunky.while_loop and thunky.cond."""

    def check_gt_one(n_ref, cond_ref):
      cond_ref[...] = n_ref[...] > jnp.int32(1)

    def check_is_even(n_ref, even_ref):
      even_ref[...] = (n_ref[...] % jnp.int32(2)) == jnp.int32(0)

    def collatz_even(n_ref):
      n_ref[...] = n_ref[...] // jnp.int32(2)

    def collatz_odd(n_ref):
      n_ref[...] = jnp.int32(3) * n_ref[...] + jnp.int32(1)

    def increment_steps(steps_ref):
      steps_ref[...] = steps_ref[...] + jnp.int32(1)

    @executor.jit(
        scratch_shapes=(
            jax.ShapeDtypeStruct((), jnp.int32),
            jax.ShapeDtypeStruct((), jnp.bool_),
            jax.ShapeDtypeStruct((), jnp.bool_),
        )
    )
    def collatz_length(
        n_in_buf, steps_out_buf, n_buf, loop_cond_buf, is_even_buf
    ):
      executor.copy(n_in_buf, n_buf)
      executor.memzero(steps_out_buf)

      def loop_body():
        executor.call_jax(check_is_even, n_buf, is_even_buf)
        executor.cond(
            is_even_buf,
            lambda: executor.call_jax(collatz_even, n_buf),
            lambda: executor.call_jax(collatz_odd, n_buf),
        )
        executor.call_jax(increment_steps, steps_out_buf)

      executor.while_loop(
          loop_cond_buf,
          lambda: executor.call_jax(check_gt_one, n_buf, loop_cond_buf),
          loop_body,
      )

    @jax.jit
    def run_collatz(n):
      steps_ref = jax.new_ref(jnp.int32(0))
      collatz_length(n, steps_ref)
      return steps_ref[...]

    for n_val, expected_steps in [(1, 0), (6, 8), (19, 20), (27, 111)]:
      self.assertEqual(int(run_collatz(jnp.int32(n_val))), expected_steps)

  def test_whiles_and_conds_inside_inner_jax_jit(self):
    """Tests splicing inner jax.jit functions containing lax.while_loop and lax.cond into thunky."""

    @jax.jit
    def inner_jax_control_flow(pred_ref, x_ref, out_ref):
      p = pred_ref[...]
      val = x_ref[...]

      def true_branch(v):
        # lax.while_loop inside lax.cond
        def cond_fun(state):
          i, _ = state
          return i < 4

        def body_fun(state):
          i, acc = state
          # lax.cond inside lax.while_loop
          next_acc = jax.lax.cond(
              (i % 2) == 0,
              lambda a: a + 10.0,
              lambda a: a * 2.0,
              acc,
          )
          return i + 1, next_acc

        _, final_acc = jax.lax.while_loop(cond_fun, body_fun, (jnp.int32(0), v))
        return final_acc

      def false_branch(v):
        # lax.fori_loop (lowered to WhileThunk) inside lax.cond false branch
        return jax.lax.fori_loop(0, 3, lambda i, acc: acc - 5.0, v)

      out_ref[...] = jax.lax.cond(p, true_branch, false_branch, val)

    @executor.jit
    def thunky_calling_jax_control_flow(pred_buf, x_buf, out_buf):
      executor.memzero(out_buf)
      executor.call_jax(inner_jax_control_flow, pred_buf, x_buf, out_buf)

    @jax.jit
    def outer_runner(pred, x):
      out_ref = jax.new_ref(jnp.zeros_like(x))
      thunky_calling_jax_control_flow(pred, x, out_ref)
      return out_ref[...]

    x = jnp.array([1.0, 2.0, 3.0, 4.0], dtype=jnp.float32)

    # Verify that jax_executable_to_mlir / lower_to_mlir translates the inner jax.jit's
    # ConditionalThunk and WhileThunk into thunky.cond and thunky.while MLIR ops!
    mlir_mod = _lower_to_mlir(
        thunky_calling_jax_control_flow, jnp.array(True), x, x
    )
    mlir_str = str(mlir_mod)
    self.assertIn("thunky.cond", mlir_str)
    self.assertIn("thunky.while", mlir_str)

    # True branch:
    # i=0 (even): v + 10
    # i=1 (odd): (v + 10) * 2
    # i=2 (even): (v + 10) * 2 + 10
    # i=3 (odd): ((v + 10) * 2 + 10) * 2 = 4*v + 60
    res_true = outer_runner(jnp.array(True), x)
    np.testing.assert_allclose(
        np.asarray(res_true), 4.0 * np.asarray(x) + 60.0, rtol=1e-5
    )

    # False branch: subtracts 5.0 three times -> v - 15.0
    res_false = outer_runner(jnp.array(False), x)
    np.testing.assert_allclose(
        np.asarray(res_false), np.asarray(x) - 15.0, rtol=1e-5
    )

    compiled = outer_runner.lower(jnp.array(True), x).compile()
    self.assertIn("thunky.inline_module", compiled.as_text())

  # ============================================================================
  # Collective Group Thunk (kGroup)
  # ============================================================================

  def test_collective_group_rejects_non_collectives(self):
    """Verifies that thunky.collective_group rejects non-collective operations."""

    @executor.jit
    def invalid_group_prog(a_buf, out_buf):
      executor.collective_group(lambda: executor.copy(a_buf, out_buf))

    a = jnp.array([1.0, 2.0, 3.0, 4.0], dtype=jnp.float32)
    with self.assertRaisesRegex(
        ValueError, "can only contain collective operations"
    ):
      _lower_to_mlir(invalid_group_prog, a, a)

  def test_collective_group_lowering(self):
    """Tests thunky.collective_group MLIR lowering using an AbstractMesh."""

    @executor.jit
    def grouped_collectives_prog(a_buf, b_buf, out_a_buf, out_b_buf):
      executor.collective_group(
          lambda: (
              executor.all_reduce(
                  a_buf, out_a_buf, "x", reduction="sum"
              ),
              executor.collective_permute(
                  b_buf, out_b_buf, "x", source_target_pairs=((0, 1), (1, 0))
              ),
          )
      )

    a_slice = jnp.array([1.0, 2.0], dtype=jnp.float32)
    b_slice = jnp.array([10.0, 20.0], dtype=jnp.float32)
    abstract_mesh = jax.sharding.AbstractMesh(
        (2,), ("x",), axis_types=(jax.sharding.AxisType.Manual,)
    )
    with jax.sharding.use_abstract_mesh(abstract_mesh):
      mlir_mod = _lower_to_mlir(
          grouped_collectives_prog, a_slice, b_slice, a_slice, b_slice
      )
    self.assertIn("thunky.collective_group", str(mlir_mod))

  def test_call_jax_arbitrary_programs(self):
    """Verifies that arbitrary jax.jit programs (cuFFT, cuSOLVER, TopK/Sort, constants, sliced views) work inside thunky.call_jax."""
    # Large constant table + FFT + Triangular solve + Sort
    lut_np = np.linspace(-1.0, 1.0, 256, dtype=np.float32)

    def complex_jax_fn(
        x_ref,
        tri_a_ref,
        tri_b_ref,
        out_fft_ref,
        out_tri_ref,
        out_sort_ref,
    ):
      lut = jnp.array(lut_np)
      # Indexing into a constant table + elementwise
      x = x_ref[...] + lut[None, None, : x_ref.shape[-1]]
      # cuFFT
      fft_val = jnp.fft.fft(x.astype(jnp.complex64))
      out_fft_ref[...] = jnp.real(fft_val)
      # Triangular solve (cuSOLVER / TriangularSolveThunk)
      tri_sol = jax.scipy.linalg.solve_triangular(
          tri_a_ref[...], tri_b_ref[...], lower=True
      )
      out_tri_ref[...] = tri_sol
      # Sort / CustomCall with comparator computation
      out_sort_ref[...] = jnp.sort(x, axis=-1)

    @executor.jit
    def thunky_prog(
        x_buf,
        tri_a_buf,
        tri_b_buf,
        out_fft_buf,
        out_tri_buf,
        out_sort_buf,
    ):
      # Pass a sliced sub-buffer for out_sort_buf to verify non-zero base slice rebasing
      executor.call_jax(
          complex_jax_fn,
          x_buf,
          tri_a_buf,
          tri_b_buf,
          out_fft_buf,
          out_tri_buf,
          out_sort_buf.at[1:3],
      )

    @jax.jit
    def run_all(x, tri_a, tri_b):
      out_fft = jax.new_ref(jnp.zeros_like(x))
      out_tri = jax.new_ref(jnp.zeros_like(tri_b))
      out_sort_padded = jax.new_ref(
          jnp.zeros((4, x.shape[1], x.shape[2]), dtype=x.dtype)
      )
      thunky_prog(
          x,
          tri_a,
          tri_b,
          out_fft,
          out_tri,
          out_sort_padded,
      )
      return out_fft[...], out_tri[...], out_sort_padded[...]

    x_np = np.random.RandomState(0).randn(2, 4, 16).astype(np.float32)
    tri_a_np = (
        np.tril(np.random.RandomState(2).randn(8, 8).astype(np.float32))
        + np.eye(8, dtype=np.float32) * 3.0
    )
    tri_b_np = np.random.RandomState(3).randn(8, 4).astype(np.float32)

    res_fft, res_tri, res_sort_padded = run_all(
        jnp.array(x_np),
        jnp.array(tri_a_np),
        jnp.array(tri_b_np),
    )

    x_plus_lut = x_np + lut_np[None, None, :16]
    expected_fft = np.real(np.fft.fft(x_plus_lut.astype(np.complex64)))
    expected_tri = jax.scipy.linalg.solve_triangular(
        jnp.array(tri_a_np), jnp.array(tri_b_np), lower=True
    )
    expected_sort = np.sort(x_plus_lut, axis=-1)

    np.testing.assert_allclose(
        np.asarray(res_fft), expected_fft, rtol=1e-4, atol=1e-4
    )
    np.testing.assert_allclose(
        np.asarray(res_tri), np.asarray(expected_tri), rtol=1e-4, atol=1e-4
    )
    np.testing.assert_allclose(
        np.asarray(res_sort_padded[1:3]), expected_sort, rtol=1e-5, atol=1e-5
    )

  def test_eager_jit_trace_caching(self):
    """Verifies repeated eager @thunky.jit calls hit pe.trace_to_jaxpr cache."""
    trace_count = 0

    @executor.jit
    def copy_thunk(src, dst):
      nonlocal trace_count
      trace_count += 1
      dst[...] = src[...]

    src = jax.new_ref(jnp.array([1.0, 2.0, 3.0, 4.0], dtype=jnp.float32))
    dst = jax.new_ref(jnp.zeros((4,), dtype=jnp.float32))
    copy_thunk(src, dst)
    self.assertEqual(trace_count, 1)
    np.testing.assert_allclose(np.asarray(dst[...]), [1.0, 2.0, 3.0, 4.0])

    src2 = jax.new_ref(jnp.array([5.0, 6.0, 7.0, 8.0], dtype=jnp.float32))
    copy_thunk(src2, dst)
    self.assertEqual(trace_count, 1)
    np.testing.assert_allclose(np.asarray(dst[...]), [5.0, 6.0, 7.0, 8.0])


class ThunkyValidationTest(jtu.JaxTestCase):

  def test_ptx_kernel_validation(self):
    ref_a = AbstractRef(core.ShapedArray((4,), np.float32))
    ref_b = AbstractRef(core.ShapedArray((4,), np.float32))

    @executor.jit
    def bad_written(a, b):
      executor.ptx_kernel(
          a, b, written=[False], kernel_name="k", ptx=ADD_ONE_PTX
      )

    with self.assertRaisesRegex(ValueError, "written length"):
      jax.make_jaxpr(bad_written)(ref_a, ref_b)

    @executor.jit
    def bad_grid(a):
      kwargs = {"grid_dim": (1, 1)}
      executor.ptx_kernel(
          a, written=[True], kernel_name="k", ptx=ADD_ONE_PTX, **kwargs
      )

    with self.assertRaisesRegex(ValueError, "grid_dim"):
      jax.make_jaxpr(bad_grid)(ref_a)

    @executor.jit
    def bad_block(a):
      kwargs = {"block_dim": (32,)}
      executor.ptx_kernel(
          a, written=[True], kernel_name="k", ptx=ADD_ONE_PTX, **kwargs
      )

    with self.assertRaisesRegex(ValueError, "block_dim"):
      jax.make_jaxpr(bad_block)(ref_a)

  def test_all_gather_and_reduce_scatter_size_validation(self):
    mesh = jax.sharding.AbstractMesh(
        (2,), ("x",), axis_types=(jax.sharding.AxisType.Manual,)
    )
    ref_4a = AbstractRef(core.ShapedArray((4,), np.float32))
    ref_4b = AbstractRef(core.ShapedArray((4,), np.float32))
    ref_8 = AbstractRef(core.ShapedArray((8,), np.float32))

    @executor.jit
    def bad_ag(src, dst):
      executor.all_gather(src, dst, "x")

    @executor.jit
    def bad_rs(src, dst):
      executor.reduce_scatter(src, dst, "x")

    with jax.sharding.use_abstract_mesh(mesh):
      with self.assertRaisesRegex(ValueError, "all_gather dst buffer size"):
        jax.make_jaxpr(bad_ag)(ref_4a, ref_4b)
      with self.assertRaisesRegex(ValueError, "reduce_scatter src buffer size"):
        jax.make_jaxpr(bad_rs)(ref_4a, ref_4b)
      # Matching sizes succeed.
      jax.make_jaxpr(bad_ag)(ref_4a, ref_8)
      jax.make_jaxpr(bad_rs)(ref_8, ref_4a)


if __name__ == "__main__":
  absltest.main(testLoader=jtu.JaxTestLoader())
