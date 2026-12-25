# Copyright 2024 The JAX Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""(Deviceless) tests for the Mosaic GPU MLIR dialect."""

import contextlib
import io
import os
import re
import tempfile
from typing import overload

from absl.testing import parameterized
import jax
from jax import numpy as jnp
from jax._src import config
from jax._src import hypothesis_test_util as htu
from jax._src import test_util as jtu
from jax._src.interpreters import mlir as mlir_interpreter
from jax._src.lib.mlir import ir
from jax._src.lib.mlir.dialects import arith
from jax._src.lib.mlir.dialects import builtin
from jax._src.lib.mlir.dialects import func
from jax._src.lib.mlir.dialects import gpu
from jax._src.lib.mlir.dialects import llvm
from jax._src.lib.mlir.dialects import memref
from jax._src.lib.mlir.dialects import scf
from jax._src.lib.mlir.dialects import vector
from jax.experimental.mosaic import gpu as mgpu
from jax.experimental.mosaic.gpu import dialect_lowering as lowering
from jax.experimental.mosaic.gpu import launch_context
from jax.experimental.mosaic.gpu import layouts
from jax.experimental.mosaic.gpu import tcgen05
from jax.experimental.mosaic.gpu import utils as mgpu_utils

try:
  import hypothesis as hp
  import hypothesis.strategies as hps
  htu.setup_hypothesis()
except ImportError:
  hp = hps = None


_cext = mgpu.dialect._cext if mgpu.dialect is not None else None
TileTransformAttr = mgpu.dialect.TileTransformAttr
SwizzleTransformAttr = mgpu.dialect.SwizzleTransformAttr


config.parse_flags_with_absl()


def _make_ir_context():
  context = ir.Context()
  context.append_dialect_registry(mlir_interpreter.upstream_dialects)
  context.load_all_available_dialects()
  mgpu.dialect.register_dialect(context)
  return context


def walk_operations(op: ir.OpView, callback):
  for region in op.operation.regions:
    for block in region:
      for block_op in block:
        walk_operations(block_op, callback)
  callback(op)


def is_mosaic_gpu_op(op: ir.OpView) -> bool:
  return op.name.startswith("mosaic_gpu.")


def workgroup_ptr_ty() -> ir.Type:
  workgroup_nvptx_address_space = mgpu_utils.gpu_address_space_to_nvptx(
      gpu.AddressSpace.Workgroup
  )
  return llvm.PointerType.get(workgroup_nvptx_address_space)


@overload
def undefs(ty: ir.Type, /) -> ir.Value: ...


@overload
def undefs(
    ty0: ir.Type, ty1: ir.Type, /, *tys: ir.Type
) -> list[ir.Value]: ...


def undefs(*tys: ir.Type) -> ir.Value | list[ir.Value]:
  """Returns undefined values of the given types."""
  # TODO(allanrenucci): Use `ub.poison` once Python bindings are available.
  values = [builtin.unrealized_conversion_cast([ty], []) for ty in tys]
  return values[0] if len(values) == 1 else values


class MosaicGpuTest(parameterized.TestCase):

  def setUp(self):
    if jax.version._version != jax.lib.__version__:
      raise self.skipTest("Test requires matching jax and jaxlib versions")
    super().setUp()
    if jtu.test_device_matches(["rocm"]):
      self.skipTest("Mosaic GPU is not supported on ROCm.")
    self.enter_context(_make_ir_context())
    self.enter_context(ir.Location.unknown())
    self.module = ir.Module.create()
    i32 = ir.IntegerType.get_signless(32)
    self.module.operation.attributes["mosaic_gpu.arch_major"] = (
        ir.IntegerAttr.get(i32, 9)
    )
    self.module.operation.attributes["mosaic_gpu.arch_minor"] = (
        ir.IntegerAttr.get(i32, 0)
    )

  def find_ops(self, op_type) -> list[ir.Operation]:
    result = []

    def callback(op: ir.OpView):
      if isinstance(op, op_type):
        result.append(op)

    for op in self.module.body.operations:
      walk_operations(op, callback)
    return result

  @contextlib.contextmanager
  def kernel(self, cluster_size=(1, 1, 1)):
    with ir.InsertionPoint(self.module.body):
      func_op = func.FuncOp("main", ir.FunctionType.get([], []))
      entry_block = func_op.add_entry_block()
      with ir.InsertionPoint(entry_block):
        i32 = ir.IntegerType.get_signless(32)
        cst_smem = arith.constant(i32, 228 * 1024)
        launch_op = gpu.LaunchOp(
            (1, 1, 1),
            (128, 1, 1),
            dynamic_shared_memory_size=cst_smem,
        )
        dummy_buffers = llvm.mlir_undef(llvm.PointerType.get())
        launch_ctx = launch_context.LaunchContext(
            self.module,
            launch_context.Scratch(launch_op),
            cluster_size=cluster_size,
            buffers=dummy_buffers,
        )
        func.ReturnOp([])
    with ir.InsertionPoint(launch_op.body.blocks[0]):
      yield launch_ctx
      gpu.terminator()


class DialectTest(MosaicGpuTest):

  def test_dialect_module_is_loaded(self):
    self.assertTrue(_cext.globals._check_dialect_module_loaded("mosaic_gpu"))

  def test_barrier_type_bindings(self):
    barrier_ty = mgpu.dialect.BarrierType.get()
    self.assertIsInstance(barrier_ty, ir.Type)
    self.assertIsInstance(barrier_ty, mgpu.dialect.BarrierType)
    self.assertFalse(barrier_ty.orders_tensor_core)

    barrier_ty = ir.Type.parse("!mosaic_gpu.barrier")
    self.assertIsInstance(barrier_ty, mgpu.dialect.BarrierType)
    self.assertFalse(barrier_ty.orders_tensor_core)

    barrier_ty = mgpu.dialect.BarrierType.get(orders_tensor_core=True)
    self.assertIsInstance(barrier_ty, mgpu.dialect.BarrierType)
    self.assertTrue(barrier_ty.orders_tensor_core)

    barrier_ty = ir.Type.parse("!mosaic_gpu.barrier<orders_tensor_core=true>")
    self.assertIsInstance(barrier_ty, mgpu.dialect.BarrierType)
    self.assertTrue(barrier_ty.orders_tensor_core)

  def test_b6x16_p32_type_bindings(self):
    f6_ty = ir.Float6E2M3FNType.get()
    b6x16p32_ty = mgpu.dialect.B6x16P32Type.get(f6_ty)
    self.assertIsInstance(b6x16p32_ty, ir.Type)
    self.assertIsInstance(b6x16p32_ty, mgpu.dialect.B6x16P32Type)
    self.assertEqual(b6x16p32_ty.element_type, f6_ty)
    self.assertEqual(mgpu_utils.bitwidth(b6x16p32_ty), 128)

    parsed_ty = ir.Type.parse("!mosaic_gpu.b6x16_p32<f6E2M3FN>")
    self.assertEqual(parsed_ty, b6x16p32_ty)

    with self.assertRaisesRegex(
        ir.MLIRError, "element type must be 6-bit wide"
    ):
      ir.Type.parse("!mosaic_gpu.b6x16_p32<f16>")

  def test_p2b6_type_bindings(self):
    f6_ty = ir.Float6E2M3FNType.get()
    p2b6_ty = mgpu.dialect.P2B6Type.get(f6_ty)
    self.assertIsInstance(p2b6_ty, ir.Type)
    self.assertIsInstance(p2b6_ty, mgpu.dialect.P2B6Type)
    self.assertEqual(p2b6_ty.element_type, f6_ty)
    self.assertEqual(mgpu_utils.bitwidth(p2b6_ty), 8)

    parsed_ty = ir.Type.parse("!mosaic_gpu.p2b6<f6E2M3FN>")
    self.assertEqual(parsed_ty, p2b6_ty)

    with self.assertRaisesRegex(
        ir.MLIRError, "element type must be 6-bit wide"
    ):
      ir.Type.parse("!mosaic_gpu.p2b6<i8>")

  def test_copy_partition_attr_bindings(self):
    replicated = mgpu.dialect.CopyReplicatedAttr.get()
    self.assertIsInstance(replicated, ir.Attribute)
    self.assertIsInstance(replicated, mgpu.dialect.CopyPartitionAttrInterface)
    self.assertIsInstance(replicated, mgpu.dialect.CopyReplicatedAttr)
    replicated = ir.Attribute.parse("#mosaic_gpu.copy_replicated")
    self.assertIsInstance(replicated, mgpu.dialect.CopyReplicatedAttr)

    partitioned = mgpu.dialect.CopyPartitionedAttr.get(axis=1)
    self.assertIsInstance(partitioned, ir.Attribute)
    self.assertIsInstance(partitioned, mgpu.dialect.CopyPartitionAttrInterface)
    self.assertIsInstance(partitioned, mgpu.dialect.CopyPartitionedAttr)
    self.assertEqual(partitioned.axis, 1)
    partitioned = ir.Attribute.parse("#mosaic_gpu.copy_partitioned<axis=1>")
    self.assertIsInstance(partitioned, mgpu.dialect.CopyPartitionedAttr)
    self.assertEqual(partitioned.axis, 1)

  @parameterized.parameters(
      (1, ir.F16Type.get, 16, "h"),
      (1, ir.BF16Type.get, 16, "h"),
      (1, lambda: ir.IntegerType.get_signless(16), 16, "h"),
      (2, lambda: ir.IntegerType.get_signless(8), 16, "h"),
      (2, ir.F16Type.get, 32, "r"),
      (2, ir.BF16Type.get, 32, "r"),
      (2, lambda: ir.IntegerType.get_signless(16), 32, "r"),
      (4, lambda: ir.IntegerType.get_signless(8), 32, "r"),
      (1, ir.F32Type.get, 32, "r"),
      (1, lambda: ir.IntegerType.get_signless(32), 32, "r"),
  )
  def test_inline_ptx_vector_operands_and_results(
      self, length, get_elem_ty, ptx_bits, expected_constraint
  ):
    with self.kernel():
      vec_ty = ir.VectorType.get((length,), get_elem_ty())
      arg = undefs(vec_ty)
      res = mgpu_utils.inline_ptx(
          f"mov.b{ptx_bits} $0, $1;", arg, result_types=vec_ty
      )
      self.assertEqual(res.type, vec_ty)
    self.assertTrue(self.module.operation.verify())
    [asm_op] = self.find_ops(llvm.InlineAsmOp)
    self.assertEqual(
        asm_op.constraints.value,
        f"={expected_constraint},{expected_constraint}",
    )

  @parameterized.parameters(
      lambda: ir.VectorType.get((2,), ir.F32Type.get()),
      lambda: ir.VectorType.get((2,), ir.IntegerType.get_signless(32)),
      lambda: ir.VectorType.get((4,), ir.F16Type.get()),
      lambda: ir.VectorType.get((1,), ir.F64Type.get()),
      lambda: ir.VectorType.get((1,), ir.IntegerType.get_signless(8)),
      lambda: ir.VectorType.get((3,), ir.IntegerType.get_signless(16)),
      lambda: ir.VectorType.get((4,), ir.IntegerType.get_signless(4)),
      lambda: ir.VectorType.get((8,), ir.IntegerType.get_signless(4)),
      lambda: ir.VectorType.get((2,), ir.IntegerType.get_signed(16)),
      lambda: ir.VectorType.get((2,), ir.IntegerType.get_unsigned(16)),
      lambda: ir.VectorType.get((2,), ir.Float8E4M3FNType.get()),
      lambda: ir.VectorType.get((4,), ir.Float8E4M3FNType.get()),
      lambda: ir.VectorType.get((8,), ir.Float4E2M1FNType.get()),
      lambda: ir.VectorType.get((1, 2), ir.F16Type.get()),
      lambda: ir.VectorType.get((2,), ir.F16Type.get(), scalable=[True]),
  )
  def test_inline_ptx_unsupported_vector_types(self, get_vec_ty):
    with self.kernel():
      vec_ty = get_vec_ty()
      arg = undefs(vec_ty)
      with self.assertRaises(NotImplementedError):
        mgpu_utils.inline_ptx("nop;", arg)
      with self.assertRaises(NotImplementedError):
        mgpu_utils.inline_ptx("nop;", result_types=vec_ty)

  def test_initialize_barrier_op_arrival_count_must_be_strictly_positive(self):
    with ir.InsertionPoint(self.module.body):
      mgpu.dialect.initialize_barrier(
          llvm.UndefOp(workgroup_ptr_ty()),
          arrival_count=0,
          num_barriers=2,
          orders_tensor_core=False,
      )
    with self.assertRaisesRegex(ir.MLIRError, "value is positive"):
      self.module.operation.verify()

  def test_initialize_barrier_op_with_a_non_shared_base_pointer_fails(self):
    with ir.InsertionPoint(self.module.body):
      mgpu.dialect.initialize_barrier(
          llvm.UndefOp(llvm.PointerType.get(address_space=0)),
          arrival_count=1,
          num_barriers=2,
          orders_tensor_core=False,
      )
    with self.assertRaisesRegex(ir.MLIRError, "pointer in address space 3"):
      self.module.operation.verify()

  def test_initialize_barrier_op_with_a_positive_arrival_count_passes(self):
    with ir.InsertionPoint(self.module.body):
      mgpu.dialect.initialize_barrier(
          llvm.UndefOp(workgroup_ptr_ty()),
          arrival_count=1,
          num_barriers=2,
          orders_tensor_core=False,
      )
    self.assertTrue(self.module.operation.verify())

  def test_tcgen05_commit_arrive_op(self):
    with ir.InsertionPoint(self.module.body):
      barrier, pred = undefs(
          ir.MemRefType.get([], mgpu.dialect.BarrierType.get(True)),
          ir.IntegerType.get_signless(1),
      )
      mgpu.dialect.tcgen05_commit_arrive(barrier)
      mgpu.dialect.tcgen05_commit_arrive(barrier, predicate=pred)
      mgpu.dialect.tcgen05_commit_arrive(barrier, commit_a_read_only=True)
    self.assertTrue(self.module.operation.verify())

  def test_async_load_op_source_and_dest_must_have_same_element_type(self):
    with ir.InsertionPoint(self.module.body):
      source, destination, barrier, *indices = undefs(
          ir.MemRefType.get([4, 8], ir.F32Type.get()),
          ir.MemRefType.get([4, 8], ir.F64Type.get()),
          ir.MemRefType.get([], mgpu.dialect.BarrierType.get()),
          ir.IntegerType.get_signless(32),
          ir.IntegerType.get_signless(32),
      )
      mgpu.dialect.async_load(
          source,
          destination,
          indices,
          slice_lengths=[4, 8],
          barrier=barrier,
          collective=ir.ArrayAttr.get([]),
      )

    with self.assertRaisesRegex(
        ir.MLIRError,
        "`source` and `destination` memrefs must have the same element",
    ):
      self.module.operation.verify()

  def test_async_load_op_slice_lengths_must_be_larger_than_minus_two(self):
    with ir.InsertionPoint(self.module.body):
      source, destination, barrier, *indices = undefs(
          ir.MemRefType.get([4, 8], ir.F32Type.get()),
          ir.MemRefType.get([4, 8], ir.F32Type.get()),
          ir.MemRefType.get([], mgpu.dialect.BarrierType.get()),
          ir.IntegerType.get_signless(32),
          ir.IntegerType.get_signless(32),
      )
      mgpu.dialect.async_load(
          source,
          destination,
          indices,
          slice_lengths=[-2, 8],
          barrier=barrier,
          collective=ir.ArrayAttr.get([]),
      )

    with self.assertRaisesRegex(
        ir.MLIRError,
        "The `slice_lengths` attribute must not contain values less than -1",
    ):
      self.module.operation.verify()

  def test_async_load_op_source_and_dest_ranks_must_match_with_collapse(self):
    with ir.InsertionPoint(self.module.body):
      source, destination, barrier, *indices = undefs(
          ir.MemRefType.get([1, 4, 8], ir.F32Type.get()),
          ir.MemRefType.get([4], ir.F32Type.get()),
          ir.MemRefType.get([], mgpu.dialect.BarrierType.get()),
          ir.IntegerType.get_signless(32),
          ir.IntegerType.get_signless(32),
          ir.IntegerType.get_signless(32),
      )
      mgpu.dialect.async_load(
          source,
          destination,
          indices,
          slice_lengths=[-1, 4, 8],
          barrier=barrier,
          collective=ir.ArrayAttr.get([]),
      )

    with self.assertRaisesRegex(
        ir.MLIRError,
        "`destination` plus the number of collapsed dimensions as indicated",
    ):
      self.module.operation.verify()

  def test_async_load_op_indices_size_must_match_source_rank(self):
    with ir.InsertionPoint(self.module.body):
      source, destination, barrier, *indices = undefs(
          ir.MemRefType.get([4, 8], ir.F32Type.get()),
          ir.MemRefType.get([4, 8], ir.F32Type.get()),
          ir.MemRefType.get([], mgpu.dialect.BarrierType.get()),
          ir.IntegerType.get_signless(32),
      )
      mgpu.dialect.async_load(
          source,
          destination,
          indices,
          barrier=barrier,
          slice_lengths=[4, 8],
          collective=ir.ArrayAttr.get([]),
      )

    with self.assertRaisesRegex(
        ir.MLIRError,
        "The size of `indices` must be equal to the rank of `source`",
    ):
      self.module.operation.verify()

  def test_async_load_op_slice_lengths_size_must_match_source_rank(self):
    with ir.InsertionPoint(self.module.body):
      source, destination, barrier, *indices = undefs(
          ir.MemRefType.get([4], ir.F32Type.get()),
          ir.MemRefType.get([4], ir.F32Type.get()),
          ir.MemRefType.get([], mgpu.dialect.BarrierType.get()),
          ir.IntegerType.get_signless(32),
      )
      mgpu.dialect.async_load(
          source,
          destination,
          indices,
          slice_lengths=[4, 8],
          barrier=barrier,
          collective=ir.ArrayAttr.get([]),
      )

    with self.assertRaisesRegex(
        ir.MLIRError,
        "The size of `slice_lengths` must be equal to the rank of `source`",
    ):
      self.module.operation.verify()

  def test_async_load_op_slice_collective_must_be_unique(self):
    with ir.InsertionPoint(self.module.body):
      i32 = ir.IntegerType.get_signless(32)
      source, destination, barrier, *indices = undefs(
          ir.MemRefType.get([4], ir.F32Type.get()),
          ir.MemRefType.get([4], ir.F32Type.get()),
          ir.MemRefType.get([], mgpu.dialect.BarrierType.get()),
          i32,
      )
      mgpu.dialect.async_load(
          source,
          destination,
          indices,
          slice_lengths=[4],
          barrier=barrier,
          collective=ir.ArrayAttr.get([
              ir.IntegerAttr.get(i32, mgpu.dialect.Dimension.x),
              ir.IntegerAttr.get(i32, mgpu.dialect.Dimension.x),
          ]),
      )

    with self.assertRaisesRegex(
        ir.MLIRError,
        "The `collective` attribute must not contain duplicate dimensions",
    ):
      self.module.operation.verify()

  def test_async_load_op_vector_indices_shape_must_match_slice_lengths(self):
    with ir.InsertionPoint(self.module.body):
      i32 = ir.IntegerType.get_signless(32)
      source, destination, barrier, *indices = undefs(
          ir.MemRefType.get([4, 8], ir.F32Type.get()),
          ir.MemRefType.get([4, 8], ir.F32Type.get()),
          ir.MemRefType.get([], mgpu.dialect.BarrierType.get()),
          i32,
          ir.VectorType.get([4], i32),
      )
      mgpu.dialect.async_load(
          source,
          destination,
          indices,
          barrier=barrier,
          slice_lengths=[4, 8],
          collective=ir.ArrayAttr.get([]),
      )

    with self.assertRaisesRegex(
        ir.MLIRError,
        "The size of the vector index must be equal to the slice length",
    ):
      self.module.operation.verify()

  def test_async_load_op_only_one_vector_index_allowed(self):
    with ir.InsertionPoint(self.module.body):
      i32 = ir.IntegerType.get_signless(32)
      source, destination, barrier, *indices = undefs(
          ir.MemRefType.get([4, 8], ir.F32Type.get()),
          ir.MemRefType.get([4, 8], ir.F32Type.get()),
          ir.MemRefType.get([], mgpu.dialect.BarrierType.get()),
          ir.VectorType.get([4], i32),
          ir.VectorType.get([4], i32),
      )
      mgpu.dialect.async_load(
          source,
          destination,
          indices,
          slice_lengths=[4, 4],
          barrier=barrier,
          collective=ir.ArrayAttr.get([]),
      )

    with self.assertRaisesRegex(
        ir.MLIRError,
        "Only one index may be a vector.*dimensions 0 and 1.",
    ):
      self.module.operation.verify()

  @parameterized.parameters(
      ("EvictNormal", "evict_normal"),
      ("EvictFirst", "evict_first"),
      ("EvictLast", "evict_last"),
  )
  def test_async_load_op_l2_cache_hint_valid_and_roundtrip(
      self, hint_name, hint_str
  ):
    # TODO(jianmingt): Remove once minimum jaxlib version is >= 0.12.2.
    if not hasattr(mgpu.dialect, "L2CacheHint"):
      self.skipTest("Test requires jaxlib >= 0.12.2")
    hint_enum = getattr(mgpu.dialect.L2CacheHint, hint_name)
    self.assertEqual(str(hint_enum), hint_str)
    with ir.InsertionPoint(self.module.body):
      i32 = ir.IntegerType.get_signless(32)
      source, destination, barrier, *indices = undefs(
          ir.MemRefType.get([4, 8], ir.F32Type.get()),
          ir.MemRefType.get([4, 8], ir.F32Type.get()),
          ir.MemRefType.get([], mgpu.dialect.BarrierType.get()),
          i32,
          i32,
      )
      load_op = mgpu.dialect.AsyncLoadOp(
          source,
          destination,
          indices,
          slice_lengths=[4, 8],
          barrier=barrier,
          collective=ir.ArrayAttr.get([]),
          l2_cache_hint=hint_enum,
      )

    self.assertTrue(self.module.operation.verify())
    self.assertEqual(ir.IntegerAttr(load_op.l2_cache_hint).value, int(hint_enum))

    # Textual MLIR round-trip preserves the l2_cache_hint property.
    parsed_text = ir.Module.parse(str(self.module))
    self.assertTrue(parsed_text.operation.verify())
    text_loads = [
        op
        for op in parsed_text.body.operations
        if isinstance(op, mgpu.dialect.AsyncLoadOp)
    ]
    self.assertLen(text_loads, 1)
    self.assertEqual(
        ir.IntegerAttr(text_loads[0].l2_cache_hint).value, int(hint_enum)
    )

    # Bytecode MLIR round-trip preserves the l2_cache_hint property.
    buf = io.BytesIO()
    self.module.operation.write_bytecode(buf)
    parsed_bytecode = ir.Module.parse(buf.getvalue())
    self.assertTrue(parsed_bytecode.operation.verify())
    bytecode_loads = [
        op
        for op in parsed_bytecode.body.operations
        if isinstance(op, mgpu.dialect.AsyncLoadOp)
    ]
    self.assertLen(bytecode_loads, 1)
    self.assertEqual(
        ir.IntegerAttr(bytecode_loads[0].l2_cache_hint).value, int(hint_enum)
    )

  def test_async_load_op_invalid_l2_cache_hint_value_fails(self):
    # TODO(jianmingt): Remove once minimum jaxlib version is >= 0.12.2.
    if not hasattr(mgpu.dialect, "L2CacheHint"):
      self.skipTest("Test requires jaxlib >= 0.12.2")
    with ir.InsertionPoint(self.module.body):
      i32 = ir.IntegerType.get_signless(32)
      source, destination, barrier, *indices = undefs(
          ir.MemRefType.get([4, 8], ir.F32Type.get()),
          ir.MemRefType.get([4, 8], ir.F32Type.get()),
          ir.MemRefType.get([], mgpu.dialect.BarrierType.get()),
          i32,
          i32,
      )
      mgpu.dialect.async_load(
          source,
          destination,
          indices,
          slice_lengths=[4, 8],
          barrier=barrier,
          collective=ir.ArrayAttr.get([]),
          l2_cache_hint=mgpu.dialect.L2CacheHint.EvictFirst,
      )

    valid_mlir = str(self.module)
    self.assertIn("l2_cache_hint = 1 : i32", valid_mlir)
    invalid_int_mlir = valid_mlir.replace(
        "l2_cache_hint = 1 : i32", "l2_cache_hint = 99 : i32"
    )
    with self.assertRaisesRegex(
        ir.MLIRError,
        "Invalid attribute `l2_cache_hint` in property conversion",
    ):
      ir.Module.parse(invalid_int_mlir)

    invalid_type_mlir = valid_mlir.replace(
        "l2_cache_hint = 1 : i32", 'l2_cache_hint = "evict_first"'
    )
    with self.assertRaisesRegex(
        ir.MLIRError,
        "Invalid attribute `l2_cache_hint` in property conversion",
    ):
      ir.Module.parse(invalid_type_mlir)

  def test_async_load_op_l2_cache_hint_requires_barrier(self):
    # TODO(jianmingt): Remove once minimum jaxlib version is >= 0.12.2.
    if not hasattr(mgpu.dialect, "L2CacheHint"):
      self.skipTest("Test requires jaxlib >= 0.12.2")
    with ir.InsertionPoint(self.module.body):
      i32 = ir.IntegerType.get_signless(32)
      source, destination, *indices = undefs(
          ir.MemRefType.get([4, 8], ir.F32Type.get()),
          ir.MemRefType.get([4, 8], ir.F32Type.get()),
          i32,
          i32,
      )
      mgpu.dialect.async_load(
          source,
          destination,
          indices,
          slice_lengths=[4, 8],
          barrier=None,
          collective=ir.ArrayAttr.get([]),
          oob_fill_mode=ir.IntegerAttr.get(
              i32, mgpu.dialect.OOBFillMode.kPromiseInBounds
          ),
          l2_cache_hint=mgpu.dialect.L2CacheHint.EvictFirst,
      )

    with self.assertRaisesRegex(
        ir.MLIRError,
        "`l2_cache_hint` requires a `barrier`",
    ):
      self.module.operation.verify()

  @parameterized.parameters(
      ((2, 8, 16), (32, 16), (-1,), (0,), (1,)),
      ((2, 8, 8, 16), (32, 16), (-1, -1), (-1, -1), (1, 2)),
      ((2, 4, 8, 8, 16), (4, 8, 16), (-16, 0, -1), (15, 0, 1), (1, 4, 8)),
  )
  def test_async_load_im2col_op_valid(
      self, source_shape, dest_shape, lower_bounds, upper_bounds, strides
  ):
    f16 = ir.F16Type.get()
    i32 = ir.IntegerType.get_signless(32)
    i16 = ir.IntegerType.get_signless(16)
    rank = len(source_shape)
    with ir.InsertionPoint(self.module.body):
      source, destination, barrier, *rest = undefs(
          ir.MemRefType.get(source_shape, f16),
          ir.MemRefType.get(dest_shape, f16),
          ir.MemRefType.get([], mgpu.dialect.BarrierType.get()),
          *([i32] * rank),
          *([i16] * (rank - 2)),
      )
      mgpu.dialect.async_load_im2col(
          source,
          destination,
          barrier,
          rest[:rank],
          rest[rank:],
          window_lower_bounds=lower_bounds,
          window_upper_bounds=upper_bounds,
          window_strides=strides,
      )
    self.assertTrue(self.module.operation.verify())

  @parameterized.parameters(
      dict(dest_bitwidth=32, error="must have the same element type"),
      dict(
          source_bitwidth=4,
          dest_bitwidth=4,
          error="Sub-byte types are not supported",
      ),
      dict(
          source_shape=(8, 16),
          num_indices=2,
          error="rank of `source` must be in [3, 5]",
      ),
      dict(dest_shape=(16,), error="rank of `destination` must be at least 2"),
      dict(
          dest_shape=(2, ir.ShapedType.get_dynamic_size(), 16),
          error="statically shaped memref",
      ),
      dict(
          dest_shape=(1025, 16),
          error="number of rows in `destination` must be in [1, 1024]",
      ),
      dict(
          dest_shape=(32, 264),
          error="number of columns in `destination` must be in [1, 256]",
      ),
      dict(dest_shape=(32, 12), error="bytewidth divisible by 16"),
      dict(
          num_indices=3,
          error="size of `indices` must be equal to the rank of `source`",
      ),
      dict(
          num_filter_offsets=1,
          error="size of `filter_offsets` must be equal",
      ),
      dict(
          window_lower_bounds=[0],
          error="size of `window_lower_bounds` must be equal",
      ),
      dict(
          window_upper_bounds=[0],
          error="size of `window_upper_bounds` must be equal",
      ),
      dict(
          window_strides=[1],
          error="size of `window_strides` must be equal",
      ),
      dict(
          window_lower_bounds=[-129, 0],
          error="Window bounds at spatial dimension 0 must be in [-128, 127]",
      ),
      dict(
          window_lower_bounds=[4, 0],
          window_upper_bounds=[-4, 0],
          error="Window bounds must have non-zero extent",
      ),
      dict(
          window_strides=[1, 9],
          error="Window stride at spatial dimension 1 must be in [1, 8]",
      ),
  )
  def test_async_load_im2col_op_invalid(
      self,
      *,
      error,
      source_shape=(2, 8, 8, 16),
      dest_shape=(32, 16),
      source_bitwidth=16,
      dest_bitwidth=16,
      num_indices=4,
      num_filter_offsets=2,
      window_lower_bounds=(0, 0),
      window_upper_bounds=(0, 0),
      window_strides=(1, 1),
  ):
    i32 = ir.IntegerType.get_signless(32)
    i16 = ir.IntegerType.get_signless(16)
    with ir.InsertionPoint(self.module.body):
      source, destination, barrier, *rest = undefs(
          ir.MemRefType.get(
              source_shape, ir.IntegerType.get_signless(source_bitwidth)
          ),
          ir.MemRefType.get(
              dest_shape, ir.IntegerType.get_signless(dest_bitwidth)
          ),
          ir.MemRefType.get([], mgpu.dialect.BarrierType.get()),
          *([i32] * num_indices),
          *([i16] * num_filter_offsets),
      )
      mgpu.dialect.async_load_im2col(
          source,
          destination,
          barrier,
          rest[:num_indices],
          rest[num_indices:],
          window_lower_bounds=window_lower_bounds,
          window_upper_bounds=window_upper_bounds,
          window_strides=window_strides,
      )
    with self.assertRaisesRegex(ir.MLIRError, re.escape(error)):
      self.module.operation.verify()

  def test_async_store_op_source_and_dest_must_have_same_element_type(self):
    with ir.InsertionPoint(self.module.body):
      source, destination, *indices = undefs(
          ir.MemRefType.get([4, 8], ir.F32Type.get()),
          ir.MemRefType.get([4, 8], ir.F64Type.get()),
          ir.IntegerType.get_signless(32),
          ir.IntegerType.get_signless(32),
      )
      mgpu.dialect.async_store(
          source,
          destination,
          indices,
          slice_lengths=[4, 8],
      )

    with self.assertRaisesRegex(
        ir.MLIRError,
        "`source` and `destination` memrefs must have the same element",
    ):
      self.module.operation.verify()

  def test_async_store_op_slice_lengths_must_be_larger_than_minus_two(self):
    with ir.InsertionPoint(self.module.body):
      source, destination, *indices = undefs(
          ir.MemRefType.get([4, 8], ir.F32Type.get()),
          ir.MemRefType.get([4, 8], ir.F32Type.get()),
          ir.IntegerType.get_signless(32),
          ir.IntegerType.get_signless(32),
      )
      mgpu.dialect.async_store(
          source,
          destination,
          indices,
          slice_lengths=[-2, 8],
      )

    with self.assertRaisesRegex(
        ir.MLIRError,
        "The `slice_lengths` attribute must not contain values less than -1",
    ):
      self.module.operation.verify()

  def test_async_store_op_source_and_dest_ranks_must_match_with_collapse(self):
    with ir.InsertionPoint(self.module.body):
      source, destination, *indices = undefs(
          ir.MemRefType.get([4], ir.F32Type.get()),
          ir.MemRefType.get([1, 4, 8], ir.F32Type.get()),
          ir.IntegerType.get_signless(32),
          ir.IntegerType.get_signless(32),
          ir.IntegerType.get_signless(32),
      )
      mgpu.dialect.async_store(
          source,
          destination,
          indices,
          slice_lengths=[-1, 4, 8],
      )

    with self.assertRaisesRegex(
        ir.MLIRError,
        "`source` plus the number of collapsed dimensions as indicated",
    ):
      self.module.operation.verify()

  def test_async_store_op_indices_size_must_match_destination_rank(self):
    with ir.InsertionPoint(self.module.body):
      source, destination, *indices = undefs(
          ir.MemRefType.get([4, 8], ir.F32Type.get()),
          ir.MemRefType.get([4, 8], ir.F32Type.get()),
          ir.IntegerType.get_signless(32),
      )
      mgpu.dialect.async_store(
          source,
          destination,
          indices,
          slice_lengths=[4, 8],
      )

    with self.assertRaisesRegex(
        ir.MLIRError,
        "The size of `indices` must be equal to the rank of `destination`",
    ):
      self.module.operation.verify()

  def test_async_store_op_slice_lengths_size_must_match_source_rank(self):
    with ir.InsertionPoint(self.module.body):
      source, destination, *indices = undefs(
          ir.MemRefType.get([4], ir.F32Type.get()),
          ir.MemRefType.get([4], ir.F32Type.get()),
          ir.IntegerType.get_signless(32),
      )
      mgpu.dialect.async_store(
          source,
          destination,
          indices,
          slice_lengths=[4, 8],
      )

    with self.assertRaisesRegex(
        ir.MLIRError,
        "The size of `slice_lengths` must be equal to the rank of"
        " `destination`",
    ):
      self.module.operation.verify()

  def test_async_store_op_with_gmem_peer_id(self):
    with ir.InsertionPoint(self.module.body):
      i32 = ir.IntegerType.get_signless(32)
      ref_ty = ir.MemRefType.get([4, 8], ir.F32Type.get())
      source, destination, peer_id, *indices = undefs(
          ref_ty, ref_ty, i32, i32, i32
      )
      mgpu.dialect.async_store(
          source,
          destination,
          indices,
          slice_lengths=[4, 8],
          gmem_peer_id=peer_id,
      )
    self.assertTrue(self.module.operation.verify())

  def test_async_store_op_with_global_broadcast(self):
    with ir.InsertionPoint(self.module.body):
      i32 = ir.IntegerType.get_signless(32)
      ref_ty = ir.MemRefType.get([4, 8], ir.F32Type.get())
      source, destination, *indices = undefs(ref_ty, ref_ty, i32, i32)
      mgpu.dialect.async_store(
          source,
          destination,
          indices,
          slice_lengths=[4, 8],
          is_global_broadcast=ir.BoolAttr.get(True),
      )
    self.assertTrue(self.module.operation.verify())

  def test_async_store_op_with_global_broadcast_and_gmem_peer_id_set_fails(self):
    with ir.InsertionPoint(self.module.body):
      i32 = ir.IntegerType.get_signless(32)
      ref_ty = ir.MemRefType.get([4, 8], ir.F32Type.get())
      source, destination, peer_id, *indices = undefs(
          ref_ty, ref_ty, i32, i32, i32
      )
      mgpu.dialect.async_store(
          source,
          destination,
          indices,
          slice_lengths=[4, 8],
          is_global_broadcast=ir.BoolAttr.get(True),
          gmem_peer_id=peer_id
      )
    with self.assertRaisesRegex(
        ir.MLIRError,
        "Both `gmem_peer_id` or `is_global_broadcast` cannot be specified",
    ):
      self.module.operation.verify()

  def test_mma_types_match(self):
    with ir.InsertionPoint(self.module.body):
      acc, a, b = undefs(
          ir.VectorType.get([64, 8], ir.F32Type.get()),
          ir.VectorType.get([64, 16], ir.F16Type.get()),
          ir.VectorType.get([16, 8], ir.BF16Type.get()),
      )
      mgpu.dialect.mma(acc, a, b)

    with self.assertRaisesRegex(
        ir.MLIRError,
        "The `a` and `b` inputs must have the same element type.",
    ):
      self.module.operation.verify()

  def test_mma_acc_m_not_equal_to_a_m_dim(self):
    with ir.InsertionPoint(self.module.body):
      acc, a, b = undefs(
          ir.VectorType.get([32, 8], ir.F32Type.get()),
          ir.VectorType.get([64, 16], ir.F16Type.get()),
          ir.VectorType.get([16, 8], ir.F16Type.get()),
      )
      mgpu.dialect.mma(acc, a, b)

    with self.assertRaisesRegex(
        ir.MLIRError,
        "The accumulator's first dimension 32 must be equal to the first dimension of `a`: 64.",
    ):
      self.module.operation.verify()

  def test_mma_acc_n_not_equal_to_b_n_dim(self):
    with ir.InsertionPoint(self.module.body):
      acc, a, b = undefs(
          ir.VectorType.get([64, 16], ir.F32Type.get()),
          ir.VectorType.get([64, 16], ir.F16Type.get()),
          ir.VectorType.get([16, 8], ir.F16Type.get()),
      )
      mgpu.dialect.mma(acc, a, b)

    with self.assertRaisesRegex(
        ir.MLIRError,
        "The accumulator's second dimension 16 must be equal to the second"
        " dimension of `b`: 8.",
    ):
      self.module.operation.verify()

  def test_mma_a_k_dim_not_equal_to_b_k_dim(self):
    with ir.InsertionPoint(self.module.body):
      acc, a, b = undefs(
          ir.VectorType.get([64, 8], ir.F32Type.get()),
          ir.VectorType.get([64, 16], ir.F16Type.get()),
          ir.VectorType.get([32, 8], ir.F16Type.get()),
      )
      mgpu.dialect.mma(acc, a, b)

    with self.assertRaisesRegex(
        ir.MLIRError,
        "`a`'s second dimension 16 must be equal to `b`'s first dimension: 32.",
    ):
      self.module.operation.verify()

  def test_mma_int_operands_acc_not_i32(self):
    with ir.InsertionPoint(self.module.body):
      i8 = ir.IntegerType.get_signless(8)
      acc, a, b = undefs(
          ir.VectorType.get([64, 8], ir.F32Type.get()),
          ir.VectorType.get([64, 32], i8),
          ir.VectorType.get([32, 8], i8),
      )
      mgpu.dialect.mma(acc, a, b)

    with self.assertRaisesRegex(
        ir.MLIRError,
        r"Only i32 accumulator supported for integer operands\.",
    ):
      self.module.operation.verify()

  def test_mma_float_operands_acc_not_f32(self):
    with ir.InsertionPoint(self.module.body):
      i32 = ir.IntegerType.get_signless(32)
      acc, a, b = undefs(
          ir.VectorType.get([64, 8], i32),
          ir.VectorType.get([64, 16], ir.F16Type.get()),
          ir.VectorType.get([16, 8], ir.F16Type.get()),
      )
      mgpu.dialect.mma(acc, a, b)

    with self.assertRaisesRegex(
        ir.MLIRError,
        "Only float accumulator supported for floating operands.",
    ):
      self.module.operation.verify()

  def test_wgmma_types_match(self):
    with ir.InsertionPoint(self.module.body):
      acc, a, b = undefs(
          ir.VectorType.get([128, 160], ir.F32Type.get()),
          ir.MemRefType.get([128, 128], ir.F16Type.get()),
          ir.MemRefType.get([128, 160], ir.BF16Type.get()),
      )
      mgpu.dialect.wgmma(acc, a, b)

    with self.assertRaisesRegex(
        ir.MLIRError,
        "The `a` and `b` inputs must have the same element type.",
    ):
      self.module.operation.verify()

  def test_wgmma_mixed_fp8_operands_are_allowed(self):
    e4m3 = ir.Float8E4M3FNType.get()
    e5m2 = ir.Float8E5M2Type.get()
    with ir.InsertionPoint(self.module.body):
      for a_type, b_type in ((e4m3, e5m2), (e5m2, e4m3)):
        acc, a, b = undefs(
            ir.VectorType.get([128, 160], ir.F32Type.get()),
            ir.MemRefType.get([128, 128], a_type),
            ir.MemRefType.get([128, 160], b_type),
        )
        mgpu.dialect.wgmma(acc, a, b)

    self.module.operation.verify()

  def test_tcgen05_mma_mixed_fp8_operands_are_allowed(self):
    smem, tmem = mgpu_utils.smem(), mgpu_utils.tmem()
    e4m3 = ir.Float8E4M3FNType.get()
    e5m2 = ir.Float8E5M2Type.get()
    with ir.InsertionPoint(self.module.body):
      for a_type, b_type in ((e4m3, e5m2), (e5m2, e4m3)):
        acc, a, b, accumulate = undefs(
            ir.MemRefType.get([128, 160], ir.F32Type.get(), memory_space=tmem),
            ir.MemRefType.get([128, 128], a_type, memory_space=smem),
            ir.MemRefType.get([128, 160], b_type, memory_space=smem),
            ir.IntegerType.get_signless(1),
        )
        mgpu.dialect.tcgen05_mma(acc, a, b, accumulate)

    self.module.operation.verify()

  def test_wgmma_acc_m_dim_not_multiple_of_64(self):
    with ir.InsertionPoint(self.module.body):
      acc, a, b = undefs(
          ir.VectorType.get([127, 160], ir.F32Type.get()),
          ir.MemRefType.get([127, 128], ir.BF16Type.get()),
          ir.MemRefType.get([128, 160], ir.BF16Type.get()),
      )
      mgpu.dialect.wgmma(acc, a, b)

    with self.assertRaisesRegex(
        ir.MLIRError,
        r"accumulator.*must be a multiple of 64",
    ):
      self.module.operation.verify()

  def test_wgmma_acc_m_not_equal_to_a_m_dim(self):
    with ir.InsertionPoint(self.module.body):
      acc, a, b = undefs(
          ir.VectorType.get([256, 160], ir.F32Type.get()),
          ir.MemRefType.get([512, 128], ir.BF16Type.get()),
          ir.MemRefType.get([128, 160], ir.BF16Type.get()),
      )
      mgpu.dialect.wgmma(acc, a, b)

    with self.assertRaisesRegex(
        ir.MLIRError,
        r"accumulator's first dimension 256 must be equal to.*`a`",
    ):
      self.module.operation.verify()

  def test_wgmma_a_k_dim_not_equal_to_b_k_dim(self):
    with ir.InsertionPoint(self.module.body):
      acc, a, b = undefs(
          ir.VectorType.get([128, 160], ir.F32Type.get()),
          ir.MemRefType.get([128, 128], ir.BF16Type.get()),
          ir.MemRefType.get([160, 160], ir.BF16Type.get()),
      )
      mgpu.dialect.wgmma(acc, a, b)

    with self.assertRaisesRegex(
        ir.MLIRError,
        "`a`'s contracting dimension 128 must be equal to the first dimension"
        " of `b`",
    ):
      self.module.operation.verify()

  def test_wgmma_b_n_dim_not_equal_to_acc_n_dim(self):
    with ir.InsertionPoint(self.module.body):
      acc, a, b = undefs(
          ir.VectorType.get([128, 160], ir.F32Type.get()),
          ir.MemRefType.get([128, 128], ir.BF16Type.get()),
          ir.MemRefType.get([128, 192], ir.BF16Type.get()),
      )
      mgpu.dialect.wgmma(acc, a, b)

    with self.assertRaisesRegex(
        ir.MLIRError,
        r"`b`'s non-contracting dimension 192 must be equal to the",
    ):
      self.module.operation.verify()

  def test_tcgen05_mma_types_match(self):
    with ir.InsertionPoint(self.module.body):
      acc, a, b, accumulate = undefs(
          ir.MemRefType.get([128, 160], ir.F16Type.get()),
          ir.MemRefType.get([128, 128], ir.F16Type.get()),
          ir.MemRefType.get([128, 160], ir.BF16Type.get()),
          ir.IntegerType.get_signless(1),
      )
      mgpu.dialect.tcgen05_mma(acc, a, b, accumulate)

    with self.assertRaisesRegex(
        ir.MLIRError,
        "The `a` and `b` inputs must have the same element type.",
    ):
      self.module.operation.verify()

  def test_tcgen05_mma_acc_m_dim_not_multiple_of_128(self):
    with ir.InsertionPoint(self.module.body):
      acc, a, b, accumulate = undefs(
          ir.MemRefType.get([127, 160], ir.F16Type.get()),
          ir.MemRefType.get([127, 128], ir.F16Type.get()),
          ir.MemRefType.get([128, 160], ir.F16Type.get()),
          ir.IntegerType.get_signless(1),
      )
      mgpu.dialect.tcgen05_mma(acc, a, b, accumulate)

    with self.assertRaisesRegex(
        ir.MLIRError,
        r"accumulator.*must be a multiple of 32",
    ):
      self.module.operation.verify()

  def test_tcgen05_mma_acc_m_not_equal_to_a_m_dim(self):
    with ir.InsertionPoint(self.module.body):
      acc, a, b, accumulate = undefs(
          ir.MemRefType.get([256, 160], ir.F16Type.get()),
          ir.MemRefType.get([512, 128], ir.F16Type.get()),
          ir.MemRefType.get([128, 160], ir.F16Type.get()),
          ir.IntegerType.get_signless(1),
      )
      mgpu.dialect.tcgen05_mma(acc, a, b, accumulate)

    with self.assertRaisesRegex(
        ir.MLIRError,
        r"accumulator's first dimension 256 must be equal to.*`a`",
    ):
      self.module.operation.verify()

  def test_tcgen05_mma_a_k_dim_not_equal_to_b_k_dim(self):
    with ir.InsertionPoint(self.module.body):
      acc, a, b, accumulate = undefs(
          ir.MemRefType.get([128, 160], ir.F16Type.get()),
          ir.MemRefType.get([128, 128], ir.F16Type.get()),
          ir.MemRefType.get([160, 160], ir.F16Type.get()),
          ir.IntegerType.get_signless(1),
      )
      mgpu.dialect.tcgen05_mma(acc, a, b, accumulate)

    with self.assertRaisesRegex(
        ir.MLIRError,
        "`a`'s contracting dimension 128 must be equal to the first dimension"
        " of `b`",
    ):
      self.module.operation.verify()

  def test_tcgen05_mma_b_n_dim_not_equal_to_acc_n_dim(self):
    with ir.InsertionPoint(self.module.body):
      acc, a, b, accumulate = undefs(
          ir.MemRefType.get([128, 160], ir.F16Type.get()),
          ir.MemRefType.get([128, 128], ir.F16Type.get()),
          ir.MemRefType.get([128, 192], ir.F16Type.get()),
          ir.IntegerType.get_signless(1),
      )
      mgpu.dialect.tcgen05_mma(acc, a, b, accumulate)

    with self.assertRaisesRegex(
        ir.MLIRError,
        r"`b`'s non-contracting dimension 192 must be equal to the",
    ):
      self.module.operation.verify()

  def test_tcgen05_mma_b_n_dim_not_equal_to_half_acc_n_dim(self):
    with ir.InsertionPoint(self.module.body):
      acc, a, b, accumulate = undefs(
          ir.MemRefType.get([128, 160], ir.F16Type.get()),
          ir.MemRefType.get([128, 128], ir.F16Type.get()),
          ir.MemRefType.get([128, 160], ir.F16Type.get()),
          ir.IntegerType.get_signless(1),
      )
      mgpu.dialect.tcgen05_mma(acc, a, b, accumulate, collective=True)

    with self.assertRaisesRegex(
        ir.MLIRError,
        r"`b`'s non-contracting dimension 160 must be half",
    ):
      self.module.operation.verify()

  def test_tcgen05_mma_acc_mem_space_is_tmem(self):
    smem = mgpu_utils.smem()
    with ir.InsertionPoint(self.module.body):
      acc, a, b, accumulate = undefs(
          ir.MemRefType.get([128, 160], ir.F16Type.get(), memory_space=smem),
          ir.MemRefType.get([128, 128], ir.F16Type.get()),
          ir.MemRefType.get([128, 160], ir.F16Type.get()),
          ir.IntegerType.get_signless(1),
      )
      mgpu.dialect.tcgen05_mma(acc, a, b, accumulate)

    with self.assertRaisesRegex(
        ir.MLIRError,
        r"The accumulator must be in TMEM",
    ):
      self.module.operation.verify()

  def test_tcgen05_mma_a_mem_space_is_smem_or_tmem(self):
    tmem = mgpu_utils.tmem()
    with ir.InsertionPoint(self.module.body):
      acc, a, b, accumulate = undefs(
          ir.MemRefType.get([128, 160], ir.F16Type.get(), memory_space=tmem),
          ir.MemRefType.get([128, 128], ir.F16Type.get()),
          ir.MemRefType.get([128, 160], ir.F16Type.get()),
          ir.IntegerType.get_signless(1),
      )
      mgpu.dialect.tcgen05_mma(acc, a, b, accumulate)

    with self.assertRaisesRegex(
        ir.MLIRError,
        r"The `a` input must be in TMEM or SMEM",
    ):
      self.module.operation.verify()

  def test_tcgen05_mma_b_mem_space_is_smem(self):
    smem, tmem = mgpu_utils.smem(), mgpu_utils.tmem()
    with ir.InsertionPoint(self.module.body):
      acc, a, b, accumulate = undefs(
          ir.MemRefType.get([128, 160], ir.F16Type.get(), memory_space=tmem),
          ir.MemRefType.get([128, 128], ir.F16Type.get(), memory_space=smem),
          ir.MemRefType.get([128, 160], ir.F16Type.get(), memory_space=tmem),
          ir.IntegerType.get_signless(1),
      )
      mgpu.dialect.tcgen05_mma(acc, a, b, accumulate)

    with self.assertRaisesRegex(
        ir.MLIRError,
        r"The `b` input must be in SMEM",
    ):
      self.module.operation.verify()

  def test_tcgen05_mma_scale_arg_missing(self):
    smem, tmem = mgpu_utils.smem(), mgpu_utils.tmem()
    f8e0m0 = ir.Float8E8M0FNUType.get()
    with ir.InsertionPoint(self.module.body):
      acc, a, b, accumulate, a_scale = undefs(
          ir.MemRefType.get([128, 160], ir.F16Type.get(), memory_space=tmem),
          ir.MemRefType.get([128, 128], ir.F16Type.get(), memory_space=smem),
          ir.MemRefType.get([128, 160], ir.F16Type.get(), memory_space=smem),
          ir.IntegerType.get_signless(1),
          ir.MemRefType.get([128, 4], f8e0m0, memory_space=tmem),
      )
      mgpu.dialect.tcgen05_mma(acc, a, b, accumulate, a_scale=a_scale)

    with self.assertRaisesRegex(
        ir.MLIRError,
        r"Either none or both scales should be provided.",
    ):
      self.module.operation.verify()

  def test_tcgen05_mma_a_scale_mem_space_is_tmem(self):
    smem, tmem = mgpu_utils.smem(), mgpu_utils.tmem()
    f8e0m0 = ir.Float8E8M0FNUType.get()
    with ir.InsertionPoint(self.module.body):
      acc, a, b, accumulate, a_scale, b_scale = undefs(
          ir.MemRefType.get([128, 160], ir.F16Type.get(), memory_space=tmem),
          ir.MemRefType.get([128, 128], ir.F16Type.get(), memory_space=smem),
          ir.MemRefType.get([128, 160], ir.F16Type.get(), memory_space=smem),
          ir.IntegerType.get_signless(1),
          ir.MemRefType.get([128, 4], f8e0m0, memory_space=smem),
          ir.MemRefType.get([160, 4], f8e0m0, memory_space=tmem),
      )
      mgpu.dialect.tcgen05_mma(
          acc, a, b, accumulate, a_scale=a_scale, b_scale=b_scale
      )

    with self.assertRaisesRegex(
ir.MLIRError,
        r"The `a_scale` input must be in TMEM",
    ):
      self.module.operation.verify()

  def test_tcgen05_mma_b_scale_mem_space_is_tmem(self):
    smem, tmem = mgpu_utils.smem(), mgpu_utils.tmem()
    f8e0m0 = ir.Float8E8M0FNUType.get()
    with ir.InsertionPoint(self.module.body):
      acc, a, b, accumulate, a_scale, b_scale = undefs(
          ir.MemRefType.get([128, 160], ir.F16Type.get(), memory_space=tmem),
          ir.MemRefType.get([128, 128], ir.F16Type.get(), memory_space=smem),
          ir.MemRefType.get([128, 160], ir.F16Type.get(), memory_space=smem),
          ir.IntegerType.get_signless(1),
          ir.MemRefType.get([128, 4], f8e0m0, memory_space=tmem),
          ir.MemRefType.get([160, 4], f8e0m0, memory_space=smem),
      )
      mgpu.dialect.tcgen05_mma(
          acc, a, b, accumulate, a_scale=a_scale, b_scale=b_scale
      )

    with self.assertRaisesRegex(
        ir.MLIRError,
        r"The `b_scale` input must be in TMEM",
    ):
      self.module.operation.verify()

  @parameterized.parameters(
      ir.Float8E8M0FNUType, ir.Float8E4M3FNType, ir.Float8E5M3FNUType
  )
  def test_tcgen05_mma_scales_element_type_ok(self, scale_dtype):
    smem, tmem = mgpu_utils.smem(), mgpu_utils.tmem()
    f8 = scale_dtype.get()
    with ir.InsertionPoint(self.module.body):
      acc, a, b, accumulate, a_scale, b_scale = undefs(
          ir.MemRefType.get([128, 160], ir.F16Type.get(), memory_space=tmem),
          ir.MemRefType.get([128, 128], ir.F16Type.get(), memory_space=smem),
          ir.MemRefType.get([128, 160], ir.F16Type.get(), memory_space=smem),
          ir.IntegerType.get_signless(1),
          ir.MemRefType.get([128, 4], f8, memory_space=tmem),
          ir.MemRefType.get([160, 4], f8, memory_space=tmem),
      )
      mgpu.dialect.tcgen05_mma(
          acc, a, b, accumulate, a_scale=a_scale, b_scale=b_scale
      )
    self.assertTrue(self.module.operation.verify())

  def test_tcgen05_mma_a_sparse_metadata_mem_space_is_tmem(self):
    smem, tmem = mgpu_utils.smem(), mgpu_utils.tmem()
    i2 = ir.IntegerType.get_signless(2)
    with ir.InsertionPoint(self.module.body):
      acc, a, b, accumulate, a_sparse_metadata = undefs(
          ir.MemRefType.get([128, 160], ir.F16Type.get(), memory_space=tmem),
          ir.MemRefType.get([128, 64], ir.F16Type.get(), memory_space=smem),
          ir.MemRefType.get([128, 160], ir.F16Type.get(), memory_space=smem),
          ir.IntegerType.get_signless(1),
          ir.MemRefType.get([128, 64], i2, memory_space=smem),
      )
      mgpu.dialect.tcgen05_mma(
          acc, a, b, accumulate, a_sparse_metadata=a_sparse_metadata
      )

    with self.assertRaisesRegex(
        ir.MLIRError,
        r"The `a_sparse_metadata` input must be in TMEM",
    ):
      self.module.operation.verify()

  def test_tcgen05_mma_sparse_a_k_dim_is_half_b_k_dim(self):
    smem, tmem = mgpu_utils.smem(), mgpu_utils.tmem()
    i2 = ir.IntegerType.get_signless(2)
    with ir.InsertionPoint(self.module.body):
      acc, a, b, accumulate, a_sparse_metadata = undefs(
          ir.MemRefType.get([128, 160], ir.F16Type.get(), memory_space=tmem),
          ir.MemRefType.get([128, 128], ir.F16Type.get(), memory_space=smem),
          ir.MemRefType.get([128, 160], ir.F16Type.get(), memory_space=smem),
          ir.IntegerType.get_signless(1),
          ir.MemRefType.get([128, 64], i2, memory_space=tmem),
      )
      mgpu.dialect.tcgen05_mma(
          acc, a, b, accumulate, a_sparse_metadata=a_sparse_metadata
      )

    with self.assertRaisesRegex(
        ir.MLIRError,
        r"For sparse MMA, `a`'s contracting dimension 128 must be half the"
        r" first dimension of `b`: 128",
    ):
      self.module.operation.verify()

  def test_tcgen05_mma_a_sparse_metadata_shape_must_match_a(self):
    smem, tmem = mgpu_utils.smem(), mgpu_utils.tmem()
    i2 = ir.IntegerType.get_signless(2)
    with ir.InsertionPoint(self.module.body):
      acc, a, b, accumulate, a_sparse_metadata = undefs(
          ir.MemRefType.get([128, 160], ir.F16Type.get(), memory_space=tmem),
          ir.MemRefType.get([128, 64], ir.F16Type.get(), memory_space=smem),
          ir.MemRefType.get([128, 160], ir.F16Type.get(), memory_space=smem),
          ir.IntegerType.get_signless(1),
          ir.MemRefType.get([128, 32], i2, memory_space=tmem),
      )
      mgpu.dialect.tcgen05_mma(
          acc, a, b, accumulate, a_sparse_metadata=a_sparse_metadata
      )

    with self.assertRaisesRegex(
        ir.MLIRError,
        r"The `a_sparse_metadata` shape \[128, 32\] must match the shape"
        r" of `a` \[128, 64\]",
    ):
      self.module.operation.verify()

  def test_multimem_load_reduce_unsupported_int_bitwidth(self):
    with ir.InsertionPoint(self.module.body):
      source = undefs(ir.MemRefType.get([4], ir.IntegerType.get_signless(16)))
      mgpu.dialect.MultimemLoadReduceOp(
          source=source,
          reduction_type=mgpu.dialect.MultimemLoadReductionType.Add,
      )
    with self.assertRaisesRegex(ir.MLIRError, "Only supported 32 and 64 bit integer operations"):
      self.module.operation.verify()

  def test_multimem_load_reduce_missing_signedness(self):
    with ir.InsertionPoint(self.module.body):
      source = undefs(ir.MemRefType.get([4], ir.IntegerType.get_signless(32)))
      mgpu.dialect.MultimemLoadReduceOp(
          source=source,
          reduction_type=mgpu.dialect.MultimemLoadReductionType.Max,
      )
    with self.assertRaisesRegex(ir.MLIRError, "Integer Min, or Max reductions must specify signedness"):
      self.module.operation.verify()

  def test_multimem_load_reduce_unsupported_float_reduction(self):
    with ir.InsertionPoint(self.module.body):
      source = undefs(ir.MemRefType.get([4], ir.F16Type.get()))
      mgpu.dialect.MultimemLoadReduceOp(
          source=source,
          reduction_type=mgpu.dialect.MultimemLoadReductionType.And,
      )
    with self.assertRaisesRegex(ir.MLIRError, "Only Add, Max and Min reductions are supported"):
      self.module.operation.verify()

  def test_multimem_load_reduce_unsupported_f32_reduction(self):
    with ir.InsertionPoint(self.module.body):
      source = undefs(ir.MemRefType.get([4], ir.F32Type.get()))
      mgpu.dialect.MultimemLoadReduceOp(
          source=source,
          reduction_type=mgpu.dialect.MultimemLoadReductionType.Min,
      )
    with self.assertRaisesRegex(ir.MLIRError, "Only Add is supported for F32 source type"):
      self.module.operation.verify()

  def test_multimem_load_reduce_unsupported_float_type(self):
    with ir.InsertionPoint(self.module.body):
      source = undefs(ir.MemRefType.get([4], ir.F64Type.get()))
      mgpu.dialect.MultimemLoadReduceOp(
          source=source,
          reduction_type=mgpu.dialect.MultimemLoadReductionType.Add,
      )
    with self.assertRaisesRegex(ir.MLIRError, "Unsupported source type"):
      self.module.operation.verify()

  def test_multimem_load_reduce_source_not_in_gmem(self):
    smem = mgpu_utils.smem()
    with ir.InsertionPoint(self.module.body):
      source = undefs(ir.MemRefType.get([4], ir.F16Type.get(), memory_space=smem))
      mgpu.dialect.MultimemLoadReduceOp(
          source=source,
          reduction_type=mgpu.dialect.MultimemLoadReductionType.Add,
      )
    with self.assertRaisesRegex(ir.MLIRError, "Expected the ref to be in GMEM"):
      self.module.operation.verify()

  def test_multimem_load_reduce_valid_int(self):
    with ir.InsertionPoint(self.module.body):
      source = undefs(ir.MemRefType.get([4], ir.IntegerType.get_signless(32)))
      mgpu.dialect.MultimemLoadReduceOp(
          source=source,
          reduction_type=mgpu.dialect.MultimemLoadReductionType.Add,
      )
    self.assertTrue(self.module.operation.verify())

  def test_multimem_load_reduce_valid_float(self):
    with ir.InsertionPoint(self.module.body):
      source = undefs(ir.MemRefType.get([4], ir.F16Type.get()))
      mgpu.dialect.MultimemLoadReduceOp(
          source=source,
          reduction_type=mgpu.dialect.MultimemLoadReductionType.Add,
      )
    self.assertTrue(self.module.operation.verify())

  def test_warp_map_op_invalid_operand(self):
    with ir.InsertionPoint(self.module.body):
      ref_ty = ir.MemRefType.get([128, 160], ir.F16Type.get())
      vec_ty = ir.VectorType.get([128, 160], ir.F16Type.get())
      ref, vec = undefs(ref_ty, vec_ty)
      mgpu.dialect.warp_map(operands=[ref, vec])
    with self.assertRaisesRegex(
        ir.MLIRError, "Can only map over scalars and refs"
    ):
      self.module.operation.verify()

  def test_warp_map_op_ok(self):
    with ir.InsertionPoint(self.module.body):
      ref_ty = ir.MemRefType.get([128, 160], ir.F16Type.get())
      scalar, ref = undefs(ir.F32Type.get(), ref_ty)
      mgpu.dialect.warp_map(operands=[scalar, ref])
    self.assertTrue(self.module.operation.verify())

  def test_smem_alloc_attr_bindings(self):
    default_attr = mgpu.dialect.SmemAllocAttr.get()
    self.assertIsInstance(default_attr, ir.Attribute)
    self.assertIsInstance(default_attr, mgpu.dialect.SmemAllocAttr)
    self.assertIsNone(default_attr.alignment)
    self.assertEqual(ir.Attribute.parse("#mosaic_gpu.smem_alloc"), default_attr)

    aligned_attr = mgpu.dialect.SmemAllocAttr.get(alignment=128)
    self.assertIsInstance(aligned_attr, mgpu.dialect.SmemAllocAttr)
    self.assertEqual(aligned_attr.alignment, 128)
    self.assertEqual(
        ir.Attribute.parse("#mosaic_gpu.smem_alloc<alignment = 128>"),
        aligned_attr,
    )

    for invalid_alignment in (-4, 0, 3, 12):
      with self.assertRaisesRegex(
          ir.MLIRError,
          "value is positive and whose value is a power of two > 0",
      ):
        mgpu.dialect.SmemAllocAttr.get(alignment=invalid_alignment)
      with self.assertRaisesRegex(
          ir.MLIRError,
          "value is positive and whose value is a power of two > 0",
      ):
        ir.Attribute.parse(
            f"#mosaic_gpu.smem_alloc<alignment = {invalid_alignment}>"
        )

  def test_run_scoped_op_ok(self):
    with ir.InsertionPoint(self.module.body):
      f32 = ir.F32Type.get()
      smem_ty = ir.MemRefType.get(
          [128, 64], f32, memory_space=mgpu_utils.smem()
      )
      barrier_ty = ir.MemRefType.get(
          [1], mgpu.dialect.BarrierType.get(), memory_space=mgpu_utils.smem()
      )
      vec_ty = ir.VectorType.get([128, 64], f32)
      outer_val = undefs(f32)

      # Empty allocations and no results.
      empty_scope = mgpu.dialect.run_scoped(buffer_types=[], buffer_attrs=[])
      with ir.InsertionPoint(empty_scope.body):
        mgpu.dialect.return_([])

      # Scoped SMEM and barrier allocations with buffer_attrs, capturing an
      # outer value and returning results.
      scope = mgpu.dialect.run_scoped(
          buffer_types=[smem_ty, barrier_ty],
          buffer_attrs=[
              mgpu.dialect.SmemAllocAttr.get(),
              mgpu.dialect.SmemAllocAttr.get(alignment=16),
          ],
          results=[vec_ty, f32],
      )
      with ir.InsertionPoint(scope.body):
        smem_ref, _ = scope.body.arguments
        loaded = mgpu.dialect.vector_load(smem_ref)
        mgpu.dialect.return_([loaded, outer_val])

    self.assertTrue(self.module.operation.verify())

  def test_run_scoped_op_non_memref_block_arg(self):
    with ir.InsertionPoint(self.module.body):
      vec_ty = ir.VectorType.get([128], ir.F32Type.get())
      scope = mgpu.dialect.run_scoped(
          buffer_types=[vec_ty],
          buffer_attrs=[mgpu.dialect.SmemAllocAttr.get()],
      )
      with ir.InsertionPoint(scope.body):
        mgpu.dialect.return_([])
    with self.assertRaisesRegex(
        ir.MLIRError, "Expected block argument 0 to be a memref"
    ):
      self.module.operation.verify()

  def test_run_scoped_op_dynamic_shape_block_arg(self):
    with ir.InsertionPoint(self.module.body):
      dyn_smem_ty = ir.MemRefType.get(
          [mgpu_utils.DYNAMIC, 64],
          ir.F32Type.get(),
          memory_space=mgpu_utils.smem(),
      )
      scope = mgpu.dialect.run_scoped(
          buffer_types=[dyn_smem_ty],
          buffer_attrs=[mgpu.dialect.SmemAllocAttr.get()],
      )
      with ir.InsertionPoint(scope.body):
        mgpu.dialect.return_([])
    with self.assertRaisesRegex(
        ir.MLIRError, "Expected block argument 0 to have a static shape"
    ):
      self.module.operation.verify()

  def test_run_scoped_op_invalid_memory_space_block_arg(self):
    with ir.InsertionPoint(self.module.body):
      gmem_ty = ir.MemRefType.get([128, 64], ir.F32Type.get())
      scope = mgpu.dialect.run_scoped(
          buffer_types=[gmem_ty],
          buffer_attrs=[mgpu.dialect.SmemAllocAttr.get()],
      )
      with ir.InsertionPoint(scope.body):
        mgpu.dialect.return_([])
    with self.assertRaisesRegex(
        ir.MLIRError,
        "Expected block argument 0 to be in SMEM memory space",
    ):
      self.module.operation.verify()

  def test_run_scoped_op_buffer_attrs_count_mismatch(self):
    with ir.InsertionPoint(self.module.body):
      smem_ty = ir.MemRefType.get(
          [128, 64], ir.F32Type.get(), memory_space=mgpu_utils.smem()
      )
      scope = mgpu.dialect.run_scoped(
          buffer_types=[smem_ty, smem_ty],
          buffer_attrs=[mgpu.dialect.SmemAllocAttr.get()],
      )
      with ir.InsertionPoint(scope.body):
        mgpu.dialect.return_([])
    with self.assertRaisesRegex(
        ir.MLIRError,
        r"Expected the number of buffer attributes \(1\) to match the number"
        r" of block arguments \(2\)",
    ):
      self.module.operation.verify()

  def test_run_scoped_op_invalid_buffer_attr(self):
    with ir.InsertionPoint(self.module.body):
      smem_ty = ir.MemRefType.get(
          [128, 64], ir.F32Type.get(), memory_space=mgpu_utils.smem()
      )
      scope = mgpu.dialect.run_scoped(
          buffer_types=[smem_ty],
          buffer_attrs=[mgpu.dialect.CopyReplicatedAttr.get()],
      )
      with ir.InsertionPoint(scope.body):
        mgpu.dialect.return_([])
    with self.assertRaisesRegex(
        ir.MLIRError,
        "Expected buffer attribute 0 for SMEM allocation to be a"
        " #mosaic_gpu.smem_alloc attribute",
    ):
      self.module.operation.verify()

  def test_run_scoped_op_return_operand_mismatch(self):
    with ir.InsertionPoint(self.module.body):
      f32 = ir.F32Type.get()
      i32 = ir.IntegerType.get_signless(32)
      val = undefs(i32)
      scope = mgpu.dialect.run_scoped(
          buffer_types=[], buffer_attrs=[], results=[f32]
      )
      with ir.InsertionPoint(scope.body):
        mgpu.dialect.return_([val])
    with self.assertRaisesRegex(
        ir.MLIRError,
        r"type of return operand 0 \('i32'\) doesn't match the result type"
        r" \('f32'\) in run_scoped",
    ):
      self.module.operation.verify()

  def test_run_scoped_op_returning_memref_rejected(self):
    with ir.InsertionPoint(self.module.body):
      smem_ty = ir.MemRefType.get(
          [128, 64], ir.F32Type.get(), memory_space=mgpu_utils.smem()
      )
      scope = mgpu.dialect.run_scoped(
          buffer_types=[smem_ty],
          buffer_attrs=[mgpu.dialect.SmemAllocAttr.get()],
          results=[smem_ty],
      )
      with ir.InsertionPoint(scope.body):
        mgpu.dialect.return_([scope.body.arguments[0]])
    with self.assertRaisesRegex(
        ir.MLIRError, "run_scoped cannot return memref"
    ):
      self.module.operation.verify()

  def test_layout_to_and_from_attr(self):
    with ir.InsertionPoint(self.module.body):
      for layout in (
          mgpu.WGMMA_LAYOUT,
          mgpu.WGMMA_ROW_LAYOUT,
          mgpu.WGMMA_COL_LAYOUT,
          mgpu.WGMMA_TRANSPOSED_LAYOUT,
          mgpu.WGSplatFragLayout(shape=(64, 64)),
          mgpu.WGStridedFragLayout(shape=(64, 64), vec_size=1),
      ):
        attr = layouts.to_layout_attr(layout)
        new_layout = layouts.from_layout_attr(attr)
        self.assertEqual(layout, new_layout)

  def test_broadcast_in_dim_ok(self):
    with ir.InsertionPoint(self.module.body):
      operand = undefs(ir.VectorType.get([64], ir.F32Type.get()))
      mgpu.dialect.broadcast_in_dim(
          ir.VectorType.get([64, 64], ir.F32Type.get()),
          operand,
          broadcast_dimensions=[0],
      )

    self.assertTrue(self.module.operation.verify())

  def test_broadcast_in_dim_size_1_dim_ok(self):
    with ir.InsertionPoint(self.module.body):
      operand = undefs(ir.VectorType.get([1, 64], ir.F32Type.get()))
      mgpu.dialect.broadcast_in_dim(
          ir.VectorType.get([64, 64], ir.F32Type.get()),
          operand,
          broadcast_dimensions=[0, 1],
      )

    self.assertTrue(self.module.operation.verify())

  def test_broadcast_in_dim_no_0d(self):
    with ir.InsertionPoint(self.module.body):
      operand = undefs(ir.VectorType.get([], ir.F32Type.get()))
      mgpu.dialect.broadcast_in_dim(
          ir.VectorType.get([64], ir.F32Type.get()),
          operand,
          broadcast_dimensions=[],
      )

    with self.assertRaisesRegex(
        ir.MLIRError,
        r"The input vector must have rank > 0",
    ):
      self.module.operation.verify()

  def test_broadcast_in_dim_no_input_larger_than_output(self):
    with ir.InsertionPoint(self.module.body):
      operand = undefs(ir.VectorType.get([64, 64], ir.F32Type.get()))
      mgpu.dialect.broadcast_in_dim(
          ir.VectorType.get([64], ir.F32Type.get()),
          operand,
          broadcast_dimensions=[],
      )

    with self.assertRaisesRegex(
        ir.MLIRError,
        r"rank of the input vector must be smaller",
    ):
      self.module.operation.verify()

  def test_broadcast_in_dim_too_many_dims(self):
    with ir.InsertionPoint(self.module.body):
      operand = undefs(ir.VectorType.get([64], ir.F32Type.get()))
      mgpu.dialect.broadcast_in_dim(
          ir.VectorType.get([64, 64], ir.F32Type.get()),
          operand,
          broadcast_dimensions=[0, 1],
      )

    with self.assertRaisesRegex(
        ir.MLIRError,
        r"size of the `broadcast_dimensions` attribute must be",
    ):
      self.module.operation.verify()

  def test_broadcast_in_dim_dim_oob(self):
    with ir.InsertionPoint(self.module.body):
      operand = undefs(ir.VectorType.get([64], ir.F32Type.get()))
      mgpu.dialect.broadcast_in_dim(
          ir.VectorType.get([64, 64], ir.F32Type.get()),
          operand,
          broadcast_dimensions=[2],
      )

    with self.assertRaisesRegex(
        ir.MLIRError,
        r"must be in the range \[0, result.shape.rank",
    ):
      self.module.operation.verify()

  def test_broadcast_in_dim_dim_transpose(self):
    with ir.InsertionPoint(self.module.body):
      operand = undefs(ir.VectorType.get([64, 64, 64, 64], ir.F32Type.get()))
      mgpu.dialect.broadcast_in_dim(
          ir.VectorType.get([64, 64, 64, 64], ir.F32Type.get()),
          operand,
          broadcast_dimensions=[0, 1, 3, 2],
      )

    with self.assertRaisesRegex(
        ir.MLIRError,
        r"`broadcast_dimensions` attribute must be strictly increasing",
    ):
      self.module.operation.verify()

  def test_broadcast_in_dim_dim_size_mismatch(self):
    with ir.InsertionPoint(self.module.body):
      operand = undefs(ir.VectorType.get([2, 64], ir.F32Type.get()))
      mgpu.dialect.broadcast_in_dim(
          ir.VectorType.get([64, 64], ir.F32Type.get()),
          operand,
          broadcast_dimensions=[0, 1],
      )

    with self.assertRaisesRegex(
        ir.MLIRError,
        r"The size of the input vector's dimension 0",
    ):
      self.module.operation.verify()

  def test_vector_concat_rank_mismatch(self):
    with ir.InsertionPoint(self.module.body):
      x, y = undefs(
          ir.VectorType.get([64, 32], ir.F32Type.get()),
          ir.VectorType.get([64], ir.F32Type.get()),
      )
      with self.assertRaisesRegex(
          ir.MLIRError, "All operands must have the same rank"
      ):
        mgpu.dialect.vector_concat([x, y], 0)

  def test_vector_concat_element_type_mismatch(self):
    with ir.InsertionPoint(self.module.body):
      x, y = undefs(
          ir.VectorType.get([64, 32], ir.F32Type.get()),
          ir.VectorType.get([64, 32], ir.F16Type.get()),
      )
      with self.assertRaisesRegex(
          ir.MLIRError, "All operands must match result element type"
      ):
        mgpu.dialect.vector_concat([x, y], 0)

  def test_vector_concat_dim_oob(self):
    with ir.InsertionPoint(self.module.body):
      x, y = undefs(
          ir.VectorType.get([64, 32], ir.F32Type.get()),
          ir.VectorType.get([64, 32], ir.F32Type.get()),
      )
      with self.assertRaisesRegex(
          ir.MLIRError, "Dimension 2 is out of bounds"
      ):
        mgpu.dialect.vector_concat([x, y], 2)

  def test_vector_concat_shape_mismatch(self):
    with ir.InsertionPoint(self.module.body):
      x, y = undefs(
          ir.VectorType.get([64, 32], ir.F32Type.get()),
          ir.VectorType.get([64, 16], ir.F32Type.get()),
      )
      with self.assertRaisesRegex(
          ir.MLIRError, "Operand shape does not match result shape"
      ):
        mgpu.dialect.vector_concat([x, y], 0)

  def test_mulf_mixed_dtypes(self):
    # TODO(olechwierowicz): Remove once minimum jaxlib version is >= 0.12.2.
    if not hasattr(mgpu.dialect, "mulf"):
      self.skipTest("Test requires jaxlib >= 0.12.2")
    with ir.InsertionPoint(self.module.body):
      x, y = undefs(
          ir.VectorType.get([128], ir.Float4E2M1FNType.get()),
          ir.VectorType.get([128], ir.Float8E4M3FNType.get()),
      )
      out_ty = ir.VectorType.get([128], ir.Float8E5M2Type.get())
      mgpu.dialect.mulf(out_ty, x, y)
    self.assertTrue(self.module.operation.verify())

  def test_mulf_shape_mismatch(self):
    # TODO(olechwierowicz): Remove once minimum jaxlib version is >= 0.12.2.
    if not hasattr(mgpu.dialect, "mulf"):
      self.skipTest("Test requires jaxlib >= 0.12.2")
    with ir.InsertionPoint(self.module.body):
      x, y = undefs(
          ir.VectorType.get([128], ir.Float4E2M1FNType.get()),
          ir.VectorType.get([64], ir.Float8E4M3FNType.get()),
      )
      out_ty = ir.VectorType.get([128], ir.Float8E4M3FNType.get())
      mgpu.dialect.mulf(out_ty, x, y)
    with self.assertRaisesRegex(
        ir.MLIRError, "lhs, rhs, and result must have the same shape"
    ):
      self.module.operation.verify()

  def test_custom_primitive_op_args_must_match_args_of_terminator(self):
    with ir.InsertionPoint(self.module.body):
      shape = (128,)
      elt_ty = ir.F32Type.get()
      ty = ir.VectorType.get(shape, elt_ty)
      strided_layout = mgpu.WGStridedFragLayout.from_shaped_type(ty)
      assert strided_layout is not None
      out_layouts = ir.ArrayAttr.get([layouts.to_layout_attr(strided_layout)])

      op = mgpu.dialect.CustomPrimitiveOp(
          result=[ty],
          operands_=[],
          in_layouts=[],
          in_transforms=[],
          out_layouts=out_layouts,
      )
      block = op.body.blocks.append()
      with ir.InsertionPoint(block):
        v = llvm.mlir_undef(ir.VectorType.get([256], ir.F32Type.get()))
        mgpu.dialect.ReturnOp(operands_=[v])

    with self.assertRaisesRegex(
        ir.MLIRError,
        r"type of return operand 0 \('vector<256xf32>'\) doesn't match the"
        r" result type \('vector<128xf32>'\) in custom_primitive",
    ):
      self.module.operation.verify()

  def test_custom_primitive_op_results_must_be_scalar_or_vector(self):
    with ir.InsertionPoint(self.module.body):
      ref_ty = ir.MemRefType.get((128, 128), ir.F32Type.get())
      op = mgpu.dialect.CustomPrimitiveOp(
          result=[ref_ty],
          operands_=[],
          in_layouts=[],
          in_transforms=[],
          out_layouts=[],
      )
      block = op.body.blocks.append()
      with ir.InsertionPoint(block):
        ref = undefs(ref_ty)
        mgpu.dialect.ReturnOp(operands_=[ref])

    with self.assertRaisesRegex(
        ir.MLIRError,
        r"Custom primitive can only return scalars or vectors.",
    ):
      self.module.operation.verify()

  def test_tmem_alloc_op_must_have_smem_ref_input(self):
    with ir.InsertionPoint(self.module.body):
      smem_ptr = undefs(
          ir.MemRefType.get([], ir.IntegerType.get_signless(32))
      )
      mgpu.dialect.tmem_alloc(
          result=ir.MemRefType.get(
              [128, 32],
              ir.BF16Type.get(),
              memory_space=mgpu_utils.tmem(),
          ),
          smem_ptr=smem_ptr,
          collective=False,
          packing=1,
      )

    with self.assertRaisesRegex(
        ir.MLIRError,
        "The `smem_ptr` memref must have the Workgroup address space",
    ):
      self.module.operation.verify()

  def test_tmem_alloc_op_result_must_have_tmem_memory_space(self):
    with ir.InsertionPoint(self.module.body):
      smem_ptr = undefs(
          ir.MemRefType.get(
              [],
              ir.IntegerType.get_signless(32),
              memory_space=mgpu_utils.smem(),
          )
      )
      mgpu.dialect.tmem_alloc(
          result=ir.MemRefType.get(
              [128, 32],
              ir.BF16Type.get(),
          ),
          smem_ptr=smem_ptr,
          collective=False,
          packing=1,
      )

    with self.assertRaisesRegex(
        ir.MLIRError,
        "The tmem memref must have a mosaic_gpu.tmem memory space",
    ):
      self.module.operation.verify()

  def test_tmem_alloc_op_exact_column_count_must_be_at_most_512(self):
    with ir.InsertionPoint(self.module.body):
      smem_ptr = undefs(
          ir.MemRefType.get(
              [],
              ir.IntegerType.get_signless(32),
              memory_space=mgpu_utils.smem(),
          )
      )
      mgpu.dialect.tmem_alloc(
          result=ir.MemRefType.get(
              [128, 1024],
              ir.BF16Type.get(),
              memory_space=mgpu_utils.tmem(),
          ),
          smem_ptr=smem_ptr,
          collective=False,
          packing=1,
      )

    with self.assertRaisesRegex(
        ir.MLIRError,
        "The number of allocated columns must be less than or equal to 512 but"
        " got: 1024",
    ):
      self.module.operation.verify()

  @parameterized.parameters(
      (7, 576, 576),
      (7, 608, 576),
      (9, 576, 576),
      (3, 576, 512),
  )
  def test_tmem_alloc_op_column_count_limit_on_sm107f(
      self, arch_minor, num_columns, max_columns
  ):
    i32 = ir.IntegerType.get_signless(32)
    self.module.operation.attributes["mosaic_gpu.arch_major"] = (
        ir.IntegerAttr.get(i32, 10)
    )
    self.module.operation.attributes["mosaic_gpu.arch_minor"] = (
        ir.IntegerAttr.get(i32, arch_minor)
    )
    has_enough_columns = num_columns <= max_columns
    with ir.InsertionPoint(self.module.body):
      smem_ptr = undefs(
          ir.MemRefType.get([], i32, memory_space=mgpu_utils.smem())
      )
      mgpu.dialect.tmem_alloc(
          result=ir.MemRefType.get(
              [128, num_columns], i32, memory_space=mgpu_utils.tmem()
          ),
          smem_ptr=smem_ptr,
          collective=False,
          packing=1,
      )

    if has_enough_columns:
      self.assertTrue(self.module.operation.verify())
    else:
      with self.assertRaisesRegex(
          ir.MLIRError,
          "The number of allocated columns must be less than or equal to"
          f" {max_columns} but got: {num_columns}",
      ):
        self.module.operation.verify()

  def test_tmem_alloc_op_bad_packing(self):
    with ir.InsertionPoint(self.module.body):
      smem_ptr = undefs(
          ir.MemRefType.get(
              [],
              ir.IntegerType.get_signless(32),
              memory_space=mgpu_utils.smem(),
          )
      )
      mgpu.dialect.tmem_alloc(
          result=ir.MemRefType.get(
              [128, 128],
              ir.BF16Type.get(),
              memory_space=mgpu_utils.tmem(),
          ),
          smem_ptr=smem_ptr,
          collective=False,
          packing=4,
      )

    with self.assertRaisesRegex(
        ir.MLIRError,
        "Only unpacked, or fully packed allocations are supported.",
    ):
      self.module.operation.verify()

  def test_tmem_alloc_op_exact_false_column_count_15_ok(self):
    with ir.InsertionPoint(self.module.body):
      smem_ptr = undefs(
          ir.MemRefType.get(
              [],
              ir.IntegerType.get_signless(32),
              memory_space=mgpu_utils.smem(),
          )
      )
      mgpu.dialect.tmem_alloc(
          result=ir.MemRefType.get(
              [128, 15],
              ir.BF16Type.get(),
              memory_space=mgpu_utils.tmem(),
          ),
          smem_ptr=smem_ptr,
          collective=False,
          packing=1,
      )

    self.assertTrue(self.module.operation.verify())

  def test_tmem_alloc_op_exact_false_column_count_100_ok(self):
    with ir.InsertionPoint(self.module.body):
      smem_ptr = undefs(
          ir.MemRefType.get(
              [],
              ir.IntegerType.get_signless(32),
              memory_space=mgpu_utils.smem(),
          )
      )
      mgpu.dialect.tmem_alloc(
          result=ir.MemRefType.get(
              [128, 100],
              ir.BF16Type.get(),
              memory_space=mgpu_utils.tmem(),
          ),
          smem_ptr=smem_ptr,
          collective=False,
          packing=1,
      )

    self.assertTrue(self.module.operation.verify())

  def test_tmem_alloc_op_exact_false_column_count_777_packed_not_ok(self):
    with ir.InsertionPoint(self.module.body):
      smem_ptr = undefs(
          ir.MemRefType.get(
              [],
              ir.IntegerType.get_signless(32),
              memory_space=mgpu_utils.smem(),
          )
      )
      mgpu.dialect.tmem_alloc(
          result=ir.MemRefType.get(
              [128, 777],
              ir.BF16Type.get(),
              memory_space=mgpu_utils.tmem(),
          ),
          smem_ptr=smem_ptr,
          collective=False,
          packing=2,
      )

    with self.assertRaisesRegex(
        ir.MLIRError,
        "The number of unpacked columns must be divisible by the packing",
    ):
      self.module.operation.verify()

  def test_tmem_alloc_op_exact_false_column_count_778_packed_ok(self):
    with ir.InsertionPoint(self.module.body):
      smem_ptr = undefs(
          ir.MemRefType.get(
              [],
              ir.IntegerType.get_signless(32),
              memory_space=mgpu_utils.smem(),
          )
      )
      mgpu.dialect.tmem_alloc(
          result=ir.MemRefType.get(
              [128, 778],
              ir.BF16Type.get(),
              memory_space=mgpu_utils.tmem(),
          ),
          smem_ptr=smem_ptr,
          collective=False,
          packing=2,
      )

    self.assertTrue(self.module.operation.verify())

  def test_tmem_alloc_dealloc_packed_large_shape_ok(self):
    with ir.InsertionPoint(self.module.body):
      ref_ty = ir.MemRefType.get(
          [128, 1024],
          ir.BF16Type.get(),
          memory_space=mgpu_utils.tmem(),
      )
      smem_ptr = undefs(
          ir.MemRefType.get(
              [],
              ir.IntegerType.get_signless(32),
              memory_space=mgpu_utils.smem(),
          )
      )
      # This allocation would exceed the 512 columns limit if it were not packed.
      ref = mgpu.dialect.tmem_alloc(
          result=ref_ty,
          smem_ptr=smem_ptr,
          collective=False,
          packing=2,
      )
      mgpu.dialect.tmem_dealloc(ref)
    self.assertTrue(self.module.operation.verify())

  def test_async_store_smem_to_tmem_op_invalid_shape(self):
    with ir.InsertionPoint(self.module.body):
      smem_ty = ir.MemRefType.get(
          (128, 128), ir.BF16Type.get(), memory_space=mgpu_utils.smem()
      )
      tmem_ty = ir.MemRefType.get(
          (64, 128), ir.BF16Type.get(), memory_space=mgpu_utils.tmem()
      )
      (smem, tmem) = undefs(smem_ty, tmem_ty)
      mgpu.dialect.async_store_smem_to_tmem(smem, tmem)
    with self.assertRaisesRegex(
        ir.MLIRError,
        r"`source` \(128, 128\) .* `destination` \(64, 128\) .* same shape"
    ):
      self.module.operation.verify()

  def test_async_store_smem_to_tmem_op_invalid_dtype(self):
    with ir.InsertionPoint(self.module.body):
      smem_ty = ir.MemRefType.get(
          (128, 128), ir.F32Type.get(), memory_space=mgpu_utils.smem()
      )
      tmem_ty = ir.MemRefType.get(
          (128, 128), ir.BF16Type.get(), memory_space=mgpu_utils.tmem()
      )
      (smem, tmem) = undefs(smem_ty, tmem_ty)
      mgpu.dialect.async_store_smem_to_tmem(smem, tmem)
    with self.assertRaisesRegex(
        ir.MLIRError,
        r"`source` \(f32\) .* `destination` \(bf16\) .* same element type",
    ):
      self.module.operation.verify()

  def test_async_store_smem_to_tmem_op_invalid_smem_memory_space(self):
    with ir.InsertionPoint(self.module.body):
      smem_ty = ir.MemRefType.get(
          (128, 128), ir.F32Type.get(), memory_space=mgpu_utils.tmem()
      )
      tmem_ty = ir.MemRefType.get(
          (128, 128), ir.F32Type.get(), memory_space=mgpu_utils.tmem()
      )
      (smem, tmem) = undefs(smem_ty, tmem_ty)
      mgpu.dialect.async_store_smem_to_tmem(smem, tmem)
    with self.assertRaisesRegex(
        ir.MLIRError,
        "The `source` memref must be in SMEM",
    ):
      self.module.operation.verify()

  def test_async_store_smem_to_tmem_op_invalid_tmem_memory_space(self):
    with ir.InsertionPoint(self.module.body):
      smem_ty = ir.MemRefType.get(
          (128, 128), ir.F32Type.get(), memory_space=mgpu_utils.smem()
      )
      tmem_ty = ir.MemRefType.get(
          (128, 128), ir.F32Type.get(), memory_space=mgpu_utils.smem()
      )
      (smem, tmem) = undefs(smem_ty, tmem_ty)
      mgpu.dialect.async_store_smem_to_tmem(smem, tmem)
    with self.assertRaisesRegex(
        ir.MLIRError,
        "The tmem memref must have a mosaic_gpu.tmem memory space",
    ):
      self.module.operation.verify()

  def test_async_store_smem_to_tmem_op_ok(self):
    with ir.InsertionPoint(self.module.body):
      smem_ty = ir.MemRefType.get(
          (128, 128), ir.BF16Type.get(), memory_space=mgpu_utils.smem()
      )
      tmem_ty = ir.MemRefType.get(
          (128, 128), ir.BF16Type.get(), memory_space=mgpu_utils.tmem()
      )
      (smem, tmem) = undefs(smem_ty, tmem_ty)
      mgpu.dialect.async_store_smem_to_tmem(smem, tmem)
    self.assertTrue(self.module.operation.verify())

  def test_async_store_sparse_metadata_smem_to_tmem_op_invalid_smem_shape(self):
    with ir.InsertionPoint(self.module.body):
      i2 = ir.IntegerType.get_signless(2)
      smem_ty = ir.MemRefType.get((2, 1, 128, 64), i2, memory_space=mgpu_utils.smem())
      tmem_ty = ir.MemRefType.get((256, 128), i2, memory_space=mgpu_utils.tmem())
      smem, tmem = undefs(smem_ty, tmem_ty)
      mgpu.dialect.async_store_sparse_metadata_smem_to_tmem(smem, tmem)
    with self.assertRaisesRegex(
        ir.MLIRError,
        r"`source` memref must have shape \(2, 2, 128, 64\), but got \(2, 1, 128, 64\).",
    ):
      self.module.operation.verify()

  @parameterized.parameters(((128, 32),), ((64, 64),))
  def test_async_store_sparse_metadata_smem_to_tmem_op_invalid_tmem_shape(self, tmem_shape):
    with ir.InsertionPoint(self.module.body):
      i2 = ir.IntegerType.get_signless(2)
      smem_ty = ir.MemRefType.get((2, 2, 128, 64), i2, memory_space=mgpu_utils.smem())
      tmem_ty = ir.MemRefType.get(tmem_shape, i2, memory_space=mgpu_utils.tmem())
      smem, tmem = undefs(smem_ty, tmem_ty)
      mgpu.dialect.async_store_sparse_metadata_smem_to_tmem(smem, tmem)
    with self.assertRaisesRegex(
        ir.MLIRError,
        r"TMEM memref must be a multiple of",
    ):
      self.module.operation.verify()

  def test_async_store_sparse_metadata_smem_to_tmem_op_invalid_dtype(self):
    with ir.InsertionPoint(self.module.body):
      bf16 = ir.BF16Type.get()
      smem_ty = ir.MemRefType.get((2, 2, 128, 64), bf16, memory_space=mgpu_utils.smem())
      tmem_ty = ir.MemRefType.get((256, 128), bf16, memory_space=mgpu_utils.tmem())
      smem, tmem = undefs(smem_ty, tmem_ty)
      mgpu.dialect.async_store_sparse_metadata_smem_to_tmem(smem, tmem)
    with self.assertRaisesRegex(
        ir.MLIRError,
        r"operand #0 must be 4D memref of 2-bit signless integer values",
    ):
      self.module.operation.verify()

  def test_async_store_sparse_metadata_smem_to_tmem_op_invalid_smem_memory_space(self):
    with ir.InsertionPoint(self.module.body):
      i2 = ir.IntegerType.get_signless(2)
      smem_ty = ir.MemRefType.get((2, 2, 128, 64), i2, memory_space=mgpu_utils.tmem())
      tmem_ty = ir.MemRefType.get((256, 128), i2, memory_space=mgpu_utils.tmem())
      smem, tmem = undefs(smem_ty, tmem_ty)
      mgpu.dialect.async_store_sparse_metadata_smem_to_tmem(smem, tmem)
    with self.assertRaisesRegex(
        ir.MLIRError,
        "The `source` memref must be in SMEM",
    ):
      self.module.operation.verify()

  def test_async_store_sparse_metadata_smem_to_tmem_op_invalid_tmem_memory_space(self):
    with ir.InsertionPoint(self.module.body):
      i2 = ir.IntegerType.get_signless(2)
      smem_ty = ir.MemRefType.get((2, 2, 128, 64), i2, memory_space=mgpu_utils.smem())
      tmem_ty = ir.MemRefType.get((256, 128), i2, memory_space=mgpu_utils.smem())
      smem, tmem = undefs(smem_ty, tmem_ty)
      mgpu.dialect.async_store_sparse_metadata_smem_to_tmem(smem, tmem)
    with self.assertRaisesRegex(
        ir.MLIRError,
        "The tmem memref must have a mosaic_gpu.tmem memory space",
    ):
      self.module.operation.verify()

  def test_async_store_sparse_metadata_smem_to_tmem_op_ok(self):
    with ir.InsertionPoint(self.module.body):
      i2 = ir.IntegerType.get_signless(2)
      smem_ty = ir.MemRefType.get((2, 2, 128, 64), i2, memory_space=mgpu_utils.smem())
      tmem_ty = ir.MemRefType.get((256, 128), i2, memory_space=mgpu_utils.tmem())
      smem, tmem = undefs(smem_ty, tmem_ty)
      mgpu.dialect.async_store_sparse_metadata_smem_to_tmem(smem, tmem)
    self.assertTrue(self.module.operation.verify())

  def test_async_store_scales_smem_to_tmem_op_invalid_dtype(self):
    with ir.InsertionPoint(self.module.body):
      f16 = ir.F16Type.get()
      smem_ty = ir.MemRefType.get((2, 2, 32, 16), f16, memory_space=mgpu_utils.smem())
      tmem_ty = ir.MemRefType.get((256, 8), f16, memory_space=mgpu_utils.tmem())
      smem, tmem = undefs(smem_ty, tmem_ty)
      mgpu.dialect.async_store_scales_smem_to_tmem(smem, tmem)
    with self.assertRaisesRegex(
        ir.MLIRError,
        r"operand #0 must be 4D memref of f8E8M0FNU type or f8E4M3FN type or"
        r" f8E5M3FNU type values",
    ):
      self.module.operation.verify()

  def test_async_store_scales_smem_to_tmem_op_invalid_smem_memory_space(self):
    with ir.InsertionPoint(self.module.body):
      f8e8 = ir.Float8E8M0FNUType.get()
      smem_ty = ir.MemRefType.get((2, 2, 32, 16), f8e8, memory_space=mgpu_utils.tmem())
      tmem_ty = ir.MemRefType.get((256, 8), f8e8, memory_space=mgpu_utils.tmem())
      smem, tmem = undefs(smem_ty, tmem_ty)
      mgpu.dialect.async_store_scales_smem_to_tmem(smem, tmem)
    with self.assertRaisesRegex(
        ir.MLIRError,
        "The `source` memref must be in SMEM",
    ):
      self.module.operation.verify()

  def test_async_store_scales_smem_to_tmem_op_invalid_tmem_memory_space(self):
    with ir.InsertionPoint(self.module.body):
      f8e8 = ir.Float8E8M0FNUType.get()
      smem_ty = ir.MemRefType.get((2, 2, 32, 16), f8e8, memory_space=mgpu_utils.smem())
      tmem_ty = ir.MemRefType.get((256, 8), f8e8, memory_space=mgpu_utils.smem())
      smem, tmem = undefs(smem_ty, tmem_ty)
      mgpu.dialect.async_store_scales_smem_to_tmem(smem, tmem)
    with self.assertRaisesRegex(
        ir.MLIRError,
        "The tmem memref must have a mosaic_gpu.tmem memory space",
    ):
      self.module.operation.verify()

  def test_async_store_scales_smem_to_tmem_op_invalid_tmem_shape_m(self):
    with ir.InsertionPoint(self.module.body):
      f8e8 = ir.Float8E8M0FNUType.get()
      smem_ty = ir.MemRefType.get((2, 2, 32, 16), f8e8, memory_space=mgpu_utils.smem())
      tmem_ty = ir.MemRefType.get((64, 8), f8e8, memory_space=mgpu_utils.tmem())
      smem, tmem = undefs(smem_ty, tmem_ty)
      mgpu.dialect.async_store_scales_smem_to_tmem(smem, tmem)
    with self.assertRaisesRegex(
        ir.MLIRError,
        "The first dimension of the TMEM memref must be a multiple of 128",
    ):
      self.module.operation.verify()

  def test_async_store_scales_smem_to_tmem_op_invalid_tmem_shape_n(self):
    with ir.InsertionPoint(self.module.body):
      f8e8 = ir.Float8E8M0FNUType.get()
      smem_ty = ir.MemRefType.get((2, 2, 32, 16), f8e8, memory_space=mgpu_utils.smem())
      tmem_ty = ir.MemRefType.get((256, 3), f8e8, memory_space=mgpu_utils.tmem())
      smem, tmem = undefs(smem_ty, tmem_ty)
      mgpu.dialect.async_store_scales_smem_to_tmem(smem, tmem)
    with self.assertRaisesRegex(
        ir.MLIRError,
        "The second dimension of the TMEM memref must be a multiple of 4",
    ):
      self.module.operation.verify()

  def test_async_store_scales_smem_to_tmem_op_invalid_smem_shape(self):
    with ir.InsertionPoint(self.module.body):
      f8e8 = ir.Float8E8M0FNUType.get()
      smem_ty = ir.MemRefType.get((2, 2, 32, 17), f8e8, memory_space=mgpu_utils.smem())
      tmem_ty = ir.MemRefType.get((256, 8), f8e8, memory_space=mgpu_utils.tmem())
      smem, tmem = undefs(smem_ty, tmem_ty)
      mgpu.dialect.async_store_scales_smem_to_tmem(smem, tmem)
    with self.assertRaisesRegex(
        ir.MLIRError,
        r"The `source` memref must have shape \(2, 2, 32, 16\)",
    ):
      self.module.operation.verify()

  @parameterized.parameters(
      ir.Float8E8M0FNUType, ir.Float8E4M3FNType, ir.Float8E5M3FNUType
  )
  def test_async_store_scales_smem_to_tmem_op_ok(self, valid_dtype):
    f8 = valid_dtype.get()
    with ir.InsertionPoint(self.module.body):
      smem_ty = ir.MemRefType.get((2, 2, 32, 16), f8, memory_space=mgpu_utils.smem())
      tmem_ty = ir.MemRefType.get((256, 8), f8, memory_space=mgpu_utils.tmem())
      smem, tmem = undefs(smem_ty, tmem_ty)
      mgpu.dialect.async_store_scales_smem_to_tmem(smem, tmem)
    self.assertTrue(self.module.operation.verify())

  def test_tmem_layout_cast_invalid_tmem_ref(self):
    with ir.InsertionPoint(self.module.body):
      tmem_ref = undefs(
          ir.MemRefType.get(
              [128, 128],
              ir.BF16Type.get(),
              memory_space=mgpu_utils.smem(),
          )
      )
      mgpu.dialect.tmem_layout_cast(
          tmem_ref, layouts.to_layout_attr(tcgen05.TMEM_NATIVE_LAYOUT)
      )
    with self.assertRaisesRegex(
        ir.MLIRError,
        "The tmem memref must have a mosaic_gpu.tmem memory space",
    ):
      self.module.operation.verify()

  def test_vector_store_op_src_dst_shape_mismatch(self):
    with ir.InsertionPoint(self.module.body):
      src_ty = ir.VectorType.get((8,), ir.BF16Type.get())
      dst_ty = ir.MemRefType.get((4,), ir.BF16Type.get())
      (src, dst) = undefs(src_ty, dst_ty)
      mgpu.dialect.vector_store(src, dst)
    with self.assertRaisesRegex(
        ir.MLIRError,
        "The source and destination must have the same shape",
    ):
      self.module.operation.verify()

  def test_vector_store_op_src_dst_dtype_mismatch(self):
    with ir.InsertionPoint(self.module.body):
      src_ty = ir.VectorType.get((8,), ir.BF16Type.get())
      dst_ty = ir.MemRefType.get((8,), ir.F32Type.get())
      (src, dst) = undefs(src_ty, dst_ty)
      mgpu.dialect.vector_store(src, dst)
    with self.assertRaisesRegex(
        ir.MLIRError,
        "The source and destination must have the same element type",
    ):
      self.module.operation.verify()

  @parameterized.parameters(mgpu_utils.smem, mgpu_utils.tmem)
  def test_vector_store_op_dst_not_in_gmem_for_multicast(self, mem_space):
    with ir.InsertionPoint(self.module.body):
      src_ty = ir.VectorType.get((8,), ir.BF16Type.get())
      dst_ty = ir.MemRefType.get((8,), ir.BF16Type.get(), memory_space=mem_space())
      src, dst = undefs(src_ty, dst_ty)
      mgpu.dialect.vector_store(src, dst, multimem=True)
    with self.assertRaisesRegex(
        ir.MLIRError,
        "The destination must be in GMEM for multidevice multicast",
    ):
      self.module.operation.verify()

  def test_vector_store_op_dst_must_be_in_gmem_for_multicast(self):
    with ir.InsertionPoint(self.module.body):
      src_ty = ir.VectorType.get((8,), ir.BF16Type.get())
      dst_ty = ir.MemRefType.get((8,), ir.BF16Type.get())
      src, dst = undefs(src_ty, dst_ty)
      mgpu.dialect.vector_store(src, dst, multimem=True)
    self.assertTrue(self.module.operation.verify())

  def test_broadcasted_iota_op_invalid_dimension(self):
    with ir.InsertionPoint(self.module.body):
      ty = ir.VectorType.get((2,), ir.F32Type.get())
      mgpu.dialect.broadcasted_iota(ty, dimension=2)
    with self.assertRaisesRegex(
        ir.MLIRError,
        "dimension=2 must be smaller than the rank=1 of the result.",
    ):
      self.module.operation.verify()

  def test_print_layout_op_smem_ref(self):
    with ir.InsertionPoint(self.module.body):
      ref_ty = ir.MemRefType.get(
          (2,), ir.F32Type.get(), memory_space=mgpu_utils.smem()
      )
      ref = undefs(ref_ty)
      mgpu.dialect.print_layout("smem: {}", ref)
    self.assertTrue(self.module.operation.verify())

  def test_print_layout_op_invalid_ref(self):
    with ir.InsertionPoint(self.module.body):
      ref_ty = ir.MemRefType.get(
          (2,),
          ir.F32Type.get(),
          memory_space=ir.Attribute.parse("#gpu.address_space<global>"),
      )
      ref = undefs(ref_ty)
      mgpu.dialect.print_layout("gmem: {}", ref)
    with self.assertRaisesRegex(
        ir.MLIRError,
        "The memref must have a mosaic_gpu.tmem or gpu.address_space<workgroup>"
        " memory space",
    ):
      self.module.operation.verify()

  def test_try_cluster_cancel_invalid_response_size(self):

    with ir.InsertionPoint(self.module.body):
      result, barrier = undefs(
          ir.MemRefType.get([8], ir.IntegerType.get_signless(8)),
          ir.MemRefType.get([], mgpu.dialect.BarrierType.get()),
      )
      mgpu.dialect.try_cluster_cancel(result, barrier)
    with self.assertRaisesRegex(
        ir.MLIRError,
        "Try cluster cancel response must have 16 elements, but has 8 elements.",
    ):
      self.module.operation.verify()

  def test_query_cluster_cancel_invalid_response_size(self):

    with ir.InsertionPoint(self.module.body):
      result = undefs(ir.MemRefType.get([8], ir.IntegerType.get_signless(8)))
      mgpu.dialect.query_cluster_cancel(result)
    with self.assertRaisesRegex(
        ir.MLIRError,
        "Response to decode must have 16 elements, but has 8 elements.",
    ):
      self.module.operation.verify()

  def test_try_cluster_cancel_not_in_smem(self):

    with ir.InsertionPoint(self.module.body):
      result, barrier = undefs(
          ir.MemRefType.get([16], ir.IntegerType.get_signless(8)),
          ir.MemRefType.get([], mgpu.dialect.BarrierType.get()),
      )
      mgpu.dialect.try_cluster_cancel(result, barrier)
    with self.assertRaisesRegex(
        ir.MLIRError,
        "Response memref must be in SMEM.",
    ):
      self.module.operation.verify()

  def test_query_cluster_cancel_not_in_smem(self):

    with ir.InsertionPoint(self.module.body):
      result = undefs(ir.MemRefType.get([16], ir.IntegerType.get_signless(8)))
      mgpu.dialect.query_cluster_cancel(result)
    with self.assertRaisesRegex(
        ir.MLIRError,
        "Response memref must be in SMEM.",
    ):
      self.module.operation.verify()

  def test_broadcast_in_dim_canonicalization(self):
    ty0 = ir.VectorType.get((64,), ir.F32Type.get())
    ty1 = ir.VectorType.get((64, 1), ir.F32Type.get())
    ty2 = ir.VectorType.get((64, 64), ir.F32Type.get())

    with ir.InsertionPoint(self.module.body):
      func_type = ir.FunctionType.get(inputs=[ty0], results=[ty2])
      f = func.FuncOp("test_func", func_type)
      block = f.add_entry_block()
      with ir.InsertionPoint(block):
        bcast1 = mgpu.dialect.broadcast_in_dim(ty1, block.arguments[0], [0])
        bcast2 = mgpu.dialect.broadcast_in_dim(ty2, bcast1, [0, 1])
        func.ReturnOp([bcast2])

    pm = mlir_interpreter.passmanager.PassManager.parse(
        "builtin.module(canonicalize)", self.module.context
    )
    pm.run(self.module.operation)

    [bcast_op] = self.find_ops(mgpu.dialect.BroadcastInDimOp)
    self.assertEqual(bcast_op.result.type, ty2)
    self.assertEqual(list(bcast_op.broadcast_dimensions), [0])
    self.assertEqual(bcast_op.operand, block.arguments[0])

  def test_broadcast_in_dim_canonicalization_higher_rank(self):
    ty0 = ir.VectorType.get((64,), ir.F32Type.get())
    ty1 = ir.VectorType.get((148, 64, 18), ir.F32Type.get())
    ty2 = ir.VectorType.get((256, 148, 147, 64, 16, 18), ir.F32Type.get())

    with ir.InsertionPoint(self.module.body):
      func_type = ir.FunctionType.get(inputs=[ty0], results=[ty2])
      f = func.FuncOp("test_func", func_type)
      block = f.add_entry_block()
      with ir.InsertionPoint(block):
        bcast1 = mgpu.dialect.broadcast_in_dim(ty1, block.arguments[0], [1])
        bcast2 = mgpu.dialect.broadcast_in_dim(ty2, bcast1, [1, 3, 5])
        func.ReturnOp([bcast2])

    pm = mlir_interpreter.passmanager.PassManager.parse(
        "builtin.module(canonicalize)", self.module.context
    )
    pm.run(self.module.operation)

    [bcast_op] = self.find_ops(mgpu.dialect.BroadcastInDimOp)
    self.assertEqual(bcast_op.result.type, ty2)
    self.assertEqual(list(bcast_op.broadcast_dimensions), [3])
    self.assertEqual(bcast_op.operand, block.arguments[0])

  def test_alloc_smem_and_alloca_scope_valid(self):
    i32 = ir.IntegerType.get_signless(32)
    f32 = ir.F32Type.get()
    vec_ty = ir.VectorType.get((16,), f32)
    smem_ref_ty1 = ir.MemRefType.get(
        (8, 16), f32, memory_space=mgpu_utils.smem()
    )
    smem_ref_ty2 = ir.MemRefType.get(
        (128, 32), f32, memory_space=mgpu_utils.smem()
    )

    with ir.InsertionPoint(self.module.body):
      outer_val = undefs(vec_ty)
      scope = mgpu.dialect.alloca_scope([i32, vec_ty])
      with ir.InsertionPoint(scope.body):
        ref1 = mgpu.dialect.alloc_smem(smem_ref_ty1)
        ref2 = mgpu.dialect.alloc_smem(smem_ref_ty2, alignment=64)
        c0 = arith.constant(i32, 0)
        mgpu.dialect.alloca_scope_return([c0, outer_val])

    self.assertTrue(self.module.operation.verify())
    self.assertIsNone(ref1.owner.opview.alignment)
    self.assertEqual(ref2.owner.opview.alignment.value, 64)
    self.assertLen(scope.results, 2)

  def test_alloc_smem_requires_alloca_scope_parent(self):
    ref_ty = ir.MemRefType.get(
        (8, 16), ir.F32Type.get(), memory_space=mgpu_utils.smem()
    )
    with ir.InsertionPoint(self.module.body):
      # `alloc_smem` is nested in an `alloca_scope`, but not directly.
      scope = mgpu.dialect.alloca_scope()
      with ir.InsertionPoint(scope.body):
        cond = undefs(ir.IntegerType.get_signless(1))
        with mgpu_utils.when(cond):
          mgpu.dialect.alloc_smem(ref_ty)
        mgpu.dialect.alloca_scope_return([])

    with self.assertRaisesRegex(
        ir.MLIRError,
        r"expects parent op 'mosaic_gpu\.alloca_scope'",
    ):
      self.module.operation.verify()

  def test_alloc_smem_requires_smem_memory_space(self):
    with ir.InsertionPoint(self.module.body):
      ref_ty = ir.MemRefType.get((8, 16), ir.F32Type.get())
      scope = mgpu.dialect.alloca_scope()
      with ir.InsertionPoint(scope.body):
        mgpu.dialect.alloc_smem(ref_ty)
        mgpu.dialect.alloca_scope_return([])

    with self.assertRaisesRegex(
        ir.MLIRError,
        r"The result memref must be in SMEM\.",
    ):
      self.module.operation.verify()

  def test_alloca_scope_cannot_return_memrefs(self):
    with ir.InsertionPoint(self.module.body):
      ref_ty = ir.MemRefType.get(
          (8, 16), ir.F32Type.get(), memory_space=mgpu_utils.smem()
      )
      scope = mgpu.dialect.alloca_scope([ref_ty])
      with ir.InsertionPoint(scope.body):
        ref = mgpu.dialect.alloc_smem(ref_ty)
        mgpu.dialect.alloca_scope_return([ref])

    with self.assertRaisesRegex(
        ir.MLIRError,
        r"alloca_scope cannot return memrefs\.",
    ):
      self.module.operation.verify()

  def test_alloca_scope_return_operand_count_must_match_scope_results(self):
    with ir.InsertionPoint(self.module.body):
      i32 = ir.IntegerType.get_signless(32)
      scope = mgpu.dialect.alloca_scope([i32])
      with ir.InsertionPoint(scope.body):
        mgpu.dialect.alloca_scope_return([])

    with self.assertRaisesRegex(
        ir.MLIRError,
        r"has 0 operands, but enclosing alloca_scope .* returns 1",
    ):
      self.module.operation.verify()

  def test_alloca_scope_return_operand_types_must_match_scope_results(self):
    with ir.InsertionPoint(self.module.body):
      ty1 = ir.VectorType.get((128,), ir.F32Type.get())
      ty2 = ir.VectorType.get((256,), ir.F32Type.get())
      scope = mgpu.dialect.alloca_scope([ty1])
      with ir.InsertionPoint(scope.body):
        v = undefs(ty2)
        mgpu.dialect.alloca_scope_return([v])

    with self.assertRaisesRegex(
        ir.MLIRError,
        r"type of return operand 0 \('vector<256xf32>'\) doesn't match the"
        r" result type \('vector<128xf32>'\) in alloca_scope",
    ):
      self.module.operation.verify()

  def test_cumulative_reduction_dimension_must_be_in_range(self):
    with ir.InsertionPoint(self.module.body):
      source = undefs(ir.VectorType.get([128, 128], ir.F32Type.get()))
      mgpu.dialect.cumulative_reduction(
          source,
          kind=mgpu.dialect.CumulativeReductionKind.Add,
          dimension=2,
      )

    with self.assertRaisesRegex(
        ir.MLIRError, r"The reduction dimension must be in \[0, 2\) but got 2"
    ):
      self.module.operation.verify()

  @parameterized.parameters(0, 1)
  def test_cumulative_reduction_with_an_in_range_dimension_passes(self, dimension):
    with ir.InsertionPoint(self.module.body):
      source = undefs(ir.VectorType.get([128, 128], ir.F32Type.get()))
      mgpu.dialect.cumulative_reduction(
          source,
          kind=mgpu.dialect.CumulativeReductionKind.Add,
          dimension=dimension,
      )
    self.assertTrue(self.module.operation.verify())

  def test_cumulative_reduction_accepts_a_rank_one_source(self):
    with ir.InsertionPoint(self.module.body):
      source = undefs(ir.VectorType.get([128], ir.F32Type.get()))
      mgpu.dialect.cumulative_reduction(
          source,
          kind=mgpu.dialect.CumulativeReductionKind.LogAddExp,
          dimension=0,
      )
    self.assertTrue(self.module.operation.verify())


class DialectLoweringTest(MosaicGpuTest):

  def test_lowering_removes_mosaic_gpu_ops(self):
    with self.kernel() as launch_ctx:
      mgpu.dialect.initialize_barrier(
          llvm.UndefOp(workgroup_ptr_ty()),
          arrival_count=1,
          num_barriers=2,
          orders_tensor_core=False,
      )
    mgpu.lower_mgpu_dialect(self.module, launch_ctx)

    [launch_op] = self.find_ops(gpu.LaunchOp)
    self.assertEmpty(
        list(filter(is_mosaic_gpu_op, launch_op.body.blocks[0].operations))
    )

  def test_lowering_traverses_regions_correctly(self):
    with self.kernel() as launch_ctx:
      bool_type = ir.IntegerType.get_signless(1)
      cst_true = arith.constant(bool_type, ir.IntegerAttr.get(bool_type, 1))
      if_op = scf.IfOp(cst_true)
      with ir.InsertionPoint(if_op.then_block):
        mgpu.dialect.initialize_barrier(
            llvm.UndefOp(workgroup_ptr_ty()),
            arrival_count=1,
            num_barriers=2,
            orders_tensor_core=False,
        )
        scf.yield_([])
    mgpu.lower_mgpu_dialect(self.module, launch_ctx)

    self.assertEmpty(
        list(filter(is_mosaic_gpu_op, if_op.then_block.operations))
    )

  def test_initialize_barrier_op_lowering_rule(self):
    num_barriers = 4
    arrival_count = 1337

    with self.kernel() as launch_ctx:
      mgpu.dialect.initialize_barrier(
          llvm.UndefOp(workgroup_ptr_ty()),
          arrival_count=arrival_count,
          num_barriers=num_barriers,
          orders_tensor_core=False,
      )

    self.assertTrue(self.module.operation.verify())
    mgpu.lower_mgpu_dialect(self.module, launch_ctx)
    self.assertTrue(self.module.operation.verify())

    all_inline_asm_ops = self.find_ops(llvm.InlineAsmOp)

    # One inline asm block is issued per barrier.
    self.assertLen(all_inline_asm_ops, num_barriers)

    # Each barrier has its count equal to the arrival count times the
    # warpgroup size.
    for op in all_inline_asm_ops:
      count = op.operands[1].owner
      self.assertIsInstance(count, arith.ConstantOp)
      self.assertEqual(
          count.literal_value, arrival_count * mgpu_utils.WARPGROUP_SIZE
      )

  def test_lowering_vector_op_without_layout_fails(self):
    shape = (3, 4)
    elt_ty = ir.BF16Type.get()
    with self.kernel() as launch_ctx:
      ref = llvm.mlir_undef(ir.MemRefType.get(shape, elt_ty))
      mgpu.dialect.vector_load(ref)
    with self.assertRaisesRegex(
        ValueError, "missing a layout and can not be lowered"
    ):
      mgpu.lower_mgpu_dialect(self.module, launch_ctx)

  def test_lowering_load_and_store_with_only_swizzle_lowers(self):
    shape = (128, 128)
    elt_ty = ir.BF16Type.get()
    with self.kernel() as launch_ctx:
      memref_ty = ir.MemRefType.get(shape, elt_ty, memory_space=mgpu_utils.smem())
      in_transforms = ir.ArrayAttr.get([SwizzleTransformAttr.get(128)])
      transforms_attr = ir.ArrayAttr.get([in_transforms])
      mem_slice = mgpu.dialect.slice_smem(memref_ty, 0)
      mem_slice.owner.attributes["out_transforms"] = transforms_attr
      load = mgpu.dialect.vector_load(mem_slice)
      load.owner.attributes["out_layouts"] = ir.ArrayAttr.get([
          layouts.to_layout_attr(mgpu.WGMMA_LAYOUT)
      ])
      load.owner.attributes["in_transforms"] = transforms_attr
      store = mgpu.dialect.vector_store(load, mem_slice)
      store.attributes["in_layouts"] = ir.ArrayAttr.get([
          layouts.to_layout_attr(mgpu.WGMMA_LAYOUT)
      ])
      store.attributes["in_transforms"] = transforms_attr

    mgpu.lower_mgpu_dialect(self.module, launch_ctx)

  def test_lowering_eliminates_layouts(self):
    shape = (4, 128)
    elt_ty = ir.BF16Type.get()
    with self.kernel() as launch_ctx:
      ref = llvm.mlir_undef(ir.MemRefType.get(shape, elt_ty))
      load = mgpu.dialect.vector_load(ref)
      strided_layout = mgpu.WGStridedFragLayout.from_shaped_type(load.type)
      assert strided_layout is not None
      load.owner.attributes["out_layouts"] = ir.ArrayAttr.get([
          layouts.to_layout_attr(strided_layout)
      ])

    mgpu.lower_mgpu_dialect(self.module, launch_ctx)

    all_ops_with_layouts = []
    def append(op):
      if "out_layouts" in op.attributes or "in_layouts" in op.attributes:
        all_ops_with_layouts.append(op)
    walk_operations(self.module.operation, append)

    self.assertEmpty(all_ops_with_layouts)

  def test_lowering_splat_constant(self):
    elt_ty = ir.BF16Type.get()

    with self.kernel() as launch_ctx:
      vec_ty = ir.VectorType.get((16, 8), elt_ty)
      zero = ir.FloatAttr.get(elt_ty, 0)
      cst = arith.ConstantOp(
          vec_ty, ir.DenseElementsAttr.get_splat(vec_ty, zero)
      )
      cst.attributes["out_layouts"] = ir.ArrayAttr.get([
          layouts.to_layout_attr(
              mgpu.WGStridedFragLayout.from_shaped_type(vec_ty)
          )
      ])

    mgpu.lower_mgpu_dialect(self.module, launch_ctx)

    cst_ops = [
        op for op in self.find_ops(arith.ConstantOp) if op.result.type == elt_ty
    ]
    self.assertLen(cst_ops, 1)

  def test_lowering_vector_load_and_store_ops(self):
    shape = (8, 128)
    elt_ty = ir.BF16Type.get()
    with self.kernel() as launch_ctx:
      ref = llvm.mlir_undef(ir.MemRefType.get(shape, elt_ty))
      reg = mgpu.dialect.vector_load(ref)
      mgpu.dialect.vector_store(reg, ref)

    mgpu.infer_layout(self.module)
    mgpu.lower_mgpu_dialect(self.module, launch_ctx)

    all_loads = self.find_ops(vector.LoadOp)
    all_stores = self.find_ops(vector.StoreOp)

    # The shape is (8, 128). Assuming a single warpgroup (128 threads), we
    # expect each thread to load 8 elements---with two vectorized loads of size
    # 8 bytes.
    self.assertLen(all_loads, 2)
    self.assertLen(all_stores, 2)

    def check_type(ty: ir.Type):
      self.assertIsInstance(ty, ir.VectorType)
      self.assertEqual(ty.element_type, elt_ty)
      self.assertEqual(ty.shape, [4])

    load1, load2, *_ = all_loads  # Variadic unpacking to silence linter.
    check_type(load1.result.type)
    check_type(load2.result.type)

    store1, store2, *_ = all_stores  # Variadic unpacking to silence linter.
    check_type(store1.valueToStore.type)
    check_type(store2.valueToStore.type)

  def test_lowering_for(self):
    shape = (4, 128)
    i32 = ir.IntegerType.get_signless(32)
    splat_layout_attr = layouts.to_layout_attr(mgpu.WGSplatFragLayout(shape))
    with self.kernel() as launch_ctx:
      i1 = arith.constant(ir.IndexType.get(), 1)
      c1 = arith.constant(i32, 1)
      splat = vector.BroadcastOp(
          ir.VectorType.get(shape, i32),
          arith.constant(i32, 1234),
      )
      splat.attributes["out_layouts"] = ir.ArrayAttr.get([
          splat_layout_attr
      ])
      ptr = llvm.mlir_undef(llvm.PointerType.get())
      ref = mgpu_utils.ptr_as_memref(ptr, ir.MemRefType.get(shape, i32))
      other_vec = mgpu.dialect.VectorLoadOp(ref)
      strided_layout_attr = layouts.to_layout_attr(
          mgpu.WGStridedFragLayout.from_shaped_type(other_vec.result.type)
      )
      other_vec.attributes["out_layouts"] = ir.ArrayAttr.get([strided_layout_attr])
      for_op = scf.ForOp(i1, i1, i1, [c1, splat.result])
      for_op.attributes["in_layouts"] = ir.ArrayAttr.get([strided_layout_attr])
      for_op.attributes["out_layouts"] = ir.ArrayAttr.get([strided_layout_attr])
      with ir.InsertionPoint(for_op.body):
        i, int_carry, vec_carry = for_op.body.arguments
        new_int_carry = arith.addi(int_carry, arith.index_castui(i32, i))
        new_vec_carry = arith.AddIOp(vec_carry, other_vec)
        new_vec_carry.attributes["in_layouts"] = ir.ArrayAttr.get([strided_layout_attr] * 2)
        new_vec_carry.attributes["out_layouts"] = ir.ArrayAttr.get([strided_layout_attr])
        yield_op = scf.YieldOp([new_int_carry, new_vec_carry])
        yield_op.attributes["in_layouts"] = ir.ArrayAttr.get([strided_layout_attr])

    mgpu.lower_mgpu_dialect(self.module, launch_ctx)
    self.module.operation.verify()
    [for_op] = self.find_ops(scf.ForOp)
    result_types = [r.type for r in for_op.results]
    reg_vec_ty = ir.VectorType.get((2,), i32)
    self.assertSequenceEqual(result_types, [i32, reg_vec_ty, reg_vec_ty])

  def test_lowering_slice_smem_op(self):
    with self.kernel() as launch_ctx:
      i32 = ir.IntegerType.get_signless(32)
      ty = ir.MemRefType.get((4, 32), i32, memory_space=mgpu_utils.smem())
      op = mgpu.dialect.SliceSMEMOp(ty, 1234)
      op.attributes["out_transforms"] = ir.ArrayAttr.get([ir.ArrayAttr.get([])])

    mgpu.lower_mgpu_dialect(self.module, launch_ctx)
    # Avoid making a change detector, only validate that lowering runs as
    # expected.
    self.assertEmpty(self.find_ops(mgpu.dialect.SliceSMEMOp))

  @parameterized.product(
      dtype=(jnp.int4, jnp.int8, jnp.float8_e4m3fn, jnp.bfloat16),
      splat_layout=(True, False),
  )
  def test_lowering_select_op_scalar_condition(self, dtype, splat_layout):
    shape = (4, 128)
    with self.kernel() as launch_ctx:
      elt_ty = mgpu_utils.dtype_to_ir_type(dtype)
      vec_ty = ir.VectorType.get(shape, elt_ty)
      i1 = ir.IntegerType.get_signless(1)
      if splat_layout:
        layout = mgpu.WGSplatFragLayout(shape)
      else:
        layout = mgpu.WGStridedFragLayout.from_shaped_type(vec_ty)
        assert layout is not None
      layout_attr = layouts.to_layout_attr(layout)
      if isinstance(elt_ty, ir.IntegerType):
        zero = ir.IntegerAttr.get(elt_ty, 0)
        one = ir.IntegerAttr.get(elt_ty, 1)
      else:
        zero = ir.FloatAttr.get(elt_ty, 0)
        one = ir.FloatAttr.get(elt_ty, 1)
      v_true = arith.ConstantOp(
          vec_ty, ir.DenseElementsAttr.get_splat(vec_ty, one)
      )
      v_false = arith.ConstantOp(
          vec_ty, ir.DenseElementsAttr.get_splat(vec_ty, zero)
      )
      v_true.attributes["out_layouts"] = ir.ArrayAttr.get([layout_attr])
      v_false.attributes["out_layouts"] = ir.ArrayAttr.get([layout_attr])
      cond = arith.constant(i1, 1)
      select_op = arith.SelectOp(cond, v_true, v_false)
      select_op.attributes["in_layouts"] = ir.ArrayAttr.get([layout_attr] * 2)
      select_op.attributes["out_layouts"] = ir.ArrayAttr.get([layout_attr])

    mgpu.lower_mgpu_dialect(self.module, launch_ctx)
    self.assertTrue(self.module.operation.verify())
    select_ops = self.find_ops(arith.SelectOp)
    self.assertNotEmpty(select_ops)
    for op in select_ops:
      self.assertEqual(op.condition.type, i1)
      if splat_layout:
        self.assertEqual(op.result.type, elt_ty)
      else:
        self.assertIsInstance(op.result.type, ir.VectorType)

  @parameterized.parameters(
      (arith.ExtFOp, jnp.bfloat16, jnp.float32),
      (arith.ExtSIOp, jnp.int16, jnp.int32),
      (arith.ExtUIOp, jnp.int16, jnp.uint32),
      (arith.FPToSIOp, jnp.float32, jnp.int32),
      (arith.FPToUIOp, jnp.float32, jnp.uint32),
      (arith.SIToFPOp, jnp.int16, jnp.float32),
      (arith.TruncFOp, jnp.float32, jnp.float16),
      (arith.TruncIOp, jnp.int32, jnp.int16),
      (arith.UIToFPOp, jnp.uint32, jnp.float32),
  )
  def test_lower_conversion_op_lowers_to_same_op(self, op, in_dtype, out_dtype):
    shape = (4, 32)

    with self.kernel() as launch_ctx:
      scalar_in_ty = mgpu_utils.dtype_to_ir_type(in_dtype)
      scalar_out_ty = mgpu_utils.dtype_to_ir_type(out_dtype)
      in_ty = ir.VectorType.get(shape, scalar_in_ty)
      out_ty = ir.VectorType.get(shape, scalar_out_ty)
      if isinstance(scalar_in_ty, ir.IntegerType):
        zero = ir.IntegerAttr.get(scalar_in_ty, 0)
      else:
        zero = ir.FloatAttr.get(scalar_in_ty, 0)
      splat_zero = arith.ConstantOp(
          in_ty, ir.DenseElementsAttr.get_splat(in_ty, zero)
      )
      op(out_ty, splat_zero)

    mgpu.infer_layout(self.module)
    mgpu.lower_mgpu_dialect(self.module, launch_ctx)

    conversion_ops = self.find_ops(op)
    # This is a splat, so we expect a single conversion op involving a scalar
    # after lowering.
    self.assertLen(conversion_ops, 1)
    self.assertEqual(conversion_ops[0].result.type, scalar_out_ty)

  @parameterized.parameters(
      (True, False, False),
      (False, True, False),
      (False, False, True),
  )
  def test_custom_primitive_op_must_have_number_of_annotations_matching_operands_and_results(
      self, omit_in_layouts, omit_in_transforms, omit_out_layouts
  ):
    vec_ty = ir.VectorType.get((4, 32), ir.BF16Type.get())
    out_layouts = [
        layouts.to_layout_attr(
            mgpu.WGStridedFragLayout.from_shaped_type(vec_ty)
        )
    ]
    in_layouts = out_layouts * 2
    in_transforms = [
        ir.ArrayAttr.get([SwizzleTransformAttr.get(128)])
    ]

    in_layouts = [] if omit_in_layouts else in_layouts
    in_transforms = [] if omit_in_transforms else in_transforms
    out_layouts = [] if omit_out_layouts else out_layouts

    with ir.InsertionPoint(self.module.body):
      ref_ty = ir.MemRefType.get(
          (4, 32), ir.BF16Type.get(), memory_space=mgpu_utils.smem()
      )
      vec1, vec2, ref = undefs(vec_ty, vec_ty, ref_ty)
      op = mgpu.dialect.CustomPrimitiveOp(
          [vec_ty], [vec1, vec2, ref], in_layouts, in_transforms, out_layouts
      )
      args_ty = [arg.type for arg in op.operands_]
      block = op.body.blocks.append(*args_ty)
      with ir.InsertionPoint(block):
        out = undefs(vec_ty)
        mgpu.dialect.ReturnOp([out])

    if omit_in_layouts:
      error = "layout for each vector operand"
    elif omit_in_transforms:
      error = "transforms for each memref operand in smem"
    else:
      assert omit_out_layouts
      error = "layout for each vector result"

    with self.assertRaisesRegex(ir.MLIRError, error):
      self.module.operation.verify()

  def test_memref_transforms_with_transpose(self):
    with ir.InsertionPoint(self.module.body):
      ty_in = ir.MemRefType.get(
          (64, 128),
          ir.BF16Type.get(),
          memory_space=mgpu_utils.smem(),
      )
      ref = memref.alloc(ty_in, [], [])

      ref = mgpu_utils.memref_transpose(ref, (1, 0))

      ty_transformed = lowering.transform_type(
          ir.MemRefType(ref.type),
          (mgpu.TileTransform(tiling=(16, 32)),)
      )
      self.assertEqual(ty_transformed.shape, [8, 2, 16, 32])
      strides, _ = ty_transformed.get_strides_and_offset()
      self.assertEqual(strides, [512, 4096, 1, 16])

  def test_lowering_memref_transpose_nd(self):
    with self.kernel() as launch_ctx:
      ty_logical = ir.MemRefType.get(
          (2, 32, 64),
          ir.BF16Type.get(),
          memory_space=mgpu_utils.smem(),
      )
      in_tiling = (16, 32)
      tile_transform_attr = TileTransformAttr.get(in_tiling)
      transforms_attr = ir.ArrayAttr.get([ir.ArrayAttr.get([tile_transform_attr])])
      slice_op = mgpu.dialect.SliceSMEMOp(ty_logical, 0)
      slice_op.attributes["out_transforms"] = transforms_attr
      ref_wrapped = slice_op.result
      ref_transposed = mgpu_utils.memref_transpose(ref_wrapped, (0, 2, 1))
      attributes = ref_transposed.owner.attributes
      attributes["in_transforms"] = transforms_attr
      out_tiling = in_tiling[::-1]
      tile_transform_attr = TileTransformAttr.get(out_tiling)
      transforms_attr = ir.ArrayAttr.get([ir.ArrayAttr.get([tile_transform_attr])])
      attributes["out_transforms"] = transforms_attr

    mgpu.lower_mgpu_dialect(self.module, launch_ctx)

    [new_transpose_op] = self.find_ops(memref.TransposeOp)
    expected_permutation = ir.AffineMap.get_permutation([0, 2, 1, 4, 3])
    self.assertEqual(new_transpose_op.permutation.value, expected_permutation)

  def test_lowering_memref_transpose_nd_bad_inout_tiling(self):
    with self.kernel() as launch_ctx:
      ty_logical = ir.MemRefType.get(
          (2, 32, 64),
          ir.BF16Type.get(),
          memory_space=mgpu_utils.smem(),
      )
      in_tiling = (16, 32)
      tile_transform_attr = TileTransformAttr.get(in_tiling)
      transforms_attr = ir.ArrayAttr.get([ir.ArrayAttr.get([tile_transform_attr])])
      slice_op = mgpu.dialect.SliceSMEMOp(ty_logical, 0)
      slice_op.attributes["out_transforms"] = transforms_attr
      ref_wrapped = slice_op.result
      ref_transposed = mgpu_utils.memref_transpose(ref_wrapped, (0, 2, 1))
      attributes = ref_transposed.owner.attributes
      attributes["in_transforms"] = attributes["out_transforms"] = transforms_attr

    with self.assertRaisesRegex(ValueError, "Invalid in/out transforms."):
      mgpu.lower_mgpu_dialect(self.module, launch_ctx)

  def test_lowering_memref_transpose_nd_size_mismatch_transforms_raises(self):
    with self.kernel() as launch_ctx:
      ty_logical = ir.MemRefType.get(
          (2, 32, 64),
          ir.BF16Type.get(),
          memory_space=mgpu_utils.smem(),
      )
      in_tiling = (16, 32)
      tile_transform_attr = TileTransformAttr.get(in_tiling)
      transforms_attr = ir.ArrayAttr.get([ir.ArrayAttr.get([tile_transform_attr])])
      slice_op = mgpu.dialect.SliceSMEMOp(ty_logical, 0)
      slice_op.attributes["out_transforms"] = transforms_attr
      ref_wrapped = slice_op.result
      ref_transposed = mgpu_utils.memref_transpose(ref_wrapped, (0, 2, 1))
      attributes = ref_transposed.owner.attributes
      attributes["in_transforms"] = transforms_attr
      out_transforms_attr = ir.ArrayAttr.get(
          [ir.ArrayAttr.get([tile_transform_attr, tile_transform_attr])]
      )
      attributes["out_transforms"] = out_transforms_attr

    with self.assertRaisesRegex(ValueError, "Size mismatch for in/out transforms."):
      mgpu.lower_mgpu_dialect(self.module, launch_ctx)

  def test_lowering_memref_transposed_tiled_and_untiled_tims_raises(self):
    with self.kernel() as launch_ctx:
      ty_logical = ir.MemRefType.get(
          (2, 32, 64),
          ir.BF16Type.get(),
          memory_space=mgpu_utils.smem(),
      )
      in_tiling = (16, 32)
      tile_transform_attr = TileTransformAttr.get(in_tiling)
      transforms_attr = ir.ArrayAttr.get([ir.ArrayAttr.get([tile_transform_attr])])
      slice_op = mgpu.dialect.SliceSMEMOp(ty_logical, 0)
      slice_op.attributes["out_transforms"] = transforms_attr
      ref_wrapped = slice_op.result
      ref_transposed = mgpu_utils.memref_transpose(ref_wrapped, (2, 1, 0))
      attributes = ref_transposed.owner.attributes
      attributes["in_transforms"] = attributes["out_transforms"] = transforms_attr

    with self.assertRaisesRegex(ValueError, "Cannot tile a transpose"):
      mgpu.lower_mgpu_dialect(self.module, launch_ctx)

  @parameterized.parameters(
      # We use lambdas here because we need a MLIR context to be set to produce
      # the relevant attributes.
      (lambda: [TileTransformAttr.get((16, 32))],
       lambda: [TileTransformAttr.get((32, 16))],
       r"Input tiling .* is not compatible with"),
      (lambda: [TileTransformAttr.get((1, 16))],
       lambda: [TileTransformAttr.get((1, 16))],
       "Input/output tiling mismatch"),
      (lambda: [TileTransformAttr.get((1, 16))],
       lambda: [],
       "Expected the same number of in/out transforms"),
      (lambda: [SwizzleTransformAttr.get(16)],
       lambda: [SwizzleTransformAttr.get(32)],
       "Swizzle mismatch"),
  )
  def test_lowering_memref_collapse_shape_with_incompatible_transforms_raises(
      self, in_transforms_fn, out_transforms_fn, error_regex
  ):
    with self.kernel() as launch_ctx:
      in_transforms = ir.ArrayAttr.get([
          ir.ArrayAttr.get(in_transforms_fn())
      ])
      out_transforms = ir.ArrayAttr.get([
          ir.ArrayAttr.get(out_transforms_fn())
      ])
      smem = mgpu_utils.smem()
      bf16 = ir.BF16Type.get()
      in_ty = ir.MemRefType.get((128, 128), bf16, memory_space=smem)
      out_ty = ir.MemRefType.get((128 * 128,), bf16, memory_space=smem)
      smem = mgpu.dialect.slice_smem(in_ty, 0)
      smem.owner.attributes["out_transforms"] = in_transforms
      collapsed = memref.collapse_shape(out_ty, smem, [[0, 1]])
      collapsed.owner.attributes["in_transforms"] = in_transforms
      collapsed.owner.attributes["out_transforms"] = out_transforms
    with self.assertRaisesRegex(ValueError, error_regex):
      mgpu.lower_mgpu_dialect(self.module, launch_ctx)

  def test_lowering_memref_collapse_shape_tiles_reassociation_correctly(self):
    with self.kernel() as launch_ctx:
      in_transforms = ir.ArrayAttr.get([
          ir.ArrayAttr.get([TileTransformAttr.get((1, 16))])
      ])
      out_transforms = ir.ArrayAttr.get([
          ir.ArrayAttr.get([TileTransformAttr.get((16,))])
      ])
      smem = mgpu_utils.smem()
      bf16 = ir.BF16Type.get()
      in_ty = ir.MemRefType.get((2, 128, 128), bf16, memory_space=smem)
      out_ty = ir.MemRefType.get((2, 128 * 128,), bf16, memory_space=smem)
      smem = mgpu.dialect.slice_smem(in_ty, 0)
      smem.owner.attributes["out_transforms"] = in_transforms
      collapsed = memref.collapse_shape(out_ty, smem, [[0], [1, 2]])
      collapsed.owner.attributes["in_transforms"] = in_transforms
      collapsed.owner.attributes["out_transforms"] = out_transforms
    mgpu.lower_mgpu_dialect(self.module, launch_ctx)
    [collapse_shape] = self.find_ops(memref.CollapseShapeOp)
    self.assertIsInstance(collapse_shape, memref.CollapseShapeOp)
    reassociation = [
        [d.value for d in dims] for dims in collapse_shape.reassociation
    ]
    self.assertEqual(reassociation, [[0], [1, 2], [3, 4]])

  def test_uncoalesced_optimized_gmem_transfer_raises(self):
    with self.kernel() as launch_ctx:
      ref_ty = ir.MemRefType.get((128, 128), ir.BF16Type.get())
      ref = llvm.mlir_undef(ref_ty)
      load = mgpu.dialect.VectorLoadOp(ref, optimized=True)
      load.attributes["out_layouts"] = ir.ArrayAttr.get(
          [layouts.to_layout_attr(mgpu.WGMMA_LAYOUT)]
      )
    with self.assertRaisesRegex(
        mgpu.fragmented_array.TransferPlanDerivationError,
        "GMEM transfer does not access",
    ):
      mgpu.lower_mgpu_dialect(self.module, launch_ctx)

  def test_inconsistent_collective_attributes_in_kernel_raise(self):
    def body(ctx, out, smem_ptr):
      del ctx, out
      ref_ty = ir.MemRefType.get(
          (128, 128),
          ir.BF16Type.get(),
          memory_space=mgpu_utils.tmem(),
      )
      mgpu.dialect.tmem_alloc(ref_ty, smem_ptr, collective=False)
      mgpu.dialect.tmem_alloc(ref_ty, smem_ptr, collective=True)

    with self.assertRaisesRegex(
        ValueError,
        "Collective attributes are inconsistent across operations in the"
        " kernel",
    ):
      mgpu.as_gpu_kernel(
          body,
          grid=(1, 1, 1),
          block=(128, 1, 1),
          in_shape=(),
          out_shape=(jax.ShapeDtypeStruct((), jnp.int32),),
          smem_scratch_shape=jax.ShapeDtypeStruct((), jnp.int32),
          thread_semantics=mgpu.LoweringSemantics.Warpgroup,
      )

  def test_transformed_strided_load_raises(self):
    shape = (128, 128)
    dtype = ir.BF16Type.get()

    with self.kernel() as launch_ctx:
      ty_logical = ir.MemRefType.get(shape, dtype, memory_space=mgpu_utils.smem())
      smem = mgpu.dialect.slice_smem(ty_logical, 0)
      transforms_attr = ir.ArrayAttr.get([
          ir.ArrayAttr.get([
              TileTransformAttr.get((64, 64)),
              SwizzleTransformAttr.get(128),
          ])
      ])
      smem.owner.attributes["out_transforms"] = transforms_attr
      load = mgpu.dialect.vector_load(smem)
      strided_layout = mgpu.WGStridedFragLayout.from_shaped_type(load.type)
      load.owner.attributes["out_layouts"] = ir.ArrayAttr.get([
          layouts.to_layout_attr(strided_layout)
      ])
      load.owner.attributes["in_transforms"] = transforms_attr

    with self.assertRaisesRegex(
        NotImplementedError, "Transformed or swizzled strided loads are not supported"
    ):
      mgpu.lower_mgpu_dialect(self.module, launch_ctx)

  def test_transform_type_handles_type_with_untiled_dimensions_correctly(self):
    ty = ir.MemRefType.get(
        (37, 128, 256), ir.BF16Type.get(),
        memory_space=mgpu_utils.smem()
    )
    tile = (launch_context.TileTransform((32, 8)),)
    tiled_type = lowering.transform_type(ty, tile)

    tiled_strides, tiled_offset = tiled_type.get_strides_and_offset()
    self.assertEqual(tuple(tiled_type.shape), (37, 4, 32, 32, 8))
    self.assertEqual(tuple(tiled_strides), (32768, 8192, 256, 8, 1))
    self.assertEqual(tiled_offset, 0)

  def test_transform_type_handles_sliced_transposed_type_correctly(self):
    strides = mgpu_utils.get_contiguous_strides((512, 256))
    offset = 128 * 256 + 32
    # This type is equivalent to the type of `y` in
    #   y = x[128:256, 32:96].T
    # given `x` a contiguous ref of shape (512, 256).
    ty = ir.MemRefType.get(
        (64, 128), ir.BF16Type.get(),
        memory_space=mgpu_utils.smem(),
        layout=ir.StridedLayoutAttr.get(offset, strides[::-1])
    )
    tile = (launch_context.TileTransform((8, 16)),)
    tiled_type = lowering.transform_type(ty, tile)

    tiled_strides, tiled_offset = tiled_type.get_strides_and_offset()
    self.assertEqual(tuple(tiled_type.shape), (8, 8, 8, 16))
    self.assertEqual(tuple(tiled_strides), (128, 4096, 1, 8))
    self.assertEqual(tiled_offset, 128 // 16 * 4096 + 32 // 8 * 128)

  def test_transform_type_handles_transposed_type_correctly(self):
    shape = (256, 256, 256, 256)
    tiling = (16, 32, 64, 128)
    permute = lambda tup: tuple(tup[i] for i in (1, 2, 0, 3))
    unpermute = lambda tup: tuple(tup[i] for i in (2, 0, 1, 3))
    strides = unpermute(mgpu_utils.get_contiguous_strides(permute(shape)))
    ty = ir.MemRefType.get(
        shape,
        ir.BF16Type.get(),
        memory_space=mgpu_utils.smem(),
        layout=ir.StridedLayoutAttr.get(0, strides),
    )
    transforms = (launch_context.TileTransform(tiling),)
    tiled_type = lowering.transform_type(ty, transforms)
    tiled_strides, tiled_offset = tiled_type.get_strides_and_offset()
    tiled_shape = (16, 8, 4, 2, 16, 32, 64, 128)
    self.assertEqual(tuple(tiled_type.shape), (16, 8, 4, 2, 16, 32, 64, 128))
    self.assertEqual(tiled_offset, 0)

    permuted_tile, permuted_tiling = permute(tiled_shape[:4]), permute(
        tiled_shape[4:]
    )
    permuted_expected_strides = mgpu_utils.get_contiguous_strides(
        permuted_tile + permuted_tiling
    )
    expected_tile_strides = unpermute(permuted_expected_strides[:4])
    expected_tiling_strides = unpermute(permuted_expected_strides[4:])
    self.assertEqual(
        tuple(tiled_strides), expected_tile_strides + expected_tiling_strides
    )

  def test_transform_type_produces_tiled_shape_type(self):
    i32 = ir.IntegerType.get_signless(32)
    shape, tiling = (256, 128, 128), (16, 32)
    with ir.InsertionPoint(self.module.body):
      ref_ty = ir.MemRefType.get(shape, i32, memory_space=mgpu_utils.smem())
      tiled_ty = lowering.transform_type(ref_ty, (launch_context.TileTransform(tiling),))
      [smem, tiled_smem] = undefs(ref_ty, tiled_ty)
      tile_then_transpose = mgpu_utils.memref_transpose(
          tiled_smem, (0, 2, 1, 4, 3)
      )
      transposed_smem = mgpu_utils.memref_transpose(smem, (0, 2, 1))
      transpose_then_tile_ty = lowering.transform_type(
          transposed_smem.type, (launch_context.TileTransform(tiling[::-1]),))
    self.assertEqual(tuple(tiled_smem.type.shape), (256, 8, 4, 16, 32))
    self.assertEqual(tuple(tile_then_transpose.type.shape), (256, 4, 8, 32, 16))
    # Check that everything in the type is identical (especially the strides).
    self.assertEqual(tile_then_transpose.type, transpose_then_tile_ty)

  def test_transform_type_with_tiling_over_size_one_dimensions(self):
    i32 = ir.IntegerType.get_signless(32)
    shape, tiling = (128, 1), (32, 1)
    ref_ty = ir.MemRefType.get(shape, i32, memory_space=mgpu_utils.smem())
    tiled_ty = lowering.transform_type(ref_ty, (launch_context.TileTransform(tiling),))
    tiled_strides, _ = tiled_ty.get_strides_and_offset()
    self.assertEqual(tuple(tiled_ty.shape), (4, 1, 32, 1))
    self.assertEqual(tuple(tiled_strides), (32, 32, 1, 1))

  def test_transform_transposed_type_with_tiling_over_size_one_dimensions(self):
    i32 = ir.IntegerType.get_signless(32)
    shape = (32, 1, 128, 1)
    ref_ty = ir.MemRefType.get(shape, i32, memory_space=mgpu_utils.smem())
    ref = undefs(ref_ty)
    transposed_ref_ty = mgpu_utils.memref_transpose(ref, (2, 1, 3, 0)).type
    tiling = (8, 1, 1, 4)
    tiled_ty = lowering.transform_type(transposed_ref_ty, (launch_context.TileTransform(tiling),))
    tiled_strides, _ = tiled_ty.get_strides_and_offset()
    self.assertEqual(tuple(tiled_ty.shape), (16, 1, 1, 8, 8, 1, 1, 4))
    self.assertEqual(tuple(tiled_strides), (32, 512, 32, 512, 1, 8, 1, 8))

  @jtu.thread_unsafe_test()  # Modifies ``os.environ``.
  def test_dump_layout_inference(self):
    def body(_, src, dst, scratch):
      del scratch
      mgpu.dialect.vector_store(mgpu.dialect.vector_load(src), dst)
    shape = (128, 128)

    with tempfile.TemporaryDirectory() as dump_dir:
      with jtu.set_env(MOSAIC_GPU_DUMP_TO=dump_dir):
        mgpu.as_gpu_kernel(
            body,
            grid=(1, 1, 1),
            block=(128, 1, 1),
            in_shape=jax.ShapeDtypeStruct(shape, jnp.float32),
            out_shape=jax.ShapeDtypeStruct(shape, jnp.float32),
            smem_scratch_shape=[],
            thread_semantics=mgpu.LoweringSemantics.Warpgroup,
        )
      files = os.listdir(dump_dir)
      self.assertTrue(any(f.endswith(".before_layout_inference.txt") for f in files))
      self.assertTrue(any(f.endswith(".after_layout_inference.txt") for f in files))

  @jtu.thread_unsafe_test()  # Modifies ``os.environ``.
  def test_dump_constraint_system(self):
    def body(_, src, dst, scratch):
      del scratch
      mgpu.dialect.vector_store(mgpu.dialect.vector_load(src), dst)
    shape = (128, 128)

    with tempfile.TemporaryDirectory() as dump_dir:
      with jtu.set_env(MOSAIC_GPU_DUMP_TO=dump_dir):
        mgpu.as_gpu_kernel(
            body,
            grid=(1, 1, 1),
            block=(128, 1, 1),
            in_shape=jax.ShapeDtypeStruct(shape, jnp.float32),
            out_shape=jax.ShapeDtypeStruct(shape, jnp.float32),
            smem_scratch_shape=[],
            thread_semantics=mgpu.LoweringSemantics.Warpgroup,
        )
      files = os.listdir(dump_dir)
      self.assertTrue(any(f.endswith(".constraint_system.txt") for f in files))

  def test_wgmma_nonsquare_large_tile_mn_fastest_raises(self):
    with self.kernel():
      f16 = ir.F16Type.get()
      smem = mgpu_utils.smem()
      a, b = undefs(
          ir.MemRefType.get((1, 1, 32, 64), f16, memory_space=smem),
          ir.MemRefType.get((1, 1, 32, 32), f16, memory_space=smem),
      )
      a = mgpu_utils.memref_transpose(a, (0, 1, 3, 2))
      acc = mgpu.WGMMAAccumulator.zero(64, 32, ir.F32Type.get())
      with self.assertRaisesRegex(ValueError, "when the tiling is square"):
        mgpu.wgmma(acc, a, b, swizzle=64)

  @parameterized.product(
      arch_minor=(3, 7),
      a_scale_128_lane=(False, True),
      k_and_num_instrs=(
          # (K, number of K=96 instructions, number of K=64 instructions)
          (256, 2, 1),
          (512, 4, 2),
          (768, 8, 0),
          (1024, 10, 1),
      ),
      collective=(False, True),
      scale_block_and_type=(
          (16, ir.Float8E4M3FNType.get),
          (32, ir.Float8E8M0FNUType.get),
      ),
      a_in_tmem=(False, True),
  )
  def test_tcgen05_mma_instr_k_decomposition(
      self,
      arch_minor,
      a_scale_128_lane,
      k_and_num_instrs,
      collective,
      scale_block_and_type,
      a_in_tmem,
  ):
    if a_scale_128_lane and arch_minor < 7:
      self.skipTest("128-lane A scales are only supported on sm_107f.")
    k, num_k96, num_k64 = k_and_num_instrs
    scale_block, scale_ty_fn = scale_block_and_type
    m = n = 128
    n_collective = n * (2 if collective else 1)
    i32 = ir.IntegerType.get_signless(32)
    self.module.operation.attributes["mosaic_gpu.arch_major"] = (
        ir.IntegerAttr.get(i32, 10)
    )
    self.module.operation.attributes["mosaic_gpu.arch_minor"] = (
        ir.IntegerAttr.get(i32, arch_minor)
    )
    with self.kernel():
      f4 = ir.Float4E2M1FNType.get()
      scale_ty = scale_ty_fn()
      smem = mgpu_utils.smem()

      def tiled_ref(shape):
        tiled_shape = mgpu_utils.tile_shape(shape, (8, 256))
        ref = undefs(ir.MemRefType.get(tiled_shape, f4, memory_space=smem))
        return ref

      tmem_addr = arith.constant(i32, 0)
      if a_in_tmem:
        a = tcgen05.TMEMRef(
            tmem_addr, (m, k), f4, tcgen05.tmem_default_layout(packing=8)
        )
      else:
        a = tiled_ref((m, k))
      tcgen05.mma(
          tcgen05.TMEMRef(
              tmem_addr,
              (m, n_collective),
              ir.F32Type.get(),
              tcgen05.tmem_default_layout(packing=1),
          ),
          a,
          mgpu_utils.memref_transpose(tiled_ref((n, k)), (1, 0, 3, 2)),
          a_swizzle=128,
          b_swizzle=128,
          a_scale=tcgen05.TMEMRef(
              tmem_addr,
              (m, k // scale_block),
              scale_ty,
              (
                  tcgen05.scales_128_lane_layout()
                  if a_scale_128_lane
                  else tcgen05.scales_layout()
              ),
          ),
          b_scale=tcgen05.TMEMRef(
              tmem_addr,
              (n_collective, k // scale_block),
              scale_ty,
              tcgen05.scales_layout(),
          ),
          collective=collective,
      )
    self.assertTrue(self.module.operation.verify())

    # Bits 3 (upper) and 31 (lower) of the instruction descriptor encode K.
    instr_ks = []
    for op in self.find_ops(llvm.InlineAsmOp):
      if "tcgen05.mma" in op.asm_string.value:
        idesc = op.operands[3].owner.literal_value & 0xFFFFFFFF
        k_encoding = ((idesc >> 3) & 1) << 1 | (idesc >> 31) & 1
        instr_ks.append({0: 64, 1: 96, 2: 128}[k_encoding])
    if collective and arch_minor == 7:
      # On sm_107f, 2 CTA MMAs with M=256 (`m` is the M of each CTA) only issue
      # K=128 steps.
      self.assertEqual(instr_ks, [128] * (k // 128))
    else:
      # Every 3 K=64 steps are fused into 2 K=96 steps, and any remaining K=64
      # steps are issued last.
      self.assertEqual(instr_ks, [96] * num_k96 + [64] * num_k64)

  @parameterized.product(
      swizzle=(64, 128),
      k=(128, 256, 384),
      collective=(False, True),
      scaled=(False, True),
      a_in_tmem=(False, True),
  )
  def test_tcgen05_mma_f8_instr_k_decomposition(
      self, swizzle, k, collective, scaled, a_in_tmem
  ):
    m = n = 128
    n_collective = n * (2 if collective else 1)
    i32 = ir.IntegerType.get_signless(32)
    self.module.operation.attributes["mosaic_gpu.arch_major"] = (
        ir.IntegerAttr.get(i32, 10)
    )
    self.module.operation.attributes["mosaic_gpu.arch_minor"] = (
        ir.IntegerAttr.get(i32, 7)
    )
    with self.kernel():
      f8 = ir.Float8E4M3FNType.get()
      smem = mgpu_utils.smem()

      def tiled_ref(shape):
        tiled_shape = mgpu_utils.tile_shape(shape, (8, swizzle))
        ref = undefs(ir.MemRefType.get(tiled_shape, f8, memory_space=smem))
        return ref

      def scale_ref(rows):
        return tcgen05.TMEMRef(
            undefs(i32),
            (rows, k // 32),
            ir.Float8E8M0FNUType.get(),
            tcgen05.scales_layout(),
        )

      if a_in_tmem:
        a = tcgen05.TMEMRef(
            undefs(i32), (m, k), f8, tcgen05.tmem_default_layout(packing=4)
        )
      else:
        a = tiled_ref((m, k))
      tcgen05.mma(
          tcgen05.TMEMRef(
              undefs(i32),
              (m, n_collective),
              ir.F32Type.get(),
              tcgen05.tmem_default_layout(packing=1),
          ),
          a,
          mgpu_utils.memref_transpose(tiled_ref((n, k)), (1, 0, 3, 2)),
          a_swizzle=swizzle,
          b_swizzle=swizzle,
          a_scale=scale_ref(m) if scaled else None,
          b_scale=scale_ref(n_collective) if scaled else None,
          collective=collective,
      )
    self.assertTrue(self.module.operation.verify())

    instr_ks = []
    for op in self.find_ops(llvm.InlineAsmOp):
      if "tcgen05.mma" in op.asm_string.value:
        idesc = op.operands[3].owner.literal_value & 0xFFFFFFFF
        if scaled:
          # Bits 3 (upper) and 31 (lower) of the instruction descriptor encode K.
          k_encoding = ((idesc >> 3) & 1) << 1 | (idesc >> 31) & 1
        else:
          # Bit 29 of the instruction descriptor encodes K.
          k_encoding = (idesc >> 29) & 1
        instr_ks.append({0: 32, 1: 64}[k_encoding])
    self.assertEqual(instr_ks, [64] * (k // 64))

  def test_tcgen05_mma_smem_descriptor_version(self):
    i32 = ir.IntegerType.get_signless(32)
    self.module.operation.attributes["mosaic_gpu.arch_major"] = (
        ir.IntegerAttr.get(i32, 10)
    )
    self.module.operation.attributes["mosaic_gpu.arch_minor"] = (
        ir.IntegerAttr.get(i32, 0)
    )
    m = n = 128
    k = 64
    with self.kernel():
      f16 = ir.F16Type.get()
      smem = mgpu_utils.smem()
      tiled_ty = ir.MemRefType.get((m // 8, 1, 8, k), f16, memory_space=smem)
      a, b = undefs(tiled_ty, tiled_ty)
      tcgen05.mma(
          tcgen05.TMEMRef(
              undefs(i32),
              (m, n),
              ir.F32Type.get(),
              tcgen05.tmem_default_layout(packing=1),
          ),
          a,
          mgpu_utils.memref_transpose(b, (1, 0, 3, 2)),
          a_swizzle=128,
          b_swizzle=128,
      )
    self.assertTrue(self.module.operation.verify())

    # Bits 46-48 of a tcgen05 shared memory descriptor hold the constant 0b001.
    mma_ops = [
        op
        for op in self.find_ops(llvm.InlineAsmOp)
        if "tcgen05.mma" in op.asm_string.value
    ]
    self.assertNotEmpty(mma_ops)
    for op in mma_ops:
      desc_high_words = re.findall(
          r"mov\.b64 ([ab])_desc, \{\1_desc_low, (\d+)\};",
          op.asm_string.value,
      )
      self.assertCountEqual([name for name, _ in desc_high_words], ("a", "b"))
      for _, high_word in desc_high_words:
        self.assertEqual((int(high_word) >> (46 - 32)) & 0b111, 0b001)

  @parameterized.named_parameters(
      (
          "scales",
          (1, 1, 32, 16),
          (128, 4),
          ir.Float8E8M0FNUType.get,
          tcgen05.scales_layout,
          tcgen05.async_copy_scales_smem_to_tmem,
          {},
      ),
      (
          "b_scales_m64_collective",
          (1, 1, 64, 16),
          (256, 4),
          ir.Float8E8M0FNUType.get,
          tcgen05.b_scales_m64_collective_layout,
          tcgen05.async_copy_scales_smem_to_tmem,
          {"collective": True},
      ),
      (
          "sparse_metadata",
          (1, 1, 128, 64),
          (128, 64),
          lambda: ir.IntegerType.get_signless(2),
          tcgen05.sparse_meta_layout,
          tcgen05.async_copy_sparse_metadata_smem_to_tmem,
          {},
      ),
      (
          "operand",
          (16, 1, 8, 64),
          (128, 64),
          ir.F16Type.get,
          lambda: tcgen05.tmem_default_layout(packing=2),
          tcgen05.async_copy_smem_to_tmem,
          {"swizzle": 128},
      ),
  )
  def test_tcgen05_cp_smem_descriptor_version(
      self, smem_shape, tmem_shape, dtype_fn, layout_fn, copy_fn, kwargs
  ):
    i32 = ir.IntegerType.get_signless(32)
    self.module.operation.attributes["mosaic_gpu.arch_major"] = (
        ir.IntegerAttr.get(i32, 10)
    )
    self.module.operation.attributes["mosaic_gpu.arch_minor"] = (
        ir.IntegerAttr.get(i32, 0)
    )
    with self.kernel():
      dtype = dtype_fn()
      smem_ref = undefs(
          ir.MemRefType.get(smem_shape, dtype, memory_space=mgpu_utils.smem())
      )
      tmem_ref = tcgen05.TMEMRef(undefs(i32), tmem_shape, dtype, layout_fn())
      copy_fn(smem_ref, tmem_ref, **kwargs)
    self.assertTrue(self.module.operation.verify())

    # Bits 46-48 of a tcgen05 shared memory descriptor hold the constant 0b001.
    cp_ops = [
        op
        for op in self.find_ops(llvm.InlineAsmOp)
        if "tcgen05.cp" in op.asm_string.value
    ]
    self.assertNotEmpty(cp_ops)
    for op in cp_ops:
      desc_op = op.operands[1].owner
      self.assertIsInstance(desc_op, llvm.OrOp)
      desc_const = desc_op.rhs.owner
      self.assertIsInstance(desc_const, arith.ConstantOp)
      self.assertEqual((desc_const.literal_value >> 46) & 0b111, 0b001)

  @parameterized.parameters(
      ("EvictNormal", "evict_normal"),
      ("EvictFirst", "evict_first"),
      ("EvictLast", "evict_last"),
  )
  def test_async_load_op_l2_cache_hint_lowering_contiguous(
      self, hint_name, hint_str
  ):
    # TODO(jianmingt): Remove once minimum jaxlib version is >= 0.12.2.
    if not hasattr(mgpu.dialect, "L2CacheHint"):
      self.skipTest("Test requires jaxlib >= 0.12.2")
    hint_enum = getattr(mgpu.dialect.L2CacheHint, hint_name)
    i32 = ir.IntegerType.get_signless(32)
    shape = (64,)
    with self.kernel() as launch_ctx:
      source = undefs(ir.MemRefType.get(shape, ir.F32Type.get()))
      source.owner.attributes[launch_context.ORIGINAL_KERNEL_ARG_ATTR] = (
          ir.UnitAttr.get()
      )
      smem_ty = ir.MemRefType.get(
          shape, ir.F32Type.get(), memory_space=mgpu_utils.smem()
      )
      destination = mgpu.dialect.slice_smem(smem_ty, 0)
      empty_transforms = ir.ArrayAttr.get([ir.ArrayAttr.get([])])
      destination.owner.attributes["out_transforms"] = empty_transforms
      barrier = undefs(
          ir.MemRefType.get(
              [], mgpu.dialect.BarrierType.get(), memory_space=mgpu_utils.smem()
          )
      )
      zero = arith.constant(i32, 0)
      load_op = mgpu.dialect.AsyncLoadOp(
          source,
          destination,
          [zero],
          slice_lengths=list(shape),
          barrier=barrier,
          collective=ir.ArrayAttr.get([]),
          oob_fill_mode=ir.IntegerAttr.get(
              i32, mgpu.dialect.OOBFillMode.kPromiseInBounds
          ),
          l2_cache_hint=hint_enum,
      )
      load_op.attributes["in_transforms"] = empty_transforms

    self.assertTrue(self.module.operation.verify())
    mgpu.lower_mgpu_dialect(self.module, launch_ctx)
    self.assertTrue(self.module.operation.verify())

    asm_strings = [op.asm_string.value for op in self.find_ops(llvm.InlineAsmOp)]
    if hint_str == "evict_normal":
      self.assertFalse(any("createpolicy" in s for s in asm_strings), asm_strings)
      self.assertFalse(any("L2::cache_hint" in s for s in asm_strings), asm_strings)
      self.assertTrue(
          any(
              "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [$0]"
              in s
              for s in asm_strings
          ),
          asm_strings,
      )
    else:
      self.assertTrue(
          any(
              f"createpolicy.fractional.L2::{hint_str}.b64 $0;" in s
              for s in asm_strings
          ),
          asm_strings,
      )
      self.assertTrue(
          any(
              "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes"
              ".L2::cache_hint"
              in s
              for s in asm_strings
          ),
          asm_strings,
      )

  @parameterized.parameters(
      ("EvictNormal", "evict_normal"),
      ("EvictFirst", "evict_first"),
      ("EvictLast", "evict_last"),
  )
  def test_async_load_op_l2_cache_hint_lowering_tiled(
      self, hint_name, hint_str
  ):
    # TODO(jianmingt): Remove once minimum jaxlib version is >= 0.12.2.
    if not hasattr(mgpu.dialect, "L2CacheHint"):
      self.skipTest("Test requires jaxlib >= 0.12.2")
    hint_enum = getattr(mgpu.dialect.L2CacheHint, hint_name)
    i32 = ir.IntegerType.get_signless(32)
    shape = (64, 64)
    with self.kernel() as launch_ctx:
      source = undefs(ir.MemRefType.get(shape, ir.F32Type.get()))
      source.owner.attributes[launch_context.ORIGINAL_KERNEL_ARG_ATTR] = (
          ir.UnitAttr.get()
      )
      smem_ty = ir.MemRefType.get(
          shape, ir.F32Type.get(), memory_space=mgpu_utils.smem()
      )
      destination = mgpu.dialect.slice_smem(smem_ty, 0)
      empty_transforms = ir.ArrayAttr.get([ir.ArrayAttr.get([])])
      destination.owner.attributes["out_transforms"] = empty_transforms
      barrier = undefs(
          ir.MemRefType.get(
              [], mgpu.dialect.BarrierType.get(), memory_space=mgpu_utils.smem()
          )
      )
      zero = arith.constant(i32, 0)
      load_op = mgpu.dialect.AsyncLoadOp(
          source,
          destination,
          [zero, zero],
          slice_lengths=list(shape),
          barrier=barrier,
          collective=ir.ArrayAttr.get([]),
          oob_fill_mode=ir.IntegerAttr.get(
              i32, mgpu.dialect.OOBFillMode.kZeros
          ),
          l2_cache_hint=hint_enum,
      )
      load_op.attributes["in_transforms"] = empty_transforms

    self.assertTrue(self.module.operation.verify())
    mgpu.lower_mgpu_dialect(self.module, launch_ctx)
    self.assertTrue(self.module.operation.verify())

    asm_strings = [op.asm_string.value for op in self.find_ops(llvm.InlineAsmOp)]
    if hint_str == "evict_normal":
      self.assertFalse(any("createpolicy" in s for s in asm_strings), asm_strings)
      self.assertFalse(any("L2::cache_hint" in s for s in asm_strings), asm_strings)
      self.assertTrue(
          any(
              "cp.async.bulk.tensor.2d.shared::cta.global"
              ".mbarrier::complete_tx::bytes [$0]"
              in s
              for s in asm_strings
          ),
          asm_strings,
      )
    else:
      self.assertTrue(
          any(
              f"createpolicy.fractional.L2::{hint_str}.b64 $0;" in s
              for s in asm_strings
          ),
          asm_strings,
      )
      self.assertTrue(
          any(
              "cp.async.bulk.tensor.2d.shared::cta.global"
              ".mbarrier::complete_tx::bytes.L2::cache_hint"
              in s
              for s in asm_strings
          ),
          asm_strings,
      )

  def test_async_load_op_l2_cache_hint_lowering_multicast(self):
    # TODO(jianmingt): Remove once minimum jaxlib version is >= 0.12.2.
    if not hasattr(mgpu.dialect, "L2CacheHint"):
      self.skipTest("Test requires jaxlib >= 0.12.2")
    i32 = ir.IntegerType.get_signless(32)
    shape = (64, 64)
    with self.kernel(cluster_size=(2, 1, 1)) as launch_ctx:
      source = undefs(ir.MemRefType.get(shape, ir.F32Type.get()))
      source.owner.attributes[launch_context.ORIGINAL_KERNEL_ARG_ATTR] = (
          ir.UnitAttr.get()
      )
      smem_ty = ir.MemRefType.get(
          shape, ir.F32Type.get(), memory_space=mgpu_utils.smem()
      )
      destination = mgpu.dialect.slice_smem(smem_ty, 0)
      empty_transforms = ir.ArrayAttr.get([ir.ArrayAttr.get([])])
      destination.owner.attributes["out_transforms"] = empty_transforms
      barrier = undefs(
          ir.MemRefType.get(
              [], mgpu.dialect.BarrierType.get(), memory_space=mgpu_utils.smem()
          )
      )
      zero = arith.constant(i32, 0)
      load_op = mgpu.dialect.AsyncLoadOp(
          source,
          destination,
          [zero, zero],
          slice_lengths=list(shape),
          barrier=barrier,
          collective=ir.ArrayAttr.get(
              [ir.IntegerAttr.get(i32, int(gpu.Dimension.x))]
          ),
          oob_fill_mode=ir.IntegerAttr.get(
              i32, mgpu.dialect.OOBFillMode.kZeros
          ),
          l2_cache_hint=mgpu.dialect.L2CacheHint.EvictLast,
      )
      load_op.attributes["in_transforms"] = empty_transforms

    self.assertTrue(self.module.operation.verify())
    mgpu.lower_mgpu_dialect(self.module, launch_ctx)
    self.assertTrue(self.module.operation.verify())

    asm_strings = [op.asm_string.value for op in self.find_ops(llvm.InlineAsmOp)]
    self.assertTrue(
        any(
            "createpolicy.fractional.L2::evict_last.b64 $0;" in s
            for s in asm_strings
        ),
        asm_strings,
    )
    self.assertTrue(
        any(
            "cp.async.bulk.tensor.2d.shared::cluster.global"
            ".mbarrier::complete_tx::bytes.multicast::cluster.L2::cache_hint"
            in s
            for s in asm_strings
        ),
        asm_strings,
    )

  @parameterized.parameters(
      (
          "partitioned",
          (2, 1, 1),
          "EvictFirst",
          "evict_first",
          "cp.async.bulk.tensor.2d.shared::cta.global.tile"
          ".mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint",
      ),
      (
          "replicated",
          (2, 1, 1),
          "EvictLast",
          "evict_last",
          "cp.async.bulk.tensor.2d.shared::cluster.global.tile"
          ".mbarrier::complete_tx::bytes.multicast::cluster.cta_group::2"
          ".L2::cache_hint",
      ),
      (
          "replicated",
          (2, 2, 1),
          "EvictNormal",
          "evict_normal",
          "cp.async.bulk.tensor.2d.shared::cluster.global.tile"
          ".mbarrier::complete_tx::bytes.multicast::cluster.cta_group::2\n",
      ),
  )
  def test_async_load_op_l2_cache_hint_lowering_leader_tracked(
      self, mode, cluster_size, hint_name, hint_str, expected_ptx
  ):
    # TODO(jianmingt): Remove once minimum jaxlib version is >= 0.12.2.
    if not hasattr(mgpu.dialect, "L2CacheHint"):
      self.skipTest("Test requires jaxlib >= 0.12.2")
    hint_enum = getattr(mgpu.dialect.L2CacheHint, hint_name)
    i32 = ir.IntegerType.get_signless(32)
    self.module.operation.attributes["mosaic_gpu.arch_major"] = (
        ir.IntegerAttr.get(i32, 10)
    )
    gmem_shape = (64, 64)
    if mode == "partitioned":
      smem_shape = (32, 64)
      leader_tracked = mgpu.dialect.CopyPartitionedAttr.get(0)
    else:
      smem_shape = (64, 64)
      leader_tracked = mgpu.dialect.CopyReplicatedAttr.get()
    with self.kernel(cluster_size=cluster_size) as launch_ctx:
      source = undefs(ir.MemRefType.get(gmem_shape, ir.F32Type.get()))
      source.owner.attributes[launch_context.ORIGINAL_KERNEL_ARG_ATTR] = (
          ir.UnitAttr.get()
      )
      smem_ty = ir.MemRefType.get(
          smem_shape, ir.F32Type.get(), memory_space=mgpu_utils.smem()
      )
      destination = mgpu.dialect.slice_smem(smem_ty, 0)
      empty_transforms = ir.ArrayAttr.get([ir.ArrayAttr.get([])])
      destination.owner.attributes["out_transforms"] = empty_transforms
      barrier = undefs(
          ir.MemRefType.get(
              [], mgpu.dialect.BarrierType.get(), memory_space=mgpu_utils.smem()
          )
      )
      zero = arith.constant(i32, 0)
      load_op = mgpu.dialect.AsyncLoadOp(
          source,
          destination,
          [zero, zero],
          slice_lengths=list(gmem_shape),
          barrier=barrier,
          collective=ir.ArrayAttr.get(
              [ir.IntegerAttr.get(i32, int(gpu.Dimension.x))]
          ),
          leader_tracked=leader_tracked,
          oob_fill_mode=ir.IntegerAttr.get(
              i32, mgpu.dialect.OOBFillMode.kZeros
          ),
          l2_cache_hint=hint_enum,
      )
      load_op.attributes["in_transforms"] = empty_transforms

    self.assertTrue(self.module.operation.verify())
    mgpu.lower_mgpu_dialect(self.module, launch_ctx)
    self.assertTrue(self.module.operation.verify())

    asm_strings = [op.asm_string.value for op in self.find_ops(llvm.InlineAsmOp)]
    if hint_str == "evict_normal":
      self.assertFalse(any("createpolicy" in s for s in asm_strings), asm_strings)
      self.assertFalse(any("L2::cache_hint" in s for s in asm_strings), asm_strings)
    else:
      self.assertTrue(
          any(
              f"createpolicy.fractional.L2::{hint_str}.b64 $0;" in s
              for s in asm_strings
          ),
          asm_strings,
      )
    self.assertTrue(
        any(expected_ptx in s for s in asm_strings),
        asm_strings,
    )
    if cluster_size == (2, 2, 1):
      self.assertTrue(
          any("%cluster_ctarank" in s for s in asm_strings),
          asm_strings,
      )


class SerializationTest(MosaicGpuTest):

  def test_mbarrier_test_wait_serde(self):
    # Parse the `OpaqueAttr` before registering `nvvm` (matching
    # `custom_call.cc`, where the module is parsed before `nvvm` is loaded) so
    # `nvvm_attrs_upgrade` exercises `MakeNvvmProperty("mbarrier_phase", ...)`
    # without calling `ir.OpaqueAttr.get`, which leaks a `Py_buffer` in MLIR's
    # Python bindings under LeakSanitizer.
    ctx = ir.Context()
    ctx.allow_unregistered_dialects = True
    opaque_phase = ir.OpaqueAttr(
        ir.Attribute.parse("#nvvm.mbarrier_phase<none>", ctx)
    )
    self.assertEqual(opaque_phase.dialect_namespace, "nvvm")
    self.assertEqual(opaque_phase.data, b"mbarrier_phase<none>")
    ctx.append_dialect_registry(mlir_interpreter.upstream_dialects)
    ctx.load_all_available_dialects()
    mgpu.dialect.register_dialect(ctx)

    module = ir.Module.parse(
        """
        func.func @test(%addr: !llvm.ptr<3>, %phase: i32) -> i1 {
          %0 = nvvm.mbarrier.test.wait %addr, %phase : !llvm.ptr<3>, i32 -> i1
          return %0 : i1
        }
        """,
        ctx,
    )
    pm = mlir_interpreter.passmanager.PassManager.parse(
        "builtin.module(mosaic_gpu-serde{serialize=true})",
        ctx,
    )
    pm.run(module.operation)

    wait_op = module.body.operations[0].regions[0].blocks[0].operations[0]
    wait_op.attributes["mbarrierPhase"] = opaque_phase
    pm = mlir_interpreter.passmanager.PassManager.parse(
        "builtin.module(mosaic_gpu-serde{serialize=false})",
        ctx,
    )
    pm.run(module.operation)
    module.operation.verify()

    pm = mlir_interpreter.passmanager.PassManager.parse(
        "builtin.module(mosaic_gpu-serde{serialize=true target-version=9})",
        ctx,
    )
    pm.run(module.operation)
    self.assertNotIn("mbarrierPhase", str(module))
    pm = mlir_interpreter.passmanager.PassManager.parse(
        "builtin.module(mosaic_gpu-serde{serialize=false})",
        ctx,
    )
    pm.run(module.operation)
    module.operation.verify()


if hp is not None:
  @hps.composite
  def shape_and_tiling(draw):
    rank = draw(hps.integers(2, 8))
    tiling_rank = draw(hps.integers(1, rank))
    shape = tuple(
        draw(hps.sampled_from([32, 64, 128, 256, 512])) for _ in range(rank)
    )
    tiling = tuple(
        draw(hps.sampled_from([4, 8, 16, 32])) for _ in range(tiling_rank)
    )
    return shape, tiling

  class HypothesisTest(MosaicGpuTest):

    def test_transform_type_tiles_contiguous_type_correctly(self):
      @hp.given(shape_and_tiling())
      def run(args):
        shape, tiling = args
        i32 = ir.IntegerType.get_signless(32)
        strides = mgpu_utils.get_contiguous_strides(shape)
        ref_ty = ir.MemRefType.get(
            shape, i32, memory_space=mgpu_utils.smem(),
            layout=ir.StridedLayoutAttr.get(0, strides))
        tiled_type = lowering.transform_type(ref_ty, (launch_context.TileTransform(tiling),))
        expected_shape = (
            *shape[:-len(tiling)],
            *[s // t for s, t in zip(shape[-len(tiling):], tiling)],
            *tiling
        )
        expected_strides = mgpu_utils.get_contiguous_strides(expected_shape)
        strides, offset = tiled_type.get_strides_and_offset()

        self.assertEqual(tuple(tiled_type.shape), expected_shape)
        self.assertEqual(offset, 0)
        self.assertEqual(tuple(strides), tuple(expected_strides))
      run()


if __name__ == "__main__":
  parameterized.absltest.main(testLoader=jtu.JaxTestLoader())
