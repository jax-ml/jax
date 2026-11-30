# Copyright 2025 The JAX Authors. All Rights Reserved.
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

from __future__ import annotations

from collections.abc import Iterator
import contextlib
import dataclasses
import math
from typing import Any, Literal, cast, overload

from jaxlib.mlir import ir
from jaxlib.mlir.dialects import arith
from jaxlib.mlir.dialects import llvm
from jaxlib.mlir.dialects import memref
from jaxlib.mlir.dialects import vector
import numpy as np

from . import fragmented_array as fa
from . import mma_utils
from . import utils
from .launch_context import LaunchContext


TMEM_ROWS = 128
TMEM_MAX_COLS = 512
# On sm_107f, TMEM has 576 columns per CTA. However, the columns past
# `TMEM_MAX_COLS` can only be used through an exclusive allocation
# (`tcgen05.alloc.exclusive`), which must be the only TMEM allocation that
# exists at any point in time.
TMEM_EXCLUSIVE_MAX_COLS = 576
TCGEN05_SMEM_DESCRIPTOR_BIT = 1 << 46
LAYOUT = fa.TCGEN05_LAYOUT
TRANSPOSED_LAYOUT = fa.TCGEN05_TRANSPOSED_LAYOUT
ROW_LAYOUT = fa.TCGEN05_ROW_LAYOUT
COL_LAYOUT = fa.TCGEN05_COL_LAYOUT
TMEM_NATIVE_LAYOUT = fa.TMEM_NATIVE_LAYOUT


def create_instr_descriptor(
    m: int,
    n: int,
    k: int,
    acc_dtype,
    a_dtype,
    b_dtype,
    transpose_a: bool = False,
    transpose_b: bool = False,
    sparsity_selector: int | None = None,
) -> ir.Value:
  f16 = ir.F16Type.get()
  f32 = ir.F32Type.get()
  i32 = ir.IntegerType.get_signless(32)

  desc = 0
  if sparsity_selector is not None:
    assert 0 <= sparsity_selector < 3
    desc |= sparsity_selector
    desc |= 1 << 2  # Enable sparsity
  if acc_dtype == f16:
    d_type_val = 0
  elif acc_dtype == f32:
    d_type_val = 1
  elif acc_dtype == i32:
    d_type_val = 2
  else:
    raise NotImplementedError(f"Unsupported accumulator dtype: {acc_dtype}")
  desc |= (d_type_val << 4)  # D type, bits 4-5
  # Bit 6 is reserved
  def get_input_encoding(ty):
    if ty == f16:
      assert acc_dtype in {f16, f32}
      return 0
    elif ty == ir.BF16Type.get():
      assert acc_dtype == f32
      return 1
    elif ty == ir.FloatTF32Type.get():
      assert acc_dtype == f32
      return 2
    elif ty == ir.Float8E4M3FNType.get():
      assert acc_dtype in {f16, f32}
      return 0
    elif ty == ir.Float8E5M2Type.get():
      assert acc_dtype in {f16, f32}
      return 1
    elif ty == ir.IntegerType.get_signless(8):  # Only s8 for now.
      assert acc_dtype == i32
      return 1
    else:
      raise NotImplementedError(f"Unsupported input dtype: {ty}")
  a_type_val = get_input_encoding(a_dtype)
  b_type_val = get_input_encoding(b_dtype)
  desc |= (a_type_val << 7)   # A dtype, bits 7-9
  desc |= (b_type_val << 10)  # B dtype, bits 10-12
  # We ignore negate bits 13-14
  desc |= transpose_a << 15  # Transpose A
  desc |= transpose_b << 16  # Transpose B
  if n % 8 or n > 256:
    raise ValueError(f"N must be a multiple of 8 and <= 256, got: {n}")
  desc |= (n >> 3) << 17  # N, bits 17-22
  # Bit 23 is reserved
  if m % 16 or m > 256:
    raise ValueError(f"M must be a multiple of 16 and <= 256, got: {m}")
  desc |= (m >> 4) << 24  # M >> 4, bits 24-28
  # Bit 29 encodes the K dimension for dense .kind::f8f6f4: zero means K=32 and
  # one means K=64 (sm_107f).
  is_f8 = isinstance(a_dtype, (ir.Float8E5M2Type, ir.Float8E4M3FNType))
  if is_f8 and sparsity_selector is None:
    assert isinstance(b_dtype, (ir.Float8E5M2Type, ir.Float8E4M3FNType))
    desc |= {32: 0, 64: 1}[k] << 29
  # We ignore max shift under .ws, bits 30-31
  return arith.constant(ir.IntegerType.get_signless(32), desc)


def _mxf4_sparsity_version() -> int:
  """Sparsity version for .kind::mxf4{,nvf4}.

  This needs to be set in the descriptor and encodes the sparsity granularity.
  """
  arch = utils.get_arch()
  assert arch.major in {10, 11}, arch
  return int(arch == utils.RUBIN)


def sparse_group_elems(element_type: ir.Type) -> int:
  """The number of A elements described by one pair of metadata entries."""
  assert utils.bitwidth(element_type) != 32, "tf32 support not implemented"
  if utils.bitwidth(element_type) != 4:
    return 4
  return 4 if _mxf4_sparsity_version() == 1 else 8


def _create_scaled_instr_descriptor(
    m: int,
    n: int,
    k: int,
    a_type: ir.Type,
    b_type: ir.Type,
    a_scale_idx: int,
    b_scale_idx: int,
    transpose_a: bool,
    transpose_b: bool,
    scale_type: ir.Type,
    sparse: bool = False,
    a_scale_128_lane: bool = False,
) -> ir.Value:
  arch = utils.get_arch()
  is_sm107f = arch.major == 10 and arch.minor >= 7
  if a_scale_128_lane and not is_sm107f:
    raise ValueError(
        "TMEM row-per-lane A scales layout supported only for sm107f."
    )
  # Use .kind::mxf4 and .kind::mxf4nvf4 encoding for 4-bit types.
  is_fp4 = utils.bitwidth(a_type) == 4 and utils.bitwidth(b_type) == 4
  if not is_fp4 and (
      utils.bitwidth(a_type) == 4 or utils.bitwidth(b_type) == 4
  ):
    raise NotImplementedError(
        f"Mixed 4-bit types not supported: {a_type}, {b_type}"
    )

  def get_input_encoding(ty: ir.Type) -> int:
    if ty == ir.Float8E4M3FNType.get():
      return 0
    if ty == ir.Float8E5M2Type.get() or ty == ir.Float4E2M1FNType.get():
      return 1
    raise NotImplementedError(f"Unsupported input dtype: {ty}")

  desc = 0
  # Bits 0, 1 are reserved and must be 0
  desc |= sparse << 2  # Sparsity, bit 2
  # Bit 3 is the upper bit of the encoded K dimension (set below with bit 31).
  assert 0 <= b_scale_idx < 4
  desc |= b_scale_idx << 4  # B scale factor data ID, bits 4-5
  # Bit 6 is reserved
  desc |= get_input_encoding(a_type) << 7  # A dtype, bits 7-9
  desc |= get_input_encoding(b_type) << 10  # B dtype, bits 10-12 or 10-11
  assert not is_fp4 or (desc >> 11) == 0
  if is_fp4 and sparse:
    sparsity_version = _mxf4_sparsity_version()
    assert sparsity_version in {0, 1}
    desc |= sparsity_version << 12  # Sparsity version, bit 12
  # We ignore negate bits 13-14
  desc |= transpose_a << 15  # Transpose A
  desc |= transpose_b << 16  # Transpose B
  if n % 8 or n > 256:
    raise ValueError(f"N must be a multiple of 8 and <= 256, got: {n}")
  desc |= (n >> 3) << 17  # N, bits 17-22
  if scale_type == ir.Float8E8M0FNUType.get():
    scale_encoding = 1
  elif scale_type == ir.Float8E4M3FNType.get():
    scale_encoding = 0
  elif scale_type == ir.Float8E5M3FNUType.get():
    scale_encoding = 2
  else:
    raise NotImplementedError(f"Unsupported scale type: {scale_type}")
  desc |= scale_encoding << 23  # Scale matrix type
  desc |= a_scale_128_lane << 26  # Matrix A scale factor layout
  # Bits 24-25 are reserved.
  # See: docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-instuction-desc-kind-mxf8f6f4
  if m not in (128, 256):
    raise ValueError(f"M must be 128 or 256, got: {m}")
  desc |= (m >> 7) << 27  # M >> 7, bits 27-28
  assert 0 <= a_scale_idx < 4
  desc |= a_scale_idx << 29  # A scale factor data ID, bits 29-30
  # K is encoded as a 2-bit value, with bit 3 as the upper bit and bit 31 as
  # the lower bit:
  # - .kind::mxf4 and .kind::mxf4nvf4: 0 is dense K=64 / sparse K=128, 1 is
  #   dense K=96 (sm_103a and sm_107a) and 2 is dense K=128 (sm_107f).
  # - .kind::mxf8f6f4: 0 is dense K=32 / sparse K=64 and 1 is dense K=64
  #   (sm_107f).
  # We only issue sparse instructions with encoding 0.
  if not sparse:
    k_encoding = ({64: 0, 96: 1, 128: 2} if is_fp4 else {32: 0, 64: 1})[k]
    desc |= (k_encoding >> 1) << 3
    desc |= (k_encoding & 1) << 31
  return arith.constant(ir.IntegerType.get_signless(32), desc)


def mma(
    d: TMEMRef,
    a: ir.Value | TMEMRef,
    b: ir.Value,
    *,
    a_swizzle: int = 128,
    b_swizzle: int = 128,
    a_scale: TMEMRef | None = None,
    b_scale: TMEMRef | None = None,
    a_sparse_metadata: TMEMRef | None = None,
    accumulate: ir.Value | bool = True,
    collective: bool = False,
) -> None:
  if a_swizzle == 16 or b_swizzle == 16:
    raise NotImplementedError("No swizzle is not supported")
  i8 = ir.IntegerType.get_signless(8)
  i32 = ir.IntegerType.get_signless(32)
  if isinstance(accumulate, bool):
    accumulate = arith.constant(ir.IntegerType.get_signless(1), accumulate)
  num_cta = 2 if collective else 1
  if (is_scaled := a_scale is not None) != (b_scale is not None):
    raise ValueError("Either none or both scales should be provided")
  is_sparse = a_sparse_metadata is not None
  if is_scaled and is_sparse:
    if isinstance(a, TMEMRef):
      raise NotImplementedError(
          "A in TMEM unsupported for block-scaled sparse matmuls"
      )

  # Step 1. Establish the shape and element type of the operation.
  if not isinstance(b.type, ir.MemRefType):
    raise ValueError(f"B must be a memref, got: {b.type}")
  (k, n), b_element_type = mma_utils.tiled_memref_shape(b)
  if isinstance(a, TMEMRef):
    m, k2 = a.shape
    a_element_type = a.dtype
    if m != 128:
      raise NotImplementedError(f"Only M=128 is supported for MMA with A in TMEM, but got M={m}")
    # Watch out: this layout must be consistent with D's layout (up to packing).
    expected_packing = 32 // utils.bitwidth(a_element_type)
    expected_layout = _infer_tmem_layout(
        a.shape, collective, packing=expected_packing
    )
    if a.layout != expected_layout:
      raise ValueError(
          f"A layout mismatch: expected {expected_layout}, got {a.layout}"
      )
  else:
    if not isinstance(a.type, ir.MemRefType):
      raise ValueError(f"A must be a memref, got {a.type}")
    (m, k2), a_element_type = mma_utils.tiled_memref_shape(a)
  if is_sparse:
    k2 *= 2
  if k != k2:
    raise ValueError(
        "MMA requires A and B to have the same contraction dimension (K),"
        f" got: {k2} and {k}"
    )

  is_fp8 = lambda ty: isinstance(ty, (ir.Float8E5M2Type, ir.Float8E4M3FNType))
  if a_element_type != b_element_type and not (
      is_fp8(a_element_type) and is_fp8(b_element_type)
  ):
    raise ValueError(
        "MMA requires A and B to have the same element type, except that "
        "FP8 types (f8E4M3FN and f8E5M2) may be mixed; got: "
        f"{a_element_type} and {b_element_type}"
    )
  if d.shape != (m, n * num_cta):
    raise ValueError(
        f"Accumulator shape mismatch: expected {(m, n * num_cta)}, got {d.shape}"
    )
  if m == 128:
    if d.layout != (expected_d_layout := tmem_default_layout(packing=1)):
      raise ValueError(
          f"Accumulator layout mismatch: expected {expected_d_layout}, got {d.layout}"
      )
    n_lane_groups = 1
  elif m == 64:
    if is_scaled and not collective:
      raise NotImplementedError("MMA with block scaling is not supported for 1CTA M=64")
    if is_sparse:
      raise NotImplementedError("Sparse MMA not supported for M=64")
    # Watch out: this layout must be consistent with A's layout (up to packing).
    # 2CTA M=128 instruction uses a different TMEM layout than 1CTA M=64.
    expected_d_layout = _infer_tmem_layout(d.shape, collective, packing=1)
    if d.layout != expected_d_layout:
      raise ValueError(
          f"Accumulator layout mismatch: expected {expected_d_layout}, got {d.layout}"
      )
    if collective:
      n_lane_groups = 1
    else:
      n_lane_groups = 2
      # We can't split N into groups if we would partition it below the tile size.
      # TODO: We only need to check this if N is the minormost dim in B.
      if 8 * b_swizzle // utils.bitwidth(a_element_type) > n // n_lane_groups:
        raise ValueError(
            f"Swizzle={b_swizzle} is too big for MMA with M=64. Try"
            " lowering it."
        )
  else:
    raise ValueError(f"Only M=128 and M=64 are supported for MMA, but got M={m}")
  f32 = ir.F32Type.get()
  f16 = ir.F16Type.get()
  s32 = ir.IntegerType.get_signless(32)
  elem_type_str = (
      f"{a_element_type}"
      if a_element_type == b_element_type
      else f"({a_element_type}, {b_element_type})"
  )
  if a_element_type == f32 or a_element_type == ir.BF16Type.get():
    if a_element_type == f32 and is_sparse:
      raise NotImplementedError("Sparse MMA unsupported for f32")
    if is_scaled:
      raise ValueError(
          f"MMA with element type {elem_type_str} does not support block scaling"
      )
    if d.dtype != f32:
      raise ValueError(
          f"MMA with element type {elem_type_str} only supports accumulators"
          f" of type f32, but got: {d.dtype}"
      )
  elif a_element_type == f16:
    if is_scaled:
      raise ValueError(
          f"MMA with element type {elem_type_str} does not support block scaling"
      )
    if d.dtype != f16 and d.dtype != f32:
      raise ValueError(
          f"MMA with element type {elem_type_str} only supports accumulators of"
          f" type f32 or f16, but got: {d.dtype}"
      )
  elif any(
      isinstance(a_element_type, t)
      for t in {ir.Float8E5M2Type, ir.Float8E4M3FNType}
  ):
    if d.dtype != f16 and d.dtype != f32:
      raise ValueError(
          f"MMA with element type {elem_type_str} only supports accumulators of"
          f" type f32 or f16, but got: {d.dtype}"
      )
    if is_scaled and d.dtype != f32:
      raise ValueError(
          f"Block-scaled MMA with element type {elem_type_str} only supports f32"
          f" accumulators, but got: {d.dtype}"
      )
  elif any(isinstance(a_element_type, t) for t in {ir.Float4E2M1FNType}):
    if not is_scaled:
      raise ValueError(
          f"MMA with element type {elem_type_str} only supports block scaling"
      )
    if d.dtype != f32:
      raise ValueError(
          f"Block-scaled MMA with element type {elem_type_str} only supports f32"
          f" accumulators, but got: {d.dtype}"
      )
  elif a_element_type == i8:
    if is_scaled:
      raise ValueError(
          f"MMA with element type {elem_type_str} does not support block scaling"
      )
    if d.dtype != s32:
      raise ValueError(
          "MMA with element type s8 only supports s32 accumulators, but got:"
          f" {d.dtype}"
      )
  else:
    raise NotImplementedError(f"Unsupported element type: {elem_type_str}")

  # Step 2. Decide on the instruction shapes we'll use.
  # The code below relies on a single instruction covering all of M: we have
  # already verified above that M is one of the supported instruction sizes.
  # K is covered by a sequence of instructions issued in `_do_mma`, while N may
  # be split into multiple instruction groups.
  assert m in (64, 128)
  # K must be a multiple of the swizzle (for both A and B).
  required_k_multiple = (
      8
      * max(a_swizzle * (1 + is_sparse), b_swizzle)
      // utils.bitwidth(a_element_type)
  )
  if is_sparse and required_k_multiple < 64:
    # This is a limitation of the implementation below. We could relax it if we
    # ever need to support k=32.
    required_k_multiple = 64
  scale_block: int | None = None
  if is_scaled:
    assert a_scale is not None
    if k % a_scale.shape[1] != 0:
      raise ValueError(
          f"K={k} is not divisible by A scale second dimension"
          f" {a_scale.shape[1]}"
      )
    scale_block = k // a_scale.shape[1]
    # Each TMEM scale column holds 4 scales.
    required_k_multiple = max(required_k_multiple, 4 * scale_block)  # pyrefly: ignore[unsupported-operation]
  required_multiple = (16 if collective else 8) * n_lane_groups
  mode_name = "2 CTA" if collective else "1 CTA"
  if d.dtype == s32:
    required_multiple *= 2
    mode_name += " integer"
  if n_lane_groups > 1:
    mode_name += f" with {n_lane_groups} lane groups"
  if n % required_multiple != 0:
    raise ValueError(
        f"In {mode_name} MMA, N must be a multiple of {required_multiple},"
        f" got N={n}"
    )
  if is_sparse:
    n_div = 32 if collective and a_element_type == i8 else 16
    if n % n_div != 0:
      raise NotImplementedError(
          f"N must be a multiple of {n_div} for sparse MMA, but got N={n}"
      )
  if is_scaled:
    n_div = 16 if collective else 8
    if n % n_div != 0:
      raise NotImplementedError(
          f"N must be a multiple of {n_div} for block-scaled MMA, but got N={n}"
      )
  if n > 256 and n.bit_count() != 1:
    raise NotImplementedError(f"The only supported N > 256, is 512, but got N={n}")
  # TODO: We could relax those constraints if we have multiple n_lane_groups,
  # since we will be unrolling the instructions anyway.
  if collective and n > 128:
    raise ValueError("Only N <= 128 are supported for collective MMA")
  elif n > 512:
    raise ValueError("Only N <= 512 are supported for MMA")
  n_group_elems = min(n // n_lane_groups, 256 // num_cta)
  if k % required_k_multiple:
    raise ValueError(f"K must be a multiple of {required_k_multiple}, got: {k}")
  if n % n_group_elems:
    raise ValueError(f"N must be a multiple of {n_group_elems}, got: {n}")
  n_groups = n // n_group_elems
  # On sm_100, the MMA truncates the mantissas of f32 operands to the 10 bits of
  # TF32 instead of rounding them. Callers that want round-to-nearest TF32
  # inputs must round the operands first, e.g. with `jax.lax.reduce_precision`.
  # TODO(apaszke): Require users to bitcast input refs to tf32 before MMA.
  mma_b_element_type = (
      ir.FloatTF32Type.get() if b_element_type == ir.F32Type.get() else b_element_type
  )
  mma_a_element_type = (
      ir.FloatTF32Type.get() if a_element_type == ir.F32Type.get() else a_element_type
  )

  # Check that the shapes and element types are correct for block scaling.
  scale_element_type = None
  a_scale_128_lane = False
  if is_scaled:
    assert a_scale is not None and b_scale is not None
    scale_element_type = a_scale.dtype
    if b_scale.dtype != scale_element_type:
      raise ValueError(
          f"B scale dtype mismatch: expected {scale_element_type} (same as A),"
          f" got {b_scale.dtype}"
      )
    assert scale_block is not None
    arch = utils.get_arch()
    base_scale_block = scale_block // (2 if is_sparse else 1)
    if isinstance(a_element_type, (ir.Float8E5M2Type, ir.Float8E4M3FNType)):
      if not isinstance(scale_element_type, ir.Float8E8M0FNUType):
        raise ValueError(
            "Scale element type mismatch: expected f8e8m0fnu, got"
            f" {scale_element_type}"
        )
      if base_scale_block != 32:
        expected = 64 if is_sparse else 32
        raise ValueError(
            f"Scale block size mismatch: expected {expected}, got"
            f" {scale_block}"
        )
    elif isinstance(a_element_type, ir.Float4E2M1FNType):
      if not isinstance(
          scale_element_type,
          (ir.Float8E8M0FNUType, ir.Float8E4M3FNType, ir.Float8E5M3FNUType),
      ):
        raise ValueError(
            "Scale element type mismatch: expected f8e8m0fnu, f8e4m3fn, or"
            f" f8e5m3fnu, got {scale_element_type}"
        )
      if isinstance(scale_element_type, ir.Float8E5M3FNUType) and not (
          arch.major == 10 and arch.minor >= 7
      ):
        raise ValueError(
            "E5M3FNU scale factors are only supported on sm_107f, got"
            f" sm_{arch.major}{arch.minor}."
        )
      if isinstance(scale_element_type, ir.Float8E4M3FNType) and not (
          arch.major == 10 and arch.minor >= 7
      ):
        allowed_base_blocks = (16,)
      else:
        allowed_base_blocks = (16, 32)
      if base_scale_block not in allowed_base_blocks:
        expected = " or ".join(
            str(b * (2 if is_sparse else 1)) for b in allowed_base_blocks
        )
        raise ValueError(
            f"Scale block size mismatch: expected {expected}, got"
            f" {scale_block}"
        )
    else:
      raise NotImplementedError(
          f"Unsupported element type for block scaling: {a_element_type}"
      )
    k_scales = k // scale_block
    if a_scale.shape != (TMEM_ROWS, k_scales):
      raise ValueError(
          f"A scale shape mismatch: expected ({TMEM_ROWS}, {k_scales}), got"
          f" {a_scale.shape}"
      )
    a_scale_128_lane = a_scale.layout == scales_128_lane_layout()
    if a_scale.layout != scales_layout() and not a_scale_128_lane:
      raise ValueError(f"A scale layout {a_scale.layout} is not supported")
    if a_scale_128_lane:
      if not (arch.major == 10 and arch.minor >= 7):
        raise ValueError(
            "128-lane A scale layout is only supported on sm_107f, got"
            f" sm_{arch.major}{arch.minor}."
        )
      # TODO(olechwierowicz): Lift this restriction once collective M=128 MMAs
      # with 128-lane A scales are tested.
      if collective and m == 64:
        raise NotImplementedError(
            "128-lane A scale layout is not supported for collective M=128 MMA."
        )
    if collective and m == 64:
      if b_scale.layout != b_scales_m64_collective_layout():
        raise ValueError(
            "Expected B scales to have a M=64 collective layout, got"
            f" {b_scale.layout}"
        )
    elif m == 128:
      if b_scale.layout != scales_layout():
        raise ValueError(
            f"Expected B scales to have a M=128 layout, got {b_scale.layout}"
        )
    else:
      raise AssertionError("Should not happen")
    if b_scale.shape[0] % 128 or b_scale.shape[0] < n * num_cta:
      raise ValueError(
          f"B scale shape[0] must be a multiple of 128 and >= N={n * num_cta},"
          f" got {b_scale.shape[0]}"
      )
    if b_scale.shape[1] != k_scales:
      raise ValueError(
          f"B scale shape mismatch: expected ({b_scale.shape[0]}, {k_scales}),"
          f" got {b_scale.shape}"
      )
  if is_sparse:
    # Each sparse group has 2 entries.
    expected_meta_k = k // sparse_group_elems(a_element_type) * 2
    if a_sparse_metadata.shape != (m, expected_meta_k):
      raise ValueError(
          f"A sparse metadata shape mismatch: expected {(m, expected_meta_k)},"
          f" got {a_sparse_metadata.shape}"
      )
    if a_sparse_metadata.dtype != ir.IntegerType.get_signless(2):
      raise ValueError(
          "A sparse metadata dtype mismatch: expected i2, got"
          f" {a_sparse_metadata.dtype}"
      )

  # Step 3. Compute the operand descriptors.
  if isinstance(a, TMEMRef):
    a_operand = a.address
    a_fastest = mma_utils.Dim.K
  else:
    a_operand = mma_utils.create_descriptor(
        a,
        swizzle=a_swizzle,
        mn_size=m,
        logical_k_major=False,
    )
    a_fastest = a_operand.fastest_dim
  b_desc = mma_utils.create_descriptor(
      b,
      swizzle=b_swizzle,
      mn_size=n_group_elems,
      logical_k_major=True,
  )

  if is_scaled and utils.bitwidth(mma_a_element_type) == 4:
    if a_fastest != mma_utils.Dim.K:
      raise ValueError(
          "4-bit block scaled MMA only supports K-fastest operands, but A is M-fastest"
      )
    if b_desc.fastest_dim != mma_utils.Dim.K:
      raise ValueError(
          "4-bit block scaled MMA only supports K-fastest operands, but B is N-fastest"
      )
  if isinstance(mma_a_element_type, ir.FloatTF32Type):
    # M- or N-fastest TF32 operands need the 128B swizzle with 32B atoms.
    if a_fastest != mma_utils.Dim.K:
      raise NotImplementedError(
          "MMA with f32 inputs only supports K-fastest operands, but A is"
          " M-fastest"
      )
    if b_desc.fastest_dim != mma_utils.Dim.K:
      raise NotImplementedError(
          "MMA with f32 inputs only supports K-fastest operands, but B is"
          " N-fastest"
      )
  if is_sparse and b_swizzle == 32 and b_desc.fastest_dim == mma_utils.Dim.K:
    raise NotImplementedError(
        "B tiling too small. Increase swizzle or transpose the input."
    )

  # Step 4. Issue the instructions.
  n_collective_group_elems = n_group_elems * num_cta
  n_col_groups = n_groups // n_lane_groups
  assert d.layout.base_tile_shape[0] % 4 == 0
  lanes_per_n_group = d.layout.base_tile_shape[0] // 4
  a_sparse_addr = a_sparse_metadata.address if is_sparse else None
  if is_scaled:
    assert isinstance(a_scale, TMEMRef) and isinstance(b_scale, TMEMRef)
    a_scale_addr = a_scale.address
    b_scale_addr = b_scale.address
    # B scales are padded when N is short, so it can't be derived from n_collective_group_elems.
    # Same for A scales when M is short.
    a_scale_m_stride = a_scale.layout.cols_in_shape((a_scale.shape[0], 4), bitwidth=8)
    b_scale_n_stride = b_scale.layout.cols_in_shape((b_scale.shape[0], 4), bitwidth=8)
  else:
    a_scale_addr = b_scale_addr = None
    a_scale_m_stride = b_scale_n_stride = None
  # By default, every instruction consumes 32B of A and B along K (twice as
  # many K elements if sparse).
  # TODO(allanrenucci): Support larger K values on newer hardware
  supported_instr_ks = {
      (1 + is_sparse) * 8 * 32 // utils.bitwidth(mma_a_element_type)
  }
  arch = utils.get_arch()
  # Dense 4-bit block-scaled MMA can issue larger steps than K=64 (32B).
  if (
      a_scale is not None and b_scale is not None
      and isinstance(mma_a_element_type, ir.Float4E2M1FNType)
      and not is_sparse
      # TODO(allanrenucci): Support A in TMEM if the hardware supports it.
      and not isinstance(a, TMEMRef)
      # The K decomposition in `_do_mma` assumes 128B swizzle atoms.
      and a_swizzle == b_swizzle == 128
      and b_scale.layout == scales_layout()
      # Because of how `scales_layout()` lays out scales in TMEM, larger steps
      # only work if B scales are padded along N to exactly 128 rows (for an
      # instruction N of at most 128) or 256 rows (otherwise).
      and b_scale.shape[0] == (256 if n_collective_group_elems > 128 else 128)
  ):
    if arch in (utils.Arch(10, 3), utils.RUBIN):
      supported_instr_ks.add(96)
    if arch.is_sm107f and collective and m == 128:
      supported_instr_ks.add(128)
  # On sm_107f, dense 8-bit floating-point MMA can issue K=64 (64B) steps in
  # addition to K=32 (32B) steps.
  if (
      isinstance(mma_a_element_type, (ir.Float8E5M2Type, ir.Float8E4M3FNType))
      and not is_sparse
      and arch.is_sm107f
      # K=64 is only available for full-M instructions.
      and m == 128
      # TODO(allanrenucci): Support A in TMEM if the hardware supports it.
      and not isinstance(a, TMEMRef)
      # A K=64 (64B) step must not cross a swizzle atom of a K-fastest operand.
      # TODO(allanrenucci): Relax this for M/N-fastest operands, whose K
      # dimension is tiled in 8-row atoms regardless of the swizzle.
      and a_swizzle >= 64 and b_swizzle >= 64
  ):
    supported_instr_ks.add(64)
  if is_sparse and n_groups != 1:
    raise NotImplementedError(
        "A sparse metadata address calculation for multiple tiles"
    )
  if is_scaled and n_groups != 1:
    raise NotImplementedError(
        "B scale address calculation for multiple N tiles"
    )
  for ni in range(n_groups):
    ni_lane_group, ni_col = divmod(ni, n_col_groups)
    d_offset = (
        ((ni_lane_group * lanes_per_n_group) << 16)
        + ni_col * n_collective_group_elems
    )
    _do_mma(
        arith.addi(d.address, arith.constant(i32, d_offset)),
        a_operand,
        b_desc,
        n_start=ni * n_group_elems,
        d_type=d.dtype,
        instr_m=m,
        instr_n=n_group_elems,
        k=k,
        collective=collective,
        a_scale_addr=a_scale_addr,
        b_scale_addr=b_scale_addr,
        a_scale_m_stride=a_scale_m_stride,
        b_scale_n_stride=b_scale_n_stride,
        a_sparse_addr=a_sparse_addr,
        accumulate=accumulate,
        a_element_type=mma_a_element_type,
        b_element_type=mma_b_element_type,
        scale_element_type=scale_element_type,
        scale_block=scale_block,
        a_scale_128_lane=a_scale_128_lane,
        supported_instr_ks=supported_instr_ks,
    )


def _do_mma(
    d_addr: ir.Value,
    a_desc_or_addr: mma_utils.SmemDescriptor | ir.Value,
    b_desc: mma_utils.SmemDescriptor,
    n_start: int,
    a_scale_addr: ir.Value | None,
    b_scale_addr: ir.Value | None,
    a_scale_m_stride: int | None,
    b_scale_n_stride: int | None,
    a_sparse_addr: ir.Value | None,
    instr_m: int,
    instr_n: int,
    k: int,
    a_element_type: ir.Type,
    b_element_type: ir.Type,
    scale_element_type: ir.Type | None,
    scale_block: int | None,
    d_type: ir.Type,
    accumulate: ir.Value,
    collective: bool,
    supported_instr_ks: set[int],
    a_scale_128_lane: bool = False,
) -> None:
  """Issues the MMA instructions covering the full K extent of the operands.

  Every instruction has shape `instr_m x instr_n x instr_k`, where `instr_k` is
  one of `supported_instr_ks`, and the instructions step through all `k`
  elements of the K dimension. `n_start` is the N offset of this instruction
  group in B.

  `accumulate` only applies to the first instruction. All subsequent
  instructions always accumulate into D.
  """
  i1 = ir.IntegerType.get_signless(1)
  i32 = ir.IntegerType.get_signless(32)
  assert (a_scale_addr is None) == (b_scale_addr is None)
  is_scaled = a_scale_addr is not None
  is_sparse = a_sparse_addr is not None
  num_cta = 2 if collective else 1
  if isinstance(a_desc_or_addr, ir.Value):
    assert a_desc_or_addr.type == i32
    assert len(supported_instr_ks) == 1
    a_in_tmem = True
    a_transpose = False
    a_addr_base = a_desc_or_addr
  else:
    a_in_tmem = False
    a_transpose = a_desc_or_addr.fastest_dim != mma_utils.Dim.K
    a_addr_base = a_desc_or_addr.addr_base
  b_transpose = b_desc.fastest_dim != mma_utils.Dim.K
  b_addr_base = b_desc.addr_base
  elem_bitwidth = utils.bitwidth(a_element_type)
  packing = 8 * 4 // elem_bitwidth

  if is_scaled:
    assert scale_block is not None and scale_element_type is not None
    if isinstance(a_element_type, (ir.Float8E5M2Type, ir.Float8E4M3FNType)):
      assert isinstance(scale_element_type, ir.Float8E8M0FNUType)
      # .block32 is an alias for .scale_vec::1X available on sm_103 or later.
      if utils.get_arch() >= utils.Arch(10, 3):
        scale_vec = "block32"
      else:
        scale_vec = "scale_vec::1X"
      kind = f"mxf8f6f4.block_scale.{scale_vec}"
    elif isinstance(a_element_type, ir.Float4E2M1FNType):
      assert not a_transpose and not b_transpose
      base_scale_block = scale_block // (2 if is_sparse else 1)
      assert base_scale_block in (16, 32)
      assert isinstance(
          scale_element_type,
          (ir.Float8E8M0FNUType, ir.Float8E4M3FNType, ir.Float8E5M3FNUType),
      )
      # .blockN is an alias for .scale_vec::NX available on sm_103 or later.
      if utils.get_arch() >= utils.Arch(10, 3):
        scale_vec = f"block{base_scale_block}"
      else:
        scale_vec = (
            "scale_vec::2X" if base_scale_block == 32 else "scale_vec::4X"
        )
      kind = f"mxf4nvf4.block_scale.{scale_vec}"
    else:
      raise NotImplementedError(
          f"Unsupported element type for block scaling: {a_element_type}"
      )
    extra_ptx = "[$5], [$6], "
  else:
    if isinstance(a_element_type, (ir.F16Type, ir.BF16Type)):
      kind = "f16"
    elif isinstance(a_element_type, ir.FloatTF32Type):
      kind = "tf32"
    elif isinstance(a_element_type, (ir.Float8E5M2Type, ir.Float8E4M3FNType)):
      kind = "f8f6f4"
    elif (
        isinstance(a_element_type, ir.IntegerType)
        and a_element_type.width == 8
        and a_element_type.is_signless
    ):
      kind = "i8"
    else:
      raise NotImplementedError(
          f"Unsupported input element type: {a_element_type}"
      )
    extra_ptx = ""

  a_ptx = "[a_desc]" if a_in_tmem else "a_desc"
  sparse_mod = ".sp" if is_sparse else ""
  sparse_meta_ptx = f"[${5 + (2 if is_scaled else 0)}], " if is_sparse else ""
  sp_selector = None
  sparse_addr: tuple[Any, ...] = ()
  scales_addrs: tuple[Any, ...] = ()

  if 128 in supported_instr_ks:
    # K=128 steps (64B) evenly divide 128B swizzle atoms.
    assert k % 128 == 0
    instr_ks = [128] * (k // 128)
  elif {64, 96}.issubset(supported_instr_ks):
    assert k % 64 == 0
    # Every 192 elems are covered by 2 K=96 steps instead of 3 K=64 steps; any
    # remaining 1 or 2 K=64 steps go at the end so they stay within the last
    # 128B swizzle atom.
    q, r = divmod(k, 192)
    instr_ks = [96] * (2 * q) + [64] * (r // 64)
  elif {32, 64}.issubset(supported_instr_ks):
    assert k % 32 == 0
    # Every 64 elems are covered by a K=64 step instead of 2 K=32 steps; any
    # remaining K=32 step goes at the end.
    q, r = divmod(k, 64)
    instr_ks = [64] * q + [32] * (r // 32)
  else:
    instr_k = min(supported_instr_ks)
    assert k % instr_k == 0
    instr_ks = [instr_k] * (k // instr_k)

  k_elem_offset = 0
  for instr_k in instr_ks:
    if is_sparse:
      assert a_sparse_addr is not None
      # Sparse metadata is organised as 32-row columns of 32-bit cells in TMEM
      # (8 4-bit metadata groups per column), where each 4-bit group maps to
      # `sparse_group_elems(a_element_type)` elements along the K dimension
      # (4 for 2:4 sparsity or 8 for 4:8 sparsity).
      elems_per_meta_col = sparse_group_elems(a_element_type) * 8
      assert k_elem_offset % elems_per_meta_col == 0
      # The metadata operand always names a column pair, and the descriptor's
      # sparsity selector picks which half of that pair to read if needed. This
      # selector is only non-zero for wider types (smaller instr_k) that only
      # have one metadata column per instruction (e.g. .kind::f16).
      meta_col = k_elem_offset // elems_per_meta_col
      sp_selector = meta_col % 2
      sparse_addr = (arith.addi(a_sparse_addr, utils.c(meta_col // 2 * 2, i32)),)
    if is_scaled:
      assert scale_block is not None and scale_element_type is not None
      assert sp_selector in {None, 0}  # Scaled instr descriptor has no selector
      assert k_elem_offset % scale_block == 0
      scale_offset = k_elem_offset // scale_block
      scale_id = scale_offset % 4
      scale_col_step = scale_offset // 4
      i_desc = _create_scaled_instr_descriptor(
          instr_m * num_cta,
          instr_n * num_cta,
          instr_k,
          a_element_type,
          b_element_type,
          scale_id,
          scale_id,
          a_transpose,
          b_transpose,
          scale_element_type,
          sparse=is_sparse,
          a_scale_128_lane=a_scale_128_lane,
      )
      assert (instr_m == 64 and collective) or instr_m == 128
      assert instr_n % (8 * num_cta) == 0
      assert a_scale_addr is not None and b_scale_addr is not None
      assert a_scale_m_stride is not None and b_scale_n_stride is not None
      # A scales are sharded, B scales are replicated across CTAs.
      a_scale_addr_offset = arith.constant(
          i32, scale_col_step * a_scale_m_stride
      )
      b_scale_addr_offset = arith.constant(
          i32, scale_col_step * b_scale_n_stride
      )
      scales_addrs = (
          arith.addi(a_scale_addr, a_scale_addr_offset),
          arith.addi(b_scale_addr, b_scale_addr_offset),
      )
    else:
      i_desc = create_instr_descriptor(
          instr_m * num_cta,
          instr_n * num_cta,
          instr_k,
          d_type,
          a_element_type,
          b_element_type,
          a_transpose,
          b_transpose,
          sparsity_selector=sp_selector,
      )
    assert k_elem_offset % (1 + is_sparse) == 0
    a_k_offset = k_elem_offset // (1 + is_sparse)
    a_instr_k = instr_k // (1 + is_sparse)
    if a_in_tmem:
      assert a_k_offset % packing == 0
      a_base_scale, a_offset = 1, a_k_offset // packing
    else:
      assert isinstance(a_desc_or_addr, mma_utils.SmemDescriptor)
      a_base_scale, a_offset = a_desc_or_addr.encoded_offset(
          0, a_k_offset, a_instr_k
      )
    b_base_scale, b_offset = b_desc.encoded_offset(
        n_start, k_elem_offset, instr_k
    )
    k_elem_offset += instr_k
    a_offset_low, a_offset_high = a_offset & 0xFFFFFFFF, a_offset >> 32
    b_offset_low, b_offset_high = b_offset & 0xFFFFFFFF, b_offset >> 32
    utils.inline_ptx(
        f"""{{
            .reg .b32 a_desc_low, b_desc_low;
            .reg {".b32" if a_in_tmem else ".b64"} a_desc;
            .reg .b64 b_desc;
            mad.lo.u32 a_desc_low, $1, {a_base_scale}, {a_offset_low};
            mad.lo.u32 b_desc_low, $2, {b_base_scale}, {b_offset_low};
            mov.b64 b_desc, {{b_desc_low, {b_offset_high}}};
            {"mov.b32 a_desc, a_desc_low;" if a_in_tmem else f"mov.b64 a_desc, {{a_desc_low, {a_offset_high}}};"}
            tcgen05.mma{sparse_mod}.cta_group::{num_cta}.kind::{kind} [$0], {a_ptx}, b_desc, {sparse_meta_ptx}$3, {extra_ptx}$4;
        }}""",
        d_addr,
        a_addr_base,
        b_addr_base,
        i_desc,
        accumulate,
        *scales_addrs,
        *sparse_addr,
    )
    accumulate = arith.constant(i1, 1)


def commit_arrive(
    barrier: utils.BarrierRef | ir.Value,
    collective: bool = False,
    ctx: LaunchContext | None = None,
    *,
    predicate: ir.Value | None = None,
    commit_a_read_only: bool = False,
) -> None:
  if commit_a_read_only:
    arch = utils.get_arch()
    if arch.major != utils.RUBIN.major or arch.minor < utils.RUBIN.minor:
      raise NotImplementedError(
          "SMEM-read-only commit for operand A requires sm_107f, got"
          f" sm_{arch.major}{arch.minor}"
      )
  if isinstance(barrier, utils.BarrierRef):
    barrier = barrier.get_ptr()
  elif barrier.type != llvm.PointerType.get(address_space=3):
    raise ValueError(
        "barrier must be a Mosaic barrier or a SMEM pointer, got:"
        f" {barrier.type}"
    )
  if predicate is None:
    predicate_ctx = contextlib.nullcontext()
  else:
    predicate_ctx = utils.when(predicate)
  mod = ".smem.a.read" if commit_a_read_only else ""
  if collective:
    if ctx is None:
      raise ValueError("ctx must be provided for collective barriers")
    if ctx.cluster_size[0] != 2:
      raise ValueError(
          "Collective arrivals require the minormost cluster dimension to"
          f" have size 2, got: {ctx.cluster_size}"
      )
    i16 = ir.IntegerType.get_signless(16)
    if ctx.cluster_size == (2, 1, 1):
      mask = arith.constant(i16, 3)
    else:
      block_idx = arith.index_castui(i16, utils.cluster_idx())
      even_block_idx = arith.andi(block_idx, arith.constant(i16, ~1))
      mask = arith.shli(arith.constant(i16, 0b11), even_block_idx)
    # We emit the LLVM intrinsic directly instead of using inline PTX because
    # there seems to be a miscompilation when using inline PTX. The main
    # difference is that, when we use a llvm.inline_asm block, the generated
    # PTX stores the address of the barrier in a register, while otherwise the
    # instruction is emitted with the immediate `[__dynamic_smem+0x0FF537]` as
    # the barrier address.
    #
    # While it seems like this shouldn't change anything, it appears that ptxas
    # messes up in that case, producing incorrect code.
    with predicate_ctx:
      llvm.call_intrinsic(
          None, f"llvm.nvvm.tcgen05.commit{mod}.mc.cg2", [barrier, mask], [], []
      )
  else:
    with predicate_ctx:
      llvm.call_intrinsic(
          None, f"llvm.nvvm.tcgen05.commit{mod}.cg1", [barrier], [], []
      )


def supports_tmem_alloc_expanded_columns() -> bool:
  arch = utils.get_arch()
  return arch.major == utils.RUBIN.major and arch.minor >= utils.RUBIN.minor


def tmem_alloc_exact_ncols(ncols: int, exact: bool) -> int:
  """Returns the exact number of columns to allocate in TMEM.

  If `exact` is false, `ncols` is rounded up to the nearest power of 2 that is
  at least 32. On sm_107f, `ncols` within (512, 576] is instead rounded up to
  `TMEM_EXCLUSIVE_MAX_COLS`, which requires an exclusive allocation. Since no
  other TMEM allocation can coexist with an exclusive one, there is no point in
  allocating fewer than all the TMEM columns in that case.

  If `exact` is true, `ncols` is returned as is, provided that it is valid.

  Args:
    ncols: The number of columns to allocate.
    exact: If true, throws an error if the number of columns is not a power of 2
      within [32, 512] or, additionally on sm_107f, a multiple of 32 within
      (512, 576].
  """
  if supports_tmem_alloc_expanded_columns():
    max_cols = TMEM_EXCLUSIVE_MAX_COLS
  else:
    max_cols = TMEM_MAX_COLS
  alloc_alignment = 32
  if exact:
    if ncols.bit_count() == 1 and 32 <= ncols <= TMEM_MAX_COLS:
      return ncols
    if TMEM_MAX_COLS < ncols <= max_cols and ncols % alloc_alignment == 0:
      return ncols  # Exclusive allocation.
    exclusive_range = (
        f" or a multiple of {alloc_alignment} within ({TMEM_MAX_COLS}, {max_cols}]"
        if max_cols > TMEM_MAX_COLS
        else ""
    )
    raise ValueError(
        f"ncols must be a power of 2 and within [32, {TMEM_MAX_COLS}]"
        f"{exclusive_range}, got: {ncols}"
    )
  if ncols <= TMEM_MAX_COLS:
    return max(alloc_alignment, 1 << (ncols - 1).bit_length())
  if ncols <= max_cols:
    return TMEM_EXCLUSIVE_MAX_COLS  # Exclusive allocation.
  raise ValueError(
      f"After rounding up, got {1 << (ncols - 1).bit_length()} columns,"
      f" exceeding the limit of {max_cols}"
  )


def tmem_alloc(
    tmem_addr: ir.Value, ncols: int, collective: bool = False, exact: bool = True
) -> int:
  """Allocates TMEM and returns the number of columns allocated."""
  if isinstance(tmem_addr.type, ir.MemRefType):
    ref_ty = ir.MemRefType(tmem_addr.type)
    if ref_ty.element_type != ir.IntegerType.get_signless(32):
      raise ValueError(f"tmem_addr must be an i32 memref, got: {ref_ty}")
    if not utils.is_smem_ref(ref_ty):
      raise ValueError(f"tmem_addr must be in shared memory, got: {ref_ty}")
    if math.prod(ref_ty.shape) != 1:
      raise ValueError(f"tmem_addr must contain a single element, got: {ref_ty}")
    tmem_addr = utils.memref_ptr(tmem_addr)
  elif tmem_addr.type != llvm.PointerType.get(address_space=3):
    raise ValueError(f"tmem_addr must be an SMEM pointer or a memref, got: {tmem_addr.type}")
  ncols = tmem_alloc_exact_ncols(ncols, exact)
  # Exclusive allocations must be the only TMEM allocation of the CTA, and
  # must be deallocated with `.exclusive` as well.
  is_exclusive = ncols > TMEM_MAX_COLS
  if is_exclusive and not supports_tmem_alloc_expanded_columns():
    raise ValueError(
        f"Trying to allocate {ncols} TMEM columns. Allocating > {TMEM_MAX_COLS}"
        " requires exclusive allocation and sm_107f architecture."
    )
  exclusive = ".exclusive" if is_exclusive else ""
  cta_group = "2" if collective else "1"
  i32 = ir.IntegerType.get_signless(32)
  ptx = (
      f"tcgen05.alloc{exclusive}.cta_group::{cta_group}.sync.aligned"
      ".shared::cta.b32 [$0], $1;"
  )
  utils.inline_ptx(ptx, tmem_addr, utils.c(ncols, i32), convergent=True)
  return ncols


def tmem_dealloc(tmem_addr: ir.Value, ncols: int, collective: bool = False, exact: bool = True) -> None:
  if tmem_addr.type != ir.IntegerType.get_signless(32):
    raise ValueError(f"tmem_addr must be an i32, got: {tmem_addr.type}")
  ncols = tmem_alloc_exact_ncols(ncols, exact)
  exclusive = ".exclusive" if ncols > TMEM_MAX_COLS else ""
  cta_group = "2" if collective else "1"
  i32 = ir.IntegerType.get_signless(32)
  ptx = f"tcgen05.dealloc{exclusive}.cta_group::{cta_group}.sync.aligned.b32 $0, $1;"
  utils.inline_ptx(ptx, tmem_addr, utils.c(ncols, i32), convergent=True)


def tmem_relinquish_alloc_permit(collective: bool) -> None:
  cta_group = "2" if collective else "1"
  ptx = f"tcgen05.relinquish_alloc_permit.cta_group::{cta_group}.sync.aligned;"
  utils.inline_ptx(ptx, convergent=True)


def _tmem_access_helper(shape, num) -> tuple[int, str]:
  if num.bit_count() != 1 or num > 128:
    raise ValueError(f"num must be a power of 2 and <= 128, got: {num}")
  match shape:
    case "32x32b":
      num_regs = 1
    case "16x128b":
      num_regs = 2
    case "16x256b":
      num_regs = 4
    case _:
      raise NotImplementedError(f"{shape=} is unsupported")
  num_regs *= num
  if num_regs > 255:
    raise ValueError(
        f"TMEM translation too big : {shape=} and {num=} involve"
        f" {num_regs} registers per-thread, which exceeds the limit of 255"
    )
  regs_vector = ",".join(f"${i}" for i in range(num_regs))
  regs_vector = "{" + regs_vector + "}"
  return num_regs, regs_vector


LoadReduceOp = Literal["max", "min", "absmax", "absmin"]


def _tmem_load(
    tmem_addr,
    shape,
    num,
    pack: bool,
    reduce: LoadReduceOp | None = None,
    dtype: ir.Type | None = None,
):
  i32 = ir.IntegerType.get_signless(32)
  num_out_regs, regs_vector = _tmem_access_helper(shape, num)
  assert not (pack and reduce is not None)
  if pack:
    suffix = ".pack::16b.b32"
  elif reduce is not None:
    assert dtype is not None
    assert reduce in ("max", "min", "absmax", "absmin")
    has_abs = len(reduce) > 3
    if dtype == i32:
      ptx_dtype = "u32" if has_abs else "s32"
      red_mod = ""
    elif isinstance(dtype, ir.F32Type):
      ptx_dtype = "f32"
      red_mod = f"{".abs" if has_abs else ""}.NaN"
    else:
      raise ValueError(f"{dtype=} is unsupported")
    suffix = f".{reduce[-3:]}{red_mod}.{ptx_dtype}"
    num_out_regs += 1
  else:
    suffix = ".b32"

  red_mod = red_reg_arg = ""
  if reduce is not None:
    red_mod = ".red"
    red_reg_arg = f", ${num_out_regs - 1}"
  return utils.inline_ptx(
      f"tcgen05.ld{red_mod}.sync.aligned.{shape}.x{num}{suffix} {regs_vector}{red_reg_arg}, [${num_out_regs}];",
      tmem_addr,
      result_types=[i32] * num_out_regs,
      has_side_effects=True,
      convergent=True,
  )


def _tmem_store(tmem_addr, shape, num, regs, unpack: bool) -> None:
  num_out_regs, regs_vector = _tmem_access_helper(shape, num)
  pack_mod = ".unpack::16b" if unpack else ""
  llvm.inline_asm(
      ir.Type.parse("!llvm.void"),
      [*regs, tmem_addr],
      f"tcgen05.st.sync.aligned.{shape}.x{num}{pack_mod}.b32 [${num_out_regs}], {regs_vector};",
      "r," * num_out_regs + "r",
      has_side_effects=True,
      convergent=True,
  )


class TMEMLayout(fa.TiledLayout):
  """Represents the way a shape is laid out in TMEM.

  The layout describes how the shape is split across the 128 rows (lanes) of
  TMEM. We reinterpret warp_dims as the partitioning of TMEM into 4 banks, each
  accessible from a single warp. The 32 lanes inside each bank are assigned
  consecutive elements from lane_dims. The data within each lane is linearized
  in row-major order, with each vector padded up to 32 bits (wider vectors are
  unsupported).
  """

  def __post_init__(self, _check_canonical: bool = True):
    super().__post_init__(_check_canonical)
    if self.has_unreduced_dims:
      raise ValueError("TMEMLayout does not support unreduced layouts")

  def check_type(self, shape: tuple[int, ...], bitwidth: int) -> None:
    if len(shape) != 2:
      raise ValueError(f"TMEM can only represent 2D shapes, got {shape}")
    if any(s % t for s, t in zip(shape, self.base_tile_shape)):
      raise ValueError(
          f"{shape} is not divisible into tiles of shape {self.base_tile_shape}"
      )
    if self.vector_length not in {1, fully_packed := 32 // bitwidth}:
      raise ValueError(
          f"For {bitwidth}-bit types, the vector length must be 1 or"
          f" {fully_packed} , but got: {self.vector_length}"
      )

  def cols_in_shape(self, shape: tuple[int, int], bitwidth: int) -> int:
    self.check_type(shape, bitwidth)
    return math.prod(shape) * self.replication_factor // TMEM_ROWS // self.vector_length

  def canonicalize(self) -> TMEMLayout:
    layout = super().canonicalize()
    return TMEMLayout(
        layout.tiling,
        layout.warp_dims,
        layout.lane_dims,
        layout.vector_dim,
        _check_canonical=False,
    )

  def as_tiled_layout(self) -> fa.TiledLayout:
    return fa.TiledLayout(
        self.tiling, self.warp_dims, self.lane_dims, self.vector_dim
    )


def _infer_tmem_layout(shape: tuple[int, ...], collective: bool, packing: int) -> TMEMLayout:
  if len(shape) != 2:
    raise ValueError(f"TMEM can only represent 2D shapes, got {shape}")
  if packing > 8 or packing.bit_count() != 1:
    raise ValueError(f"Packing must be <= 8 and a power of 2, got: {packing}")
  if shape[1] % packing:
    raise ValueError(f"Minor dimension of shape must be divisible by packing, got: {shape}")
  if shape[0] == TMEM_ROWS:
    return tmem_default_layout(packing)
  elif shape[0] == TMEM_ROWS // 2:
    if collective:
      return tmem_m64_collective_layout(shape[1], packing)
    else:
      return tmem_half_lane_layout(shape[1], packing)
  else:
    raise ValueError(
        f"Unsupported shape: {shape}. TMEM references must have either"
        f" {TMEM_ROWS} or {TMEM_ROWS // 2} rows, but got {shape[0]}."
    )


def tmem_default_layout(packing: int = 1) -> TMEMLayout:
  """A TMEM layout used for 1CTA MMA with M=128 and 2CTA MMA with M=256."""
  if packing.bit_count() != 1:
    raise ValueError(f"Packing must be a power of 2, got: {packing}")
  return TMEMLayout(
      fa.Tiling(((TMEM_ROWS, packing), (fa.WARP_SIZE, packing))),
      warp_dims=(-4,),
      lane_dims=(-2,),
      vector_dim=-1,
  )


def tmem_half_lane_layout(columns, packing: int = 1) -> TMEMLayout:
  """A TMEM layout used for 1CTA MMA with M=64."""
  if packing > (columns // 2) or packing.bit_count() != 1:
    raise ValueError(f"Packing must be <= 8 and a power of 2, got: {packing}")
  if columns % 16:
    raise ValueError(f"Columns must be a multiple of 16, got: {columns}")
  return TMEMLayout(
      fa.Tiling((
          (TMEM_ROWS // 2, columns),
          (fa.WARP_SIZE // 2, columns // 2),
          (packing,),
      )),
      warp_dims=(-5,),
      lane_dims=(-4, -3),
      vector_dim=-1,
  )


def tmem_m64_collective_layout(columns: int, packing: int = 1) -> TMEMLayout:
  """A TMEM layout used for 2CTA MMA with M=128."""
  if packing > 8 or packing.bit_count() != 1:
    raise ValueError(f"Packing must be <= 8 and a power of 2, got: {packing}")
  if columns % 16:
    raise ValueError(f"Columns must be a multiple of 16, got: {columns}")
  return TMEMLayout(
      fa.Tiling((
          (TMEM_ROWS // 2, columns),
          (fa.WARP_SIZE, columns // 2),
          (packing,),
      )),
      warp_dims=(-4, -5,),
      lane_dims=(-3,),
      vector_dim=-1,
  )


def fa_m64_collective_layout(columns: int) -> fa.TiledLayout:
  """The register layout for transfers to/from tmem_m64_collective_layout."""
  if columns % 16:
    raise ValueError(f"Columns must be a multiple of 16, got: {columns}")
  return fa.TiledLayout(
      fa.Tiling((
          (TMEM_ROWS // 2, columns), (fa.WARP_SIZE, columns // 2), (8, 8), (2,)
      )),
      warp_dims=(-6, -7),
      lane_dims=(-3, -2),
      vector_dim=-1,
  )


def scales_layout() -> TMEMLayout:
  """A TMEM layout for A and B scales in .scale_vec::1X configuration.

  See https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-mma-scale-factor-a-layout-1x
  """
  TMEM_QUARTER = TMEM_ROWS // 4
  # Note that the * 4 after TMEM_QUARTER applies logically to rows, but it's
  # split across 4 consecutive columns, not across the 4 quarters of TMEM.
  return TMEMLayout(
      fa.Tiling(((TMEM_QUARTER * 4, 4), (TMEM_QUARTER, 1))),
      warp_dims=(fa.Replicated(times=4),),
      lane_dims=(-2,),
      vector_dim=-3,
  )


def scales_128_lane_layout() -> TMEMLayout:
  """A 128-lane TMEM layout for A scales (sm_107f only).

  Applies to A scales only; B scales always use ``scales_layout()`` (or
  ``b_scales_m64_collective_layout()``). It is selected by bit 26 of the scaled
  instruction descriptor, which is only available on sm_107f.

  Row ``r`` of the ``(128, K // block_size)`` A scale matrix lives in TMEM lane
  ``r``, with 4 consecutive k-scales packed into each 32-bit column. Unlike
  ``scales_layout()``, nothing is replicated across the four 32-lane TMEM
  sub-partitions, so it uses 4x fewer columns.

  Copy the scales from SMEM with ``async_copy_scales_smem_to_tmem``, laid out
  in unswizzled ``(8, 16)`` tiles like any other 8-bit operand, which requires
  ``K // block_size`` to be a multiple of 16. Alternatively, fill it from
  registers with ``TMEMRef.store`` (``tcgen05.st``) of an array in
  ``fa.tmem_native_layout(4)``.

  See https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-mma-scale-factor-a
  """
  return tmem_default_layout(packing=4)


def b_scales_m64_collective_layout() -> TMEMLayout:
  """A TMEM layout for B scales in 2CTA M=128 (.scale_vec::1X) configuration.

  When M per CTA is 64, the B scales use a different TMEM addressing than the
  standard scales_layout(). The first half of the data is in quarters 0 and 2,
  while the second half goes to quarters 1 and 3.
  """
  TMEM_QUARTER = TMEM_ROWS // 4
  return TMEMLayout(
      fa.Tiling(((TMEM_ROWS * 2, 4), (TMEM_ROWS, 4), (TMEM_QUARTER, 4))),
      warp_dims=(fa.Replicated(times=2), -6),
      lane_dims=(-2,),
      vector_dim=-1,
  )


def sparse_meta_layout() -> TMEMLayout:
  """A TMEM layout for A sparsity metadata.

  See https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-sparse-matrices-sparsity-selector-kind-tf32-m128-256
  """
  # TODO(apaszke): This does not really describe this layout and we can't do it
  # until we add support for multiple vector dims. Still, it's ok to do for now,
  # because we don't use TMEM layouts for any automatic transformations at the
  # moment and only ever compare it for equality.
  return TMEMLayout(
      fa.Tiling(((TMEM_ROWS, 16), (TMEM_ROWS // 4, 1), (16, 1), (8, 1))),
      warp_dims=(-8,),
      lane_dims=(-2, -4, -6),
      vector_dim=-7,
  )


@dataclasses.dataclass(frozen=True)
class TMEMRef:
  address: ir.Value
  shape: tuple[int, int]
  dtype: ir.Type
  layout: TMEMLayout

  @property
  def packing(self) -> int:
    return self.layout.vector_length

  def __post_init__(self):
    self.layout.check_type(self.shape, utils.bitwidth(self.dtype))

  @classmethod
  def from_alloc(
      cls,
      tmem_addr_ref: ir.Value,
      shape: tuple[int, int],
      dtype,
      collective: bool | None = None,
      layout: TMEMLayout | None = None,
  ) -> TMEMRef:
    i32 = ir.IntegerType.get_signless(32)
    if not isinstance(tmem_addr_ref.type, ir.MemRefType):
      raise ValueError(f"tmem_addr_ref must be a memref or a pointer, got: {tmem_addr_ref.type}")
    addr_ref_ty = ir.MemRefType(tmem_addr_ref.type)
    if not utils.is_smem_ref(addr_ref_ty):
      raise ValueError(f"tmem_addr_ref must be in shared memory, got: {addr_ref_ty}")
    if addr_ref_ty.element_type != i32:
      raise ValueError(f"tmem_addr_ref must be an i32 memref, got: {addr_ref_ty}")
    if math.prod(addr_ref_ty.shape) != 1:
      raise ValueError(f"tmem_addr_ref must contain a single element, got: {addr_ref_ty}")
    i0 = arith.ConstantOp.create_index(0)
    tmem_addr = memref.load(tmem_addr_ref, [i0] * addr_ref_ty.rank)
    if shape[0] < 32:
      raise ValueError(f"TMEM refs must have at least 32 rows, got: {shape[0]}")
    if layout is None:
      if collective is None:
        raise ValueError(
            "collective argument must be provided when TMEM layout is inferred"
        )
      layout = _infer_tmem_layout(shape, collective, packing=1)
    # TODO: Do we have to do this??
    # warp_idx = utils.warp_idx(sync=False)
    # tmem_addr = arith.ori(tmem_addr, arith.shli(warp_idx, utils.c(21, i32)))
    return cls(tmem_addr, shape, dtype, layout)

  def slice(self, *idxs) -> TMEMRef:
    i32 = ir.IntegerType.get_signless(32)
    base_idx, slice_shape, is_squeezed = utils.parse_indices(idxs, self.shape)
    slice_shape = cast(tuple[int, int], tuple(slice_shape))
    if any(is_squeezed):
      raise ValueError("TMEM can only be sliced, not indexed")
    if base_idx == [0] * len(base_idx) and slice_shape == self.shape:
      return self  # Trivial slice
    # If we slice along rows, or attempt to extract several rows, then we may
    # end up with a non-contiguous slice of memory.
    if base_idx[0] != 0 or slice_shape[0] != self.shape[0]:
      raise NotImplementedError("TMEM cannot be sliced along rows")
    # If we attempt to extract non-contiguous tiles, then we will end up with a
    # non-contiguous slice of memory.
    # We check that we have a single tile along rows. Hence slicing along
    # columns produces a contiguous slice of memory.
    if self.shape[0] != self.layout.base_tile_shape[0]:
      raise NotImplementedError(
          "Cannot slice TMEM with multiple tiles along rows."
      )
    col_idx = base_idx[1]
    if not isinstance(col_idx, ir.Value):
      col_idx = arith.constant(i32, col_idx)
    if not utils.is_known_divisible(col_idx, self.layout.base_tile_shape[1]):
      raise NotImplementedError(
          "Slicing along columns is not supported when the column index is not"
          " known to be a multiple of the base tile shape"
      )
    if col_idx.type == ir.IndexType.get():
      col_idx = arith.index_cast(i32, col_idx)

    # The code below converts from a logical column index to a physical column
    # index.
    physical_cols_in_tile = self.layout.cols_in_shape(
        cast(tuple[int, int], self.layout.base_tile_shape),
        utils.bitwidth(self.dtype),
    )
    logical_cols_in_tile = self.layout.base_tile_shape[1]
    # All branches below are equivalent modulo manual constant folding.
    if physical_cols_in_tile == logical_cols_in_tile:
      pass
    elif physical_cols_in_tile % logical_cols_in_tile == 0:
      scale_factor = physical_cols_in_tile // logical_cols_in_tile
      col_idx = arith.muli(col_idx,arith.constant(i32, scale_factor))
    else:
      col_idx = arith.muli(col_idx, arith.constant(i32, physical_cols_in_tile))
      col_idx = arith.divui(col_idx, arith.constant(i32, logical_cols_in_tile))
    return TMEMRef(
        address=arith.addi(self.address, col_idx),
        shape=slice_shape,
        layout=self.layout,
        dtype=self.dtype,
    )

  @overload
  def load(
      self,
      layout: fa.TiledLayout | None = ...,
      is_signed: bool | None = ...,
      reduce: None = ...,
  ) -> fa.FragmentedArray:
    ...

  @overload
  def load(
      self,
      layout: fa.TiledLayout | None = ...,
      is_signed: bool | None = ...,
      reduce: LoadReduceOp = ...,
  ) -> tuple[fa.FragmentedArray, fa.FragmentedArray]:
    ...

  def load(
      self,
      layout: fa.TiledLayout | None = None,
      is_signed: bool | None = None,
      reduce: LoadReduceOp | None = None,  # Reduction operator for the minor dimension.
  ) -> fa.FragmentedArray | tuple[fa.FragmentedArray, fa.FragmentedArray]:
    packing = self.packing
    bitwidth = utils.bitwidth(self.dtype)
    is_at_least_16b = bitwidth in {16, 32}
    columns = self.shape[1]
    if layout is None:
      if is_at_least_16b and self.layout == tmem_default_layout(packing):
        layout = LAYOUT
      elif is_at_least_16b and packing <= columns // 2 and self.layout == tmem_half_lane_layout(columns, packing):
        layout = fa.WGMMA_LAYOUT
      elif is_at_least_16b and columns % 16 == 0 and self.layout == tmem_m64_collective_layout(columns, packing):
        layout = fa_m64_collective_layout(columns)
      elif packing * bitwidth == 32:
        layout = self.layout.as_tiled_layout()
      else:
        raise ValueError(f"TMEM layout {self.layout} is not supported")
    if reduce is not None:
      if isinstance(self.dtype, ir.IntegerType) and bitwidth == 32:
        if reduce not in ("min", "max"):
          raise ValueError(
              "Unsupported reduction for i32. Only min and max are supported,"
              f" got: {reduce}"
          )
        if not is_signed:
          reduce = "abs" + reduce  # type: ignore
      elif isinstance(self.dtype, ir.F32Type):
        if reduce not in ("min", "max", "absmin", "absmax"):
          raise ValueError(
              "Unsupported reduction for f32. Only min, max, absmin, and"
              f" absmax are supported, got: {reduce}"
          )
      else:
        raise ValueError(f"Unsupported dtype for reduction: {self.dtype}")

    has_default_layout = self.layout == tmem_default_layout(packing)
    regs_shape = layout.registers_shape(self.shape)
    # TODO(olechwierowicz): `sparse_meta_layout()` does not really describe the
    # actual TMEM layout of the result of `async_copy_sparse_smem_to_tmem`.
    # As a result storing through SMEM -> Reg -> TMEM is not equivalent to
    # SMEM -> TMEM. We raise in this case to prevent inconsistent behaviour.
    # This restriction can be lifted if `TiledLayout` supports multiple
    # vector dims.
    if self.layout == sparse_meta_layout():
      raise NotImplementedError("Sparse meta layout loads unsupported.")
    if regs_shape[0] != 1:  # We'll need to issue multiple loads below.
      raise NotImplementedError("Loading multiple row tiles")
    if (
        layout == LAYOUT
        and self.layout == tmem_default_layout(packing)
        and is_at_least_16b
    ):
      if reduce is not None:
        raise ValueError(
            "Fused load-reduce is not supported for this layout"
        )
      reduced_reg = None
      registers = _load_32xcols(
          self.address, columns, self.dtype, packing
      ).T.reshape(regs_shape)
    elif layout == self.layout.as_tiled_layout() and packing * bitwidth == 32:
      # TODO(apaszke): We raise NotImplemented here because technically for some
      # layouts this does make sense. I think only for those where all
      # dimensions that map to columns map only to columns.
      if reduce is not None:
        raise NotImplementedError(
            "Fused load-reduce is not supported for this layout"
        )
      assert len(layout.base_tile_shape) == 2
      cols = math.prod(regs_shape) * packing
      flat_registers, reduced_reg = _load_32xcols_native(
          self.address, cols, self.dtype, packing, packing, reduce=None
      )
      assert reduced_reg is None
      registers = flat_registers.reshape(regs_shape)
    # TODO(apaszke): Support the case where we have a long vector length in the
    # FA more generally, not just for 2x32b.
    # 16-bit types are special, because the store instruction can unpack them.
    elif layout == TMEM_NATIVE_LAYOUT and has_default_layout and (
        (bitwidth == 16 and packing == 1)
        or (bitwidth == 32 and layout.vector_length == 2)
    ):
      flat_registers, reduced_reg = _load_32xcols_native(
          self.address, columns, self.dtype, packing, TMEM_NATIVE_LAYOUT.vector_length, reduce=reduce
      )
      registers = flat_registers.reshape(regs_shape)
    elif (
        layout == fa.WGMMA_LAYOUT
        and self.layout == tmem_half_lane_layout(columns, packing)
        and is_at_least_16b
    ):
      if reduce is not None:
        raise ValueError("Fused load-reduce is not supported for this layout")
      reduced_reg = None
      # Load half the columns, since they are folded over lanes.
      raw_registers = _load_32xcols(
          self.address, columns // 2, self.dtype, packing
      )
      assert raw_registers.shape[0] == 4
      registers = np.concatenate([raw_registers[:2], raw_registers[2:]], axis=1)
      registers = registers.T.reshape(regs_shape)
    elif (
        layout == fa_m64_collective_layout(columns)
        and self.layout == tmem_m64_collective_layout(columns, packing)
        and is_at_least_16b
    ):
      if reduce is not None:
        raise ValueError("Fused load-reduce is not supported for this layout")
      reduced_reg = None
      regs_shape = layout.registers_shape(self.shape)
      # We take half the columns, because they are split over halves of TMEM.
      registers = _load_32xcols(
          self.address, columns // 2, self.dtype, packing
      ).reshape(regs_shape)
    else:
      raise ValueError(
          f"Loads from TMEM layout {self.layout} to register layout"
          f" {layout} are not supported"
      )
    result = fa.FragmentedArray(
        _registers=registers, _layout=layout, _is_signed=is_signed
    )
    if reduce is None:
      # The None assignments in the branches let us use the linter to ensure
      # that we didn't forget to handle reduce in any of the cases.
      assert reduced_reg is None
      return result
    reduced_layout = layout.reduce((len(layout.base_tile_shape) - 1,))
    assert reduced_layout.vector_length == 1
    reduced_regs_shape = reduced_layout.registers_shape(self.shape[:-1])
    assert math.prod(reduced_regs_shape) == 1
    reduced_result = fa.FragmentedArray(
        _registers=np.asarray(reduced_reg, dtype=object).reshape(reduced_regs_shape),
        _layout=reduced_layout,
        _is_signed=is_signed,
    )
    return result, reduced_result

  def store(self, value: fa.FragmentedArray):
    if not isinstance(value, fa.FragmentedArray):
      raise TypeError(f"TMEM stores expect a FragmentedArray, got: {value}")
    if value.shape != self.shape:
      raise ValueError(
          f"Stored array has shape {value.shape}, but TMEM has shape"
          f" {self.shape}"
      )
    if value.mlir_dtype != self.dtype:
      raise ValueError(
          f"Stored array has dtype {value.mlir_dtype}, but TMEM has dtype"
          f" {self.dtype}"
      )
    if not isinstance(value.layout, fa.TiledLayout):
      raise TypeError(f"Stored array has layout {value.layout}, but TMEM stores expect a TiledLayout")
    # TODO(olechwierowicz): `sparse_meta_layout()` does not really describe the
    # actual TMEM layout of the result of `async_copy_sparse_smem_to_tmem`.
    # As a result storing through SMEM -> Reg -> TMEM is not equivalent to
    # SMEM -> TMEM. We raise in this case to prevent inconsistent behaviour.
    # This restriction can be lifted if `TiledLayout` supports multiple
    # vector dims.
    if self.layout == sparse_meta_layout():
      raise NotImplementedError("Sparse meta layout stores unsupported.")
    packing = self.packing
    has_default_layout = self.layout == tmem_default_layout(packing=packing)
    bitwidth = utils.bitwidth(self.dtype)
    is_at_least_16b = bitwidth in {16, 32}
    if value.layout == LAYOUT and has_default_layout and is_at_least_16b:
      _store_32xcols(
          self.address, value.registers.T.reshape((4, -1)), packing
      )
    elif value.layout == self.layout.as_tiled_layout() and packing * bitwidth == 32:
      _store_32xcols_native(self.address, value.registers.reshape(-1), packing)
    # TODO(apaszke): Support the case where we have a long vector length in the
    # FA more generally, not just for 2x32b.
    # TODO(apaszke): Support a wider range of layouts when dealing with unpacking.
    # 16-bit types are special, because the store instruction can unpack them.
    elif (
        value.layout == TMEM_NATIVE_LAYOUT
        and has_default_layout
        and ((bitwidth == 16 and packing == 1) or bitwidth == 32)
    ):
      _store_32xcols_native(self.address, value.registers.reshape(-1), packing)
    elif (
        value.layout == fa.WGMMA_LAYOUT
        and self.layout == tmem_half_lane_layout(self.shape[1], packing=packing)
        and is_at_least_16b
    ):
      registers = value.registers.T.reshape(2, -1)
      registers = np.concatenate(np.split(registers, 2, axis=1), axis=0)
      _store_32xcols(self.address, registers, packing)
    elif (
        value.layout == fa_m64_collective_layout(self.shape[1])
        and self.layout == tmem_m64_collective_layout(
            self.shape[1], packing=packing
        )
        and is_at_least_16b
    ):
      _store_32xcols(self.address, value.registers.reshape(4, -1), packing)
    else:
      raise ValueError(
          f"Storing from register layout {value.layout} to TMEM layout"
          f" {self.layout} is not supported"
      )

  def _debug_print(self) -> None:
    i32 = ir.IntegerType.get_signless(32)
    num_cols = self.layout.cols_in_shape(self.shape, utils.bitwidth(self.dtype))
    lane = arith.remui(utils.thread_idx(), arith.constant(i32, utils.WARPGROUP_SIZE))
    for c in range(num_cols):
      col_addr = arith.addi(self.address, arith.constant(i32, c))
      val = _tmem_load(col_addr, "32x32b", 1, pack=False)[0]
      dtype_bitwidth = utils.bitwidth(self.dtype)
      full_packing = 32 // dtype_bitwidth
      if self.packing == 1:
        if dtype_bitwidth < 32:
          val = arith.trunci(ir.IntegerType.get_signless(dtype_bitwidth), val)
        val = utils.bitcast(val, self.dtype)
      elif self.packing == full_packing:
        val = utils.bitcast(val, ir.VectorType.get((full_packing,), self.dtype))
      else:
        raise NotImplementedError(f"Unsupported packing: {self.packing}")
      # TODO(apaszke): Make this print logical, not physical location.
      utils.debug_print(f"[{{}}, {c}]: {{}}", lane, val, uniform=False)


def _transfer_32xcols(
    base_addr: ir.Value,
    cols: int,
    atom_shape: tuple[int, int],
    tmem_packing: int,
    reg_packing: int,
) -> Iterator[tuple[ir.Value, int, int, slice]]:
  """Generates a sequence of parameters for a given TMEM read or write.

  Arguments:
    base_addr: The base address of the TMEM region.
    cols: The number of logical columns to transfer.
    atom_shape: The logical shape of the tile written by the warp in a single
      TMEM transfer.
    tmem_packing: Packing degree in TMEM. When packing is 1, but the data is
      16-bit, we expect that each transfer actually involves double the number
      of physical columns.
    reg_packing: The number of elements that fit in a single 32-bit register.
  """
  i32 = ir.IntegerType.get_signless(32)
  atom_rows, atom_cols = atom_shape
  assert cols % atom_cols == 0
  total_num = cols // atom_cols
  regs_per_instr = atom_shape[0] * atom_shape[1] // (utils.WARP_SIZE * reg_packing)
  assert 32 % atom_rows == 0
  num_row_steps = 32 // atom_rows
  # We artificially lower the instr_num compared to its limits, because higher
  # values can lead to register spills..
  max_num = 1 << (total_num.bit_length() - 1)  # power of 2 <= than total_num
  max_num = min(max_num, 32 // regs_per_instr)
  for lane_step in range(num_row_steps):
    addr_row = arith.addi(base_addr, utils.c((lane_step * atom_rows) << 16, i32))
    num_processed = 0
    instr_num = max_num
    while (remaining := total_num - num_processed) > 0:
      while instr_num > remaining:
        instr_num //= 2
      num_slice = slice(num_processed, num_processed + instr_num)
      addr_row_col = arith.addi(
          addr_row, utils.c(num_processed * atom_cols // tmem_packing, i32)
      )
      yield addr_row_col, instr_num, lane_step, num_slice
      num_processed += instr_num
    assert num_processed == total_num


def _store_32xcols(base_addr, vector_regs, tmem_packing) -> None:
  i32 = ir.IntegerType.get_signless(32)
  assert vector_regs.ndim == 2 and vector_regs.shape[0] == 4
  cols = vector_regs.shape[1] * 8

  reg_packing = 64 // utils.bitwidth(vector_regs.flat[0].type)
  if reg_packing == 1:
    store_shape = "16x256b"  # 4 threads * 64 bits per vreg = 256 bits
    regs = np.empty((4, vector_regs.shape[1], 2), dtype=object)
    c0 = arith.constant(i32, 0)
    c1 = arith.constant(i32, 1)
    for idx, vreg in np.ndenumerate(vector_regs):
      regs[(*idx, 0)] = llvm.extractelement(vreg, c0)
      regs[(*idx, 1)] = llvm.extractelement(vreg, c1)
    regs = regs.reshape(2, 2, vector_regs.shape[1], 2).swapaxes(1, 2)
    # From a single lane perspective a num tile consists of a 2x2, with the
    # minor dim traversing columns and major being 8 rows apart.
    # See https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-matrix-fragments-shape-16256b
    assert regs.shape[-2:] == (2, 2)
    assert tmem_packing == 1
    unpack = False
  elif reg_packing == 2:
    store_shape = "16x128b"  # 4 threads * 32 bits per vreg = 128 bits
    # From a single lane perspective a num tile has 2 registers, 8 rows apart.
    # See https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-matrix-fragments-shape-16128b
    regs = vector_regs.reshape(2, 2, vector_regs.shape[1]).swapaxes(1, 2)
    assert 1 <= tmem_packing <= 2
    unpack = tmem_packing == 1
  else:
    raise NotImplementedError(reg_packing)

  it = _transfer_32xcols(base_addr, cols, (16, 8), tmem_packing, reg_packing)
  for addr_row_col, instr_num, lane_step, num_slice in it:
    regs_slice = regs[lane_step, num_slice].flat
    _tmem_store(addr_row_col, store_shape, instr_num, regs_slice, unpack)


def _store_32xcols_native(base_addr, vector_regs, tmem_packing) -> None:
  i32 = ir.IntegerType.get_signless(32)
  assert vector_regs.ndim == 1
  vec_ty = ir.VectorType(vector_regs.flat[0].type)
  [vector_length] = vec_ty.shape
  elt_bitwidth = utils.bitwidth(vec_ty.element_type)
  reg_packing = 32 // elt_bitwidth
  store_atom_shape = (32, reg_packing)
  # TODO(apaszke): More general register splitting code, not just 2x32b.
  if reg_packing == 1:
    if vector_length == 2:
      # Transform data such that each reg is 32 bits wide.
      regs: list[ir.Value | None] = [None] * (len(vector_regs) * 2)
      c0 = arith.constant(i32, 0)
      c1 = arith.constant(i32, 1)
      for idx, vreg in enumerate(vector_regs):
        regs[2 * idx] = llvm.extractelement(vreg, c0)
        regs[2 * idx + 1] = llvm.extractelement(vreg, c1)
    else:
      regs = [utils.bitcast(r, i32) for r in vector_regs]
    assert tmem_packing == 1
    unpack = False
  elif reg_packing == 2:
    assert vector_length == 2
    # In this case, registers are already packed into 32-bit registers.
    regs = [utils.bitcast(r, i32) for r in vector_regs]
    if elt_bitwidth == 16:
      assert 1 <= tmem_packing <= 2
      unpack = tmem_packing == 1
    else:
      if tmem_packing == 1 and elt_bitwidth != 32:
        raise NotImplementedError(
            f"Unsupported packing: {tmem_packing} for element type {elt_bitwidth}"
        )
      assert tmem_packing == 32 // elt_bitwidth
      unpack = False
  else:
    if tmem_packing != reg_packing:
      raise NotImplementedError(
          f"Only {reg_packing} packing supported for bitwidth {elt_bitwidth},"
          f" but got TMEM packing of {tmem_packing}"
      )
    assert utils.bitwidth(vec_ty) == 32
    regs = [utils.bitcast(r, i32) for r in vector_regs]
    unpack = False
  cols = len(regs) * reg_packing
  it = _transfer_32xcols(base_addr, cols, store_atom_shape, tmem_packing, reg_packing)
  for addr_row_col, instr_num, lane_step, num_slice in it:
    assert lane_step == 0
    regs_slice = regs[num_slice]
    _tmem_store(addr_row_col, "32x32b", instr_num, regs_slice, unpack)


def _load_32xcols(base_addr, cols, dtype, tmem_packing) -> np.ndarray:
  i32 = ir.IntegerType.get_signless(32)
  vec_ty = ir.VectorType.get((2,), dtype)
  reg_packing = 32 // utils.bitwidth(dtype)
  if reg_packing == 1:
    load_shape = "16x256b"  # 4 threads * 64 bits per vreg = 256 bits
    assert tmem_packing == 1
    pack = False
  elif reg_packing == 2:
    load_shape = "16x128b"  # 4 threads * 32 bits per vreg = 128 bits
    assert 1 <= tmem_packing <= 2
    pack = tmem_packing == 1
  else:
    raise NotImplementedError(reg_packing)

  vector_regs = np.ndarray((4, cols // 8), dtype=object)

  it = _transfer_32xcols(base_addr, cols, (16, 8), tmem_packing, reg_packing)
  c0 = arith.constant(i32, 0)
  c1 = arith.constant(i32, 1)
  for addr_row_col, instr_num, lane_step, num_slice in it:
    regs = _tmem_load(addr_row_col, load_shape, instr_num, pack)
    row_slice = slice(lane_step * 2, (lane_step + 1) * 2)
    # This aliases the original array, so updates will be reflected there.
    vector_regs_update = vector_regs[row_slice, num_slice]
    assert vector_regs_update.shape == (2, instr_num), (vector_regs_update.shape, instr_num)
    if reg_packing == 1:
      regs = [llvm.bitcast(dtype, r) for r in regs]
      # From a single lane perspective a num tile consists of a 2x2, with the
      # minor dim traversing columns and major being 8 rows apart.
      # See https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-matrix-fragments-shape-16256b
      regs = np.asarray(regs, dtype=object).reshape(instr_num, 2, 2).swapaxes(0, 1)
      undef = llvm.mlir_undef(vec_ty)
      assert regs.shape == (*vector_regs_update.shape, 2)
      for idx in np.ndindex(vector_regs_update.shape):
        high_undef = llvm.insertelement(undef, regs[(*idx, 0)], c0)
        vreg = llvm.insertelement(high_undef, regs[(*idx, 1)], c1)
        vector_regs_update[idx] = vreg
    else:
      assert reg_packing == 2
      regs = [llvm.bitcast(vec_ty, r) for r in regs]
      # From a single lane perspective a num tile has 2 registers, 8 rows apart.
      # See https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-matrix-fragments-shape-16128b
      regs = np.asarray(regs, dtype=object).reshape(instr_num, 2).swapaxes(0, 1)
      vector_regs_update[...] = regs

  return vector_regs


def _load_32xcols_native(
    base_addr, cols, dtype, tmem_packing, vector_length, reduce: LoadReduceOp | None
) -> tuple[np.ndarray, ir.Value | None]:
  i32 = ir.IntegerType.get_signless(32)
  vec_ty = ir.VectorType.get((vector_length,), dtype)
  reg_packing = 32 // utils.bitwidth(dtype)
  assert vector_length % reg_packing == 0
  load_shape = "32x32b"
  load_atom_shape = (32, reg_packing)
  if reg_packing == 2:
    assert 1 <= tmem_packing <= 2
    pack = tmem_packing == 1
  else:
    if tmem_packing != reg_packing:
      raise NotImplementedError(
          f"Only {reg_packing} supported for element type {dtype}, but got"
          f" TMEM packing of {tmem_packing}"
      )
    pack = False

  it = _transfer_32xcols(base_addr, cols, load_atom_shape, tmem_packing, reg_packing)
  c0 = arith.constant(i32, 0)
  c1 = arith.constant(i32, 1)
  regs = [None] * (cols // reg_packing)
  red_reg = None
  for addr_row_col, instr_num, lane_step, num_slice in it:
    assert lane_step == 0, lane_step
    instr_regs = _tmem_load(addr_row_col, load_shape, instr_num, pack, reduce, dtype)
    if reduce:
      *instr_regs, instr_red_reg = instr_regs
      instr_red_reg = utils.bitcast(instr_red_reg, dtype)
      if red_reg is None:
        red_reg = instr_red_reg
      elif isinstance(dtype, ir.F32Type):
        # abs is applied by the TMEM load, so both red_regs are non-negative.
        match reduce:
          case "min" | "absmin":
            red_reg = arith.minimumf(red_reg, instr_red_reg)
          case "max" | "absmax":
            red_reg = arith.maximumf(red_reg, instr_red_reg)
          case _:
            raise ValueError(f"Unsupported reduction kind: {reduce}")
      elif isinstance(dtype, ir.IntegerType):
        match reduce:
          case "min":
            red_reg = arith.minsi(red_reg, instr_red_reg)
          case "max":
            red_reg = arith.maxsi(red_reg, instr_red_reg)
          case "absmin":
            red_reg = arith.minui(red_reg, instr_red_reg)
          case "absmax":
            red_reg = arith.maxui(red_reg, instr_red_reg)
          case _:
            raise ValueError(f"Unsupported reduction kind: {reduce}")
      else:
        raise ValueError(f"Unsupported reduction dtype: {dtype}")
    if reg_packing == 1 and vector_length == 2:
      regs[num_slice] = [llvm.bitcast(dtype, r) for r in instr_regs]
    else:
      regs[num_slice] = [utils.bitcast(r, vec_ty) for r in instr_regs]

  if reg_packing == 1 and vector_length == 2:
    vector_regs = np.ndarray((cols // 2,), dtype=object)
    undef = llvm.mlir_undef(vec_ty)
    for idx in range(vector_regs.size):
      high_undef = llvm.insertelement(undef, regs[2 * idx], c0)
      vreg = llvm.insertelement(high_undef, regs[2 * idx + 1], c1)
      vector_regs[idx] = vreg
  else:
    assert vector_length == reg_packing
    vector_regs = np.asarray(regs, dtype=object)

  if red_reg is not None:
    red_reg = vector.broadcast(ir.VectorType.get((1,), dtype), red_reg)

  return vector_regs, red_reg


def commit_tmem() -> None:
  utils.inline_ptx("tcgen05.wait::st.sync.aligned;", convergent=True)
  utils.warpgroup_barrier()


def wait_load_tmem() -> None:
  utils.inline_ptx("tcgen05.wait::ld.sync.aligned;", convergent=True)
  utils.warpgroup_barrier()


def _tcgen05_cp(
    shape: str,
    tmem_addr: ir.Value,
    smem_desc: ir.Value,
    multicast: str | None = None,
    collective: bool = False,
) -> None:
  cta_group = "2" if collective else "1"
  mc = f".{multicast}" if multicast else ""
  ptx = f"tcgen05.cp.cta_group::{cta_group}.{shape}{mc} [$0], $1;"
  utils.inline_ptx(ptx, tmem_addr, smem_desc)


def async_copy_scales_smem_to_tmem(
    smem_ref: ir.Value, tmem_ref: TMEMRef, collective: bool = False
) -> None:
  """Asynchronously copies the scale data from SMEM to TMEM.

  The result of the copy can be awaited by calling ``commit_arrive`` and waiting
  on the chosen ``Barrier``. However, if TMEM reference is to be consumed by a
  MMA issued in the same thread, no additional synchronization is needed.

  Three TMEM layouts are supported:

  **scales_layout()**: The standard layout for A and B scales. The ``smem_ref``
  must be contiguous with shape ``(MN // 128, K // 4, 32, 16)`` for 8-bit
  scales (here MN is the non-contracting dimension, padded to a multiple of
  128), matching the scale layout for .scale_vec::1X. See
  https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-mma-scale-factor-a-layout-1x
  for more details. If you have a (MN, K // 32) array of scales in JAX (where
  MN is divisible by 32 and K is divisible by 128), you can prepare it this
  way (pad_mn = (MN + 127) // 128 * 128)::

      jnp.pad(scales, ((0, pad_mn - mn), (0, 0)))
        .reshape(pad_mn // 128, 4, 32, k // 4, 4)
        .transpose(0, 3, 2, 1, 4)
        .reshape(pad_mn // 128, k // 4, 32, 16)

  The TMEM ref is expected to have shape ``(pad_mn, K // 32)`` and the layout
  created by ``scales_layout()``.

  **b_scales_m64_collective_layout()**: Used for B scales in 2CTA block-scaled
  MMA with M=128 (64 per CTA). Note that both the SMEM and TMEM layout need N to
  be treated as padded to 256. The ``smem_ref`` must be contiguous with shape
  ``(1, K // 4, 64, 16)``. The TMEM ref is expected to have shape
  ``(256, K // 32)``, no matter how long N is. If you have a (N, K // 32)
  array of B scales in JAX (where N is a multiple of 64), you can prepare them
  this way (columns_per_cta = N // 64)::

      jnp.pad(
          scales.reshape(2, columns_per_cta, 32, k // 4, 4)
          .transpose(3, 0, 2, 1, 4)
          .reshape(1, k // 4, 64, columns_per_cta * 4),
          ((0, 0), (0, 0), (0, 0), (0, 16 - columns_per_cta * 4)),
      )

  **scales_128_lane_layout()**: Used for A scales in the 128-lane configuration
  (sm_107f only). This is the standard fully packed TMEM layout, so the scales
  are copied like any other 8-bit operand: the TMEM ref is expected to have
  shape ``(128, K // block_size)`` and the ``smem_ref`` must have shape
  ``(16, (K // block_size) // 16, 8, 16)``, i.e. the array of scales in
  unswizzled ``(8, 16)`` tiles, which requires ``K // block_size`` to be a
  multiple of 16. No host-side formatting is needed if the scales are loaded
  into SMEM with ``gmem_transform=TileTransform((8, 16))``.
  """
  i32 = ir.IntegerType.get_signless(32)
  smem_ty = ir.MemRefType(smem_ref.type)
  if (dtype := smem_ty.element_type) != tmem_ref.dtype:
    raise ValueError(f"Incompatible dtypes: SMEM has {dtype}, TMEM has {tmem_ref.dtype}")
  if dtype not in {
      ir.Float8E8M0FNUType.get(),
      ir.Float8E4M3FNType.get(),
      ir.Float8E5M3FNUType.get(),
  }:
    raise ValueError(
        f"Unsupported dtype: {dtype}, only f8e8m0fnu, f8e4m3fn, and f8e5m3fnu"
        " are supported"
    )
  if tmem_ref.layout == scales_128_lane_layout():
    # The 128-lane layout is the standard fully packed TMEM layout, so this is
    # a regular unswizzled operand copy.
    async_copy_smem_to_tmem(smem_ref, tmem_ref, swizzle=16, collective=collective)
    return
  if tmem_ref.shape[0] % TMEM_ROWS:
    raise ValueError(f"TMEM reference must have a multiple of {TMEM_ROWS} rows, but got {tmem_ref.shape[0]}")
  if tmem_ref.shape[1] % 4:
    raise ValueError(f"TMEM reference must have a multiple of 4 columns, but got {tmem_ref.shape[1]}")

  smem_shape = tuple(smem_ty.shape)
  strides, _ = smem_ty.get_strides_and_offset()
  # TODO(apaszke): This should only matter for the two minor dims.
  if strides != utils.get_contiguous_strides(smem_shape):
    raise ValueError("Only copies from contiguous SMEM references are supported")

  if tmem_ref.layout == b_scales_m64_collective_layout():
    k_tiles = tmem_ref.shape[1] // 4
    expected_smem_shape = (1, k_tiles, 64, 16)
    if smem_shape != expected_smem_shape:
      raise NotImplementedError(
          f"SMEM has shape {smem_shape}, but expected {expected_smem_shape} for"
          f" TMEM ref shape {tmem_ref.shape}"
      )
    k_tile_stride_i32 = strides[1] // 4
    for k_tile in range(k_tiles):
      load_ptr = utils.getelementptr(
          utils.memref_ptr(smem_ref), [k_tile * k_tile_stride_i32], i32
      )
      store_addr = arith.addi(
          tmem_ref.address, arith.constant(i32, 4 * k_tile),
      )
      desc = mma_utils.encode_descriptor(load_ptr, 0, 8 * 16, swizzle=None)
      _tcgen05_cp(
          "64x128b", store_addr, desc, multicast="warpx2::01_23", collective=collective,
      )
    return

  if tmem_ref.layout != scales_layout():
    raise ValueError(
        f"TMEM layout {tmem_ref.layout} is not supported for scale copies. Only"
        " scales_layout(), b_scales_m64_collective_layout() and"
        " scales_128_lane_layout() are supported."
    )

  expected_smem_shape = (tmem_ref.shape[0] // TMEM_ROWS, tmem_ref.shape[1] // 4, 32, 16)
  if smem_shape != expected_smem_shape:
    raise NotImplementedError(
        f"SMEM has {smem_shape}, but expected {expected_smem_shape} for TMEM"
        f" ref shape {tmem_ref.shape}"
    )
  mn_tile_stride, k_tile_stride = strides[:2]
  # One tile of scales has 128 bytes.
  if mn_tile_stride % 128 or k_tile_stride % 128:
    raise ValueError("Scale tile strides must be a multiple of 128")
  mn_tile_stride_i32 = mn_tile_stride // 4
  k_tile_stride_i32 = k_tile_stride // 4
  # TODO(apaszke): Need to figure out the TMEM layout otherwise and MMA doesn't
  # support it anyway.
  if smem_shape[0] > 2:
    raise NotImplementedError("Only M/N up to 256 supported")
  for mn_tile, k_tile in np.ndindex(smem_shape[:2]):
    load_ptr = utils.getelementptr(
        utils.memref_ptr(smem_ref),
        [mn_tile * mn_tile_stride_i32 + k_tile * k_tile_stride_i32],
        i32,
    )
    # NOTE: The tiles are MN-minor in TMEM, but MN-major (logically) in SMEM.
    store_addr = arith.addi(
        tmem_ref.address,
        arith.constant(i32, 4 * smem_shape[0] * k_tile + 4 * mn_tile),
    )
    # The "core matrix" here is the same as in MMA: 8x(16 bytes).
    desc = mma_utils.encode_descriptor(load_ptr, 0, 8 * 16, swizzle=None)
    _tcgen05_cp(
        "32x128b", store_addr, desc, multicast="warpx4", collective=collective,
    )


def async_copy_sparse_metadata_smem_to_tmem(
    smem_ref: ir.Value, tmem_ref: TMEMRef, collective: bool = False
) -> None:
  i8 = ir.IntegerType.get_signless(8)
  i32 = ir.IntegerType.get_signless(32)
  smem_ty = ir.MemRefType(smem_ref.type)
  if (dtype := smem_ty.element_type) != tmem_ref.dtype:
    raise ValueError(f"Incompatible dtypes: SMEM has {dtype}, TMEM has {tmem_ref.dtype}")
  if dtype != ir.IntegerType.get_signless(2):
    raise NotImplementedError(f"Unsupported dtype: {dtype}, only i2 supported")
  if tmem_ref.shape[0] % 128:
    raise ValueError(f"TMEM reference must have a multiple of 128 rows, but got {tmem_ref.shape[0]}")
  if tmem_ref.shape[1] % 64:
    raise ValueError(f"TMEM reference must have a multiple of 64 colums, but got {tmem_ref.shape[1]}")
  if tmem_ref.layout != sparse_meta_layout():
    raise ValueError(f"TMEM layout {tmem_ref.layout} is not supported")
  smem_shape = tuple(smem_ty.shape)
  expected_smem_shape = (tmem_ref.shape[0] // 128, tmem_ref.shape[1] // 64, 128, 64)
  if smem_shape != expected_smem_shape:
    raise NotImplementedError(
        f"SMEM has {smem_shape}, but expected {expected_smem_shape} for TMEM"
        f" ref shape {tmem_ref.shape}"
    )
  strides, _ = smem_ty.get_strides_and_offset()
  if strides != utils.get_contiguous_strides(smem_shape):
    raise ValueError("Only copies from contiguous SMEM references are supported")
  if expected_smem_shape[0] != 1:
    raise NotImplementedError("Only M=128 supported")
  k_tile_stride = strides[1]
  if k_tile_stride % 16:
    raise ValueError("K tile stride must be a multiple of 16")
  k_tile_byte_stride = k_tile_stride // 4
  for k_tile in range(expected_smem_shape[1]):
    load_ptr = utils.getelementptr(
        utils.memref_ptr(smem_ref), [k_tile * k_tile_byte_stride], i8
    )
    store_ptr = arith.addi(tmem_ref.address, arith.constant(i32, 4 * k_tile))
    # The "core matrix" here is the same as in MMA: 8x(16 bytes).
    desc = mma_utils.encode_descriptor(load_ptr, 0, 8 * 16, swizzle=None)
    _tcgen05_cp("128x128b", store_ptr, desc, collective=collective)


def async_copy_smem_to_tmem(
    smem_ref: ir.Value,
    tmem_ref: TMEMRef,
    swizzle: int,
    collective: bool = False,
) -> None:
  i8 = ir.IntegerType.get_signless(8)
  i32 = ir.IntegerType.get_signless(32)
  smem_ty = ir.MemRefType(smem_ref.type)
  if (dtype := smem_ty.element_type) != tmem_ref.dtype:
    raise ValueError(f"Incompatible dtypes: SMEM has {dtype}, TMEM has {tmem_ref.dtype}")
  if swizzle not in {16, 32, 64, 128}:
    raise ValueError(f"Unsupported swizzle, expected 16, 32, 64 or 128, but got: {swizzle}")
  bitwidth = utils.bitwidth(dtype)
  if tmem_ref.packing != 32 // bitwidth:
    raise ValueError(
        "tcgen05.cp only supports fully packed TMEM references"
        f" (packing={32 // bitwidth}), but got packing={tmem_ref.packing}"
    )
  if tmem_ref.shape[0] != TMEM_ROWS:
    raise ValueError(
        f"TMEM reference must have {TMEM_ROWS} rows, but got {tmem_ref.shape[0]}"
    )
  if tmem_ref.layout != tmem_default_layout(packing=tmem_ref.packing):
    raise ValueError(
        f"Only standard TMEM layout is supported, got: {tmem_ref.layout}"
    )
  swizzle_elems = 8 * swizzle // bitwidth
  expected_smem_shape = utils.tile_shape(tmem_ref.shape, (8, swizzle_elems))
  smem_shape = tuple(smem_ty.shape)
  if smem_shape != expected_smem_shape:
    raise ValueError(
        f"SMEM has shape {smem_shape}, but expected {expected_smem_shape} for"
        f" TMEM shape {tmem_ref.shape} with swizzle={swizzle}"
    )
  strides, _ = smem_ty.get_strides_and_offset()
  row_tile_stride, col_tile_stride, inner_row_stride, inner_col_stride = strides
  if inner_col_stride != 1 or inner_row_stride != swizzle_elems:
    raise ValueError("The SMEM tiles must be contiguous")
  # Make sure strides are a multiple of the byte packing for narrow types.
  byte_packing = max(8 // bitwidth, 1)
  assert row_tile_stride % byte_packing == 0
  assert col_tile_stride % byte_packing == 0

  # Figure out the matrix descriptor parameters (LBO/SBO)
  # The copy happens using the usual "core matrix" structure: a memory region
  # describing a 8x128bit matrix. LBO describes how far apart from each other
  # are consecutive matrices along the minor dimension (in our case the minor
  # dim is contiguous, so exactly 128 bit = 16 bytes apart). SBO describes how
  # far apart is the beginning of the next matrix along the major dimension.
  # We use a tiling of 8, so it is simply the tile stride.
  leading_byte_offset = 16
  stride_byte_offset = row_tile_stride * bitwidth // 8
  assert tmem_ref.shape[1] * bitwidth // 8 >= 16
  if swizzle == 16:
    cp_shape = "128x128b"
    cp_cols_bytes = 16  # 128 bit = 16 bytes
  else:
    cp_shape = "128x256b"
    cp_cols_bytes = 32  # 256 bit = 32 bytes

  minor_elems_per_cp = cp_cols_bytes * 8 // bitwidth
  num_smem_minor_tiles = smem_shape[1]
  cps_per_smem_minor_tile = swizzle_elems // minor_elems_per_cp
  col_tile_byte_stride = col_tile_stride * bitwidth // 8
  smem_base_ptr = utils.memref_ptr(smem_ref)
  for smem_minor_tile in range(num_smem_minor_tiles):
    for cp_idx in range(cps_per_smem_minor_tile):
      smem_byte_offset = (
          smem_minor_tile * col_tile_byte_stride + cp_idx * cp_cols_bytes
      )
      load_ptr = utils.getelementptr(smem_base_ptr, [smem_byte_offset], i8)
      tmem_cols_per_cp = cp_cols_bytes // 4
      tmem_col = (
          smem_minor_tile * cps_per_smem_minor_tile + cp_idx
      ) * tmem_cols_per_cp
      store_addr = arith.addi(tmem_ref.address, arith.constant(i32, tmem_col))
      desc = mma_utils.encode_descriptor(
          load_ptr, leading_byte_offset, stride_byte_offset, swizzle
      )
      _tcgen05_cp(cp_shape, store_addr, desc, collective=collective)
