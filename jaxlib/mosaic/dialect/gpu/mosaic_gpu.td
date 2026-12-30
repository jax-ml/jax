/* Copyright 2024 The JAX Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#ifndef THIRD_PARTY_PY_JAX_JAXLIB_MOSAIC_DIALECT_GPU_MOSAIC_GPU_TD_
#define THIRD_PARTY_PY_JAX_JAXLIB_MOSAIC_DIALECT_GPU_MOSAIC_GPU_TD_

include "mlir/Dialect/LLVMIR/LLVMOpBase.td"
include "mlir/Dialect/LLVMIR/BasicPtxBuilderInterface.td"
include "mlir/Interfaces/ControlFlowInterfaces.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/BuiltinAttributeInterfaces.td"
include "mlir/IR/BuiltinTypeInterfaces.td"
include "mlir/IR/CommonAttrConstraints.td"
include "mlir/IR/CommonTypeConstraints.td"
include "mlir/IR/DialectBase.td"
include "mlir/IR/EnumAttr.td"
include "mlir/IR/OpBase.td"

def MosaicGPU_Dialect : Dialect {
  let name = "mosaic_gpu";
  let cppNamespace = "::mosaic_gpu";
  let hasTypes = 1;
  let hasAttributes = 1;
  let useStrictPropertiesInAssemblyFormat = 1;
  let useDefaultOperationRegistration = 1;
  let hasInitializer = 0;
}

class MosaicGPU_Type<string name, string mnemonic_, list<Trait> traits = []>
    : TypeDef<MosaicGPU_Dialect, name, traits> {
  let mnemonic = mnemonic_;
}

class MosaicGPU_Attr<string name, string mnemonic_, list<Trait> traits = []>
    : AttrDef<MosaicGPU_Dialect, name, traits> {
  let mnemonic = mnemonic_;
}

def MosaicGPU_Barrier : MosaicGPU_Type<"Barrier", "barrier", [MemRefElementTypeInterface]> {
  let summary = "A barrier to use for synchronizing threads";
  let description = [{
    A barrier to use for synchronizing threads.

    `orders_tensor_core` indicates whether the barrier can be used for ordering
    tensor core operations.
  }];
  let parameters = (ins
    DefaultValuedParameter<"bool", "false">:$orders_tensor_core
  );
  let assemblyFormat = [{
    (`<` `orders_tensor_core` `=` $orders_tensor_core^ `>`)?
  }];
}

def LLVM_PointerShared : LLVM_PointerInAddressSpace<3>;

def MosaicGPU_InitializeBarrierOp : Op<MosaicGPU_Dialect, "initialize_barrier",
                                      []> {
  let summary = "Initializes barrier objects at specified location.";
  let description = [{
    Initializes `num_barriers` barriers each meant to synchronize exactly
    `arrival_count` threads.

    `base_pointer` must be a pointer to a shared memory location.
  }];

  let arguments = (ins
    LLVM_PointerShared:$base_pointer,
    ConfinedAttr<I64Attr, [IntPositive]>:$arrival_count,
    ConfinedAttr<I32Attr, [IntPositive]>:$num_barriers,
    BoolAttr:$orders_tensor_core
  );
}

def MosaicGPU_ArriveOp : Op<MosaicGPU_Dialect, "arrive", []> {
  let summary = "Executes an arrive operation on the given barrier.";

  let arguments = (ins
    MemRefRankOf<[MosaicGPU_Barrier], [0]>:$barrier,
    BoolAttr:$orders_tensor_core,
    PtxPredicate:$predicate
  );
}

def MosaicGPU_ArriveExpectTxOp : Op<MosaicGPU_Dialect, "arrive_expect_tx", []> {
  let summary = "Executes an arrive.expect_tx operation on the given barrier.";
  let description = [{
     Executes an arrive.expect_tx operation on the given barrier.

    `expect_tx` must be positive or 0. If `expect_tx` is negative, behavior is undefined.
  }];

  let arguments = (ins
    MemRefRankOf<[MosaicGPU_Barrier], [0]>:$barrier,
    I32:$expect_tx);

  let assemblyFormat = [{
    `barrier` `(` $barrier `:` type($barrier) `)`
    $expect_tx
    attr-dict
  }];
}

def MosaicGPU_TryClusterCancelOp : Op<MosaicGPU_Dialect, "try_cluster_cancel", []> {
  let summary = "Initiates an async request to claim a new work unit from the grid.";
  let description = [{
    It allows an SM to dynamically acquire work by atomically canceling the launch
    of a pending cluster from the grid and claiming its CTA ID as the next unit
    of work.
  }];

  let arguments = (ins
    MemRefRankOf<[I8], [1]>:$cancellation_result,
    MemRefRankOf<[MosaicGPU_Barrier], [0]>:$barrier,
    PtxPredicate:$predicate
  );

  let hasVerifier = 1;
}

def MosaicGPU_QueryClusterCancelOp : Op<MosaicGPU_Dialect, "query_cluster_cancel", []> {
  let summary = "Decodes the result of a `try_cluster_cancel` operation.";
  let description = [{
    It interprets the 16-byte opaque response written to shared memory by a
    completed `try_cluster_cancel` call to determine if a new work unit was
    successfully claimed.

    If `success` is true, then `x`, `y`, and `z` are set to the CTA ID of the
    first CTA that is part of the cluster that was claimed.
  }];

  let arguments = (ins
    MemRefRankOf<[I8], [1]>:$cancellation_result
  );

  let results = (outs
    I32:$x,
    I32:$y,
    I32:$z,
    I1:$success
  );

  let hasVerifier = 1;
}

def MosaicGPU_WGStridedFragLayout : AttrDef<MosaicGPU_Dialect, "WGStridedFragLayout", []> {
  let summary = "Annotates an array that can be collapsed to 1D and sharded across threads.";
  let description = [{
    This layout is typically used when working with pointwise operations, or
    other operations with trivial data dependency patterns.

    The layout holds the shape of the nD array it is meant to annotate, and a
    vector size representing the number of contiguous elements sharded to each
    thread.
  }];

  let parameters = (ins "::mlir::DenseI64ArrayAttr":$shape, "int":$vector_size);
  let mnemonic = "WGStridedFragLayout";
  let assemblyFormat = "`<` $shape`,` $vector_size `>`";
}

def MosaicGPU_WGSplatFragLayout : AttrDef<MosaicGPU_Dialect, "WGSplatFragLayout", []> {
  let summary = "Annotates an array that is the result of a splat.";
  let description = [{
    This layout is used to handle splat values. In this case, each thread in
    the warpgroup gets a single copy of the value.

    The layout holds the shape that the initial scalar is splatted to.
  }];

  let parameters = (ins "::mlir::DenseI64ArrayAttr":$shape);
  let mnemonic = "WGSplatFragLayout";
  let assemblyFormat = "`<` $shape `>`";
}

def MosaicGPU_Replicated : AttrDef<MosaicGPU_Dialect, "Replicated", []> {
  let summary = "Indicates a replicated dimension in a tiled layout.";
  let description = [{
    See mosaic/gpu/fragmented_array.py -> Replicated for more details.
  }];

  let parameters = (ins "int":$times);
  let mnemonic = "Replicated";
  let assemblyFormat = "`<` `times` `=` $times `>`";
}

def MosaicGPU_TiledLayout : AttrDef<MosaicGPU_Dialect, "TiledLayout", []> {
  let summary = "A layout derived from a tiling expression.";
  let description = [{
    See mosaic/gpu/fragmented_array.py -> TiledLayout for more details.
  }];

  let parameters = (ins
    "::mlir::ArrayAttr":$tiling,
    "::mlir::ArrayAttr":$warp_dims,
    "::mlir::ArrayAttr":$lane_dims,
    "int":$vector_dim
  );
  let mnemonic = "TiledLayout";
  let assemblyFormat = "`<` $tiling `,` `warp_dims` `=` $warp_dims `,` "
      "`lane_dims` `=` $lane_dims `,` `vector_dim` `=` $vector_dim `>`";
}


// Note: This duplicates the Dimension enum in mlir/Dialect/GPU/IR/GPUOps.td
// but it was not possible to reuse that definition. Including that file
// pulls in ops definitions that we don't want and they fail to compile.
def MosaicGPU_Dimension : I32EnumAttr<"Dimension",
    "a dimension, either 'x', 'y', or 'z'",
    [
      I32EnumAttrCase<"x", 0>,
      I32EnumAttrCase<"y", 1>,
      I32EnumAttrCase<"z", 2>
    ]>{
  let cppNamespace = "::mosaic_gpu";
}

def MosaicGPU_SwizzlingMode : I32EnumAttr<"SwizzlingMode",
    "What swizzling to use for a memory access.",
    [
      I32EnumAttrCase<"kNoSwizzle", 16>,
      I32EnumAttrCase<"k32ByteSwizzle", 32>,
      I32EnumAttrCase<"k64ByteSwizzle", 64>,
      I32EnumAttrCase<"k128ByteSwizzle", 128>
    ]>{
  let cppNamespace = "::mosaic_gpu";
}

def MosaicGPU_TMAReduction : I32EnumAttr<"TMAReduction",
    "Reduction operation for TMA.",
    [
      I32EnumAttrCase<"Add", 0, "add">,
      I32EnumAttrCase<"Min", 1, "min">,
      I32EnumAttrCase<"Max", 2, "max">,
      I32EnumAttrCase<"Inc", 3, "inc">,
      I32EnumAttrCase<"Dec", 4, "dec">,
      I32EnumAttrCase<"And", 5, "and">,
      I32EnumAttrCase<"Or", 6, "or">,
      I32EnumAttrCase<"Xor", 7, "xor">,
      I32EnumAttrCase<"Umin", 8, "umin">,
      I32EnumAttrCase<"Umax", 9, "umax">,
      I32EnumAttrCase<"Smin", 10, "smin">,
      I32EnumAttrCase<"Smax", 11, "smax">
    ]>{
  let cppNamespace = "::mosaic_gpu";
}

def MosaicGPU_TMEMLoadReduction : I32EnumAttr<"TMEMLoadReduction",
    "Reduction operation for load reduce.",
    [
      I32EnumAttrCase<"Min", 0, "min">,
      I32EnumAttrCase<"Max", 1, "max">,
      I32EnumAttrCase<"AbsMin", 2, "absmin">,
      I32EnumAttrCase<"AbsMax", 3, "absmax">
    ]>{
  let cppNamespace = "::mosaic_gpu";
}

def TileTransformAttr : MosaicGPU_Attr<"TileTransform", "tile"> {
  let parameters = (ins "::mlir::DenseI32ArrayAttr":$tiling);
  let summary = "Specifies a transform that tiles suffix dimensions of a memref in SMEM.";
  let description = [{
    For example, given a memref of shape (5, 128, 128) and a tiling of (64, 32),
    the shape of the result will be (5, 2, 4, 64, 32). The shape always ends
    with the tile shape, and the size of tiled dimensions is divided by the tile
    size. This is especially useful for swizzled WGMMA, which expect tiled
    layouts in shared memory.

    Each tiled dimension must have a size that is either smaller than the
    corresponding tile size or a multiple of the tile size.
  }];
  let assemblyFormat = "`<` $tiling `>`";
}

def SwizzleTransformAttr : MosaicGPU_Attr<"SwizzleTransform", "swizzle"> {
  let parameters = (ins "SwizzlingModeAttr":$swizzle);

  let summary = "Specifies a swizzle transform of a memref in SMEM.";
  let assemblyFormat = "`<` $swizzle `>`";
}

def MosaicGPU_CopyPartitionAttrInterface : AttrInterface<"CopyPartition"> {
  let cppNamespace = "::mosaic_gpu";
  let description = [{
    Base interface for copy partition strategies.
  }];
}

def MosaicGPU_CopyReplicatedAttr : AttrDef<MosaicGPU_Dialect, "CopyReplicated",
      [MosaicGPU_CopyPartitionAttrInterface]> {
  let mnemonic = "copy_replicated";
  let summary = "A replicated copy partition";
}

def MosaicGPU_CopyPartitionedAttr : AttrDef<MosaicGPU_Dialect, "CopyPartitioned",
      [MosaicGPU_CopyPartitionAttrInterface]> {
  let mnemonic = "copy_partitioned";
  let summary = "A partitioned copy partition";
  let parameters = (ins "int":$axis);
  let assemblyFormat = "`<` `axis` `=` $axis `>`";
}

def MosaicGPU_OOBFillMode : I32EnumAttr<"OOBFillMode",
    "Out of bounds fill mode for TMA.",
    [
      I32EnumAttrCase<"kUndefined", 0, "undefined">,
      I32EnumAttrCase<"kPromiseInBounds", 1, "promise_in_bounds">,
      I32EnumAttrCase<"kZeros", 2, "zeros">
    ]>{
  let cppNamespace = "::mosaic_gpu";
}

def MosaicGPU_B6x16P32 : MosaicGPU_Type<"B6x16P32", "b6x16_p32", [MemRefElementTypeInterface]> {
  let summary = "Packs 16x6-bit values along with 32-bit padding in a 128-bit element.";
  let parameters = (ins "::mlir::Type":$element_type);
  let assemblyFormat = "`<` $element_type `>`";
  let genVerifyDecl = 1;
}
def MosaicGPU_P2B6 : MosaicGPU_Type<"P2B6", "p2b6", [MemRefElementTypeInterface]> {
  let summary = "An 8-bit type that holds a 6-bit value in its low bits.";
  let parameters = (ins "::mlir::Type":$element_type);
  let assemblyFormat = "`<` $element_type `>`";
  let genVerifyDecl = 1;
}

def MosaicGPU_AsyncLoadOp : Op<MosaicGPU_Dialect, "async_load",
      [AttrSizedOperandSegments]> {
  let summary = "Schedules an async load of a MemRef from GMEM to SMEM";
  let description = [{
    Schedules an async copy of the contents of the `source` MemRef in GMEM to
    the `destination` MemRef in SMEM. The `destination` MemRef in SMEM must be
    contiguous.

    Upon completion of the copy, the `complete-tx(complete-count)` operation
    will be executed on the provided `barrier`, if one is given.

    The `barrier` is required on Hopper and newer GPUs, which use the TMA
    implementation, and must be omitted on pre-Hopper GPUs, which use the
    `cp.async` implementation. In that case, completion is tracked via cp.async
    commit groups and has to be awaited with `nvvm.cp_async_wait_group` rather
    than the barrier. When the `barrier` is omitted, `collective` and
    `leader_tracked` must not be set, and `oob_fill_mode` must be
    `promise_in_bounds`.

    The `indices` and `slice_lengths` inputs define what slice of the GMEM
    `source` corresponds to the SMEM `destination`. Both `indices` and
    `slice_lengths` must have a length equal to the rank of the `source`. The
    values in `indices` are the starting indices of each dimension and the
    values in `slice_lengths` are the lengths. Providing -1 in `slice_lengths`
    indicates that the slice length is 1 and that the corresponding dimension
    should be collapsed and does not appear in the `destination` MemRef.
    If an index is a vector of ints, its elements serve as GMEM indices from
    which the data should be gathered from GMEM. In this case, the
    `slice_lengths` must have a value equal to the size of the vector. Only one
    index may be a vector.

    The data is written in row-major order to the contiguous SMEM `destination`.
    The `source` data does not need to be contiguous, except for the last
    (and minor-most) dimension.

    The `collective` attribute can be provided to use TMA multicast to more
    efficiently load the GMEM data in cases where multiple thread blocks are
    grouped together in a cluster and need to load the same data. Each block in
    a cluster will first load a slice from GMEM to SMEM and then the slices will
    be multicast to all other blocks in the cluster. In this way TMA multicast
    guarantees L2 cache hits. The `collective` attribute is the list of
    cluster dimensions along which to partition the input data loads. Only
    supported with TMA (Hopper and newer).

    The `leader_tracked` attribute can be provided to only track the completion
    of the copy in the leader block in the cluster. If `CopyPartitioned(axis)`,
    performs a partitioned collective copy along the given axis. If
    `CopyReplicated`, all blocks load the same data. Only supported with TMA
    (Hopper and newer).

    The `oob_fill_mode` attribute controls the behavior of out-of-bounds
    accesses. `zeros` and `undefined` are only supported with TMA (Hopper and
    newer); the `cp.async` implementation only supports `promise_in_bounds`.

    The `predicate` allows scheduling the transfer conditionally.

    The `gmem_peer_id` parameter specifies a particular device id to load from
    in a multi-GPU setting.
  }];

  let arguments = (ins
    AnyMemRef:$source,
    AnyMemRef:$destination,
    Optional<MemRefRankOf<[MosaicGPU_Barrier], [0]>>:$barrier,
    Variadic<AnyTypeOf<[I32, VectorOfRankAndType<[1], [I32, I16, I8]>]>>:$indices,
    OptionalAttr<MosaicGPU_CopyPartitionAttrInterface>:$leader_tracked,
    PtxPredicate:$predicate,
    Optional<I32>:$gmem_peer_id,

    // Attributes
    DenseI64ArrayAttr:$slice_lengths,
    TypedArrayAttrBase<MosaicGPU_Dimension, "dimensions">:$collective,
    DefaultValuedAttr<MosaicGPU_OOBFillMode, "OOBFillMode::kZeros">:$oob_fill_mode
  );

  let hasVerifier = 1;
}

def MosaicGPU_AsyncLoadIm2colOp : Op<MosaicGPU_Dialect, "async_load_im2col",
      [AttrSizedOperandSegments]> {
  let summary = "Schedules an async im2col load of a MemRef from GMEM to SMEM";
  let description = [{
    Schedules an async im2col copy of the contents of the `source` MemRef in
    GMEM to the `destination` MemRef in SMEM. Each row of `destination` receives
    the channels of one pixel of one window in `source`. The `destination`
    MemRef in SMEM must be contiguous.

    Upon completion of the copy, the `complete-tx(complete-count)` operation
    will be executed on the provided `barrier`.

    - `source` is a batch of channels-last images of shape `(N, W, C)`,
      `(N, H, W, C)` or `(N, D, H, W, C)` (rank 3, 4 or 5) with an element
      bitwidth of at least 8.
    - `destination` has shape `(*rows, cols)` of rank at least 2. Its leading
      dimensions are flattened into `prod(rows)` windows (in `[1, 1024]`) of
      `cols` channels each (in `[1, 256]`), where `cols` has a bytewidth
      divisible by 16.
    - `window_lower_bounds` and `window_upper_bounds` give, for each spatial
      dimension `i` of size `S`, the `(lo, hi)` bounds such that windows start
      at positions `lo`, `lo + s`, `lo + 2 * s`, ... below `S + hi`, where `s`
      is `window_strides[i]`, with the image implicitly zero-padded outside
      `[0, S)`. Each bound must fit in a signed `16 / (rank - 2)`-bit integer.
    - `indices` has length equal to the rank of `source` and specifies
      `(n, *start, c)`: the batch index and start position of the window loaded
      into the first row, and the first channel to load. Each subsequent row
      takes the next window in row-major order over `(n, *start)`, so a copy can
      span several images. Rows past the last image are zero-filled.
    - `filter_offsets` has length `rank - 2` and selects the pixel to load
      within each window as an offset in `[0, 2**(16 / (rank - 2)) - 1]` from
      the window's start position.
    - `window_strides` has length `rank - 2` and gives the step in `[1, 8]`
      between consecutive window start positions along each spatial dimension.

    The `predicate` allows scheduling the transfer conditionally.
  }];

  let arguments = (ins
    AnyMemRef:$source,
    AnyStaticShapeMemRef:$destination,
    MemRefRankOf<[MosaicGPU_Barrier], [0]>:$barrier,
    Variadic<I32>:$indices,
    Variadic<I16>:$filter_offsets,
    PtxPredicate:$predicate,

    // Attributes
    DenseI64ArrayAttr:$window_lower_bounds,
    DenseI64ArrayAttr:$window_upper_bounds,
    DenseI64ArrayAttr:$window_strides
  );

  let hasVerifier = 1;
}

def MosaicGPU_AsyncPrefetchOp : Op<MosaicGPU_Dialect, "async_prefetch",
      [AttrSizedOperandSegments]> {
  let summary = "Schedules an async prefetch of a MemRef from GMEM to L2";
  let description = [{
    Schedules an async prefetch of the contents of the `source` MemRef in GMEM
    to the L2 cache, making subsequent loads of the same data from GMEM faster.

    The `indices` and `slice_lengths` inputs define what slice of the GMEM
    `source` is going to be prefetched. Both `indices` and `slice_lengths` must
    have a length equal to the rank of the `source`. The values in `indices` are
    the starting indices of each dimension and the values in `slice_lengths` are
    the lengths. Providing -1 in `slice_lengths` indicates that the slice length
    is 1. If an index is a vector of ints, its elements serve as GMEM indices
    from which the data should be gathered from GMEM. In this case, the
    `slice_lengths` must have a value equal to the size of the vector. Only one
    index may be a vector.

    The `collective` attribute can be provided to partition the prefetch over
    multiple blocks in a cluster.

    The `predicate` allows scheduling the prefetch conditionally.
  }];

  let arguments = (ins
    AnyMemRef:$source,
    Variadic<AnyTypeOf<[I32, VectorOfRankAndType<[1], [I32, I16, I8]>]>>:$indices,
    PtxPredicate:$predicate,

    // Attributes
    DenseI64ArrayAttr:$slice_lengths,
    TypedArrayAttrBase<MosaicGPU_Dimension, "dimensions">:$collective
  );

  let hasVerifier = 1;
}

def MosaicGPU_AsyncStoreOp : Op<MosaicGPU_Dialect, "async_store",
      [AttrSizedOperandSegments]> {
  let summary = "Schedules an async store of a MemRef from SMEM to GMEM";
  let description = [{
    Schedules an async store of the contents of the `source` MemRef in SMEM to
    the `destination` MemRef in GMEM. The `source` MemRef in SMEM must be
    contiguous.

    The `indices` and `slice_lengths` inputs define what slice of the GMEM
    `destination` corresponds to the SMEM `source`. Both `indices` and
    `slice_lengths` must have a length equal to the rank of the `destination`.
    The values in `indices` are the starting indices of each dimension and the
    values in `slice_lengths` are the lengths. Providing -1 in `slice_lengths`
    indicates that this dimension is collapsed in the `source` and needs to be
    expanded to a slice of size 1 in the `destination`. If an index is a vector
    of ints, its elements serve as GMEM indices to which the data should be
    scattered to GMEM. In this case, the `slice_lengths` must have a value equal
    to the size of the vector. Only one index may be a vector.

    The data is written in row-major order to the GMEM `destination`. The
    `source` data in SMEM needs to be contiguous, but the `destination` GMEM
    does not.

    The `predicate` allows scheduling the transfer conditionally.

    The `reduction_op` attribute can be provided to perform a reduction when
    storing to GMEM. For example, using `add` will add the SMEM values to
    existing values in GMEM.

    The `gmem_peer_id` and `is_global_broadcast` parameters define the
    destination of the store in a multi-GPU setting. `gmem_peer_id` specifies a
    particular device id to store to, while `is_global_broadcast` indicates
    that the value should be broadcast to all peers. These two parameters are
    mutually exclusive (i.e. both cannot be set).
  }];

  let arguments = (ins
    AnyMemRef:$source,
    AnyMemRef:$destination,
    Variadic<AnyTypeOf<[I32, VectorOfRankAndType<[1], [I32, I16, I8]>]>>:$indices,
    PtxPredicate:$predicate,
    Optional<I32>:$gmem_peer_id,

    // Attributes
    DenseI64ArrayAttr:$slice_lengths,
    DefaultValuedOptionalAttr<BoolAttr, "true">:$commit_group,
    OptionalAttr<MosaicGPU_TMAReduction>:$reduction_op,
    DefaultValuedAttr<BoolAttr, "false">:$is_global_broadcast
  );

  let hasVerifier = 1;
}

def MosaicGPU_VectorLoadOp : Op<MosaicGPU_Dialect, "vector_load",
      [DeclareOpInterfaceMethods<InferTypeOpInterface>, MemoryEffects<[MemRead]>]> {
  let summary = "Reads an n-D slice of memory into an n-D vector.";
  let description = [{
    Similar to `vector.load` (vector dialect) but supports loading from
    non-contiguous memory.

    If `optimized` is true, raises an error if we cannot generate an optimised
    transfer. `optimized` defaults to true when unset.
  }];

  let arguments = (ins
    AnyNon0RankedMemRef:$source,
    OptionalAttr<BoolAttr>:$optimized
  );
  let results = (outs AnyFixedVectorOfNonZeroRank);
}

def MosaicGPU_MultimemLoadReductionType : I32EnumAttr<"MultimemLoadReductionType",
    "Reduction operation for multimem reduction.",
    [
      I32EnumAttrCase<"Add", 0, "add">,
      I32EnumAttrCase<"Min", 1, "min">,
      I32EnumAttrCase<"Max", 2, "max">,
      I32EnumAttrCase<"And", 3, "and">,
      I32EnumAttrCase<"Or", 4, "or">,
      I32EnumAttrCase<"Xor", 5, "xor">,
      I32EnumAttrCase<"Umin", 6, "umin">,
      I32EnumAttrCase<"Umax", 7, "umax">,
      I32EnumAttrCase<"Smin", 8, "smin">,
      I32EnumAttrCase<"Smax", 9, "smax">,
    ]>{
  let cppNamespace = "::mosaic_gpu";
}

def MosaicGPU_MultimemLoadReduceOp : Op<MosaicGPU_Dialect, "multimem_load_reduce",
      [DeclareOpInterfaceMethods<InferTypeOpInterface>, MemoryEffects<[MemRead]>]> {
  let summary = "Loads from a multicast memref and reduces the values into a single output.";
  let description = [{
    Loads from a multicast memref specified by the `source` and reduces the
    loaded values into a single output using hardware-accelerated multimem
    instructions.

    The reduction is defined by `reduction_op` and the devices which participate
    in the operation are backed by a multicast pointer `source`.

    And, Or and Xor reduction types are compatible only with int inputs.
    Umin, Umax, Smin and Smax may only be specified for int types.
  }];

  let arguments = (ins
    AnyNon0RankedMemRef:$source,
    // Attrs
    MosaicGPU_MultimemLoadReductionType:$reduction_type
  );
  let results = (outs AnyFixedVectorOfNonZeroRank);

  let hasVerifier = 1;
}

def MosaicGPU_AtomicOpType : I32EnumAttr<"AtomicOpType",
    "Atomic store operation type",
    [
      I32EnumAttrCase<"Add", 0, "add">,
      I32EnumAttrCase<"Min", 1, "min">,
      I32EnumAttrCase<"Max", 2, "max">,
      I32EnumAttrCase<"And", 3, "and">,
      I32EnumAttrCase<"Or", 4, "or">,
      I32EnumAttrCase<"Xor", 5, "xor">,
    ]>{
  let cppNamespace = "::mosaic_gpu";
}

def MosaicGPU_VectorStoreOp : Op<MosaicGPU_Dialect, "vector_store",
      [MemoryEffects<[MemWrite]>]> {
  let summary = "Writes an n-D vector to an n-D slice of memory.";
  let description = [{
    Similar to `vector.store` (vector dialect) but supports storing to
    non-contiguous memory.

    If `optimized` is true, raises an error if we cannot generate an optimised
    transfer. `optimized` defaults to true when unset.

    If `atomic_type` is set, performs an atomic store-(add|min|...) of the value.

    If `multimem` is true, then the store is performed on all the devices in the
    underlying mesh using `multimem` instructions.
  }];

  let arguments = (ins
    AnyFixedVectorOfNonZeroRank:$valueToStore,
    AnyNon0RankedMemRef:$destination,
    OptionalAttr<BoolAttr>:$optimized,
    OptionalAttr<MosaicGPU_AtomicOpType>:$atomic_type,
    DefaultValuedAttr<BoolAttr, "false">:$multimem
  );

  let hasVerifier = 1;
}

def MosaicGPU_CumulativeReductionKind : I32EnumAttr<"CumulativeReductionKind",
    "Combining operation for a cumulative reduction.",
    [
      I32EnumAttrCase<"Add", 0, "add">,
      I32EnumAttrCase<"Mul", 1, "mul">,
      I32EnumAttrCase<"MaxSI", 2, "maxsi">,
      I32EnumAttrCase<"MaxUI", 3, "maxui">,
      I32EnumAttrCase<"MaximumF", 4, "maximumf">,
      I32EnumAttrCase<"MinSI", 5, "minsi">,
      I32EnumAttrCase<"MinUI", 6, "minui">,
      I32EnumAttrCase<"MinimumF", 7, "minimumf">,
      I32EnumAttrCase<"LogAddExp", 8, "logaddexp">
    ]>{
  let cppNamespace = "::mosaic_gpu";
}

def MosaicGPU_CumulativeReductionOp : Op<MosaicGPU_Dialect, "cumulative_reduction",
      [Pure, SameOperandsAndResultType]> {
  let summary = "Computes an inclusive cumulative reduction along a dimension.";
  let description = [{
    Cumulatively reduces `source` along `dimension`, combining elements with
    `kind`. The result has the same shape, element type and layout as `source`.
    For integer min/max, `kind` selects signed or unsigned comparison.

    If `reverse` is true, the reduction runs from the highest index along
    `dimension` to the lowest, so element i accumulates elements i..n-1 instead
    of 0..i.
  }];

  let arguments = (ins
    AnyFixedVectorOfNonZeroRank:$source,
    MosaicGPU_CumulativeReductionKind:$kind,
    I64Attr:$dimension,
    DefaultValuedAttr<BoolAttr, "false">:$reverse
  );

  let results = (outs AnyFixedVectorOfNonZeroRank:$result);

  let hasVerifier = 1;
}

def MosaicGPU_AsyncStoreSmemOp : Op<MosaicGPU_Dialect, "async_store_smem",
      [MemoryEffects<[MemWrite]>]> {
  let summary = "Issues an async store of a vector from registers to SMEM of a block in a cluster";
  let description = [{
    `cluster_dim` and `cluster_idx` specify the target block.

    The target block can wait on the provided barrier (its local copy) to
    observe the completion of this copy.

    When `atomic` is specified, the store performs an atomic reduction on target
    SMEM instead of overwriting it.
  }];

  let arguments = (ins
    AnyFixedVectorOfNonZeroRank:$valueToStore,
    AnyNon0RankedMemRef:$destination,
    MemRefRankOf<[MosaicGPU_Barrier], [0]>:$barrier,
    MosaicGPU_Dimension:$cluster_dim,
    I32:$cluster_idx,
    OptionalAttr<MosaicGPU_AtomicOpType>:$atomic_type,
    OptionalAttr<BoolAttr>:$optimized
  );

  let hasVerifier = 1;
}

def MosaicGPU_WGMMASupportedType : AnyTypeOf<[F16, BF16, F32],
    "A type supported by the WGMMA operation">;

def MosaicGPU_LayoutCastOp : Op<MosaicGPU_Dialect, "layout_cast",
    [SameOperandsAndResultType, Pure]> {
  let summary = "Casts a vector to a new layout.";
  let description = [{
    Casts a vector value to a new strided or tiled layout.

    If `strict` is true, only allows relayouts that are free at runtime and
    forces layout equality otherwise.
  }];
  let arguments = (ins
    AnyVectorOfAnyRank:$x,

    // Attributes
    AnyAttrOf<[
      MosaicGPU_WGStridedFragLayout,
      MosaicGPU_TiledLayout
    ]>:$new_layout,
    DefaultValuedAttr<BoolAttr, "false">:$strict
  );

  let results = (outs AnyVectorOfAnyRank);

  let assemblyFormat = "`x` `(` $x `:` type($x) `)` prop-dict attr-dict";
}

def MosaicGPU_TmemLayoutCastOp : Op<MosaicGPU_Dialect, "tmem_layout_cast",
    [SameOperandsAndResultType, Pure]> {
  let summary = "Casts a TMEM ref to a new TMEM layout.";
  let arguments = (ins
    MemRefRankOf<[AnyType], [2]>:$ref,

    // Attributes
    MosaicGPU_TiledLayout:$new_layout
  );

  let results = (outs MemRefRankOf<[AnyType], [2]>);

  let hasVerifier = 1;
}


def MosaicGPU_BroadcastInDimOp : Op<MosaicGPU_Dialect, "broadcast_in_dim", [Pure]> {
  let summary = "Broadcasts a vector to a new shape.";
  let description = [{
    The `operand` is broadcast to the shape described by the result type.
    `broadcast_dimensions` maps the dimensions of `operand` to the dimensions of
    the target shape, i.e. the i'th dimension of the operand is mapped to the
    `broadcast_dimensions[i]`'th dimension of the output shape. The dimensions
    of the operand must have size 1 or be the same size as the dimension in the
    output shape they are mapped to.

    This op matches the semantics of `lax.broadcast_in_dim`.
  }];

  let arguments = (ins
    AnyVectorOfAnyRank:$operand,

    // Attributes
    DenseI64ArrayAttr:$broadcast_dimensions
  );

  let results = (outs AnyVectorOfAnyRank);
  let assemblyFormat = [{
    `(` $operand `:` type($operand) `)` prop-dict attr-dict `->` type(results)
  }];
  let hasVerifier = 1;
  let hasFolder = 1;
}

def MosaicGPU_VectorConcatOp : Op<MosaicGPU_Dialect, "vector_concat",
    [Pure, DeclareOpInterfaceMethods<InferTypeOpInterface>]> {
  let summary = "Concatenates vectors along a specified dimension.";
  let description = [{
    Concatenates a variadic list of operands along `dimension`.

    All operands must have the same rank and element type.
    This op matches the semantics of `lax.concatenate`.
  }];

  let arguments = (ins
    Variadic<AnyVectorOfNonZeroRank>:$operands,

    // Attributes
    I32Attr:$dimension
  );

  let results = (outs AnyVectorOfNonZeroRank);
  let assemblyFormat = [{
    `(` $operands `:` type($operands) `)` prop-dict attr-dict `->` type(results)
  }];
}

def MosaicGPU_MulFOp : Op<MosaicGPU_Dialect, "mulf", [Pure]> {
  let summary = "Elementwise floating-point multiplication with explicit result type.";
  let description = [{
    Multiplies `lhs` and `rhs` elementwise, producing a vector result with a
    potentially different floating-point element type (e.g., for PTX 9.4 packed
    low-precision `mul` instructions such as FP4 x FP8 -> FP8).

    `lhs`, `rhs`, and `result` must all be non-zero-rank vectors with the same
    shape.
  }];

  let arguments = (ins
    FixedVectorOfNonZeroRankOf<[AnyFloat]>:$lhs,
    FixedVectorOfNonZeroRankOf<[AnyFloat]>:$rhs
  );
  let results = (outs FixedVectorOfNonZeroRankOf<[AnyFloat]>:$result);
  let assemblyFormat = [{
    $lhs `,` $rhs attr-dict `:` type($lhs) `,` type($rhs) `->` type($result)
  }];
  let hasVerifier = 1;
}

def MosaicGPU_SliceSMEMOp : Op<MosaicGPU_Dialect, "slice_smem", [Pure]> {
  let summary = "Constructs a SMEM ref starting at the specified offset";
  let description = [{
    Constructs a SMEM ref starting at the specified offset.

    `slice_smem` may optionally carry an `alias_id` attribute that is used to
    differentiate between potentially aliasing allocations.
  }];

  let arguments = (ins
    ConfinedAttr<I32Attr, [IntNonNegative]>:$offset,
    OptionalAttr<I64Attr>:$alias_id
  );
  let results = (outs AnyMemRef);
}

def MosaicGPU_WGMMASupportedABType : AnyTypeOf<[F16, BF16, TF32, F32, F8E4M3FN, F8E5M2, I8],
    "A type supported by the `a` and `b` operands of the `wgmma.mma_async` instruction">;

def MosaicGPU_WGMMASupportedAccumulatorType : AnyTypeOf<[F16, F32, I32],
    "A type supported by the accumulator `wgmma.mma_async` instruction">;


def MosaicGPU_WGMMAOp : Op<MosaicGPU_Dialect, "wgmma",
    [DeclareOpInterfaceMethods<InferTypeOpInterface>]> {
  let summary = "Multiply two matrices asynchronously using warpgroup level matrix multiply operations.";
  let description = [{
    Schedules WGMMA operations that perform the following matrix multiply and
    accumulate:

      accumulator = a * b + accumulator

    This operation supports larger inputs than the PTX-level WGMMA operation
    and will schedule as many PTX-level WGMMA operations as needed to
    accomplish the calculation. The `b` matrix, and optionally `a`, need to be
    provided as a 2-dimensional memref.

    The inputs should have the following shapes:
      - a: [groups_m * 64, groups_k * s]
      - b: [groups_k * s, groups_n * s]
      - accumulator: [groups_m * 64, groups_n * s]
    where `s == swizzle / element_bytewidth`.

    The output has an identical shape and type as the input accumulator.

    The `accumulator` is always in registers and `b` is always in shared memory.
    `a` and `b` must have the same element type and when `a` is in
    registers only F16 or BF16 are supported.

    The `accumulator` must be a vector with a FragmentedLayout. The WGMMA
    operation will be executed in the async proxy and any inputs in
    registers need to be synchronized with a memory fence. Note that the
    caller is responsible for fencing the `accumulator` prior to issuing
    the op, whereas `a` is fenced automatically in the lowering if it is
    passed in registers.

    Usually `a` is read from shared memory if it is used directly in the WGMMA
    operation. If `a` needs to be transformed before it is used in the WGMMA
    operation, it may be more convenient to read it directly form registers.
    This avoids the need to store the data and wait for a fence.
  }];

  let arguments = (ins
    VectorOfRankAndType<[2], [MosaicGPU_WGMMASupportedAccumulatorType]>:$accumulator,
    AnyTypeOf<[
      MemRefRankOf<[MosaicGPU_WGMMASupportedABType], [2]>,
      VectorOfRankAndType<[2], [MosaicGPU_WGMMASupportedABType]>]>:$a,
    MemRefRankOf<[MosaicGPU_WGMMASupportedABType], [2]>:$b
  );
  let results = (outs VectorOfRankAndType<[2], [MosaicGPU_WGMMASupportedAccumulatorType]>);

  let assemblyFormat = [{
    `accumulator` `(` $accumulator `:` type($accumulator) `)`
    `a` `(` $a `:` type($a) `)`
    `b` `(` $b `:` type($b) `)`
    attr-dict
    `->` type(results)
  }];

  let hasVerifier = 1;
}

def MosaicGPU_MMASupportedABType : AnyTypeOf<[F64, TF32, F16, BF16, F4E2M1FN, F8E4M3FN, F8E5M2, I8, I<4>, I1],
    "A type supported by the `a` and `b` operands of the synchronous `mma` op">;

def MosaicGPU_MMASupportedABScaleType : AnyTypeOf<[F8E4M3FN, F8E8M0FNU],
    "A type supported by the `a_scale` and `b_scale` operands of the synchronous `mma` op">;

def MosaicGPU_MMASupportedAccumulatorType : AnyTypeOf<[F64, F32, F16, I32],
    "A type supported by the accumulator of the synchronous `mma` op">;

def MosaicGPU_MMAOp : Op<MosaicGPU_Dialect, "mma",
    [DeclareOpInterfaceMethods<InferTypeOpInterface>, AttrSizedOperandSegments]> {
  let summary = "Multiply two matrices using `mma.sync.aligned`.";
  let description = [{
    Computes `a @ b + accumulator` synchronously using Ampere MMA instructions.

    The output has an identical shape and type as the input accumulator.
  }];
  let arguments = (ins
    VectorOfRankAndType<[2], [MosaicGPU_MMASupportedAccumulatorType]>:$accumulator,
    VectorOfRankAndType<[2], [MosaicGPU_MMASupportedABType]>:$a,
    VectorOfRankAndType<[2], [MosaicGPU_MMASupportedABType]>:$b,
    Optional<VectorOfRankAndType<[2], [MosaicGPU_MMASupportedABScaleType]>>:$a_scale,
    Optional<VectorOfRankAndType<[2], [MosaicGPU_MMASupportedABScaleType]>>:$b_scale
  );
  let results = (outs VectorOfRankAndType<[2], [MosaicGPU_MMASupportedAccumulatorType]>);

  let assemblyFormat = [{
    `accumulator` `(` $accumulator `:` type($accumulator) `)`
    `a` `(` $a `:` type($a) `)`
    `b` `(` $b `:` type($b) `)`
    (`a_scale` `(` $a_scale^ `:` type($a_scale) `)`)?
    (`b_scale` `(` $b_scale^ `:` type($b_scale) `)`)?
    attr-dict
    `->` type(results)
  }];

  let hasVerifier = 1;
}

// TODO: Remove when the minimum jaxlib version is 0.12.1
def MMAOpABScalesSupported : Op<MosaicGPU_Dialect, "mma_op_ab_scales_supported"> {
  let summary = "Dummy op that will be removed. DO NOT USE.";
}

def MosaicGPU_TmemAttr : MosaicGPU_Attr<"Tmem", "tmem"> {
  let summary = "Tensor memory space.";
}

def MosaicGPU_SmemClusterAttr : MosaicGPU_Attr<"SmemCluster", "smem_cluster"> {
  let summary = "Cluster shared memory space.";
}

def MosaicGPU_TcGen05MMASupportedABType : AnyTypeOf<[F16, F32, BF16, TF32, F8E4M3FN, F8E5M2, F6E2M3FN, F6E3M2FN, F4E2M1FN, I8],
    "A type supported by the `a` and `b` operands of the `tcgen05.mma` instruction">;

def MosaicGPU_TcGen05MMAOp : Op<MosaicGPU_Dialect, "tcgen05_mma", [AttrSizedOperandSegments]> {
  let summary = "Perform a matrix multiply-accumulate operation using the `tcgen05.mma` instruction.";
  let description = [{
    Schedules `tcgen05.mma` instructions that perform the following matrix
    multiply and accumulate:

      accumulator += a * b

    This operation supports larger inputs than the PTX-level MMA instruction
    and will schedule as many PTX-level MMA instructions as needed to
    accomplish the calculation.

    The inputs should have the following shapes:
      - a: [groups_m * m, groups_k * s]
      - b: [groups_k * s, groups_n * s]
      - accumulator: [groups_m * m, groups_n * s]
    where `s == swizzle / element_bytewidth` and `m` is specified according to
    https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-matrix-shape.

    The `accumulator`, `a` and `b` matrices need to be provided as 2-dimensional
    memrefs. The `accumulator` is always in TMEM and `b` is always in SMEM.
    `a` can be in TMEM or SMEM. `a` and `b` must have the same element
    type and when `a` is in TMEM only F16 or BF16 are supported.

    `a_scale` and `b_scale` are optional scaling matrices that reside in TMEM.
    When set the operation is defined as:

      accumulator += (a * a_scale) * (b * b_scale)

    `a_sparse_metadata` is an optional sparse metadata matrix that resides in
    TMEM. When set, `a` is treated as a sparse matrix and the metadata encodes
    the sparsity pattern. With sparse MMA, `a`'s contracting dimension is halved
    relative to `b`'s contracting dimension. `a_sparse_metadata` must have the same
    shape as `a`.

    `accumulate` is a boolean that indicates whether to perform the accumulate
    step.
  }];

  let arguments = (ins
    MemRefRankOf<[F16, F32, I32], [2]>:$accumulator,
    MemRefRankOf<[MosaicGPU_TcGen05MMASupportedABType], [2]>:$a,
    MemRefRankOf<[MosaicGPU_TcGen05MMASupportedABType], [2]>:$b,
    I1:$accumulate,
    // TODO: allanrenucci - F8E4M3FNU (ue4m3) does not exist in MLIR. We use F8E4M3FN (e4m3) instead.
    Optional<MemRefRankOf<[F8E8M0FNU, F8E4M3FN, F8E5M3FNU], [2]>>:$a_scale,
    Optional<MemRefRankOf<[F8E8M0FNU, F8E4M3FN, F8E5M3FNU], [2]>>:$b_scale,
    Optional<MemRefRankOf<[I<2>], [2]>>:$a_sparse_metadata,
    DefaultValuedAttr<BoolAttr, "false">:$collective
  );

  let hasVerifier = 1;
}

def MosaicGPU_OptimizationBarrierOp : Op<MosaicGPU_Dialect, "optimization_barrier",
    [DeclareOpInterfaceMethods<InferTypeOpInterface>]> {
  let summary = "Prevents MLIR from moving operations across the barrier.";

  let arguments = (ins
    Variadic<AnyType>:$operands
  );
  let results = (outs Variadic<AnyType>);
}

def MosaicGPU_ReturnOp : Op<MosaicGPU_Dialect, "return",
    [Pure, ReturnLike, Terminator,
     ParentOneOf<["CustomPrimitiveOp", "RunScopedOp"]>]>
{
  let summary = "Terminator for a `CustomPrimitiveOp` or `RunScopedOp` region.";
  let description = [{
    The `return` op is a terminator that indicates the end of execution
    within a `CustomPrimitiveOp` or `RunScopedOp` region. It can optionally
    return some values, which become the results of the parent op.

    The declared results of the parent op must match the operand types of this
    op.
  }];

  // The operand's type must match the parent op's result type.
  let arguments = (ins Variadic<AnyType>:$operands);
  let assemblyFormat = [{ attr-dict ($operands^ `:` type($operands))? }];
  let builders = [OpBuilder<(ins), [{
    build($_builder, $_state, ::mlir::ValueRange());
  }]>];
  let hasVerifier = 1;
}

def MosaicGPU_CustomPrimitiveOp : Op<MosaicGPU_Dialect, "custom_primitive",
    [IsolatedFromAbove, SingleBlockImplicitTerminator<"ReturnOp">]>
{
  let summary = "Allows defining a custom Mosaic GPU primitive.";
  let description = [{
    Allows defining a custom Mosaic GPU primitive.

    Custom primitives should carry input and output layouts for each of their
    vector operands and outputs, and input transforms for each of their memref
    operands that live in SMEM.

    Custom primitives can only return vectors.
  }];

  let arguments = (
    ins Variadic<AnyType>:$operands,
    // Attributes
    ArrayAttr:$in_layouts,
    ArrayAttr:$in_transforms,
    ArrayAttr:$out_layouts
  );

  let results = (outs Variadic<AnyType>);
  let regions = (region SizedRegion<1>:$body);

  let hasVerifier = 1;
}

def MosaicGPU_WarpMapOp : Op<MosaicGPU_Dialect, "warp_map",
    [SingleBlock, NoTerminator, IsolatedFromAbove]> {
  let summary = "Evaluates a block in parallel on all warps.";
  let arguments = (ins Variadic<AnyType>:$operands);
  let regions = (region SizedRegion<1>:$region);

  let hasVerifier = 1;
}

def MosaicGPU_OptionalAlignmentParam :
    OptionalParameter<"::mlir::IntegerAttr", "optional byte alignment">,
    AttrConstraint<
        Or<[IsNullAttr.predicate, IntValidAlignment<I64Attr>.predicate]>,
        IntValidAlignment<I64Attr>.summary> {
  let printer = "$_printer.printAttributeWithoutType($_self);";
}

def MosaicGPU_SmemAllocAttr : MosaicGPU_Attr<"SmemAlloc", "smem_alloc"> {
  let summary = "Attributes for a scoped SMEM allocation.";
  let parameters = (ins MosaicGPU_OptionalAlignmentParam:$alignment);
  let assemblyFormat = "(`<` `alignment` `=` $alignment^ `>`)?";
}

def MosaicGPU_RunScopedOp : Op<MosaicGPU_Dialect, "run_scoped",
    [SingleBlockImplicitTerminator<"ReturnOp">]> {
  let summary = "Evaluates a region with scoped allocations.";
  let description = [{
    Evaluates a single-block region where block arguments represent scoped
    allocations whose lifetimes are confined to the region.

    Each block argument must be a statically shaped memref in SMEM, with a
    corresponding `#mosaic_gpu.smem_alloc` entry in `buffer_attrs`.

    The region may capture outer values and return non-memref results via
    `mosaic_gpu.return`.
  }];

  let arguments = (ins
    ArrayAttr:$buffer_attrs
  );
  let results = (outs Variadic<AnyType>:$results);
  let regions = (region SizedRegion<1>:$region);

  let hasVerifier = 1;
}

def MosaicGPU_WithTransformsOp : Op<MosaicGPU_Dialect, "with_transforms",
    [SameOperandsAndResultType, Pure]> {
  let summary = "A noop that allows manually setting transforms on a memref.";
  let description = [{
    This op enforces the provided transforms on the parameter memref.
  }];

  let arguments = (
    ins AnyMemRef:$ref,
    // Attributes
    ArrayAttr:$transforms
  );

  let results = (outs AnyMemRef);
}

def MosaicGPU_TmemAllocOp : Op<MosaicGPU_Dialect, "tmem_alloc", []> {
  let summary = "Allocates a chunk of TMEM.";
  let description = [{
    This op allocates a chunk of TMEM and stores the pointer to the memory
    in the provided SMEM memref.

    The `smem_ptr` is a pointer in SMEM where a pointer to the allocated
    TMEM will be stored. The op returns a memref to the allocated TMEM. The
    result must have a shape with dimensions [rows, logical_columns]. If
    `packing` is 1, then the number of logical (unpacked) columns is equal to
    the number of allocated columns in TMEM. Otherwise, these constraints
    must hold:

        packing = 32 / bitwidth(element type of result)
        unpacked_columns = allocated_columns * packing

    The number of allocated columns in TMEM can be any power of two in the
    range [32, 512]. If the calculated number of allocated columns is less than
    32 or not a power of two, then it will be rounded up to the nearest power of
    two larger or equal to 32.

    On sm_107f, up to 576 columns can be allocated. Allocations of more than 512
    columns are lowered to an exclusive allocation of 576 columns, which must
    be the only TMEM allocation of the kernel.

    If `collective` is `true` 2 CTAs will perform the allocation collectively,
    otherwise, only one CTA will perform the allocation.
  }];

  let arguments = (ins
    MemRefRankOf<[I32], [0]>:$smem_ptr,

    // Attributes
    DefaultValuedAttr<BoolAttr, "false">:$collective,
    DefaultValuedAttr<ConfinedAttr<I32Attr, [IntPositive]>, "1">:$packing
  );

  let results = (outs MemRefRankOf<[AnyType], [2]>);

  let assemblyFormat = [{
    `smem_ptr` `(` $smem_ptr `:` type($smem_ptr) `)`
    prop-dict attr-dict `->` type(results)
  }];

  let hasVerifier = 1;
}

def MosaicGPU_TmemRelinquishAllocPermitOp: Op<MosaicGPU_Dialect, "tmem_relinquish_alloc_permit", []> {
  let summary = "Relinquishing the right to allocate TMEM.";
  let description = [{
    The instruction specifies that the CTA of the executing thread is
    relinquishing the right to allocate Tensor Memory. So, it is illegal for a
    CTA to perform `tmem_alloc` after any of its constituent threads execute
    `tmem_relinquish_alloc_permit`.

    If `collective` is `true`, applies to collective TMEM allocations.
  }];

  let arguments = (ins
    DefaultValuedAttr<BoolAttr, "false">:$collective
  );
}

def MosaicGPU_TmemDeallocOp : Op<MosaicGPU_Dialect, "tmem_dealloc", []> {
  let summary = "Deallocates a chunk of TMEM.";

  let arguments = (ins MemRefRankOf<[AnyType], [2]>:$tmem_ref);

  let assemblyFormat = [{
    `tmem_ref` `(` $tmem_ref `:` type($tmem_ref) `)`
    attr-dict
  }];

  let hasVerifier = 1;
}

def MosaicGPU_AsyncLoadTmemOp : Op<MosaicGPU_Dialect, "async_load_tmem",
    [DeclareOpInterfaceMethods<InferTypeOpInterface>]> {
  let summary = "Copies TMEM to registers asynchronously.";

  let arguments = (ins
    MemRefRankOf<[AnyType], [2]>:$source,
    OptionalAttr<MosaicGPU_TMEMLoadReduction>:$reduce
  );
  let results = (outs Variadic<AnyFixedVectorOfNonZeroRank>);

  let hasVerifier = 1;
}

def MosaicGPU_AsyncStoreTmemOp : Op<MosaicGPU_Dialect, "async_store_tmem", []> {
  let summary = "Copies registers to TMEM asynchronously.";

  let arguments = (ins
    VectorOfRank<[2]>: $source,
    MemRefRankOf<[AnyType], [2]>:$destination
  );

  let hasVerifier = 1;
}

def MosaicGPU_AsyncStoreSmemToTmemOp : Op<MosaicGPU_Dialect, "async_store_smem_to_tmem", []> {
  let summary = "Copies SMEM to TMEM asynchronously.";
  let description = [{
    Schedules an async copy of the contents of the `source` MemRef in SMEM to
    the `destination` MemRef in TMEM.

    The `source` and `destination` MemRefs must have the same element type, and
    shape.

    If `collective` is `true`, the copy is performed by a cluster of 2 CTAs,
    and we expect that this op is issued by a single CTA.
    If `collective` is `false`, the copy is performed by a single CTA.
  }];


  let arguments = (ins
    MemRefRankOf<[AnyType], [2]>:$source,
    MemRefRankOf<[AnyType], [2]>:$destination,
    DefaultValuedAttr<BoolAttr, "false">:$collective
  );

  let hasVerifier = 1;
}

def MosaicGPU_AsyncStoreSparseMetadataSmemToTmemOp : Op<MosaicGPU_Dialect, "async_store_sparse_metadata_smem_to_tmem", []> {
  let summary = "Copies MMA sparse metadata from SMEM to TMEM asynchronously.";
  let description = [{
    Schedules an async copy of the sparse metadata from the `source` MemRef
    in SMEM to the `destination` MemRef in TMEM.

    The `source` and `destination` MemRefs must have the same element type (i2).
    Given a destination shape of [M, N], the source shape must be
    [M/128, N/64, 128, 64], and M % 128 == 0 and N % 64 == 0.

    If `collective` is `true`, the copy is performed by a cluster of 2 CTAs,
    and we expect that this op is issued by a single CTA.
    If `collective` is `false`, the copy is performed by a single CTA.
  }];


  let arguments = (ins
    MemRefRankOf<[I<2>], [4]>:$source,
    MemRefRankOf<[I<2>], [2]>:$destination,
    DefaultValuedAttr<BoolAttr, "false">:$collective
  );

  let hasVerifier = 1;
}

def MosaicGPU_AsyncStoreScalesSmemToTmemOp : Op<MosaicGPU_Dialect, "async_store_scales_smem_to_tmem", []> {
  let summary = "Copies MMA scales from SMEM to TMEM asynchronously.";
  let description = [{
    Schedules an async copy of the scaling factors from the `source` MemRef
    in SMEM to the `destination` MemRef in TMEM.

    The `source` and `destination` MemRefs must have the same element type
    (F8E8M0FNU, F8E4M3FN, or F8E5M3FNU).

    Given a destination shape [M, N], the source shape must be
    [M/128, N/4, 32, 16], and M % 128 == 0 and N % 4 == 0.

    If `collective` is `true`, the copy is performed by a cluster of 2 CTAs,
    and we expect that this op is issued by a single CTA.
    If `collective` is `false`, the copy is performed by a single CTA.
  }];

  let arguments = (ins
    MemRefRankOf<[F8E8M0FNU, F8E4M3FN, F8E5M3FNU], [4]>:$source,
    MemRefRankOf<[F8E8M0FNU, F8E4M3FN, F8E5M3FNU], [2]>:$destination,
    DefaultValuedAttr<BoolAttr, "false">:$collective
  );

  let hasVerifier = 1;
}

def MosaicGPU_SliceTmemOp : Op<MosaicGPU_Dialect, "slice_tmem", [Pure]> {
  let summary = "Constructs a TMEM MemRef with the requested type that begins at the specified TMEM column offset by the argument";
  let description = [{
    The principal use case for this op is to do a single TMEM allocation and
    slice it into multiple smaller TMEM references. `source` is the large TMEM
    allocation and `offset` is the number of columns to start slicing from.

    `slice_tmem` may optionally carry an `alias_id` attribute that is used to
    differentiate between potentially aliasing allocations.
  }];

  let arguments = (ins
    MemRefRankOf<[AnyType], [2]>:$source,
    ConfinedAttr<I32Attr, [IntNonNegative]>:$offset,
    OptionalAttr<I64Attr>:$alias_id
  );

  let results = (outs MemRefRankOf<[AnyType], [2]>);

  let hasVerifier = 1;
}

def MosaicGPU_TcGen05CommitArriveOp : Op<MosaicGPU_Dialect, "tcgen05_commit_arrive", []> {
  let summary = "Makes the `barrier` object track the completion of all prior async tcgen05 operations.";

  let description = [{
    Makes the `barrier` object track the completion of all prior async
    tcgen05 operations.

    if `collective` is `true`, allow signaling on the `barrier` object of
    multiple CTAs within the cluster.

    If `commit_a_read_only` is `true`, the `barrier` tracks only the completion of
    SMEM reads of operand A of preceding `tcgen05_mma` operations.
  }];

  let arguments = (ins
    MemRefRankOf<[MosaicGPU_Barrier], [0]>:$barrier,
    DefaultValuedAttr<BoolAttr, "false">:$collective,
    PtxPredicate:$predicate,
    DefaultValuedAttr<BoolAttr, "false">:$commit_a_read_only
  );
}

def MosaicGPU_DebugPrintOp : Op<MosaicGPU_Dialect, "debug_print", []> {
  let summary = "Prints value from inside a MGPU kernel";

  let arguments = (ins
    StrAttr:$format,
    AnyVectorOfAnyRank:$value
  );
}

def MosaicGPU_PrintLayoutOp : Op<MosaicGPU_Dialect, "print_layout", []> {
  let summary = "Prints the layout of the given array, TMEM or SMEM reference.";

  let arguments = (ins
    StrAttr:$format,
    AnyTypeOf<[AnyMemRef, AnyVectorOfAnyRank]>:$value
  );

  let hasVerifier = 1;
}

def MosaicGPU_BroadcastedIotaOp : Op<MosaicGPU_Dialect, "broadcasted_iota", []> {
  let summary = "Create a broadcasted iota vector.";
  let description = [{
    Creates an array that has the specified shape and holds values starting at
    zero and incrementing by one along the specified dimension.
  }];

  let arguments = (ins
    ConfinedAttr<I32Attr, [IntNonNegative]>:$dimension
  );

  let results = (outs AnyFixedVectorOfNonZeroRank);

  let hasVerifier = 1;
}

def MosaicGPU_GetClusterRefOp : Op<MosaicGPU_Dialect, "get_cluster_ref", [Pure, AttrSizedOperandSegments, DeclareOpInterfaceMethods<InferTypeOpInterface>]> {
  let summary = "Maps a memref to a peer block in the cluster.";
  let description = [{
    Maps a memref to a peer block in the cluster along specified dimensions.
  }];

  let arguments = (ins
    AnyMemRef:$source,
    Optional<I32>:$x,
    Optional<I32>:$y,
    Optional<I32>:$z
  );

  let results = (outs AnyMemRef:$result);
}

def MosaicGPU_AssumeMultipleOp : Op<MosaicGPU_Dialect, "assume_multiple", [Pure, SameOperandsAndResultType]> {
  let summary = "Assumes that a value is a multiple of a given integer.";
  let description = [{
    This operation is a hint to the compiler that the input `value` is guaranteed
    to be a multiple of `multiple`. This can be used to satisfy divisibility checks
    in some compiler passes.

    The result is the same as the input `value`.
  }];
  let arguments = (ins
    AnyTypeOf<[Index, AnyInteger]>:$value,
    ConfinedAttr<I32Attr, [IntPositive]>:$multiple
  );
  let results = (outs AnyTypeOf<[Index, AnyInteger]>:$result);
  let assemblyFormat = [{$value `,` $multiple attr-dict `:` type($result)}];
}

def MosaicGPU_AllocSmemOp : Op<MosaicGPU_Dialect, "alloc_smem",
    [HasParent<"AllocaScopeOp">]> {
  let summary = "Allocates a statically shaped SMEM memref within an `alloca_scope`.";
  let description = [{
    Allocates a statically shaped SMEM memref that is valid for the duration of
    the parent `alloca_scope` operation. `alloc_smem` must be directly nested in
    the region of an `alloca_scope`.

    An optional `alignment` attribute specifies the minimum byte alignment for
    the allocation and must be a positive power of 2.
  }];

  let arguments = (ins
    OptionalAttr<IntValidAlignment<I64Attr>>:$alignment
  );
  let results = (outs AnyStaticShapeMemRef:$result);
  let assemblyFormat = [{ prop-dict attr-dict `:` type($result) }];

  let hasVerifier = 1;
}

def MosaicGPU_AllocaScopeOp : Op<MosaicGPU_Dialect, "alloca_scope",
    [AutomaticAllocationScope,
     SingleBlockImplicitTerminator<"AllocaScopeReturnOp">,
     NoRegionArguments]> {
  let summary = "Defines a scoped allocation region.";
  let description = [{
    Defines a single-block allocation scope for scoped allocation operations
    (such as `mosaic_gpu.alloc_smem`). Any scoped allocations inside this region
    are valid only for the duration of the region and may not escape.

    `alloca_scope` can capture outer values directly and optionally return
    non-memref results via `mosaic_gpu.alloca_scope.return`.
  }];

  let results = (outs Variadic<AnyType>);
  let regions = (region SizedRegion<1>:$region);

  let hasVerifier = 1;
}

def MosaicGPU_AllocaScopeReturnOp : Op<MosaicGPU_Dialect, "alloca_scope.return",
    [Pure, ReturnLike, Terminator, HasParent<"AllocaScopeOp">]> {
  let summary = "Terminator for the region in an `AllocaScopeOp`.";
  let description = [{
    The `alloca_scope.return` op is a terminator that indicates the end of
    execution within an `AllocaScopeOp`'s region. It can optionally return some
    values, which become the results of the parent `AllocaScopeOp`.

    The declared results of the parent `AllocaScopeOp` must match the operand
    types of this op.
  }];

  let arguments = (ins Variadic<AnyType>:$operands);
  let builders = [OpBuilder<(ins), [{ /*nothing to do */ }]>];
  let assemblyFormat = [{ attr-dict ($operands^ `:` type($operands))? }];

  let hasVerifier = 1;
}

#endif // THIRD_PARTY_PY_JAX_JAXLIB_MOSAIC_DIALECT_GPU_MOSAIC_GPU_TD_
