(pallas-changelog)=

# Pallas Changelog

<!--* freshness: { reviewed: '2026-06-23' } *-->

This is the list of changes specific to {mod}`jax.pallas`.
For the overall JAX change log see [here](https://docs.jax.dev/en/latest/changelog.html).

<!--
Remember to align the itemized text with the first line of an item within a list.
-->

## Unreleased

* Removals

  * Removed the previously deprecated `jax.experimental.pallas.core_map`. Use
    {func}`jax.pallas.kernel` instead.
  * Removed the previously deprecated `jax.experimental.pallas.reciprocal`.
    Use {func}`jax.pallas.tpu.reciprocal` instead.
  * Removed the previously deprecated `jax.experimental.pallas.DeviceIdType`
    (deprecated in JAX v0.12.0).
  * Passing a non-`None` `device_id_type` to {func}`jax.pallas.semaphore_signal`,
    {func}`jax.pallas.tpu.make_async_remote_copy`, or
    {func}`jax.pallas.mosaic_gpu.remote_ref` now raises a `ValueError` instead of
    a deprecation warning (deprecated in JAX v0.12.0).
* Deprecations

  * {func}`jax.pallas.select_ref` is deprecated; use {func}`jax.lax.cond` or
    {func}`jax.lax.switch` instead.

### TPU

* Removals

  * Removed the previously deprecated `jax.pallas.tpu_sc.bitcast` (deprecated in
    JAX v0.12.0). Use `jax.pallas.tpu.bitcast(x, dtype, dim=-1)` instead.
  * Removed the previously deprecated `jax.pallas.tpu.BufferType.MANUAL`
    (deprecated in JAX v0.12.0).
  * Removed the previously deprecated
    `jax.experimental.pallas.tpu.BufferedRefBase` (deprecated in JAX v0.12.0).

### Mosaic GPU

* Removals

  * Using {func}`jax.pallas.program_id` in Mosaic GPU kernels now raises a
    `ValueError` instead of a deprecation warning (deprecated in JAX v0.11.2).
    Use {func}`jax.lax.axis_index` instead.

## Released with JAX 0.12.2 (December 21, 2026)

* New features

  * Moved {class}`jax.pallas.mosaic_gpu.RefUnion` to
    {class}`jax.pallas.RefUnion`.
  * {func}`jax.pallas.fuser.pull_block_spec` and
    {func}`jax.pallas.fuser.push_pull_block_spec` now accept
    `extra_index_maps`, and {class}`jax.pallas.fuser.custom_fusion` adds
    `def_pull_block_spec_with_ctx`.

### TPU

* New features

  * {func}`jax.pallas.run_scoped` now supports {class}`jax.pallas.RefUnion` for
    VMEM and SMEM allocations on TensorCore.
  * {func}`jax.pallas.kernel` now supports combining
    {class}`jax.pallas.tpu.TensorCoreMesh` and SparseCore meshes in a single
    kernel.
  * {func}`jax.pallas.tpu.emit_pipeline_with_async_prefetch` now accepts
    `mesh=None` to prefetch inside an active kernel.
  * Matrix multiplications in Pallas TPU kernels now support
    {class}`jax.lax.DotAlgorithmPreset` values `BF16_BF16_F32_X3`,
    `BF16_BF16_F32_X6`, and `BF16_BF16_F32_X9`.
  * Added lowering for in-register {func}`jax.lax.dynamic_slice` on TensorCore
    and SparseCore vector subcores.
  * {data}`jax.pallas.tpu.VMEM` block specs now support second-minor block
    sizes of `1`, `2`, or `4` across all input tilings when the size is at
    least `32 // dtype_bitwidth`.
  * SparseCore vector subcore kernels now support arbitrary-shape 32-bit
    {func}`jax.lax.iota`, and {func}`jax.pallas.tpu_sc.all_reduce_ffs` now
    supports layout passes and multi-vector masks.
  * TPU interpret mode adds `exact_dma_clock_slots` on
    {class}`jax.pallas.tpu.InterpretParams` for exact DMA race detection and
    supports tagged {func}`jax.pallas.tpu.get_barrier_semaphore` and
    {func}`jax.pallas.tpu.touch`.

* Deprecations

  * Implicit indices in {func}`jax.pallas.tpu.emit_pipeline`,
    {func}`jax.pallas.tpu.emit_pipeline_with_allocations`, and
    {func}`jax.pallas.tpu.emit_pipeline_with_async_prefetch` are deprecated.
    Pass the temporary `_explicit_indices=True` parameter (or enable
    `jax_pallas_tpu_pipeline_explicit_indices`) and accept
    {class}`jax.pallas.tpu.PipelineStep` as the first body argument instead of
    calling {func}`jax.pallas.program_id`.
  * `allow_hbm_allocation_in_run_scoped` on
    {class}`jax.pallas.tpu.InterpretParams` is deprecated and is now a no-op.

### Triton

The previously deprecated {mod}`jax.experimental.pallas.triton` module has been
removed. To keep using Pallas on GPU, please migrate to
{mod}`jax.pallas.mosaic_gpu`. To keep using Triton, switch to the official
Triton bindings and [`jax-triton`](https://github.com/jax-ml/jax-triton).

### Mosaic GPU

* New features

  * {func}`jax.pallas.mosaic_gpu.dynamic_scheduling_loop` now accepts an
    `allocations` argument (produced by its `get_allocations` method), letting
    each thread run its own loop over a shared dynamic schedule (for single
    use per thread).
  * {func}`jax.pallas.mosaic_gpu.tcgen05_mma` now supports TF32 matrix
    multiplications on Blackwell for `float32` operands.
  * Loop lowering ({func}`jax.lax.fori_loop`, {func}`jax.pallas.loop`, and
    {func}`jax.lax.scan`) now supports static `unroll` factors that do not
    evenly divide the trip count as well as zero-trip loops.

* Deprecations

  * {class}`jax.pallas.mosaic_gpu.RefUnion` is deprecated; use
    {class}`jax.pallas.RefUnion` instead.

## Released with JAX 0.12.1 (November 18, 2026)

* Deprecations

  * `jax.experimental.pallas.pallas_call_p` is deprecated and will be removed
    from the public API in a future version of JAX.

* New features
  * The Pallas API is now available as `jax.pallas`. Existing imports from
    `jax.experimental.pallas` remain valid.

### TPU

* New features

  * Added {func}`jax.pallas.tpu.request_p_state` to request a TensorCore
    P-state transition on TPU7x+ targets.

* Removals

  * Removed the previously deprecated
    {class}`jax.experimental.pallas.tpu.create_tensorcore_mesh`. Use
    {class}`jax.pallas.tpu.TensorCoreMesh` instead.

### Triton

* Removals
  * Removed the previously deprecated Pallas Triton ops in
    {mod}`jax.experimental.pallas.ops.gpu`.

### Mosaic GPU

* New features

  * {func}`jax.experimental.pallas.mosaic_gpu.tcgen05_commit_arrive` now accepts
    a keyword-only `commit_a_read_only` boolean flag (defaulting to `False`) to
    track completion of SMEM reads of the `a` operand of preceding
    {func}`jax.experimental.pallas.mosaic_gpu.tcgen05_mma` calls on `sm_107f`.
  * {class}`jax.experimental.pallas.mosaic_gpu.RefType` now accepts keyword-only
    `read` and `write` boolean flags (both defaulting to `True`) to declare
    which memory effects {func}`jax.experimental.pallas.mosaic_gpu.inline_mgpu`
    has on each reference argument.

* Removals

  * Removed the previously deprecated
    {func}`jax.experimental.pallas.mosaic_gpu.transpose_ref`. Use
    `ref.transpose(...)` or `ref.T` directly instead.

## Released with JAX 0.12.0 (October 19, 2026)

* New features
  * Added `ref.memory_space_cast` to cast the memory space of a reference.

* Deprecations

  * {class}`jax.experimental.pallas.DeviceIdType` and the `device_id_type`
    parameter of {func}`jax.experimental.pallas.semaphore_signal` are deprecated.

### Mosaic GPU

* Changes

  * `ref[...] = value` now always requires an optimized transfer; use
    {func}`jax.experimental.pallas.mosaic_gpu.store` with `optimized=False` to
    opt out. This is necessary when storing to GMEM, since optimized transfers
    are currently only supported for SMEM.
  * {func}`jax.experimental.pallas.mosaic_gpu.atomic_add`,
    {func}`jax.experimental.pallas.mosaic_gpu.atomic_max`,
    {func}`jax.experimental.pallas.mosaic_gpu.atomic_min`,
    {func}`jax.experimental.pallas.mosaic_gpu.atomic_and`,
    {func}`jax.experimental.pallas.mosaic_gpu.atomic_or`, and
    {func}`jax.experimental.pallas.mosaic_gpu.atomic_xor` now take an
    `optimized` argument (defaulting to `True`) that controls whether an
    optimized transfer is required. Setting `optimized=False` is necessary when
    storing to GMEM, since optimized transfers are currently only supported for
    SMEM.

* New features

  * Added {func}`jax.experimental.pallas.mosaic_gpu.min`,
  {func}`jax.experimental.pallas.mosaic_gpu.max`,
  {func}`jax.experimental.pallas.mosaic_gpu.sum`, and
  {func}`jax.experimental.pallas.mosaic_gpu.prod`. These mirror the equivalent
  `jax.numpy` functions, but add an `accumulator_ilp` parameter.
  * Added {func}`jax.experimental.pallas.mosaic_gpu.alloc_semaphore`, which
    allocates GMEM semaphores that can be shared across kernel invocations.
  * {func}`jax.experimental.pallas.mosaic_gpu.copy_gmem_to_smem` with
    `leader_tracked=CopyPartition.PARTITIONED(...)` or
    `leader_tracked=CopyPartition.REPLICATED` now support clusters of total size
    greater than 2, provided the collective axis is the minormost cluster
    dimension and has size 2.
  * Added support for im2col TMA copies to
    {func}`jax.experimental.pallas.mosaic_gpu.copy_gmem_to_smem` via the
    {func}`jax.experimental.pallas.mosaic_gpu.im2col_ref` transformation.

* Deprecations

  * The `device_id_type` parameter of
    {func}`jax.experimental.pallas.mosaic_gpu.remote_ref` is deprecated.

* Removals

  * Removed the previously deprecated `idx` parameter of
    {func}`jax.experimental.pallas.mosaic_gpu.load`. Index the ref explicitly
    via `ref.at[idx]` prior to loading from it.

### TPU

* New features

  * Added {func}`jax.experimental.pallas.tpu.has_memory_space` to dynamically
    query the memory space of an `ANY` reference.

* Deprecations

  * The `device_id_type` parameter of
    {func}`jax.experimental.pallas.tpu.async_remote_copy` and
    {func}`jax.experimental.pallas.tpu.make_async_remote_copy` is deprecated.
  * {class}`jax.experimental.pallas.tpu.BufferedRefBase` and
    {data}`jax.experimental.pallas.tpu.BufferType.MANUAL` are deprecated.

## Released with JAX 0.11.2 (September 17, 2026)

* Deprecations

  * `pl.reciprocal` was moved into {mod}`jax.experimental.pallas.tpu`.
    Accessing it via {mod}`jax.experimental.pallas` is deprecated.

* Removals

  * Removed the previously deprecated `pl.dot`. Use {func}`jax.numpy.dot`,
    {func}`jax.numpy.einsum` or the `@` operator instead in TPU or MGPU kernels.
  * Removed the previously deprecated `pl.debug_checks_enabled`. Use
    `pl.enable_debug_checks.value` instead.
  * Removed the previously deprecated `pltpu.HOST`. Use `pl.HOST` instead.
  * Removed the previously deprecated `scrach_shapes` and `out_shapes`
    arguments from {func}`jax.experimental.pallas.mosaic_gpu.kernel`. Use
    `scratch_types` and `out_type` instead.

### Mosaic GPU

* Changes

  * {func}`jax.experimental.pallas.mosaic_gpu.try_cluster_cancel` now takes a
    `collective_axes` argument. It is now not, for example, collective in the
    thread axis unless that is included in `collective_axes`. Users of
    {func}`jax.experimental.pallas.mosaic_gpu.dynamic_scheduling_loop` that fail
    to pass complete `thread_axis` and/or `cluster_axes` arguments will now see
    multiple cluster cancellations (these arguments have always been mandatory,
    but it may previously have worked without, albeit non-deterministically!).

* New features

  * Added the `MOSAIC_GPU_DUMP_RESOURCES` environment variable, which dumps
    the estimated resources (e.g. TMEM columns, SMEM bytes) when compiling a
    model. Like the other dump variables, it is also enabled by
    `MOSAIC_GPU_DUMP_TO`.
  * Added the `MOSAIC_GPU_DUMP_CONSTRAINT_SYSTEM` environment variable, which
    dumps the constraint system built during layout inference. This is useful
    for debugging layout inference failures. Like the other dump variables, it
    is also enabled by `MOSAIC_GPU_DUMP_TO`.
  * Added {func}`jax.experimental.pallas.mosaic_gpu.store`, the counterpart to
    {func}`jax.experimental.pallas.mosaic_gpu.load`. Like `load`, it takes an
    `optimized` argument that controls whether a conflict-free transfer is
    required.

* Deprecations

  * {func}`jax.experimental.pallas.mosaic_gpu.transpose_ref` is
    deprecated. Use `ref.transpose(...)` directly instead.
  * Using {func}`jax.experimental.pallas.program_id` and
    {func}`jax.experimental.pallas.num_programs` in Pallas MGPU kernels is
    deprecated. Use {func}`jax.lax.axis_index` and {func}`jax.lax.axis_size`
    instead.

* Removals

  * Removed {func}`jax.experimental.pallas.mosaic_gpu.transform_ref`. It is
    only marginally useful in the presence of transform inference. If you find
    that transform inference is insufficient, please file a bug.
  * Removed the previously deprecated support for
    {func}`jax.experimental.pallas.pallas_call`. Mosaic GPU kernels can now
    only be defined via {func}`jax.experimental.pallas.mosaic_gpu.kernel`.

### TPU

* New features

  * Added {func}`jax.experimental.pallas.tpu.annotate` to attach memory access
    assumptions (`no_store`, `no_bank_conflict`, `no_hazard`, and
    `no_hazard_no_deps`) to VMEM/SMEM references, allowing kernels to
    override compiler scheduling, bundle packing, and memory dependency analysis.
  * Added `jax_pallas_auto_assign_collective_ids_limit` config flag to allow
    configuring the limit for auto-assigned collective IDs.
  * {func}`jax.experimental.pallas.tpu.get_barrier_semaphore` now accepts an
    optional hashable `tag` argument, assigning barrier semaphores automatically
    to kernels sharing the same tag.

## Released with JAX 0.11.1 (August 17, 2026)

* Deprecations

  * Pallas Triton ops in {mod}`jax.experimental.pallas.ops.gpu` are deprecated.
    Please use [`tokamax`](https://github.com/openxla/tokamax) for equivalent
    implementations if available, e.g., `tokamax.layer_norm`,
    `tokamax.dot_product_attention`.
  * {func}`jax.experimental.pallas.core_map` is deprecated. Please migrate to
    {func}`jax.experimental.pallas.kernel`.

### Mosaic GPU

* New features

  * The ``barrier`` argument of
    {func}`jax.experimental.pallas.mosaic_gpu.copy_gmem_to_smem` must now be
    omitted on pre-Hopper GPUs (which use the ``cp.async`` implementation).
    When omitted, the completion of the copy must be awaited via
    {func}`jax.experimental.pallas.mosaic_gpu.wait_gmem_to_smem`.

## Released with JAX 0.11.0 (July 16, 2026)

* Changes

  * {func}`jax.experimental.pallas.kernel` now only aliases closed over or
    passed in refs if the kernel writes to them. If you need aliasing without
    an explicit write, use {func}`jax.experimental.pallas.tpu.touch`.
  * {func}`jax.experimental.pallas.empty_ref_like` now also accepts a `Ref`
    (e.g. a kernel argument), returning an empty Ref with the same shape,
    dtype, and memory space.

### Triton

The Triton backend is deprecated and will be removed in a future version of JAX.
To keep using Pallas on GPU, please migrate to the Mosaic GPU backend. To keep
using Triton, switch to the official Triton bindings and `jax_triton`.

* New features

  * Added {data}`jax.experimental.pallas.triton.CUSTOM_CALL_TARGET_NAME`, the
    name of the custom call targeted by Pallas Triton. The exact value is not
    guaranteed to be stable, but it is safe to assume that it is always aligned
    with what the lowering emits. This is useful, for example, when exporting
    a computation with Pallas Triton kernels via
    {func}`jax.experimental.export.export`, since the corresponding custom call
    is not considered export-stable and needs to be enabled explicitly.

### Mosaic GPU

* New features

  * Added support for Ampere matrix multiply-accumulate instructions via
    {func}`jax.experimental.pallas.mosaic_gpu.mma`.
  * Added support for `cp.async` to
    {func}`jax.experimental.pallas.mosaic_gpu.copy_gmem_to_smem`.
  * {func}`jax.experimental.pallas.mosaic_gpu.wgmma` now supports mixing the
    e4m3 and e5m2 FP8 types across its two operands.
  * Added support for manual "ready" barriers to
    {func}`jax.experimental.pallas.mosaic_gpu.emit_pipeline_warp_specialized`.
  * Added ``oob_fill_mode`` to
    {class}`jax.experimental.pallas.mosaic_gpu.BlockSpec`, which controls
    the behavior for out-of-bounds accesses during pipelined GMEM-to-SMEM
    copies.

* Changes

    * Turned on Warpgroup lowering by default. If this causes regression or
    breakages, switch back to
    {data}`jax.experimental.pallas.mosaic_gpu.LoweringSemantics.Lane` in your
    kernel's {class}`jax.experimental.pallas.mosaic_gpu.CompilerParams` and file
    a bug.

* Deprecations

  * The `idx` parameter of {func}`jax.experimental.pallas.mosaic_gpu.load` is
    deprecated. Index the ref explicitly via `ref.at[idx]` prior to loading
    from it.

## Released with JAX 0.10.2

* New features

  * Added {data}`jax.experimental.pallas.enable_poison_buffers` (config flag
    `jax_pallas_poison_buffers`) to poison (initialize with NaNs or lowest
    possible integers) any scratch buffers allocated by Pallas for debugging.

* Deprecations

  * `pl.debug_checks_enabled` is deprecated. Use `pl.enable_debug_checks.value`.
  * `pl.dot` was moved into {mod}`jax.experimental.pallas.triton`.
    Accessing it via {mod}`jax.experimental.pallas` is deprecated.
    You can use {func}`jax.numpy.dot`, {func}`jax.numpy.einsum` or the `@`
    operator instead in a TPU or MGPU kernel.

### TPU

* New features

  * Added `jax_pallas_auto_assign_collective_ids` config flag to allow two new
    custom semaphore barrier collective IDs modes: ('yes') assigning missing
    collective IDs automatically or ('override') overridding all collective IDs
    and assigning them automatically, both based on the serialized kernel hash.

* Changes

  * {class}`jax.experimental.pallas.tpu.CompilerParams` now defaults
    ``needs_layout_passes`` to True. The layout passes are still a work in
    progress. Please file a bug if you encounter a compilation error with
    them enabled.
  * {class}`jax.experimental.pallas.tpu.CompilerParams` now defaults
    ``use_tc_tiling_on_sc`` to True for SparseCore kernels.

* Removals

  * Removed the previously deprecated
    {class}`jax.experimental.pallas.tpu.KernelType` and
    {func}`jax.experimental.pallas.tpu.repeat`.

* Deprecations

  * Deprecated `pltpu.HOST` and `pltpu.MemorySpace.HOST` in favor of `pl.HOST`.

### Mosaic GPU

* New features

  * Support using {func}`jax.experimental.pallas.multiple_of` to specify
    divisibility requirements on dynamic indices.
  * Support allocating multidimensional `plgpu.Barrier`s and
    `plgpu.ClusterBarrier`s, by providing a nD shape as the `num_barriers`
    parameter.
  * Support for TMEM references with batch dimensions. This includes indexing
    over batch dimensions and `plgpu.async_store_tmem` support for TMEM
    references with batch dimensions.
  * Support TMA scatter.
  * Rename `TMA_GATHER_INDICES_LAYOUT` to `TMA_INDICES_LAYOUT`.

* Changes

  * Breaking change: {func}`jax.experimental.pallas.program_id` and
    {func}`jax.experimental.pallas.num_programs` no longer work inside
    kernels defined via {func}`jax.experimental.pallas.mosaic_gpu.kernel`.
    Use {func}`jax.lax.axis_index` and {func}`jax.lax.axis_size` instead.
  * {func}`jax.experimental.pallas.mosaic_gpu.kernel` now has the same API as
    {func}`jax.experimental.pallas.kernel`, meaning that it can be used as
    a decorator and also uses ``out_type`` and ``scratch_types`` instead of
    ``out_shape`` and ``scratch_shapes``.

* Removals

  * Deleted `plgpu.unswizzle_ref` and `plgpu.untile_ref`.

* Deprecations

  * Using {func}`jax.experimental.pallas.pallas_call` for Mosaic GPU kernels
    is deprecated. Please migrate to
    {func}`jax.experimental.pallas.mosaic_gpu.kernel` and
    {func}`jax.experimental.pallas.mosaic_gpu.emit_pipeline`.

## Released with JAX 0.10.1

* Changes

  * Added {func}`jax.experimental.pallas.align_to`, a utility that rounds a
    value up to the nearest multiple of a given alignment.
  * {func}`jax.experimental.pallas.pallas_call` no longer supports checkify.
    We expect this change to affect few users, as in our experience most
    kernels either perform no checking or use
    {func}`jax.experimental.pallas.debug_check` for conditionally-enabled
    runtime checks.
  * {func}`jax.experimental.pallas.kernel` now always aliases Refs that are
    passed in or closed-over.

### TPU

* Removals

  * Removed the `kernel_type` field from
    {class}`jax.experimental.pallas.tpu.CompilerParams`. It was only used for
    writing SparseCore kernels via {func}`jax.experimental.pallas.pallas_call`,
    which is now unsupported. The recommended API for SparseCore kernels is
    {func}`jax.experimental.pallas.kernel`.


### Mosaic GPU

* New features

  * Added {func}`jax.experimental.pallas.mosaic_gpu.barrier_test` function; a
    non-blocking equivalent of
    {func}`jax.experimental.pallas.mosaic_gpu.barrier_wait` only supported in
    a warp context.

* Changes

  * Breaking change: removed `plgpu.TransposeTransform`.

## Released with JAX 0.10.0

* Changes

  * Breaking change: refactored `pl.kernel` to use `out_type` instead of
    `out_shape` and `scratch_types` instead of `scratch_shapes`. Existing
    usages calling {func}`jax.experimental.pallas.kernel` with these keyword
    arguments must be updated.

### TPU

* Deprecations

  * `pltpu.semaphore`, `pltpu.DeviceIdType`, `pltpu.semaphore_signal`,
    `pltpu.semaphore_wait`, and `pltpu.semaphore_read` are now available in
    {mod}`jax.experimental.pallas`. Accessing them via
    {mod}`jax.experimental.pallas.tpu` is deprecated.

* Removals

  * Removed the previously deprecated `pltpu.ANY` and `pltpu.MemorySpace.ANY`.
    Use `pl.ANY` instead.
  * Removed the deprecated `pltpu.delay`, which is now available as `pl.delay`.

### Mosaic GPU

* New features

  * Added the `leader_tracked` argument to `ClusterBarrier`, which allows
    tracking barrier completions solely from the leader block along a specific
    axis in a cluster.

## Released with JAX 0.9.2

* New features:

  * Added support for atomics to the Mosaic GPU backend, through
    {func}`jax.experimental.pallas.mosaic_gpu.atomic_add`,
    {func}`jax.experimental.pallas.mosaic_gpu.atomic_max`,
    {func}`jax.experimental.pallas.mosaic_gpu.atomic_min`,
    {func}`jax.experimental.pallas.mosaic_gpu.atomic_and`,
    {func}`jax.experimental.pallas.mosaic_gpu.atomic_or`, and
    {func}`jax.experimental.pallas.mosaic_gpu.atomic_xor`.

  * Added a `leader_tracked` argument to
    {func}`jax.experimental.pallas.mosaic_gpu.copy_gmem_to_smem`. This adds
    support for cluster-collective partitioned/replicated GMEM to SMEM copies
    whose completion is tracked only by the leader block. Removed the
    `partitioned_axis` argument (which provided limited access to this feature)
    from the API.

## Released with JAX 0.9.1

* New features:

  * Added a {func}`jax.experimental.pallas.with_scoped` decorator that provides
    the function with scope-allocated scratch buffers.

* Changes

  * Removed the `backend` argument of
    {func}`jax.experimental.pallas.pallas_call` in favor of `compiler_params`.
    For example, to force the use of the Triton backend you have to now write
    `compiler_params=pltriton.CompilerParams()`, where `pltriton` refers to
    {mod}`jax.experimental.pallas.triton`.
  * Renamed {class}`jax.experimental.pallas.tpu.KernelType` to `CoreType`. The
    old name is deprecated and will be removed in a future release.

## Released with JAX 0.9.0

* New features:

  * Added a `reduction_scratch_bytes` field to
    {class}`jax.experimental.pallas.mosaic_gpu.CompilerParams`. This gives user
    control over how much shared memory Pallas is allowed to reserve for
    cross-warp reductions on GPU. Increasing this value typically allows for
    faster reductions.

* Changes

  * The default lowering path on GPU now goes through Mosaic GPU. To keep using
    Triton, call {func}`jax.experimental.pallas.pallas_call` with
    the `backend` argument set to `'triton'`.

* Removals

  * Removed the previously deprecated `pl.atomic_*`, `pl.load`, `pl.store`,
    `pl.swap` and `pl.max_contiguous`.

## Released with jax 0.8.1

* New features:

  * Added {func}`jax.experimental.pallas.tpu.get_tpu_info` to get TPU hardware information.

* Deprecations

  * `pl.max_contiguous` has been moved to {mod}`jax.experimental.pallas.triton`.
    Accessing it via {mod}`jax.experimental.pallas` is deprecated.
  * `pl.swap` is deprecated and will be removed in a future release. Use
    indexing or backend-specific loading/storing APIs instead.

* Removals

  * Removed the previously deprecated
    {class}`jax.experimental.pallas.tpu.TPUCompilerParams`,
    {class}`jax.experimental.pallas.tpu.TPUMemorySpace`,
    {class}`jax.experimental.pallas.tpu.TritonCompilerParams`.

## Released with jax 0.7.1

* New features:

  * `pltpu.make_async_remote_copy` and `pltpu.semaphore_signal`'s `device_id`
    argument now allows user to pass in a dictionary that only specifies the
    device index along the communication axis, instead of the full coordinates.
    It also supports TPU core id index.
  * `jax.debug.print` now works in Pallas kernels and is the recommended way to
    print.

* Deprecations

  * `pl.atomic_*` APIs have been moved to {mod}`jax.experimental.pallas.triton`.
    Accessing them via {mod}`jax.experimental.pallas` is deprecated.
  * `pl.load` and `pl.store` are deprecated. Use indexing or backend-specific
    loading/storing APIs instead.

## Released with jax 0.7.0

* New functionality

  * Added a new decorator {func}`jax.experimental.pallas.loop` which allows
    to write stateless loops as functions.
  * Added new multiple buffering and lookahead functionality to
    {func}`jax.experimental.pallas.tpu.emit_pipeline`. Input buffers can now
    be multiple-buffered with more than 2 buffers and support a lookahead option
    to fetch blocks that are an arbitrary number of grid iterations ahead
    rather than the immediate next iterations. Additionally, pipeline state
    can now be held in registers to reduce scalar memory usage.

* Deprecations

  * {class}`jax.experimental.pallas.triton.TritonCompilerParams` has been
    renamed to {class}`jax.experimental.pallas.triton.CompilerParams`. The
    old name is deprecated and will be removed in a future release.
  * {class}`jax.experimental.pallas.tpu.TPUCompilerParams`
    and {class}`jax.experimental.pallas.tpu.TPUMemorySpace` have been
    renamed to {class}`jax.experimental.pallas.tpu.CompilerParams`
    and {class}`jax.experimental.pallas.tpu.MemorySpace`. The
    old names are deprecated and will be removed in a future release.

## Released with jax 0.6.1

* Removals

  * Removed previously deprecated {mod}`jax.experimental.pallas.gpu`. To use
    the Triton backend import {mod}`jax.experimental.pallas.triton`.

* Changes

  * {func}`jax.experimental.pallas.BlockSpec` now takes in special types in
    addition to ints/None in the `block_shape`. `indexing_mode` has been
    removed. To achieve "Unblocked", pass a `pl.Element(size)` into
    `block_shape` for each entry that needs unblocked indexing.
  * {func}`jax.experimental.pallas.pallas_call` now requires `compiler_params`
    to be a backend-specific dataclass instead of a param to value mapping.
  * {func}`jax.experimental.pallas.debug_check` is now supported both on
    TPU and Mosaic GPU. Previously, this functionality was only supported
    on TPU and required using the APIs from {mod}`jax.experimental.checkify`.
    Note that debug checks are not executed unless
    {data}`jax.experimental.pallas.enable_debug_checks` is set.

## Released with jax 0.5.0

* New functionality

  * Added vector support for {func}`jax.experimental.pallas.debug_print` on TPU.

## Released with jax 0.4.37

* New functionality

  * Added support for `DotAlgorithmPreset` precision arguments for `dot`
    lowering on Triton backend.

## Released with jax 0.4.36 (December 6, 2024)

## Released with jax 0.4.35 (October 22, 2024)

* Removals

  * Removed previously deprecated aliases
    {class}`jax.experimental.pallas.tpu.CostEstimate` and
    {func}`jax.experimental.tpu.run_scoped`. Both  are now available in
    {mod}`jax.experimental.pallas`.

* New functionality

  * Added a cost estimate tool {func}`pl.estimate_cost` for automatically
  constructing a kernel cost estimate from a JAX reference function.

## Released with jax 0.4.34 (October 4, 2024)

* Changes

  * {func}`jax.experimental.pallas.debug_print` no longer requires all arguments
    to be scalars. The restrictions on the arguments are backend-specific:
    Non-scalar arguments are currently only supported on GPU, when using Triton.
  * {class}`jax.experimental.pallas.BlockSpec` no longer supports the previously
    deprecated argument order, where `index_map` comes before `block_shape`.

* Deprecations

  * The {mod}`jax.experimental.pallas.gpu` submodule is deprecated to avoid
    ambiguite with {mod}`jax.experimental.pallas.mosaic_gpu`. To use the
    Triton backend import {mod}`jax.experimental.pallas.triton`.

* New functionality

  * {func}`jax.experimental.pallas.pallas_call` now accepts `scratch_shapes`,
    a PyTree specifying backend-specific temporary objects needed by the
    kernel, for example, buffers, synchronization primitives etc.
  * {func}`checkify.check` can now be used to insert runtime asserts when
    pallas_call is called with the `pltpu.enable_runtime_assert(True)` context
    manager.

## Released with jax 0.4.33 (September 16, 2024)

## Released with jax 0.4.32 (September 11, 2024)

* Changes
  * The kernel function is not allowed to close over constants. Instead, all the needed arrays
    must be passed as inputs, with proper block specs ({jax-issue}`#22746`).

* New functionality
  * Improved error messages for mistakes in the signature of the index map functions,
    to include the name and source location of the index map.

##  Released with jax 0.4.31 (July 29, 2024)

* Changes
  * {class}`jax.experimental.pallas.BlockSpec` now expects `block_shape` to
    be passed *before* `index_map`. The old argument order is deprecated and
    will be removed in a future release.
  * {class}`jax.experimental.pallas.GridSpec` does not have anymore the `in_specs_tree`,
    and the `out_specs_tree` fields, and the `in_specs` and `out_specs` tree now
    store the values as pytrees of BlockSpec. Previously, `in_specs` and
    `out_specs` were flattened ({jax-issue}`#22552`).
  * The method `compute_index` of {class}`jax.experimental.pallas.GridSpec` has
    been removed because it is private. Similarly, the `get_grid_mapping` and
    `unzip_dynamic_bounds` have been removed from `BlockSpec` ({jax-issue}`#22593`).
  * Fixed the interpret mode to work with BlockSpec that involve padding
    ({jax-issue}`#22275`).
    Padding in interpret mode will be with NaN, to help debug out-of-bounds
    errors, but this behavior is not present when running in custom kernel mode,
    and should not be depended on.
  * Previously it was possible to import many APIs that are meant to be
    private, as `jax.experimental.pallas.pallas`. This is not possible anymore.

* New Functionality
  * Added documentation for BlockSpec: {ref}`pallas_grids_and_blockspecs`.
  * Improved error messages for the {func}`jax.experimental.pallas.pallas_call`
    API.
  * Added lowering rules for TPU for `lax.shift_right_arithmetic` ({jax-issue}`#22279`)
    and `lax.erf_inv` ({jax-issue}`#22310`).
  * Added initial support for shape polymorphism for the Pallas TPU custom kernels\
    ({jax-issue}`#22084`).
  * Added TPU support for checkify. ({jax-issue}`#22480`)
  * Added clearer error messages when the block sizes do not match the TPU
    requirements. Previously, the errors were coming from the Mosaic backend
    and did not have useful Python stack traces.
  * Added support for TPU lowering with 1D blocks, and relaxed the requirements
    for the block sizes with at least 2 dimensions: the last 2 dimensions must
    be divisible by 8 and 128 respectively, unless they span the entire
    corresponding array dimension. Previously, block dimensions that spanned the
    entire array were allowed only if the block dimensions in the last two
    dimensions were smaller than 8 and 128 respectively.

## Released with JAX 0.4.30 (June 18, 2024)

* New Functionality
  * Added checkify support for {func}`jax.experimental.pallas.pallas_call` in
    interpret mode ({jax-issue}`#21862`).
  * Improved support for PRNG keys for TPU kernels ({jax-issue}`#21773`).
