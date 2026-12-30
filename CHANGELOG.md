# Change log

Best viewed [here](https://docs.jax.dev/en/latest/changelog.html).
For the changes specific to the experimental Pallas APIs,
see {ref}`pallas-changelog`.

JAX follows Effort-based versioning; for a discussion of this and JAX's API
compatibility policy, refer to {ref}`api-compatibility`. For the Python and
NumPy version support policy, refer to {ref}`version-support-policy`.

<!--
Remember to align the itemized text with the first line of an item within a list.

When releasing, please add the new-release-boilerplate to docs/pallas/CHANGELOG.md.
-->

## Unreleased

* Breaking changes
  * Dropped support for NumPy 2.2; JAX now requires NumPy 2.3 or newer.
  * JAX CUDA 12 wheels (`jax[cuda12]`) now support pre-Ampere GPUs only
    (`sm_50` through `sm_75`, including V100 and T4) and raise an error on
    Ampere (`sm_80`) and newer GPUs. Use `jax[cuda13]` (now also the default
    for `jax[cuda]`) on Ampere and newer GPUs.
  * Removed `jax.lax.psend` and `jax.lax.precv`, which were deprecated in
    JAX v0.12.0.

* Deprecations
  * `jax.experimental.thunky` is deprecated; use {mod}`jax.executor` instead
    (`jax.executor.call_executor_p` replaces `call_thunky_p`).

* Bug fixes
  * Fixed {func}`jax.random.generalized_normal` and {func}`jax.random.ball`
    returning exact zeros for large `p` ({jax-issue}`#43694`).

## JAX 0.12.2 (December 21, 2026)

* New features
  * Promoted `jax.experimental.thunky` to {mod}`jax.executor` (available via
    explicit `import jax.executor`) for authoring, inspecting, splicing, and
    executing XLA GPU `ThunkExecutor` programs, with integration support added
    for the oneAPI PJRT plugin.
  * Added {func}`jax.lax.dot_general_ext` along with
    {class}`jax.lax.BlockScaling` and {class}`jax.lax.StructuredSparsity`,
    extending {func}`jax.lax.dot_general` with per-block scale factors (and
    optional zero points and `block_sizes`) and `1:m` structured sparsity.
  * Added {func}`jax.execution_options` to pass runtime-defined custom options
    to each execution of jitted and AOT-compiled functions without retracing or
    recompiling. Nested contexts merge their options, with inner values taking
    precedence.
  * Setting configuration option `jax_embedded_constants_max_bytes=-1` now
    embeds all closed-over constants in the lowered HLO code (disabling hoisting
    constants as executable arguments). Use this instead of the removed
    `jax_use_simplified_jaxpr_constants=False`; see {ref}`constants-note`.
  * Added configuration option `jax_allowed_constants_max_bytes` to enforce an
    upper limit on closed-over constant size in lowered code, raising an error
    identifying the first use site when exceeded; see {ref}`constants-note`.
  * Added the `jax_cpu_flush_subnormals` boolean configuration option (default
    `True`); set `False` to disable flushing subnormal floats to zero on CPU.
  * Added `grad` and `reread` keyword options to {func}`jax.ref.new_ref`
    to disable differentiation (`grad=False`) or allow {func}`jax.remat` (under
    `jax_remat3=True`) to re-read an unmutated `Ref` in the backward pass
    (`reread=True`).
  * {func}`jax.scipy.linalg.polar` with `method="qdwh"` now supports all matrix
    shapes and both `side="right"` and `side="left"`.
  * Added {func}`jax.scipy.special.cosm1` to accurately compute `cos(x) - 1`
    for small `x` (and near multiples of `2 * pi`), with forward-, reverse-,
    and higher-order differentiation and `bfloat16`/`float16` support.
  * Added {func}`jax.scipy.special.betaincinv`, the inverse of the regularized
    incomplete beta function in its last argument, with gradients with respect
    to that argument only, like {func}`jax.scipy.special.betainc`.
  * Added {func}`jax.scipy.stats.truncnorm.ppf` and
    {func}`jax.scipy.stats.truncnorm.isf` with forward-, reverse-, and
    higher-order differentiation, and added `bfloat16` and `float16` support
    across {mod}`jax.scipy.stats.truncnorm` (evaluated internally in `float32`).
  * Enabled `complex32` and `bcomplex32` (`float16` and `bfloat16` complex
    types) in {func}`jax.lax.complex`, {func}`jax.lax.real`,
    {func}`jax.lax.imag`, {func}`jax.lax.conj`, {func}`jax.lax.abs`, and
    {func}`jax.numpy.iscomplexobj`.
  * Added `float8_e5m3fnu` support to {mod}`jax.ffi`, and
    declared oneAPI linear algebra and `threefry2x32` FFI targets stable for
    {mod}`jax.export`.

* Breaking changes
  * `scipy` is no longer a required runtime dependency of `jax` or `jaxlib`;
    install `scipy` explicitly if your code or optional SciPy-backed helpers
    (e.g. `jax.experimental.sparse.linalg`) depend on it.
  * `jax` and `jaxlib` now require `ml_dtypes` version 0.7.0 or newer; `int1`,
    `uint1`, `float8_e5m3fnu`, `complex32`, and `bcomplex32` are now
    unconditionally exported in {mod}`jax.numpy`.
  * Removed the previously deprecated `jax.experimental.pallas.triton` module
    and `jaxlib.triton` MLIR bindings. Migrate GPU Pallas kernels to
    {mod}`jax.pallas.mosaic_gpu` (see {ref}`pallas-changelog`), or use the
    official Triton bindings and
    [`jax-triton`](https://github.com/jax-ml/jax-triton).
  * Removed the `jax_use_simplified_jaxpr_constants` configuration option (and
    `JAX_USE_SIMPLIFIED_JAXPR_CONSTANTS` environment variable). To embed all
    closed-over constants instead of hoisting them as executable arguments
    (formerly `jax_use_simplified_jaxpr_constants=False`), set
    `jax_embedded_constants_max_bytes=-1`. See {ref}`constants-note` for
    details.
  * Removed the temporary `jax_accurate_default_erfc` configuration option; the
    single-branch polynomial default lowering of {func}`jax.lax.erfc` enabled
    in JAX 0.12.1 is now permanent.
  * Input buffers marked for donation (`donate_argnums` / `donate_argnames`)
    in {func}`jax.jit` are now always marked deleted after execution on CPU,
    GPU, and TPU, even when XLA does not alias a donated input to an output
    buffer.
  * oneAPI Linux plugin wheels now target `manylinux_2_35` (`glibc >= 2.35`),
    up from `manylinux_2_31`.

* Deprecations
  * Calling {func}`jax.numpy.dot` with `a.ndim >= 2` and `b.ndim > 2` is now
    deprecated (following NumPy 2.6). Use {func}`jax.numpy.tensordot` with
    `axes=(-1, -2)` to preserve the current behavior, or
    {func}`jax.numpy.matmul` for batched matrix multiplication.
  * Passing `mode="full"` to {func}`jax.numpy.linalg.qr` is now deprecated in
    favor of `mode="reduced"` (following its removal in NumPy 2.6).
  * Passing an incompatible `preferred_element_type` to {func}`jax.lax.dot`,
    {func}`jax.lax.dot_general`, {func}`jax.lax.ragged_dot`,
    {func}`jax.lax.ragged_dot_general`, or higher-level contractions such as
    {func}`jax.numpy.matmul` and {func}`jax.numpy.einsum` is now deprecated and
    will raise a `TypeError` in a future release ({jax-issue}`#42951`,
    {jax-issue}`#43455`).

* Changes
  * Bumped the pinned `libtpu` dependency for `jax[tpu]` from `0.0.53.*` to
    `0.0.55.*`.
  * `jaxlib` now builds and links 64-bit (ILP64) Reference LAPACK 3.12.1 from
    source instead of loading `scipy.linalg` at runtime, fixing 32-bit integer
    overflows on large matrices ({jax-issue}`#10411`, {jax-issue}`#10420`,
    {jax-issue}`#20904`, {jax-issue}`#35919`) and running batched CPU LAPACK
    calls in parallel ({jax-issue}`#36927`).
  * CPU and GPU PJRT devices (and TPU PJRT devices with `libtpu >= 0.0.56`) now
    always expose the transfer-only `"swap"` addressable memory space.
  * Disabled `jax_captured_constants_warn_bytes` by default (now `-1`).
  * Differentiating {func}`jax.lax.scan` no longer hoists loop-invariant body
    expressions during partial evaluation, keeping zero-argument callbacks
    inside the loop under {func}`jax.grad` ({jax-issue}`#16637`) and avoiding
    stacked copies of loop-invariant residuals ({jax-issue}`#43346`).
  * Operations in {func}`jax.custom_vjp` backward rules now include their
    backward-rule source frames ahead of the forward call site.
  * Rewrote {mod}`jax.scipy.stats.truncnorm` (`logpdf`, `pdf`, `logcdf`, `cdf`,
    `logsf`, and `sf`) with custom derivatives, improving accuracy on narrow
    intervals and in the tails, avoiding upfront broadcasting of `(a, b)` to
    the shape of `x`, and supporting accurate higher-order differentiation.
  * {func}`jax.random.gumbel` (and {func}`jax.random.categorical`) with
    `dtype=float32` and `mode="highest"` now draws two bit streams in a single
    PRNG pass (`num_streams=2`), changing the exact random values produced for
    a fixed key under multi-stream PRNGs (the output distribution is
    unchanged).
  * A {func}`jax.jit`-decorated function with `compiler_options` can now be
    called inside another `jit` or transformed with, e.g., {func}`jax.grad` or
    {func}`jax.linearize`. Under top-level transformations its
    `compiler_options` still apply; inside another `jit` they are ignored
    (logged at `WARNING` when `jax_log_compiles` is enabled). Previously this
    raised a `ValueError`.
  * `jax_numpy_dtype_promotion='strict'` now allows promotion between real and
    complex floating-point dtypes when the real dtype matches the complex
    element dtype (`float32` with `complex64`, and `float64` with `complex128`),
    as well as between `float32` or `float64` and weakly-typed Python `complex`
    scalars. Promotions that change floating-point precision (such as `float32`
    with `complex128`, or `float16` with `complex64`) still raise a
    {class}`~jax.dtypes.TypePromotionError`.
  * On CPU, {func}`jax.lax.exp2` ({func}`jax.numpy.exp2`) now uses vectorized
    SIMD kernels (within 1.0 ULP, relaxed from 0.5 ULP) and {func}`jax.lax.exp`
    uses YNNPACK SIMD kernels (`float64` error tightened from 2.0 to 1.5 ULPs);
    also improved accuracy in {func}`jax.scipy.special.kl_div` and
    {mod}`jax.scipy.stats.cauchy`.
  * Packaging updates: Linux wheels dynamically link `libgcc_s.so.1` instead of
    bundling `libunwind` (`manylinux_2_27` unchanged), Windows builds move to
    C++20 / LLVM 22, hermetic CUDA builds use NCCL 2.32.7, and ROCm 10 builds
    target ROCm 10.2.

* Bug fixes
  * Duplicate indices in `argnums` now raise `ValueError` in {func}`jax.grad`,
    {func}`jax.value_and_grad`, {func}`jax.jacfwd`, {func}`jax.jacrev`, and
    {func}`jax.fwd_and_bwd` ({jax-issue}`#42952`).
  * Fixed {func}`jax.numpy.linalg.eigh` and {func}`jax.lax.linalg.eigh` on TPU
    for matrices larger than 256 rows: singular or trivial QDWH split points
    are now retried with perturbed shifts instead of silently returning wrong
    eigenvalues, and non-finite inputs now return `nan` instead of hanging
    ({jax-issue}`#43429`).
  * Added a custom JVP rule for {func}`jax.numpy.linalg.lstsq` (fixing `nan`
    gradients at repeated singular values) and fixed batched JVP column
    permutation in pivoted {func}`jax.lax.linalg.qr`.
  * Fixed intermediate gradient overflow in {func}`jax.lax.rsqrt`
    ({jax-issue}`#43279`) and {func}`jax.scipy.special.xlogy` /
    {func}`jax.scipy.special.xlog1py` ({jax-issue}`#43242`), plus a `float32`
    GPU step-error inconsistency in `jax.experimental.ode.odeint`.
  * Fixed {func}`jax.shard_map` and {func}`jax.vmap` reusing cached mesh/axis
    state across calls, `AbstractMesh` reshaping in {func}`jax.shard_map`
    ({jax-issue}`#43492`), and `jax.experimental.multihost_utils` collectives
    when `jax.devices()` is not grouped by `process_index`.
  * Made jaxpr tracing deterministic regardless of Python cyclic GC timing
    ({jax-issue}`#43435`).
  * Fixed persistent compilation cache keys for multi-process CPU runs
    ({jax-issue}`#42734`) and Python 3.14+ `compression.zstd`.
  * {func}`jax.numpy.logspace` now broadcasts a non-scalar `base` against
    `start` and `stop` and expands it along `axis`, as NumPy does. Previously
    it returned the wrong shape or values, or raised an error.
  * Fixed {mod}`jax.scipy.stats.truncnorm` bugs: functions now return `nan`
    when `scale <= 0` (matching SciPy), `logpdf` and `pdf` no longer return
    `nan`, `-inf`, or `0` when `scale**2` underflows or overflows, and
    derivatives no longer produce `nan` at infinite bounds, in the tails, or at
    or outside the support boundaries.
  * Fixed second-order differentiation of {func}`jax.scipy.special.erfcx` on
    non-scalar arrays.
  * Fixed {func}`jax.scipy.signal.stft`, {func}`jax.scipy.signal.csd` and
    {func}`jax.scipy.signal.welch` passing transposed segments to a callable
    `detrend`, which produced incorrect results; segments are now passed in the
    same layout as in SciPy ({jax-issue}`#42599`).
  * {func}`jax.numpy.polyfit` now accepts integer coordinates when using the
    default `rcond` ({jax-issue}`#43102`).
  * {func}`jax.scipy.sparse.linalg.cg`, {func}`~jax.scipy.sparse.linalg.gmres`
    and {func}`~jax.scipy.sparse.linalg.bicgstab` can now be differentiated in
    reverse mode when used as the tangent solve of {func}`jax.lax.custom_root`
    or inside a {func}`jax.custom_jvp` rule, which previously raised
    `NotImplementedError` ({jax-issue}`#33872`, {jax-issue}`#5309`), and
    `gmres` no longer computes a `nan` tolerance when the right-hand side has
    zero norm.
  * Fixed {func}`jax.numpy.linalg.tensorsolve` with unsorted `axes`, complex
    {func}`jax.numpy.logaddexp` and {func}`jax.numpy.logaddexp2` overflow and
    infinite-input handling ({jax-issue}`#42942`), {func}`jax.nn.one_hot` index
    wraparound on narrow integer inputs, and {func}`jax.scipy.special.hyp2f1`
    hangs for large `|a|` ({jax-issue}`#42939`).
  * Fixed free-threaded Python race conditions in `jaxlib` caches, a Windows
    `ImportError` when importing `jaxlib._jax`, and warm {func}`jax.jit` calls
    silently accepting non-native byte-order NumPy arrays
    ({jax-issue}`#42712`).
  * Included XLA:GPU and ROCm fixes for batched TRSM chunking above 65,535
    entries, RCCL symmetric memory, packed `float16`/`bfloat16` scatter atomic
    adds, per-card SMI device queries, and non-adjacent batch dimensions in
    `GemmFusion` transpose rewriting.

## JAX 0.12.1 (November 18, 2026)

* New features
  * Pallas APIs are now available under `jax.pallas` (`jax.pallas`,
    `jax.pallas.tpu`, `jax.pallas.tpu_sc`, `jax.pallas.mosaic_gpu`, and
    `jax.pallas.fuser`, via explicit `import jax.pallas`). Existing imports from
    `jax.experimental.pallas` remain valid, while `triton` and `ops` stay under
    `jax.experimental.pallas`. See {ref}`pallas-changelog` for Pallas-specific
    changes.
  * Added a keyword-only `with_logs` option to {func}`jax.grad` and
    {func}`jax.value_and_grad`, returning backward-pass logs alongside
    gradients without calling {func}`jax.vjp` directly. With `with_logs=True`,
    `grad` returns `(grad, logs)` (or `(grad, aux, logs)` when `has_aux=True`),
    and `value_and_grad` returns `(val, (grad, logs))` (or
    `((val, aux), (grad, logs))`).
  * Added `jax.avals` (along with `Mesh.axes` and `AbstractMesh.axes`) for
    concise construction of abstract array types (`ShapedArray`) with
    optional sharding annotations, such as `f32[3@X]` and `f32[()]`.
  * On Python 3.14 and later, {func}`jax.debug.print` now accepts PEP 750
    template strings (for example, `jax.debug.print(t"hello {x}")`)
    ({jax-issue}`#41565`).
  * Added `F8E4M3FN_F8E4M3FN_F32_X3` and `F8E4M3FN_F8E4M3FN_F32_X4` to
    {class}`jax.lax.DotAlgorithmPreset` (and `jax_default_matmul_precision`)
    for emulating `bfloat16` precision matrix multiplications on `bfloat16` or
    `float32` inputs using 3 or 4 `float8_e4m3fn` products accumulated in
    `float32`.
  * Added CPU support for `jax.lax.DotAlgorithmPreset.F16_F16_F32`, fixing
    {func}`jax.nn.dot_product_attention` with `implementation="xla"` and
    `float16` inputs under `jit` and `grad` on CPU.
  * Added {func}`jax.lax.fma` and {func}`jax.lax.fmuladd` for fused
    multiply-add (`a * b + c`). `fma` performs a single-rounding fused
    multiply-add where supported; `fmuladd` uses fused multiply-add when
    available and falls back safely otherwise ({jax-issue}`#23919`).
    {func}`jax.lax.polynomial` now uses `fmuladd` for floating-point evaluation.
  * Added {func}`jax.lax.sinpi`, {func}`jax.lax.cospi`, and
    {func}`jax.lax.tanpi`, which compute `sin(pi * x)`, `cos(pi * x)`, and
    `tan(pi * x)` more accurately than multiplying by `pi` first. They return
    exact values at integers and half-integers and stay accurate for large
    inputs. Window functions ({func}`jax.numpy.blackman`,
    {func}`jax.numpy.hamming`, {func}`jax.numpy.hanning`),
    {func}`jax.scipy.signal.stft`, {func}`jax.scipy.special.fresnel`, and
    Lanczos {func}`jax.image.resize` now use them for better accuracy.
  * Added {func}`jax.lax.asinpi`, {func}`jax.lax.acospi`,
    {func}`jax.lax.atanpi`, and {func}`jax.lax.atan2pi`, which compute the
    inverse trigonometric functions divided by `pi` (`asin(x) / pi`,
    `acos(x) / pi`, `atan(x) / pi`, and `atan2(x, y) / pi`).
  * Added {func}`jax.lax.exp2m1` and {func}`jax.lax.log2p1`, which compute
    `2**x - 1` and `log2(1 + x)` without losing precision near `x = 0`.
  * Added {func}`jax.scipy.special.gammaincinv` and
    {func}`jax.scipy.special.gammainccinv`, the inverses of the regularized
    lower and upper incomplete gamma functions, with gradients with respect to
    both arguments ({jax-issue}`#5350`).
  * Added {func}`jax.scipy.special.jn`, {func}`jax.scipy.special.yn`,
    {func}`jax.scipy.special.iv`, and {func}`jax.scipy.special.kn`, providing
    accurate evaluation of integer-order Bessel functions and modified Bessel
    functions of the first and second kind (for static integer orders, with
    support for real and complex inputs and automatic differentiation).
  * Added {func}`jax.scipy.special.ndtri_exp`, the inverse of
    {func}`jax.scipy.special.log_ndtr` (`ndtri(exp(y))` without underflow or
    cancellation in log-probability space), supporting accurate forward-,
    reverse-, and higher-order differentiation.
  * {func}`jax.numpy.histogram_bin_edges` and {func}`jax.numpy.histogram` now
    accept `bins="sqrt"` and `bins="sturges"` to choose bin counts
    automatically, matching NumPy ({jax-issue}`#42199`).
  * Added the keyword-only `device` argument to {func}`jax.numpy.logspace` and
    {func}`jax.numpy.geomspace` ({jax-issue}`#41659`).
  * Added the keyword-only `correction` argument (NumPy 2.0 alias for `ddof`)
    to {func}`jax.numpy.nanvar` and {func}`jax.numpy.nanstd`
    ({jax-issue}`#41696`).
  * Added an optional `mode` keyword argument to {func}`jax.random.normal`
    (controlled by the new `jax_random_normal_mode` config option, default
    `"low"`). `"low"` keeps existing behavior (truncating around ±5.3 standard
    deviations in `float32`); `"high"` uses more random bits per sample (~±6.3
    in `float32`, ±9.4 in `float64`), and `"highest"` uses two random streams
    to reach roughly ±9.1 in `float32` without enabling `x64`.
  * Added an optional keyword-only `mode` argument to
    {func}`jax.random.truncated_normal` (default `"low"`). Setting `mode="high"`
    improves tail accuracy and eliminates boundary clamping spikes at extreme
    truncation bounds and in 16-bit floating-point types.
  * Added a keyword-only `num_streams` argument to {func}`jax.random.bits` to
    generate a tuple of `1`, `2`, or `4` independent unsigned integer arrays in
    parallel from the underlying generator's native bit streams.
  * Added optional `out_sharding` support to {func}`jax.lax.scatter` (and
    `scatter_add`, `scatter_sub`, `scatter_mul`, `scatter_min`, `scatter_max`,
    `scatter_apply`), {func}`jax.lax.gather`, {func}`jax.numpy.take`
    (`Array.take`), {func}`jax.numpy.take_along_axis`, {func}`jax.numpy.sum`,
    {func}`jax.numpy.max`, {func}`jax.numpy.quantile`,
    {func}`jax.numpy.nanquantile`, and {func}`jax.numpy.nanpercentile` (and
    native pass-through in {func}`jax.numpy.percentile`).
  * {func}`jax.lax.top_k`, {func}`jax.lax.approx_max_k`, and
    {func}`jax.lax.approx_min_k` now support sharded reduction axes under
    explicit sharding.
  * {func}`jax.dlpack.from_dlpack` (and {func}`jax.numpy.from_dlpack`) now
    accept `jax.experimental.layout.Format` in their `device` argument to
    specify device-local layouts (such as a linear layout `tiling=((1,),)` for
    TPU pinned host memory buffers, `kDLTPUHost`; `Layout.AUTO` is not
    supported). When `copy=None`, importing `kDLTPUHost` buffers now falls back
    to copying if zero-copy sharing is not possible.
  * {func}`jax.experimental.serialize_executable.serialize` now supports saving
    and loading compiled functions that capture large constant arrays (see
    Breaking changes regarding format version).
  * [ROCm] Added `pip` extras (`jax[rocm]`, `jax[rocm7]`, `jax[rocm10]`, and
    per-GPU-target `jax[rocm7-device-<gfxNNN>]` /
    `jax[rocm10-device-<gfxNNN>]`) to install AMD's TheRock ROCm wheels directly
    from AMD's package index without a pre-installed system ROCm
    (`jax[rocm7-local]` remains for pre-installed ROCm) ({jax-issue}`#41331`).

* Breaking changes
  * The `jax_use_simplified_jaxpr_constants` configuration flag is now `True`
    by default. Non-scalar constant arrays captured from outside a jitted
    function are now passed as separate inputs to compiled executables rather
    than embedded inline, reducing executable size and avoiding host copies
    during lowering. See {ref}`constants-note` for details, including how to
    recognize a breakage and migrate your code. You can temporarily set
    `JAX_USE_SIMPLIFIED_JAXPR_CONSTANTS=False` to restore the previous behavior;
    the flag will be removed in a future release.
  * Removed support for the legacy GSPMD partitioner
    (`jax_use_shardy_partitioner=False`). JAX now always uses the Shardy
    partitioner, which has been the default for about a year. Custom
    partitioning rules in `jax.experimental.custom_partitioning` that only
    implement legacy GSPMD callbacks (instead of `sharding_rule`) now raise
    `NotImplementedError`.
  * Updated the binary format written by
    {func}`jax.experimental.serialize_executable.serialize` to version 3 to
    support captured constant arrays. Loading executables saved with JAX
    `0.12.0` or earlier via
    {func}`jax.experimental.serialize_executable.deserialize_and_load` now
    raises `ValueError`.
  * `jax.random` samplers now propagate `out_sharding` directly per shard
    instead of falling back to automatic sharding or inserting hidden
    all-gathers. Requesting an `out_sharding` that shards non-key dimensions
    now requires a partitionable generator (`threefry2x32`, `rbg`, or
    `unsafe_rbg`, with `jax_threefry_partitionable=True`), raising
    `NotImplementedError` otherwise. Conflicting parameter shardings or
    sharding non-batch axes in composite samplers (`permutation`,
    `categorical`, `multivariate_normal`, `orthogonal`, `poisson`) now raise
    `ShardingTypeError`.
  * {func}`jax.random.poisson` with `method="exact"` (the default) now keeps
    the first accepted sample per element so draws do not depend on how the
    array is sharded across devices. This can change the exact integer values
    drawn for multi-element arrays when `lam >= 10`.
  * {func}`jax.numpy.histogram` now requires `out_sharding` to be fully
    replicated (raising `ShardingTypeError` otherwise) and, under explicit
    sharding, requires `weights` to match the sharding of `a`.
  * {func}`jax.scipy.signal.welch` and {func}`jax.scipy.signal.csd` (as well as
    {func}`jax.scipy.signal.stft` when explicitly passed `nperseg=None`) now
    default `nperseg` to `256` when `window` is a string or tuple, matching
    SciPy and the documentation. Previously, inputs longer than `256` used the
    full signal length, so output shapes and values may change
    ({jax-issue}`#40012`).

* Deprecations
  * {class}`jax.sharding.SingleDeviceSharding` is deprecated. Use
    `jax.sharding.make_single_device_sharding` to construct a single-device
    sharding, and `jax.sharding.is_single_device_sharding` to check whether a
    sharding targets a single device (replacing
    `isinstance(..., SingleDeviceSharding)`).
  * The `jax_use_shardy_partitioner` configuration flag is deprecated and is now
    a no-op (setting it to `False` is silently ignored). JAX always uses the
    Shardy partitioner, and the flag will be removed in a future release.
  * `jax.scipy.special.bessel_jn` is deprecated; use
    {func}`jax.scipy.special.jn` instead, which is more accurate and evaluates
    only the single `n`-th Bessel function directly (note that `bessel_jn`
    returned all orders `0..v`, whereas `jn(n, z)` returns only order `n`).

* Changes
  * On GPU, when neither `XLA_CLIENT_MEM_FRACTION` nor its deprecated alias
    `XLA_PYTHON_CLIENT_MEM_FRACTION` is set, JAX now preallocates 75% of GPU
    memory at startup and allows the default GPU memory pool to grow up to
    available device memory as needed for ordinary (non-collective) buffers
    (XLA's `0.75+` policy). Set `XLA_CLIENT_MEM_FRACTION=0.75` to keep the
    previous fixed limit. Explicit XLA memory-policy flags take precedence, and
    allocator modes that do not support growth retain their existing behavior
    ({jax-issue}`#41831`).
  * Cached per-primitive compiled wrappers when running {func}`jax.shard_map`
    eagerly (outside `jax.jit` or under `jax.disable_jit()`), avoiding repeated
    recompilation ({jax-issue}`#42470`).
  * {meth}`jax.sharding.NamedSharding.shard_shape` now supports meshes with
    manual axes.
  * Enabled the custom derivative rule for {func}`jax.nn.softmax` (and
    {func}`jax.scipy.special.softmax`) by default
    (`jax_softmax_custom_jvp=True`), improving memory use and numerical
    stability during differentiation. Set
    `jax.config.update("jax_softmax_custom_jvp", False)` to temporarily restore
    the previous behavior.
  * On CPU, {func}`jax.lax.log` and {func}`jax.lax.log1p` now use vectorized
    kernels on x86-64 (AVX2/AVX-512) and ARM64 (NEON), speeding up `float64` by
    1.7×–4.4× and `float32` by 19%–37%. This improves `float32` accuracy for
    `log1p`, `log10`, `logit`, `acosh`, `asinh`, and `atanh`, and relaxes
    `float64` CPU `log` max error from 0.5 to 1.5 units in the last place
    (ULPs), matching GPU; CPU tests expecting bit-exact `float64` `log` may see
    ~1 ULP shifts.
  * On GPU and TPU, `accumulate` for {func}`jax.numpy.bitwise_and`,
    {func}`jax.numpy.bitwise_or`, {func}`jax.numpy.bitwise_xor`,
    {func}`jax.numpy.logical_and`, {func}`jax.numpy.logical_or`,
    {func}`jax.numpy.logical_xor`, {func}`jax.numpy.maximum`, and
    {func}`jax.numpy.minimum` now uses a parallel prefix scan for integer and
    boolean outputs, which is much faster for long axes ({jax-issue}`#28097`).
  * {func}`jax.scipy.fft.dct` and {func}`jax.scipy.fft.idct`
    ({func}`jax.scipy.fft.idctn`) now use real FFTs (`rfft` / `irfft`) instead
    of full complex FFTs, speeding up batched `idct` by up to 2.7× on GPU and
    9.4× on CPU ({jax-issue}`#42467`, {jax-issue}`#42583`).
  * Simplified gradients of {func}`jax.numpy.logaddexp` and
    {func}`jax.numpy.logaddexp2` using {func}`jax.lax.logistic`, making
    gradient evaluation ~2–3× faster on CPU. Note that the gradient at
    `(inf, inf)` now returns `nan` instead of `1.0` ({jax-issue}`#41914`).
  * Replaced large elementwise computations for {func}`jax.lax.lgamma`
    ({func}`jax.scipy.special.gammaln`) and {func}`jax.lax.digamma`
    ({func}`jax.scipy.special.digamma`) with dedicated vectorized CPU kernels
    (using `highway`, added as a `MODULE.bazel` dependency) and GPU kernels
    (CUDA/ROCm), improving compile time and speed while keeping error within
    0.5 ULP (`bfloat16`) and 1.0 ULP (`float16`, `float32`, `float64`) across
    CPU, GPU, and TPU. Also preserves very small (subnormal) inputs on GPU
    instead of returning `±inf`.
  * Mixed real and complex {func}`jax.numpy.add`, {func}`jax.numpy.subtract`,
    {func}`jax.numpy.multiply`, and {func}`jax.numpy.true_divide`
    (`complex / real`) no longer convert the real input to complex before
    operating. This avoids unnecessary operations on zeros and fixes edge cases
    with infinities and signed zeros (for example, `0.5 * (inf + 1j)` now
    returns `inf + 0.5j` instead of `inf + nan*j`).
  * Enabled a more accurate default implementation of {func}`jax.lax.erfc` (and
    {func}`jax.scipy.special.erfc`) (`jax_accurate_default_erfc=True`). It uses
    fewer operations, preserves very small (subnormal) outputs on CPU and GPU,
    returns `1.0` at `±0.0`, and reduces worst-case rounding error (`float32`:
    from ~66 down to ≤7.0 ULPs on CPU, ≤7.5 on GPU, ≤9.5 on TPU v6e/7x, and
    ≤69.0 on TPU v2–v5p; `float64`: from ≥350 down to ≤10.0 on CPU and GPU).
    With `accuracy=jax.lax.AccuracyMode.HIGHEST`, worst-case error drops to
    ≤1.5–2.0 ULPs with fewer operations, and `bfloat16` drops from 63 to 25 ops
    with identical results. Set `jax_accurate_default_erfc=False` to temporarily
    restore the previous behavior.
  * Enabled the more accurate implementation of {func}`jax.lax.erf_inv` by
    default (`jax_accurate_erf_inv=True`), fixing large precision loss near
    `|x| = 1` (`float32`: ~65 down to ≤2.0 ULPs on CPU, ≤2.5 on GPU/TPU v6e/7x,
    and ≤5.5 on TPU v5p; `float64`: ~500,000 down to ≤2.5 ULPs on CPU and GPU).
    Also improved first- and higher-order derivative accuracy near `|x| = 1`.
    Callers such as {func}`jax.scipy.special.erfinv`,
    {func}`jax.scipy.special.ndtri`, and default normal random samplers may see
    small last-bit numerical changes; set `jax_accurate_erf_inv=False` to
    temporarily restore the previous behavior.
  * {func}`jax.lax.exp2` / {func}`jax.numpy.exp2` and {func}`jax.lax.log2` /
    {func}`jax.numpy.log2` now lower directly to native operations and support
    `accuracy=jax.lax.AccuracyMode.HIGHEST`, greatly reducing rounding error
    across dtypes and backends (for example, `exp2` `float32` CPU: 68.5 → 0.5
    ULP, GPU: 69.0 → 2.5 ULP; `float64` CPU: 719.0 → 0.5 ULP, GPU: 719.0 → 1.0
    ULP).
  * Improved numerical accuracy across several math and special functions:
    * {func}`jax.scipy.special.gamma` and {func}`jax.scipy.special.factorial`:
      ≤0.5 ULP (`bfloat16`) and ≤1.0 ULP (`float16`/`float32`/`float64`) across
      CPU, GPU, and TPU; exact `factorial` up to `34!` (`float32`) and `170!`
      (`float64`); preserves subnormal inputs on GPU.
    * {func}`jax.lax.sinh` and {func}`jax.lax.cosh`: vectorized CPU/TPU
      implementations cut `float32` error to ≤1.0 ULP (down from 25 ULPs on CPU
      and up to ~1794 ULPs on TPU) and `float64` CPU error from 496 to ≤2.0
      ULPs, and fix premature `sinh` overflow near `±89.4`.
    * {func}`jax.lax.asin` and {func}`jax.lax.acos`: improved CPU and TPU
      `float32` error to ≤1.0 ULP and stopped flushing tiny normal inputs to
      zero in `asin` on TPU.
    * {func}`jax.lax.rsqrt`: tightened `float32` CPU error to ≤1.0 ULP on AVX
      x86-64 CPUs (≤1.5 ULP on ARM) by always running two refinement steps on
      both Intel and AMD CPUs.
    * {func}`jax.lax.bessel_i0e` and {func}`jax.lax.bessel_i1e`: faster
      implementation (~32 vs 85 ops in `float32`) cutting `float32` error from
      8.0 / 15.5 down to ≤2.0–3.0 ULPs and `float64` from 7.5–10.5 down to ≤2.0
      ULPs.
    * {func}`jax.scipy.special.logit`: fixed severe precision loss near `0.5`
      and `1` (≤2.0–3.0 ULPs in `float32`, ≤1.5 ULPs in `float64` on CPU/GPU).
    * {func}`jax.scipy.special.betaln` and {func}`jax.scipy.stats.t.logpdf`:
      rewritten `betaln` improves accuracy for extreme ratios and negative or
      tiny inputs (raising `ValueError` for complex inputs), and `t.logpdf`
      avoids catastrophic cancellation for large degrees of freedom and in
      `float32` on TPU ({jax-issue}`#38243`, {jax-issue}`#39106`,
      {jax-issue}`#41203`).
    * {func}`jax.scipy.special.ndtr` and {func}`jax.scipy.special.log_ndtr`:
      fixed large negative-tail error, positive-input precision loss, premature
      overflow, and derivative `NaN`s, with accurate higher-order derivatives
      ({jax-issue}`#41676`).
    * {func}`jax.lax.logistic` ({func}`jax.nn.sigmoid`,
      {func}`jax.scipy.special.expit`): avoids overflow for large negative
      inputs on GPU and in `float16` across all backends, preserving very small
      (subnormal) outputs instead of flushing prematurely to `0.0`.
  * JAX now uses Bazel 9.3.1 to build from source.
  * Linux and macOS source builds now compile with C++20 (Windows remains on
    C++17). Linux wheels are built with LLVM 22, statically linked `libc++`,
    and a `glibc 2.27` (`manylinux_2_27`) sysroot. Hermetic CUDA 13 builds
    upgraded from CUDA `13.0.0` to `13.4.1`, and CUDA 12 source builds now
    compile device code with Clang.
  * Bumped the pinned `libtpu` dependency for `jax[tpu]` from `0.0.50.*` to
    `0.0.53.*` ({jax-issue}`#42544`).
  * Added support for building `jaxlib` against 64-bit integer BLAS/LAPACK
    libraries (`-DJAX_LAPACK_ILP64`), and fixed
    {func}`jax.scipy.linalg.lu_solve` when SciPy uses 64-bit integer LAPACK
    with `jax_enable_x64=True`.
  * [oneAPI] Plugin wheels are now built with C++20 and target
    `manylinux_2_31` (`glibc 2.31`), allowing installation on older Linux
    distributions ({jax-issue}`#42568`).

* Bug fixes
  * Fixed separate {func}`jax.jit` instances of the same function that differ
    only in `static_argnums`, `static_argnames`, or `keep_unused` sharing
    internal dispatch cache entries, which could run the executable compiled
    for one instance with the arguments of another and return wrong results
    ({jax-issue}`#42313`).
  * Added `jax_high_dynamic_range_gumbel` to the `jax.jit` cache key
    ({jax-issue}`#40609`).
  * Fixed collective operations inside CPU loops ({func}`jax.lax.while_loop`)
    and conditionals ({func}`jax.lax.cond`) overlapping with later collectives,
    which could swap messages across processes or crash.
  * Fixed a thread-pool deadlock when multiple batched CPU linear algebra
    (LAPACK) calls run concurrently.
  * Fixed a crash (`SIGSEGV`) during complex GPU eigendecomposition
    ({func}`jax.lax.linalg.eig` / {func}`jax.numpy.linalg.eig`) when using
    MAGMA due to insufficient host buffer alignment.
  * Fixed a crash (`std::bad_function_call`) in `jaxlib` when transferring
    duplicate host shards with forced copying enabled (for example,
    `jax.device_put(..., may_alias=False)`).
  * Fixed a potential crash when registering multi-stage foreign function
    interface (FFI) targets via {func}`jax.ffi.register_ffi_target` (where the
    `record` callback pointer was left uninitialized), and added support for
    the `"record"` handler stage.
  * Fixed CPU Python callbacks ({func}`jax.pure_callback`,
    {func}`jax.experimental.io_callback`, and
    `jax.experimental.buffer_callback`) flushing very small (subnormal)
    floating-point values to zero.
  * Fixed XLA compiler and runtime issues shipped in `jaxlib`:
    * Out-of-memory failures for large GPU allocations (> 1 GiB) on WSL
      despite sufficient free memory, by falling back to 1 GiB physical chunks
      mapped into one contiguous virtual address range
      (https://github.com/openxla/xla/pull/52820).
    * Wrong numerical results on CPU when fusing a matrix multiplication with a
      broadcasted constant right-hand operand and a reduction
      ({jax-issue}`#41414`, {jax-issue}`#42549`).
    * Wrong numerical results on ARM64 SME/SME2 CPUs when fusing a matrix
      multiplication with a constant left-hand operand and a reduction
      ({jax-issue}`#42651`).
    * Wrong results on Hopper/Blackwell NVIDIA GPUs (`sm_90+`, CUDA 13.4+) for
      large-stride `float64` column scatter overwrites ({jax-issue}`#41888`).
    * Crash compiling a full-slice update (`.at[:].set(...)`) immediately
      followed by reversing the array (`[::-1]`) ({jax-issue}`#41497`).
    * `lax.log(lax.pow(a, b))` returning finite values instead of `NaN` for
      negative bases under `jax.jit` ({jax-issue}`#41261`).
    * Properly marks donated CPU buffers as deleted when an active host view
      forces a copy, and marks multi-device arrays as deleted when donating a
      non-first shard ({jax-issue}`#41256`).
  * Fixed {func}`jax.lax.pmean` and constant {func}`jax.lax.psum` dividing or
    multiplying every group by the first group's size when `axis_index_groups`
    has uneven group sizes ({jax-issue}`#41132`).
  * Fixed batching, autodiff, and sharding bugs in
    {func}`jax.lax.ragged_all_to_all` ({jax-issue}`#41697`).
  * Fixed {func}`jax.lax.while_loop` seeing stale values or dropping final
    writes when `cond_fun` reads or writes a mutable `Ref`
    ({jax-issue}`#41073`).
  * Fixed {func}`jax.lax.polynomial` errors inside {func}`jax.shard_map` with
    mixed constant and varying inputs ({jax-issue}`#41853`).
  * Prevented silent wrong results (counting constants once per device) when
    mixing unreduced or reduced arrays (under explicit sharding or `shard_map`)
    with replicated constants in `pad`, `concatenate`/`stack`, and `select_n`.
  * Fixed `out_sharding` being silently ignored when array indexing lowers to
    static or dynamic slicing.
  * Fixed `full_like` / `empty_like` in partially manual {func}`jax.shard_map`,
    mesh context mismatches when differentiating `jax.jit` with `explicit_axes`,
    and false-positive `ForbiddenCollectiveError` in
    `jax.sharding.no_collectives` on 3-operand `einsum`.
  * Fixed `jax.ref.new_ref(..., pin=True)` errors when reading/writing pinned
    references ({jax-issue}`#41846`) or pinning buffers to TPU VMEM
    ({jax-issue}`#41843`).
  * Fixed sharded `philox2x32` / `philox4x32` (`lax.mulhi`) forward-compatibility
    export and compatibility with older `jaxlib` builds.
  * Fixed `jax.export` dropping `weak_type` on outputs across `serialize` and
    `deserialize` (bumping serialization format from 12 to 13,
    backward-compatible with older payloads) ({jax-issue}`#41007`), baking
    caller stack traces into exported MLIR modules (causing non-deterministic
    exports and cache misses), and lowering `jax.lax.platform_dependent`
    branches for incompatible platforms during multi-platform export.
  * Fixed gradient `Ref` accumulator forwarding in
    `jax.custom_vjp.defvjp_with_accums` and
    `jax.custom_gradient(with_accums=...)` through `checkpoint`, `jit`, `scan`,
    and `checkify`; also fixed `remat` with tuple `prevent_cse` and closed-over
    constants, improved leaked-tracer error messages, and avoided copying in
    {func}`jax.numpy.moveaxis` when no axes move ({jax-issue}`#41717`).
  * Fixed {func}`jax.vmap` of {func}`jax.numpy.stack` emitting an unnecessary
    transpose when stacking along the batched axis ({jax-issue}`#41794`).
  * Fixed out-of-bounds unsigned integer indices (such as large `uint64` or
    `uint32` values) wrapping around modulo `2**32` instead of clamping when
    cast to signed `int32` during indexing ({jax-issue}`#42657`).
  * Fixed overflow when wrapping negative indices of narrow signed integer
    dtypes (such as `int8(-1)`) on long axes across indexing, dynamic slicing,
    {func}`jax.numpy.take`, and {func}`jax.numpy.put`; also made `jax.ds`
    slices consistent between eager and `jit` execution ({jax-issue}`#42354`,
    {jax-issue}`#42377`).
  * Fixed {func}`jax.numpy.interp` returning `nan` at and around sample points
    whose `fp` value is infinite; it now returns the sample value or the signed
    infinity, matching NumPy. For complex `fp`, the real and imaginary parts
    are now interpolated separately, as in NumPy ({jax-issue}`#42318`). Also
    fixed `interp` mishandling narrow intervals, duplicate trailing `xp`
    coordinates, `NaN` query inputs, and `NaN` derivatives at narrow or
    duplicate boundaries ({jax-issue}`#42650`).
  * Fixed {func}`jax.numpy.modf` returning `nan` as the fractional part for
    infinite inputs; it now returns a signed zero, matching NumPy
    ({jax-issue}`#41102`).
  * Fixed {func}`jax.numpy.nonzero`, {func}`jax.numpy.flatnonzero`, and
    {func}`jax.numpy.argwhere` ignoring `fill_value` on empty arrays
    ({jax-issue}`#42233`).
  * Fixed {func}`jax.numpy.nan_to_num` overwriting custom replacement values a
    second time when replacing `NaN` with infinity ({jax-issue}`#42406`).
  * Fixed infinite loops in {func}`jax.numpy.gcd` and {func}`jax.numpy.lcm` for
    minimum representable signed integers such as `int32(-2**31)`
    ({jax-issue}`#40840`).
  * Fixed {func}`jax.numpy.choose` wrapping indices when the number of choices
    exceeds a narrow index dtype's maximum ({jax-issue}`#42464`).
  * Fixed {func}`jax.numpy.kron` and {func}`jax.numpy.vander` failing on
    boolean inputs ({jax-issue}`#42462`).
  * Fixed weighted {func}`jax.numpy.quantile`, {func}`jax.numpy.nanquantile`,
    {func}`jax.numpy.percentile`, and {func}`jax.numpy.nanpercentile` (with
    `method="inverted_cdf"`) returning zero-weight elements at `q=0`
    ({jax-issue}`#42190`).
  * {func}`jax.scipy.linalg.polar` with `method="qdwh"` now honors
    `max_iterations` and accepts `eps`, as documented; previously
    `max_iterations` was silently ignored and any non-`None` `eps` raised a
    `ValueError`. Both `eps` and `max_iterations` are now static arguments of
    `polar` (for all `method` values), so passing a traced value for either
    raises an error ({jax-issue}`#41917`).
  * Fixed wrong forward-mode derivatives (`jvp`) of pivoted QR decomposition
    ({func}`jax.lax.linalg.qr`, {func}`jax.scipy.linalg.qr`) for wide matrices
    (`m < n`) ({jax-issue}`#42634`).
  * Fixed {func}`jax.scipy.linalg.toeplitz` and {func}`jax.scipy.linalg.hankel`
    spreading a single `NaN` or `inf` across the entire output matrix
    ({jax-issue}`#38635`, {jax-issue}`#38636`).
  * Fixed {func}`jax.scipy.sparse.linalg.cg` producing `NaN`s or stopping early
    when the right-hand side or initial guess has very small or very large
    magnitude (for example, during differentiation with a preconditioner)
    ({jax-issue}`#40254`).
  * Fixed {func}`jax.scipy.signal.convolve`, `convolve2d`, `correlate`, and
    `correlate2d` raising `ValueError` on mixed-size multidimensional arrays
    for `mode="full"` and `mode="same"`, matching SciPy ({jax-issue}`#42063`).
  * Fixed wrong derivatives for padded entries in
    {func}`jax.experimental.sparse.coo_fromdense` and
    {func}`jax.experimental.sparse.csr_fromdense` (`COO`/`CSR`/`CSC.fromdense`)
    when `nse > nnz` ({jax-issue}`#40624`).
  * Fixed {func}`jax.experimental.sparse.bcoo_reshape` (`BCOO.reshape`)
    miscomputing shapes for sparse arrays with dense dimensions
    ({jax-issue}`#24795`).
  * Fixed overflow and underflow in derivatives of division (`x / y`,
    {func}`jax.lax.div`) for very large or very small denominators
    ({jax-issue}`#37909`).
  * Fixed overflow, cancellation in higher-order derivatives, and `NaN`
    gradients at single-axis infinities for complex {func}`jax.numpy.abs`,
    {func}`jax.numpy.hypot`, and {func}`jax.numpy.arctan2`
    ({func}`jax.lax.atan2`) ({jax-issue}`#25681`).
  * Fixed {func}`jax.nn.soft_sign` returning `NaN` at `±inf` (now returns `±1`)
    and losing derivative accuracy for large inputs.
  * Fixed {func}`jax.nn.softmax` with `where` leaking `NaN` into gradients when
    masked-out positions have `NaN` or infinite tangents/cotangents.
  * Fixed overflow and out-of-domain derivatives in {func}`jax.nn.log1mexp`.
  * Fixed overflow and precision loss in {func}`jax.nn.squareplus` for large
    inputs in `float16` ({jax-issue}`#41647`).
  * Fixed a shape/broadcasting error in
    {func}`jax.nn.get_scaled_dot_general_config` for `'nvfp4'`
    ({jax-issue}`#42025`).
  * Fixed wrong higher-order derivatives of {func}`jax.scipy.special.fresnel`
    at odd integers and `0`.
  * Fixed premature overflow in {func}`jax.scipy.special.i0`
    ({func}`jax.numpy.i0`) and {func}`jax.scipy.special.i1` for large finite
    inputs ({jax-issue}`#39770`, {jax-issue}`#39772`).
  * Fixed {func}`jax.scipy.special.expi` returning `NaN` instead of `inf` at
    `+inf` ({jax-issue}`#38519`).
  * Fixed {func}`jax.scipy.special.loggamma` returning `NaN` instead of `inf` at
    `0.0` and `-0.0` ({jax-issue}`#38240`).
  * Fixed {func}`jax.scipy.special.zeta` and
    {func}`jax.scipy.special.polygamma` for large or infinite `q`
    ({jax-issue}`#41366`).
  * Fixed `NaN` gradients in {mod}`jax.scipy.stats.pareto` methods outside the
    distribution's domain ({jax-issue}`#41445`).
  * Fixed `float32` precision loss in {func}`jax.scipy.stats.nbinom.logpmf`
    ({jax-issue}`#42145`).
  * Fixed `logpmf` and `pmf` for discrete distributions in `jax.scipy.stats`
    (`betabinom`, `bernoulli`, `binom`, `geom`, and `nbinom`) to return `-inf`
    (`0` for `pmf`) for non-integer `k - loc`, matching SciPy; also fixed `loc`
    bound checks in `betabinom` ({jax-issue}`#41745`, {jax-issue}`#41960`).
  * Fixed {func}`jax.random.poisson` returning undefined values or raising
    under `jax.debug_nans(True)` when `lam` is infinite or non-finite
    ({jax-issue}`#38335`).
  * Fixed {func}`jax.random.multivariate_normal` with `method="eigh"` returning
    `NaN` on singular or near-singular covariance matrices ({jax-issue}`#14345`).
  * Fixed {func}`jax.random.choice` dropping other array dimensions when
    drawing zero samples ({jax-issue}`#42429`).
  * Fixed {func}`jax.debug.breakpoint` with `backend="web"` crashing under
    `web-pdb` 2.x.
  * Preserved operation name (`op_name`) metadata in compiled HLO when
    `jax_include_full_tracebacks_in_locations=False` ({jax-issue}`#41587`).
  * Fixed crashes in `jax_explain_cache_misses=True` when `debug_info` is
    passed as a keyword argument ({jax-issue}`#41455`) or argument names are
    unknown.

## JAX 0.12.0.1 (October 23, 2026)

* Bug fixes
  * Built C++-generated intrinsic LLVM IR on Windows with `clang-cl` instead of
    emitting empty bitcode, enabling vectorized CPU intrinsics on Windows
    (https://github.com/openxla/xla/commit/3af77b5776fbc41a65d54876cc837bdc57540005).

## JAX 0.12.0 (October 19, 2026)

* New features
  * Added {func}`jax.scipy.special.erfcinv` for the inverse complementary
    error function.
  * Added {func}`jax.lax.polynomial` for polynomial evaluation. The polynomial
    primitive is faster and uses less memory when computing gradients.
  * Added {func}`jax.custom_vjp.defremat`, which customizes how a
    {func}`jax.custom_vjp` function is rematerialized when it's differentiated
    under {func}`jax.remat`. It requires the `jax_custom_vjp3` and `jax_remat3`
    implementations.
  * Added a `remat` option to {func}`jax.custom_gradient`, for writing
    {func}`jax.custom_vjp.defremat` rules with closures.
  * `arr.at[...].get()` now accepts a `strategy` argument that allows choosing
    whether the operation lowers to `gather`, `dynamic_slice`, or `slice`.
  * Added a `generic_batching` option to {func}`jax.custom_vjp.defvjp`, for
    batching under {func}`jax.vmap` when a primal output is shared across the
    batch. See {ref}`jax-301-vmap-shared-outputs`.
  * {func}`jax.nn.get_scaled_dot_general_config` accepts `'mxfp4'`: E2M1
    elements with one E8M0 scale per block of 32, for
    {func}`jax.nn.scaled_dot_general`. The quantization is executed natively
    on AMD gfx950 GPUs and by a dequantize-and-dot fallback elsewhere.
  * JAX now registers a `proxy` backend, which connects to an IFRT Proxy server
    such as [Pathways on Cloud](https://docs.cloud.google.com/ai-hypercomputer/docs/workloads/pathways-on-cloud/pathways-intro).
    To use it, set `JAX_PLATFORMS=proxy` and set `JAX_BACKEND_TARGET` to the
    server address, e.g. `grpc://localhost:29000`.
  * Added {func}`jax.sharding.no_collectives`, a context manager that raises an
    error at trace time in explicit sharding mode if an operation or
    {func}`jax.sharding.reshard` introduces a collective across any specified
    mesh axis.
  * Added {func}`jax.custom_vjp.defremat_with_logs`, allowing
    {func}`jax.custom_vjp.defremat` rules (and {func}`jax.custom_gradient` with
    `remat=True` and `with_logs=True`) to log values from the backward pass
    ({jax-issue}`#40956`).
  * {func}`jax.scipy.linalg.eigh` now supports generalized Hermitian
    eigenproblems (`b != None`) for problem types `type=1`, `2`, and `3`
    ({jax-issue}`#41162`, {jax-issue}`#41197`).
  * Added {class}`jax.profiler.ProfileSession` and
    {func}`jax.profiler.export_profile_data` for session- and
    context-manager-based profiling.
  * Added {meth}`jax.experimental.layout.Layout.for_array` to query the default
    device layout for an array.
  * Added a `strict_in_out` argument to {func}`jax.experimental.program_order`
    to place optimization barriers on the first input and/or last output of the
    scope.
  * Added {mod}`jax.experimental.thunky` for authoring, inspecting, splicing,
    and executing XLA:GPU `ThunkExecutor` programs directly from Python.
  * Added JVP rule for {func}`jax.lax.nextafter`, enabling forward- and
    reverse-mode autodiff through `nextafter` ({jax-issue}`#38679`).
  * Widened {func}`jax.random.ball`'s `p` parameter type from `float` to
    `RealArray`, allowing array-valued norm orders ({jax-issue}`#41546`).
  * Added support for DLPack 1.0 (`DLManagedTensorVersioned`) and read-only
    DLPack tensors ({jax-issue}`#40789`).
  * [oneAPI GPU] Added SYCL/oneMKL kernels for
    {func}`jax.lax.linalg.lu_pivots_to_permutation`,
    {func}`jax.lax.linalg.cholesky_update`,
    {func}`jax.lax.linalg.tridiagonal_solve` (with `perturb_singular=True`),
    {func}`jax.lax.linalg.tridiagonal` (`sytrd`/`hetrd`), symmetric rank-$k$
    updates (`syrk`), and `scaled_matmul`, and set `jax_oneapi_visible_devices`
    in {func}`jax.distributed.initialize`.
  * [ROCm] Added `gfx1250` to the default target architectures in ROCm builds
    ({jax-issue}`#40877`).

* Breaking changes
  * Removed `jax.custom_remat`. Use {func}`jax.custom_vjp.defremat` instead:
    `custom_remat(f, f_fwd, f_rem, f_bwd)` becomes `f = jax.custom_vjp(f)`
    followed by `f.defremat(f_fwd, f_rem, f_bwd)`.
  * On x86-64, JAX and `jaxlib` now require an Intel Haswell or newer CPU
    (roughly 2013 onwards, requiring AVX2 and FMA support). Older CPUs that
    only support AVX are no longer supported, though you can still build from
    source for older CPUs.
  * {func}`jax.numpy.atleast_1d`, {func}`jax.numpy.atleast_2d`, and
    {func}`jax.numpy.atleast_3d` now return tuples of arrays rather than
    lists, matching the behavior in NumPy 2.0+.
  * The `shape` argument of {func}`jax.random.multinomial` is now the batch
    shape, as documented and as in NumPy: the result has shape
    `(*shape, p.shape[-1])`. Previously `shape` had to include the outcome
    axis. Code that passed the full output shape should drop its last entry.
  * Under {func}`jax.vmap`, a {func}`jax.custom_vjp` function with a primal
    output that doesn't depend on any batched input could get gradients that
    counted that output's cotangent once per example. That case now raises an
    error explaining how to resolve it, for example with the new
    `generic_batching` option. See {ref}`jax-301-vmap-shared-outputs`.
  * Dropped support for NumPy 2.1; JAX now requires NumPy 2.2 or newer.
  * {func}`jax.numpy.cross` no longer accepts 2D vector inputs, completing a
    deprecation started in JAX 0.11.0 ({jax-issue}`#40876`).
  * The `copy`, `order`, and `ndmin` arguments to {func}`jax.numpy.array` are
    now keyword-only, completing a deprecation started in an earlier release
    ({jax-issue}`#40878`).
  * {class}`jax.profiler.ProfileOptions` now raises `AttributeError` when
    unknown attributes are assigned to it.
  * {func}`jax.checkpoint`, {func}`jax.custom_vjp`, and {func}`jax.shard_map`
    now raise an error if the same `Ref` is passed as more than one argument or
    is both closed over and passed as an argument.

* Deprecations
  * {func}`jax.lax.psend` and {func}`jax.lax.precv` are deprecated.

* Changes
  * Improved the numerical accuracy of {func}`jax.scipy.special.ndtri` and its
    derivatives by replacing the piecewise rational approximations with
    minimax polynomial approximations and a custom JVP rule.
  * JAX now uses Bazel 9.2.0 to build from source.
  * Improved the numerical accuracy of complex {func}`jax.numpy.abs` and
    {func}`jax.lax.abs` by lowering through power-of-two scaled `hypot`.
  * Improved the numerical accuracy of {func}`jax.numpy.hypot` and its
    derivatives by replacing the division-based formula with power-of-two
    scaling and a custom JVP rule, avoiding rounding errors for large inputs.
    The derivative at `(0, 0)` now returns `NaN` (previously `±0.5`).
  * Improved the numerical accuracy of {func}`jax.numpy.sinc` across all
    floating-point types (to $\le 0.5$ ULP for `bfloat16` and `float16`,
    $\le 2.5\text{–}4.0$ ULPs for `float32`, and $\ge 2.0$ ULPs for `float64`).
  * {func}`jax.numpy.ldexp` and {func}`jax.numpy.frexp` are now bit-exact for
    normal floating-point numbers, replacing floating-point arithmetic with
    bitwise operations. Subnormal inputs and underflowing outputs are flushed to
    signed zero.
  * Several {mod}`jax.numpy` functions are now implemented in terms of HiJax
    primitives (see {ref}`jax-301-hijax-types`). This includes
    {func}`~jax.numpy.searchsorted`, {func}`~jax.numpy.nonzero`,
    {func}`~jax.numpy.ldexp`, {func}`jax.numpy.frexp`. Typical users should not
    see any change in behavior, but you may notice more efficient batching
    and autodiff, and more concise representations in jaxprs.
  * The "web" debugger now defaults to hostname "localhost", which is a safer
    default that avoids inadvertently opening a port to the world.
  * {func}`jax.numpy.lexsort` with many keys now uses a batched approach by
    default, controlled by the new `batch_size` parameter (which defaults to
    16). This avoids long compile times for sorts with many keys. Fixes the
    poor performance of {func}`jax.numpy.unique` for high-dimensional arrays
    ({jax-issue}`#17370`).
  * Reimplemented {func}`jax.scipy.special.erfcx` and added
    `accuracy=jax.lax.AccuracyMode.HIGHEST` support for {func}`jax.lax.erfc`,
    improving worst-case `float32` accuracy to $\le 3.5\text{–}5.5$ ULPs across
    CPU, GPU, and TPU (and $\le 2.5\text{–}3.0$ ULPs in `float64`) with accurate
    first- and higher-order derivatives.
  * Improved `float32` accuracy of {func}`jax.lax.lgamma`
    ({func}`jax.scipy.special.gammaln`) to $\le 4$ ULPs across CPU, GPU, and TPU
    ({jax-issue}`#21284`).
  * Improved `float32` and `float64` accuracy of {func}`jax.lax.expm1` on CPU to
    $< 1$ ULP, and tightened `expm1` and `log1p` `float32` accuracy on TPU v5p,
    v6e, and 7x (with `libtpu >= 0.0.50`).
  * Improved precision of {func}`jax.lax.asin` fallback expansions near zero
    under flush-to-zero mode.
  * {func}`jax.scipy.special.betainc` now stops its continued fraction iteration
    per element as each element converges rather than running until all batch
    elements converge ({jax-issue}`#28547`).
  * {func}`jax.pure_callback` and {func}`jax.experimental.io_callback` now clear
    the caller's concrete and abstract mesh when invoking host callbacks,
    matching {func}`jax.debug.callback`.
  * {func}`jax.numpy.quantile` and {func}`jax.numpy.percentile` now use an
    unstable sort when `weights=None`, avoiding a companion index sort.
  * {func}`jax.numpy.minmax` now lowers via a single-pass {func}`jax.lax.reduce`.
  * Implemented `__reversed__` on {class}`jax.Array` using chunked slicing,
    matching `__iter__` for faster reverse iteration in eager mode.
  * Updated minimum pinned `libtpu` version to `0.0.50`.
  * When cache key equality comparison fails in `weakref_lru_cache`, JAX now
    raises a descriptive `ValueError` reporting the non-comparable key types
    ({jax-issue}`#21825`).

* Type annotation improvements
  * {obj}`jax.numpy.int32`, {obj}`jax.numpy.float32`, and other scalar constructors
    now have proper type annotations; prior to v0.12.0 they were typed `Any`.
    This may lead to new typecheck errors in cases where they were being misused;
    for example, if they were assumed to be instances of `jnp.dtype` (which they
    are not) or used as annotations for arrays of a given type (which is invalid).
  * {func}`jax.Array.__iter__` and {func}`jax.Array.__reversed__` are now annotated
    as returning `Iterator[Self]` rather than `Any`.
  * {obj}`jax.random.Key` was introduced as an `Array` type alias. Starting in JAX
    v0.13.0, this will be the return type for {func}`jax.random.key`,
    {func}`jax.random.split`, and {func}`jax.random.fold_in`.
  * Unary {class}`jax.Array` methods, {meth}`jax.Array.astype`, and
    `arr.at[...].set()` now use `Self` return type annotations
    ({jax-issue}`#41055`, {jax-issue}`#41324`).

* Bug fixes
  * Fixed the gradient of {func}`jax.numpy.ldexp` at `x = 0.0`, which previously
    returned `1.0` instead of `2**n`.
  * {func}`jax.nn.scaled_dot_general` keeps its FP8/FP4 quantization when XLA
    expands the scaled matmul into a dequantize-and-dot (previously the
    rounding could be folded away under `xla_allow_excess_precision`) and
    computes MX block scales in float32 regardless of the input dtype.
  * Fixed the derivative of {func}`jax.lax.sign` and {func}`jax.numpy.sign` for
    complex inputs, which was previously always zero ({jax-issue}`#41000`).
  * {func}`jax.scipy.linalg.lu` now accepts batched inputs of shape
    `(..., M, N)`, as documented; previously it raised a `ValueError` for any
    input with more than two dimensions.
  * Fixed reverse-mode autodiff for {func}`jax.experimental.sparse.coo_matvec`,
    {func}`jax.experimental.sparse.coo_matmat`,
    {func}`jax.experimental.sparse.csr_matvec`, and
    {func}`jax.experimental.sparse.csr_matmat` when `transpose=True`
    ({jax-issue}`#40625`).
  * Fixed {func}`jax.numpy.linalg.svd` with `hermitian=True` breaking unitarity
    when a singular value is zero ({jax-issue}`#41547`).
  * Fixed gradient cancellation in {func}`jax.lax.expm1`, {func}`jax.nn.elu`,
    and {func}`jax.nn.selu` for large negative inputs ({jax-issue}`#39794`,
    {jax-issue}`#39795`, {jax-issue}`#39796`).
  * Fixed numerical overflow in {func}`jax.lax.asinh` gradients for large
    inputs.
  * Fixed precision, overflow, and `NaN`/`inf` handling in
    {func}`jax.scipy.special.rel_entr` and {func}`jax.scipy.special.kl_div`
    ({jax-issue}`#38239`, {jax-issue}`#38262`, {jax-issue}`#41200`).
  * Fixed domain, boundary, and overflow issues in
    {func}`jax.scipy.special.expn` and {func}`jax.scipy.special.expi` at `x = 0`
    ({jax-issue}`#41221`).
  * Fixed {func}`jax.scipy.special.betaln` Hessian when `a == b`.
  * Fixed {func}`jax.scipy.special.zeta`'s JVP rule returning finite primal
    values outside its domain (`x < 1`) where `zeta` returns `NaN`
    ({jax-issue}`#40968`).
  * Fixed {func}`jax.scipy.stats.norm.isf` losing precision and returning `inf`
    for small tail probabilities ({jax-issue}`#41262`).
  * Fixed {func}`jax.scipy.stats.expon.logcdf` returning `-inf` for small
    positive inputs ({jax-issue}`#40965`).
  * Fixed `NaN` gradients in {func}`jax.scipy.stats.laplace.cdf` in the tails
    ({jax-issue}`#40966`) and in {func}`jax.scipy.stats.poisson.entropy`
    ({jax-issue}`#40969`).
  * Fixed domain handling and tail accuracy in {func}`jax.scipy.stats.cauchy.ppf`
    and {func}`jax.scipy.stats.cauchy.isf` ({jax-issue}`#38318`).
  * Fixed {func}`jax.scipy.stats.vonmises.logpdf` at `kappa = 0`
    ({jax-issue}`#38621`) and {func}`jax.scipy.stats.chi2.logpdf` at `x = 0` and
    `x = inf` for `df = 2` ({jax-issue}`#38316`).
  * Fixed {func}`jax.scipy.stats.multinomial.logpmf` and `pmf` for batched `x`
    and `n` ({jax-issue}`#38605`), {func}`jax.scipy.stats.poisson.logpmf` for
    fractional `loc` ({jax-issue}`#41220`), {func}`jax.scipy.stats.pareto`
    support checks when `scale` is below the floating-point resolution of `loc`
    ({jax-issue}`#40964`), and `NaN` propagation in
    {mod}`jax.scipy.stats.uniform` and {mod}`jax.scipy.stats.truncnorm`
    ({jax-issue}`#38317`, {jax-issue}`#38606`).
  * Fixed parameter broadcasting in {func}`jax.random.f`.
  * Fixed {meth}`jax.Array.sum` to forward the `initial` parameter to
    {func}`jax.numpy.sum` ({jax-issue}`#41137`).
  * Fixed {meth}`jax.numpy.ufunc.reduceat` ignoring the specified `dtype` when
    casting inputs before accumulation ({jax-issue}`#41247`).
  * Fixed {func}`jax.numpy.partition`, {func}`jax.numpy.argpartition`, and
    {func}`jax.lax.top_k` returning incorrect results for signed integer
    minimum values (e.g. `INT_MIN`).
  * Fixed transpose rule for {func}`jax.lax.select_n` with out-of-range integer
    indices or a single case ({jax-issue}`#10993`).
  * Propagated `mode`, `indices_are_sorted`, and `unique_indices` through
    {func}`jax.lax.scatter_max` and {func}`jax.lax.scatter_min` JVP rules
    ({jax-issue}`#40626`).
  * Fixed input shape validation in {func}`jax.numpy.linalg.eigh`,
    {func}`jax.scipy.linalg.eigh`, and {func}`jax.numpy.linalg.cholesky`, and
    raised `NotImplementedError` for unimplemented JVP of
    {func}`jax.lax.linalg.svd` with partial `subset_by_index` and
    `compute_uv=True` ({jax-issue}`#41210`).
  * Fixed handling of negative `static_argnums` and `donate_argnums` with named
    parameters in {func}`jax.jit` ({jax-issue}`#40988`), and fixed keyword
    argument forwarding in {func}`jax.fwd_and_bwd` ({jax-issue}`#41156`).
  * Fixed indexing and iteration over fully replicated multi-device arrays and
    out-of-bounds slice validation when `start = 0`.
  * Fixed {func}`jax.vmap` of {func}`jax.lax.scan` closing over a `Ref` batched
    on a non-leading axis.
  * Fixed {mod}`jax.experimental.checkify` error code dtype mismatches under
    nested `jax.enable_x64()` scopes ({jax-issue}`#40482`).
  * Fixed a regression where cached host-transfer CPU buffers prevented buffer
    donation, and prevented a failing ordered `io_callback` from permanently
    poisoning effect tokens.


## JAX 0.11.2 (September 17, 2026)

* New features
  * Added {func}`jax.numpy.minmax` (and `jnp.minmax`), which returns both the
    minimum and maximum of an array, matching NumPy 2.3+ ({jax-issue}`#40089`).
  * Added {func}`jax.lax.log2` and primitive {data}`jax.lax.log2_p`, making
    `log2` a first-class primitive in JAX ({func}`jax.numpy.log2` now lowers via
    `jax.lax.log2`).
  * Added {func}`jax.lax.one_minus_square` primitive to accurately compute
    `1 - x^2` near $\pm 1$ and provide accurate derivatives near $0$.
  * Added {func}`jax.export.symbolic_dim_bounds` for querying conservative
    bounds on symbolic dimension expressions ({jax-issue}`#40006`).
  * Added {class}`frozendict` support to JAX pytrees for Python 3.15 (PEP 814).
  * {func}`jax.distributed.initialize` can now secure the coordination service
    with mutual TLS via the new `mtls_cert_file`, `mtls_key_file`,
    `mtls_ca_file`, `mtls_peer_uri_prefix` and `verify_secure_credentials`
    arguments (or the `JAX_MTLS_CERT_FILE`, `JAX_MTLS_KEY_FILE`,
    `JAX_MTLS_CA_FILE`, `JAX_MTLS_PEER_URI_PREFIX` and
    `JAX_DISTRIBUTED_VERIFY_SECURE_CREDENTIALS` environment variables).
  * Added cluster detection support for Open MPI 5 in
    {func}`jax.distributed.initialize` ({jax-issue}`#40512`).
  * Added support for reading `TPU_PROCESS_ADDRESSES_PATH` in GKE TPU clusters.
  * Widened {func}`jax.random.generalized_normal`'s `p` parameter type from
    `float` to `RealArray`, allowing array-valued shape parameters ({jax-issue}`#40126`).
  * Added `exclude_argnames` argument to {func}`jax.experimental.program_order`.
  * [oneAPI GPU] Added oneMKL LAPACK solver kernels for QR decomposition
    (`geqrf`, `orgqr`/`ungqr`, `ormqr`/`unmqr`), LU decomposition (`getrf`),
    symmetric/Hermitian eigenvalue decomposition (`syevd`/`heevd`), SVD
    (`gesvd`), and hybrid solver kernels (`geqp3`, `eig`)
    ({jax-issue}`#40000`, {jax-issue}`#40186`, {jax-issue}`#40543`).
  * `jaxlib` wheels now ship C++ FFI extension headers (`collectives.h`,
    `record.h`) to support out-of-tree plugins ({jax-issue}`#40333`).

* Breaking changes
  * Removed deprecated `jax.experimental.shard_alike`. Use explicit sharding
    mode instead (see {ref}`jax-201-sharding`).

* Changes
  * Optimized large JAX {class}`jax.sharding.Mesh` construction by avoiding
    redundant device array allocations and copies.
  * Thread-safety improvements across JAX and `jaxlib` for free-threaded Python
    (Python 3.13t, 3.14t, 3.15t).
  * `inline=True` in {func}`jax.jit` now corresponds to
    {attr}`jax.Inline.JAX_LATE` instead of {attr}`jax.Inline.JAX_EARLY`.
  * The minimum CuDNN version for CUDA 12 is v9.10.2.
  * JAX now uses Bazel 8.7.0 to build from source.
  * JAX now uses Bzlmod for its Bazel builds instead of WORKSPACE.
  * On GPU, multi-dimensional inverse real FFTs ({func}`jax.numpy.fft.irfftn`,
    {func}`jax.numpy.fft.irfft2` and {func}`jax.lax.fft` with `FftType.IRFFT`)
    are again lowered to a single C2R transform, as before JAX 0.10.0, instead
    of an IFFT over the outer axes and a 1-D IRFFT with two transposes. The
    input is first made Hermitian-symmetric along the outer axes, which does
    not change the result under NumPy's convention (only the last axis is
    assumed symmetric), so results are unchanged while the transform is
    ~1.4x faster at typical sizes.
  * Re-enabled scan-based lowering of cumulative sums ({func}`jax.numpy.cumsum`)
    on GPU, improving performance.
  * {func}`jax.numpy.tri` now returns an array with the default float dtype
    when the `dtype` argument is not specified. Previously it always returned
    `float32` ({jax-issue}`#40242`).
  * {func}`jax.numpy.unique` with `axis` specified now matches NumPy's output
    shape for arrays that are empty along the given axis, instead of
    fabricating a phantom slice for fully-empty inputs.
  * Improved numerical accuracy of {func}`jax.numpy.log2` by pre-computing the
    `1 / log(2)` constant factor ({jax-issue}`#40430`).
  * Added `out_sharding` parameter to {func}`jax.numpy.histogram`.
  * Updated {func}`jax.remat`'s `prevent_cse` argument signature to accept
    `bool | Sequence[bool]`, matching {func}`jax.checkpoint`.
  * Made {mod}`jax.experimental.checkify` error code assignment deterministic.

* Bug fixes
  * Fixed numerical overflow in {func}`jax.numpy.arccosh` and {func}`jax.lax.acosh`
    gradients for large inputs ({jax-issue}`#40643`, {jax-issue}`#40634`).
  * Fixed first-, second-, and higher-order autodiff gradients of
    {func}`jax.lax.bessel_i0e` and {func}`jax.lax.bessel_i1e` at `0.0`
    ({jax-issue}`#40640`, {jax-issue}`#40635`).
  * Fixed {func}`jax.numpy.linalg.eigh` gradients producing NaN or incorrect
    values for large eigenvalues ({jax-issue}`#40149`, {jax-issue}`#40141`).
  * {func}`jax.numpy.sinc` now uses a Taylor series near zero, giving
    accurate derivatives of all orders. Previously, autodiff of the
    `sin(πx)/(πx)` quotient suffered catastrophic cancellation near zero
    ({jax-issue}`#34139`, {jax-issue}`#10750`).
  * Fixed {func}`jax.numpy.partition`, {func}`jax.numpy.argpartition` and
    {func}`jax.numpy.top_k` with `mode='smallest'` on signed integer arrays
    containing the smallest representable value, which was treated as the
    largest element and dropped from the result.
  * {func}`jax.numpy.partition` and {func}`jax.numpy.argpartition` now accept
    boolean arrays, as {func}`jax.numpy.top_k` already did.
  * Fixed a bug where {func}`jax.numpy.linalg.cond` returned NaN instead of
    infinity for singular matrices when `p` is `None` or `2`, matching NumPy
    and the other norms.
  * Fixed {func}`jax.numpy.histogram` crashing on empty arrays
    ({jax-issue}`#40025`, {jax-issue}`#40020`).
  * Fixed {func}`jax.numpy.intersect1d` and {func}`jax.numpy.setxor1d` with
    ``size=0``, which previously raised a ValueError; they now return empty
    arrays of the natural result dtype.
  * Fixed {func}`jax.numpy.setdiff1d` raising an `IndexError` when called with
    ``size=0`` on non-empty inputs; it now returns an empty array.
  * Fixed incorrect gradients for {func}`jax.scipy.linalg.cholesky` and
    {func}`jax.numpy.linalg.cholesky` with `symmetrize_input=False` where
    non-zero gradients leaked into the unused triangle of the input matrix
    ({jax-issue}`#40421`).
  * Fixed {func}`jax.numpy.median` on an input that is empty along the
    reduction axis, which previously raised an internal error from ``gather``;
    it now raises a ``ValueError``.
  * Fixed a potential division-by-zero error in
    {func}`jax.nn.initializers.variance_scaling` for zero-size inputs
    ({jax-issue}`#35096`).
  * Fixed {func}`jax.custom_root` tangents when auxiliary values are
    integer-typed ({jax-issue}`#39913`, {jax-issue}`#24295`).
  * Fixed color cycling in {func}`jax.debug.visualize_array_sharding`
    ({jax-issue}`#39922`, {jax-issue}`#25695`).
  * Adjusted JVP rule for {func}`jax.lax.min` and {func}`jax.lax.max` to not
    depend on bitwise equivalence between forward and backward pass results
    ({jax-issue}`#40578`).
  * Fixed symbolic product bounds calculation in {mod}`jax.export` when
    even-powered factor bounds cross zero or zero factors are paired with
    infinite bounds ({jax-issue}`#40054`).
  * Fixed state discharge accumulation (`ref_addupdate`) on indexed
    `ReshapeTransform` views.
  * [ROCm] Worked around a rocFFT twiddle cache bug in multi-dimensional real
    FFTs ({jax-issue}`#40389`).
  * Fixed {func}`jax.vmap` of a {func}`jax.lax.scan` whose body closes over
    or scans over a Ref batched along a non-leading axis, which previously
    failed with ``AttributeError: 'Ref' object has no attribute 'transpose'``
    ({jax-issue}`#39288`).

## JAX 0.11.1 (August 17, 2026)

* New features
  * Added an error check for trying to deserialize JAX exports that are older
    than the backwards compatibility window. Without this check the
    deserialization of expired artifacts may succeed and then result in
    obscure downstream errors.
    Added a configuration flag `--jax_export_deserialize_expired_versions` to
    temporarily bypass the error check.
    See https://docs.jax.dev/en/latest/export/export.html#compatibility-guarantees.
  * Added {func}`jax.numpy.top_k`, which implements {func}`numpy.top_k`, added in
    in NumPy v2.6.0 ({jax-issue}`#39729`).

* Breaking changes
  * The `exec_time_optimization_effort` and `memory_fitting_effort` flags have been
    removed in favor of the `EffortLevel` enum.
  * JAX does not support anymore deserialization of Exported modules from
    before January 15th, 2026 because they are beyond the backwards compatibility
    window. On that date we added support to serialize shardings as NamedSharding,
    and now that is the only sharding serialization that is supported.
  * jnp.take_along_axis now always defaults wrap_negative_indices to True.
    It used to default to False for mode=promise_in_bounds and True otherwise.
    (This also means None is no longer a valid value for wrap_negative_indices.)

* Deprecations
  * The fields `in_shardings_hlo` and `out_shardings_hlo` of
    `jax.export.Exported` have been deprecated for a while. Now accessing them
    raises a warning. Use `in_shardings_jax` and `out_shardings_jax` instead.

* Changes
  * The cuDNN fused attention backward pass (used by
    {func}`jax.nn.dot_product_attention` with `implementation='cudnn'`) no
    longer computes a bias gradient when the only attention bias comes from
    a boolean `mask`, whose gradient no caller can request. Bias gradients
    for an explicit `bias` or a non-boolean `mask` are unchanged
    ({jax-issue}`#34685`).
  * {func}`jax.numpy.meshgrid`, {obj}`jax.numpy.ogrid`, and
    {func}`jax.numpy.broadcast_arrays` now return tuples rather than lists
    in order to align with NumPy>2.0 and the Array API specification.
    ({jax-issue}`#39783`, {jax-issue}`#39789`, {jax-issue}`#39802`)
  * When {func}`jax.grad` or {func}`jax.value_and_grad` rejects a function with
    a non-scalar output, the error message now suggests reducing the output
    to a scalar (e.g. with `output.sum()`), using {func}`jax.jacobian`, or
    reshaping size-1 outputs ({jax-issue}`#2303`).
  * When indexing with non-static or traced slice indices, the error message
    now suggests using {func}`jax.lax.dynamic_slice`,
    {func}`jax.lax.dynamic_update_slice`, or `jax.ds`, and shows tracer
    provenance ({jax-issue}`#7222`).
  * PyTree metadata equality comparison failures now report the specific
    registered pytree type that caused the error ({jax-issue}`#13027`).

* Bug fixes
  * {func}`jax.numpy.linalg.det` and {func}`jax.numpy.linalg.slogdet` now use a
    closed-form LU decomposition with row pivoting for 2x2 and 3x3 matrices
    instead of closed-form polynomial expansions to avoid numerical instability
    and catastrophic cancellation ({jax-issue}`#39905`).
  * Fixed a crash when `jax_explain_cache_misses` is enabled and a
    `jax.custom_batching.custom_vmap`-decorated function (or
    `custom_partitioning`, `custom_gradient`, `closure_convert`,
    `linear_call`, or `run_state`) is retraced with different-shaped
    arguments ({jax-issue}`#40110`).
  * `jax.test_util.check_grads` (and `check_jvp`/`check_vjp`) now pick a
    dtype-appropriate default finite-difference step. Previously the 1e-4
    default step was below machine epsilon for dtypes lower-precision than
    float32 (such as `float16` and `bfloat16`), so at typical magnitudes the
    perturbed inputs rounded back to the original values, the numerical
    derivative was identically zero, and the check failed for perfectly
    correct gradients. The default step for float32 and wider dtypes is
    unchanged, as is any explicitly passed `eps`. Gradient mismatch messages
    now also state which side is computed by JAX and which is the numerical
    estimate ({jax-issue}`#7742`).
  * The batching rules of the cuDNN fused attention primitives (used by
    {func}`jax.nn.dot_product_attention` with `implementation='cudnn'`) now
    support operands that do not carry the vmap axis, including a shared
    bias or `mask`. Previously `jax.jacobian`, `jax.vmap` with partial
    `in_axes`, and `jax.vmap` of a VJP or of `jax.grad` failed with a
    reshape `TypeError` ({jax-issue}`#38495`).
  * `jax.vmap` of fp8 cuDNN fused attention now works: its batching rules
    additionally mislabeled or dropped the amax outputs and restored output
    shapes incorrectly, so previously no vmap of the fp8 path succeeded at
    all. The amax outputs are whole-batch statistics and do not carry the
    vmap axis; vmap over the scale/descale operands raises a clear
    `NotImplementedError`.
  * Setting `jax_compiler_enable_remat_pass` to `False` now adds
    `rematerialization` to the set of disabled XLA passes instead of
    overwriting it, so HLO passes disabled via
    `XLA_FLAGS=--xla_disable_hlo_passes=...` stay disabled
    ({jax-issue}`#37391`).
  * {func}`jax.numpy.split`, {func}`jax.numpy.array_split`, and the
    `hsplit`/`vsplit`/`dsplit` variants once again accept negative entries in
    `indices_or_sections`, resolving them against the axis size as NumPy does
    ({jax-issue}`#6599`). Out-of-bound indices are now clipped to the axis
    bounds and produce empty sections, also matching NumPy, instead of raising
    `ValueError: Sizes passed to split must be nonnegative`.
  * Fixed abstract evaluation in {func}`jax.lax.scan` to only check `.mat`
    equivalency when the abstract value is a `ShapedArray`
    ({jax-issue}`#39700`).
  * Fixed propagation of singleton sharded dimensions in {func}`jax.lax.reshape`
    when reshaping arrays with sharding constraints ({jax-issue}`#39309`).
  * Fixed {func}`jax.tree_util.flatten_one_level_with_keys` for `namedtuple`
    instances ({jax-issue}`#39297`).
  * Fixed `_get_prime_factors` in `jax.experimental.mesh_utils`
    ({jax-issue}`#38286`).
  * `PyTreeDef.deserialize_using_proto` now raises `ValueError` for a
    malformed `PyTreeDefProto` instead of crashing the interpreter. A node
    whose arity exceeds the subtrees preceding it is rejected, as is a dict
    node whose arity disagrees with its key list, which previously segfaulted
    later, when the structure was used to unflatten.
    `PyTreeDef.compose` likewise raises `ValueError` rather than crashing when
    an operand carries such an inconsistent arity, which is reachable from
    `pickle.loads` ({jax-issue}`#37410`).

## JAX 0.11.0 (July 16, 2026)

* New features
  * Added a doc on defining custom derivative rules with the experimental
    hijax API ({ref}`hijax-custom-derivatives`), along with
    `jax.experimental.hijax` helpers for deriving `HiPrim` autodiff
    rules from a `jvp` or `lin` rule: `linearize_from_jvp` with
    `apply_derived_linearization`, `vjp_fwd_from_jvp` with `transpose_jvp`,
    `vjp_fwd_from_lin` with `transpose_linearized`, and `jvp_from_lin`.
  * Added {func}`jax.custom_remat` to the top-level `jax` namespace, for
    per-function control of rematerialization under the new `jax_remat3`
    implementation.
  * `jax.checkpoint_policies` is now a submodule rather than a namespace
    object (so `from jax.checkpoint_policies import ...` now works; attribute
    access is unchanged).
  * Added {class}`jax.Inline` enum for specify inlining policies to
    {func}`jax.jit`.

* Breaking changes
  * The deprecated module jax.cloud_tpu_init was removed. This did nothing and
    references to it can be safely removed.
  * Support for Python 3.11, NumPy 2.0, and SciPy 1.14 has been dropped, per the
    [deprecation policy](https://docs.jax.dev/en/latest/deprecation.html).
  * Support for Python 3.13 free-threaded (`3.13t`) has been dropped. Python
    3.13 free-threaded was an experimental build needed to bootstrap free
    threading support. Now that Python 3.14t is stable, it is time to drop the
    experimental build. Other parts of the Python ecosystem (e.g.
    `cibuildwheel`, `scipy`) are making similar moves.
  * {func}`jax.numpy.empty` and {func}`jax.numpy.empty_like` now produce
    uninitialized arrays, similar to their NumPy counterparts. Prior to v0.11.0,
    they produced arrays initialized to zeros. To recover the previous behavior,
    use {func}`jax.numpy.zeros` or {func}`jax.numpy.zeros_like` instead.

* Deprecations
  * Passing 2-dimensional arrays (or mixed 2D and 3D arrays) to {func}`jax.numpy.cross` is deprecated and will be removed in JAX 0.12.0, aligning with NumPy 2.5 behavior.
  * Several previously-deprecated APIs from {mod}`jax.core` have been removed, including
    `CallPrimitive`, `DebugInfo`, `DropVar`, `Effect`, `Effects`, `InconclusiveDimensionOperation`,
    `JaxprTypeError`, `abstract_token`, `check_jaxpr`, `concrete_or_error`, `find_top_trace`, `gensym`,
    `get_opaque_trace_state`, `is_concrete`, `is_constant_dim`, `is_constant_shape`, `jaxprs_in_params`,
    `new_jaxpr_eqn`, `no_effects`, `nonempty_axis_env_DO_NOT_USE`, `primal_dtype_to_tangent_dtype`,
    `unsafe_am_i_under_a_jit_DO_NOT_USE`, `unsafe_am_i_under_a_vmap_DO_NOT_USE`,
    `unsafe_get_axis_names_DO_NOT_USE`, `valid_jaxtype`, `JaxprPpContext`, `JaxprPpSettings`, `OutputType`,
    `aval_mapping_handlers`, `call`, `concretization_function_error`, `custom_typechecks`,
    `literalable_types`, `no_axis_name`, and `trace_ctx`.
  * Several previously-deprecated APIs from {mod}`jax.interpreters.pxla` have been removed, including
    `Index`, `MeshAxisName`, `MeshExecutable`, `global_aval_to_result_handler`, `global_result_handlers`,
    `are_hlo_shardings_equal`, `is_hlo_sharding_replicated`, `ArrayMapping`, `_UNSPECIFIED`,
    `array_mapping_to_axis_resources`, and `op_sharding_to_indices`.

## JAX 0.10.2 (June 17, 2026)

* New features
  * Added {func}`jax.scipy.linalg.invhilbert` for the closed-form inverse
    of the Hilbert matrix ({jax-issue}`#10144`).
  * Added {func}`jax.scipy.linalg.invpascal` for the inverse of the Pascal
    matrix ({jax-issue}`#10144`).
  * Added {func}`jax.scipy.linalg.fiedler_companion` for constructing the
    pentadiagonal Fiedler companion matrix of a polynomial
    ({jax-issue}`#10144`).
  * Added {func}`jax.ShapeDtypeStruct.like` -- a shortcut for constructing a
    {class}`jax.ShapeDtypeStruct` from an object with `shape` and `dtype`
    attributes.

## JAX 0.10.1 (May 20, 2026)

* New features
  * Added `ResizeMethod.AREA` to {func}`jax.image.resize`, which matches
    TensorFlow's AREA resizing ({jax-issue}`#20098`).
  * Added {func}`jax.scipy.linalg.hadamard` for constructing Hadamard
    matrices ({jax-issue}`#10144`).
  * Added {func}`jax.scipy.linalg.circulant` for constructing circulant
    matrices ({jax-issue}`#10144`).
  * Added {func}`jax.scipy.linalg.dft` for constructing discrete Fourier
    transform matrices ({jax-issue}`#10144`).
  * Added {func}`jax.scipy.linalg.leslie` for constructing Leslie matrices
    ({jax-issue}`#10144`).
  * Added {func}`jax.scipy.linalg.companion` for constructing companion
    matrices from polynomial coefficients ({jax-issue}`#10144`).
  * Added {func}`jax.scipy.linalg.fiedler` for constructing symmetric Fiedler
    matrices ({jax-issue}`#10144`).
  * Added {func}`jax.scipy.linalg.helmert` for constructing Helmert matrices
    ({jax-issue}`#10144`).
  * Added {func}`jax.scipy.special.boxcox` and
    {func}`jax.scipy.special.boxcox1p` for the Box-Cox power transformation.
  * Moved RNG APIs from "implementations" to dtypes ({jax-issue}`#27854`):
    * Added `jax.random.key_dtype` to get the dtype corresponding to a PRNG
      implementation name.
    * `jax.random.key` and `wrap_key_data` now accept a `dtype` argument.

* Breaking changes
  * `with mesh:` context manager has been deprecated. Please use
    `with jax.set_mesh(mesh):` instead.

* Deprecations
  * Passing the `copy`, `order`, and `ndmin` arguments to
    {func}`jax.numpy.array` positionally is deprecated. Use keyword arguments
    instead. This matches the signature of `numpy.array`.
  * Python `dict_values`, generators, zip return type and iterators generally
    are deprecated by default when used as leaves in pytrees. In a future
    version of JAX, this will become an error, if you depend on using them as
    leaves, pass `is_leaf` to `jax.tree.*` methods.

## JAX 0.10.0 (April 16, 2026)

* New features:
  * Added `ResizeMethod.CUBIC_PYTORCH` to {func}`jax.image.resize` to match
    PyTorch's bicubic resize ({jax-issue}`#15768`).
  * We now support differentiation of {func}`jax.lax.linalg.qr` for wide
    matrices and when `full_matrices` is `True`.
  * LAPACK operations are now parallelized along the batch dimension on CPU.
  * Added `perturb_singular` argument to
    {func}`jax.lax.linalg.tridiagonal_solve` to handle singular matrices by
    perturbing near-zero pivots in the LU decomposition. This is useful for
    solving numerically singular systems when computing eigenvectors by inverse
    iteration.
  * {func}`jax.scipy.linalg.eigh_tridiagonal` now supports computing
    eigenvectors on CPU and GPU.
  * Added the {meth}`jax.numpy.ndarray.byteswap` method.

* Breaking changes:
  * `PartitionSpec` objects no longer report themselves to be equal to tuples.
    Convert tuples to `PartitionSpec` objects before testing equality.
  * The `.vma` property has been removed from `jax.core.ShapedArray`. Use
    `.manual_axis_type.varying` instead.
  * JAX CPU devices now report their names as `cpu:0`, `cpu:1`, etc. instead of
    `TFRT_CPU_0`, `TFRT_CPU_1`.
  * The config state `jax_pmap_shmap_merge` has been removed. `jax.pmap`
    will now always use the new implementation that wraps
    `jax.jit(jax.shard_map)`. Please see
    https://docs.jax.dev/en/latest/migrate_pmap.html for more information.
  * `jax.device_put_sharded` and `jax.device_put_replicated` have been removed
    from the public API and now raise an `AttributeError` when accessed.
    Please see
    https://docs.jax.dev/en/latest/migrate_pmap.html#drop-in-replacements for
    drop-in replacements.
  * The C++ pmap infrastructure has been removed. The following public APIs
    are no longer available:
    * `jax.sharding.PmapSharding`
    * From `jaxlib.xla_extension`: `PmapFunction`, `pmap`,
      `NoSharding`, `Chunked`, `Unstacked`, `ShardedAxis`, `Replicated`,
      `ShardingSpec`.
    * From `jax.interpreters.pxla`: `MapTracer`, `PmapExecutable`,
      `parallel_callable`, `shard_args`, `xla_pmap_p`, `Chunked`,
      `NoSharding`, `Replicated`, `ShardedAxis`, `ShardingSpec`,
      `Unstacked`, `spec_to_indices`.
  * The deprecated keyword arguments `a`, `a_min`, and `a_max` to
    `jax.numpy.clip` have been removed.
  * Functions `jax.numpy.hstack`, `jax.numpy.vstack`, `jax.numpy.dstack`,
    `jax.numpy.column_stack`, `jax.numpy.atleast_1d`, `jax.numpy.atleast_2d`,
    and `jax.numpy.atleast_3d` no longer accept non-`ArrayLike` inputs.
    Doing so previously issued a `DeprecationWarning`.
  * {func}`jax.scipy.stats.rankdata` now returns floating point values in
    all cases, following a similar change in the SciPy 1.18 release.

* Deprecations:
  * A number of internal APIs in `jax.core` have been newly deprecated and
    some have been moved to `jax.extend.core`. These include `CallPrimitive`,
    `DebugInfo`, `DropVar`, `Effect`, `Effects`, `InconclusiveDimensionOperation`,
    `JaxprTypeError`, `check_jaxpr`, `concrete_or_error`, `find_top_trace`,
    `gensym`, `get_opaque_trace_state`, `jaxprs_in_params`, `new_jaxpr_eqn`,
    `no_effects`, `nonempty_axis_env_DO_NOT_USE`, `primal_dtype_to_tangent_dtype`,
    `unsafe_am_i_under_a_jit_DO_NOT_USE`, `unsafe_am_i_under_a_vmap_DO_NOT_USE`,
    `unsafe_get_axis_names_DO_NOT_USE`, `valid_jaxtype`, `JaxprPpContext`,
    `JaxprPpSettings`, `OutputType`, `abstract_token`, `aval_mapping_handlers`,
    `call`, `concretization_function_error`, `custom_typechecks`, `is_concrete`,
    `is_constant_dim`, `is_constant_shape`, `literalable_types`, `no_axis_name`,
    `pytype_aval_mappings`, and `trace_ctx`.

* Changes:
  * The minimum supported SciPy version is now 1.14.
  * `vma` parameter of `jax.ShapeDtypeStruct` has been replaced with
    `manual_axis_type: jax.sharding.ManualAxisType`. The `.vma` property has
    been replaced with `.manual_axis_type.varying`.
  * Removed experimental {func}`jax.experimental.custom_dce.custom_dce`
  * {func}`jax.scipy.linalg.cho_solve`, {func}`jax.scipy.linalg.lu_solve`, and
    {func}`jax.scipy.linalg.solve_triangular` now show a deprecation warning for
    batched 1D solves with `b.ndim > 1`. In the future these will be treated as
    batched 2D solves.
  * Added a new version 10 for the jax.export serialization format. This is
    an optimization for when there are multiple occurrences of the same
    abstract value, abstract mesh, or sharding.

* Bug fixes:
  * Fixed a bug that led to differing output between CPU and GPU for
    non-symmetric multidimensional IRFFTs ({jax-issue}`#29325`).
  * Fixed an error when tiny matrices were passed to
    `jax.lax.linalg.tridiagonal_solve` on GPU ({jax-issue}`#32487`).
  * Fixed a bug in `jax.scipy.fft.dctn` and `idctn` where `axes=None`
    incorrectly defaulted to all axes when `s` was specified, instead of the
    last `len(s)` axes to match SciPy behavior ({jax-issue}`#29426`).
  * Fixed a bug where calling `jax.distributed.initialize()` on a GCE TPU
    Managed Instance Group raised an `IndexError` ({jax-issue}`#36593`). When
    `jax.distributed.initialize()` is called on a GCE VM, it uses the GCE
    [metadata
    server](https://docs.cloud.google.com/compute/docs/metadata/overview) to
    learn the addresses of all participating tasks. The format of this metadata
    on Managed Instance Groups was not a format JAX expected, leading to the
    exception. We now parse this format correctly.

## JAX 0.9.2 (March 18, 2026)

* Changes:
  * The semi-private type `jax._src.literals.TypedNdArray` is now a subclass of
    `np.ndarray`, rather than a duck type of it.
  * {func}`jax.numpy.arange` with `step` specified no longer generates the array
    on host. The benefit is more efficient code, though this can lead to less
    precise outputs for narrow-width floats (e.g. bfloat16). To recover the
    previous behavior in this case, use `jnp.array(np.arange(...))`.

## JAX 0.9.1 (March 2, 2026)

* Changes:
  * JAX tracers that are not of `Array` type (e.g., of `Ref` type) will no
    longer report themselves to be instances of `Array`.
  * Using `jax.shard_map` in Explicit mode will raise an error
    if the PartitionSpec of input does not match the PartitionSpec specified in
    `in_specs`. In other words, it will act like an assert instead of an
    implicit reshard.
    `in_specs` is an optional argument so you can omit specifying it
    and `shard_map` will infer the `PartitionSpec` from the argument. If you
    want to reshard your inputs, you can use `jax.reshard` on the arguments and
    then pass those args to shard_map.

* New features:
  * Added a debug config `jax_compilation_cache_check_contents`. If set, we miss
    when `get()` is called on a value that has not been `put()` by the current
    process, even if the value is actually in the disk cache. When a value is
    `put()`, we verify that its contents match.


## JAX 0.9.0 (January 20, 2026)

* New features:

  * Added {func}`jax.thread_guard`, a context manager that detects when devices
    are used by multiple threads in multi-controller JAX.

* Bug fixes:
  * Fixed a workspace size calculation error for pivoted QR (`magma_zgeqp3_gpu`)
    in MAGMA 2.9.0 when using `use_magma=True` and `pivoting=True`.
    ({jax-issue}`#34145`).

* Deprecations:
  * The flag `jax_collectives_common_channel_id` was removed.
  * The `jax_pmap_no_rank_reduction` config state has been removed. The
    no-rank-reduction behavior is now the only supported behavior: a
    `jax.pmap`ped function `f` sees inputs of the same rank as the input to
    `jax.pmap(f)`. For example, if `jax.pmap(f)` receives shape `(8, 128)` on
    8 devices, then `f` receives shape `(1, 128)`.
  * Setting the `jax_pmap_shmap_merge` config state is deprecated in JAX v0.9.0
    and will be removed in JAX v0.10.0.
  * {func}`jax.numpy.fix` is deprecated, anticipating the deprecation of
    {func}`numpy.fix` in NumPy v2.5.0. {func}`jax.numpy.trunc` is a drop-in
    replacement.

* Changes:
  * {func}`jax.export` now supports explicit sharding. This required a new
    export serialization format version that includes the NamedSharding,
    including the abstract mesh, and the partition spec. As part of this
    change we have added a restriction in the use of exported modules: when
    calling them the abstract mesh must match the one used at export time,
    including the axis names. Previously, only the number of the devices
    mattered.

## JAX 0.8.2 (December 18, 2025)

* Deprecations
  * `jax.lax.pvary` has been deprecated.
    Please use `jax.lax.pcast(..., to='varying')` as the replacement.
  * Complex arguments passed to {func}`jax.numpy.arange` now result in a
    deprecation warning, because the output is poorly-defined.
  * From {mod}`jax.core` a number of symbols are newly deprecated including:
    `call_impl`, `get_aval`, `mapped_aval`, `subjaxprs`, `set_current_trace`,
    `take_current_trace`, `traverse_jaxpr_params`, `unmapped_aval`,
    `AbstractToken`,  and `TraceTag`.
  * All symbols in {mod}`jax.interpreters.pxla` are deprecated. These are
    primarily JAX internal APIs, and users should not rely on them.

* Changes:
  * jax's `Tracer` no longer inherits from `jax.Array` at runtime. However,
    `jax.Array` now uses a custom metaclass such `isinstance(x, Array)` is true
    if an object `x` represents a traced `Array`. Only some `Tracer`s represent
    `Array`s, so it is not correct for `Tracer` to inherit from `Array`.

    For the moment, during Python type checking, we continue to declare `Tracer`
    as a subclass of `Array`, however we expect to remove this in a future
    release.
  * `jax.experimental.si_vjp` has been deleted.
    `jax.vjp` subsumes it's functionality.

## JAX 0.8.1 (November 18, 2025)

* New features:

  * {func}`jax.jit` now supports the decorator factory pattern; i.e instead of
    writing
    ```
    @functools.partial(jax.jit, static_argnames=['n'])
    def f(x, n):
      ...
    ```
    you may write
    ```
    @jax.jit(static_argnames=['n'])
    def f(x, n):
      ...
    ```

* Changes:

  * {func}`jax.lax.linalg.eigh` now accepts an `implementation` argument to
    select between QR (CPU/GPU), Jacobi (GPU/TPU), and QDWH (TPU)
    implementations. The `EighImplementation` enum is publicly exported from
    {mod}`jax.lax.linalg`.

  * {func}`jax.lax.linalg.svd` now implements an `algorithm` that uses the polar
    decomposition on CUDA GPUs. This is also an alias for the existing algorithm
    on TPUs.

* Bug fixes:

  * Fixed a bug introduced in JAX 0.7.2 where eigh failed for large matrices on
    GPU (({jax-issue}`#33062`).

* Deprecations:
  * `jax.sharding.PmapSharding` is now deprecated. Please use
    `jax.NamedSharding` instead.
  * `jx.device_put_replicated` is now deprecated. Please use `jax.device_put`
    with the appropriate sharding instead.
  * `jax.device_put_sharded` is now deprecated. Please use `jax.device_put` with
    the appropriate sharding instead.
  * Default `axis_types` of `jax.make_mesh` will change in JAX v0.9.0 to return
  `jax.sharding.AxisType.Explicit`. Leaving axis_types unspecified will raise a
  `DeprecationWarning`.
  * {mod}`jax.cloud_tpu_init` and its contents were deprecated. There is no reason for a user to import or use the contents of this module; JAX handles this for you automatically if needed.

## JAX 0.8.0 (October 15, 2025)

* Breaking changes:

  * JAX is changing the default `jax.pmap` implementation to one implemented in
    terms of `jax.jit` and `jax.shard_map`. `jax.pmap` is in maintenance mode
    and we encourage all new code to use `jax.shard_map` directly. See the
    [migration guide](https://docs.jax.dev/en/latest/migrate_pmap.html) for
    more information.
  * The `auto=` parameter of `jax.experimental.shard_map.shard_map` has been
    removed. This means that `jax.experimental.shard_map.shard_map` no longer
    supports nesting. If you want to nest shard_map calls, please use
    `jax.shard_map`.
  * JAX no longer allows passing objects that support `__jax_array__` directly
    to, e.g. `jit`-ed functions. Call `jax.numpy.asarray` on them first.
  * {func}`jax.numpy.cov` is now returns NaN for empty arrays ({jax-issue}`#32305`),
    and matches NumPy 2.2 behavior for single-row design matrices ({jax-issue}`#32308`).
  * JAX no longer accepts `Array` values where a `dtype` value is expected. Call
    `.dtype` on these values first.
  * The deprecated function {func}`jax.interpreters.mlir.custom_call` was
    removed.
  * The `jax.util`, `jax.extend.ffi`, and `jax.experimental.host_callback`
    modules have been removed. All public APIs within these modules were
    deprecated and removed in v0.7.0 or earlier.
  * The deprecated symbol {obj}`jax.custom_derivatives.custom_jvp_call_jaxpr_p`
    was removed.
  * `jax.experimental.multihost_utils.process_allgather` raises an error when
    the input is a jax.Array and not fully-addressable and `tiled=False`. To fix
    this, pass `tiled=True` to your `process_allgather` invocation.
  * from {mod}`jax.experimental.compilation_cache`, the deprecated symbols
    `is_initialized` and `initialize_cache` were removed.
  * The deprecated function {func}`jax.interpreters.xla.canonicalize_dtype`
    was removed.
  * {mod}`jaxlib.hlo_helpers` has been removed. Use {mod}`jax.ffi` instead.
  * The option `jax_cpu_enable_gloo_collectives` has been removed. Use
    `jax_cpu_collectives_implementation` instead.
  * The previously-deprecated `interpolation` argument to
    {func}`jax.numpy.percentile` and {func}`jax.numpy.quantile` has been
    removed; use `method` instead.
  * The JAX-internal `for_loop` primitive was removed. Its functionality,
    reading from and writing to refs in the loop body, is now directly
    supported by {func}`jax.lax.fori_loop`. If you need help updating your
    code, please file a bug.
  * {func}`jax.numpy.trimzeros` now errors for non-1D input.
  * The `where` argument to {func}`jax.numpy.sum` and other reductions is now
    required to be boolean. Non-boolean values have resulted in a
    `DeprecationWarning` since JAX v0.5.0.
  * The deprecated functions in {mod} `jax.dlpack`, {mod} `jax.errors`, {mod}
    `jax.lib.xla_bridge`, {mod} `jax.lib.xla_client`, and {mod}
    `jax.lib.xla_extension` were removed.
  * `jax.interpreters.mlir.dense_bool_array` was removed. Use MLIR APIs to
    construct attributes instead.

* Changes
  * {func}`jax.numpy.linalg.eig` now returns a namedtuple (with attributes
    `eigenvalues` and `eigenvectors`) instead of a plain tuple.
  * {func}`jax.grad` and {func}`jax.vjp` will now round always primals to
    `float32` if `float64` mode is not enabled.
  * {func}`jax.dlpack.from_dlpack` now accepts arrays with non-default layouts,
    for example, transposed.
  * The default nonsymmetric eigendecomposition on NVIDIA GPUs now uses
    cusolver. The magma and LAPACK implementations are still available via the
    new `implementation` argument to {func}`jax.lax.linalg.eig`
    ({jax-issue}`#27265`). The `use_magma` argument is now deprecated in favor
    of `implementation`.
  * {func}`jax.numpy.trim_zeros` now follows NumPy 2.2 in supporting
    multi-dimensional inputs.

* Deprecations
  * {func}`jax.experimental.enable_x64` and {func}`jax.experimental.disable_x64`
    are deprecated in favor of the new non-experimental context manager
    {func}`jax.enable_x64`.
  * {func}`jax.experimental.shard_map.shard_map` is deprecated; going forward use
    {func}`jax.shard_map`.
  * {func}`jax.experimental.pjit.pjit` is deprecated; going forward use
    {func}`jax.jit`.

## JAX 0.7.2 (September 16, 2025)

* Breaking changes:

  * {func}`jax.dlpack.from_dlpack` no longer accepts a DLPack capsule. This
    behavior was deprecated and is now removed. The function must be called
    with an array implementing `__dlpack__` and `__dlpack_device__`.

* Changes
  * The minimum supported NumPy version is now 2.0. Since SciPy 1.13 is required
    for NumPy 2.0 support, the minimum supported SciPy version is now 1.13.

  * JAX now represents constants in its internal jaxpr representation as a
    `TypedNdArray`, which is a private JAX type that duck types as a
    `numpy.ndarray`. This type may be exposed to users via `custom_jvp` rules,
    for example, and may break code that uses `isinstance(x, np.ndarray)`. If
    this breaks your code, you may convert these arrays to classic NumPy arrays
    using `np.asarray(x)`.

* Bug fixes
  * `arr.view(dtype=None)` now returns the array unchanged, matching NumPy's
    semantics. Previously it returned the array with a float dtype.
  * `jax.random.randint` now produces a less-biased distribution for 8-bit and
    16-bit integer types ({jax-issue}`#27742`). To restore the previous biased
    behavior, you may temporarily set the `jax_safer_randint` configuration to
    `False`, but note this is a temporary config that will be removed in a
    future release.

* Deprecations:
  * The parameters `enable_xla` and `native_serialization` for `jax2tf.convert`
    are deprecated and will be removed in a future version of JAX. These were
    used for jax2tf with non-native serialization, which has been now removed.
  * Setting the config state `jax_pmap_no_rank_reduction` to `False` is
    deprecated. By default, `jax_pmap_no_rank_reduction` will be set to `True`
    and `jax.pmap` shards will not have their rank reduced, keeping the same
    rank as their enclosing array.

## JAX 0.7.1 (August 20, 2025)

* New features
  * JAX now ships Python 3.14 and 3.14t wheels.
  * JAX now ships Python 3.13t and 3.14t wheels on Mac. Previously we only
    offered free-threading builds on Linux.

* Changes
  * Exposed `jax.set_mesh` which acts as a global setter and a context manager.
    Removed `jax.sharding.use_mesh` in favor of `jax.set_mesh`.
  * JAX is now built using CUDA 12.9. All versions of CUDA 12.1 or newer remain
    supported.
  * {func}`jax.lax.dot` now implements the general dot product via the optional
    ``dimension_numbers`` argument.

* Deprecations:

  * {func}`jax.lax.zeros_like_array` is deprecated. Please use
    {func}`jax.numpy.zeros_like` instead.
  * Attempting to import {mod}`jax.experimental.host_callback` now results in
    a `DeprecationWarning`, and will result in an `ImportError` starting in JAX
    v0.8.0. Its APIs have raised `NotImplementedError` since JAX version 0.4.35.
  * In {func}`jax.lax.dot`, passing the ``precision`` and ``preferred_element_type``
    arguments by position is deprecated. Pass them by explicit keyword instead.
  * Several dozen internal APIs have been deprecated from {mod}`jax.interpreters.ad`,
    {mod}`jax.interpreters.batching`, and {mod}`jax.interpreters.partial_eval`; they
    are used rarely if ever outside JAX itself, and most are deprecated without any
    public replacement.


## JAX 0.7.0 (July 22, 2025)

* New features:
  * Added `jax.P` which is an alias for `jax.sharding.PartitionSpec`.
  * Added {func}`jax.tree.reduce_associative`.
  * The {attr}`jax.numpy.ndarray.at` indexing methods now support a `wrap_negative_indices`
    argument, which defaults to `True` to match the current behavior ({jax-issue}`#29434`).

* Breaking changes:
  * JAX is migrating from GSPMD to Shardy by default. See the
    [migration guide](https://docs.jax.dev/en/latest/shardy_jax_migration.html)
    for more information.
  * JAX autodiff is switching to using direct linearization by default (instead of
    implementing linearization via JVP and partial eval).
    See [migration guide](https://docs.jax.dev/en/latest/direct_linearize_migration.html)
    for more information.
  * `jax.stages.OutInfo` has been replaced with `jax.ShapeDtypeStruct`.
  * {func}`jax.jit` now requires `fun` to be passed by position, and additional
    arguments to be passed by keyword. Doing otherwise will result in an error
    starting in v0.7.x. This raised a DeprecationWarning in v0.6.x.
  * The minimum Python version is now 3.11. 3.11 will remain the minimum
    supported version until July 2026.
  * Layout API renames:
    * `Layout`, `.layout`, `.input_layouts` and `.output_layouts` have been
      renamed to `Format`, `.format`, `.input_formats` and `.output_formats`
    * `DeviceLocalLayout`, `.device_local_layout` have been renamed to `Layout`
      and `.layout`
  * `jax.experimental.shard` module has been deleted and all the APIs have been
    moved to the `jax.sharding` endpoint. So use `jax.sharding.reshard`,
    `jax.sharding.auto_axes` and `jax.sharding.explicit_axes` instead of their
    experimental endpoints.
  * `lax.infeed` and `lax.outfeed` were removed, after being deprecated in
    JAX 0.6. The `transfer_to_infeed` and `transfer_from_outfeed` methods were
    also removed the `Device` objects.
  * The `jax.extend.core.primitives.pjit_p` primitive has been renamed to
    `jit_p`, and its `name` attribute has changed from `"pjit"` to `"jit"`.
    This affects the string representations of jaxprs. The same primitive is no
    longer exported from the `jax.experimental.pjit` module.
  * The (undocumented) function `jax.extend.backend.add_clear_backends_callback`
    has been removed. Users should use `jax.extend.backend.register_backend_cache`
    instead.
  * `out_sharding` arg added to `x.at[y].set` and `x.at[y].add`. Previous
    behavior propagating operand sharding removed. Please use
    `x.at[y].set/add(z, out_sharding=jax.typeof(x).sharding)` to retain previous
    behavior if scatter op requires collectives.

* Deprecations:
  * {obj}`jax.dlpack.SUPPORTED_DTYPES` is deprecated; please use the new
    {func}`jax.dlpack.is_supported_dtype` function.
  * {func}`jax.scipy.special.sph_harm` has been deprecated following a similar
    deprecation in SciPy; use {func}`jax.scipy.special.sph_harm_y` instead.
  * From {mod}`jax.interpreters.xla`, the previously deprecated symbols
    `abstractify` and `pytype_aval_mappings` have been removed.
  * {func}`jax.interpreters.xla.canonicalize_dtype` is deprecated. For
    canonicalizing dtypes, prefer {func}`jax.dtypes.canonicalize_dtype`.
    For checking whether an object is a valid jax input, prefer
    {func}`jax.core.valid_jaxtype`.
  * From {mod}`jax.core`, the previously deprecated symbols `AxisName`,
    `ConcretizationTypeError`, `axis_frame`, `call_p`, `closed_call_p`,
    `get_type`, `trace_state_clean`, `typematch`, and `typecheck` have been
    removed.
  * From {mod}`jax.lib.xla_client`, the previously deprecated symbols
    `DeviceAssignment`, `get_topology_for_devices`, and `mlir_api_version`
    have been removed.
  * `jax.extend.ffi` was removed after being deprecated in v0.5.0.
    Use {mod}`jax.ffi` instead.
  * {func}`jax.lib.xla_bridge.get_compile_options` is deprecated, and replaced by
    {func}`jax.extend.backend.get_compile_options`.

## JAX 0.6.2 (June 17, 2025)

* New features:
  * Added {func}`jax.tree.broadcast` which implements a pytree prefix broadcasting helper.

* Changes
  * The minimum NumPy version is 1.26 and the minimum SciPy version is 1.12.

## JAX 0.6.1 (May 21, 2025)

* New features:
  * Added {func}`jax.lax.axis_size` which returns the size of the mapped axis
    given its name.

* Changes
  * Additional checking for the versions of CUDA package dependencies was
    re-enabled, having been accidentally disabled in a previous release.
  * JAX nightly packages are now published to artifact registry. To install
    these packages, see the [JAX installation guide](https://docs.jax.dev/en/latest/installation.html#jax-nightly-installation).
  * `jax.sharding.PartitionSpec` no longer inherits from a tuple.
  * `jax.ShapeDtypeStruct` is immutable now. Please use `.update` method to
    update your `ShapeDtypeStruct` instead of doing in-place updates.

* Deprecations
  * `jax.custom_derivatives.custom_jvp_call_jaxpr_p` is deprecated, and will be
    removed in JAX v0.7.0.

## JAX 0.6.0 (April 16, 2025)

* Breaking changes

  * {func}`jax.numpy.array` no longer accepts `None`. This behavior was
    deprecated since November 2023 and is now removed.
  * Removed the `config.jax_data_dependent_tracing_fallback` config option,
    which was added temporarily in v0.4.36 to allow users to opt out of the
    new "stackless" tracing machinery.
  * Removed the `config.jax_eager_pmap` config option.
  * Disallow the calling of `lower` and `trace` AOT APIs on the result
    of `jax.jit` if there have been subsequent wrappers applied.
    Previously this worked, but silently ignored the wrappers.
    The workaround is to apply `jax.jit` last among the wrappers,
    and similarly for `jax.pmap`.
    See {jax-issue}`#27873`.
  * The `cuda12_pip` extra for `jax` has been removed; use `pip install jax[cuda12]`
    instead.

* Changes
  * The minimum CuDNN version is v9.8.
  * JAX is now built using CUDA 12.8. All versions of CUDA 12.1 or newer remain
    supported.
  * JAX package extras are now updated to use dash instead of underscore to
    align with PEP 685. For instance, if you were previously using `pip install jax[cuda12_local]`
    to install JAX, run `pip install jax[cuda12-local]` instead.
  * {func}`jax.jit` now requires `fun` to be passed by position, and additional
    arguments to be passed by keyword. Doing otherwise will result in a
    DeprecationWarning in v0.6.X, and an error in starting in v0.7.X.

* Deprecations

  * {func}`jax.tree_util.build_tree` is deprecated. Use {func}`jax.tree.unflatten`
    instead.
  * Implemented host callback handlers for CPU and GPU devices using XLA's FFI
    and removed existing CPU/GPU handlers using XLA's custom call.
  * All APIs in `jax.lib.xla_extension` are now deprecated.
  * `jax.interpreters.mlir.hlo` and `jax.interpreters.mlir.func_dialect`,
    which were accidental exports, have been removed. If needed, they are
    available from `jax.extend.mlir`.
  * `jax.interpreters.mlir.custom_call` is deprecated. The APIs provided by
    {mod}`jax.ffi` should be used instead.
  * The deprecated use of {func}`jax.ffi.ffi_call` with inline arguments is no
    longer supported. {func}`~jax.ffi.ffi_call` now unconditionally returns a
    callable.
  * The following exports in `jax.lib.xla_client` are deprecated:
    `get_topology_for_devices`, `heap_profile`, `mlir_api_version`, `Client`,
    `CompileOptions`, `DeviceAssignment`, `Frame`, `HloSharding`, `OpSharding`,
    `Traceback`.
  * The following internal APIs in `jax.util` are deprecated:
    `HashableFunction`, `as_hashable_function`, `cache`, `safe_map`, `safe_zip`,
    `split_dict`, `split_list`, `split_list_checked`, `split_merge`, `subvals`,
    `toposort`, `unzip2`, `wrap_name`, and `wraps`.
  * `jax.dlpack.to_dlpack` has been deprecated. You can usually pass a JAX
    `Array` directly to the `from_dlpack` function of another framework. If you
    need the functionality of `to_dlpack`, use the `__dlpack__` attribute of an
    array.
  * `jax.lax.infeed`, `jax.lax.infeed_p`, `jax.lax.outfeed`, and
    `jax.lax.outfeed_p` are deprecated and will be removed in JAX v0.7.0.
  * Several previously-deprecated APIs have been removed, including:
    * From `jax.lib.xla_client`: `ArrayImpl`, `FftType`, `PaddingType`,
      `PrimitiveType`, `XlaBuilder`, `dtype_to_etype`,
      `ops`, `register_custom_call_target`, `shape_from_pyval`, `Shape`,
      `XlaComputation`.
    * From `jax.lib.xla_extension`: `ArrayImpl`, `XlaRuntimeError`.
    * From `jax`: `jax.treedef_is_leaf`, `jax.tree_flatten`, `jax.tree_map`,
      `jax.tree_leaves`, `jax.tree_structure`, `jax.tree_transpose`, and
      `jax.tree_unflatten`. Replacements can be found in {mod}`jax.tree` or
      {mod}`jax.tree_util`.
    * From `jax.core`: `AxisSize`, `ClosedJaxpr`, `EvalTrace`, `InDBIdx`, `InputType`,
      `Jaxpr`, `JaxprEqn`, `Literal`, `MapPrimitive`, `OpaqueTraceState`, `OutDBIdx`,
      `Primitive`, `Token`, `TRACER_LEAK_DEBUGGER_WARNING`, `Var`, `concrete_aval`,
      `dedup_referents`, `escaped_tracer_error`, `extend_axis_env_nd`, `full_lower`,  `get_referent`, `jaxpr_as_fun`, `join_effects`, `lattice_join`,
      `leaked_tracer_error`, `maybe_find_leaked_tracers`, `raise_to_shaped`,
      `raise_to_shaped_mappings`, `reset_trace_state`, `str_eqn_compact`,
      `substitute_vars_in_output_ty`, `typecompat`, and `used_axis_names_jaxpr`. Most
      have no public replacement, though a few are available at {mod}`jax.extend.core`.
    * The `vectorized` argument to {func}`~jax.pure_callback` and
      {func}`~jax.ffi.ffi_call`. Use the `vmap_method` parameter instead.

## jax 0.5.3 (Mar 19, 2025)

* New Features

  * Added a `allow_negative_indices` option to {func}`jax.lax.dynamic_slice`,
    {func}`jax.lax.dynamic_update_slice` and related functions. The default is
    true, matching the current behavior. If set to false, JAX does not need to
    emit code clamping negative indices, which improves code size.
  * Added a `replace` option to {func}`jax.random.categorical` to enable sampling
    without replacement.

## jax 0.5.2 (Mar 4, 2025)

Patch release of 0.5.1

* Bug fixes
  * Fixes TPU metric logging and `tpu-info`, which was broken in 0.5.1

## jax 0.5.1 (Feb 24, 2025)

* Breaking changes
  * The jit tracing cache now keys on input NamedShardings. Previously, the
    tracing cache did not include sharding information at all
    (although subsequent jit caches did like lowering and compilation caches),
    so two equivalent shardings of different types would not retrace,
    but now they do. For example:
    ```python
    @jax.jit
    def f(x):
      return x

    # inp1.sharding is of type SingleDeviceSharding
    inp1 = jnp.arange(8)
    f(inp1)

    mesh = jax.make_mesh((1,), ('x',))
    # inp2.sharding is of type NamedSharding
    inp2 = jax.device_put(jnp.arange(8), NamedSharding(mesh, P('x')))
    f(inp2)  # tracing cache miss
    ```
    In the above example, calling `f(inp1)` and then `f(inp2)` will lead to a
    tracing cache miss because the shardings have changed on the abstract values
    while tracing.

* New Features
  * Added an experimental {func}`jax.experimental.custom_dce.custom_dce`
    decorator to support customizing the behavior of opaque functions under
    JAX-level dead code elimination (DCE). See {jax-issue}`#25956` for more
    details.
  * Added low-level reduction APIs in {mod}`jax.lax`: {func}`jax.lax.reduce_sum`,
    {func}`jax.lax.reduce_prod`, {func}`jax.lax.reduce_max`, {func}`jax.lax.reduce_min`,
    {func}`jax.lax.reduce_and`, {func}`jax.lax.reduce_or`, and {func}`jax.lax.reduce_xor`.
  * {func}`jax.lax.linalg.qr`, and {func}`jax.scipy.linalg.qr`, now support
    column-pivoting on CPU and GPU. See {jax-issue}`#20282` and
  * Added {func}`jax.random.multinomial`.
    {jax-issue}`#25955` for more details.

* Changes
  * `JAX_CPU_COLLECTIVES_IMPLEMENTATION` and `JAX_NUM_CPU_DEVICES` now work as
    env vars. Before they could only be specified via jax.config or flags.
  * `JAX_CPU_COLLECTIVES_IMPLEMENTATION` now defaults to `'gloo'`, meaning
    multi-process CPU communication works out-of-the-box.
  * The `jax[tpu]` TPU extra no longer depends on the `libtpu-nightly` package.
    This package may safely be removed if it is present on your machine; JAX now
    uses `libtpu` instead.

* Deprecations
  * The internal function `linear_util.wrap_init` and the constructor
    `core.Jaxpr` now must take a non-empty `core.DebugInfo` kwarg. For
    a limited time, a `DeprecationWarning` is printed if
    `jax.extend.linear_util.wrap_init` is used without debugging info.
    A downstream effect of this several other internal functions need debug
    info. This change does not affect public APIs.
    See https://github.com/jax-ml/jax/issues/26480 for more detail.
  * In {func}`jax.numpy.ndim`, {func}`jax.numpy.shape`, and {func}`jax.numpy.size`,
    non-arraylike inputs (such as lists, tuples, etc.) are now deprecated.

* Bug fixes
  * TPU runtime startup and shutdown time should be significantly improved on
    TPU v5e and newer (from around 17s to around 8s). If not already set, you may
    need to enable transparent hugepages in your VM image
    (`sudo sh -c 'echo always > /sys/kernel/mm/transparent_hugepage/enabled'`).
    We hope to improve this further in future releases.
  * Persistent compilation cache no longer writes access time file if
    JAX_COMPILATION_CACHE_MAX_SIZE is unset or set to -1, i.e. if the LRU
    eviction policy isn't enabled. This should improve performance when using
    the cache with large-scale network storage.

## jax 0.5.0 (Jan 17, 2025)

As of this release, JAX now uses
[effort-based versioning](https://docs.jax.dev/en/latest/jep/25516-effver.html).
Since this release makes a breaking change to PRNG key semantics that
may require users to update their code, we are bumping the "meso" version of JAX
to signify this.

* Breaking changes
  * Enable `jax_threefry_partitionable` by default (see
    [the update note](https://github.com/jax-ml/jax/discussions/18480)).

  * This release drops support for Mac x86 wheels. Mac ARM of course remains
    supported. For a recent discussion, see
    https://github.com/jax-ml/jax/discussions/22936.

    Two key factors motivated this decision:
    * The Mac x86 build (only) has a number of test failures and crashes. We
      would prefer to ship no release than a broken release.
    * Mac x86 hardware is end-of-life and cannot be easily obtained for
      developers at this point. So it is difficult for us to fix this kind of
      problem even if we wanted to.

    We are open to re-adding support for Mac x86 if the community is willing
    to help support that platform: in particular, we would need the JAX test
    suite to pass cleanly on Mac x86 before we could ship releases again.

* Changes:
  * The minimum NumPy version is now 1.25. NumPy 1.25 will remain the minimum
    supported version until June 2025.
  * The minimum SciPy version is now 1.11. SciPy 1.11 will remain the minimum
    supported version until June 2025.
  * {func}`jax.numpy.einsum` now defaults to `optimize='auto'` rather than
    `optimize='optimal'`. This avoids exponentially-scaling trace-time in
    the case of many arguments ({jax-issue}`#25214`).
  * {func}`jax.numpy.linalg.solve` no longer supports batched 1D arguments
    on the right hand side. To recover the previous behavior in these cases,
    use `solve(a, b[..., None]).squeeze(-1)`.

* New Features
  * {func}`jax.numpy.fft.fftn`, {func}`jax.numpy.fft.rfftn`,
    {func}`jax.numpy.fft.ifftn`, and {func}`jax.numpy.fft.irfftn` now support
    transforms in more than 3 dimensions, which was previously the limit. See
    {jax-issue}`#25606` for more details.
  * Support added for user defined state in the FFI via the new
    {func}`jax.ffi.register_ffi_type_id` function.
  * The AOT lowering `.as_text()` method now supports the `debug_info` option
    to include debugging information, e.g., source location, in the output.

* Deprecations
  * From {mod}`jax.interpreters.xla`, `abstractify` and `pytype_aval_mappings`
    are now deprecated, having been replaced by symbols of the same name
    in {mod}`jax.core`.
  * {func}`jax.scipy.special.lpmn` and {func}`jax.scipy.special.lpmn_values`
    are deprecated, following their deprecation in SciPy v1.15.0. There are
    no plans to replace these deprecated functions with new APIs.
  * The {mod}`jax.extend.ffi` submodule was moved to {mod}`jax.ffi`, and the
    previous import path is deprecated.

* Deletions
  * `jax_enable_memories` flag has been deleted and the behavior of that flag
    is on by default.
  * From `jax.lib.xla_client`, the previously-deprecated `Device` and
    `XlaRuntimeError` symbols have been removed; instead use `jax.Device`
    and `jax.errors.JaxRuntimeError` respectively.
  * The `jax.experimental.array_api` module has been removed after being
    deprecated in JAX v0.4.32. Since that release, {mod}`jax.numpy` supports
    the array API directly.

## jax 0.4.38 (Dec 17, 2024)

* Breaking Changes
  * `XlaExecutable.cost_analysis` now returns a `dict[str, float]` (instead of a
    single-element `list[dict[str, float]]`).

* Changes:
  * `jax.tree.flatten_with_path` and `jax.tree.map_with_path` are added
    as shortcuts of the corresponding `tree_util` functions.

* Deprecations
  * a number of APIs in the internal `jax.core` namespace have been deprecated.
    Most were no-ops, were little-used, or can be replaced by APIs of the same
    name in {mod}`jax.extend.core`; see the documentation for {mod}`jax.extend`
    for information on the compatibility guarantees of these semi-public extensions.
  * Several previously-deprecated APIs have been removed, including:
    * from {mod}`jax.core`: `check_eqn`, `check_type`,  `check_valid_jaxtype`, and
      `non_negative_dim`.
    * from {mod}`jax.lib.xla_bridge`: `xla_client` and `default_backend`.
    * from {mod}`jax.lib.xla_client`: `_xla` and `bfloat16`.
    * from {mod}`jax.numpy`: `round_`.

* New Features
  * {func}`jax.export.export` can be used for device-polymorphic export with
    shardings constructed with {func}`jax.sharding.AbstractMesh`.
    See the [jax.export documentation](https://docs.jax.dev/en/latest/export/export.html#device-polymorphic-export).
  * Added {func}`jax.lax.split`. This is a primitive version of
    {func}`jax.numpy.split`, added because it yields a more compact
    transpose during automatic differentiation.

## jax 0.4.37 (Dec 9, 2024)

This is a patch release of jax 0.4.36. Only "jax" was released at this version.

* Bug fixes
  * Fixed a bug where `jit` would error if an argument was named `f` (#25329).
  * Fix a bug that will throw `index out of range` error in
    {func}`jax.lax.while_loop` if the user register pytree node class with
    different aux data for the flatten and flatten_with_path.
  * Pinned a new libtpu release (0.0.6) that fixes a compiler bug on TPU v6e.

## jax 0.4.36 (Dec 5, 2024)

* Breaking Changes
  * This release lands "stackless", an internal change to JAX's tracing
    machinery. We made trace dispatch purely a function of context rather than a
    function of both context and data. This let us delete a lot of machinery for
    managing data-dependent tracing: levels, sublevels, `post_process_call`,
    `new_base_main`, `custom_bind`, and so on. The change should only affect
    users that use JAX internals.

    If you do use JAX internals then you may need to
    update your code (see
    https://github.com/jax-ml/jax/commit/c36e1f7c1ad4782060cbc8e8c596d85dfb83986f
    for clues about how to do this). There might also be version skew
    issues with JAX libraries that do this. If you find this change breaks your
    non-JAX-internals-using code then try the
    `config.jax_data_dependent_tracing_fallback` flag as a workaround, and if
    you need help updating your code then please file a bug.
  * {func}`jax.experimental.jax2tf.convert` with `native_serialization=False`
    or with `enable_xla=False` have been deprecated since July 2024, with
    JAX version 0.4.31. Now we removed support for these use cases. `jax2tf`
    with native serialization will still be supported.
  * In `jax.interpreters.xla`, the `xb`, `xc`, and `xe` symbols have been removed
    after being deprecated in JAX v0.4.31. Instead use `xb = jax.lib.xla_bridge`,
    `xc = jax.lib.xla_client`, and `xe = jax.lib.xla_extension`.
  * The deprecated module `jax.experimental.export` has been removed. It was replaced
    by {mod}`jax.export` in JAX v0.4.30. See the [migration guide](https://docs.jax.dev/en/latest/export/export.html#migration-guide-from-jax-experimental-export)
    for information on migrating to the new API.
  * The `initial` argument to {func}`jax.nn.softmax` and {func}`jax.nn.log_softmax`
    has been removed, after being deprecated in v0.4.27.
  * Calling `np.asarray` on typed PRNG keys (i.e. keys produced by {func}`jax.random.key`)
    now raises an error. Previously, this returned a scalar object array.
  * The following deprecated methods and functions in {mod}`jax.export` have
    been removed:
      * `jax.export.DisabledSafetyCheck.shape_assertions`: it had no effect
        already.
      * `jax.export.Exported.lowering_platforms`: use `platforms`.
      * `jax.export.Exported.mlir_module_serialization_version`:
        use `calling_convention_version`.
      * `jax.export.Exported.uses_shape_polymorphism`:
         use `uses_global_constants`.
      * the `lowering_platforms` kwarg for {func}`jax.export.export`: use
        `platforms` instead.
  * The kwargs `symbolic_scope` and `symbolic_constraints` from
    {func}`jax.export.symbolic_args_specs` have been removed. They were
    deprecated in June 2024. Use `scope` and `constraints` instead.
  * Hashing of tracers, which has been deprecated since version 0.4.30, now
    results in a `TypeError`.
  * Refactor: JAX build CLI (build/build.py) now uses a subcommand structure and
    replaces previous build.py usage. Run `python build/build.py --help` for
    more details. Brief overview of the new subcommand options:
    * `build`: Builds JAX wheel packages. For e.g., `python build/build.py build --wheels=jaxlib,jax-cuda-pjrt`
    * `requirements_update`: Updates requirements_lock.txt files.
  * {func}`jax.scipy.linalg.toeplitz` now does implicit batching on multi-dimensional
    inputs. To recover the previous behavior, you can call {func}`jax.numpy.ravel`
    on the function inputs.
  * {func}`jax.scipy.special.gamma` and {func}`jax.scipy.special.gammasgn` now
    return NaN for negative integer inputs, to match the behavior of SciPy from
    https://github.com/scipy/scipy/pull/21827.
  * `jax.clear_backends` was removed after being deprecated in v0.4.26.
  * We removed the custom call "__gpu$xla.gpu.triton" from the list of custom
    call that we guarantee export stability. This is because this custom call
    relies on Triton IR, which is not guaranteed to be stable. If you need
    to export code that uses this custom call, you can use the `disabled_checks`
    parameter. See more details in the [documentation](https://docs.jax.dev/en/latest/export/export.html#compatibility-guarantees-for-custom-calls).

* New Features
  * {func}`jax.jit` got a new `compiler_options: dict[str, Any]` argument, for
    passing compilation options to XLA. For the moment it's undocumented and
    may be in flux.
  * {func}`jax.tree_util.register_dataclass` now allows metadata fields to be
    declared inline via {func}`dataclasses.field`. See the function documentation
    for examples.
  * Added {func}`jax.numpy.put_along_axis`.
  * {func}`jax.lax.linalg.eig` and the related `jax.numpy` functions
    ({func}`jax.numpy.linalg.eig` and {func}`jax.numpy.linalg.eigvals`) are now
    supported on GPU. See {jax-issue}`#24663` for more details.
  * Added two new configuration flags, `jax_exec_time_optimization_effort` and `jax_memory_fitting_effort`, to control the amount of effort the compiler spends minimizing execution time and memory usage, respectively.  Valid values are between -1.0 and 1.0, default is 0.0.
  * Added {func}`jax.scipy.special.loggamma`

* Bug fixes
  * Fixed a bug where the GPU implementations of LU and QR decomposition would
    result in an indexing overflow for batch sizes close to int32 max. See
    {jax-issue}`#24843` for more details.

* Deprecations
  * `jax.lib.xla_extension.ArrayImpl` and `jax.lib.xla_client.ArrayImpl` are deprecated;
    use `jax.Array` instead.
  * `jax.lib.xla_extension.XlaRuntimeError` is deprecated; use `jax.errors.JaxRuntimeError`
    instead.

## jax 0.4.35 (Oct 22, 2024)

* Breaking Changes
  * {func}`jax.numpy.isscalar` now returns True for any array-like object with
    zero dimensions. Previously it only returned True for zero-dimensional
    array-like objects with a weak dtype.
  * `jax.experimental.host_callback` has been deprecated since March 2024, with
    JAX version 0.4.26. Now we removed it.
    See {jax-issue}`#20385` for a discussion of alternatives.

* Changes:
  * `jax.lax.FftType` was introduced as a public name for the enum of FFT
    operations. The semi-public API `jax.lib.xla_client.FftType` has been
    deprecated.
  * TPU: JAX now installs TPU support from the `libtpu` package rather than
    `libtpu-nightly`. For the next few releases JAX will pin an empty version of
    `libtpu-nightly` as well as `libtpu` to ease the transition; that dependency
    will be removed in Q1 2025.

* Deprecations:
  * The semi-public API `jax.lib.xla_client.PaddingType` has been deprecated.
    No JAX APIs consume this type, so there is no replacement.
  * The default behavior of {func}`jax.pure_callback` and
    {func}`jax.extend.ffi.ffi_call` under `vmap` has been deprecated and so has
    the `vectorized` parameter to those functions. The `vmap_method` parameter
    should be used instead for better defined behavior. See the discussion in
    {jax-issue}`#23881` for more details.
  * The semi-public API `jax.lib.xla_client.register_custom_call_target` has
    been deprecated. Use the JAX FFI instead.
  * The semi-public APIs `jax.lib.xla_client.dtype_to_etype`,
    `jax.lib.xla_client.ops`,
    `jax.lib.xla_client.shape_from_pyval`, `jax.lib.xla_client.PrimitiveType`,
    `jax.lib.xla_client.Shape`, `jax.lib.xla_client.XlaBuilder`, and
    `jax.lib.xla_client.XlaComputation` have been deprecated. Use StableHLO
    instead.

## jax 0.4.34 (October 4, 2024)

* New Functionality
  * This release includes wheels for Python 3.13. Free-threading mode is not yet
    supported.
  * `jax.errors.JaxRuntimeError` has been added as a public alias for the
    formerly private `XlaRuntimeError` type.

* Breaking changes
  * `jax_pmap_no_rank_reduction` flag is set to `True` by default.
    * array[0] on a pmap result now introduces a reshape (use array[0:1]
      instead).
    * The per-shard shape (accessible via jax_array.addressable_shards or
      jax_array.addressable_data(0)) now has a leading (1, ...). Update code
      that directly accesses shards accordingly. The rank of the per-shard-shape
      now matches that of the global shape which is the same behavior as jit.
      This avoids costly reshapes when passing results from pmap into jit.
  * `jax.experimental.host_callback` has been deprecated since March 2024, with
    JAX version 0.4.26. Now we set the default value of the
    `--jax_host_callback_legacy` configuration value to `True`, which means that
    if your code uses `jax.experimental.host_callback` APIs, those API calls
    will be implemented in terms of the new `jax.experimental.io_callback` API.
    If this breaks your code, for a very limited time, you can set the
    `--jax_host_callback_legacy` to `True`. Soon we will remove that
    configuration option, so you should instead transition to using the
    new JAX callback APIs. See {jax-issue}`#20385` for a discussion.

* Deprecations
  * In {func}`jax.numpy.trim_zeros`, non-arraylike arguments or arraylike
    arguments with `ndim != 1` are now deprecated, and in the future will result
    in an error.
  * Internal pretty-printing tools `jax.core.pp_*` have been removed, after
    being deprecated in JAX v0.4.30.
  * `jax.lib.xla_client.Device` is deprecated; use `jax.Device` instead.
  * `jax.lib.xla_client.XlaRuntimeError` has been deprecated. Use
    `jax.errors.JaxRuntimeError` instead.

* Deletion:
  * `jax.xla_computation` is deleted. It's been 3 months since it's deprecation
    in 0.4.30 JAX release.
    Please use the AOT APIs to get the same functionality as `jax.xla_computation`.
    * `jax.xla_computation(fn)(*args, **kwargs)` can be replaced with
      `jax.jit(fn).lower(*args, **kwargs).compiler_ir('hlo')`.
    * You can also use `.out_info` property of `jax.stages.Lowered` to get the
      output information (like tree structure, shape and dtype).
    * For cross-backend lowering, you can replace
      `jax.xla_computation(fn, backend='tpu')(*args, **kwargs)` with
      `jax.jit(fn).trace(*args, **kwargs).lower(lowering_platforms=('tpu',)).compiler_ir('hlo')`.
  * {class}`jax.ShapeDtypeStruct` no longer accepts the `named_shape` argument.
    The argument was only used by `xmap` which was removed in 0.4.31.
  * `jax.tree.map(f, None, non-None)`, which previously emitted a
    `DeprecationWarning`, now raises an error in a future version of jax. `None`
    is only a tree-prefix of itself. To preserve the current behavior, you can
    ask `jax.tree.map` to treat `None` as a leaf value by writing:
    `jax.tree.map(lambda x, y: None if x is None else f(x, y), a, b, is_leaf=lambda x: x is None)`.
  * `jax.sharding.XLACompatibleSharding` has been removed. Please use
    `jax.sharding.Sharding`.

* Bug fixes
  * Fixed a bug where {func}`jax.numpy.cumsum` would produce incorrect outputs
    if a non-boolean input was provided and `dtype=bool` was specified.
  * Edit implementation of {func}`jax.numpy.ldexp` to get correct gradient.

## jax 0.4.33 (September 16, 2024)

This is a patch release on top of jax 0.4.32, that fixes two bugs found in that
release.

A TPU-only data corruption bug was found in the version of libtpu pinned by
JAX 0.4.32, which manifested only if multiple TPU slices were present in the
same job, for example, if training on multiple v5e slices.
This release fixes that issue by pinning a fixed version of `libtpu`.

This release fixes an inaccurate result for F64 tanh on CPU (#23590).

## jax 0.4.32 (September 11, 2024)

Note: This release was yanked from PyPi because of a data corruption bug on TPU.
See the 0.4.33 release notes for more details.

* New Functionality
  * Added {func}`jax.extend.ffi.ffi_call` and {func}`jax.extend.ffi.ffi_lowering`
    to support the use of the new {ref}`ffi-tutorial` to interface with custom
    C++ and CUDA code from JAX.

* Changes
  * `jax_enable_memories` flag is set to `True` by default.
  * {mod}`jax.numpy` now supports v2023.12 of the Python Array API Standard.
    See {ref}`python-array-api` for more information.
  * Computations on the CPU backend may now be dispatched asynchronously in
    more cases. Previously non-parallel computations were always dispatched
    synchronously. You can recover the old behavior by setting
    `jax.config.update('jax_cpu_enable_async_dispatch', False)`.
  * Added new {func}`jax.process_indices` function to replace the
    `jax.process_indexs()` function that was deprecated in JAX v0.2.13.
  * To align with the behavior of `numpy.fabs`, `jax.numpy.fabs` has been
    modified to no longer support `complex dtypes`.
  * ``jax.tree_util.register_dataclass`` now checks that ``data_fields``
    and ``meta_fields`` includes all dataclass fields with ``init=True``
    and only them, if ``nodetype`` is a dataclass.
  * Several {mod}`jax.numpy` functions now have full {class}`~jax.numpy.ufunc`
    interfaces, including {obj}`~jax.numpy.add`, {obj}`~jax.numpy.multiply`,
    {obj}`~jax.numpy.bitwise_and`, {obj}`~jax.numpy.bitwise_or`,
    {obj}`~jax.numpy.bitwise_xor`, {obj}`~jax.numpy.logical_and`,
    {obj}`~jax.numpy.logical_and`, and {obj}`~jax.numpy.logical_and`.
    In future releases we plan to expand these to other ufuncs.
  * Added {func}`jax.lax.optimization_barrier`, which allows users to prevent
    compiler optimizations such as common-subexpression elimination and to
    control scheduling.

* Breaking changes
  * The MHLO MLIR dialect (`jax.extend.mlir.mhlo`) has been removed. Use the
    `stablehlo` dialect instead.

* Deprecations
  * Complex inputs to {func}`jax.numpy.clip` and {func}`jax.numpy.hypot` are
    no longer allowed, after being deprecated since JAX v0.4.27.
  * Deprecated the following APIs:
    * `jax.lib.xla_bridge.xla_client`: use {mod}`jax.lib.xla_client` directly.
    * `jax.lib.xla_bridge.get_backend`: use {func}`jax.extend.backend.get_backend`.
    * `jax.lib.xla_bridge.default_backend`: use {func}`jax.extend.backend.default_backend`.
  * The `jax.experimental.array_api` module is deprecated, and importing it is no
    longer required to use the Array API. `jax.numpy` supports the array API
    directly; see {ref}`python-array-api` for more information.
  * The internal utilities `jax.core.check_eqn`, `jax.core.check_type`, and
    `jax.core.check_valid_jaxtype` are now deprecated, and will be removed in
    the future.
  * `jax.numpy.round_` has been deprecated, following removal of the corresponding
    API in NumPy 2.0. Use {func}`jax.numpy.round` instead.
  * Passing a DLPack capsule to {func}`jax.dlpack.from_dlpack` is deprecated.
    The argument to {func}`jax.dlpack.from_dlpack` should be an array from
    another framework that implements the ``__dlpack__`` protocol.

## jaxlib 0.4.32 (September 11, 2024)

Note: This release was yanked from PyPi because of a data corruption bug on TPU.
See the 0.4.33 release notes for more details.

* Breaking changes
  * This release of jaxlib switched to a new version of the CPU backend, which
    should compile faster and leverage parallelism better. If you experience
    any problems due to this change, you can temporarily enable the old CPU
    backend by setting the environment variable
    `XLA_FLAGS=--xla_cpu_use_thunk_runtime=false`. If you need to do this,
    please file a JAX bug with instructions to reproduce.
  * Hermetic CUDA support is added.
    Hermetic CUDA uses a specific downloadable version of CUDA instead of the
    user’s locally installed CUDA. Bazel will download CUDA, CUDNN and NCCL
    distributions, and then use CUDA libraries and tools as dependencies in
    various Bazel targets. This enables more reproducible builds for JAX and its
    supported CUDA versions.

* Changes
  * SparseCore profiling is added.
    * JAX now supports profiling [SparseCore](https://cloud.google.com/tpu/docs/system-architecture-tpu-vm#sparsecore) on TPUv5p chips. These traces will be viewable in Tensorboard Profiler's [TraceViewer](https://www.tensorflow.org/guide/profiler#trace_viewer).

## jax 0.4.31 (July 29, 2024)

* Deletion
  * xmap has been deleted. Please use {func}`shard_map` as the replacement.

* Changes
  * The minimum CuDNN version is v9.1. This was true in previous releases also,
    but we now declare this version constraint formally.
  * The minimum Python version is now 3.10. 3.10 will remain the minimum
    supported version until July 2025.
  * The minimum NumPy version is now 1.24. NumPy 1.24 will remain the minimum
    supported version until December 2024.
  * The minimum SciPy version is now 1.10. SciPy 1.10 will remain the minimum
    supported version until January 2025.
  * {func}`jax.numpy.ceil`, {func}`jax.numpy.floor` and {func}`jax.numpy.trunc` now return the output
    of the same dtype as the input, i.e. no longer upcast integer or boolean inputs to floating point.
  * `libdevice.10.bc` is no longer bundled with CUDA wheels. It must be
    installed either as a part of local CUDA installation, or via NVIDIA's CUDA
    pip wheels.
  * {class}`jax.experimental.pallas.BlockSpec` now expects `block_shape` to
    be passed *before* `index_map`. The old argument order is deprecated and
    will be removed in a future release.
  * Updated the repr of gpu devices to be more consistent
    with TPUs/CPUs. For example, `cuda(id=0)` will now be `CudaDevice(id=0)`.
  * Added the `device` property and `to_device` method to {class}`jax.Array`, as
    part of JAX's [Array API](https://data-apis.org/array-api) support.
* Deprecations
  * Removed a number of previously-deprecated internal APIs related to
    polymorphic shapes. From {mod}`jax.core`: removed `canonicalize_shape`,
    `dimension_as_value`, `definitely_equal`, and `symbolic_equal_dim`.
  * HLO lowering rules should no longer wrap singleton ir.Values in tuples.
    Instead, return singleton ir.Values unwrapped. Support for wrapped values
    will be removed in a future version of JAX.
  * {func}`jax.experimental.jax2tf.convert` with `native_serialization=False`
    or `enable_xla=False` is now deprecated and this support will be removed in
    a future version.
    Native serialization has been the default since JAX 0.4.16 (September 2023).
  * The previously-deprecated function `jax.random.shuffle` has been removed;
    instead use `jax.random.permutation` with `independent=True`.

## jaxlib 0.4.31 (July 29, 2024)

* Bug fixes
  * Fixed a bug that meant that negative static_argnums to a jit were mishandled
    by the jit dispatch fast path.
  * Fixed a bug that meant triangular solves of batches of singular matrices
    produce nonsensical finite values, instead of inf or nan (#3589, #15429).

## jax 0.4.30 (June 18, 2024)

* Changes
  * JAX supports ml_dtypes >= 0.2. In 0.4.29 release, the ml_dtypes version was
    bumped to 0.4.0 but this has been rolled back in this release to give users
    of both TensorFlow and JAX more time to migrate to a newer TensorFlow
    release.
  * `jax.experimental.mesh_utils` can now create an efficient mesh for TPU v5e.
  * jax now depends on jaxlib directly. This change was enabled by the CUDA
    plugin switch: there are no longer multiple jaxlib variants. You can install
    a CPU-only jax with `pip install jax`, no extras required.
  * Added an API for exporting and serializing JAX functions. This used
    to exist in `jax.experimental.export` (which is being deprecated),
    and will now live in `jax.export`.
    See the [documentation](https://docs.jax.dev/en/latest/export/index.html).

* Deprecations
  * Internal pretty-printing tools `jax.core.pp_*` are deprecated, and will be removed
    in a future release.
  * Hashing of tracers is deprecated, and will lead to a `TypeError` in a future JAX
    release. This previously was the case, but there was an inadvertent regression in
    the last several JAX releases.
  * `jax.experimental.export` is deprecated. Use {mod}`jax.export` instead.
    See the [migration guide](https://docs.jax.dev/en/latest/export/export.html#migration-guide-from-jax-experimental-export).
  * Passing an array in place of a dtype is now deprecated in most cases; e.g. for arrays
    `x` and `y`, `x.astype(y)` will raise a warning. To silence it use `x.astype(y.dtype)`.
  * `jax.xla_computation` is deprecated and will be removed in a future release.
    Please use the AOT APIs to get the same functionality as `jax.xla_computation`.
    * `jax.xla_computation(fn)(*args, **kwargs)` can be replaced with
      `jax.jit(fn).lower(*args, **kwargs).compiler_ir('hlo')`.
    * You can also use `.out_info` property of `jax.stages.Lowered` to get the
      output information (like tree structure, shape and dtype).
    * For cross-backend lowering, you can replace
      `jax.xla_computation(fn, backend='tpu')(*args, **kwargs)` with
      `jax.jit(fn).trace(*args, **kwargs).lower(lowering_platforms=('tpu',)).compiler_ir('hlo')`.


## jaxlib 0.4.30 (June 18, 2024)

  * Support for monolithic CUDA jaxlibs has been dropped. You must use the
    plugin-based installation (`pip install jax[cuda12]` or
    `pip install jax[cuda12_local]`).

## jax 0.4.29 (June 10, 2024)

* Changes
  * We anticipate that this will be the last release of JAX and jaxlib
    supporting a monolithic CUDA jaxlib. Future releases will use the CUDA
    plugin jaxlib (e.g. `pip install jax[cuda12]`).
  * JAX now requires ml_dtypes version 0.4.0 or newer.
  * Removed backwards-compatibility support for old usage of the
    `jax.experimental.export` API. It is not possible anymore to use
    `from jax.experimental.export import export`, and instead you should use
    `from jax.experimental import export`.
    The removed functionality has been deprecated since 0.4.24.
  * Added `is_leaf` argument to {func}`jax.tree.all` & {func}`jax.tree_util.tree_all`.

* Deprecations
  * `jax.sharding.XLACompatibleSharding` is deprecated. Please use
    `jax.sharding.Sharding`.
  * `jax.experimental.Exported.in_shardings` has been renamed as
    `jax.experimental.Exported.in_shardings_hlo`. Same for `out_shardings`.
    The old names will be removed after 3 months.
  * Removed a number of previously-deprecated APIs:
    * from {mod}`jax.core`: `non_negative_dim`, `DimSize`, `Shape`
    * from {mod}`jax.lax`: `tie_in`
    * from {mod}`jax.nn`: `normalize`
    * from {mod}`jax.interpreters.xla`: `backend_specific_translations`,
      `translations`, `register_translation`, `xla_destructure`,
      `TranslationRule`, `TranslationContext`, `XlaOp`.
  * The ``tol`` argument of {func}`jax.numpy.linalg.matrix_rank` is being
    deprecated and will soon be removed. Use `rtol` instead.
  * The ``rcond`` argument of {func}`jax.numpy.linalg.pinv` is being
    deprecated and will soon be removed. Use `rtol` instead.
  * The deprecated `jax.config` submodule has been removed. To configure JAX
    use `import jax` and then reference the config object via `jax.config`.
  * {mod}`jax.random` APIs no longer accept batched keys, where previously
    some did unintentionally. Going forward, we recommend explicit use of
    {func}`jax.vmap` in such cases.
  * In {func}`jax.scipy.special.beta`, the `x` and `y` parameters have been
    renamed to `a` and `b` for consistency with other `beta` APIs.

* New Functionality
  * Added {func}`jax.experimental.Exported.in_shardings_jax` to construct
    shardings that can be used with the JAX APIs from the HloShardings
    that are stored in the `Exported` objects.

## jaxlib 0.4.29 (June 10, 2024)

* Bug fixes
  * Fixed a bug where XLA sharded some concatenation operations incorrectly,
    which manifested as an incorrect output for cumulative reductions (#21403).
  * Fixed a bug where XLA:CPU miscompiled certain matmul fusions
    (https://github.com/openxla/xla/pull/13301).
  * Fixes a compiler crash on GPU (https://github.com/jax-ml/jax/issues/21396).

* Deprecations
  * `jax.tree.map(f, None, non-None)` now emits a `DeprecationWarning`, and will
    raise an error in a future version of jax. `None` is only a tree-prefix of
    itself. To preserve the current behavior, you can ask `jax.tree.map` to
    treat `None` as a leaf value by writing:
    `jax.tree.map(lambda x, y: None if x is None else f(x, y), a, b, is_leaf=lambda x: x is None)`.

## jax 0.4.28 (May 9, 2024)

* Bug fixes
  * Reverted a change to `make_jaxpr` that was breaking Equinox (#21116).

* Deprecations & removals
  * The ``kind`` argument to {func}`jax.numpy.sort` and {func}`jax.numpy.argsort`
    is now removed. Use `stable=True` or `stable=False` instead.
  * Removed ``get_compute_capability`` from the ``jax.experimental.pallas.gpu``
    module. Use the ``compute_capability`` attribute of a GPU device, returned
    by {func}`jax.devices` or {func}`jax.local_devices`, instead.
  * The ``newshape`` argument to {func}`jax.numpy.reshape`is being deprecated
    and will soon be removed. Use `shape` instead.

* Changes
  * The minimum jaxlib version of this release is 0.4.27.

## jaxlib 0.4.28 (May 9, 2024)

* Bug fixes
  * Fixes a memory corruption bug in the type name of Array and JIT Python
    objects in Python 3.10 or earlier.
  * Fixed a warning `'+ptx84' is not a recognized feature for this target`
    under CUDA 12.4.
  * Fixed a slow compilation problem on CPU.

* Changes
  * The Windows build is now built with Clang instead of MSVC.


## jax 0.4.27 (May 7, 2024)

* New Functionality
  * Added {func}`jax.numpy.unstack` and {func}`jax.numpy.cumulative_sum`,
    following their addition in the array API 2023 standard, soon to be
    adopted by NumPy.
  * Added a new config option `jax_cpu_collectives_implementation` to select the
    implementation of cross-process collective operations used by the CPU backend.
    Choices available are `'none'`(default), `'gloo'` and `'mpi'` (requires jaxlib 0.4.26).
    If set to `'none'`, cross-process collective operations are disabled.

* Changes
  * {func}`jax.pure_callback`, {func}`jax.experimental.io_callback`
    and {func}`jax.debug.callback` now use {class}`jax.Array` instead
    of {class}`np.ndarray`. You can recover the old behavior by transforming
    the arguments via `jax.tree.map(np.asarray, args)` before passing them
    to the callback.
  * `complex_arr.astype(bool)` now follows the same semantics as NumPy, returning
    False where `complex_arr` is equal to `0 + 0j`, and True otherwise.
  * `core.Token` now is a non-trivial class which wraps a `jax.Array`. It could
    be created and threaded in and out of computations to build up dependency.
    The singleton object `core.token` has been removed, users now should create
    and use fresh `core.Token` objects instead.
  * On GPU, the Threefry PRNG implementation no longer lowers to a kernel call
    by default. This choice can improve runtime memory usage at a compile-time
    cost. Prior behavior, which produces a kernel call, can be recovered with
    `jax.config.update('jax_threefry_gpu_kernel_lowering', True)`. If the new
    default causes issues, please file a bug. Otherwise, we intend to remove
    this flag in a future release.

* Deprecations & Removals
  * Pallas now exclusively uses XLA for compiling kernels on GPU. The old
    lowering pass via Triton Python APIs has been removed and the
    `JAX_TRITON_COMPILE_VIA_XLA` environment variable no longer has any effect.
  * {func}`jax.numpy.clip` has a new argument signature: `a`, `a_min`, and
    `a_max` are deprecated in favor of `x` (positional only), `min`, and
    `max` ({jax-issue}`20550`).
  * The `device()` method of JAX arrays has been removed, after being deprecated
    since JAX v0.4.21. Use `arr.devices()` instead.
  * The `initial` argument to {func}`jax.nn.softmax` and {func}`jax.nn.log_softmax`
    is deprecated; empty inputs to softmax are now supported without setting this.
  * In {func}`jax.jit`, passing invalid `static_argnums` or `static_argnames`
    now leads to an error rather than a warning.
  * The minimum jaxlib version is now 0.4.23.
  * The {func}`jax.numpy.hypot` function now issues a deprecation warning when
    passing complex-valued inputs to it. This will raise an error when the
    deprecation is completed.
  * Scalar arguments to {func}`jax.numpy.nonzero`, {func}`jax.numpy.where`, and
    related functions now raise an error, following a similar change in NumPy.
  * The config option `jax_cpu_enable_gloo_collectives` is deprecated.
    Use `jax.config.update('jax_cpu_collectives_implementation', 'gloo')` instead.
  * The `jax.Array.device_buffer` and `jax.Array.device_buffers` methods have
    been removed after being deprecated in JAX v0.4.22. Instead use
    {attr}`jax.Array.addressable_shards` and {meth}`jax.Array.addressable_data`.
  * The `condition`, `x`, and `y` parameters of `jax.numpy.where` are now
    positional-only, following deprecation of the keywords in JAX v0.4.21.
  * Non-array arguments to functions in {mod}`jax.lax.linalg` now must be
    specified by keyword. Previously, this raised a DeprecationWarning.
  * Array-like arguments are now required in several {func}`jax.numpy` APIs,
    including {func}`~jax.numpy.apply_along_axis`,
    {func}`~jax.numpy.apply_over_axes`, {func}`~jax.numpy.inner`,
    {func}`~jax.numpy.outer`, {func}`~jax.numpy.cross`,
    {func}`~jax.numpy.kron`, and {func}`~jax.numpy.lexsort`.

* Bug fixes
  * {func}`jax.numpy.astype` will now always return a copy when `copy=True`.
    Previously, no copy would be made when the output array would have the same
    dtype as the input array. This may result in some increased memory usage.
    The default value is set to `copy=False` to preserve backwards compatibility.

## jaxlib 0.4.27 (May 7, 2024)

## jax 0.4.26 (April 3, 2024)

* New Functionality
  * Added {func}`jax.numpy.trapezoid`, following the addition of this function in
    NumPy 2.0.

* Changes
  * Complex-valued {func}`jax.numpy.geomspace` now chooses the logarithmic spiral
    branch consistent with that of NumPy 2.0.
  * The behavior of `lax.rng_bit_generator`, and in turn the `'rbg'`
    and `'unsafe_rbg'` PRNG implementations, under `jax.vmap` [has
    changed](https://github.com/jax-ml/jax/issues/19085) so that
    mapping over keys results in random generation only from the first
    key in the batch.
  * Docs now use `jax.random.key` for construction of PRNG key arrays
    rather than `jax.random.PRNGKey`.

* Deprecations & Removals
  * {func}`jax.tree_map` is deprecated; use `jax.tree.map` instead, or for backward
    compatibility with older JAX versions, use {func}`jax.tree_util.tree_map`.
  * {func}`jax.clear_backends` is deprecated as it does not necessarily do what
    its name suggests and can lead to unexpected consequences, e.g., it will not
    destroy existing backends and release corresponding owned resources. Use
    {func}`jax.clear_caches` if you only want to clean up compilation caches.
    For backward compatibility or you really need to switch/reinitialize the
    default backend, use {func}`jax.extend.backend.clear_backends`.
  * The `jax.experimental.maps` module and `jax.experimental.maps.xmap` are
    deprecated. Use `jax.experimental.shard_map` or `jax.vmap` with the
    `spmd_axis_name` argument for expressing SPMD device-parallel computations.
  * The `jax.experimental.host_callback` module is deprecated.
    Use instead the [new JAX external callbacks](https://docs.jax.dev/en/latest/notebooks/external_callbacks.html).
    Added `JAX_HOST_CALLBACK_LEGACY` flag to assist in the transition to the
    new callbacks. See {jax-issue}`#20385` for a discussion.
  * Passing arguments to {func}`jax.numpy.array_equal` and {func}`jax.numpy.array_equiv`
    that cannot be converted to a JAX array now results in an exception.
  * The deprecated flag `jax_parallel_functions_output_gda` has been removed.
    This flag was long deprecated and did nothing; its use was a no-op.
  * The previously-deprecated imports `jax.interpreters.ad.config` and
    `jax.interpreters.ad.source_info_util` have now been removed. Use `jax.config`
    and `jax.extend.source_info_util` instead.
  * JAX export does not support older serialization versions anymore. Version 9
    has been supported since October 27th, 2023 and has become the default
    since February 1, 2024.
    See [a description of the versions](https://github.com/jax-ml/jax/blob/main/jax/experimental/jax2tf/README.md#native-serialization-versions).
    This change could break clients that set a specific
    JAX serialization version lower than 9.

## jaxlib 0.4.26 (April 3, 2024)

* Changes
  * JAX now supports CUDA 12.1 or newer only. Support for CUDA 11.8 has been
    dropped.
  * JAX now supports NumPy 2.0.

## jax 0.4.25 (Feb 26, 2024)

* New Features
  * Added [CUDA Array
    Interface](https://numba.readthedocs.io/en/stable/cuda/cuda_array_interface.html)
    import support (requires jaxlib 0.4.24).
  * JAX arrays now support NumPy-style scalar boolean indexing, e.g. `x[True]` or `x[False]`.
  * Added {mod}`jax.tree` module, with a more convenient interface for referencing functions
    in {mod}`jax.tree_util`.
  * {func}`jax.tree.transpose` (i.e. {func}`jax.tree_util.tree_transpose`) now accepts
    `inner_treedef=None`, in which case the inner treedef will be automatically inferred.

* Changes
  * Pallas now uses XLA instead of the Triton Python APIs to compile Triton
    kernels. You can revert to the old behavior by setting the
    `JAX_TRITON_COMPILE_VIA_XLA` environment variable to `"0"`.
  * Several deprecated APIs in {mod}`jax.interpreters.xla` that were removed in v0.4.24
    have been re-added in v0.4.25, including `backend_specific_translations`,
    `translations`, `register_translation`, `xla_destructure`, `TranslationRule`,
    `TranslationContext`, and `XLAOp`. These are still considered deprecated, and
    will be removed again in the future when better replacements are available.
    Refer to {jax-issue}`#19816` for discussion.

* Deprecations & Removals
  * {func}`jax.numpy.linalg.solve` now shows a deprecation warning for batched 1D
    solves with `b.ndim > 1`. In the future these will be treated as batched 2D
    solves.
  * Conversion of a non-scalar array to a Python scalar now raises an error, regardless
    of the size of the array. Previously a deprecation warning was raised in the case of
    non-scalar arrays of size 1. This follows a similar deprecation in NumPy.
  * The previously deprecated configuration APIs have been removed
    following a standard 3 months deprecation cycle (see {ref}`api-compatibility`).
    These include
    * the `jax.config.config` object and
    * the `define_*_state` and `DEFINE_*` methods of {data}`jax.config`.
  * Importing the `jax.config` submodule via `import jax.config` is deprecated.
    To configure JAX use `import jax` and then reference the config object
    via `jax.config`.
  * The minimum jaxlib version is now 0.4.20.

## jaxlib 0.4.25 (Feb 26, 2024)

## jax 0.4.24 (Feb 6, 2024)

* Changes

  * JAX lowering to StableHLO does not depend on physical devices anymore.
    If your primitive wraps custom_partitioning or JAX callbacks in the lowering
    rule i.e. function passed to `rule` parameter of `mlir.register_lowering` then add your
    primitive to `jax._src.dispatch.prim_requires_devices_during_lowering` set.
    This is needed because custom_partitioning and JAX callbacks need physical
    devices to create `Sharding`s during lowering.
    This is a temporary state until we can create `Sharding`s without physical
    devices.
  * {func}`jax.numpy.argsort` and {func}`jax.numpy.sort` now support the `stable`
    and `descending` arguments.
  * Several changes to the handling of shape polymorphism (used in
    {mod}`jax.experimental.jax2tf` and {mod}`jax.experimental.export`):
    * cleaner pretty-printing of symbolic expressions ({jax-issue}`#19227`)
    * added the ability to specify symbolic constraints on the dimension variables.
      This makes shape polymorphism more expressive, and gives a way to workaround
      limitations in the reasoning about inequalities.
      See https://github.com/jax-ml/jax/blob/main/jax/experimental/jax2tf/README.md#user-specified-symbolic-constraints.
    * with the addition of symbolic constraints ({jax-issue}`#19235`) we now
      consider dimension variables from different scopes to be different, even
      if they have the same name. Symbolic expressions from different scopes
      cannot interact, e.g., in arithmetic operations.
      Scopes are introduced by {func}`jax.experimental.jax2tf.convert`,
      {func}`jax.experimental.export.symbolic_shape`, {func}`jax.experimental.export.symbolic_args_specs`.
      The scope of a symbolic expression `e` can be read with `e.scope` and passed
      into the above functions to direct them to construct symbolic expressions in
      a given scope.
      See https://github.com/jax-ml/jax/blob/main/jax/experimental/jax2tf/README.md#user-specified-symbolic-constraints.
    * simplified and faster equality comparisons, where we consider two symbolic dimensions
      to be equal if the normalized form of their difference reduces to 0
      ({jax-issue}`#19231`; note that this may result in user-visible behavior
        changes)
    * improved the error messages for inconclusive inequality comparisons
      ({jax-issue}`#19235`).
    * the `core.non_negative_dim` API (introduced recently)
      was deprecated and `core.max_dim` and `core.min_dim` were introduced
      ({jax-issue}`#18953`) to express `max` and `min` for symbolic dimensions.
      You can use `core.max_dim(d, 0)` instead of `core.non_negative_dim(d)`.
    * the `shape_poly.is_poly_dim` is deprecated in favor of `export.is_symbolic_dim`
      ({jax-issue}`#19282`).
    * the `export.args_specs` is deprecated in favor of `export.symbolic_args_specs
      ({jax-issue}`#19283`).
    * the `shape_poly.PolyShape` and `jax2tf.PolyShape` are deprecated, use
      strings for polymorphic shapes specifications ({jax-issue}`#19284`).
    * JAX default native serialization version is now 9. This is relevant
      for {mod}`jax.experimental.jax2tf` and {mod}`jax.experimental.export`.
      See [description of version numbers](https://github.com/jax-ml/jax/blob/main/jax/experimental/jax2tf/README.md#native-serialization-versions).
  * Refactored the API for `jax.experimental.export`. Instead of
    `from jax.experimental.export import export` you should use now
    `from jax.experimental import export`. The old way of importing will
    continue to work for a deprecation period of 3 months.
  * Added {func}`jax.scipy.stats.sem`.
  * {func}`jax.numpy.unique` with `return_inverse = True` returns inverse indices
    reshaped to the dimension of the input, following a similar change to
    {func}`numpy.unique` in NumPy 2.0.
  * {func}`jax.numpy.sign` now returns `x / abs(x)` for nonzero complex inputs. This is
    consistent with the behavior of {func}`numpy.sign` in NumPy version 2.0.
  * {func}`jax.scipy.special.logsumexp` with `return_sign=True` now uses the NumPy 2.0
    convention for the complex sign, `x / abs(x)`. This is consistent with the behavior
    of {func}`scipy.special.logsumexp` in SciPy v1.13.
  * JAX now supports the bool DLPack type for both import and export.
    Previously bool values could not be imported and were exported as integers.

* Deprecations & Removals
  * A number of previously deprecated functions have been removed, following a
    standard 3+ month deprecation cycle (see {ref}`api-compatibility`).
    This includes:
    * From {mod}`jax.core`: `TracerArrayConversionError`,
      `TracerIntegerConversionError`, `UnexpectedTracerError`,
      `as_hashable_function`, `collections`, `dtypes`, `lu`, `map`,
      `namedtuple`, `partial`, `pp`, `ref`, `safe_zip`, `safe_map`,
      `source_info_util`, `total_ordering`, `traceback_util`, `tuple_delete`,
      `tuple_insert`, and `zip`.
    * From {mod}`jax.lax`: `dtypes`, `itertools`, `naryop`, `naryop_dtype_rule`,
      `standard_abstract_eval`, `standard_naryop`, `standard_primitive`,
      `standard_unop`, `unop`, and `unop_dtype_rule`.
    * The `jax.linear_util` submodule and all its contents.
    * The `jax.prng` submodule and all its contents.
    * From {mod}`jax.random`: `PRNGKeyArray`, `KeyArray`, `default_prng_impl`,
      `threefry_2x32`, `threefry2x32_key`, `threefry2x32_p`, `rbg_key`, and
      `unsafe_rbg_key`.
    * From {mod}`jax.tree_util`: `register_keypaths`, `AttributeKeyPathEntry`, and
      `GetItemKeyPathEntry`.
    * from {mod}`jax.interpreters.xla`: `backend_specific_translations`, `translations`,
      `register_translation`, `xla_destructure`, `TranslationRule`, `TranslationContext`,
      `axis_groups`, `ShapedArray`, `ConcreteArray`, `AxisEnv`, `backend_compile`,
      and `XLAOp`.
    * from {mod}`jax.numpy`: `NINF`, `NZERO`, `PZERO`, `row_stack`, `issubsctype`,
      `trapz`, and `in1d`.
    * from {mod}`jax.scipy.linalg`: `tril` and `triu`.
  * The previously-deprecated method `PRNGKeyArray.unsafe_raw_array` has been
    removed. Use {func}`jax.random.key_data` instead.
  * `bool(empty_array)` now raises an error rather than returning `False`. This
    previously raised a deprecation warning, and follows a similar change in NumPy.
  * Support for the mhlo MLIR dialect has been deprecated. JAX no longer uses
    the mhlo dialect, in favor of stablehlo. APIs that refer to "mhlo" will be
    removed in the future. Use the "stablehlo" dialect instead.
  * {mod}`jax.random`: passing batched keys directly to random number generation functions,
    such as {func}`~jax.random.bits`, {func}`~jax.random.gamma`, and others, is deprecated
    and will emit a `FutureWarning`.  Use `jax.vmap` for explicit batching.
  * {func}`jax.lax.tie_in` is deprecated: it has been a no-op since JAX v0.2.0.

## jaxlib 0.4.24 (Feb 6, 2024)

* Changes

  * JAX now supports CUDA 12.3 and CUDA 11.8. Support for CUDA 12.2 has been
    dropped.
  * `cost_analysis` now works with cross-compiled `Compiled` objects (i.e. when
    using `.lower().compile()` with a topology object, e.g., to compile for
    Cloud TPU from a non-TPU computer).
  * Added [CUDA Array
    Interface](https://numba.readthedocs.io/en/stable/cuda/cuda_array_interface.html)
    import support (requires jax 0.4.25).

## jax 0.4.23 (Dec 13, 2023)

## jaxlib 0.4.23 (Dec 13, 2023)

* Fixed a bug that caused verbose logging from the GPU compiler during
  compilation.

## jax 0.4.22 (Dec 13, 2023)

* Deprecations
  * The `device_buffer` and `device_buffers` properties of JAX arrays are deprecated.
    Explicit buffers have been replaced by the more flexible array sharding interface,
    but the previous outputs can be recovered this way:
    * `arr.device_buffer` becomes `arr.addressable_data(0)`
    * `arr.device_buffers` becomes `[x.data for x in arr.addressable_shards]`

## jaxlib 0.4.22 (Dec 13, 2023)

## jax 0.4.21 (Dec 4 2023)

* New Features
  * Added {obj}`jax.nn.squareplus`.

* Changes
  * The minimum jaxlib version is now 0.4.19.
  * Released wheels are built now with clang instead of gcc.
  * Enforce that the device backend has not been initialized prior to calling `jax.distributed.initialize()`.
  * Automate arguments to `jax.distributed.initialize()` in cloud TPU environments.

* Deprecations
  * The previously-deprecated `sym_pos` argument has been removed from
    {func}`jax.scipy.linalg.solve`. Use `assume_a='pos'` instead.
  * Passing `None` to {func}`jax.array` or {func}`jax.asarray`, either directly or
    within a list or tuple, is deprecated and now raises a {obj}`FutureWarning`.
    It currently is converted to NaN, and in the future will raise a {obj}`TypeError`.
  * Passing the `condition`, `x`, and `y` parameters to `jax.numpy.where` by
    keyword arguments has been deprecated, to match `numpy.where`.
  * Passing arguments to {func}`jax.numpy.array_equal` and {func}`jax.numpy.array_equiv`
    that cannot be converted to a JAX array is deprecated and now raises a
    {obj}`DeprecationWaning`. Currently the functions return False, in the future this
    will raise an exception.
  * The `device()` method of JAX arrays is deprecated. Depending on the context, it may
    be replaced with one of the following:
    - {meth}`jax.Array.devices` returns the set of all devices used by the array.
    - {attr}`jax.Array.sharding` gives the sharding configuration used by the array.

## jaxlib 0.4.21 (Dec 4 2023)

* Changes
  * In preparation for adding distributed CPU support, JAX now treats CPU
    devices identically to GPU and TPU devices, that is:

    * `jax.devices()` includes all devices present in a distributed job, even
      those not local to the current process. `jax.local_devices()` still only
      includes devices local to the current process, so if the change to
      `jax.devices()` breaks you, you most likely want to use
      `jax.local_devices()` instead.
    * CPU devices now receive a globally unique ID number within a distributed
      job; previously CPU devices would receive a process-local ID number.
    * The `process_index` of each CPU device will now match any GPU or TPU
      devices within the same process; previously the `process_index` of a CPU
      device was always 0.

  * On NVIDIA GPU, JAX now prefers a Jacobi SVD solver for matrices up to
    1024x1024. The Jacobi solver appears faster than the non-Jacobi version.

* Bug fixes
  * Fixed error/hang when an array with non-finite values is passed to a
    non-symmetric eigendecomposition (#18226). Arrays with non-finite values now
    produce arrays full of NaNs as outputs.

## jax 0.4.20 (Nov 2, 2023)

## jaxlib 0.4.20 (Nov 2, 2023)

* Bug fixes
  * Fixed some type confusion between E4M3 and E5M2 float8 types.

## jax 0.4.19 (Oct 19, 2023)

* New Features
  * Added {obj}`jax.typing.DTypeLike`, which can be used to annotate objects that
    are convertible to JAX dtypes.
  * Added `jax.numpy.fill_diagonal`.

* Changes
  * JAX now requires SciPy 1.9 or newer.

* Bug fixes
  * Only process 0 in a multicontroller distributed JAX program will write
    persistent compilation cache entries. This fixes write contention if the
    cache is placed on a network file system such as GCS.
  * The version check for cusolver and cufft no longer considers the patch
    versions when determining if the installed version of these libraries is at
    least as new as the versions against which JAX was built.

## jaxlib 0.4.19 (Oct 19, 2023)

* Changes
  * jaxlib will now always prefer pip-installed NVIDIA CUDA libraries
    (nvidia-... packages) over any other CUDA installation if they are
    installed, including installations named in `LD_LIBRARY_PATH`. If this
    causes problems and the intent is to use a system-installed CUDA, the fix is
    to remove the pip installed CUDA library packages.

## jax 0.4.18 (Oct 6, 2023)

## jaxlib 0.4.18 (Oct 6, 2023)

* Changes
  * CUDA jaxlibs now depend on the user to install a compatible NCCL version.
    If using the recommended `cuda12_pip` installation, NCCL should be installed
    automatically. Currently, NCCL 2.16 or newer is required.
  * We now provide Linux aarch64 wheels, both with and without NVIDIA GPU
    support.
  * {meth}`jax.Array.item` now supports optional index arguments.

* Deprecations
  * A number of internal utilities and inadvertent exports in {mod}`jax.lax` have
    been deprecated, and will be removed in a future release.
    * `jax.lax.dtypes`: use `jax.dtypes` instead.
    * `jax.lax.itertools`: use `itertools` instead.
    * `naryop`, `naryop_dtype_rule`, `standard_abstract_eval`, `standard_naryop`,
      `standard_primitive`, `standard_unop`, `unop`, and `unop_dtype_rule` are
      internal utilities, now deprecated without replacement.

* Bug fixes
  * Fixed Cloud TPU regression where compilation would OOM due to smem.

## jax 0.4.17 (Oct 3, 2023)

* New features
  * Added new {func}`jax.numpy.bitwise_count` function, matching the API of the similar
    function recently added to NumPy.
* Deprecations
  * Removed the deprecated module `jax.abstract_arrays` and all its contents.
  * Named key constructors in {mod}`jax.random` are deprecated. Pass the `impl` argument
    to {func}`jax.random.PRNGKey` or {func}`jax.random.key` instead:
    * `random.threefry2x32_key(seed)` becomes `random.PRNGKey(seed, impl='threefry2x32')`
    * `random.rbg_key(seed)` becomes `random.PRNGKey(seed, impl='rbg')`
    * `random.unsafe_rbg_key(seed)` becomes `random.PRNGKey(seed, impl='unsafe_rbg')`
* Changes:
  * CUDA: JAX now verifies that the CUDA libraries it finds are at least as new
    as the CUDA libraries that JAX was built against. If older libraries are
    found, JAX raises an exception since that is preferable to mysterious
    failures and crashes.
  * Removed the "No GPU/TPU" found warning. Instead warn if, on Linux, an
    NVIDIA GPU or a Google TPU are found but not used and `--jax_platforms` was
    not specified.
  * {func}`jax.scipy.stats.mode` now returns a 0 count if the mode is taken
    across a size-0 axis, matching the behavior of `scipy.stats.mode` in SciPy
    1.11.
  * Most `jax.numpy` functions and attributes now have fully-defined type stubs.
    Previously many of these were treated as `Any` by static type checkers like
    `mypy` and `pytype`.

## jaxlib 0.4.17 (Oct 3, 2023)

* Changes:
  * Python 3.12 wheels were added in this release.
  * The CUDA 12 wheels now require CUDA 12.2 or newer and cuDNN 8.9.4 or newer.

* Bug fixes:
  * Fixed log spam from ABSL when the JAX CPU backend was initialized.

## jax 0.4.16 (Sept 18, 2023)

* Changes
  * Added {class}`jax.numpy.ufunc`, as well as {func}`jax.numpy.frompyfunc`, which can convert
    any scalar-valued function into a {func}`numpy.ufunc`-like object, with methods such as
    {meth}`~jax.numpy.ufunc.outer`, {meth}`~jax.numpy.ufunc.reduce`,
    {meth}`~jax.numpy.ufunc.accumulate`, {meth}`~jax.numpy.ufunc.at`, and
    {meth}`~jax.numpy.ufunc.reduceat` ({jax-issue}`#17054`).
  * Added {func}`jax.scipy.integrate.trapezoid`.
  * When not running under IPython: when an exception is raised, JAX now filters out the
    entirety of its internal frames from tracebacks. (Without the "unfiltered stack trace"
    that previously appeared.) This should produce much friendlier-looking tracebacks. See
    [here](https://github.com/jax-ml/jax/pull/16949) for an example.
    This behavior can be changed by setting `JAX_TRACEBACK_FILTERING=remove_frames` (for two
    separate unfiltered/filtered tracebacks, which was the old behavior) or
    `JAX_TRACEBACK_FILTERING=off` (for one unfiltered traceback).
  * jax2tf default serialization version is now 7, which introduces new shape
    [safety assertions](https://github.com/jax-ml/jax/blob/main/jax/experimental/jax2tf/README.md#errors-in-presence-of-shape-polymorphism).
  * Devices passed to `jax.sharding.Mesh` should be hashable. This specifically
    applies to mock devices or user created devices. `jax.devices()` are
    already hashable.

* Breaking changes:
  * jax2tf now uses native serialization by default. See
    the [jax2tf documentation](https://github.com/jax-ml/jax/blob/main/jax/experimental/jax2tf/README.md)
    for details and for mechanisms to override the default.
  * The option `--jax_coordination_service` has been removed. It is now always
    `True`.
  * `jax.jaxpr_util` has been removed from the public JAX namespace.
  * `JAX_USE_PJRT_C_API_ON_TPU` no longer has an effect (i.e. it always defaults to true).
  * The backwards compatibility flag `--jax_host_callback_ad_transforms`
    introduced in December 2021, has been removed.

* Deprecations:
  * Several `jax.numpy` APIs have been deprecated following
    [NumPy NEP-52](https://numpy.org/neps/nep-0052-python-api-cleanup.html):
    * `jax.numpy.NINF` has been deprecated. Use `-jax.numpy.inf` instead.
    * `jax.numpy.PZERO` has been deprecated. Use `0.0` instead.
    * `jax.numpy.NZERO` has been deprecated. Use `-0.0` instead.
    * `jax.numpy.issubsctype(x, t)` has been deprecated. Use `jax.numpy.issubdtype(x.dtype, t)`.
    * `jax.numpy.row_stack` has been deprecated. Use `jax.numpy.vstack` instead.
    * `jax.numpy.in1d` has been deprecated. Use `jax.numpy.isin` instead.
    * `jax.numpy.trapz` has been deprecated. Use `jax.scipy.integrate.trapezoid` instead.
  * `jax.scipy.linalg.tril` and `jax.scipy.linalg.triu` have been deprecated,
    following SciPy. Use `jax.numpy.tril` and `jax.numpy.triu` instead.
  * `jax.lax.prod` has been removed after being deprecated in JAX v0.4.11.
    Use the built-in `math.prod` instead.
  * A number of exports from `jax.interpreters.xla` related to defining
    HLO lowering rules for custom JAX primitives have been deprecated. Custom
    primitives should be defined using the StableHLO lowering utilities in
    `jax.interpreters.mlir` instead.
  * The following previously-deprecated functions have been removed after a
    three-month deprecation period:
    * `jax.abstract_arrays.ShapedArray`: use `jax.core.ShapedArray`.
    * `jax.abstract_arrays.raise_to_shaped`: use `jax.core.raise_to_shaped`.
    * `jax.numpy.alltrue`: use `jax.numpy.all`.
    * `jax.numpy.sometrue`: use `jax.numpy.any`.
    * `jax.numpy.product`: use `jax.numpy.prod`.
    * `jax.numpy.cumproduct`: use `jax.numpy.cumprod`.

* Deprecations/removals:
  * The internal submodule `jax.prng` is now deprecated. Its contents are available at
    {mod}`jax.extend.random`.
  * The internal submodule path `jax.linear_util` has been deprecated. Use
    {mod}`jax.extend.linear_util` instead (Part of {ref}`jax-extend-jep`)
  * `jax.random.PRNGKeyArray` and `jax.random.KeyArray` are deprecated.  Use {class}`jax.Array`
    for type annotations, and `jax.dtypes.issubdtype(arr.dtype, jax.dtypes.prng_key)` for
    runtime detection of typed prng keys.
  * The method `PRNGKeyArray.unsafe_raw_array` is deprecated. Use
    {func}`jax.random.key_data` instead.
  * `jax.experimental.pjit.with_sharding_constraint` is deprecated. Use
    `jax.lax.with_sharding_constraint` instead.
  * The internal utilities `jax.core.is_opaque_dtype` and `jax.core.has_opaque_dtype`
    have been removed. Opaque dtypes have been renamed to Extended dtypes; use
    `jnp.issubdtype(dtype, jax.dtypes.extended)` instead (available since jax v0.4.14).
  * The utility `jax.interpreters.xla.register_collective_primitive` has been
    removed. This utility did nothing useful in recent JAX releases and calls
    to it can be safely removed.
  * The internal submodule path `jax.linear_util` has been deprecated. Use
    {mod}`jax.extend.linear_util` instead (Part of {ref}`jax-extend-jep`)

## jaxlib 0.4.16 (Sept 18, 2023)

* Changes:
  * Sparse CSR matrix multiplications via the experimental jax sparse APIs
    no longer uses a deterministic algorithm on NVIDIA GPUs. This change was
    made to improve compatibility with CUDA 12.2.1.

* Bug fixes:
  * Fixed a crash on Windows due to a fatal LLVM error related to out-of-order
    sections and IMAGE_REL_AMD64_ADDR32NB relocations
    (https://github.com/openxla/xla/commit/cb732a921f0c4184995cbed82394931011d12bd4).

## jax 0.4.14 (July 27, 2023)

* Changes
  * `jax.jit` takes `donate_argnames` as an argument. It's semantics are similar
    to `static_argnames`.
    If neither donate_argnums nor donate_argnames is provided, no
    arguments are donated. If donate_argnums is not provided but
    donate_argnames is, or vice versa, JAX uses
    `inspect.signature(fun)` to find any positional arguments that
    correspond to donate_argnames (or vice versa). If both donate_argnums and donate_argnames are provided, inspect.signature is not used, and only actual
    parameters listed in either donate_argnums or donate_argnames will
    be donated.
  * {func}`jax.random.gamma` has been re-factored to a more efficient algorithm
    with more robust endpoint behavior ({jax-issue}`#16779`). This means that the
    sequence of values returned for a given `key` will change between JAX v0.4.13
    and v0.4.14 for `gamma` and related samplers (including {func}`jax.random.ball`,
    {func}`jax.random.beta`, {func}`jax.random.chisquare`, {func}`jax.random.dirichlet`,
    {func}`jax.random.generalized_normal`, {func}`jax.random.loggamma`, {func}`jax.random.t`).

* Deletions
  * `in_axis_resources` and `out_axis_resources` have been deleted from pjit since
    it has been more than 3 months since their deprecation. Please use
    `in_shardings` and `out_shardings` as the replacement.
    This is a safe and trivial name replacement. It does not change any of the
    current pjit semantics and doesn't break any code.
    You can still pass in `PartitionSpecs` to in_shardings and out_shardings.


* Deprecations
  * Python 3.8 support has been dropped as per
    https://docs.jax.dev/en/latest/deprecation.html
  * JAX now requires NumPy 1.22 or newer as per
    https://docs.jax.dev/en/latest/deprecation.html
  * Passing optional arguments to {attr}`jax.numpy.ndarray.at` by position is
    no longer supported, after being deprecated in JAX version 0.4.7.
    For example, instead of `x.at[i].get(True)`, use `x.at[i].get(indices_are_sorted=True)`
  * The following `jax.Array` methods have been removed, after being deprecated
    in JAX v0.4.5:
    * `jax.Array.broadcast`: use {func}`jax.lax.broadcast` instead.
    * `jax.Array.broadcast_in_dim`: use {func}`jax.lax.broadcast_in_dim` instead.
    * `jax.Array.split`: use {func}`jax.numpy.split` instead.
  * The following APIs have been removed after previous deprecation:
    * `jax.ad`: use {mod}`jax.interpreters.ad`.
    * `jax.curry`: use ``curry = lambda f: partial(partial, f)``.
    * `jax.partial_eval`: use {mod}`jax.interpreters.partial_eval`.
    * `jax.pxla`: use {mod}`jax.interpreters.pxla`.
    * `jax.xla`: use {mod}`jax.interpreters.xla`.
    * `jax.ShapedArray`: use {class}`jax.core.ShapedArray`.
    * `jax.interpreters.pxla.device_put`: use {func}`jax.device_put`.
    * `jax.interpreters.pxla.make_sharded_device_array`: use {func}`jax.make_array_from_single_device_arrays`.
    * `jax.interpreters.pxla.ShardedDeviceArray`: use {class}`jax.Array`.
    * `jax.numpy.DeviceArray`: use {class}`jax.Array`.
    * `jax.stages.Compiled.compiler_ir`: use {func}`jax.stages.Compiled.as_text`.

* Breaking changes
  * JAX now requires ml_dtypes version 0.2.0 or newer.
  * To fix a corner case, calls to {func}`jax.lax.cond` with five
    arguments will always resolve to the "common operands" `cond`
    behavior (as documented) if the second and third arguments are
    callable, even if other operands are callable as well. See
    [#16413](https://github.com/jax-ml/jax/issues/16413).
  * The deprecated config options `jax_array` and `jax_jit_pjit_api_merge`,
    which did nothing, have been removed. These options have been true by
    default for many releases.

* New features
  * JAX now supports a configuration flag --jax_serialization_version
    and a JAX_SERIALIZATION_VERSION environment variable to control the
    serialization version ({jax-issue}`#16746`).
  * jax2tf in presence of shape polymorphism now generates code that checks
    certain shape constraints, if the serialization version is at least 7.
    See https://github.com/jax-ml/jax/blob/main/jax/experimental/jax2tf/README.md#errors-in-presence-of-shape-polymorphism.

## jaxlib 0.4.14 (July 27, 2023)

* Deprecations
  * Python 3.8 support has been dropped as per
      https://docs.jax.dev/en/latest/deprecation.html

## jax 0.4.13 (June 22, 2023)

* Changes
  * `jax.jit` now allows `None` to be passed to `in_shardings` and
    `out_shardings`. The semantics are as follows:
      * For in_shardings, JAX will mark is as replicated but this behavior
        can change in the future.
      * For out_shardings, we will rely on the XLA GSPMD partitioner to
        determine the output shardings.
  * `jax.experimental.pjit.pjit` also allows `None` to be passed to
    `in_shardings` and `out_shardings`. The semantics are as follows:
    * If the mesh context manager is *not* provided, JAX has the freedom to
      choose whatever sharding it wants.
      * For in_shardings, JAX will mark is as replicated but this behavior
        can change in the future.
      * For out_shardings, we will rely on the XLA GSPMD partitioner to
        determine the output shardings.
    * If the mesh context manager is provided, None will imply that the value
      will be replicated on all devices of the mesh.
  * Executable.cost_analysis() works on Cloud TPU
  * Added a warning if a non-allowlisted `jaxlib` plugin is in use.
  * Added `jax.tree_util.tree_leaves_with_path`.
  * `None` is not a valid input to
    `jax.experimental.multihost_utils.host_local_array_to_global_array` or
    `jax.experimental.multihost_utils.global_array_to_host_local_array`.
    Please use `jax.sharding.PartitionSpec()` if you wanted to replicate your
    input.

* Bug fixes
  * Fixed incorrect wheel name in CUDA 12 releases (#16362); the correct wheel
    is named `cudnn89` instead of `cudnn88`.

* Deprecations
  * The `native_serialization_strict_checks` parameter to
    {func}`jax.experimental.jax2tf.convert` is deprecated in favor of the
    new `native_serializaation_disabled_checks` ({jax-issue}`#16347`).

## jaxlib 0.4.13 (June 22, 2023)

* Changes
  * Added Windows CPU-only wheels to the `jaxlib` Pypi release.

* Bug fixes
  * `__cuda_array_interface__` was broken in previous jaxlib versions and is now
    fixed ({jax-issue}`16440`).
  * Concurrent CUDA kernel tracing is now enabled by default on NVIDIA GPUs.

## jax 0.4.12 (June 8, 2023)

* Changes
  * Added {class}`scipy.spatial.transform.Rotation` and {class}`scipy.spatial.transform.Slerp`

* Deprecations
  * `jax.abstract_arrays` and its contents are now deprecated. See related
    functionality in {mod}`jax.core`.
  * `jax.numpy.alltrue`: use `jax.numpy.all`. This follows the deprecation
    of `numpy.alltrue` in NumPy version 1.25.0.
  * `jax.numpy.sometrue`: use `jax.numpy.any`. This follows the deprecation
    of `numpy.sometrue` in NumPy version 1.25.0.
  * `jax.numpy.product`: use `jax.numpy.prod`. This follows the deprecation
    of `numpy.product` in NumPy version 1.25.0.
  * `jax.numpy.cumproduct`: use `jax.numpy.cumprod`. This follows the deprecation
    of `numpy.cumproduct` in NumPy version 1.25.0.
  * `jax.sharding.OpShardingSharding` has been removed since it has been 3
    months since it was deprecated.

## jaxlib 0.4.12 (June 8, 2023)

* Changes
  * Includes PTX/SASS for Hopper (SM version 9.0+) GPUs. Previous
    versions of jaxlib should work on Hopper but would have a long
    JIT-compilation delay the first time a JAX operation was executed.

* Bug fixes
  * Fixes incorrect source line information in JAX-generated Python tracebacks
    under Python 3.11.
  * Fixes crash when printing local variables of frames in JAX-generated Python
    tracebacks (#16027).

## jax 0.4.11 (May 31, 2023)

* Deprecations
  * The following APIs have been removed after a 3 month deprecation period, in
    accordance with the {ref}`api-compatibility` policy:
    * `jax.experimental.PartitionSpec`: use `jax.sharding.PartitionSpec`.
    * `jax.experimental.maps.Mesh`: use `jax.sharding.Mesh`
    * `jax.experimental.pjit.NamedSharding`: use `jax.sharding.NamedSharding`.
    * `jax.experimental.pjit.PartitionSpec`: use `jax.sharding.PartitionSpec`.
    * `jax.experimental.pjit.FROM_GDA`. Instead pass sharded `jax.Array` objects
      as input and remove the optional `in_shardings` argument to `pjit`.
    * `jax.interpreters.pxla.PartitionSpec`: use `jax.sharding.PartitionSpec`.
    * `jax.interpreters.pxla.Mesh`: use `jax.sharding.Mesh`
    * `jax.interpreters.xla.Buffer`: use `jax.Array`.
    * `jax.interpreters.xla.Device`: use `jax.Device`.
    * `jax.interpreters.xla.DeviceArray`: use `jax.Array`.
    * `jax.interpreters.xla.device_put`: use `jax.device_put`.
    * `jax.interpreters.xla.xla_call_p`: use `jax.experimental.pjit.pjit_p`.
    * `axis_resources` argument of `with_sharding_constraint` is removed. Please
      use `shardings` instead.


## jaxlib 0.4.11 (May 31, 2023)

* Changes
  * Added `memory_stats()` method to `Device`s. If supported, this returns a
    dict of string stat names with int values, e.g. `"bytes_in_use"`, or None if
    the platform doesn't support memory statistics. The exact stats returned may
    vary across platforms. Currently only implemented on Cloud TPU.
  * Re-added support for the Python buffer protocol (`memoryview`) on CPU
    devices.

## jax 0.4.10 (May 11, 2023)

## jaxlib 0.4.10 (May 11, 2023)

* Changes
  * Fixed `'apple-m1' is not a recognized processor for this target (ignoring
    processor)` issue that prevented previous release from running on Mac M1.

## jax 0.4.9 (May 9, 2023)

* Changes
  * The flags experimental_cpp_jit, experimental_cpp_pjit and
    experimental_cpp_pmap have been removed.
    They are now always on.
  * Accuracy of singular value decomposition (SVD) on TPU has been improved
    (requires jaxlib 0.4.9).

* Deprecations
  * `jax.experimental.gda_serialization` is deprecated and has been renamed to
    `jax.experimental.array_serialization`.
    Please change your imports to use `jax.experimental.array_serialization`.
  * The `in_axis_resources` and `out_axis_resources` arguments of pjit have been
    deprecated. Please use `in_shardings` and `out_shardings` respectively.
  * The function `jax.numpy.msort` has been removed. It has been deprecated since
    JAX v0.4.1. Use `jnp.sort(a, axis=0)` instead.
  * `in_parts` and `out_parts` arguments have been removed from `jax.xla_computation`
    since they were only used with sharded_jit and sharded_jit is long gone.
  * `instantiate_const_outputs` argument has been removed from `jax.xla_computation`
    since it has been unused for a very long time.

## jaxlib 0.4.9 (May 9, 2023)

## jax 0.4.8 (March 29, 2023)

* Breaking changes
  * A major component of the Cloud TPU runtime has been upgraded. This enables
    the following new features on Cloud TPU:
    * {func}`jax.debug.print`, {func}`jax.debug.callback`, and
      {func}`jax.debug.breakpoint()` now work on Cloud TPU
    * Automatic TPU memory defragmentation

    {func}`jax.experimental.host_callback` is no longer supported on Cloud TPU
    with the new runtime component. Please file an issue on the [JAX issue
    tracker](https://github.com/jax-ml/jax/issues) if the new `jax.debug` APIs
    are insufficient for your use case.

    The old runtime component will be available for at least the next three
    months by setting the environment variable
    `JAX_USE_PJRT_C_API_ON_TPU=false`. If you find you need to disable the new
    runtime for any reason, please let us know on the [JAX issue
    tracker](https://github.com/jax-ml/jax/issues).

* Changes
  * The minimum jaxlib version has been bumped from 0.4.6 to 0.4.7.

* Deprecations
  * CUDA 11.4 support has been dropped. JAX GPU wheels only support
    CUDA 11.8 and CUDA 12. Older CUDA versions may work if jaxlib is built
    from source.
  * `global_arg_shapes` argument of pmap only worked with sharded_jit and has
    been removed from pmap. Please migrate to pjit and remove global_arg_shapes
    from pmap.

## jax 0.4.7 (March 27, 2023)

* Changes
  * As per https://docs.jax.dev/en/latest/jax_array_migration.html#jax-array-migration
    `jax.config.jax_array` cannot be disabled anymore.
  * `jax.config.jax_jit_pjit_api_merge` cannot be disabled anymore.
  * {func}`jax.experimental.jax2tf.convert` now supports the `native_serialization`
    parameter to use JAX's native lowering to StableHLO to obtain a
    StableHLO module for the entire JAX function instead of lowering each JAX
    primitive to a TensorFlow op. This simplifies the internals and increases
    the confidence that what you serialize matches the JAX native semantics.
    See [documentation](https://github.com/jax-ml/jax/blob/main/jax/experimental/jax2tf/README.md).
    As part of this change the config flag `--jax2tf_default_experimental_native_lowering`
    has been renamed to `--jax2tf_native_serialization`.
  * JAX now depends on `ml_dtypes`, which contains definitions of NumPy types
    like bfloat16. These definitions were previously internal to JAX, but have
    been split into a separate package to facilitate sharing them with other
    projects.
  * JAX now requires NumPy 1.21 or newer and SciPy 1.7 or newer.

* Deprecations
  * The type `jax.numpy.DeviceArray` is deprecated. Use `jax.Array` instead,
    for which it is an alias.
  * The type `jax.interpreters.pxla.ShardedDeviceArray` is deprecated. Use
    `jax.Array` instead.
  * Passing additional arguments to {attr}`jax.numpy.ndarray.at` by position is deprecated.
    For example, instead of `x.at[i].get(True)`, use `x.at[i].get(indices_are_sorted=True)`
  * `jax.interpreters.xla.device_put` is deprecated. Please use `jax.device_put`.
  * `jax.interpreters.pxla.device_put` is deprecated. Please use `jax.device_put`.
  * `jax.experimental.pjit.FROM_GDA` is deprecated. Please pass in sharded
    jax.Arrays as input and remove the `in_shardings` argument to pjit since
    it is optional.

## jaxlib 0.4.7 (March 27, 2023)

Changes:
  * jaxlib now depends on `ml_dtypes`, which contains definitions of NumPy types
    like bfloat16. These definitions were previously internal to JAX, but have
    been split into a separate package to facilitate sharing them with other
    projects.

## jax 0.4.6 (Mar 9, 2023)

* Changes
  * `jax.tree_util` now contain a set of APIs that allow user to define keys for their
    custom pytree node. This includes:
    * `tree_flatten_with_path` that flattens a tree and return not only each leaf but
      also their key paths.
    * `tree_map_with_path` that can map a function that takes the key path as an argument.
    * `register_pytree_with_keys` to register how the key path and leaves should looks
      like in a custom pytree node.
    * `keystr` that pretty-prints a key path.

  * {func}`jax2tf.call_tf` has a new parameter `output_shape_dtype` (default `None`)
    that can be used to declare the output shape and type of the result. This enables
    {func}`jax2tf.call_tf` to work in the presence of shape polymorphism. ({jax-issue}`#14734`).

* Deprecations
  * The old key-path APIs in `jax.tree_util` are deprecated and will be removed 3 months
    from Mar 10 2023:
    * `register_keypaths`: use {func}`jax.tree_util.register_pytree_with_keys` instead.
    * `AttributeKeyPathEntry` : use `GetAttrKey` instead.
    * `GetitemKeyPathEntry` : use `SequenceKey` or `DictKey` instead.

## jaxlib 0.4.6 (Mar 9, 2023)

## jax 0.4.5 (Mar 2, 2023)

* Deprecations
  * `jax.sharding.OpShardingSharding` has been renamed to `jax.sharding.GSPMDSharding`.
    `jax.sharding.OpShardingSharding` will be removed in 3 months from Feb 17, 2023.
  * The following `jax.Array` methods are deprecated and will be removed 3 months from
    Feb 23 2023:
    * `jax.Array.broadcast`: use {func}`jax.lax.broadcast` instead.
    * `jax.Array.broadcast_in_dim`: use {func}`jax.lax.broadcast_in_dim` instead.
    * `jax.Array.split`: use {func}`jax.numpy.split` instead.

## jax 0.4.4 (Feb 16, 2023)

* Changes
  * The implementation of `jit` and `pjit` has been merged. Merging jit and pjit
    changes the internals of JAX without affecting the public API of JAX.
    Before, `jit` was a final style primitive. Final style means that the creation
    of jaxpr was delayed as much as possible and transformations were stacked
    on top of each other. With the `jit`-`pjit` implementation merge, `jit`
    becomes an initial style primitive which means that we trace to jaxpr
    as early as possible. For more information see
    [this section in autodidax](https://docs.jax.dev/en/latest/autodidax.html#on-the-fly-final-style-and-staged-initial-style-processing).
    Moving to initial style should simplify JAX's internals and make
    development of features like dynamic shapes, etc easier.
    You can disable it only via the environment variable i.e.
    `os.environ['JAX_JIT_PJIT_API_MERGE'] = '0'`.
    The merge must be disabled via an environment variable since it affects JAX
    at import time so it needs to be disabled before jax is imported.
  * `axis_resources` argument of `with_sharding_constraint` is deprecated.
    Please use `shardings` instead. There is no change needed if you were using
    `axis_resources` as an arg. If you were using it as a kwarg, then please
    use `shardings` instead. `axis_resources` will be removed after 3 months
    from Feb 13, 2023.
  * added the {mod}`jax.typing` module, with tools for type annotations of JAX
    functions.
  * The following names have been deprecated:
    * `jax.xla.Device` and `jax.interpreters.xla.Device`: use `jax.Device`.
    * `jax.experimental.maps.Mesh`. Use `jax.sharding.Mesh`
    instead.
    * `jax.experimental.pjit.NamedSharding`: use `jax.sharding.NamedSharding`.
    * `jax.experimental.pjit.PartitionSpec`: use `jax.sharding.PartitionSpec`.
    * `jax.interpreters.pxla.Mesh`: use `jax.sharding.Mesh`.
    * `jax.interpreters.pxla.PartitionSpec`: use `jax.sharding.PartitionSpec`.
* Breaking Changes
  * the `initial` argument to reduction functions like {func}`jax.numpy.sum`
    is now required to be a scalar, consistent with the corresponding NumPy API.
    The previous behavior of broadcasting the output against non-scalar `initial`
    values was an unintentional implementation detail ({jax-issue}`#14446`).

## jaxlib 0.4.4 (Feb 16, 2023)
  * Breaking changes
    * Support for NVIDIA Kepler series GPUs has been removed from the default
      `jaxlib` builds. If Kepler support is needed, it is still possible to
      build `jaxlib` from source with Kepler support (via the
      `--cuda_compute_capabilities=sm_35` option to `build.py`), however note
      that CUDA 12 has completely dropped support for Kepler GPUs.

## jax 0.4.3 (Feb 8, 2023)
  * Breaking changes
    * Deleted {func}`jax.scipy.linalg.polar_unitary`, which was a deprecated JAX
      extension to the scipy API. Use {func}`jax.scipy.linalg.polar` instead.

  * Changes
    * Added {func}`jax.scipy.stats.rankdata`.

## jaxlib 0.4.3 (Feb 8, 2023)
  * `jax.Array` now has the non-blocking `is_ready()` method, which returns `True`
    if the array is ready (see also {func}`jax.block_until_ready`).

## jax 0.4.2 (Jan 24, 2023)

* Breaking changes
  * Deleted `jax.experimental.callback`
  * Operations with dimensions in presence of jax2tf shape polymorphism have
    been generalized to work in more scenarios, by converting the symbolic
    dimension to JAX arrays. Operations involving symbolic dimensions and
    `np.ndarray` now can raise errors when the result is used as a shape value
    ({jax-issue}`#14106`).
  * jaxpr objects now raise an error on attribute setting in order to avoid
    problematic mutations ({jax-issue}`14102`)

* Changes
  * {func}`jax2tf.call_tf` has a new parameter `has_side_effects` (default `True`)
    that can be used to declare whether an instance can be removed or replicated
    by JAX optimizations such as dead-code elimination ({jax-issue}`#13980`).
  * Added more support for floordiv and mod for jax2tf shape polymorphism. Previously,
    certain division operations resulted in errors in presence of symbolic dimensions
    ({jax-issue}`#14108`).

## jaxlib 0.4.2 (Jan 24, 2023)

* Changes
  * Set JAX_USE_PJRT_C_API_ON_TPU=1 to enable new Cloud TPU runtime, featuring
    automatic device memory defragmentation.

## jax 0.4.1 (Dec 13, 2022)

* Changes
  * Support for Python 3.7 has been dropped, in accordance with JAX's
    {ref}`version-support-policy`.
  * We introduce `jax.Array` which is a unified array type that subsumes
    `DeviceArray`, `ShardedDeviceArray`, and `GlobalDeviceArray` types in JAX.
    The `jax.Array` type helps make parallelism a core feature of JAX,
    simplifies and unifies JAX internals, and allows us to unify `jit` and
    `pjit`.  `jax.Array` has been enabled by default in JAX 0.4 and makes some
    breaking change to the `pjit` API.  The [jax.Array migration
    guide](https://docs.jax.dev/en/latest/jax_array_migration.html) can
    help you migrate your codebase to `jax.Array`. You can also look at the
    [Distributed arrays and automatic parallelization](https://docs.jax.dev/en/latest/parallel.html)
    tutorial to understand the new concepts.
  * `PartitionSpec` and `Mesh` are now out of experimental. The new API endpoints
    are `jax.sharding.PartitionSpec` and `jax.sharding.Mesh`.
    `jax.experimental.maps.Mesh` and `jax.experimental.PartitionSpec` are
    deprecated and will be removed in 3 months.
  * `with_sharding_constraint`s new public endpoint is
    `jax.lax.with_sharding_constraint`.
  * If using ABSL flags together with `jax.config`, the ABSL flag values are no
    longer read or written after the JAX configuration options are initially
    populated from the ABSL flags. This change improves performance of reading
    `jax.config` options, which are used pervasively in JAX.
  * The jax2tf.call_tf function now uses for TF lowering the first TF
    device of the same platform as used by the embedding JAX computation.
    Before, it was using the 0th device for the JAX-default backend.
  * A number of `jax.numpy` functions now have their arguments marked as
    positional-only, matching NumPy.
  * `jnp.msort` is now deprecated, following the deprecation of `np.msort` in numpy 1.24.
    It will be removed in a future release, in accordance with the {ref}`api-compatibility`
    policy. It can be replaced with `jnp.sort(a, axis=0)`.

## jaxlib 0.4.1 (Dec 13, 2022)

* Changes
  * Support for Python 3.7 has been dropped, in accordance with JAX's
    {ref}`version-support-policy`.
  * The behavior of `XLA_PYTHON_CLIENT_MEM_FRACTION=.XX` has been changed to allocate XX% of
    the total GPU memory instead of the previous behavior of using currently available GPU memory
    to calculate preallocation. Please refer to
    [GPU memory allocation](https://docs.jax.dev/en/latest/gpu_memory_allocation.html) for
    more details.
  * The deprecated method `.block_host_until_ready()` has been removed. Use
    `.block_until_ready()` instead.

## jax 0.4.0 (Dec 12, 2022)

* The release was yanked.

## jaxlib 0.4.0 (Dec 12, 2022)

* The release was yanked.

## jax 0.3.25 (Nov 15, 2022)
* Changes
  * {func}`jax.numpy.linalg.pinv` now supports the `hermitian` option.
  * {func}`jax.scipy.linalg.hessenberg` is now supported on CPU only. Requires
    jaxlib > 0.3.24.
  * New functions {func}`jax.lax.linalg.hessenberg`,
    {func}`jax.lax.linalg.tridiagonal`, and
    {func}`jax.lax.linalg.householder_product` were added. Householder reduction
    is currently CPU-only and tridiagonal reductions are supported on CPU and
    GPU only.
  * The gradients of `svd` and `jax.numpy.linalg.pinv` are now computed more
    economically for non-square matrices.
* Breaking Changes
  * Deleted the `jax_experimental_name_stack` config option.
  * Convert a string `axis_names` arguments to the
    {class}`jax.experimental.maps.Mesh` constructor into a singleton tuple
    instead of unpacking the string into a sequence of character axis names.

## jaxlib 0.3.25 (Nov 15, 2022)
* Changes
  * Added support for tridiagonal reductions on CPU and GPU.
  * Added support for upper Hessenberg reductions on CPU.
* Bugs
  * Fixed a bug that meant that frames in tracebacks captured by JAX were
    incorrectly mapped to source lines under Python 3.10+

## jax 0.3.24 (Nov 4, 2022)
* Changes
  * JAX should be faster to import. We now import scipy lazily, which accounted
    for a significant fraction of JAX's import time.
  * Setting the env var `JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=$N` can be
    used to limit the number of cache entries written to the persistent cache.
    By default, computations that take 1 second or more to compile will be
    cached.
    * Added {func}`jax.scipy.stats.mode`.
  * The default device order used by `pmap` on TPU if no order is specified now
    matches `jax.devices()` for single-process jobs. Previously the
    two orderings differed, which could lead to unnecessary copies or
    out-of-memory errors. Requiring the orderings to agree simplifies matters.
* Breaking Changes
    * {func}`jax.numpy.gradient` now behaves like most other functions in {mod}`jax.numpy`,
      and forbids passing lists or tuples in place of arrays ({jax-issue}`#12958`)
    * Functions in {mod}`jax.numpy.linalg` and {mod}`jax.numpy.fft` now uniformly
      require inputs to be array-like: i.e. lists and tuples cannot be used in place
      of arrays. Part of {jax-issue}`#7737`.
* Deprecations
  * `jax.sharding.MeshPspecSharding` has been renamed to `jax.sharding.NamedSharding`.
    `jax.sharding.MeshPspecSharding` name will be removed in 3 months.

## jaxlib 0.3.24 (Nov 4, 2022)
* Changes
  * Buffer donation now works on CPU. This may break code that marked buffers
    for donation on CPU but relied on donation not being implemented.

## jax 0.3.23 (Oct 12, 2022)
* Changes
  * Update Colab TPU driver version for new jaxlib release.

## jax 0.3.22 (Oct 11, 2022)
* Changes
  * Add `JAX_PLATFORMS=tpu,cpu` as default setting in TPU initialization,
  so JAX will raise an error if TPU cannot be initialized instead of falling
  back to CPU. Set `JAX_PLATFORMS=''` to override this behavior and automatically
  choose an available backend (the original default), or set `JAX_PLATFORMS=cpu`
  to always use CPU regardless of if the TPU is available.
* Deprecations
  * Several test utilities deprecated in JAX v0.3.8 are now removed from
    {mod}`jax.test_util`.

## jaxlib 0.3.22 (Oct 11, 2022)

## jax 0.3.21 (Sep 30, 2022)
* [GitHub commits](https://github.com/jax-ml/jax/compare/jax-v0.3.20...jax-v0.3.21).
* Changes
  * The persistent compilation cache will now warn instead of raising an
    exception on error ({jax-issue}`#12582`), so program execution can continue
    if something goes wrong with the cache. Set
    `JAX_RAISE_PERSISTENT_CACHE_ERRORS=true` to revert this behavior.

## jax 0.3.20 (Sep 28, 2022)
* Bug fixes:
  * Adds missing `.pyi` files that were missing from the previous release ({jax-issue}`#12536`).
  * Fixes an incompatibility between `jax` 0.3.19 and the libtpu version it pinned ({jax-issue}`#12550`). Requires jaxlib 0.3.20.
  * Fix incorrect `pip` url in `setup.py` comment ({jax-issue}`#12528`).

## jaxlib 0.3.20 (Sep 28, 2022)
* [GitHub commits](https://github.com/jax-ml/jax/compare/jaxlib-v0.3.15...jaxlib-v0.3.20).
* Bug fixes
  * Fixes support for limiting the visible CUDA devices via
   `jax_cuda_visible_devices` in distributed jobs. This functionality is needed for
   the JAX/SLURM integration on GPU ({jax-issue}`#12533`).

## jax 0.3.19 (Sep 27, 2022)
* [GitHub commits](https://github.com/jax-ml/jax/compare/jax-v0.3.18...jax-v0.3.19).
* Fixes required jaxlib version.

## jax 0.3.18 (Sep 26, 2022)
* [GitHub commits](https://github.com/jax-ml/jax/compare/jax-v0.3.17...jax-v0.3.18).
* Changes
  * Ahead-of-time lowering and compilation functionality (tracked in
    {jax-issue}`#7733`) is stable and public. See [the
    overview](https://docs.jax.dev/en/latest/aot.html) and the API docs
    for {mod}`jax.stages`.
  * Introduced {class}`jax.Array`, intended to be used for both `isinstance` checks
    and type annotations for array types in JAX. Notice that this included some subtle
    changes to how `isinstance` works for {class}`jax.numpy.ndarray` for jax-internal
    objects, as {class}`jax.numpy.ndarray` is now a simple alias of {class}`jax.Array`.
* Breaking changes
  * `jax._src` is no longer imported into the public `jax` namespace.
    This may break users that were using JAX internals.
  * `jax.soft_pmap` has been deleted. Please use `pjit` or `xmap` instead.
    `jax.soft_pmap` is undocumented. If it were documented, a deprecation period
    would have been provided.

## jax 0.3.17 (Aug 31, 2022)
* [GitHub commits](https://github.com/jax-ml/jax/compare/jax-v0.3.16...jax-v0.3.17).
* Bugs
  * Fix corner case issue in gradient of `lax.pow` with an exponent of zero
    ({jax-issue}`12041`)
* Breaking changes
  * {func}`jax.checkpoint`, also known as {func}`jax.remat`, no longer supports
    the `concrete` option, following the previous version's deprecation; see
    [JEP 11830](https://docs.jax.dev/en/latest/jep/11830-new-remat-checkpoint.html).
* Changes
  * Added {func}`jax.pure_callback` that enables calling back to pure Python functions from compiled functions (e.g. functions decorated with `jax.jit` or `jax.pmap`).
* Deprecations:
  * The deprecated `DeviceArray.tile()` method has been removed. Use {func}`jax.numpy.tile`
    ({jax-issue}`#11944`).
  * `DeviceArray.to_py()` has been deprecated. Use `np.asarray(x)` instead.

## jax 0.3.16
* [GitHub commits](https://github.com/jax-ml/jax/compare/jax-v0.3.15...main).
* Breaking changes
  * Support for NumPy 1.19 has been dropped, per the
    [deprecation policy](https://docs.jax.dev/en/latest/deprecation.html).
    Please upgrade to NumPy 1.20 or newer.
* Changes
  * Added {mod}`jax.debug` that includes utilities for runtime value debugging such at {func}`jax.debug.print` and {func}`jax.debug.breakpoint`.
  * Added new documentation for [runtime value debugging](https://github.com/jax-ml/jax/blob/7ac8181cce087d8bcd564d07e19f5067cb5d9d3b/docs/debugging/index.md)
* Deprecations
  * {func}`jax.mask` {func}`jax.shapecheck` APIs have been removed.
    See {jax-issue}`#11557`.
  * {mod}`jax.experimental.loops` has been removed. See {jax-issue}`#10278`
    for an alternative API.
  * {func}`jax.tree_util.tree_multimap` has been removed. It has been deprecated since
    JAX release 0.3.5, and {func}`jax.tree_util.tree_map` is a direct replacement.
  * Removed `jax.experimental.stax`; it has long been a deprecated alias of
    {mod}`jax.example_libraries.stax`.
  * Removed `jax.experimental.optimizers`; it has long been a deprecated alias of
    {mod}`jax.example_libraries.optimizers`.
  * {func}`jax.checkpoint`, also known as {func}`jax.remat`, has a new
    implementation switched on by default, meaning the old implementation is
    deprecated; see [JEP 11830](https://docs.jax.dev/en/latest/jep/11830-new-remat-checkpoint.html).

## jax 0.3.15 (July 22, 2022)
* [GitHub commits](https://github.com/jax-ml/jax/compare/jax-v0.3.14...jax-v0.3.15).
* Changes
  * `JaxTestCase` and `JaxTestLoader` have been removed from `jax.test_util`. These
    classes have been deprecated since v0.3.1 ({jax-issue}`#11248`).
  * Added {class}`jax.scipy.gaussian_kde` ({jax-issue}`#11237`).
  * Binary operations between JAX arrays and built-in collections (`dict`, `list`, `set`, `tuple`)
    now raise a `TypeError` in all cases. Previously some cases (particularly equality and inequality)
    would return boolean scalars inconsistent with similar operations in NumPy ({jax-issue}`#11234`).
  * Several {mod}`jax.tree_util` routines accessed as top-level JAX package imports are now
    deprecated, and will be removed in a future JAX release in accordance with the
    {ref}`api-compatibility` policy:
    * {func}`jax.treedef_is_leaf` is deprecated in favor of {func}`jax.tree_util.treedef_is_leaf`
    * {func}`jax.tree_flatten` is deprecated in favor of {func}`jax.tree_util.tree_flatten`
    * {func}`jax.tree_leaves` is deprecated in favor of {func}`jax.tree_util.tree_leaves`
    * {func}`jax.tree_structure` is deprecated in favor of {func}`jax.tree_util.tree_structure`
    * {func}`jax.tree_transpose` is deprecated in favor of {func}`jax.tree_util.tree_transpose`
    * {func}`jax.tree_unflatten` is deprecated in favor of {func}`jax.tree_util.tree_unflatten`
  * The `sym_pos` argument of {func}`jax.scipy.linalg.solve` is deprecated in favor of `assume_a='pos'`,
    following a similar deprecation in {func}`scipy.linalg.solve`.

## jaxlib 0.3.15 (July 22, 2022)
* [GitHub commits](https://github.com/jax-ml/jax/compare/jaxlib-v0.3.14...jaxlib-v0.3.15).

## jax 0.3.14 (June 27, 2022)
* [GitHub commits](https://github.com/jax-ml/jax/compare/jax-v0.3.13...jax-v0.3.14).
* Breaking changes
  * {func}`jax.experimental.compilation_cache.initialize_cache` does not support
    `max_cache_size_  bytes` anymore and will not get that as an input.
  * `JAX_PLATFORMS` now raises an exception when platform initialization fails.
* Changes
  * Fixed compatibility problems with NumPy 1.23.
  * {func}`jax.numpy.linalg.slogdet` now accepts an optional `method` argument
    that allows selection between an LU-decomposition based implementation and
    an implementation based on QR decomposition.
  * {func}`jax.numpy.linalg.qr` now supports `mode="raw"`.
  * `pickle`, `copy.copy`, and `copy.deepcopy` now have more complete support when
    used on jax arrays ({jax-issue}`#10659`). In particular:
    - `pickle` and `deepcopy` previously returned `np.ndarray` objects when used
      on a `DeviceArray`; now `DeviceArray` objects are returned. For `deepcopy`,
      the copied array is on the same device as the original. For `pickle` the
      deserialized array will be on the default device.
    - Within function transformations (i.e. traced code), `deepcopy` and `copy`
      previously were no-ops. Now they use the same mechanism as `DeviceArray.copy()`.
    - Calling `pickle` on a traced array now results in an explicit
      `ConcretizationTypeError`.
  * The implementation of singular value decomposition (SVD) and
    symmetric/Hermitian eigendecomposition should be significantly faster on
    TPU, especially for matrices above 1000x1000 or so. Both now use a spectral
    divide-and-conquer algorithm for eigendecomposition (QDWH-eig).
  * {func}`jax.numpy.ldexp` no longer silently promotes all inputs to float64,
    instead it promotes to float32 for integer inputs of size int32 or smaller
    ({jax-issue}`#10921`).
  * Add a `create_perfetto_link` option to {func}`jax.profiler.start_trace` and
    {func}`jax.profiler.start_trace`. When used, the profiler will generate a
    link to the Perfetto UI to view the trace.
  * Changed the semantics of {func}`jax.profiler.start_server(...)` to store the
    keepalive globally, rather than requiring the user to keep a reference to
    it.
  * Added {func}`jax.random.generalized_normal`.
  * Added {func}`jax.random.ball`.
  * Added {func}`jax.default_device`.
  * Added a `python -m jax.collect_profile` script to manually capture program
    traces as an alternative to the TensorBoard UI.
  * Added a `jax.named_scope` context manager that adds profiler metadata to
    Python programs (similar to `jax.named_call`).
  * In scatter-update operations (i.e. {attr}`jax.numpy.ndarray.at`), unsafe implicit
    dtype casts are deprecated, and now result in a `FutureWarning`.
    In a future release, this will become an error. An example of an unsafe implicit
    cast is `jnp.zeros(4, dtype=int).at[0].set(1.5)`, in which `1.5` previously was
    silently truncated to `1`.
  * {func}`jax.experimental.compilation_cache.initialize_cache` now supports gcs
    bucket path as input.
  * Added {func}`jax.scipy.stats.gennorm`.
  * {func}`jax.numpy.roots` is now better behaved when `strip_zeros=False` when
    coefficients have leading zeros ({jax-issue}`#11215`).

## jaxlib 0.3.14 (June 27, 2022)
* [GitHub commits](https://github.com/jax-ml/jax/compare/jaxlib-v0.3.10...jaxlib-v0.3.14).
  * x86-64 Mac wheels now require Mac OS 10.14 (Mojave) or newer. Mac OS 10.14
    was released in 2018, so this should not be a very onerous requirement.
  * The bundled version of NCCL was updated to 2.12.12, fixing some deadlocks.
  * The Python flatbuffers package is no longer a dependency of jaxlib.

## jax 0.3.13 (May 16, 2022)
* [GitHub commits](https://github.com/jax-ml/jax/compare/jax-v0.3.12...jax-v0.3.13).

## jax 0.3.12 (May 15, 2022)
* [GitHub commits](https://github.com/jax-ml/jax/compare/jax-v0.3.11...jax-v0.3.12).
* Changes
  * Fixes [#10717](https://github.com/jax-ml/jax/issues/10717).

## jax 0.3.11 (May 15, 2022)
* [GitHub commits](https://github.com/jax-ml/jax/compare/jax-v0.3.10...jax-v0.3.11).
* Changes
  * {func}`jax.lax.eigh` now accepts an optional `sort_eigenvalues` argument
    that allows users to opt out of eigenvalue sorting on TPU.
* Deprecations
  * Non-array arguments to functions in {mod}`jax.lax.linalg` are now marked
    keyword-only. As a backward-compatibility step passing keyword-only
    arguments positionally yields a warning, but in a future JAX release passing
    keyword-only arguments positionally will fail.
    However, most users should prefer to use {mod}`jax.numpy.linalg` instead.
  * {func}`jax.scipy.linalg.polar_unitary`, which was a JAX extension to the
    scipy API, is deprecated. Use {func}`jax.scipy.linalg.polar` instead.

## jax 0.3.10 (May 3, 2022)
* [GitHub commits](https://github.com/jax-ml/jax/compare/jax-v0.3.9...jax-v0.3.10).

## jaxlib 0.3.10 (May 3, 2022)
* [GitHub commits](https://github.com/jax-ml/jax/compare/jaxlib-v0.3.7...jaxlib-v0.3.10).
* Changes
  * [TF commit](https://github.com/tensorflow/tensorflow/commit/207d50d253e11c3a3430a700af478a1d524a779a)
    fixes an issue in the MHLO canonicalizer that caused constant folding to
    take a long time or crash for certain programs.

## jax 0.3.9 (May 2, 2022)
* [GitHub commits](https://github.com/jax-ml/jax/compare/jax-v0.3.8...jax-v0.3.9).
* Changes
  * Added support for fully asynchronous checkpointing for GlobalDeviceArray.

## jax 0.3.8 (April 29 2022)
* [GitHub commits](https://github.com/jax-ml/jax/compare/jax-v0.3.7...jax-v0.3.8).
* Changes
  * {func}`jax.numpy.linalg.svd` on TPUs uses a qdwh-svd solver.
  * {func}`jax.numpy.linalg.cond` on TPUs now accepts complex input.
  * {func}`jax.numpy.linalg.pinv` on TPUs now accepts complex input.
  * {func}`jax.numpy.linalg.matrix_rank` on TPUs now accepts complex input.
  * {func}`jax.scipy.cluster.vq.vq` has been added.
  * `jax.experimental.maps.mesh` has been deleted.
    Please use `jax.experimental.maps.Mesh`. Please see https://docs.jax.dev/en/latest/_autosummary/jax.experimental.maps.Mesh.html#jax.experimental.maps.Mesh
    for more information.
  * {func}`jax.scipy.linalg.qr` now returns a length-1 tuple rather than the raw array when
    `mode='r'`, in order to match the behavior of `scipy.linalg.qr` ({jax-issue}`#10452`)
  * {func}`jax.numpy.take_along_axis` now takes an optional `mode` parameter
    that specifies the behavior of out-of-bounds indexing. By default,
    invalid values (e.g., NaN) will be returned for out-of-bounds indices. In
    previous versions of JAX, invalid indices were clamped into range. The
    previous behavior can be restored by passing `mode="clip"`.
  * {func}`jax.numpy.take` now defaults to `mode="fill"`, which returns
    invalid values (e.g., NaN) for out-of-bounds indices.
  * Scatter operations, such as `x.at[...].set(...)`, now have `"drop"` semantics.
    This has no effect on the scatter operation itself, but it means that when
    differentiated the gradient of a scatter will yield zero cotangents for
    out-of-bounds indices. Previously out-of-bounds indices were clamped into
    range for the gradient, which was not mathematically correct.
  * {func}`jax.numpy.take_along_axis` now raises a `TypeError` if its indices
    are not of an integer type, matching the behavior of
    {func}`numpy.take_along_axis`. Previously non-integer indices were silently
    cast to integers.
  * {func}`jax.numpy.ravel_multi_index` now raises a `TypeError` if its `dims` argument
    is not of an integer type, matching the behavior of
    {func}`numpy.ravel_multi_index`. Previously non-integer `dims` was silently
    cast to integers.
  * {func}`jax.numpy.split` now raises a `TypeError` if its `axis` argument
    is not of an integer type, matching the behavior of
    {func}`numpy.split`. Previously non-integer `axis` was silently
    cast to integers.
  * {func}`jax.numpy.indices` now raises a `TypeError` if its dimensions
    are not of an integer type, matching the behavior of
    {func}`numpy.indices`. Previously non-integer dimensions were silently
    cast to integers.
  * {func}`jax.numpy.diag` now raises a `TypeError` if its `k` argument
    is not of an integer type, matching the behavior of
    {func}`numpy.diag`. Previously non-integer `k` was silently
    cast to integers.
  * Added {func}`jax.random.orthogonal`.
* Deprecations
  * Many functions and objects available in {mod}`jax.test_util` are now deprecated and will raise a
    warning on import. This includes `cases_from_list`, `check_close`, `check_eq`, `device_under_test`,
    `format_shape_dtype_string`, `rand_uniform`, `skip_on_devices`, `with_config`, `xla_bridge`, and
    `_default_tolerance` ({jax-issue}`#10389`). These, along with previously-deprecated `JaxTestCase`,
    `JaxTestLoader`, and `BufferDonationTestCase`, will be removed in a future JAX release.
    Most of these utilities can be replaced by calls to standard python & numpy testing utilities found
    in e.g.  {mod}`unittest`, {mod}`absl.testing`, {mod}`numpy.testing`, etc. JAX-specific functionality
    such as device checking can be replaced through the use of public APIs such as {func}`jax.devices`.
    Many of the deprecated utilities will still exist in {mod}`jax._src.test_util`, but these are not
    public APIs and as such may be changed or removed without notice in future releases.

## jax 0.3.7 (April 15, 2022)
* [GitHub
  commits](https://github.com/jax-ml/jax/compare/jax-v0.3.6...jax-v0.3.7).
* Changes:
  * Fixed a performance problem if the indices passed to
    {func}`jax.numpy.take_along_axis` were broadcasted ({jax-issue}`#10281`).
  * {func}`jax.scipy.special.expit` and {func}`jax.scipy.special.logit` now
    require their arguments to be scalars or JAX arrays. They also now promote
    integer arguments to floating point.
  * The `DeviceArray.tile()` method is deprecated, because numpy arrays do not have a
    `tile()` method. As a replacement for this, use {func}`jax.numpy.tile`
    ({jax-issue}`#10266`).

## jaxlib 0.3.7 (April 15, 2022)
* Changes:
  * Linux wheels are now built conforming to the `manylinux2014` standard, instead
    of `manylinux2010`.

## jax 0.3.6 (April 12, 2022)
* [GitHub
  commits](https://github.com/jax-ml/jax/compare/jax-v0.3.5...jax-v0.3.6).
* Changes:
  * Upgraded libtpu wheel to a version that fixes a hang when initializing a TPU
    pod. Fixes [#10218](https://github.com/jax-ml/jax/issues/10218).
* Deprecations:
  * {mod}`jax.experimental.loops` is being deprecated. See {jax-issue}`#10278`
    for an alternative API.

## jax 0.3.5 (April 7, 2022)
* [GitHub
  commits](https://github.com/jax-ml/jax/compare/jax-v0.3.4...jax-v0.3.5).
* Changes:
  * added {func}`jax.random.loggamma` & improved behavior of {func}`jax.random.beta`
    and {func}`jax.random.dirichlet` for small parameter values ({jax-issue}`#9906`).
  * the private `lax_numpy` submodule is no longer exposed in the `jax.numpy` namespace ({jax-issue}`#10029`).
  * added array creation routines {func}`jax.numpy.frombuffer`, {func}`jax.numpy.fromfunction`,
    and {func}`jax.numpy.fromstring` ({jax-issue}`#10049`).
  * `DeviceArray.copy()` now returns a `DeviceArray` rather than a `np.ndarray` ({jax-issue}`#10069`)
  * added {func}`jax.scipy.linalg.rsf2csf`
  * `jax.experimental.sharded_jit` has been deprecated and will be removed soon.
* Deprecations:
  * {func}`jax.nn.normalize` is being deprecated. Use {func}`jax.nn.standardize` instead ({jax-issue}`#9899`).
  * {func}`jax.tree_util.tree_multimap` is deprecated. Use {func}`jax.tree_util.tree_map` instead ({jax-issue}`#5746`).
  * `jax.experimental.sharded_jit` is deprecated. Use `pjit` instead.

## jaxlib 0.3.5 (April 7, 2022)
* Bug fixes
  * Fixed a bug where double-precision complex-to-real IRFFTs would mutate their
    input buffers on GPU ({jax-issue}`#9946`).
  * Fixed incorrect constant-folding of complex scatters ({jax-issue}`#10159`)

## jax 0.3.4 (March 18, 2022)
* [GitHub
  commits](https://github.com/jax-ml/jax/compare/jax-v0.3.3...jax-v0.3.4).


## jax 0.3.3 (March 17, 2022)
* [GitHub
  commits](https://github.com/jax-ml/jax/compare/jax-v0.3.2...jax-v0.3.3).


## jax 0.3.2 (March 16, 2022)
* [GitHub
  commits](https://github.com/jax-ml/jax/compare/jax-v0.3.1...jax-v0.3.2).
* Changes:
  * The functions `jax.ops.index_update`, `jax.ops.index_add`, which were
    deprecated in 0.2.22, have been removed. Please use
    [the `.at` property on JAX arrays](https://docs.jax.dev/en/latest/_autosummary/jax.numpy.ndarray.at.html)
    instead, e.g., `x.at[idx].set(y)`.
  * Moved `jax.experimental.ann.approx_*_k` into `jax.lax`. These functions are
    optimized alternatives to `jax.lax.top_k`.
  * {func}`jax.numpy.broadcast_arrays` and {func}`jax.numpy.broadcast_to` now require scalar
    or array-like inputs, and will fail if they are passed lists (part of {jax-issue}`#7737`).
  * The standard jax[tpu] install can now be used with Cloud TPU v4 VMs.
  * `pjit` now works on CPU (in addition to previous TPU and GPU support).


## jaxlib 0.3.2 (March 16, 2022)
* Changes
  * ``XlaComputation.as_hlo_text()`` now supports printing large constants by
    passing boolean flag ``print_large_constants=True``.
* Deprecations:
  * The ``.block_host_until_ready()`` method on JAX arrays has been deprecated.
    Use ``.block_until_ready()`` instead.

## jax 0.3.1 (Feb 18, 2022)
* [GitHub
  commits](https://github.com/jax-ml/jax/compare/jax-v0.3.0...jax-v0.3.1).

* Changes:
  * `jax.test_util.JaxTestCase` and `jax.test_util.JaxTestLoader` are now deprecated.
    The suggested replacement is to use `parametrized.TestCase` directly. For tests that
    rely on custom asserts such as `JaxTestCase.assertAllClose()`, the suggested replacement
    is to use standard numpy testing utilities such as {func}`numpy.testing.assert_allclose()`,
    which work directly with JAX arrays ({jax-issue}`#9620`).
  * `jax.test_util.JaxTestCase` now sets `jax_numpy_rank_promotion='raise'` by default
    ({jax-issue}`#9562`). To recover the previous behavior, use the new
    `jax.test_util.with_config` decorator:
    ```python
    @jtu.with_config(jax_numpy_rank_promotion='allow')
    class MyTestCase(jtu.JaxTestCase):
      ...
    ```
  * Added {func}`jax.scipy.linalg.schur`, {func}`jax.scipy.linalg.sqrtm`,
    {func}`jax.scipy.signal.csd`, {func}`jax.scipy.signal.stft`,
    {func}`jax.scipy.signal.welch`.


## jax 0.3.0 (Feb 10, 2022)
* [GitHub
  commits](https://github.com/jax-ml/jax/compare/jax-v0.2.28...jax-v0.3.0).

* Changes
  * jax version has been bumped to 0.3.0. Please see the [design doc](https://docs.jax.dev/en/latest/design_notes/jax_versioning.html)
    for the explanation.

## jaxlib 0.3.0 (Feb 10, 2022)
* Changes
  * Bazel 5.0.0 is now required to build jaxlib.
  * jaxlib version has been bumped to 0.3.0. Please see the [design doc](https://docs.jax.dev/en/latest/design_notes/jax_versioning.html)
    for the explanation.

## jax 0.2.28 (Feb 1, 2022)
* [GitHub
  commits](https://github.com/jax-ml/jax/compare/jax-v0.2.27...jax-v0.2.28).
  * `jax.jit(f).lower(...).compiler_ir()` now defaults to the MHLO dialect if no
    `dialect=` is passed.
  * The `jax.jit(f).lower(...).compiler_ir(dialect='mhlo')` now returns an MLIR
    `ir.Module` object instead of its string representation.

## jaxlib 0.1.76 (Jan 27, 2022)

* New features
  * Includes precompiled SASS for NVidia compute capability 8.0 GPUS
    (e.g. A100). Removes precompiled SASS for compute capability 6.1 so as not
    to increase the number of compute capabilities: GPUs with compute capability
    6.1 can use the 6.0 SASS.
  * With jaxlib 0.1.76, JAX uses the MHLO MLIR dialect as its primary target compiler IR
    by default.
* Breaking changes
  * Support for NumPy 1.18 has been dropped, per the
    [deprecation policy](https://docs.jax.dev/en/latest/deprecation.html).
    Please upgrade to a supported NumPy version.
* Bug fixes
  * Fixed a bug where apparently identical pytreedef objects constructed by different routes
    do not compare as equal (#9066).
  * The JAX jit cache requires two static arguments to have identical types for a cache hit (#9311).

## jax 0.2.27 (Jan 18 2022)
* [GitHub commits](https://github.com/jax-ml/jax/compare/jax-v0.2.26...jax-v0.2.27).

* Breaking changes:
  * Support for NumPy 1.18 has been dropped, per the
    [deprecation policy](https://docs.jax.dev/en/latest/deprecation.html).
    Please upgrade to a supported NumPy version.
  * The host_callback primitives have been simplified to drop the
    special autodiff handling for hcb.id_tap and id_print.
    From now on, only the primals are tapped. The old behavior can be
    obtained (for a limited time) by setting the ``JAX_HOST_CALLBACK_AD_TRANSFORMS``
    environment variable, or the ```--jax_host_callback_ad_transforms``` flag.
    Additionally, added documentation for how to implement the old behavior
    using JAX custom AD APIs ({jax-issue}`#8678`).
  * Sorting now matches the behavior of NumPy for ``0.0`` and ``NaN`` regardless of the
    bit representation. In particular, ``0.0`` and ``-0.0`` are now treated as equivalent,
    where previously ``-0.0`` was treated as less than ``0.0``. Additionally all ``NaN``
    representations are now treated as equivalent and sorted to the end of the array.
    Previously negative ``NaN`` values were sorted to the front of the array, and ``NaN``
    values with different internal bit representations were not treated as equivalent, and
    were sorted according to those bit patterns ({jax-issue}`#9178`).
  * {func}`jax.numpy.unique` now treats ``NaN`` values in the same way as `np.unique` in
    NumPy versions 1.21 and newer: at most one ``NaN`` value will appear in the uniquified
    output ({jax-issue}`9184`).

* Bug fixes:
  * host_callback now supports ad_checkpoint.checkpoint ({jax-issue}`#8907`).

* New features:
  * add `jax.block_until_ready` ({jax-issue}`#8941)
  * Added a new debugging flag/environment variable `JAX_DUMP_IR_TO=/path`.
    If set, JAX dumps the MHLO/HLO IR it generates for each computation to a
    file under the given path.
  * Added `jax.ensure_compile_time_eval` to the public api ({jax-issue}`#7987`).
  * jax2tf now supports a flag jax2tf_associative_scan_reductions to change
    the lowering for associative reductions, e.g., jnp.cumsum, to behave
    like JAX on CPU and GPU (to use an associative scan). See the jax2tf README
    for more details ({jax-issue}`#9189`).


## jaxlib 0.1.75 (Dec 8, 2021)
* New features:
  * Support for python 3.10.

## jax 0.2.26 (Dec 8, 2021)
* [GitHub
  commits](https://github.com/jax-ml/jax/compare/jax-v0.2.25...jax-v0.2.26).

* Bug fixes:
  * Out-of-bounds indices to `jax.ops.segment_sum` will now be handled with
    `FILL_OR_DROP` semantics, as documented. This primarily affects the
    reverse-mode derivative, where gradients corresponding to out-of-bounds
    indices will now be returned as 0. (#8634).
  * jax2tf will force the converted code to use XLA for the code fragments
    under jax.jit, e.g., most jax.numpy functions ({jax-issue}`#7839`).

## jaxlib 0.1.74 (Nov 17, 2021)
* Enabled peer-to-peer copies between GPUs. Previously, GPU copies were bounced via
  the host, which is usually slower.
* Added experimental MLIR Python bindings for use by JAX.

## jax 0.2.25 (Nov 10, 2021)
* [GitHub
  commits](https://github.com/jax-ml/jax/compare/jax-v0.2.24...jax-v0.2.25).

* New features:
  * (Experimental) `jax.distributed.initialize` exposes multi-host GPU backend.
  * `jax.random.permutation` supports new `independent` keyword argument
    ({jax-issue}`#8430`)
* Breaking changes
  * Moved `jax.experimental.stax` to `jax.example_libraries.stax`
  * Moved `jax.experimental.optimizers` to `jax.example_libraries.optimizers`
* New features:
  * Added `jax.lax.linalg.qdwh`.

## jax 0.2.24 (Oct 19, 2021)
* [GitHub
  commits](https://github.com/jax-ml/jax/compare/jax-v0.2.22...jax-v0.2.24).

* New features:
  * `jax.random.choice` and `jax.random.permutation` now support
    multidimensional arrays and an optional `axis` argument ({jax-issue}`#8158`)
* Breaking changes:
  * `jax.numpy.take` and `jax.numpy.take_along_axis` now require array-like inputs
    (see {jax-issue}`#7737`)

## jaxlib 0.1.73 (Oct 18, 2021)

* Multiple cuDNN versions are now supported for jaxlib GPU `cuda11` wheels.
  * cuDNN 8.2 or newer. We recommend using the cuDNN 8.2 wheel if your cuDNN
    installation is new enough, since it supports additional functionality.
  * cuDNN 8.0.5 or newer.

* Breaking changes:
  * The install commands for GPU jaxlib are as follows:

    ```bash
    pip install --upgrade pip

    # Installs the wheel compatible with CUDA 11 and cuDNN 8.2 or newer.
    pip install --upgrade "jax[cuda]" -f https://storage.googleapis.com/jax-releases/jax_releases.html

    # Installs the wheel compatible with Cuda 11 and cudnn 8.2 or newer.
    pip install jax[cuda11_cudnn82] -f https://storage.googleapis.com/jax-releases/jax_releases.html

    # Installs the wheel compatible with Cuda 11 and cudnn 8.0.5 or newer.
    pip install jax[cuda11_cudnn805] -f https://storage.googleapis.com/jax-releases/jax_releases.html
    ```

## jax 0.2.22 (Oct 12, 2021)
* [GitHub
  commits](https://github.com/jax-ml/jax/compare/jax-v0.2.21...jax-v0.2.22).
* Breaking Changes
  * Static arguments to `jax.pmap` must now be hashable.

    Unhashable static arguments have long been disallowed on `jax.jit`, but they
    were still permitted on `jax.pmap`; `jax.pmap` compared unhashable static
    arguments using object identity.

    This behavior is a footgun, since comparing arguments using
    object identity leads to recompilation each time the object identity
    changes. Instead, we now ban unhashable arguments: if a user of `jax.pmap`
    wants to compare static arguments by object identity, they can define
    `__hash__` and `__eq__` methods on their objects that do that, or wrap their
    objects in an object that has those operations with object identity
    semantics. Another option is to use `functools.partial` to encapsulate the
    unhashable static arguments into the function object.
  * `jax.util.partial` was an accidental export that has now been removed. Use
    `functools.partial` from the Python standard library instead.
* Deprecations
  * The functions `jax.ops.index_update`, `jax.ops.index_add` etc. are
    deprecated and will be removed in a future JAX release. Please use
    [the `.at` property on JAX arrays](https://docs.jax.dev/en/latest/_autosummary/jax.numpy.ndarray.at.html)
    instead, e.g., `x.at[idx].set(y)`. For now, these functions produce a
    `DeprecationWarning`.
* New features:
  * An optimized C++ code-path improving the dispatch time for `pmap` is now the
    default when using jaxlib 0.1.72 or newer. The feature can be disabled using
    the `--experimental_cpp_pmap` flag (or `JAX_CPP_PMAP` environment variable).
  * `jax.numpy.unique` now supports an optional `fill_value` argument ({jax-issue}`#8121`)

## jaxlib 0.1.72 (Oct 12, 2021)
  * Breaking changes:
    * Support for CUDA 10.2 and CUDA 10.1 has been dropped. Jaxlib now supports
      CUDA 11.1+.
  * Bug fixes:
    * Fixes https://github.com/jax-ml/jax/issues/7461, which caused wrong
      outputs on all platforms due to incorrect buffer aliasing inside the XLA
      compiler.

## jax 0.2.21 (Sept 23, 2021)
* [GitHub
  commits](https://github.com/jax-ml/jax/compare/jax-v0.2.20...jax-v0.2.21).
* Breaking Changes
  * `jax.api` has been removed. Functions that were available as `jax.api.*`
    were aliases for functions in `jax.*`; please use the functions in
    `jax.*` instead.
  * `jax.partial`, and `jax.lax.partial` were accidental exports that have now
    been removed. Use `functools.partial` from the Python standard library
    instead.
  * Boolean scalar indices now raise a `TypeError`; previously this silently
    returned wrong results ({jax-issue}`#7925`).
  * Many more `jax.numpy` functions now require array-like inputs, and will error
    if passed a list ({jax-issue}`#7747` {jax-issue}`#7802` {jax-issue}`#7907`).
    See {jax-issue}`#7737` for a discussion of the rationale behind this change.
  * When inside a transformation such as `jax.jit`, `jax.numpy.array` always
    stages the array it produces into the traced computation. Previously
    `jax.numpy.array` would sometimes produce a on-device array, even under
    a `jax.jit` decorator. This change may break code that used JAX arrays to
    perform shape or index computations that must be known statically; the
    workaround is to perform such computations using classic NumPy arrays
    instead.
  * `jnp.ndarray` is now a true base-class for JAX arrays. In particular, this
    means that for a standard numpy array `x`, `isinstance(x, jnp.ndarray)` will
    now return `False` ({jax-issue}`7927`).
* New features:
  * Added {func}`jax.numpy.insert` implementation ({jax-issue}`#7936`).

## jax 0.2.20 (Sept 2, 2021)
* [GitHub
  commits](https://github.com/jax-ml/jax/compare/jax-v0.2.19...jax-v0.2.20).
* Breaking Changes
  * `jnp.poly*` functions now require array-like inputs ({jax-issue}`#7732`)
  * `jnp.unique` and other set-like operations now require array-like inputs
    ({jax-issue}`#7662`)

## jaxlib 0.1.71 (Sep 1, 2021)
* Breaking changes:
  * Support for CUDA 11.0 and CUDA 10.1 has been dropped. Jaxlib now supports
    CUDA 10.2 and CUDA 11.1+.

## jax 0.2.19 (Aug 12, 2021)
* [GitHub
  commits](https://github.com/jax-ml/jax/compare/jax-v0.2.18...jax-v0.2.19).
* Breaking changes:
  * Support for NumPy 1.17 has been dropped, per the
    [deprecation policy](https://docs.jax.dev/en/latest/deprecation.html).
    Please upgrade to a supported NumPy version.
  * The `jit` decorator has been added around the implementation of a number of
    operators on JAX arrays. This speeds up dispatch times for common
    operators such as `+`.

    This change should largely be transparent to most users. However, there is
    one known behavioral change, which is that large integer constants may now
    produce an error when passed directly to a JAX operator
    (e.g., `x + 2**40`). The workaround is to cast the constant to an
    explicit type (e.g., `np.float64(2**40)`).
* New features:
  * Improved the support for shape polymorphism in jax2tf for operations that
    need to use a dimension size in array computation, e.g., `jnp.mean`.
    ({jax-issue}`#7317`)
* Bug fixes:
  * Some leaked trace errors from the previous release ({jax-issue}`#7613`)

## jaxlib 0.1.70 (Aug 9, 2021)
* Breaking changes:
  * Support for Python 3.6 has been dropped, per the
    [deprecation policy](https://docs.jax.dev/en/latest/deprecation.html).
    Please upgrade to a supported Python version.
  * Support for NumPy 1.17 has been dropped, per the
    [deprecation policy](https://docs.jax.dev/en/latest/deprecation.html).
    Please upgrade to a supported NumPy version.

  * The host_callback mechanism now uses one thread per local device for
    making the calls to the Python callbacks. Previously there was a single
    thread for all devices. This means that the callbacks may now be called
    interleaved. The callbacks corresponding to one device will still be
    called in sequence.

## jax 0.2.18 (July 21 2021)
* [GitHub commits](https://github.com/jax-ml/jax/compare/jax-v0.2.17...jax-v0.2.18).

* Breaking changes:
  * Support for Python 3.6 has been dropped, per the
    [deprecation policy](https://docs.jax.dev/en/latest/deprecation.html).
    Please upgrade to a supported Python version.
  * The minimum jaxlib version is now 0.1.69.
  * The `backend` argument to {py:func}`jax.dlpack.from_dlpack` has been
    removed.

* New features:
  * Added a polar decomposition ({py:func}`jax.scipy.linalg.polar`).

* Bug fixes:
  * Tightened the checks for lax.argmin and lax.argmax to ensure they are
    not used with an invalid `axis` value, or with an empty reduction dimension.
    ({jax-issue}`#7196`)


## jaxlib 0.1.69 (July 9 2021)
* Fix bugs in TFRT CPU backend that results in incorrect results.

## jax 0.2.17 (July 9 2021)
* [GitHub commits](https://github.com/jax-ml/jax/compare/jax-v0.2.16...jax-v0.2.17).
* Bug fixes:
  * Default to the older "stream_executor" CPU runtime for jaxlib <= 0.1.68
    to work around #7229, which caused wrong outputs on CPU due to a concurrency
    problem.
* New features:
  * New SciPy function {py:func}`jax.scipy.special.sph_harm`.
  * Reverse-mode autodiff functions ({func}`jax.grad`,
    {func}`jax.value_and_grad`, {func}`jax.vjp`, and
    {func}`jax.linear_transpose`) support a parameter that indicates which named
    axes should be summed over in the backward pass if they were broadcasted
    over in the forward pass. This enables use of these APIs in a
    non-per-example way inside maps (initially only
    {func}`jax.experimental.maps.xmap`) ({jax-issue}`#6950`).


## jax 0.2.16 (June 23 2021)
* [GitHub commits](https://github.com/jax-ml/jax/compare/jax-v0.2.15...jax-v0.2.16).

## jax 0.2.15 (June 23 2021)
* [GitHub commits](https://github.com/jax-ml/jax/compare/jax-v0.2.14...jax-v0.2.15).
* New features:
  * [#7042](https://github.com/jax-ml/jax/pull/7042) Turned on TFRT CPU backend
    with significant dispatch performance improvements on CPU.
  * The {func}`jax2tf.convert` supports inequalities and min/max for booleans
    ({jax-issue}`#6956`).
  * New SciPy function {py:func}`jax.scipy.special.lpmn_values`.

* Breaking changes:
  * Support for NumPy 1.16 has been dropped, per the
    [deprecation policy](https://docs.jax.dev/en/latest/deprecation.html).

* Bug fixes:
  * Fixed bug that prevented round-tripping from JAX to TF and back:
    `jax2tf.call_tf(jax2tf.convert)` ({jax-issue}`#6947`).

## jaxlib 0.1.68 (June 23 2021)
* Bug fixes:
  * Fixed bug in TFRT CPU backend that gets nans when transfer TPU buffer to
    CPU.

## jax 0.2.14 (June 10 2021)
* [GitHub commits](https://github.com/jax-ml/jax/compare/jax-v0.2.13...jax-v0.2.14).
* New features:
  * The {func}`jax2tf.convert` now has support for `pjit` and `sharded_jit`.
  * A new configuration option JAX_TRACEBACK_FILTERING controls how JAX filters
    tracebacks.
  * A new traceback filtering mode using `__tracebackhide__` is now enabled by
    default in sufficiently recent versions of IPython.
  * The {func}`jax2tf.convert` supports shape polymorphism even when the
    unknown dimensions are used in arithmetic operations, e.g., `jnp.reshape(-1)`
    ({jax-issue}`#6827`).
  * The {func}`jax2tf.convert` generates custom attributes with location information
   in TF ops. The code that XLA generates after jax2tf
   has the same location information as JAX/XLA.
  * New SciPy function {py:func}`jax.scipy.special.lpmn`.

* Bug fixes:
  * The {func}`jax2tf.convert` now ensures that it uses the same typing rules
    for Python scalars and for choosing 32-bit vs. 64-bit computations
    as JAX ({jax-issue}`#6883`).
  * The {func}`jax2tf.convert` now scopes the `enable_xla` conversion parameter
    properly to apply only during the just-in-time conversion
    ({jax-issue}`#6720`).
  * The {func}`jax2tf.convert` now converts `lax.dot_general` using the
    `XlaDot` TensorFlow op, for better fidelity w.r.t. JAX numerical precision
    ({jax-issue}`#6717`).
  * The {func}`jax2tf.convert` now has support for inequality comparisons and
    min/max for complex numbers ({jax-issue}`#6892`).

## jaxlib 0.1.67 (May 17 2021)

## jaxlib 0.1.66 (May 11 2021)

* New features:
  * CUDA 11.1 wheels are now supported on all CUDA 11 versions 11.1 or higher.

    NVidia now promises compatibility between CUDA minor releases starting with
    CUDA 11.1. This means that JAX can release a single CUDA 11.1 wheel that
    is compatible with CUDA 11.2 and 11.3.

    There is no longer a separate jaxlib release for CUDA 11.2 (or higher); use
    the CUDA 11.1 wheel for those versions (cuda111).
  * Jaxlib now bundles `libdevice.10.bc` in CUDA wheels. There should be no need
    to point JAX to a CUDA installation to find this file.
  * Added automatic support for static keyword arguments to the {func}`jit`
    implementation.
  * Added support for pretransformation exception traces.
  * Initial support for pruning unused arguments from {func}`jit` -transformed
    computations.
    Pruning is still a work in progress.
  * Improved the string representation of {class}`PyTreeDef` objects.
  * Added support for XLA's variadic ReduceWindow.
* Bug fixes:
  * Fixed a bug in the remote cloud TPU support when large numbers of arguments
    are passed to a computation.
  * Fix a bug that meant that JAX garbage collection was not triggered by
    {func}`jit` transformed functions.

## jax 0.2.13 (May 3 2021)
* [GitHub commits](https://github.com/jax-ml/jax/compare/jax-v0.2.12...jax-v0.2.13).
* New features:
  * When combined with jaxlib 0.1.66, {func}`jax.jit` now supports static
    keyword arguments. A new `static_argnames` option has been added to specify
    keyword arguments as static.
  * {func}`jax.nonzero` has a new optional `size` argument that allows it to
    be used within `jit` ({jax-issue}`#6501`)
  * {func}`jax.numpy.unique` now supports the `axis` argument ({jax-issue}`#6532`).
  * {func}`jax.experimental.host_callback.call` now supports `pjit.pjit` ({jax-issue}`#6569`).
  * Added {func}`jax.scipy.linalg.eigh_tridiagonal` that computes the
    eigenvalues of a tridiagonal matrix. Only eigenvalues are supported at
    present.
  * The order of the filtered and unfiltered stack traces in exceptions has been
    changed. The traceback attached to an exception thrown from JAX-transformed
    code is now filtered, with an `UnfilteredStackTrace` exception
    containing the original trace as the `__cause__` of the filtered exception.
    Filtered stack traces now also work with Python 3.6.
  * If an exception is thrown by code that has been transformed by reverse-mode
    automatic differentiation, JAX now attempts to attach as a `__cause__` of
    the exception a `JaxStackTraceBeforeTransformation` object that contains the
    stack trace that created the original operation in the forward pass.
    Requires jaxlib 0.1.66.

* Breaking changes:
  * The following function names have changed. There are still aliases, so this
    should not break existing code, but the aliases will eventually be removed
    so please change your code.
    * `host_id` --> {func}`~jax.process_index`
    * `host_count` --> {func}`~jax.process_count`
    * `host_ids` --> `range(jax.process_count())`
  * Similarly, the argument to {func}`~jax.local_devices` has been renamed from
    `host_id` to `process_index`.
  * Arguments to {func}`jax.jit` other than the function are now marked as
    keyword-only. This change is to prevent accidental breakage when arguments
    are added to `jit`.
* Bug fixes:
  * The {func}`jax2tf.convert` now works in presence of gradients for functions
    with integer inputs ({jax-issue}`#6360`).
  * Fixed assertion failure in {func}`jax2tf.call_tf` when used with captured
    `tf.Variable` ({jax-issue}`#6572`).

## jaxlib 0.1.65 (April 7 2021)

## jax 0.2.12 (April 1 2021)
* [GitHub commits](https://github.com/jax-ml/jax/compare/jax-v0.2.11...v0.2.12).
* New features
  * New profiling APIs: {func}`jax.profiler.start_trace`,
    {func}`jax.profiler.stop_trace`, and {func}`jax.profiler.trace`
  * {func}`jax.lax.reduce` is now differentiable.
* Breaking changes:
  * The minimum jaxlib version is now 0.1.64.
  * Some profiler APIs names have been changed. There are still aliases, so this
    should not break existing code, but the aliases will eventually be removed
    so please change your code.
    * `TraceContext` --> {func}`~jax.profiler.TraceAnnotation`
    * `StepTraceContext` --> {func}`~jax.profiler.StepTraceAnnotation`
    * `trace_function` --> {func}`~jax.profiler.annotate_function`
  * Omnistaging can no longer be disabled. See [omnistaging](https://github.com/jax-ml/jax/blob/main/docs/design_notes/omnistaging.md)
    for more information.
  * Python integers larger than the maximum `int64` value will now lead to an overflow
    in all cases, rather than being silently converted to `uint64` in some cases ({jax-issue}`#6047`).
  * Outside X64 mode, Python integers outside the range representable by `int32` will now lead to an
    `OverflowError` rather than having their value silently truncated.
* Bug fixes:
  * `host_callback` now supports empty arrays in arguments and results ({jax-issue}`#6262`).
  * {func}`jax.random.randint` clips rather than wraps of out-of-bounds limits, and can now generate
    integers in the full range of the specified dtype ({jax-issue}`#5868`)

## jax 0.2.11 (March 23 2021)

* [GitHub
  commits](https://github.com/jax-ml/jax/compare/jax-v0.2.10...jax-v0.2.11).
* New features:
  * [#6112](https://github.com/jax-ml/jax/pull/6112) added context managers:
    `jax.enable_checks`, `jax.check_tracer_leaks`, `jax.debug_nans`,
    `jax.debug_infs`, `jax.log_compiles`.
  * [#6085](https://github.com/jax-ml/jax/pull/6085) added `jnp.delete`

* Bug fixes:
  * [#6136](https://github.com/jax-ml/jax/pull/6136) generalized
    `jax.flatten_util.ravel_pytree` to handle integer dtypes.
  * [#6129](https://github.com/jax-ml/jax/issues/6129) fixed a bug with handling
    some constants like `enum.IntEnums`
  * [#6145](https://github.com/jax-ml/jax/pull/6145) fixed batching issues with
    incomplete beta functions
  * [#6014](https://github.com/jax-ml/jax/pull/6014) fixed H2D transfers during
    tracing
  * [#6165](https://github.com/jax-ml/jax/pull/6165) avoids OverflowErrors when
    converting some large Python integers to floats
* Breaking changes:
  * The minimum jaxlib version is now 0.1.62.


## jaxlib 0.1.64 (March 18 2021)

## jaxlib 0.1.63 (March 17 2021)

## jax 0.2.10 (March 5 2021)

* [GitHub commits](https://github.com/jax-ml/jax/compare/jax-v0.2.9...jax-v0.2.10).
* New features:
  * {func}`jax.scipy.stats.chi2` is now available as a distribution with logpdf and pdf methods.
  * {func}`jax.scipy.stats.betabinom` is now available as a distribution with logpmf and pmf methods.
  * Added {func}`jax.experimental.jax2tf.call_tf` to call TensorFlow functions
    from JAX ({jax-issue}`#5627`)
    and [README](https://github.com/jax-ml/jax/blob/main/jax/experimental/jax2tf/README.md#calling-tensorflow-functions-from-jax)).
  * Extended the batching rule for `lax.pad` to support batching of the padding values.
* Bug fixes:
  * {func}`jax.numpy.take` properly handles negative indices ({jax-issue}`#5768`)
* Breaking changes:
  * JAX's promotion rules were adjusted to make promotion more consistent and
    invariant to JIT. In particular, binary operations can now result in weakly-typed
    values when appropriate. The main user-visible effect of the change is that
    some operations result in outputs of different precision than before; for
    example the expression `jnp.bfloat16(1) + 0.1 * jnp.arange(10)`
    previously returned a `float64` array, and now returns a `bfloat16` array.
    JAX's type promotion behavior is described at {ref}`type-promotion`.
  * {func}`jax.numpy.linspace` now computes the floor of integer values, i.e.,
    rounding towards -inf rather than 0. This change was made to match NumPy
    1.20.0.
  * {func}`jax.numpy.i0` no longer accepts complex numbers. Previously the
    function computed the absolute value of complex arguments. This change was
    made to match the semantics of NumPy 1.20.0.
  * Several {mod}`jax.numpy` functions no longer accept tuples or lists in place
    of array arguments: {func}`jax.numpy.pad`, :func`jax.numpy.ravel`,
    {func}`jax.numpy.repeat`, {func}`jax.numpy.reshape`.
    In general, {mod}`jax.numpy` functions should be used with scalars or array arguments.

## jaxlib 0.1.62 (March 9 2021)

* New features:
  * jaxlib wheels are now built to require AVX instructions on x86-64 machines
    by default. If you want to use JAX on a machine that doesn't support AVX,
    you can build a jaxlib from source using the `--target_cpu_features` flag
    to `build.py`. `--target_cpu_features` also replaces
    `--enable_march_native`.

## jaxlib 0.1.61 (February 12 2021)

## jaxlib 0.1.60 (February 3 2021)

* Bug fixes:
  * Fixed a memory leak when converting CPU DeviceArrays to NumPy arrays. The
    memory leak was present in jaxlib releases 0.1.58 and 0.1.59.
  * `bool`, `int8`, and `uint8` are now considered safe to cast to
    `bfloat16` NumPy extension type.

## jax 0.2.9 (January 26 2021)

* [GitHub commits](https://github.com/jax-ml/jax/compare/jax-v0.2.8...jax-v0.2.9).
* New features:
  * Extend the {mod}`jax.experimental.loops` module with support for pytrees. Improved
    error checking and error messages.
  * Add {func}`jax.experimental.enable_x64` and {func}`jax.experimental.disable_x64`.
    These are context managers which allow X64 mode to be temporarily enabled/disabled
    within a session.
* Breaking changes:
  * {func}`jax.ops.segment_sum` now drops segment IDs that are out of range rather
    than wrapping them into the segment ID space. This was done for performance
    reasons.

## jaxlib 0.1.59 (January 15 2021)

## jax 0.2.8 (January 12 2021)

* [GitHub commits](https://github.com/jax-ml/jax/compare/jax-v0.2.7...jax-v0.2.8).
* New features:
  * Add {func}`jax.closure_convert` for use with higher-order custom
    derivative functions. ({jax-issue}`#5244`)
  * Add {func}`jax.experimental.host_callback.call` to call a custom Python
    function on the host and return a result to the device computation.
    ({jax-issue}`#5243`)
* Bug fixes:
  * `jax.numpy.arccosh` now returns the same branch as `numpy.arccosh` for
    complex inputs ({jax-issue}`#5156`)
  * `host_callback.id_tap` now works for `jax.pmap` also. There is an
    optional parameter for `id_tap` and `id_print` to request that the
    device from which the value is tapped be passed as a keyword argument
    to the tap function ({jax-issue}`#5182`).
* Breaking changes:
  * `jax.numpy.pad` now takes keyword arguments. Positional argument `constant_values`
    has been removed. In addition, passing unsupported keyword arguments raises an error.
  * Changes for {func}`jax.experimental.host_callback.id_tap` ({jax-issue}`#5243`):
    * Removed support for `kwargs` for {func}`jax.experimental.host_callback.id_tap`.
      (This support has been deprecated for a few months.)
    * Changed the printing of tuples for {func}`jax.experimental.host_callback.id_print`
      to use '(' instead of '['.
    * Changed the {func}`jax.experimental.host_callback.id_print` in presence of JVP
      to print a pair of primal and tangent. Previously, there were two separate
      print operations for the primals and the tangent.
    * `host_callback.outfeed_receiver` has been removed (it is not necessary,
      and was deprecated a few months ago).
* New features:
  * New flag for debugging `inf`, analogous to that for `NaN` ({jax-issue}`#5224`).

## jax 0.2.7 (Dec 4 2020)

* [GitHub commits](https://github.com/jax-ml/jax/compare/jax-v0.2.6...jax-v0.2.7).
* New features:
  * Add `jax.device_put_replicated`
  * Add multi-host support to `jax.experimental.sharded_jit`
  * Add support for differentiating eigenvalues computed by `jax.numpy.linalg.eig`
  * Add support for building on Windows platforms
  * Add support for general in_axes and out_axes in `jax.pmap`
  * Add complex support for `jax.numpy.linalg.slogdet`
* Bug fixes:
  * Fix higher-than-second order derivatives of `jax.numpy.sinc` at zero
  * Fix some hard-to-hit bugs around symbolic zeros in transpose rules
* Breaking changes:
  * `jax.experimental.optix` has been deleted, in favor of the standalone
    `optax` Python package.
  * indexing of JAX arrays with non-tuple sequences now raises a `TypeError`. This type of indexing
    has been deprecated in Numpy since v1.16, and in JAX since v0.2.4.
    See {jax-issue}`#4564`.

## jax 0.2.6 (Nov 18 2020)

* [GitHub commits](https://github.com/jax-ml/jax/compare/jax-v0.2.5...jax-v0.2.6).
* New Features:
  * Add support for shape-polymorphic tracing for the jax.experimental.jax2tf converter.
    See [README.md](https://github.com/jax-ml/jax/blob/main/jax/experimental/jax2tf/README.md).
* Breaking change cleanup

  * Raise an error on non-hashable static arguments for jax.jit and
    xla_computation.  See [cb48f42](https://github.com/jax-ml/jax/commit/cb48f42).
  * Improve consistency of type promotion behavior ({jax-issue}`#4744`):
    * Adding a complex Python scalar to a JAX floating point number respects the precision of
      the JAX float. For example, `jnp.float32(1) + 1j` now returns `complex64`, where previously
      it returned `complex128`.
    * Results of type promotion with 3 or more terms involving uint64, a signed int, and a third type
      are now independent of the order of arguments. For example:
      `jnp.result_type(jnp.uint64, jnp.int64, jnp.float16)` and
      `jnp.result_type(jnp.float16, jnp.uint64, jnp.int64)` both return `float16`, where previously
      the first returned `float64` and the second returned `float16`.
  * The contents of the (undocumented) `jax.lax_linalg` linear algebra module
    are now exposed publicly as `jax.lax.linalg`.
  * `jax.random.PRNGKey` now produces the same results in and out of JIT compilation
    ({jax-issue}`#4877`).
    This required changing the result for a given seed in a few particular cases:
    * With `jax_enable_x64=False`, negative seeds passed as Python integers now return a different result
      outside JIT mode. For example, `jax.random.PRNGKey(-1)` previously returned
      `[4294967295, 4294967295]`, and now returns `[0, 4294967295]`. This matches the behavior in JIT.
    * Seeds outside the range representable by `int64` outside JIT now result in an `OverflowError`
      rather than a `TypeError`. This matches the behavior in JIT.

    To recover the keys returned previously for negative integers with `jax_enable_x64=False`
    outside JIT, you can use:

    ```
    key = random.PRNGKey(-1).at[0].set(0xFFFFFFFF)
    ```
  * DeviceArray now raises `RuntimeError` instead of `ValueError` when trying
    to access its value while it has been deleted.

## jaxlib 0.1.58 (January 12ish 2021)

* Fixed a bug that meant JAX sometimes return platform-specific types (e.g.,
  `np.cint`) instead of standard types (e.g., `np.int32`). (#4903)
* Fixed a crash when constant-folding certain int16 operations. (#4971)
* Added an `is_leaf` predicate to {func}`pytree.flatten`.

## jaxlib 0.1.57 (November 12 2020)

* Fixed manylinux2010 compliance issues in GPU wheels.
* Switched the CPU FFT implementation from Eigen to PocketFFT.
* Fixed a bug where the hash of bfloat16 values was not correctly initialized
  and could change (#4651).
* Add support for retaining ownership when passing arrays to DLPack (#4636).
* Fixed a bug for batched triangular solves with sizes greater than 128 but not
  a multiple of 128.
* Fixed a bug when performing concurrent FFTs on multiple GPUs (#3518).
* Fixed a bug in profiler where tools are missing (#4427).
* Dropped support for CUDA 10.0.

## jax 0.2.5 (October 27 2020)

* [GitHub commits](https://github.com/jax-ml/jax/compare/jax-v0.2.4...jax-v0.2.5).
* Improvements:
  * Ensure that `check_jaxpr` does not perform FLOPS.  See {jax-issue}`#4650`.
  * Expanded the set of JAX primitives converted by jax2tf.
    See [primitives_with_limited_support.md](https://github.com/jax-ml/jax/blob/main/jax/experimental/jax2tf/primitives_with_limited_support.md).

## jax 0.2.4 (October 19 2020)

* [GitHub commits](https://github.com/jax-ml/jax/compare/jax-v0.2.3...jax-v0.2.4).
* Improvements:
  * Add support for `remat` to jax.experimental.host_callback.  See {jax-issue}`#4608`.
* Deprecations

  * Indexing with non-tuple sequences is now deprecated, following a similar deprecation in Numpy.
    In a future release, this will result in a TypeError. See {jax-issue}`#4564`.

## jaxlib 0.1.56 (October 14, 2020)

## jax 0.2.3 (October 14 2020)

* [GitHub commits](https://github.com/jax-ml/jax/compare/jax-v0.2.2...jax-v0.2.3).
* The reason for another release so soon is we need to temporarily roll back a
  new jit fastpath while we look into a performance degradation

## jax 0.2.2 (October 13 2020)

* [GitHub commits](https://github.com/jax-ml/jax/compare/jax-v0.2.1...jax-v0.2.2).

## jax 0.2.1 (October 6 2020)

* [GitHub commits](https://github.com/jax-ml/jax/compare/jax-v0.2.0...jax-v0.2.1).
* Improvements:
  * As a benefit of omnistaging, the host_callback functions are executed (in program
    order) even if the result of the {py:func}`jax.experimental.host_callback.id_print`/
    {py:func}`jax.experimental.host_callback.id_tap` is not used in the computation.

## jax (0.2.0) (September 23 2020)

* [GitHub commits](https://github.com/jax-ml/jax/compare/jax-v0.1.77...jax-v0.2.0).
* Improvements:
  * Omnistaging on by default. See {jax-issue}`#3370` and
    [omnistaging](https://github.com/jax-ml/jax/blob/main/docs/design_notes/omnistaging.md)

## jax (0.1.77) (September 15 2020)

* Breaking changes:
  * New simplified interface for {py:func}`jax.experimental.host_callback.id_tap` (#4101)

## jaxlib 0.1.55 (September 8, 2020)

* Update XLA:
  * Fix bug in DLPackManagedTensorToBuffer (#4196)

## jax 0.1.76 (September 8, 2020)

* [GitHub commits](https://github.com/jax-ml/jax/compare/jax-v0.1.75...jax-v0.1.76).

## jax 0.1.75 (July 30, 2020)

* [GitHub commits](https://github.com/jax-ml/jax/compare/jax-v0.1.74...jax-v0.1.75).
* Bug Fixes:
  * make jnp.abs() work for unsigned inputs (#3914)
* Improvements:
  * "Omnistaging" behavior added behind a flag, disabled by default (#3370)

## jax 0.1.74 (July 29, 2020)

* [GitHub commits](https://github.com/jax-ml/jax/compare/jax-v0.1.73...jax-v0.1.74).
* New Features:
  * BFGS (#3101)
  * TPU support for half-precision arithmetic (#3878)
* Bug Fixes:
  * Prevent some accidental dtype warnings (#3874)
  * Fix a multi-threading bug in custom derivatives (#3845, #3869)
* Improvements:
  * Faster searchsorted implementation (#3873)
  * Better test coverage for jax.numpy sorting algorithms (#3836)

## jaxlib 0.1.52 (July 22, 2020)

* Update XLA.

## jax 0.1.73 (July 22, 2020)

* [GitHub commits](https://github.com/jax-ml/jax/compare/jax-v0.1.72...jax-v0.1.73).
* The minimum jaxlib version is now 0.1.51.
* New Features:
  * jax.image.resize. (#3703)
  * hfft and ihfft (#3664)
  * jax.numpy.intersect1d (#3726)
  * jax.numpy.lexsort (#3812)
  * `lax.scan` and the `scan` primitive support an `unroll`
    parameter for loop unrolling when lowering to XLA
    ({jax-issue}`#3738`).
* Bug Fixes:
  * Fix reduction repeated axis error (#3618)
  * Fix shape rule for lax.pad for input dimensions of size 0. (#3608)
  * make psum transpose handle zero cotangents (#3653)
  * Fix shape error when taking JVP of reduce-prod over size 0 axis. (#3729)
  * Support differentiation through jax.lax.all_to_all (#3733)
  * address nan issue in jax.scipy.special.zeta (#3777)
* Improvements:
  * Many improvements to jax2tf
  * Reimplement argmin/argmax using a single pass variadic reduction. (#3611)
  * Enable XLA SPMD partitioning by default. (#3151)
  * Add support for 0d transpose convolution (#3643)
  * Make LU gradient work for low-rank matrices (#3610)
  * support multiple_results and custom JVPs in jet (#3657)
  * Generalize reduce-window padding to support (lo, hi) pairs. (#3728)
  * Implement complex convolutions on CPU and GPU. (#3735)
  * Make jnp.take work for empty slices of empty arrays. (#3751)
  * Relax dimension ordering rules for dot_general. (#3778)
  * Enable buffer donation for GPU. (#3800)
  * Add support for base dilation and window dilation to reduce window op… (#3803)

## jaxlib 0.1.51 (July 2, 2020)

* Update XLA.
* Add new runtime support for host_callback.

## jax 0.1.72 (June 28, 2020)

* [GitHub commits](https://github.com/jax-ml/jax/compare/jax-v0.1.71...jax-v0.1.72).
* Bug fixes:
  * Fix an odeint bug introduced in the previous release, see
    {jax-issue}`#3587`.

## jax 0.1.71 (June 25, 2020)

* [GitHub commits](https://github.com/jax-ml/jax/compare/jax-v0.1.70...jax-v0.1.71).
* The minimum jaxlib version is now 0.1.48.
* Bug fixes:
  * Allow `jax.experimental.ode.odeint` dynamics functions to close over
    values with respect to which we're differentiating
    {jax-issue}`#3562`.

## jaxlib 0.1.50 (June 25, 2020)

* Add support for CUDA 11.0.
* Drop support for CUDA 9.2 (we only maintain support for the last four CUDA
  versions.)
* Update XLA.

## jaxlib 0.1.49 (June 19, 2020)

* Bug fixes:
  * Fix build issue that could result in slow compiles
    (<https://github.com/tensorflow/tensorflow/commit/f805153a25b00d12072bd728e91bb1621bfcf1b1>)

## jaxlib 0.1.48 (June 12, 2020)

* New features:
  * Adds support for fast traceback collection.
  * Adds preliminary support for on-device heap profiling.
  * Implements `np.nextafter` for `bfloat16` types.
  * Complex128 support for FFTs on CPU and GPU.
* Bug fixes:
  * Improved float64 `tanh` accuracy on GPU.
  * float64 scatters on GPU are much faster.
  * Complex matrix multiplication on CPU should be much faster.
  * Stable sorts on CPU should actually be stable now.
  * Concurrency bug fix in CPU backend.

## jax 0.1.70 (June 8, 2020)

* [GitHub commits](https://github.com/jax-ml/jax/compare/jax-v0.1.69...jax-v0.1.70).
* New features:
  * `lax.switch` introduces indexed conditionals with multiple
    branches, together with a generalization of the `cond`
    primitive
    {jax-issue}`#3318`.

## jax 0.1.69 (June 3, 2020)

* [GitHub commits](https://github.com/jax-ml/jax/compare/jax-v0.1.68...jax-v0.1.69).

## jax 0.1.68 (May 21, 2020)

* [GitHub commits](https://github.com/jax-ml/jax/compare/jax-v0.1.67...jax-v0.1.68).
* New features:
  * {func}`lax.cond` supports a single-operand form, taken as the argument
    to both branches
    {jax-issue}`#2993`.
* Notable changes:
  * The format of the `transforms` keyword for the {func}`jax.experimental.host_callback.id_tap`
    primitive has changed {jax-issue}`#3132`.

## jax 0.1.67 (May 12, 2020)

* [GitHub commits](https://github.com/jax-ml/jax/compare/jax-v0.1.66...jax-v0.1.67).
* New features:
  * Support for reduction over subsets of a pmapped axis using `axis_index_groups`
    {jax-issue}`#2382`.
  * Experimental support for printing and calling host-side Python function from
    compiled code. See [id_print and id_tap](https://docs.jax.dev/en/latest/jax.experimental.host_callback.html)
    ({jax-issue}`#3006`).
* Notable changes:
  * The visibility of names exported from {mod}`jax.numpy` has been
    tightened. This may break code that was making use of names that were
    previously exported accidentally.

## jaxlib 0.1.47 (May 8, 2020)

* Fixes crash for outfeed.

## jax 0.1.66 (May 5, 2020)

* [GitHub commits](https://github.com/jax-ml/jax/compare/jax-v0.1.65...jax-v0.1.66).
* New features:
  * Support for `in_axes=None` on {func}`pmap`
    {jax-issue}`#2896`.

## jaxlib 0.1.46 (May 5, 2020)

* Fixes crash for linear algebra functions on Mac OS X (#432).
* Fixes an illegal instruction crash caused by using AVX512 instructions when
  an operating system or hypervisor disabled them (#2906).

## jax 0.1.65 (April 30, 2020)

* [GitHub commits](https://github.com/jax-ml/jax/compare/jax-v0.1.64...jax-v0.1.65).
* New features:
  * Differentiation of determinants of singular matrices
    {jax-issue}`#2809`.
* Bug fixes:
  * Fix {func}`odeint` differentiation with respect to time of ODEs with
    time-dependent dynamics {jax-issue}`#2817`,
    also add ODE CI testing.
  * Fix {func}`lax_linalg.qr` differentiation
    {jax-issue}`#2867`.

## jaxlib 0.1.45 (April 21, 2020)

* Fixes segfault: {jax-issue}`#2755`
* Plumb is_stable option on Sort HLO through to Python.

## jax 0.1.64 (April 21, 2020)

* [GitHub commits](https://github.com/jax-ml/jax/compare/jax-v0.1.63...jax-v0.1.64).
* New features:
  * Add syntactic sugar for functional indexed updates
    {jax-issue}`#2684`.
  * Add {func}`jax.numpy.linalg.multi_dot` {jax-issue}`#2726`.
  * Add {func}`jax.numpy.unique` {jax-issue}`#2760`.
  * Add {func}`jax.numpy.rint` {jax-issue}`#2724`.
  * Add {func}`jax.numpy.rint` {jax-issue}`#2724`.
  * Add more primitive rules for {func}`jax.experimental.jet`.
* Bug fixes:
  * Fix {func}`logaddexp` and {func}`logaddexp2` differentiation at zero {jax-issue}`#2107`.
  * Improve memory usage in reverse-mode autodiff without {func}`jit`
    {jax-issue}`#2719`.
* Better errors:
  * Improves error message for reverse-mode differentiation of {func}`lax.while_loop`
    {jax-issue}`#2129`.

## jaxlib 0.1.44 (April 16, 2020)

* Fixes a bug where if multiple GPUs of different models were present, JAX
  would only compile programs suitable for the first GPU.
* Bugfix for `batch_group_count` convolutions.
* Added precompiled SASS for more GPU versions to avoid startup PTX compilation
  hang.

## jax 0.1.63 (April 12, 2020)

* [GitHub commits](https://github.com/jax-ml/jax/compare/jax-v0.1.62...jax-v0.1.63).
* Added `jax.custom_jvp` and `jax.custom_vjp` from {jax-issue}`#2026`, see the [tutorial notebook](https://docs.jax.dev/en/latest/notebooks/Custom_derivative_rules_for_Python_code.html). Deprecated `jax.custom_transforms` and removed it from the docs (though it still works).
* Add `scipy.sparse.linalg.cg` {jax-issue}`#2566`.
* Changed how Tracers are printed to show more useful information for debugging {jax-issue}`#2591`.
* Made `jax.numpy.isclose` handle `nan` and `inf` correctly {jax-issue}`#2501`.
* Added several new rules for `jax.experimental.jet` {jax-issue}`#2537`.
* Fixed `jax.experimental.stax.BatchNorm` when `scale`/`center` isn't provided.
* Fix some missing cases of broadcasting in `jax.numpy.einsum` {jax-issue}`#2512`.
* Implement `jax.numpy.cumsum` and `jax.numpy.cumprod` in terms of a parallel prefix scan {jax-issue}`#2596` and make `reduce_prod` differentiable to arbitrary order {jax-issue}`#2597`.
* Add `batch_group_count` to `conv_general_dilated` {jax-issue}`#2635`.
* Add docstring for `test_util.check_grads` {jax-issue}`#2656`.
* Add `callback_transform` {jax-issue}`#2665`.
* Implement `rollaxis`, `convolve`/`correlate` 1d & 2d, `copysign`,
  `trunc`, `roots`, and `quantile`/`percentile` interpolation options.

## jaxlib 0.1.43 (March 31, 2020)

* Fixed a performance regression for Resnet-50 on GPU.

## jax 0.1.62 (March 21, 2020)

* [GitHub commits](https://github.com/jax-ml/jax/compare/jax-v0.1.61...jax-v0.1.62).
* JAX has dropped support for Python 3.5. Please upgrade to Python 3.6 or newer.
* Removed the internal function `lax._safe_mul`, which implemented the
  convention `0. * nan == 0.`. This change means some programs when
  differentiated will produce nans when they previously produced correct
  values, though it ensures nans rather than silently incorrect results are
  produced for other programs. See #2447 and #1052 for details.
* Added an `all_gather` parallel convenience function.
* More type annotations in core code.

## jaxlib 0.1.42 (March 19, 2020)

* jaxlib 0.1.41 broke cloud TPU support due to an API incompatibility. This
  release fixes it again.
* JAX has dropped support for Python 3.5. Please upgrade to Python 3.6 or newer.

## jax 0.1.61 (March 17, 2020)

* [GitHub commits](https://github.com/jax-ml/jax/compare/jax-v0.1.60...jax-v0.1.61).
* Fixes Python 3.5 support. This will be the last JAX or jaxlib release that
  supports Python 3.5.

## jax 0.1.60 (March 17, 2020)

* [GitHub commits](https://github.com/jax-ml/jax/compare/jax-v0.1.59...jax-v0.1.60).
* New features:
  * {py:func}`jax.pmap` has `static_broadcast_argnums` argument which allows
    the user to specify arguments that should be treated as compile-time
    constants and should be broadcasted to all devices. It works analogously to
    `static_argnums` in {py:func}`jax.jit`.
  * Improved error messages for when tracers are mistakenly saved in global state.
  * Added {py:func}`jax.nn.one_hot` utility function.
  * Added {mod}`jax.experimental.jet` for exponentially faster
    higher-order automatic differentiation.
  * Added more correctness checking to arguments of {py:func}`jax.lax.broadcast_in_dim`.
* The minimum jaxlib version is now 0.1.41.

## jaxlib 0.1.40 (March 4, 2020)

* Adds experimental support in Jaxlib for TensorFlow profiler, which allows
  tracing of CPU and GPU computations from TensorBoard.
* Includes prototype support for multihost GPU computations that communicate via
  NCCL.
* Improves performance of NCCL collectives on GPU.
* Adds TopK, CustomCallWithoutLayout, CustomCallWithLayout, IGammaGradA and
  RandomGamma implementations.
* Supports device assignments known at XLA compilation time.

## jax 0.1.59 (February 11, 2020)

* [GitHub commits](https://github.com/jax-ml/jax/compare/jax-v0.1.58...jax-v0.1.59).
* Breaking changes

  * The minimum jaxlib version is now 0.1.38.
  * Simplified {py:class}`Jaxpr` by removing the `Jaxpr.freevars` and
    `Jaxpr.bound_subjaxprs`. The call primitives (`xla_call`, `xla_pmap`,
    `sharded_call`, and `remat_call`) get a new parameter `call_jaxpr` with a
    fully-closed (no `constvars`) jaxpr. Also, added a new field `call_primitive`
    to primitives.
* New features:
  * Reverse-mode automatic differentiation (e.g. `grad`) of `lax.cond`, making it
    now differentiable in both modes ({jax-issue}`#2091`)
  * JAX now supports DLPack, which allows sharing CPU and GPU arrays in a
    zero-copy way with other libraries, such as PyTorch.
  * JAX GPU DeviceArrays now support `__cuda_array_interface__`, which is another
    zero-copy protocol for sharing GPU arrays with other libraries such as CuPy
    and Numba.
  * JAX CPU device buffers now implement the Python buffer protocol, which allows
    zero-copy buffer sharing between JAX and NumPy.
  * Added JAX_SKIP_SLOW_TESTS environment variable to skip tests known as slow.

## jaxlib 0.1.39 (February 11, 2020)

* Updates XLA.

## jaxlib 0.1.38 (January 29, 2020)

* CUDA 9.0 is no longer supported.
* CUDA 10.2 wheels are now built by default.

## jax 0.1.58 (January 28, 2020)

* [GitHub commits](https://github.com/jax-ml/jax/compare/46014da21...jax-v0.1.58).
* Breaking changes

  * JAX has dropped Python 2 support, because Python 2 reached its end of life on
    January 1, 2020. Please update to Python 3.5 or newer.
* New features

  >   > * Forward-mode automatic differentiation (`jvp`) of while loop
  >   ({jax-issue}`#1980`)
  > * New NumPy and SciPy functions:
  >
  >   * {py:func}`jax.numpy.fft.fft2`
  >   * {py:func}`jax.numpy.fft.ifft2`
  >   * {py:func}`jax.numpy.fft.rfft`
  >   * {py:func}`jax.numpy.fft.irfft`
  >   * {py:func}`jax.numpy.fft.rfft2`
  >   * {py:func}`jax.numpy.fft.irfft2`
  >   * {py:func}`jax.numpy.fft.rfftn`
  >   * {py:func}`jax.numpy.fft.irfftn`
  >   * {py:func}`jax.numpy.fft.fftfreq`
  >   * {py:func}`jax.numpy.fft.rfftfreq`
  >   * {py:func}`jax.numpy.linalg.matrix_rank`
  >   * {py:func}`jax.numpy.linalg.matrix_power`
  >   * {py:func}`jax.scipy.special.betainc`
  > * Batched Cholesky decomposition on GPU now uses a more efficient batched
  >   kernel.

### Notable bug fixes

* With the Python 3 upgrade, JAX no longer depends on `fastcache`, which should
  help with installation.
