<!-- Copyright 2026 The JAX Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License. -->

# JAX Code Review Style Guide

Focus on high-signal, concrete issues (correctness, JAX semantics, numerical stability, performance, and test quality). Skip trivial formatting or style nits already enforced by linters.

## 1. Abstraction, Reuse & API Design

- **Right abstraction layer:** Check whether a fix belongs in a shared `lax` primitive or utility rather than patching a single caller. When changing a shared helper, verify that other callers' invariants are preserved.
- **Reuse & consolidation:** Check whether an equivalent implementation already exists in `jax._src` (e.g., `jax.scipy`, `jax.nn`, or sibling modules) and can be reused rather than duplicated.
- **Input validation & errors:** Validate array inputs with `check_arraylike` (passing the public API name) and user-provided dtypes with `dtypes.check_and_canonicalize_user_dtype`. Avoid leaking internal helper names in user-facing error messages.
- **API discipline & hygiene:** Question unnecessary API surface or `_unsafe_*` escape hatches when existing abstractions suffice. Flag stale `# TODO` comments resolved by the PR and comments that merely narrate PR review history.

## 2. JAX Semantics, Tracing & Types

- **No trace-dependent branching:** Flag code that branches behavior on whether a value is traced (e.g., `isinstance(x, core.Tracer)` or `core.is_concrete(x)`), as differing eager vs. traced paths break `jit`, `vmap`, and `grad` semantics.
- **Transformations & polymorphism:** Check behavior under `@jax.jit`, `jax.vmap`, symbolic/dynamic shapes, and `jax_enable_x64` (`float32`/`float64`, `int32`/`int64`). Flag Python control flow on traced values (`ConcretizationTypeError`) or missing `core.eval_context()` / `jax.ensure_compile_time_eval()`.
- **Eager array fast paths:** Prefer `isinstance(x, ArrayImpl)` over `isinstance(x, jax.Array)` when checking for standard materialized arrays, since `jax.Array` also matches tracers and specialized subclasses.
- **Dtype promotion & precision:**
  - Do not locally override `jax.numpy_dtype_promotion('standard')` in library code; separate explicit casting from implicit promotion.
  - Question silent upcasting of `float16`/`bfloat16` inputs or intermediates to `float32`: in JAX, choosing a low-precision dtype opts into its range and precision limits.
  - Reserve `lax._const` for `lax` primitives; use plain Python literals for `jnp` ops.

## 3. Idiomatic Primitives, Performance & Lowering

- **Idiomatic primitives:** Prefer idiomatic primitives (`lax.unstack`, `lax.sort_key_val`, `lax.polynomial`/`jnp.polyval`, `jnp.where`, broadcasting) over manual slicing/concatenation loops that create unnecessary intermediates.
- **`jnp.where` / `lax.select` evaluate both branches:** Hoist shared gathers and expensive operations outside `where`, avoid eagerly evaluating heavy loops in both branches, and clamp inputs in unselected branches so their VJPs cannot produce `0.0 * (±inf) = NaN`.
- **Accelerator lowering:** Flag large Python loops that unroll into bloated HLO when `lax.fori_loop` or `lax.scan` is appropriate, and avoid data-dependent `lax.cond(jnp.all(...))` shortcuts inside elementwise ops (which break SPMD sharding and XLA fusion).

## 4. Autodiff & Numerical Corner Cases

- **Autodiff & boundary inputs:** Check `jvp`/`vjp` rules (`SymbolicZero`, zero cotangents, non-differentiable args) and boundary inputs: `NaN`, `±inf`, signed zero (`-0.0`), zero-length axes, `0D` scalars, and complex dtypes.
- **Numerical stability:** Watch for avoidable overflow/underflow in `float32` (e.g., combining `gamma`/`exp` terms in log-space) and ensure `NaN`-masking in multi-argument JVP/VJP rules does not silently corrupt coupled directional derivatives.

## 5. Test Audit (`jtu.JaxTestCase` Idioms)

- **Parameterization & vectorization:** Avoid `for` loops over test parameters or assertions; prefer `@jtu.sample_product(...)`, vectorized inputs, or set assertions. Avoid branching on parameters inside parameterized tests.
- **Extend existing tests:** When fixing a bug in a generic code path, prefer extending existing `@jtu.sample_product` tests (or `interesting_points` in `tests/numerics`) over adding narrow standalone regression tests. Match test complexity to bug scope.
- **Standard helpers & tolerances:** Prefer `self._CheckAgainstNumpy`, `self._CompileAndCheck`, and `jtu.check_grads` over hard-coded float literals or manual finite differences. Use dtype-keyed tolerances (`rtol={np.float32: 1e-4, np.float64: 1e-5}`) rather than inline `if dtype == ...` ternaries.
- **Decompositions & assertions:** For non-unique matrix decompositions (`eigh`, `svd`, `schur`, `qr`), check reconstruction and canonical structural invariants rather than raw signs. Do not slice away boundary/tail elements in assertions.
- **Strict promotion & hygiene:** Never disable strict promotion in tests (`@jax.numpy_dtype_promotion('standard')`) to work around implementation issues. Do not subclass `jax.Array` or assert object identity (`is`/`assertIs`) on JAX arrays in tests.

## 6. `jaxlib` & Compatibility

- **Version skew:** When changing or removing `jaxlib` C++/nanobind entrypoints called from `jax`, preserve compatibility across `_minimum_jaxlib_version` (guarding new `jax` with `jaxlib_extension_version` and keeping compatibility stubs with a `# TODO` until the minimum version advances).
- **Auto-generated stubs:** Flag unrelated manual edits to auto-generated `jaxlib/**/*.pyi` stub files.

## 7. What Not to Flag

- Device-specific test tolerance guards (e.g., `if jtu.test_device_matches(['tpu'])`).
- Using `assertAllClose` instead of exact bitwise `assertArraysEqual` for floating-point batching tests.
- Absence of `jax.debug_nans` or `jax.disable_jit` workarounds/tests for standard numerical implementations.
- Omitting `tests/numerics` (`check_nary_precision`) when a function's valid domain discards most random full-range samples.
