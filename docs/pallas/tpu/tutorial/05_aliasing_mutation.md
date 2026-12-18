---
jupytext:
  formats: ipynb,md:myst
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.16.4
kernelspec:
  display_name: Python 3 (ipykernel)
  language: python
  name: python3
---

(pallas-tpu-tutorial-05-aliasing-mutation)=
# Chapter 5: Aliasing and Mutation

<!--* freshness: { reviewed: '2026-11-11' } *-->

In standard JAX, functions are pure and arrays are immutable. Kernels, however,
operate on data represented as mutable references (`Ref`s), allowing you to
mutate buffers in place. Whenever mutation is allowed, **aliasing**—having two
`Ref`s refer to the same underlying memory buffer—becomes a central concern,
because writes through one `Ref` can affect reads through another.

Working with `Ref`s on TPUs also comes with an important restriction: **you
cannot read or write directly to `Ref`s that reside in HBM**. Attempting to do
`x = x_ref[...]` or `o_ref[...] = x` on an HBM reference is not supported.
Instead, you must use memory operations like `pltpu.sync_copy` to move data
between HBM and VMEM (or SMEM). Once the data is in VMEM, you can read and write
it directly.

{func}`pl.kernel <jax.pallas.kernel>` supports two main ways to
work with mutable references:

1.  **Passed-in Refs:** References passed as explicit arguments to the kernel.
2.  **Closed-over Refs:** References defined in the scope outside the kernel
    that the kernel function closes over.

At the `pl.kernel` boundary, Pallas forbids aliasing a `Ref` across inputs:
passing the same `Ref` more than once as an argument—or closing over a `Ref`
that is also passed as an argument—raises a `NotImplementedError`. (Later in
this chapter, we contrast this with `emit_pipeline`, which *does* allow passing
the same HBM `Ref` twice and requires extra care.)

## Mutating Passed-in Refs

You can pass mutable `Ref`s into a kernel and mutate them in place:

* **Read-only inputs (`jax.Array`) and fresh outputs (`out_type`):** For inputs
  the kernel only reads (like `x` below), `pl.kernel` accepts a plain
  `jax.Array` and automatically exposes it inside the kernel as a read-only HBM
  `Ref`. When you want a new output array, you normally let `pl.kernel`
  allocate it via `out_type`.
* **In-place mutation (`jax.Ref`):** Create and pass an explicit `jax.Ref`
  (like `o_ref`) when you want the kernel to **mutate an existing buffer in
  place**—for example, updating a slice, accumulating across kernel
  invocations, or reusing pre-allocated memory.

In the example below, `jax.empty_ref` allocates an uninitialized mutable `Ref`,
the kernel performs an HBM-to-HBM `pltpu.sync_copy` (since we cannot compute
directly on HBM `Ref`s), and `jax.freeze` invalidates the `Ref` and returns its
final value as an immutable `jax.Array`:

```{code-cell}
import jax
from jax import pallas as pl
from jax.pallas import tpu as pltpu


@jax.jit
def fn(x: jax.Array) -> jax.Array:
  # Read-only inputs can stay plain arrays; allocate an explicit mutable Ref
  # for the buffer we want to update in place.
  o_ref = jax.empty_ref(jax.typeof(x))

  def run(x_ref: jax.Ref, o_ref: jax.Ref):
    pltpu.sync_copy(x_ref, o_ref)

  mesh = pltpu.TensorCoreMesh(axis_name='core', num_cores=1)
  # pl.kernel wraps `x` as a read-only Ref and mutates `o_ref` in place.
  pl.kernel(run, mesh=mesh)(x, o_ref)
  return jax.freeze(o_ref)
```

## Closing over `Ref`s

Another option with `pl.kernel` is to close over `Ref`s defined outside the
kernel function. Passed-in and closed-over `Ref`s have the same semantics, so
choosing between them is largely a matter of style: closing over avoids
threading extra arguments through inline or multi-mesh kernels, whereas passing
`Ref`s in keeps the kernel signature explicit and reusable.

For standard TPU arrays, `Ref`s created without an explicit `memory_space`
(`jax.new_ref` or `jax.empty_ref`) reside in HBM. Before performing compute on
them, we must copy their data into VMEM—for example, into the `x_vmem` and
`o_vmem` scratch buffers allocated via `scratch_types` below:

```{code-cell}
@jax.jit
def fn_closing_over(x: jax.Array) -> jax.Array:
  # Create Refs outside the kernel
  x_ref = jax.new_ref(x)
  o_ref = jax.empty_ref(jax.typeof(x))

  def kernel(x_vmem: jax.Ref, o_vmem: jax.Ref):
    # We close over x_ref and o_ref from the outer scope
    pltpu.sync_copy(x_ref, x_vmem)
    o_vmem[...] = x_vmem[...] + 1
    pltpu.sync_copy(o_vmem, o_ref)

  tc_mesh = pltpu.TensorCoreMesh(axis_name='core', num_cores=1)
  pl.kernel(
      kernel,
      mesh=tc_mesh,
      scratch_types=[pltpu.VMEM.like(x), pltpu.VMEM.like(x)],
  )()  # Mutates o_ref!

  return jax.freeze(o_ref)
```

## Aliasing with `emit_pipeline`

Unlike `pl.kernel`,
{func}`pltpu.emit_pipeline <jax.pallas.tpu.emit_pipeline>`—which schedules
pipelined HBM↔VMEM block transfers across an iteration grid (see the
{ref}`TPU pipelining guide <pallas_tpu_pipelining>`)—does allow passing the
same HBM `Ref` more than once, for example when a buffer serves as both an
input and an output for an in-place update.

Even though you pass the *same* HBM `Ref` for multiple operands, `emit_pipeline`
allocates a VMEM staging buffer independently for each HBM operand spec without
checking whether two operands share an underlying HBM `Ref`. As a result, the
body function receives **distinct, separate buffers in VMEM**—they are *not*
aliased in VMEM.

Consider adding 1 to a matrix in place:

```{code-cell}
def add_one_body(step: pltpu.PipelineStep, x_vmem: jax.Ref, o_vmem: jax.Ref):
  del step
  # Inside the body, x_vmem and o_vmem are DISTINCT buffers in VMEM,
  # even though they are backed by the same HBM Ref.
  o_vmem[...] = x_vmem[...] + 1


def inplace_add_kernel(x_hbm: jax.Ref):
  pltpu.emit_pipeline(
      add_one_body,
      grid=(x_hbm.shape[0] // 128, x_hbm.shape[1] // 128),
      in_specs=[pl.BlockSpec((128, 128), lambda i, j: (i, j))],
      out_specs=pl.BlockSpec((128, 128), lambda i, j: (i, j)),
      _explicit_indices=True,
  )(x_hbm, x_hbm)  # Passing x_hbm twice!
```

This example **does work** because each `(128, 128)` block is visited once: the
block is fetched from HBM into `x_vmem`, incremented into `o_vmem`, and written
back to HBM from `o_vmem`. However, because `x_vmem` and `o_vmem` are separate
buffers:

1.  `x_vmem` holds the block copied from HBM for the current iteration.
2.  `o_vmem` is a separate buffer that is copied *back* to HBM after the
    iteration completes.
3.  At any point during the iteration, they can hold different values.

Because they are independent staging buffers for the same underlying HBM data,
code that expects a write to `o_vmem` to be immediately visible through `x_vmem`
in the same iteration (for instance, writing `o_vmem[...] = ...` and then
reading `x_vmem[...]`) will read stale data instead of the updated value.

Furthermore, be careful if the pipeline **revisits** the same HBM block across
different iterations. Targeting the same output block on **consecutive**
iterations (as in matrix multiplication accumulating along a reduction axis) is
supported: `emit_pipeline` keeps that output window resident in VMEM until the
block index changes. By contrast, returning to the same HBM block on a **later,
non-consecutive** iteration—or reading an input block whose HBM region was
written through an aliased output `Ref`—is unsafe in general. Write-backs are
asynchronous copies that overlap subsequent iterations (not awaited until later
steps), and future input blocks are prefetched ahead of time, so a later read
is not guaranteed to observe an earlier write unless the visits are separated
by enough grid steps (at least the input plus output buffer counts minus 1—3
with default double buffering, assuming no lookahead) for the write-back to
land before the re-fetch begins.

```{seealso}
* {ref}`Working with Refs <pallas_refs>`: Pallas `Ref` views (`.at`, `reshape`, `transpose`, `bitcast`), memory spaces, and `scratch_types`.
* {ref}`Stateful computations in JAX <jax-101-refs>`: Creating, mutating, and freezing `Ref`s (`jax.new_ref`, `jax.empty_ref`, `jax.freeze`).
* {ref}`Pallas Async Operations <pallas_async>`: Buffer lifetimes, aliasing rules, and defensive copies across asynchronous kernels.
```
