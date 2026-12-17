---
jupytext:
  formats: ipynb,md:myst
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.19.6
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# Fuser API: Fuse operations around kernels

This guide walks through the Pallas Fuser API (`jax.pallas.fuser`), which lets you fuse ordinary JAX operations before and after a Pallas kernel so they run inside the kernel's pipeline on VMEM without writing extra hand-fused kernel variants.

## Why kernel fusion?

A hand-written Pallas kernel is opaque to XLA. Because XLA sees the kernel as a custom call, it cannot fuse surrounding JAX code into it, so every intermediate array that crosses the kernel boundary makes a round trip through HBM.

Consider a feed-forward layer with `int8` weights (`x` of shape `(M, K)` in `bfloat16`, `w_q` of shape `(K, N)` in `int8`, per-column scale `w_scale` of shape `(1, N)` in `bfloat16`, and bias `b` of shape `(1, N)` in `float32`):

```python
w = w_q.astype(jnp.bfloat16) * w_scale   # dequantize weights
y = matmul(x, w)                         # Pallas kernel (f32 output)
out = jax.nn.relu(y + b)                 # bias and ReLU
```

Without Pallas fusion, this runs as three separate passes over HBM:

1. An XLA fusion reads `w_q` (`int8`) and writes dequantized `w` (`bfloat16`).
2. The Pallas kernel reads `x` and `w` (`bfloat16`), and writes `y` (`float32`).
3. A second XLA fusion reads `y` (`float32`) and writes `out` (`float32`).

Counting only the large arrays (assuming the kernel streams weights once, as when `M` is small during autoregressive decoding):

| HBM traffic (bytes) | Unfused | Fused |
|---|---|---|
| Weights | `K·N` (read `int8`) + `2·K·N` (write `bf16`) + `2·K·N` (read `bf16`) = `5·K·N` | `K·N` |
| Output | `4·M·N` (write `y`) + `4·M·N` (read `y`) + `4·M·N` (write `out`) = `12·M·N` | `4·M·N` |

Writing hand-fused variants like `dequant_matmul_bias_relu` does not scale: models vary across prologues (`int8`/`int4` weights, block scales, transposes, buffer slices) and epilogues (activations, residuals, output quantization), causing a combinatorial explosion of kernels or flags. With `jax.pallas.fuser`, the kernel author writes `matmul` once with fusion hooks, and callers write plain JAX around it.

```{code-cell}
import functools
from typing import Any

import jax
import jax.numpy as jnp
from jax import pallas as pl
from jax.pallas import fuser
from jax.pallas import tpu as pltpu
import numpy as np
```

## Kernel-side API: a fusible quantized matmul

Let's see this API in action. Below, we implement the quantized matmul from above using `pl.kernel` and `pltpu.emit_pipeline`. To keep the walkthrough focused, this kernel does not tile the contraction dimension `K`; for a full `K`-reduction pipelined matmul with accumulation in VMEM scratch and scalar prefetch, see [tpu_fusible_matmul_test.py](https://github.com/jax-ml/jax/blob/main/tests/pallas/tpu_fusible_matmul_test.py).

### The in-pipeline body

A matmul kernel using the fusion API looks a lot like the unfused version. As before, we run a `matmul_body` once per grid step inside `pltpu.emit_pipeline` . As before, this body function receives arguments representing its inputs and outputs in VMEM. But these aren't the arguments we'll be multiplying directly. Rather, they're the arguments to whatever functions `x_fn` and `w_fn` we might want to precompose with our matrix multiplication. Because there could be multiple such arguments, these are passed as *pytrees* of refs rather than single refs. Our `matmul_body` will take in these input callback functions `x_fn` and `w_fn`, along with an output callback function that will be given the output of our matmul. Callack functions have signature `(pids, scalar_prefetch, fusion_vals, *kernel_outputs)`. They take and return **values** rather than refs.

```{code-cell}
def matmul_body(
    step: pltpu.PipelineStep,
    x_fusion_refs,
    w_fusion_refs,
    out_fusion_refs,
    o_refs,
    *,
    x_fn: Any,
    w_fn: Any,
    out_fn: Any,
):
  pids = step.index

  # Evaluate input fusions to produce one (bm, K) block of x and (K, bn) of w.
  x_vals = jax.tree.map(lambda r: r.get(), x_fusion_refs)
  w_vals = jax.tree.map(lambda r: r.get(), w_fusion_refs)
  x = x_fn(pids, (), x_vals)  # () = no scalar prefetch
  w = w_fn(pids, (), w_vals)

  # Core matmul on VMEM blocks.
  acc = jnp.dot(x, w, preferred_element_type=jnp.float32)

  # Evaluate the output fusion (epilogue) on the f32 accumulator block.
  out_vals = jax.tree.map(lambda r: r.get(), out_fusion_refs)
  out = out_fn(pids, (), out_vals, acc)

  # Store every leaf of the output fusion result into its pipelined output ref.
  jax.tree.map(lambda r, v: r.set(v), o_refs, out)
```

### The `fusible` kernel wrapper

Once we have the matmul body, we can set up a jax function to call it with `pltpu.emit_pipeline` and `pl.kernel`. There are several big differences between the fused and unfused versions, however:

- The function is wrapped in  `@fuser.fusible`, which sets up the underlying fusion machinery. 
- The arguments are of type `fuser.Fusion[[], jax.Array]` rather than `jax.Array`. We can extract the input and output callback functions and their arguments from these `fuser.Fusion` values using the `fuser.get_fusion_values` function.
- The `in_specs` argument to `emit_pipeline` must be passed special *fusion specs*, not the BlockSpecs we're used to. To translate an ordinary BlockSpec into a fusion spec, we use the `fuser.pull_block_spec` function. 
- Similarly, the `out_specs` argument must be passed the fusion version of a BlockSpec as well. For this we use `fuser.push_pull_block_spec`.

```{code-cell}
@fuser.fusible
def matmul(
    x: fuser.Fusion[[], jax.Array],
    w: fuser.Fusion[[], jax.Array],
    out: fuser.Fusion[[jax.Array], jax.Array] | None = None,
    *,
    bm: int = 128,
    bn: int = 128,
) -> jax.Array:
  m, k = x.shape
  _, n = w.shape
  grid = (m // bm, n // bn)
  acc_type = jax.ShapeDtypeStruct((m, n), jnp.float32)

  if out is None:
    out = lambda acc: acc

  # 1. Logical tiling for the unfused kernel operands and output.
  x_spec = pl.BlockSpec((bm, k), lambda i, j: (i, 0))
  w_spec = pl.BlockSpec((k, bn), lambda i, j: (0, j))
  acc_spec = pl.BlockSpec((bm, bn), lambda i, j: (i, j))

  # 2. Extract closed-over arrays from input and output fusions.
  x_fn, x_fusion_vals, _ = fuser.get_fusion_values(x)
  w_fn, w_fusion_vals, _ = fuser.get_fusion_values(w)
  out_fn, out_fusion_vals, _ = fuser.get_fusion_values(out, acc_type)

  # 3. Derive BlockSpecs and block-level callbacks.
  x_fn, (x_fusion_specs,), _ = fuser.pull_block_spec(
      x_fn, x_spec, grid_len=len(grid)
  )(x_fusion_vals)
  w_fn, (w_fusion_specs,), _ = fuser.pull_block_spec(
      w_fn, w_spec, grid_len=len(grid)
  )(w_fusion_vals)
  out_fn, out_fusion_specs, _, out_type, out_spec = fuser.push_pull_block_spec(
      out_fn, acc_spec, grid_len=len(grid)
  )(out_fusion_vals, acc_type)

  # 4. Launch with pl.kernel + pltpu.emit_pipeline.
  def body(x_fusion_refs, w_fusion_refs, out_fusion_refs, o_refs):
    pltpu.emit_pipeline(
        functools.partial(
            matmul_body, x_fn=x_fn, w_fn=w_fn, out_fn=out_fn
        ),
        grid=grid,
        in_specs=(x_fusion_specs, w_fusion_specs, out_fusion_specs),
        out_specs=(out_spec,),
        core_axis_name='core',
        dimension_semantics=(pltpu.PARALLEL, pltpu.PARALLEL),
        _explicit_indices=True,
    )(x_fusion_refs, w_fusion_refs, out_fusion_refs, o_refs)

  return pl.kernel(
      body,
      out_type=(out_type,),
      mesh=pltpu.TensorCoreMesh(axis_name='core'),
  )(x_fusion_vals, w_fusion_vals, out_fusion_vals)[0]
```

## User-side API (`@fuser.fuse`)

On the caller side, decorate ordinary JAX code with `@fuser.fuse`.

```{code-cell}
k0, k1, k2, k3 = jax.random.split(jax.random.key(0), 4)
x = jax.random.normal(k0, (512, 256), jnp.bfloat16)
w_q = jax.random.randint(k1, (256, 1024), -127, 127, jnp.int8)
w_scale = jax.random.normal(k2, (1, 1024), jnp.bfloat16) * 0.01
b = jax.random.normal(k3, (1, 1024), jnp.float32)


@jax.jit
@fuser.fuse
def ffn_up(x, w_q, w_scale, b):
  w = w_q.astype(jnp.bfloat16) * w_scale  # input fusion: dequantize in VMEM
  y = matmul(x, w)                        # fusible Pallas kernel
  return jax.nn.relu(y + b)               # output fusion: bias + ReLU in VMEM


out = ffn_up(x, w_q, w_scale, b)
expected = jax.nn.relu(
    jnp.dot(
        x,
        w_q.astype(jnp.bfloat16) * w_scale,
        preferred_element_type=jnp.float32,
    )
    + b
)
np.testing.assert_allclose(out, expected, atol=1e-2, rtol=1e-2)

# Outside @fuser.fuse, matmul behaves like an ordinary function.
w_bf16 = w_q.astype(jnp.bfloat16) * w_scale
np.testing.assert_allclose(
    jax.jit(matmul)(x, w_bf16),
    jnp.dot(x, w_bf16, preferred_element_type=jnp.float32),
    atol=1e-2,
    rtol=1e-2,
)
```

### Shape-changing fusions

Because `fuser` registers per-primitive rules that track dimension transformations, fusions can also reshape the operand and result geometry (slices, concatenations, transposes). The snippet below inspects the `BlockSpec`s produced for a `dynamic_slice` + `concatenate` input fusion and a transpose output fusion, then runs them end-to-end through `matmul`.

```{code-cell}
a = jax.random.normal(jax.random.key(10), (256, 256), jnp.bfloat16)
b_stack = jax.random.normal(jax.random.key(11), (4, 256, 256), jnp.bfloat16)
w_small = jax.random.normal(jax.random.key(12), (256, 256), jnp.bfloat16)


def input_fusion(a, b_stack):
  b2 = jax.lax.dynamic_slice(b_stack, (2, 0, 0), (1, 256, 256))[0]  # (256, 256)
  return jnp.concatenate([a, b2], axis=0)                           # (512, 256)


def output_fusion(y):
  return y.T                                                        # (256, 512)


def block_idx(spec, i, j):
  return tuple(int(c) for c in spec.index_map(i, j))


# Before fusion: BlockSpecs `matmul` uses on a (4, 2) grid.
x_spec = pl.BlockSpec((128, 256), lambda i, j: (i, 0))
acc_spec = pl.BlockSpec((128, 128), lambda i, j: (i, j))
assert block_idx(x_spec, 3, 1) == (3, 0)

# Pulling through the input fusion produces one BlockSpec per captured array.
x_fn, x_fusion_vals, _ = fuser.get_fusion_values(
    lambda: input_fusion(a, b_stack)
)
assert [v.shape for v in x_fusion_vals] == [(4, 256, 256), (256, 256)]
_, ((b_spec, a_spec),), _ = fuser.pull_block_spec(x_fn, x_spec, grid_len=2)(
    x_fusion_vals
)
assert b_spec.block_shape == (None, 128, 256)  # dynamic_slice squeezes dim 0
assert block_idx(b_spec, 3, 1) == (2, 1, 0)    # slice 2, row 3 - 2 = 1
assert a_spec.block_shape == (128, 256)
assert block_idx(a_spec, 1, 1) == (1, 0)       # top half reads `a` directly
assert block_idx(a_spec, 3, 1) == (1, 0)       # bottom half: clamped, unused

# Pushing through the output fusion transposes the output shape and index map.
acc_type = jax.ShapeDtypeStruct((512, 256), jnp.float32)
out_fn, out_fusion_vals, _ = fuser.get_fusion_values(output_fusion, acc_type)
_, _, _, out_type, out_spec = fuser.push_pull_block_spec(
    out_fn, acc_spec, grid_len=2
)(out_fusion_vals, acc_type)
assert out_type.shape == (256, 512)
assert block_idx(out_spec, 3, 0) == (0, 3)


# End-to-end execution check.
@jax.jit
@fuser.fuse
def fused_shape_change(a, b_stack, w_small):
  return output_fusion(matmul(input_fusion(a, b_stack), w_small))


out_sc = fused_shape_change(a, b_stack, w_small)
expected_sc = output_fusion(
    jnp.dot(
        input_fusion(a, b_stack), w_small, preferred_element_type=jnp.float32
    )
)
np.testing.assert_allclose(out_sc, expected_sc, atol=1e-2, rtol=1e-2)
```

## How it works

Everything above is driven by two halves of the fuser:

1. **Capture** (`@fuser.fuse` and `@fuser.fusible`): Traces the user's whole-array function, locates the single fusible kernel call, and cuts the computation there. Operations feeding each operand become an *input fusion*; operations consuming the kernel's result become an *output fusion*. Both are passed to the kernel wrapper as `fuser.Fusion` callbacks.
2. **Blocking** (`get_fusion_values`, `pull_block_spec`, `push_block_spec`, `push_pull_block_spec`): A Pallas kernel never sees whole arrays — at each grid step it operates on one tile (*block*) per operand in VMEM, described by a `BlockSpec` `(block_shape, index_map)`. The fuser turns whole-array fusions into block-level functions and derives the `BlockSpec` for every captured array:
   * **Pull** flows backward through an input fusion: given the kernel's demand for a block of `w`, derive which blocks of `w_q` and `w_scale` determine it.
   * **Push, then pull** handles an output fusion: push the kernel's output `BlockSpec` forward to find the final output `BlockSpec`, then pull backward to derive `BlockSpec`s for any epilogue side inputs (like `b`).

Inside the compiled program, input and output fusions run directly inside the pipeline compute body on VMEM:

```text
         HBM inputs (e.g. `x`, `w_q`, `w_scale`, `b`)
                         |
                         |  Pipelined DMA copy-in
                         v
              Input fusion ops (VMEM)
            + Core Pallas kernel body
            + Output fusion ops (VMEM)
                         |
                         |  Pipelined DMA copy-out
                         v
                  HBM outputs (`out`)
```

### Block locality

Pulling requires each operation to be *block-local*: every block of the output must depend on one rectangular block of each operand, at a position determined by the output block index:

| Operation | Result block | Operand block |
|---|---|---|
| Elementwise (`exp`, `relu`, `+`, `*`, casts) | `(bm, bn)` at `(i, j)` | `(bm, bn)` at `(i, j)` |
| Broadcast `(1, N) -> (M, N)` | `(bm, bn)` at `(i, j)` | `(1, bn)` at `(0, j)` |
| Transpose | `(bm, bn)` at `(i, j)` | `(bn, bm)` at `(j, i)` |
| Static slice `a[s:s+M]` | `(bm, bn)` at `(i, j)` | `(bm, bn)` at `(i + s // bm, j)` if `s % bm == 0` |
| `a.sum(axis=1)`, `a: (M, K)` | `(bm,)` at `(i,)` | `(bm, K)` at `(i, 0)` (full reduced axis) |
| 2D `lhs @ rhs`, `(M, K) @ (K, N)` | `(bm, bn)` at `(i, j)` | `lhs`: `(bm, K)` at `(i, 0)`; `rhs`: `(K, bn)` at `(0, j)` |

Operations that are not block-local along a tiled axis — such as `cumsum`, `sort`, FFTs, or arbitrary gathers — can only fuse if the block spans that entire axis. A static slice must start on a block boundary (`s % bm == 0`), and `lax.dynamic_slice` fuses when its runtime start index is hoisted via [scalar prefetch](#scalar-prefetch-in-index-maps).

### Recomputation trade-off

Fusion trades HBM bandwidth for on-chip recomputation. Because the kernel invokes input fusions whenever a grid step consumes a block, a matmul over an `(M // bm, N // bn)` grid dequantizes each weight block `(0, j)` once for every row block `i` (`M // bm` times). For cheap prologues in memory-bound kernels, this saves substantial HBM traffic; for expensive prologues in compute-bound kernels, it may be faster not to fuse. Output fusions typically run once per output block when writing back, so they add no recomputation.

## Other topics

### Scalar prefetch in index maps

The `matmul` kernel above cannot fuse an operand that is indexed dynamically:

```python
@jax.jit
@fuser.fuse
def matmul_dynamic(x_stack, idx, w_q):
  return matmul(x_stack[idx], w_q.astype(jnp.bfloat16))

matmul_dynamic(x_stack, 3, w_q)
# ValueError: Fusion x_fn prefetches 1 scalars but was given 0
```

`idx` is a traced value, so the fuser classifies it as a *scalar prefetch* value rather than a regular array operand, and `get_fusion_values` returns it as its third result — which `matmul` throws away (`x_fn, x_fusion_vals, _ = fuser.get_fusion_values(x)`). The pulled index map still expects that scalar, so the call to `x_fn(pids, (), x_vals)` in `matmul_body` passes an empty scalar-prefetch tuple and fails. Nothing about the dynamic index is unfusible; the kernel simply has to plumb the scalar through.

The rest of this section uses a deliberately minimal kernel — it just doubles its operand — so the prefetch plumbing is not buried under matmul machinery. The caller fuses the same dynamic index into it: `double_with_sp(x_stack[idx])`, where `x_stack` has shape `(4, 256, 256)` and `idx` is a runtime value. The input fusion is `x_stack[idx]`, so block `(i, j)` of the kernel operand lives at block `(idx, i, j)` of `x_stack`.

That leading index is only known at runtime, so it cannot be baked into the `index_map` the way a static slice offset can. Index maps run on the scalar core to compute DMA addresses for each grid step; a value they read must already be in SMEM. *Scalar prefetch* is the mechanism for getting it there: the scalar is copied into SMEM once before the pipeline starts, and the index map reads it from that SMEM ref.

Concretely:

* `get_fusion_values` extracts the traced scalar as its third return value (`x_sp`).
* `pull_block_spec` is given `scalar_prefetch_handler=fuser.make_scalar_prefetch_handler(0)`, telling it that pulled index maps may use the scalar-prefetch argument at position `0`.
* The kernel copies the scalars into SMEM scratch with `pltpu.sync_copy`, then `fuser.block_spec_with_prefetch` binds those SMEM refs onto the pulled `BlockSpec`s so the pipeline's index maps can read them.
* `output_fusion_prefix=False` on `fusible` disables output fusion, since this kernel does not support an epilogue.

```{code-cell}
def double_body_with_sp(
    step: pltpu.PipelineStep,
    x_fusion_refs,
    o_ref,
    *,
    x_scalar_prefetch,
    x_fn: Any,
):
  x_fusion_vals = jax.tree.map(lambda r: r.get(), x_fusion_refs)
  x = x_fn(step.index, (x_scalar_prefetch,), x_fusion_vals)
  o_ref[...] = 2 * x


@functools.partial(fuser.fusible, output_fusion_prefix=False)
def double_with_sp(
    x: fuser.Fusion[[], jax.Array],
    _out_fusion: None = None,
    *,
    bm: int = 128,
    bn: int = 128,
) -> jax.Array:
  m, n = x.shape
  grid = (m // bm, n // bn)
  spec = pl.BlockSpec((bm, bn), lambda i, j, *_: (i, j))

  x_fn, x_fusion_values, x_sp = fuser.get_fusion_values(x)
  x_fn, (x_fusion_specs,), _ = fuser.pull_block_spec(
      x_fn,
      spec,
      scalar_prefetch_handler=fuser.make_scalar_prefetch_handler(0),
      grid_len=len(grid),
  )(x_fusion_values)

  # Pallas TPU does not support 0-D SMEM buffers, so reshape scalars to (1,).
  scalar_prefetch = jax.tree.map(lambda s: s[None], (x_sp,))

  def body(x_fusion_refs, sp_refs, out_ref, sp_smem_refs):
    pltpu.sync_copy(sp_refs, sp_smem_refs)
    in_specs_ = fuser.block_spec_with_prefetch((x_fusion_specs,), sp_smem_refs)
    pltpu.emit_pipeline(
        functools.partial(
            double_body_with_sp, x_scalar_prefetch=sp_smem_refs[0], x_fn=x_fn
        ),
        grid=grid,
        in_specs=in_specs_,
        out_specs=spec,
        core_axis_name='core',
        dimension_semantics=(pltpu.PARALLEL, pltpu.PARALLEL),
        _explicit_indices=True,
    )(x_fusion_refs, out_ref)

  return pl.kernel(
      body,
      out_type=jax.ShapeDtypeStruct((m, n), x.dtype),
      mesh=pltpu.TensorCoreMesh(axis_name='core'),
      scratch_types=[jax.tree.map(pltpu.SMEM.like, scalar_prefetch)],
  )(x_fusion_values, scalar_prefetch)


x_stack = jax.random.normal(jax.random.key(20), (4, 256, 256), jnp.float32)


@jax.jit
@fuser.fuse
def fused_double_with_sp(x_stack, idx):
  return double_with_sp(x_stack[idx])


out_sp = fused_double_with_sp(x_stack, 3)
np.testing.assert_allclose(out_sp, x_stack[3] * 2.0, atol=1e-5)
```

### Custom fusions (`@fuser.custom_fusion`)

`@fuser.custom_fusion` wraps a normal JAX function as an opaque primitive with custom fuser rules. This is useful when:

1. A fusion uses a primitive — or a composite op whose decomposition lowers to a primitive (for example, `jax.nn.softplus`, which lowers to `neg`) — that lacks built-in fuser rules. The fuser only needs rules at the top level of the fusion; anything Pallas can lower is allowed inside `def_eval_rule`.
2. The default per-primitive rules infer an overly conservative `BlockSpec` and you know a tighter block-index mapping.
3. You want a specialized per-block implementation when the op runs inside a Pallas TPU kernel.

Available hooks:

* `def_pull_block_spec` / `def_push_block_spec` (optional, for output fusions): Define how `BlockIndexTransform`s and `BlockSpec`s propagate.
* `def_eval_rule`: Rewrites the op per block as `(ctx, *tile_args) -> (tile_out,)` (always returning a sequence of outputs).
* `def_pallas_impl` (optional): Supplies an alternative implementation when the custom op itself is lowered inside a Pallas TPU kernel (for example, when called from `def_eval_rule`).

*(Hijax `HiPrim` primitives can also integrate directly by implementing `pull_block_spec_rule`, `push_block_spec_rule`, and `block_eval_rule` methods.)*

```{code-cell}
@fuser.custom_fusion
def add_row(x, row):
  # Normal JAX implementation (also used outside @fuser.fuse and for type inference).
  return x + row


@add_row.def_pull_block_spec
def _(out_transforms):
  (t,) = out_transforms  # one transform per output: out block idx -> x block idx
  # `row` has shape (1, N) and broadcasts along dim 0: output block (i, j)
  # always reads row block (0, j) with block shape (1, bn).
  row_t = t.replace(
      block_shape=(1, *t.block_shape[1:]),
      block_index_transform=lambda *idxs: (
          0,
          *t.block_index_transform(*idxs)[1:],
      ),
  )
  return (t, row_t)


@add_row.def_push_block_spec
def _(in_specs):
  x_spec, _ = in_specs
  return (x_spec,)


@add_row.def_eval_rule
def _(ctx, x_tile, row_tile):
  del ctx
  return (add_row(x_tile, row_tile),)


@add_row.def_pallas_impl
def _(x_tile, row_tile):
  return x_tile + jnp.broadcast_to(row_tile, x_tile.shape)


@jax.jit
@fuser.fuse
def matmul_with_row(x, w, x_row, out_row):
  y = matmul(add_row(x, x_row), w)  # input fusion
  return add_row(y, out_row)        # output fusion


x_row = jax.random.normal(jax.random.key(30), (1, 256), jnp.bfloat16)
out_row = jax.random.normal(jax.random.key(31), (1, 256), jnp.float32)
out_custom = matmul_with_row(a, w_small, x_row, out_row)
expected_custom = add_row(
    jnp.dot(add_row(a, x_row), w_small, preferred_element_type=jnp.float32),
    out_row,
)
np.testing.assert_allclose(out_custom, expected_custom, atol=1e-2, rtol=1e-2)
```

## Limits and sharp edges

Most failures are loud (`NotImplementedError` for missing rules, `ValueError` for incompatible block specs). Two hazards fail **silently**:

* **Misaligned dynamic slices:** Static slice alignment (`s % bm == 0`) is checked when deriving `BlockSpec`s, but a dynamic start index is checked via `jax.experimental.checkify.check(..., debug=True)`. Without running under `checkify.checkify`, a misaligned runtime start silently reads from the wrong block boundary.
* **Non-strict pulls in `push_pull_block_spec`:** `push_pull_block_spec` calls `pull_block_spec(..., strict_mode=False)`, which compares only `block_shape` at fan-out. If an output fusion reads the same side input twice with the same block shape at *different* indices (for example, `y * d[:, :N] + d[:, N:]`), one `BlockSpec` silently wins and produces wrong results. Passing `strict_mode=True` to `@fuser.fuse` sets `Fusion.strict_mode`, but does not propagate into `push_pull_block_spec`. To enforce index-map checks in an output fusion, call `push_block_spec` and `pull_block_spec` separately:

```python
no_specs = jax.tree.map(lambda _: pl.no_block_spec, out_fusion_vals)
out_spec, out_type = fuser.push_block_spec(
    out_fn, no_specs, acc_spec, grid_len=len(grid), return_out_type=True
)(out_fusion_vals, acc_type)
out_fn, (out_fusion_specs, _), _ = fuser.pull_block_spec(
    out_fn, out_spec, grid_len=len(grid), strict_mode=True
)(out_fusion_vals, acc_type)
```

Other practical limits to keep in mind:

* **One kernel per `fuse`:** A `@fuser.fuse`-decorated function must contain exactly one `fusible` call (which may also live inside `jax.shard_map`). Outputs that do not depend on the fusible are evaluated separately, while any write to a closed-over `Ref` must depend on a fusible output.
* **Primitive coverage:** Built-in rules cover common elementwise ops, broadcasts, slices, transposes, `reduce_sum`, selected reshapes, concatenation, and 2D `dot_general` (both pull and push). Push rules cover fewer primitives than pull rules, and some common primitives (such as `neg`, `log1p`, and `erf`) do not have built-in rules — wrap those with `@fuser.custom_fusion`.
* **The kernel owns tiling:** The fuser does not search for a compatible tiling. Because the wrapper executes at trace time with the `Fusion` objects in hand, it can inspect them (`jax.make_jaxpr(out)`), retry a different tiling, or decline to fuse by calling `out(kernel_result)` directly in XLA.
* **PRNG values differ:** `random_bits` folds each block's grid index into the PRNG key, so random values generated inside a fusion differ numerically from the unfused whole-array computation.
* **JAX transformations and `Ref` arguments:** Automatic differentiation (`jvp`/`vjp`) differentiates the unfused default implementation, `vmap` only supports batch size `1`, and a `@fuser.fuse` function cannot accept `jax.ref.Ref` arguments directly (close over `Ref`s instead).

## Advanced topics

* **Stateful fusions:** Fusions can read and write closed-over `jax.ref.Ref`s (for instance, an epilogue storing directly into a preallocated buffer). Pure `get_fusion_values` intentionally fails loudly on state (including `dynamic_update_slice`, which assumes operand-output aliasing). Kernels that handle state instead call `fuser.get_stateful_input_fusion_values` (read-only on `Ref`s; writes in input fusions are dropped because input fusions can re-execute across grid steps) and `fuser.get_stateful_output_fusion_values` (returns updated `Ref` values as extra outputs along with an `output_input_aliases` dict). See [tpu_fusible_matmul_with_stateful_fusions_test.py](https://github.com/jax-ml/jax/blob/main/tests/pallas/tpu_fusible_matmul_with_stateful_fusions_test.py) for a complete example, including rejecting input fusions that read a `Ref` written by the output fusion.
* **Fusion dtypes (experimental internal API):** `FusionDType` (along with `pack`, `unpack`, and `physicalize` in internal `jax._src.pallas.fuser.fusible_dtype`, not currently re-exported on `jax.pallas.fuser`) represents a logical dtype backed by multiple physical arrays (such as quantized values and their scales). By default, `@fuser.fuse(resolve_fusion_dtypes=True)` resolves fusion dtypes via `physicalize` so fusions can unpack them block by block.

### Further reading

* API reference: {mod}`jax.pallas.fuser`
* Complete `K`-tiled matmul with scalar prefetch: [tpu_fusible_matmul_test.py](https://github.com/jax-ml/jax/blob/main/tests/pallas/tpu_fusible_matmul_test.py)
* Stateful fusions: [tpu_fusible_matmul_with_stateful_fusions_test.py](https://github.com/jax-ml/jax/blob/main/tests/pallas/tpu_fusible_matmul_with_stateful_fusions_test.py)
* Capture and block-spec rule tests: [fusion_test.py](https://github.com/jax-ml/jax/blob/main/tests/pallas/fusion_test.py), [fuser_block_spec_test.py](https://github.com/jax-ml/jax/blob/main/tests/pallas/fuser_block_spec_test.py)
