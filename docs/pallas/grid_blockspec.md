(pallas_grids_and_blockspecs)=

# Grids and BlockSpecs

<!--* freshness: { reviewed: '2026-11-11' } *-->

(pallas_grid)=
## `grid`, a.k.a. kernels in a loop

When pipelining subproblems inside a Pallas kernel—via `pltpu.emit_pipeline` on
TPU (inside {func}`jax.pallas.kernel`) or `plgpu.emit_pipeline` on
Mosaic GPU (inside `plgpu.kernel`)—the pipeline body function is executed
multiple times on different slices of the inputs and outputs, as specified via
the `grid` argument. Conceptually, on TPU:
```python
pltpu.emit_pipeline(some_body, grid=(n,), ...)(...)
```
maps to
```python
for i in range(n):
  some_body(...)
```
(and analogously `plgpu.emit_pipeline(some_body, grid=(n,), ...)` on GPU).
Grids can be generalized to be multi-dimensional, corresponding to nested
loops. For example,

```python
pltpu.emit_pipeline(some_body, grid=(n, m), ...)(...)
```
is equivalent to
```python
for i in range(n):
  for j in range(m):
    some_body(...)
```
This generalizes to any tuple of integers (a length `d` grid will correspond
to `d` nested loops).
The pipeline body is executed as many times as `prod(grid)`.
The default grid value `()` results in one invocation.
Each of these invocations is referred to as a "program".
To access which program (i.e. which element of the grid) the body is currently
executing, pass `_explicit_indices=True` to `emit_pipeline`. The body then
receives a {class}`jax.pallas.tpu.PipelineStep` as its first argument, whose
`index` field holds one index per grid dimension.
For example, for invocation `(1, 2)`, `step.index[0]` is `1` and
`step.index[1]` is `2`. (`step.local_index` is the linear iteration counter of
the pipeline loop, per core when the grid is partitioned over cores.)

```python
def body(step: pltpu.PipelineStep, x_vmem_ref, o_vmem_ref):
  i, j = step.index
  ...

pltpu.emit_pipeline(body, grid=(n, m), ..., _explicit_indices=True)(...)
```

<center>

![A visualization of a 2D grid](../_static/pallas/grid.png)

A 2D grid
</center>

(pallas_blockspec)=

## `BlockSpec`, a.k.a. how to chunk up inputs

In conjunction with the `grid` argument, we need to provide Pallas
the information on how to slice up the input for each invocation.
Specifically, we need to provide a mapping between *the iteration of the loop*
to *which block of our inputs and outputs to be operated on*.
This is provided via {class}`jax.pallas.BlockSpec` objects.

<center>

![A visualization of a BlockSpec for matrix multiplication](../_static/pallas/BlockSpec.png)

A visualization of a `BlockSpec` for tiled matrix multiplication, showing how grid iteration `(i, j)` maps slices of inputs `x` and `y` to the `output` block (labeled `z` in the figure).
</center>

`BlockSpec`s are provided to `emit_pipeline` (`pltpu.emit_pipeline` on TPU or
`plgpu.emit_pipeline` on Mosaic GPU) via `in_specs` and `out_specs`, one for
each pipelined input and output respectively.

First, we discuss the semantics of `BlockSpec` when
`indexing_mode == pl.Blocked()`.

Informally, the `index_map` of the `BlockSpec` takes as arguments
the invocation indices (as many as the length of the `grid` tuple),
and returns **block indices** (one block index for each axis of
the overall array). Each block index is then multiplied by the
corresponding axis size from `block_shape`
to get the actual element index on the corresponding array axis.

```{note}
Not all block shapes are supported.
  * On TPU, only blocks with rank at least 1 are supported.
    Furthermore, the last two dimensions of your block shape must be equal to
    the respective dimension of the overall array, or be divisible
    by 8 and 128 respectively. For blocks of rank 1, the block dimension
    must be equal to the array dimension, or be a multiple of 1024, or be a
    power of 2 and at least `128 * (32 / bitwidth(dtype))`.

  * On GPU, when using the Mosaic GPU backend, the size of the blocks is
    unrestricted. However, due to hardware limitations, the size of the minormost
    array dimension must be such that it is a multiple of 16 bytes. For example,
    it must be a multiple of 8 if the input is `jnp.float16`.
```

If the block shape does not divide evenly the overall shape then the
last iteration on each axis will still receive references to blocks
of `block_shape` but the elements that are out-of-bounds are padded
on input and discarded on output. The values of the padding are unspecified, and
you should assume they are garbage. In the `interpret=True` mode, we
pad with NaN for floating-point values, to give users a chance to
spot accessing out-of-bounds elements, but this behavior should not
be depended upon. Note that at least one of the
elements in each block must be within bounds.

More precisely, the slices for each axis of the input `x` of
shape `x_shape` are computed as in the function `slices_for_invocation`
below:

```python
>>> import jax
>>> import jax.numpy as jnp
>>> import numpy as np
>>> from jax import pallas as pl
>>> from jax.pallas import tpu as pltpu
>>> def slices_for_invocation(x_shape: tuple[int, ...],
...                           x_spec: pl.BlockSpec,
...                           grid: tuple[int, ...],
...                           invocation_indices: tuple[int, ...]) -> tuple[slice, ...]:
...   assert len(invocation_indices) == len(grid)
...   assert all(0 <= i < grid_size for i, grid_size in zip(invocation_indices, grid))
...   block_indices = x_spec.index_map(*invocation_indices)
...   assert len(x_shape) == len(x_spec.block_shape) == len(block_indices)
...   elem_indices = []
...   for x_size, block_size, block_idx in zip(x_shape, x_spec.block_shape, block_indices):
...     start_idx = block_idx * block_size
...     # At least one element of the block must be within bounds
...     assert start_idx < x_size
...     elem_indices.append(slice(start_idx, start_idx + block_size))
...   return elem_indices

```

For example:
```python
>>> slices_for_invocation(x_shape=(100, 100),
...                       x_spec = pl.BlockSpec((10, 20), lambda i, j: (i, j)),
...                       grid = (10, 5),
...                       invocation_indices = (2, 4))
[slice(20, 30, None), slice(80, 100, None)]

>>> # Same shape of the array and blocks, but we iterate over each block 4 times
>>> slices_for_invocation(x_shape=(100, 100),
...                       x_spec = pl.BlockSpec((10, 20), lambda i, j, k: (i, j)),
...                       grid = (10, 5, 4),
...                       invocation_indices = (2, 4, 0))
[slice(20, 30, None), slice(80, 100, None)]

>>> # An example when the block is partially out-of-bounds in the 2nd axis.
>>> slices_for_invocation(x_shape=(100, 90),
...                       x_spec = pl.BlockSpec((10, 20), lambda i, j: (i, j)),
...                       grid = (10, 5),
...                       invocation_indices = (2, 4))
[slice(20, 30, None), slice(80, 100, None)]

```

On accelerator hardware, `grid`, `in_specs`, and `out_specs` are passed to
`pltpu.emit_pipeline` inside `pl.kernel` (with TPU-aligned block shapes such as
`(8, 128)`):

```python
@pl.kernel(out_type=jax.ShapeDtypeStruct((32, 256), jnp.float32), mesh=mesh)
def tiled_kernel(x_hbm_ref, o_hbm_ref):
  def body(step: pltpu.PipelineStep, x_vmem_ref, o_vmem_ref):
    o_vmem_ref[...] = x_vmem_ref[...] + 1.0

  pltpu.emit_pipeline(
      body,
      grid=(4, 2),
      in_specs=[pl.BlockSpec((8, 128), lambda i, j: (i, j))],
      out_specs=pl.BlockSpec((8, 128), lambda i, j: (i, j)),
      _explicit_indices=True,
  )(x_hbm_ref, o_hbm_ref)
```

To visualize invocation indices on small toy shapes like `(2, 3)` directly on
CPU without hardware tiling constraints, `show_program_ids` below runs a
`pl.kernel` in `interpret=True` mode, which simulates a TPU on the host and so
skips the tiling restrictions above. Each output block is filled with a decimal
number where the first digit represents the invocation index over the first
axis, and the second the invocation index over the second axis:

```python
>>> # Pretend we are on a single-core TPU, so the example runs on CPU.
>>> tpu_mesh = jax.sharding.AbstractMesh(
...     (), (), abstract_device=jax.sharding.AbstractDevice('TPU v6e', 1, 'tpu'))

>>> def show_program_ids(x_shape, block_shape, grid,
...                      index_map=lambda i, j: (i, j)):
...   def body(step: pltpu.PipelineStep, o_ref):  # Fill block with 10*i + j
...     axes = 0
...     for axis in range(len(grid)):
...       axes += step.index[axis] * 10**(len(grid) - 1 - axis)
...     o_ref[...] = jnp.full(o_ref.shape, axes)
...   def program_ids_kernel(o_hbm_ref):
...     pltpu.emit_pipeline(body,
...                         grid=grid,
...                         out_specs=pl.BlockSpec(block_shape, index_map),
...                         _explicit_indices=True)(o_hbm_ref)
...   with jax.sharding.use_abstract_mesh(tpu_mesh):
...     res = pl.kernel(program_ids_kernel,
...                     out_type=jax.ShapeDtypeStruct(x_shape, dtype=np.int32),
...                     mesh=pltpu.TensorCoreMesh(axis_name='core', num_cores=1),
...                     interpret=True)()
...   print(res)

```

For example:
```python
>>> show_program_ids(x_shape=(8, 6), block_shape=(2, 3), grid=(4, 2),
...                  index_map=lambda i, j: (i, j))
[[ 0  0  0  1  1  1]
 [ 0  0  0  1  1  1]
 [10 10 10 11 11 11]
 [10 10 10 11 11 11]
 [20 20 20 21 21 21]
 [20 20 20 21 21 21]
 [30 30 30 31 31 31]
 [30 30 30 31 31 31]]

>>> # An example with out-of-bounds accesses
>>> show_program_ids(x_shape=(7, 5), block_shape=(2, 3), grid=(4, 2),
...                  index_map=lambda i, j: (i, j))
[[ 0  0  0  1  1]
 [ 0  0  0  1  1]
 [10 10 10 11 11]
 [10 10 10 11 11]
 [20 20 20 21 21]
 [20 20 20 21 21]
 [30 30 30 31 31]]

>>> # It is allowed for the shape to be smaller than block_shape
>>> show_program_ids(x_shape=(1, 2), block_shape=(2, 3), grid=(1, 1),
...                  index_map=lambda i, j: (i, j))
[[0 0]]

```

When multiple invocations write to the same elements of the output
array the result is platform dependent.

In the example below, we have a 3D grid with the last grid dimension
not used in the block selection (`index_map=lambda i, j, k: (i, j)`).
Hence, we iterate over the same output block 10 times.
The output shown below was generated on CPU using `interpret=True`
mode, which at the moment executes the invocations sequentially.
On TPUs, programs are executed in a combination of parallel and sequential,
and this function generates the output shown.
See {ref}`pallas_tpu_noteworthy_properties`.

```python
>>> show_program_ids(x_shape=(8, 6), block_shape=(2, 3), grid=(4, 2, 10),
...                  index_map=lambda i, j, k: (i, j))
[[  9   9   9  19  19  19]
 [  9   9   9  19  19  19]
 [109 109 109 119 119 119]
 [109 109 109 119 119 119]
 [209 209 209 219 219 219]
 [209 209 209 219 219 219]
 [309 309 309 319 319 319]
 [309 309 309 319 319 319]]

```

A `None` value appearing as a dimension value in the `block_shape` behaves
as the value `1`, except that the corresponding
block axis is squeezed (you could also pass in `pl.Squeezed()` instead of
`None`). In the example below, observe that the
shape of `o_ref` is `(2,)` when the block shape was specified as
`(None, 2)` (the leading dimension was squeezed).

```python
>>> def squeeze_body(step: pltpu.PipelineStep, o_ref):
...   assert o_ref.shape == (2,)
...   i, j = step.index
...   o_ref[...] = jnp.full((2,), 10 * j + i)
>>> def squeeze_kernel(o_hbm_ref):
...   pltpu.emit_pipeline(squeeze_body,
...                       grid=(3, 2),
...                       out_specs=pl.BlockSpec((None, 2), lambda i, j: (i, j)),
...                       _explicit_indices=True)(o_hbm_ref)
>>> with jax.sharding.use_abstract_mesh(tpu_mesh):
...   pl.kernel(squeeze_kernel,
...             out_type=jax.ShapeDtypeStruct((3, 4), dtype=np.int32),
...             mesh=pltpu.TensorCoreMesh(axis_name='core', num_cores=1),
...             interpret=True)()
Array([[ 0,  0, 10, 10],
       [ 1,  1, 11, 11],
       [ 2,  2, 12, 12]], dtype=int32)

```

When we construct a `BlockSpec` we can use the value `None` for the
`block_shape` parameter, in which case the shape of the overall array
is used as `block_shape`.
And if we use the value `None` for the `index_map` parameter
then a default index map function that returns a tuple of zeros is
used: `index_map=lambda *invocation_indices: (0,) * len(block_shape)`.

```python
>>> show_program_ids(x_shape=(4, 4), block_shape=None, grid=(2, 3),
...                  index_map=None)
[[12 12 12 12]
 [12 12 12 12]
 [12 12 12 12]
 [12 12 12 12]]

>>> show_program_ids(x_shape=(4, 4), block_shape=(4, 4), grid=(2, 3),
...                  index_map=None)
[[12 12 12 12]
 [12 12 12 12]
 [12 12 12 12]
 [12 12 12 12]]

```

### The "element" indexing mode

The behavior documented above applies to the default "blocked" indexing mode.
When integers are used in the `block_shape` tuple e.g. `(4, 8)`, it is
equivalent to passing in a `pl.Blocked(block_size)` object instead, e.g.
`(pl.Blocked(4), pl.Blocked(8))`. Blocked indexing mode means the indices
returned by `index_map` are *block indices*. We can pass in objects other than
`pl.Blocked` to change the semantics of `index_map`, most notably,
`pl.Element(block_size)`.
When using the `pl.Element` indexing mode the values returned by the
index map function are used directly as the array indices, without first
scaling them by the block size.
When using the `pl.Element` mode you can specify virtual padding
of the array as a tuple of low-high paddings for the dimension: the
behavior is as if the overall array is padded on input. No guarantees
are made for the padding values in element mode, similarly to the padding
values for the blocked indexing mode when the block shape does not divide the
overall array shape.

The `Element` mode is currently supported only on TPUs.

```python
>>> # element without padding
>>> show_program_ids(x_shape=(8, 6), block_shape=(pl.Element(2), pl.Element(3)),
...                  grid=(4, 2),
...                  index_map=lambda i, j: (2*i, 3*j))
    [[ 0  0  0  1  1  1]
     [ 0  0  0  1  1  1]
     [10 10 10 11 11 11]
     [10 10 10 11 11 11]
     [20 20 20 21 21 21]
     [20 20 20 21 21 21]
     [30 30 30 31 31 31]
     [30 30 30 31 31 31]]

>>> # element, first pad the array with 1 row and 2 columns.
>>> show_program_ids(x_shape=(7, 7),
...                  block_shape=(pl.Element(2, (1, 0)),
...                               pl.Element(3, (2, 0))),
...                  grid=(4, 3),
...                  index_map=lambda i, j: (2*i, 3*j))
    [[ 0  1  1  1  2  2  2]
     [10 11 11 11 12 12 12]
     [10 11 11 11 12 12 12]
     [20 21 21 21 22 22 22]
     [20 21 21 21 22 22 22]
     [30 31 31 31 32 32 32]
     [30 31 31 31 32 32 32]]

```
