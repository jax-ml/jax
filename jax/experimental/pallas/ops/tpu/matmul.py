# Copyright 2023 The JAX Authors.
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

"""Example matmul TPU kernel.

See discussion in https://docs.jax.dev/en/latest/pallas/tpu/matmul.html.
"""

import jax
from jax import pallas as pl
import jax.numpy as jnp
from jax.pallas import tpu as pltpu


def matmul_kernel(x_tile_ref, y_tile_ref, o_tile_ref, acc_ref):
  @pl.when(pl.program_id(2) == 0)
  def init():
    acc_ref[...] = jnp.zeros_like(acc_ref)

  acc_ref[...] = acc_ref[...] + jnp.dot(
      x_tile_ref[...],
      y_tile_ref[...],
      preferred_element_type=acc_ref.dtype,
  )
  # It is possible to make this conditional but in general this bundle packs
  # quite well for a simple matmul kernel
  o_tile_ref[...] = acc_ref[...].astype(o_tile_ref.dtype)


@jax.jit(static_argnames=["block_shape", "block_k", "debug", "out_dtype"])
def matmul(
    x: jax.Array,
    y: jax.Array,
    *,
    block_shape,
    block_k: int = 256,
    out_dtype: jax.typing.DTypeLike | None = None,
    debug: bool = False,
) -> jax.Array:
  if out_dtype is None:
    if x.dtype != y.dtype:
      # TODO(tlongeri): Maybe we could use a deduction similar to jnp.dot
      raise TypeError(
          f"Cannot deduce output dtype for different input dtypes: {x.dtype},"
          f" {y.dtype}"
      )
    out_dtype = x.dtype
  acc_dtype = jnp.float32
  if x.dtype in [jnp.int8, jnp.int4, jnp.uint8, jnp.uint4]:
    acc_dtype = jnp.int32

  l, r = block_shape
  m, k_dim, n = x.shape[0], x.shape[1], y.shape[1]
  x_bytes = jnp.dtype(x.dtype).itemsize
  y_bytes = jnp.dtype(y.dtype).itemsize
  o_bytes = jnp.dtype(out_dtype).itemsize
  acc_bytes = jnp.dtype(acc_dtype).itemsize
  try:
    tpu_info = pltpu.get_tpu_info()
    vmem_capacity = tpu_info.vmem_capacity_bytes
    num_cores = tpu_info.num_cores
  except ValueError:
    vmem_capacity = 16 * 1024 * 1024
    num_cores = 1

  def vmem_usage(bl, br, bk):
    # Double-buffered inputs and output, plus the accumulator scratch.
    return (
        2 * (bl * bk * x_bytes + bk * br * y_bytes + bl * br * o_bytes)
        + bl * br * acc_bytes
    )

  # Treat block_shape as the minimum output tile and widen it within a per-core
  # VMEM budget to cut grid steps and HBM re-streaming while preserving
  # multi-core parallelism. K may also be taken in 2x chunks to halve
  # accumulator passes.
  vmem_budget = min(12 * 1024 * 1024, vmem_capacity // 2)
  max_tile = 1024
  min_parallel_tiles = num_cores if (m // l) * (n // r) >= num_cores else 1
  candidates = [
      (bl, br, bk)
      for bl in range(l, min(m, max_tile) + 1, l)
      if m % bl == 0
      for br in range(r, min(n, max_tile) + 1, r)
      if n % br == 0 and (m // bl) * (n // br) >= min_parallel_tiles
      for bk in (block_k, 2 * block_k)
      if bk == block_k or k_dim % bk == 0
  ]
  l, r, block_k = max(
      (c for c in candidates if vmem_usage(*c) <= vmem_budget),
      key=lambda c: (c[0] * c[1], c[1], c[2]),
      default=(l, r, block_k),
  )
  return pl.pallas_call(
      matmul_kernel,
      out_shape=jax.ShapeDtypeStruct((m, n), out_dtype),
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=0,
          in_specs=[
              pl.BlockSpec((l, block_k), lambda i, _, k: (i, k)),
              pl.BlockSpec((block_k, r), lambda _, j, k: (k, j)),
          ],
          out_specs=pl.BlockSpec((l, r), lambda i, j, k: (i, j)),
          grid=(m // l, n // r, k_dim // block_k),
          scratch_shapes=[pltpu.VMEM((l, r), acc_dtype)],
      ),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("parallel", "parallel", "arbitrary")
      ),
      debug=debug,
  )(x, y)
