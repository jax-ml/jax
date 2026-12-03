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

"""Module for Pallas:TPU-specific JAX primitives and functions."""
from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
import dataclasses
import logging
import math
from typing import Any

import jax
from jax._src import core as jax_core
from jax._src import deprecations
from jax._src import dtypes
from jax._src import effects
from jax._src import flattree as ft
from jax._src import pretty_printer as pp
from jax._src import random as jax_random
from jax._src import state
from jax._src import tree_util
from jax._src import util
from jax._src.interpreters import batching
from jax._src.interpreters import mlir
from jax._src.lax import convolution
from jax._src.lax import lax
from jax._src.pallas import core as pl_core
from jax._src.pallas import primitives
from jax._src.pallas import utils as pallas_utils
from jax._src.pallas.mosaic import core as tpu_core
from jax._src.random import prng as jax_prng
from jax._src.state import discharge as state_discharge
from jax._src.state import indexing
from jax._src.state import primitives as sp
from jax._src.state import types as state_types
from jax._src.typing import DTypeLike
import jax.numpy as jnp

Slice = indexing.Slice

map, unsafe_map = util.safe_map, map
zip, unsafe_zip = util.safe_zip, zip

IntDeviceId = int | jax.Array
MultiDimDeviceId = tuple[IntDeviceId, ...] | Mapping[Any, IntDeviceId]
Ref = state.AbstractRef | state.TransformedRef


def repeat(x: jax.Array, repeats: int, axis: int) -> jax.Array:
  axis = util.canonicalize_axis(axis, x.ndim)
  reps = [repeats if i == axis else 1 for i in range(x.ndim)]
  return jnp.tile(x, reps)


bitcast_p = jax_core.Primitive("bitcast")


def bitcast(x: jax.Array, ty: DTypeLike, dim: int = -2) -> jax.Array:
  """Bitcasts an array to a different dtype, preserving its rank.

  The size of dimension ``dim`` is scaled by the ratio of the source and target
  bitwidths. The sizes of the other dimensions stay the same.

  * When ``dim`` is the second minor dimension (the default), consecutive
    elements along the second minor dimension are packed into (or unpacked
    from) one element. E.g. for a 2D input and an output bitwidth of twice the
    input bitwidth, ``output[a, b]`` is made up of ``input[2a, b]`` and
    ``input[2a+1, b]``.
  * When ``dim`` is the minormost dimension, the semantics match those of
    ``numpy.ndarray.view``: consecutive elements along the minormost dimension
    are packed into (or unpacked from) one element.

  Args:
    x: The array to bitcast.
    ty: The target dtype.
    dim: The dimension to scale. Must be the second minor or the minormost
      dimension. Defaults to -2 (the second minor dimension).

  Returns:
    The bitcast array.
  """
  ty = dtypes.check_and_canonicalize_user_dtype(ty)
  if dim == -2 and x.ndim < 2:
    raise ValueError(
        "Cannot bitcast a 1D array along the second minor dimension. Pass"
        " dim=-1 to bitcast along the minormost dimension."
    )
  dim = util.canonicalize_axis(dim, x.ndim)
  if dim < x.ndim - 2:
    raise ValueError(
        "Cannot bitcast along a dimension other than the second minor or the"
        f" minormost one: {dim=}, {x.ndim=}"
    )
  src_bitwidth = dtypes.itemsize_bits(x.dtype)
  dst_bitwidth = dtypes.itemsize_bits(ty)
  if x.shape[dim] * src_bitwidth % dst_bitwidth:
    raise ValueError(
        f"dim {dim} of size {x.shape[dim]} cannot be perfectly packed or"
        f" unpacked from {x.dtype} to {ty}"
    )
  return bitcast_p.bind(x, ty=ty, dim=dim)


@bitcast_p.def_abstract_eval
def _bitcast_abstract_eval(x, *, ty, dim):
  shape = list(x.shape)
  src_bitwidth = dtypes.itemsize_bits(x.dtype)
  dst_bitwidth = dtypes.itemsize_bits(ty)
  if shape[dim] * src_bitwidth % dst_bitwidth:
    raise ValueError(
        f"dim {dim} of size {shape[dim]} cannot be perfectly packed or"
        f" unpacked from {x.dtype} to {ty}"
    )
  shape[dim] = shape[dim] * src_bitwidth // dst_bitwidth
  return jax_core.ShapedArray(shape, ty)


def _bitcast_lowering_rule(ctx: mlir.LoweringRuleContext, x, *, ty, dim):
  def _bitcast(x):
    src_bitwidth = dtypes.itemsize_bits(x.dtype)
    dst_bitwidth = dtypes.itemsize_bits(ty)
    # With the scaled dim in the minormost position, the bitcast has the same
    # semantics as numpy.ndarray.view.
    x = jnp.moveaxis(x, dim, -1)
    if src_bitwidth < dst_bitwidth:
      *leading, n = x.shape
      packing = dst_bitwidth // src_bitwidth
      x = x.reshape(*leading, n // packing, packing)
      y = jax.lax.bitcast_convert_type(x, ty)
    elif src_bitwidth > dst_bitwidth:
      y = jax.lax.bitcast_convert_type(x, ty)
      *leading, n, packing = y.shape
      y = y.reshape(*leading, n * packing)
    else:
      y = jax.lax.bitcast_convert_type(x, ty)
    return jnp.moveaxis(y, -1, dim)

  return mlir.lower_fun(_bitcast, multiple_results=False)(ctx, x)


mlir.register_lowering(bitcast_p, _bitcast_lowering_rule)


def _bitcast_batch_rule(batched_args, batch_axes, *, ty, dim):
  [x], [bdim] = batched_args, batch_axes
  if bdim > dim:
    x = jnp.moveaxis(x, bdim, 0)
    bdim = 0
  return bitcast(x, ty=ty, dim=dim + 1), bdim


batching.primitive_batchers[bitcast_p] = _bitcast_batch_rule


roll_p = jax_core.Primitive("roll")


def roll(
    x: jax.Array,
    shift: jax.Array | int,
    axis: int,
    *,
    stride: int | None = None,
    stride_axis: int | None = None,
) -> jax.Array:
  if isinstance(shift, int) and shift < 0:
    raise ValueError("shift must be non-negative.")
  if axis < 0 or axis >= len(x.shape):
    raise ValueError("axis is out of range.")
  if (stride is None) != (stride_axis is None):
    raise ValueError("stride and stride_axis must be both specified or not.")
  if stride is not None and stride_axis is not None:
    if stride < 0:
      raise ValueError("stride must be non-negative.")
    if stride_axis < 0 or stride_axis >= len(x.shape):
      raise ValueError("stride_axis is out of range")
    if axis == stride_axis:
      raise ValueError("expected axis and stride_axis are different.")
  return roll_p.bind(
      x, shift, axis=axis, stride=stride, stride_axis=stride_axis
  )


@roll_p.def_abstract_eval
def _roll_abstract_eval(x, shift, **_):
  del shift
  return x


def _roll_lowering_rule(
    ctx: mlir.LoweringRuleContext, x, shift, *, axis, stride, stride_axis
):
  def _roll(x, shift):
    if stride is None:
      return jnp.roll(x, shift, axis)
    outputs = [
        jnp.roll(xs, shift + i * stride, axis)
        for i, xs in enumerate(jnp.split(x, x.shape[stride_axis], stride_axis))
    ]
    return jnp.concatenate(outputs, stride_axis)

  return mlir.lower_fun(_roll, multiple_results=False)(ctx, x, shift)


mlir.register_lowering(roll_p, _roll_lowering_rule)


@dataclasses.dataclass
class AsyncCopyDescriptor:
  src_ref: Any
  dst_ref: Any
  dst_sem: Any
  src_sem: Any | None
  device_id: MultiDimDeviceId | IntDeviceId | None
  device_id_type: primitives.DeviceIdType = primitives.DeviceIdType.MESH
  _unsafe_no_write_effect: bool = False
  _used: bool = dataclasses.field(
      default=False, init=False, compare=False, hash=False
  )

  def __post_init__(self):
    if self.device_id is not None and (
        self.src_sem is None or self.dst_sem is None
    ):
      raise ValueError(
          "Both `src_sem` and `dst_sem` (`sem`) must be set when `device_id` is"
          " set."
      )

  def __del__(self):
    if not self._used:
      # Exceptions in ``__del__`` are ignored, so logging is our only option.
      logging.error(
          "AsyncCopyDescriptor was not used."
          " Did you mean to call `start` or `wait` on it?"
      )

  @property
  def is_remote(self):
    return self.device_id is not None

  def _get_args_and_tree(
      self,
      swap_src_and_dst: bool = False,
      device_id: MultiDimDeviceId | IntDeviceId | None = None,
  ):
    if device_id is None:
      device_id = self.device_id
    device_id = primitives.canonicalize_device_id(device_id)
    if swap_src_and_dst:
      return _dma_flatten(
          self.dst_ref, self.src_ref, self.src_sem, self.dst_sem, device_id
      )
    else:
      return _dma_flatten(
          self.src_ref, self.dst_ref, self.dst_sem, self.src_sem, device_id
      )

  def start(self, priority: int = 0, *, add: bool = False):
    self._used = True
    flat_args, tree = self._get_args_and_tree()
    dma_start_p.bind(
        *flat_args,
        tree=tree,
        device_id_type=self.device_id_type,
        priority=priority,
        add=add,
        _unsafe_no_write_effect=self._unsafe_no_write_effect,
    )

  def wait(self):
    """Waits for both the read and write which the copy describes to complete.

    Awaits the read from `src_ref` if a source semaphore was given, and always
    awaits the write to `dst_ref`.
    """
    # TODO(rdyro): Consider disallowing calling `.wait()` on remote copies and
    # asking the user to explicitly use `wait_send`/`wait_recv`.
    if self.src_sem is not None:
      self.wait_read()
    self.wait_write()

  def wait_write(self):
    """Waits until writing to `dst_ref` has completed."""
    self._used = True
    flat_args, tree = self._get_args_and_tree()
    dma_wait_p.bind(
        *flat_args, tree=tree, device_id_type=self.device_id_type,
        is_wait_send=False,
        _unsafe_no_write_effect=self._unsafe_no_write_effect,
    )

  def wait_recv(self):
    """Waits until writing to `dst_ref` has completed. Alias of `wait_write`."""
    self.wait_write()

  def wait_read(self):
    """Waits until reading from `src_ref` has completed."""
    self._used = True
    # We swap src and dst since by default dma_wait_p waits on the dst_sem
    # TODO(rdyro): Update the lowering to use `is_wait_send` instead of
    # swapping src and dst.
    flat_args, tree = self._get_args_and_tree(swap_src_and_dst=True)
    dma_wait_p.bind(
        *flat_args, tree=tree, device_id_type=self.device_id_type,
        is_wait_send=True,
        _unsafe_no_write_effect=self._unsafe_no_write_effect,
    )

  def wait_send(self):
    """Waits until reading from `src_ref` has completed.

    Only valid on a remote copy; use `wait_read` for a local one.
    """
    self._used = True
    if not self.is_remote:
      raise RuntimeError(
          "Cannot `wait_send` on a local copy. Use `wait_read()` to await "
          "`src_ref` read, or `wait()` to also await the write to `dst_ref`."
      )
    self.wait_read()


def _dma_flatten(*args):
  flat_tree = ft.flatten(args)
  return flat_tree.vals, flat_tree.tree


def _dma_unflatten(tree, flat_args):
  return tree.unflatten(flat_args)


def _dma_tree_leaves(tree):
  return ft.flatten(tree).vals


def _get_ref_effects(
    ref_aval, effect_cls: type[state.RefEffect], offset: int
) -> set[jax_core.Effect]:
  return {
      effect_cls(offset + i)
      for i, leaf in enumerate(_dma_tree_leaves(ref_aval))
      if isinstance(leaf, state.AbstractRef)
  }


def _get_dma_effects(
    src_ref_aval,
    dst_ref_aval,
    dst_sem_aval,
    src_sem_aval,
    device_id_aval,
    device_id_type,
    *,
    is_wait: bool = False,
    src_dst_swapped: bool = False,
    _unsafe_no_write_effect: bool = False,
):
  n_src_transforms = len(_dma_tree_leaves(src_ref_aval))
  n_dst_transforms = len(_dma_tree_leaves(dst_ref_aval))
  n_dst_sem_transforms = len(_dma_tree_leaves(dst_sem_aval))
  dst_sem_index = n_src_transforms + n_dst_transforms
  # TODO(rdyro): We swap read vs write effects when dma_wait is bound via
  # `wait_send`. `wait_send` swaps the src and dst args when binding dma_wait_p.
  # Consider handling this in a cleaner way.
  write_cls = state.ReadEffect if _unsafe_no_write_effect else state.WriteEffect
  if src_dst_swapped:
    src_effect_cls, dst_effect_cls = write_cls, state.ReadEffect
  else:
    src_effect_cls, dst_effect_cls = state.ReadEffect, write_cls
  effs: set[jax_core.Effect] = _get_ref_effects(
      src_ref_aval, src_effect_cls, 0
  ) | _get_ref_effects(dst_ref_aval, dst_effect_cls, n_src_transforms)
  if dst_sem_aval is not None:
    effs |= _get_ref_effects(dst_sem_aval, state.WriteEffect, dst_sem_index)
  # A wait never touches the semaphore in the `src_sem` slot. For `wait_read`
  # the args are pre-swapped, so the semaphore being awaited already sits in
  # the `dst_sem` slot and `src_sem` holds the untouched `dst_sem`; for
  # `wait_write` the slot holds the real source semaphore, which only the
  # matching `wait_read` drains.
  if not is_wait and src_sem_aval is not None:
    src_sem_index = n_src_transforms + n_dst_transforms + n_dst_sem_transforms
    effs |= _get_ref_effects(src_sem_aval, state.WriteEffect, src_sem_index)
  if device_id_aval is not None:
    if device_id_type is primitives.DeviceIdType.MESH and isinstance(
        device_id_aval, dict
    ):
      for k in device_id_aval:
        if not isinstance(k, tuple):
          k = (k,)
        for k_ in k:
          effs.add(jax_core.NamedAxisEffect(k_))
  return effs


dma_start_p = jax_core.Primitive('dma_start')
dma_start_p.multiple_results = True

def _dma_is_high(*avals, **params):
  return any(aval.is_high for aval in avals)

dma_start_p.is_high = _dma_is_high

def _dma_start_to_lojax(
    *args, tree, device_id_type, priority, add, _unsafe_no_write_effect: bool = False
):
  del _unsafe_no_write_effect
  src_ref, dst_ref, dst_sem, src_sem, device_id = _dma_unflatten(tree, args)
  src_ref_aval = jax_core.typeof(_get_ref(src_ref))
  dst_ref_aval = jax_core.typeof(_get_ref(dst_ref))
  if not (src_ref_aval.is_high and dst_ref_aval.is_high):
    raise NotImplementedError("dma_start not implemented in LoJAX yet.")
  if _get_ref(dst_sem) is not None:
    if jax_core.typeof(_get_ref(dst_sem)).is_high:
      raise NotImplementedError("dma_start not implemented in LoJAX yet.")
  if _get_ref(src_sem) is not None:
    if jax_core.typeof(_get_ref(src_sem)).is_high:
      raise NotImplementedError("dma_start not implemented in LoJAX yet.")
  src_ref_aval.inner_aval.dma_start(
      src_ref,
      dst_ref,
      src_sem,
      dst_sem,
      device_id=device_id,
      priority=priority,
      device_id_type=device_id_type,
      add=add,
  )
  return []
dma_start_p.to_lojax = _dma_start_to_lojax

@dma_start_p.def_effectful_abstract_eval
def _dma_start_abstract_eval(
    *args, tree, device_id_type, priority, add, _unsafe_no_write_effect: bool = False
):
  del add
  if priority < 0:
    raise ValueError(f"DMA start priority must be non-negative: {priority}")
  src_ref_aval, dst_ref_aval, dst_sem_aval, src_sem_aval, device_id_aval = (
      _dma_unflatten(tree, args)
  )
  if not all(
      isinstance(x, (state.AbstractRef, state.TransformedRef))
      for x in [src_ref_aval, dst_ref_aval]
  ):
    raise ValueError("DMA source/destination arguments must be Refs.")
  if dst_sem_aval is not None:
    if not isinstance(dst_sem_aval, (state.AbstractRef, state.TransformedRef)):
      raise ValueError("DMA destination semaphore must be a Ref.")
    if dst_sem_aval.shape:
      raise ValueError(
          f"Cannot signal on a non-()-shaped semaphore: {dst_sem_aval.shape}"
      )
  if src_sem_aval is not None:
    if not isinstance(src_sem_aval, (state.AbstractRef, state.TransformedRef)):
      raise ValueError("DMA source semaphore must be a Ref.")
    src_sem_shape = src_sem_aval.shape
    if src_sem_shape:
      raise ValueError(
          f"Cannot signal on a non-()-shaped semaphore: {src_sem_shape}"
      )
  return [], _get_dma_effects(
      src_ref_aval,
      dst_ref_aval,
      dst_sem_aval,
      src_sem_aval,
      device_id_aval,
      device_id_type,
      _unsafe_no_write_effect=_unsafe_no_write_effect,
  )

def _dma_start_pp_eqn(eqn: jax_core.JaxprEqn,
                      context: jax_core.JaxprPpContext,
                      settings: jax_core.JaxprPpSettings):
  invars = eqn.invars
  tree = eqn.params["tree"]
  priority = eqn.params["priority"]
  add = eqn.params["add"]
  src_ref, dst_ref, dst_sem, src_sem, device_id = _dma_unflatten(tree, invars)
  # TODO(sharadmv): pretty print source semaphores and device id
  if src_sem or device_id:
    return jax_core._pp_eqn(eqn, context, settings)
  parts = [
      pp.text(f"dma_start(p{priority}{', add' if add else ''})"),
      pp.text(" "),
      sp.pp_ref_transforms(context, src_ref),
      pp.text(" -> "),
      sp.pp_ref_transforms(context, dst_ref),
  ]
  if dst_sem is not None:
    parts.extend([pp.text(" "), sp.pp_ref_transforms(context, dst_sem)])
  return pp.concat(parts)

jax_core.pp_eqn_rules[dma_start_p] = _dma_start_pp_eqn


def dma_start_discharge_rule(
    ctx, *args, tree, device_id_type,
    priority, add, _unsafe_no_write_effect: bool = False
):
  # Note: we ignore the DMA priority in discharge rules.
  del priority, _unsafe_no_write_effect
  if add:
    raise NotImplementedError(
        "DMA partial discharge add=True not yet implemented.")
  src_ref, dst_ref, dst_sem, src_sem, device_id = _dma_unflatten(tree, args)
  src_ref, src_transforms = _get_ref_and_transforms(src_ref)
  dst_ref, dst_transforms = _get_ref_and_transforms(dst_ref)
  dst_sem, dst_sem_transforms = _get_ref_and_transforms(dst_sem)
  src_sem, src_sem_transforms = _get_ref_and_transforms(src_sem)

  src_ref_aval, dst_ref_aval, dst_sem_aval, src_sem_aval, device_id_aval = (
      _dma_unflatten(tree, ctx.in_avals)
  )

  _, dst_discharge, dst_sem_discharge, src_sem_discharge, _ = _dma_unflatten(
      tree, ctx.should_discharge
  )
  dst_discharge = _get_ref(dst_discharge)
  dst_sem_discharge = _get_ref(dst_sem_discharge)
  src_sem_discharge = _get_ref(src_sem_discharge)
  is_remote = device_id is not None

  num_src_sem_transforms = len(_dma_tree_leaves(src_sem_aval)) - 1
  num_dst_sem_transforms = len(_dma_tree_leaves(dst_sem_aval)) - 1
  num_src_transform_vals = len(_dma_tree_leaves(src_ref_aval)) - 1
  num_dst_transform_vals = len(_dma_tree_leaves(dst_ref_aval)) - 1

  updates = state_discharge.transform_array(src_ref[...], src_transforms)
  local_src = updates

  if is_remote:
    # Note that this code only works in SPMD mode. If not all devices execute
    # the DMA then the devices that do will hang.
    # TODO(justinfu): Verify that code only works in SPMD mode.
    axis_env = jax_core.get_axis_env()
    nonempty_axes = tuple(
        name for name in axis_env.axis_sizes if name is not None
    )
    if len(nonempty_axes) > 1:
      raise NotImplementedError(
          "Meshes with more than 1 named dimension not implemented in"
          " dma_start_p"
      )
    mesh_shape = tuple(axis_env.axis_sizes[a] for a in nonempty_axes)
    mesh_context = pallas_utils.MeshInfo(
        mesh_shape,
        nonempty_axes,
        pallas_utils.strides_from_shape(mesh_shape),
    )
    device_id, non_mesh_axes = primitives.device_id_to_logical(
        mesh_context, device_id, device_id_type, jax.lax.axis_index
    )
    if non_mesh_axes:
      raise NotImplementedError(
          f"Non-mesh axes not implemented in dma_start_p: {non_mesh_axes}"
      )
    shard_axis = nonempty_axes[0]
    my_axis = jax.lax.axis_index(shard_axis)
    # Compute the update that is being sent to the current device.
    who_copy_to_me = jax.lax.all_gather(device_id, shard_axis) == my_axis
    # TODO(justinfu): Add a checkify for verifying there is at most one source.
    # TODO(justinfu): Handle the case where no other device is copying to
    # this device.
    index = jnp.argmax(who_copy_to_me, axis=0)
    global_updates = jax.lax.all_gather(updates, shard_axis)
    updates = jax.lax.dynamic_index_in_dim(
        global_updates, index, axis=0, keepdims=False)

    # Handle asymmetrical indexing when devices do not share the same
    # dst_transform.
    global_dst_transforms = tree_util.tree_map(
        lambda x: jax.lax.all_gather(x, shard_axis), dst_transforms
    )
    dst_transforms = tree_util.tree_map(
        lambda x: jax.lax.dynamic_index_in_dim(
            x, index, axis=0, keepdims=False
        ),
        global_dst_transforms,
    )

  def do_discharge_dst(dst_ref=dst_ref):
    _, ret = state_discharge.transform_swap_array(
        dst_ref, dst_transforms, updates
    )
    return ret

  # Update semaphore values.
  # TODO(justinfu): Potentially handle asymmetric copy sizes.
  def do_discharge_dst_sem(dst_sem=dst_sem):
    recv_size = jnp.minimum(updates.size, pl_core.SEMAPHORE_MAX_VALUE)
    recv_size = jnp.array(recv_size, dtype=pl_core.SEMAPHORE_INTERPRET_DTYPE)
    dst_sem_value = primitives._transform_semaphore(
        dst_sem, dst_sem_transforms, _get_ref(dst_sem_aval)
    )
    _, ret = state_discharge.transform_swap_array(
        dst_sem, dst_sem_transforms, dst_sem_value[...] + recv_size
    )
    return ret

  def do_discharge_src_sem(src_sem=src_sem):
    send_size = jnp.minimum(local_src.size, pl_core.SEMAPHORE_MAX_VALUE)
    send_size = jnp.array(send_size, dtype=pl_core.SEMAPHORE_INTERPRET_DTYPE)
    src_sem_value = primitives._transform_semaphore(
        src_sem, src_sem_transforms, _get_ref(src_sem_aval)
    )
    _, ret = state_discharge.transform_swap_array(
        src_sem, src_sem_transforms, src_sem_value[...] + send_size
    )
    return ret

  new_vals = (None,)  # src_val
  new_vals += (None,) * num_src_transform_vals
  new_vals += (do_discharge_dst() if dst_discharge else None,)  # dst_val
  new_vals += (None,) * num_dst_transform_vals
  if dst_sem_aval is not None:
    val = do_discharge_dst_sem() if dst_sem_discharge else None
    new_vals += (val,) + (None,) * num_dst_sem_transforms
  if src_sem_aval is not None:
    val = do_discharge_src_sem() if src_sem_discharge else None
    new_vals += (val,) + (None,) * num_src_sem_transforms
  new_vals += (None,) * len(_dma_tree_leaves(device_id_aval))  # device_id
  assert (len(new_vals) ==
          len(ctx.in_avals)), f"{len(new_vals), new_vals} != {len(ctx.in_avals)}"

  # If we didn't discharge everything we could we should keep writes
  # to the references that are left over.
  if not dst_discharge:
    sp.ref_set(dst_ref, None, do_discharge_dst(dst_ref=dst_ref[...]))
  if dst_sem is not None and not dst_sem_discharge:
    sp.ref_set(dst_sem, None, do_discharge_dst_sem(dst_sem=dst_sem[...]))
  if src_sem is not None and not src_sem_discharge:
    sp.ref_set(src_sem, None, do_discharge_src_sem(src_sem=src_sem[...]))

  return new_vals, []


state_discharge.register_discharge_rule(dma_start_p)(dma_start_discharge_rule)


dma_wait_p = jax_core.Primitive('dma_wait')
dma_wait_p.multiple_results = True

dma_wait_p.is_high = _dma_is_high

def _dma_wait_to_lojax(
    *args, tree, device_id_type, is_wait_send: bool, _unsafe_no_write_effect: bool = False
):
  del _unsafe_no_write_effect
  if is_wait_send:
    raise NotImplementedError(
        "wait_read/wait_send not implemented in LoJAX yet.")
  src_ref, dst_ref, dst_sem, src_sem, device_id = _dma_unflatten(tree, args)
  src_ref_aval = jax_core.typeof(_get_ref(src_ref))
  dst_ref_aval = jax_core.typeof(_get_ref(dst_ref))
  if not (src_ref_aval.is_high and dst_ref_aval.is_high):
    raise NotImplementedError("dma_wait not implemented in LoJAX yet.")
  if _get_ref(dst_sem) is not None:
    if jax_core.typeof(_get_ref(dst_sem)).is_high:
      raise NotImplementedError("dma_wait not implemented in LoJAX yet.")
  if _get_ref(src_sem) is not None:
    if jax_core.typeof(_get_ref(src_sem)).is_high:
      raise NotImplementedError("dma_wait not implemented in LoJAX yet.")
  # LoJAX expects TransformedRef if passed that way.
  src_ref_aval.inner_aval.dma_wait(
      src_ref,
      dst_ref,
      src_sem,
      dst_sem,
      device_id=device_id,
      device_id_type=device_id_type,
  )
  return []
dma_wait_p.to_lojax = _dma_wait_to_lojax

@dma_wait_p.def_effectful_abstract_eval
def _dma_wait_abstract_eval(
    *args, tree, device_id_type, is_wait_send: bool, _unsafe_no_write_effect: bool = False
):
  src_ref_aval, dst_ref_aval, dst_sem_aval, src_sem_aval, device_id_aval = (
      _dma_unflatten(tree, args)
  )
  if dst_sem_aval is not None:
    if not isinstance(dst_sem_aval, (state.AbstractRef, state.TransformedRef)):
      sem_name = "source" if is_wait_send else "destination"
      raise ValueError(f"Expected the {sem_name} semaphore to be a reference")
    allowed_semaphore_types = {
        tpu_core.dma_semaphore,
        pl_core.SEMAPHORE_INTERPRET_DTYPE,
    }
    if not any(
        jnp.issubdtype(dst_sem_aval.dtype, t) for t in allowed_semaphore_types
    ):
      raise ValueError(
          "dma_wait requires a DMA semaphore, but got a regular semaphore."
          " Use pl.semaphore_wait() instead."
      )
  return [], _get_dma_effects(
      src_ref_aval,
      dst_ref_aval,
      dst_sem_aval,
      src_sem_aval,
      device_id_aval,
      device_id_type,
      is_wait=True,
      src_dst_swapped=is_wait_send,
      _unsafe_no_write_effect=_unsafe_no_write_effect,
  )

def _dma_wait_pp_eqn(eqn: jax_core.JaxprEqn,
                     context: jax_core.JaxprPpContext,
                     settings: jax_core.JaxprPpSettings):
  del settings
  invars = eqn.invars
  tree = eqn.params["tree"]
  is_wait_send = eqn.params["is_wait_send"]
  _, ref, sem, _, _ = _dma_unflatten(tree, invars)
  op_name = "dma_wait_read" if is_wait_send else "dma_wait"
  parts = [
      pp.text(op_name),
      pp.text(" "),
      sp.pp_ref_transforms(context, ref),
  ]
  if sem is not None:
    parts.extend([pp.text(" "), sp.pp_ref_transforms(context, sem)])
  return pp.concat(parts)

jax_core.pp_eqn_rules[dma_wait_p] = _dma_wait_pp_eqn


def dma_wait_discharge_rule(
    ctx,
    *args,
    tree,
    device_id_type,
    is_wait_send: bool = False,
    _unsafe_no_write_effect: bool = False,
):
  # TODO(b/370563115): perform ref update in dma_wait discharge rule instead of dma_start
  del device_id_type, is_wait_send, _unsafe_no_write_effect
  _, dst_ref, dst_sem, _, _ = _dma_unflatten(tree, args)
  dst_ref, dst_ref_transforms = _get_ref_and_transforms(dst_ref)
  dst_sem, dst_sem_transforms = _get_ref_and_transforms(dst_sem)
  src_ref_aval, dst_ref_aval, dst_sem_aval, src_sem_aval, device_id_aval = (
      _dma_unflatten(tree, ctx.in_avals)
  )

  # The only one we can discharge is the dst semaphore. The provided
  # buffers are only specified for their types and not their value so
  # it's completely irrelevant for us here if they are discharged.
  should_discharge_unflattened = _dma_unflatten(tree, ctx.should_discharge)
  if dst_sem is None or not _get_ref(should_discharge_unflattened[2]):
    return (None,) * len(ctx.in_avals), []

  num_sem_transforms = len(_dma_tree_leaves(dst_sem_aval)) - 1
  num_src_transform_vals = len(_dma_tree_leaves(src_ref_aval)) - 1
  num_transforms = len(_dma_tree_leaves(dst_ref_aval)) - 1
  updates = state_discharge.transform_array(dst_ref[...], dst_ref_transforms)
  copy_size = jnp.minimum(updates.size, pl_core.SEMAPHORE_MAX_VALUE)
  copy_size = jnp.array(copy_size, dtype=pl_core.SEMAPHORE_INTERPRET_DTYPE)
  sem_value = primitives._transform_semaphore(
      dst_sem, dst_sem_transforms, _get_ref(dst_sem_aval)
  )
  _, new_sem = state_discharge.transform_swap_array(
      dst_sem, dst_sem_transforms, sem_value - copy_size
  )
  new_vals = (None,)  # src_ref
  new_vals += (None,) * num_src_transform_vals
  new_vals += (None,)  # ref
  new_vals += (None,) * num_transforms  # ref_transforms
  new_vals += (new_sem,)  # sem
  new_vals += (None,) * num_sem_transforms
  new_vals += (None,) * len(tree_util.tree_leaves(src_sem_aval))  # src_sem
  new_vals += (None,) * len(tree_util.tree_leaves(device_id_aval)) # device_id
  return new_vals, []
state_discharge.register_discharge_rule(dma_wait_p)(dma_wait_discharge_rule)

def _get_ref_and_transforms(ref):
  if isinstance(ref, state.TransformedRef):
    return ref.ref, ref.transforms
  return ref, ()

def _get_ref(ref):
  return _get_ref_and_transforms(ref)[0]


def make_async_copy(
    src_ref,
    dst_ref,
    sem=None,
    *,
    src_sem=None,
    _unsafe_no_write_effect: bool = False,
) -> AsyncCopyDescriptor:
  """Creates a description of an asynchronous copy operation.

  Args:
    src_ref: The source Reference.
    dst_ref: The destination Reference.
    sem: Optional semaphore tracking completion of the write to `dst_ref`.
    src_sem: Optional semaphore tracking completion of the read from `src_ref`.
    _unsafe_no_write_effect: If True, emits `ReadEffect` instead of
      `WriteEffect` on `dst_ref`.

  Returns:
    An AsyncCopyDescriptor.
  """
  return AsyncCopyDescriptor(
      src_ref,
      dst_ref,
      sem,
      src_sem,
      None,
      primitives.DeviceIdType.MESH,
      _unsafe_no_write_effect=_unsafe_no_write_effect,
  )


def async_copy(
    src_ref,
    dst_ref,
    sem=None,
    *,
    src_sem=None,
    priority: int = 0,
    add: bool = False,
    _unsafe_no_write_effect: bool = False,
) -> AsyncCopyDescriptor:
  """Issues a DMA copying from src_ref to dst_ref."""
  copy_descriptor = make_async_copy(
      src_ref,
      dst_ref,
      sem,
      src_sem=src_sem,
      _unsafe_no_write_effect=_unsafe_no_write_effect,
  )
  copy_descriptor.start(priority=priority, add=add)
  return copy_descriptor


def make_async_remote_copy(
    src_ref,
    dst_ref,
    send_sem,
    recv_sem,
    device_id: MultiDimDeviceId | IntDeviceId | None,
    device_id_type: primitives.DeviceIdType | None = None,
) -> AsyncCopyDescriptor:
  """Creates a description of a remote copy operation.

  Copies data from src_ref on the current device to dst_ref on the device
  specified by device_id. Both semaphores should be waited on using the
  descriptor on both source and target devices.

  Note that device_id can also refer to the current device.

  Args:
    src_ref: The source Reference.
    dst_ref: The destination Reference.
    send_sem: The semaphore on the source device.
    recv_sem: The semaphore on the destination device.
    device_id: The device id of the destination device. It could be a tuple, or
      a dictionary specifying the communication axis and destination index. It
      is typed as optional only because callers commonly hold it in an optional
      field, but `None` is rejected.
    device_id_type: The type of the device id.

  Returns:
    An AsyncCopyDescriptor.
  """
  if device_id is None:
    raise ValueError(
        "`device_id` is required for a remote copy. Use `make_async_copy` for"
        " a local one."
    )
  if device_id_type is not None:
    deprecations.warn(
        "jax-pallas-device-id-type",
        "device_id_type is deprecated and will be removed in a future release.",
        stacklevel=2,
    )
  else:
    device_id_type = primitives.DeviceIdType.MESH
  if device_id_type == primitives.DeviceIdType.LOGICAL:
    assert not isinstance(
        device_id, tuple | dict
    ), "LOGICAL device_id_type does not support device_id as a tuple or dict."

  return AsyncCopyDescriptor(
      src_ref,
      dst_ref,
      recv_sem,
      send_sem,
      device_id,
      device_id_type=device_id_type,
  )


def async_remote_copy(
    src_ref,
    dst_ref,
    send_sem,
    recv_sem,
    device_id,
    device_id_type: primitives.DeviceIdType | None = None,
) -> AsyncCopyDescriptor:
  """Issues a remote DMA copying from src_ref to dst_ref."""
  copy_descriptor = make_async_remote_copy(src_ref, dst_ref, send_sem, recv_sem,
                                           device_id, device_id_type)
  copy_descriptor.start()
  return copy_descriptor


@dataclasses.dataclass(frozen=True)
class DmaWaitBatchEffect(effects.Effect):
  pass


dma_wait_batch_effect = DmaWaitBatchEffect()
effects.control_flow_allowed_effects.add_type(DmaWaitBatchEffect)
effects.custom_derivatives_allowed_effects.add_type(DmaWaitBatchEffect)
pl_core.kernel_local_effects.add_type(DmaWaitBatchEffect)


dma_wait_batch_p = jax_core.Primitive("dma_wait_batch")
dma_wait_batch_p.multiple_results = True
dma_wait_batch_p.is_high = _dma_is_high


def _dma_wait_batch_to_lojax(
    *args, tree, device_id_type, has_amount: bool = False
):
  del args, tree, device_id_type, has_amount
  raise NotImplementedError("dma_wait_batch not implemented in LoJAX yet.")


dma_wait_batch_p.to_lojax = _dma_wait_batch_to_lojax


def _unwrap_memory_space(memory_space: Any) -> Any:
  if isinstance(memory_space, pl_core.CoreMemorySpace):
    return memory_space.memory_space
  return memory_space


def _is_static_dim(dim: Any) -> bool:
  return isinstance(dim, (int, jnp.integer)) and not isinstance(dim, bool)


def _shapes_compatible_for_wait_dma(
    src_shape: Sequence[Any], dst_shape: Sequence[Any]
) -> bool:
  if len(src_shape) != len(dst_shape):
    return False
  return all(
      (_is_static_dim(s) == _is_static_dim(d))
      and (not _is_static_dim(s) or int(s) == int(d))
      for s, d in zip(src_shape, dst_shape)
  )


@dma_wait_batch_p.def_effectful_abstract_eval
def _dma_wait_batch_abstract_eval(
    *args, tree, device_id_type, has_amount: bool = False
):
  if has_amount:
    *dma_args, amount_aval = args
  else:
    dma_args, amount_aval = args, None
  src_ref_aval, dst_ref_aval, dst_sem_aval, src_sem_aval, device_id_aval = (
      _dma_unflatten(tree, dma_args)
  )
  for ref_aval in (src_ref_aval, dst_ref_aval):
    if not isinstance(ref_aval, (state.AbstractRef, state.TransformedRef)):
      raise ValueError(
          "wait_dma_batch source/destination arguments must be Refs."
      )
    ref_ms = _unwrap_memory_space(ref_aval.memory_space)
    if (
        jnp.issubdtype(ref_aval.dtype, pl_core.semaphore_dtype)
        or ref_ms == tpu_core.MemorySpace.SEMAPHORE
    ):
      raise ValueError(
          "wait_dma_batch source/destination arguments cannot be semaphore"
          " Refs."
      )
    if isinstance(ref_ms, tpu_core.AccMemorySpace):
      raise ValueError(
          "wait_dma_batch source/destination arguments cannot be accumulator"
          " Refs."
      )
  if src_sem_aval is not None or device_id_aval is not None:
    raise ValueError(
        "wait_dma_batch does not support source semaphores or remote"
        " device_id."
    )
  if not isinstance(dst_sem_aval, (state.AbstractRef, state.TransformedRef)):
    raise ValueError("Expected the semaphore to be a reference.")
  sem_ms = _unwrap_memory_space(dst_sem_aval.memory_space)
  if sem_ms is not None and sem_ms != tpu_core.MemorySpace.SEMAPHORE:
    raise ValueError(
        "Expected semaphore reference in SEMAPHORE memory space, got"
        f" {dst_sem_aval.memory_space}."
    )
  if dst_sem_aval.shape:
    raise ValueError(
        "Cannot wait on a non-()-shaped semaphore:"
        f" {dst_sem_aval.shape}"
    )
  if amount_aval is not None:
    if not isinstance(amount_aval, jax_core.ShapedArray):
      raise ValueError(
          "wait_dma_batch amount must be a scalar int32 array, got"
          f" {amount_aval}."
      )
    if amount_aval.shape:
      raise ValueError(
          "wait_dma_batch amount must be a scalar, got shape"
          f" {amount_aval.shape}."
      )
    if amount_aval.dtype != jnp.dtype("int32"):
      raise ValueError(
          f"wait_dma_batch amount must be int32, got {amount_aval.dtype}."
      )
    if jnp.issubdtype(dst_sem_aval.dtype, tpu_core.dma_semaphore):
      raise ValueError(
          "wait_dma_batch with explicit amount requires a regular or barrier"
          " semaphore, not a DMA semaphore."
      )
    allowed_semaphore_types = {
        pl_core.semaphore,
        pl_core.barrier_semaphore,
        pl_core.SEMAPHORE_INTERPRET_DTYPE,
    }
  else:
    if src_ref_aval.dtype != dst_ref_aval.dtype:
      raise ValueError(
          "wait_dma_batch source and destination dtypes must match, got"
          f" {src_ref_aval.dtype} and {dst_ref_aval.dtype}."
      )
    if not _shapes_compatible_for_wait_dma(
        src_ref_aval.shape, dst_ref_aval.shape
    ):
      raise ValueError(
          "wait_dma_batch source and destination shapes must match, got"
          f" {src_ref_aval.shape} and {dst_ref_aval.shape}."
      )
    allowed_semaphore_types = {
        tpu_core.dma_semaphore,
        pl_core.SEMAPHORE_INTERPRET_DTYPE,
    }
  if not any(
      jnp.issubdtype(dst_sem_aval.dtype, t) for t in allowed_semaphore_types
  ):
    raise ValueError(
        "wait_dma_batch requires a DMA semaphore (or a regular/barrier"
        " semaphore with an explicit int32 amount)."
    )
  effs = _get_dma_effects(
      src_ref_aval,
      dst_ref_aval,
      dst_sem_aval,
      src_sem_aval,
      device_id_aval,
      device_id_type,
      is_wait=True,
      src_dst_swapped=False,
  )
  dst_sem_index = len(_dma_tree_leaves(src_ref_aval)) + len(
      _dma_tree_leaves(dst_ref_aval)
  )
  effs |= _get_ref_effects(dst_sem_aval, state.ReadEffect, dst_sem_index)
  return [], effs | {dma_wait_batch_effect}


def _dma_wait_batch_pp_eqn(
    eqn: jax_core.JaxprEqn,
    context: jax_core.JaxprPpContext,
    settings: jax_core.JaxprPpSettings,
):
  del settings
  invars = eqn.invars
  tree = eqn.params["tree"]
  has_amount = eqn.params["has_amount"]
  dma_invars = invars[:-1] if has_amount else invars
  _, ref, sem, _, _ = _dma_unflatten(tree, dma_invars)
  parts = [
      pp.text("dma_wait_batch"),
      pp.text(" "),
      sp.pp_ref_transforms(context, ref),
      pp.text(" "),
      sp.pp_ref_transforms(context, sem),
  ]
  if has_amount:
    parts.extend([pp.text(" "), jax_core.pp_var(invars[-1], context)])
  return pp.concat(parts)


jax_core.pp_eqn_rules[dma_wait_batch_p] = _dma_wait_batch_pp_eqn


def _transformed_ref_num_elements(ref_val: Any, ref_aval: Any) -> Any:
  if not isinstance(ref_val, state.TransformedRef):
    assert isinstance(ref_aval, state.AbstractRef)
    return math.prod(ref_aval.shape)
  if ref_val.multiref:
    transform = ref_val.transforms[0]
    if not isinstance(transform, state_types.SelectTransform):
      raise NotImplementedError(
          f"Unsupported multiref transform in dma_wait_batch: {transform}"
      )
    assert isinstance(ref_aval, state.TransformedRef) and ref_aval.multiref
    branch_sizes = [
        _transformed_ref_num_elements(rv, ra)
        for rv, ra in zip(ref_val.ref, ref_aval.ref)
    ]
    if branch_sizes and all(
        _is_static_dim(s) and int(s) == int(branch_sizes[0])
        for s in branch_sizes
    ):
      return int(branch_sizes[0])
    clamped = [
        jnp.asarray(
            jnp.minimum(s, pl_core.SEMAPHORE_MAX_VALUE), dtype=jnp.int32
        )
        for s in branch_sizes
    ]
    return jnp.stack(clamped)[transform.idx]
  assert isinstance(ref_aval, state.TransformedRef)
  transformed_aval = state.transform_type(ref_val.transforms, ref_aval.ref)
  assert isinstance(transformed_aval, state.AbstractRef)
  return math.prod(transformed_aval.shape)


def _dma_wait_batch_discharge_rule(
    ctx,
    *args,
    tree,
    device_id_type,
    has_amount: bool = False,
):
  del device_id_type
  if has_amount:
    *dma_args, amount = args
    dma_in_avals = ctx.in_avals[:-1]
    dma_should_discharge = ctx.should_discharge[:-1]
    wait_count = amount.astype(pl_core.SEMAPHORE_INTERPRET_DTYPE)
  else:
    dma_args = args
    dma_in_avals = ctx.in_avals
    dma_should_discharge = ctx.should_discharge
    wait_count = None

  _, dst_ref_arg, dst_sem_arg, _, _ = _dma_unflatten(tree, dma_args)
  src_ref_aval, dst_ref_aval, dst_sem_aval, src_sem_aval, device_id_aval = (
      _dma_unflatten(tree, dma_in_avals)
  )

  should_discharge_unflattened = _dma_unflatten(tree, dma_should_discharge)
  if not any(_dma_tree_leaves(should_discharge_unflattened[2])):
    return (None,) * len(ctx.in_avals), []
  if isinstance(dst_sem_arg, state.TransformedRef) and dst_sem_arg.multiref:
    raise NotImplementedError(
        "Discharging dma_wait_batch with a multiref semaphore is not"
        " supported."
    )

  dst_sem, dst_sem_transforms = _get_ref_and_transforms(dst_sem_arg)
  num_sem_transforms = len(_dma_tree_leaves(dst_sem_aval)) - 1
  if wait_count is None:
    num_elems = _transformed_ref_num_elements(dst_ref_arg, dst_ref_aval)
    copy_size = jnp.minimum(num_elems, pl_core.SEMAPHORE_MAX_VALUE)
    wait_count = jnp.array(copy_size, dtype=pl_core.SEMAPHORE_INTERPRET_DTYPE)
  sem_value = primitives._transform_semaphore(
      dst_sem, dst_sem_transforms, _get_ref(dst_sem_aval)
  )
  _, new_sem = state_discharge.transform_swap_array(
      dst_sem, dst_sem_transforms, sem_value[...] - wait_count
  )
  new_vals = (None,) * len(_dma_tree_leaves(src_ref_aval))
  new_vals += (None,) * len(_dma_tree_leaves(dst_ref_aval))
  new_vals += (new_sem,)
  new_vals += (None,) * num_sem_transforms
  new_vals += (None,) * len(_dma_tree_leaves(src_sem_aval))
  new_vals += (None,) * len(_dma_tree_leaves(device_id_aval))
  if has_amount:
    new_vals += (None,)  # amount
  assert len(new_vals) == len(ctx.in_avals), (
      f"{len(new_vals), new_vals} != {len(ctx.in_avals)}"
  )
  return new_vals, []


state_discharge.register_discharge_rule(dma_wait_batch_p)(
    _dma_wait_batch_discharge_rule
)


def _canonicalize_wait_amount(amount: int | jax.Array) -> jax.Array:
  if isinstance(
      amount, (state.AbstractRef, state.TransformedRef, jax_core.Ref)
  ) or (
      isinstance(amount, jax_core.Tracer)
      and isinstance(amount.aval, state.AbstractRef)
  ):
    raise ValueError(
        "wait_dma_batch amount must be an int32 scalar array or int, not a Ref."
    )
  if isinstance(amount, bool):
    raise ValueError("wait_dma_batch amount must be an int32 scalar, got bool.")
  max_i32 = int(jnp.iinfo(jnp.int32).max)
  if isinstance(amount, int):
    if amount < 0 or amount > max_i32:
      raise ValueError(
          f"wait_dma_batch amount must be in [0, {max_i32}], got {amount}."
      )
    return jnp.asarray(amount, dtype=jnp.int32)
  if isinstance(amount, (float, complex)):
    raise ValueError(
        "wait_dma_batch amount must be an int32 scalar, got"
        f" {type(amount).__name__}."
    )
  is_concrete = not isinstance(amount, jax_core.Tracer)
  amount_arr = jnp.asarray(amount)
  if not jnp.issubdtype(amount_arr.dtype, jnp.integer):
    raise ValueError(
        "wait_dma_batch amount must be an int32 scalar, got"
        f" {amount_arr.dtype}."
    )
  if amount_arr.shape:
    raise ValueError(
        f"wait_dma_batch amount must be a scalar, got shape {amount_arr.shape}."
    )
  if is_concrete and dtypes.is_weakly_typed(amount):
    val = int(amount.item() if hasattr(amount, "item") else amount)
    if val < 0 or val > max_i32:
      raise ValueError(
          f"wait_dma_batch amount must be in [0, {max_i32}], got {val}."
      )
    return jnp.asarray(val, dtype=jnp.int32)
  if amount_arr.dtype != jnp.dtype("int32"):
    raise ValueError(
        f"wait_dma_batch amount must be int32, got {amount_arr.dtype}."
    )
  if is_concrete:
    val = int(amount.item() if hasattr(amount, "item") else amount)
    if val < 0:
      raise ValueError(
          f"wait_dma_batch amount must be non-negative, got {val}."
      )
  return amount_arr


def wait_dma_batch(
    src_ref,
    dst_ref,
    sem,
    *,
    amount: int | jax.Array | None = None,
) -> None:
  """Waits in a single hardware wait for a batch of local DMAs or signals.

  When ``sem`` is a DMA semaphore (``amount is None``), waits once for the
  aggregate byte footprint of ``dst_ref`` across all prior local DMAs enqueued
  onto ``sem``, lowering to a single Mosaic ``tpu.wait_dma`` operation. When
  ``sem`` is a regular or barrier semaphore with an explicit ``amount``, lowers
  to a single ``tpu.sem_wait`` operation while still attaching read/write
  ordering effects on ``src_ref`` and ``dst_ref``.

  Supported on TensorCore (``CoreType.TC``) and in TPU interpret mode.

  Args:
    src_ref: Source data ``Ref`` (or transformed ``Ref``) representing the
      source memory space and layout of the batched transfer. Must match the
      shape and dtype of ``dst_ref`` when ``amount`` is ``None``. Cannot be a
      semaphore or accumulator ``Ref``.
    dst_ref: Destination data ``Ref`` (or transformed ``Ref``) whose byte
      footprint determines the total DMA wait size when ``amount`` is ``None``.
      Cannot be a semaphore or accumulator ``Ref``.
    sem: Scalar (rank-0) local semaphore ``Ref`` (or transformed ``Ref``) in
      ``SEMAPHORE`` memory space to wait on. Must be a DMA semaphore when
      ``amount`` is ``None``, or a regular/barrier semaphore when ``amount`` is
      provided.
    amount: Optional non-negative scalar ``int32`` wait count for a regular or
      barrier semaphore. Must be ``None`` when waiting on a DMA semaphore.

  Raises:
    ValueError: If references, memory spaces, semaphore dtype/rank,
      shapes/dtypes, or ``amount`` fail validation.
  """
  flat_args, tree = _dma_flatten(src_ref, dst_ref, sem, None, None)
  if amount is not None:
    amount_arr = _canonicalize_wait_amount(amount)
    dma_wait_batch_p.bind(
        *flat_args,
        amount_arr,
        tree=tree,
        device_id_type=primitives.DeviceIdType.MESH,
        has_amount=True,
    )
  else:
    dma_wait_batch_p.bind(
        *flat_args,
        tree=tree,
        device_id_type=primitives.DeviceIdType.MESH,
        has_amount=False,
    )


get_barrier_semaphore_p = jax_core.Primitive('get_barrier_semaphore')
get_barrier_semaphore_p.ref_primitive = True
get_barrier_semaphore_p.ref_allocating = True

@get_barrier_semaphore_p.def_abstract_eval
def _get_barrier_semaphore_abstract_eval(*, tag: Hashable | None = None):
  del tag
  return state.AbstractRef(
      jax_core.ShapedArray((), pl_core.BarrierSemaphore()),
      tpu_core.MemorySpace.SEMAPHORE,
  )


def get_barrier_semaphore(tag: Hashable | None = None):
  """Returns a barrier semaphore.

  This function returns a barrier semaphore based on the collective_id of the
  current pallas kernel or the optional tag provided.

  Args:
    tag: An optional collective ID or hashable tag (e.g. string or tuple)
      identifying the barrier semaphore. When provided, kernels sharing the same
      tag will be assigned the same barrier semaphore by XLA.

  It's very important that the semaphore is wait-ed back down to 0, or else the
  semaphores will become corrupted.

  It's also very important that the collective_id is different for each pallas
  kernel with communication. E.g. if you have two pallas kernels, one that syncs
  across the X axis of the device mesh and the second that syncs across the Y
  axis, they must have different collective_ids.
  However it is legal for two kernels that perform the same synchronization
  pattern (e.g. only communicating with neighbours on the same mesh axis)
  to share a collective_id. However, if in doubt, prefer not sharing
  collective_ids, as doing so incorrectly can lead to silent data corruption or
  crashes.
  Note that reusing the same collective_id doesn't guarantee that the same
  semaphore is provided by XLA.
  """
  return get_barrier_semaphore_p.bind(tag=tag)


# RNG Ops
prng_seed_p = jax_core.Primitive("prng_seed")
prng_seed_p.multiple_results = True


class PRNGEffect(effects.Effect):
  pass
prng_effect = PRNGEffect()
effects.control_flow_allowed_effects.add_type(PRNGEffect)
pl_core.kernel_local_effects.add_type(PRNGEffect)


@prng_seed_p.def_effectful_abstract_eval
def _prng_seed_abstract_eval(*_):
  return [], {prng_effect}


def prng_seed(*seeds: int | jax.Array) -> None:
  """Sets the seed for PRNG.

  Args:
    seeds: One or more integer seeds for setting the PRNG seed. If
      more than one seed is passed in, the seed material will be
      mixed before setting the internal PRNG state.
  """
  prng_seed_p.bind(*seeds)


request_p_state_p = jax_core.Primitive("request_p_state")
request_p_state_p.multiple_results = True


class RequestPStateEffect(effects.Effect):
  pass


request_p_state_effect = RequestPStateEffect()
effects.control_flow_allowed_effects.add_type(RequestPStateEffect)
pl_core.kernel_local_effects.add_type(RequestPStateEffect)


@request_p_state_p.def_effectful_abstract_eval
def _request_p_state_abstract_eval(*, p_state: int):
  if p_state < 0:
    raise ValueError(f"p_state must be non-negative, got {p_state}")
  return [], {request_p_state_effect}


# TODO(b/581416218): Link to the documentation once it is available.
def request_p_state(p_state: int) -> None:
  """Requests a TensorCore P-state transition.

  The P-state controls the TensorCore frequency; other subsystems may adjust
  their frequencies to match the TensorCore. The transition is not immediate
  and is best-effort: the hardware or firmware may ignore or clamp the request
  due to rate-limiting, power, or thermal constraints.

  Supported on TPU7x+.

  Args:
    p_state: The target P-state index. Must be non-negative.
  """
  if not isinstance(p_state, int):
    raise TypeError(f"p_state must be an int, got {type(p_state)}")
  request_p_state_p.bind(p_state=p_state)


prng_random_bits_p = jax_core.Primitive(
    'prng_random_bits')

@prng_random_bits_p.def_abstract_eval
def _prng_random_bits_abstract_eval(*, shape):
  return jax_core.ShapedArray(shape, jnp.dtype("int32"))


def prng_random_bits(shape):
  return prng_random_bits_p.bind(shape=shape)

# PRNG wrap/unwrap ops.
# We cannot use JAX's key_data and wrap_key_data because they return
# vectors, and Pallas keys are represented as lists of scalars.

split_key_p = jax_core.Primitive("prng_split")
split_key_p.multiple_results = True


@split_key_p.def_abstract_eval
def _split_key_scalar_abstract_eval(seed):
  key_shape = seed.dtype._impl.key_shape
  if len(key_shape) != 2 or key_shape[0] != 1:
    raise ValueError(f"Key shape must be (1, N), got {key_shape}")
  return [jax_core.ShapedArray((), jnp.dtype("uint32"))] * key_shape[1]


def unwrap_pallas_seed(seed):
  """Splits a PRNG key into it's scalar components."""
  return split_key_p.bind(seed)


join_key_p = jax_core.Primitive("prng_join")


@join_key_p.def_abstract_eval
def _join_key_scalar_abstract_eval(*seeds, impl):
  if len(impl.key_shape) != 2 or impl.key_shape[0] != 1:
    raise ValueError(f"Key shape must be (1, N), got {impl.key_shape}")
  if len(seeds) != impl.key_shape[1]:
    raise ValueError(
        f"Number of seeds must match key shape, got {len(seeds)}"
        f" != {impl.key_shape[1]}."
    )
  return jax_core.ShapedArray((), dtype=jax_prng.KeyTy(impl))


def wrap_pallas_seed(*seeds, impl):
  """Joins scalar into a single PRNG key."""
  impl = jax_random.resolve_prng_impl(impl)
  return join_key_p.bind(*seeds, impl=impl)


stochastic_round_p = jax_core.Primitive("stochastic_round")


def stochastic_round(x, random_bits, *, target_dtype):
  return stochastic_round_p.bind(x, random_bits, target_dtype=target_dtype)


@stochastic_round_p.def_abstract_eval
def _stochastic_round_abstract_eval(x, random_bits, *, target_dtype):
  if random_bits.shape != x.shape:
    raise ValueError(
        "The shape of `random_bits` must match the shape of `x` for "
        f"stochastic_round, but got {random_bits.shape} and {x.shape}"
    )
  if random_bits.dtype != jnp.dtype("uint32"):
    raise ValueError(
        "The dtype of `random_bits` must be uint32 for stochastic_round, "
        f"but got {random_bits.dtype}"
    )
  return jax_core.ShapedArray(x.shape, target_dtype)


def _get_elementwise_packing_factor(unpacked_dtype, packed_dtype):
  unpacked_bitwidth = dtypes.itemsize_bits(unpacked_dtype)
  packed_bitwidth = dtypes.itemsize_bits(packed_dtype)
  if unpacked_bitwidth % packed_bitwidth != 0:
    raise ValueError(
        "Unpacked bitwidth must be a multiple of packed bitwidth, got "
        f"{unpacked_bitwidth} and {packed_bitwidth}"
    )
  return unpacked_bitwidth // packed_bitwidth

pack_elementwise_p = jax_core.Primitive("pack_elementwise")


def pack_elementwise(xs, *, packed_dtype):
  """Packs multiple arrays elementwise into a single array of a narrower dtype.

  The number of `xs` must equal the packing factor, which is the ratio of
  the element bitwidth of the `xs` to the element bitwidth of the
  `packed_dtype`. Elements from the `xs` are interleaved and packed into
  the `output`, ordered from lowest to highest bits, corresponding to their
  order in the `xs`.  The `output` is then bitcasted to the signless
  integer type of the same bitwidth as the `xs`.

  Note that for integer packing, the bits in `xs` that exceed the
  bitwidth of the `packed_type` are just truncated.
  For example, given the `xs` are int8 xxxx'1001 and yyyy'0011,
  `packed_type` is int4, the output will be 0011'1001.

  Args:
    xs: A list of arrays to pack.
    packed_dtype: The dtype of the packed array.

  Returns:
    The packed array.
  """
  return pack_elementwise_p.bind(*xs, packed_dtype=packed_dtype)


@pack_elementwise_p.def_abstract_eval
def _pack_elementwise_abstract_eval(*xs, packed_dtype):
  if not xs:
    raise ValueError("At least one source is required")
  first = xs[0]
  if not all(x.shape == first.shape for x in xs):
    raise ValueError("All sources must have the same shape")
  if not all(x.dtype == first.dtype for x in xs):
    raise ValueError("All sources must have the same dtype")
  if not (first.dtype == jnp.float32 and packed_dtype == jnp.bfloat16) and not (
      jnp.issubdtype(first.dtype, jnp.integer)
      and jnp.issubdtype(packed_dtype, jnp.integer)
  ):
    raise ValueError(
        "Only f32 -> bf16 and int -> int are supported. Got"
        f" {first.dtype} and {packed_dtype}"
    )
  packing_factor = _get_elementwise_packing_factor(first.dtype, packed_dtype)
  if len(xs) != packing_factor:
    raise ValueError(
        "The number of sources must match the packing factor "
        f"({packing_factor}), got {len(xs)}"
    )
  out_dtype = jnp.dtype(f"uint{dtypes.itemsize_bits(first.dtype)}")
  return jax_core.ShapedArray(first.shape, out_dtype)


unpack_elementwise_p = jax_core.Primitive("unpack_elementwise")


def unpack_elementwise(x, *, index, packed_dtype, unpacked_dtype):
  """Unpacks an elementwise packed array.

  The function follows the *interleaved format* during unpacking, and it's the
  reverse of `pack_elementwise`.

  For example, if `packed_dtype` is `int4`, `unpacked_dtype` is `int8`,
  and `x` is packed `int8` with x'y'z'w'm'n'i'j' in a word, where each
  character represents 4 bits:

  When `index=0`, the result is a packed i8 with s_y'y's_w'w's_n'n's_j'j';
  When `index=1`, the result is a packed i8 with s_x'x's_z'z's_m'm's_i'i'.
  With `s_x` indicating the MSB of `x`, and so on.

  For logical array, this unpacking results in a strided access pattern.
  For example, if a 2D logical array `x` is packed as `int8` and unpacked to
  `int16`, then::

    i8_x = pltpu.bitcast(i16_x, jnp.int8)
    y = unpack_elementwise(
        i16_x, index=0, packed_dtype=jnp.int8, unpacked_dtype=jnp.int16)
    z = unpack_elementwise(
        i16_x, index=1, packed_dtype=jnp.int8, unpacked_dtype=jnp.int16)
    np.testing.assert_array_equal(y, i8_x[0::2, :].astype(jnp.int16))
    np.testing.assert_array_equal(z, i8_x[1::2, :].astype(jnp.int16))

  Args:
    x: The packed array.
    index: The index of the element to unpack.
    packed_dtype: Elements
    unpacked_dtype: The dtype of the unpacked array.

  Returns:
    The unpacked array in `unpacked_dtype`.
  """
  return unpack_elementwise_p.bind(
      x, index=index, packed_dtype=packed_dtype, unpacked_dtype=unpacked_dtype
  )


@unpack_elementwise_p.def_abstract_eval
def _unpack_elementwise_abstract_eval(
    x, *, index, packed_dtype, unpacked_dtype
):
  if dtypes.itemsize_bits(x.dtype) != dtypes.itemsize_bits(unpacked_dtype):
    raise ValueError(
        "The bitwidth of `x` must match the bitwidth of `unpacked_dtype` for "
        f"unpack_elementwise, but got {x.dtype} and {unpacked_dtype}"
    )
  packing_factor = _get_elementwise_packing_factor(unpacked_dtype, packed_dtype)
  if index < 0 or index >= packing_factor:
    raise ValueError(
        f"Index {index} is out of bounds for packing factor {packing_factor}")
  return jax_core.ShapedArray(x.shape, unpacked_dtype)


def with_memory_space_constraint(
    x: jax.Array, memory_space: Any
) -> jax.Array:
  """Constrains the memory space of an array.

  This primitive does not change the value of ``x``, but it constrains the
  memory space where it should be allocated. This is useful to force
  Pallas to allocate an array in a specific memory space.

  As of now, this only operates on the inputs pallas_calls, as in you can
  apply this to the arguments of a pallas_call and it will constrain them, but
  other operations will not respect this constraint.

  Args:
    x: The array to constrain.
    memory_space: The memory space to constrain to.

  Returns:
    The array ``x`` with the memory space constraint.
  """
  if memory_space is pl_core.MemorySpace.ANY:
    return x
  if memory_space not in {
      tpu_core.MemorySpace.HBM,
      tpu_core.MemorySpace.VMEM,
      tpu_core.MemorySpace.SMEM,
      jax_core.MemorySpace.Host,
  }:
    raise NotImplementedError(
        "with_memory_space_constraint only supports HBM, VMEM, SMEM, and HOST."
    )
  return sp.with_memory_space_constraint(x, memory_space)


def load(ref: Ref, *, mask: jax.Array | None = None) -> jax.Array:
  """Loads an array from the given ref.

  If ``mask`` is not specified, this function has the same semantics as
  ``ref[idx]`` in JAX.

  Args:
    ref: The ref to load from.
    mask: An optional boolean mask specifying which indices to load.

  Returns:
    The loaded array.
  """
  return primitives.load(ref, None, mask=mask)


def store(ref: Ref, val: jax.Array, *, mask: jax.Array | None = None) -> None:
  """Stores a value to the given ref.

  If ``mask`` is not specified, this function has the same semantics as
  ``ref[idx] = val`` in JAX.

  Args:
    ref: The ref to store to.
    val: The value to store.
    mask: An optional boolean mask specifying which indices to store.
  """
  return primitives.store(ref, None, val, mask=mask)


touch_p = jax_core.Primitive("add_dependency")
touch_p.multiple_results = True


def touch(ref: jax.Array | state.TransformedRef) -> None:
  """Adds a fake read-write dependency to the given ref."""
  ref_leaves = jax.tree.leaves(ref)
  ref_leaves = [ref.ref if isinstance(ref, state.TransformedRef) else ref
                for ref in ref_leaves]
  for ref in ref_leaves:
    touch_p.bind(ref)


@touch_p.def_effectful_abstract_eval
def _touch_abstract_eval(ref: jax.Array):
  return [], {state.ReadEffect(0), state.WriteEffect(0)}


def _touch_batch_rule(args, dims):
  del dims
  touch_p.bind(*args)
  return [], ()


batching.primitive_batchers[touch_p] = _touch_batch_rule


trace_value_p = jax_core.Primitive("trace_value")
trace_value_p.multiple_results = True


def trace_value(label: str, value: jax.Array) -> None:
  """Emit a scalar value to the current xprof trace scope.

  This appends a dynamic scalar value to the enclosing trace region.
  The value will appear in xprof trace viewer associated with the trace event.

  Args:
    label: A string label for this value in xprof.
    value: A scalar i32 or f32 value to emit.

  Example:
    # Inside a Pallas kernel:
    x  = jnp.sum(y > 0)
    pltpu.trace_value("my_x", x)
  """
  trace_value_p.bind(value, label=label)


class TraceEffect(effects.Effect):
  pass


trace_effect = TraceEffect()
effects.control_flow_allowed_effects.add_type(TraceEffect)
pl_core.kernel_local_effects.add_type(TraceEffect)


@trace_value_p.def_effectful_abstract_eval
def _trace_value_abstract_eval(value, *, label):
  del label
  if value.shape:
    raise ValueError(
        f"trace_value requires a scalar value, got shape {value.shape}"
    )
  if value.dtype not in (jnp.int32, jnp.float32):
    raise ValueError(f"trace_value requires i32 or f32, got {value.dtype}")
  return [], {trace_effect}


class MXUEffect(effects.Effect):
  __str__ = lambda self: "MXU"
mxu_effect = MXUEffect()
effects.control_flow_allowed_effects.add_type(MXUEffect)
pl_core.kernel_local_effects.add_type(MXUEffect)


matmul_push_rhs_p = jax_core.Primitive("matmul_push_rhs")
matmul_push_rhs_p.multiple_results = True


def matmul_push_rhs(
    rhs: jax.Array,
    staging_register: int,
    mxu_index: int,
    *,
    transpose: bool = False,
) -> None:
  """Prepares the RHS for a matrix multiplication in the chosen MXU.

  Each MXU has an independent set of staging registers.

  ```{warning}
  It is not allowed to push to the same staging register twice. Once
  the RHS is prepared, it must be loaded into the MXU using `matmul_acc_lhs`
  before it can be used again.
  ```

  ```{warning}
  The kernel must not leave any data in the staging registers upon exit.
  ```

  Args:
    rhs: The right-hand side operand. Must be K x K where K is equal to
      :data:`jax.experimental.pallas.tpu.TPUInfo.mxu_column_size` for the target
      TPU (obtained from `get_tpu_info`). If the matmul datatype is sub-byte,
      then the shape must be 2K x K if `transpose=False`, or K x 2K if
      `transpose=True`. Note that the matmul data type is determined by the LHS
      operand used in `matmul_acc_lhs` and not the type passed here.
    staging_register: The staging register to use.
    mxu_index: The MXU to use.
    transpose: Whether to transpose the RHS.
  """
  matmul_push_rhs_p.bind(
      rhs,
      staging_register=staging_register,
      mxu_index=mxu_index,
      transpose=transpose,
  )


@matmul_push_rhs_p.def_effectful_abstract_eval
def _matmul_push_rhs_abstract_eval(ref: jax.Array, **_):
  del ref  # Unused.
  return [], {mxu_effect}


matmul_acc_lhs_p = jax_core.Primitive("matmul_acc_lhs")
matmul_acc_lhs_p.multiple_results = True


def matmul_acc_lhs(
    acc: Ref,
    lhs: jax.Array,
    load_staged_rhs: int | None = None,
) -> None:
  """Performs a matrix multiplication in a specific MXU.

  If `load_staged_rhs` is not None, the previously pushed RHS will be loaded
  from the given staging register _before_ the matrix multiplication begins.
  The results of the multiplication are accumulated into the specified
  accumulator slice.

  The MXU index is deduced from the provided accumulator.

  Args:
    acc: The accumulator slice used for results.
    lhs: The left-hand side operand. Must be M x 256. For M divisible by the
      number of sublanes multiplied by datatype packing.
    load_staged_rhs: The staging register to load the RHS from. If None, the RHS
      is not loaded from staging and the matmul will reuse the existing one.
  """
  # This is a common error. You might intend to say to load the staged RHS, but
  # True is equivalent to saying "load the staged RHS FROM REGISTER 1", which is
  # probably not what you intended.
  if isinstance(load_staged_rhs, bool):
    raise TypeError("load_staged_rhs must be an integer or None.")
  acc_ref, acc_transforms = sp.get_ref_and_transforms(acc, None, "matmul_acc_lhs")
  flat_acc_transforms, acc_transforms_treedef = tree_util.tree_flatten(
      acc_transforms
  )
  matmul_acc_lhs_p.bind(
      acc_ref,
      lhs,
      *flat_acc_transforms,
      acc_transforms_tree=acc_transforms_treedef,
      load_staged_rhs=load_staged_rhs,
  )


@matmul_acc_lhs_p.def_effectful_abstract_eval
def _matmul_acc_lhs_abstract_eval(
    acc: state.AbstractRef, lhs, *flat_acc_transforms, acc_transforms_tree, load_staged_rhs
):
  del load_staged_rhs,  # Unused.
  transforms = tree_util.tree_unflatten(acc_transforms_tree, flat_acc_transforms)
  if not isinstance(acc.memory_space, tpu_core.AccMemorySpace):
    raise ValueError(f"Expected an accumulator ref, got {acc}")
  transformed_acc = state.transform_type(transforms, acc)
  assert isinstance(transformed_acc, state.AbstractRef)
  acc_shape: tuple[int, ...] = transformed_acc.shape
  if len(acc_shape) != 2:
    raise ValueError(
        f"The shape of the accumulator {acc_shape} is not 2-dimensional."
    )
  m, _ = acc_shape
  if m != lhs.shape[0]:
    raise ValueError(
        f"The shape of the accumulator {acc_shape} does not "
        f"match the shape of the lhs {lhs.shape}."
    )
  return [], {mxu_effect, state.ReadEffect(0), state.WriteEffect(0)}


matmul_pop_p = jax_core.Primitive("matmul_pop")


def matmul_pop(acc: Ref) -> jax.Array:
  """Returns the result of a matrix multiplication from a specific MXU and zeroes the accumulator.

  If the result is not ready yet (the MXU is still busy), the operation blocks.

  ```{warning}
  The kernel must not leave any data in the accumulator upon exit.
  ```

  The MXU index is deduced from the provided accumulator.

  Args:
    acc: The accumulator to pop.
  """
  acc_ref, acc_transforms = sp.get_ref_and_transforms(acc, None, "matmul_pop")
  flat_acc_transforms, acc_transforms_treedef = tree_util.tree_flatten(
      acc_transforms
  )
  return matmul_pop_p.bind(
      acc_ref,
      *flat_acc_transforms,
      acc_transforms_tree=acc_transforms_treedef
  )


@matmul_pop_p.def_effectful_abstract_eval
def _matmul_pop_abstract_eval(acc: state.AbstractRef, *flat_acc_transforms, acc_transforms_tree):
  if not isinstance(acc.memory_space, tpu_core.AccMemorySpace):
    raise ValueError(f"Expected an accumulator ref, got {acc}")
  acc_transforms = tree_util.tree_unflatten(
      acc_transforms_tree, flat_acc_transforms
  )
  result_aval = state.transform_type(acc_transforms, acc.inner_aval)
  assert isinstance(result_aval, jax_core.ShapedArray)
  return (
      jax_core.ShapedArray(result_aval.shape, result_aval.dtype),
      {mxu_effect, state.ReadEffect(0), state.WriteEffect(0)}
  )


matmul_lhs_fifo_p = jax_core.Primitive("matmul_lhs_fifo")
matmul_lhs_fifo_p.multiple_results = True


def matmul_lhs_fifo(
    lhs: jax.Array,
    mxu_index: int,
    *,
    load_staged_rhs: int | None = None,
) -> None:
  """Performs a matrix multiplication in the chosen MXU on platforms with a result FIFO.

  If ``load_staged_rhs`` is not None, the previously pushed RHS will be loaded
  from the given staging register _before_ the matrix multiplication begins.
  The results of the multiplication are enqueued to the result FIFO.

  ```.. warning::
  This operation can result in a hardware error if the result FIFO is full.
  In such a case, the `matmul_pop_fifo` op should be used to dequeue results
  before additional `matmul_lhs_fifo` ops are issued. Additionally, the kernel
  must not leave any data in the result FIFO upon exit.
  ```

  Args:
    lhs: The left-hand side operand. Must be M x K for M divisible by the number
      of sublanes multiplied by datatype packing and K equal to
      :data:`jax.experimental.pallas.tpu.TPUInfo.mxu_column_size` for the target
      TPU (obtained from `get_tpu_info`). If the matmul datatype is sub-byte,
      then the shape must be M x 2K.
    mxu_index: The MXU to use.
    load_staged_rhs: The index of the staging register to load the RHS from. If
      None, the RHS is not loaded from staging and the matmul will reuse the
      existing one.
  """
  if load_staged_rhs is not None and not isinstance(load_staged_rhs, int):
    raise TypeError("load_staged_rhs must be an integer or None.")
  matmul_lhs_fifo_p.bind(
      lhs,
      mxu_index=mxu_index,
      load_staged_rhs=load_staged_rhs,
  )


@matmul_lhs_fifo_p.def_effectful_abstract_eval
def _matmul_lhs_fifo_abstract_eval(lhs: jax.Array, **_):
  del lhs  # Unused.
  return [], {mxu_effect}


matmul_pop_fifo_p = jax_core.Primitive("matmul_pop_fifo")


def matmul_pop_fifo(
    shape: tuple[int, int],
    dtype: jax.typing.DTypeLike,
    mxu_index: int,
) -> jax.Array:
  """Pops the result of a matrix multiplication from the result FIFO of the chosen MXU.

  If the result is not ready yet (the MXU is still busy), the operation blocks.

  ```.. warning::
  This operation can result in a hardware error if the result FIFO is empty and
  there are no `matmul_lhs_fifo` ops in-flight. The kernel must not leave any
  data in the result FIFO upon exit.
  ```

  Args:
    shape: The shape of the result.
    dtype: The dtype of the result.
    mxu_index: The MXU to use.
  """
  return matmul_pop_fifo_p.bind(
      shape=shape,
      mxu_index=mxu_index,
      dtype=jnp.dtype(dtype),
  )


@matmul_pop_fifo_p.def_effectful_abstract_eval
def _matmul_pop_fifo_abstract_eval(*, shape, dtype, **_):
  if dtype not in [jnp.float32, jnp.int32]:
    raise ValueError(
        f"Only float32 and int32 results are supported, got {dtype}"
    )
  return jax_core.ShapedArray(shape, dtype), {mxu_effect}


conv_p = jax_core.Primitive("conv")


def conv(
    lhs: jax.Array,
    rhs: jax.Array,
    acc: jax.Array | None = None,
    *,
    dimension_numbers: tuple[str, str, str] | convolution.ConvDimensionNumbers,
    window_strides: Sequence[int] | None = None,
    padding: str | Sequence[tuple[int, int]] | None = None,
    lhs_dilation: Sequence[int] | None = None,
    rhs_dilation: Sequence[int] | None = None,
    window_reversal: Sequence[bool] | None = None,
    feature_group_count: int = 1,
    batch_group_count: int = 1,
    precision: lax.PrecisionLike = None,
    preferred_element_type: DTypeLike | None = None,
) -> jax.Array:
  """General N-D convolution operator for TPU Mosaic Pallas kernels.

  Args:
    lhs: Input activation array with batch, feature, and spatial dimensions.
    rhs: Kernel/filter weight array with input-feature, output-feature, and
      spatial dimensions.
    acc: Optional initial accumulator array whose shape and dtype match the
      convolution output. If None, an all-zero accumulator is allocated.
    dimension_numbers: Either a tuple of 3 strings (e.g. `("NHWC", "HWIO",
      "NHWC")`) or a `ConvDimensionNumbers` object specifying the dimension
      roles for `lhs`, `rhs`, and output.
    window_strides: Strides for the spatial dimensions. Defaults to 1 for all
      spatial dimensions.
    padding: Either a padding string (`"SAME"`, `"VALID"`) or a sequence of
      `(low_pad, high_pad)` pairs for each spatial dimension. Defaults to 0.
    lhs_dilation: Dilation rate applied to the input activations. Defaults to 1.
    rhs_dilation: Dilation rate applied to the kernel weights (atrous rate).
      Defaults to 1.
    window_reversal: Boolean sequence indicating whether to reverse the kernel
      window along each spatial dimension.
    feature_group_count: Number of feature groups for grouped convolution.
      Defaults to 1.
    batch_group_count: Number of batch groups for grouped convolution. Defaults
      to 1.
    precision: Computation precision level (e.g. `Precision.DEFAULT`,
      `Precision.HIGH`, `Precision.HIGHEST`).
    preferred_element_type: Optional preferred element type for intermediate
      accumulation and output.

  Returns:
    Result of the convolution operation as a jax.Array.
  """
  if isinstance(dimension_numbers, tuple):
    dimension_numbers = convolution.conv_dimension_numbers(
        lhs.shape, rhs.shape, dimension_numbers
    )
  num_spatial = len(dimension_numbers.lhs_spec) - 2
  if window_strides is None:
    window_strides = (1,) * num_spatial
  if lhs_dilation is None:
    lhs_dilation = (1,) * num_spatial
  if rhs_dilation is None:
    rhs_dilation = (1,) * num_spatial
  if isinstance(padding, str):
    lhs_perm, rhs_perm, _ = dimension_numbers
    rhs_shape = [rhs.shape[i] for i in rhs_perm[2:]]
    effective_rhs_shape = [
        jax_core.dilate_dim(k, r) for k, r in zip(rhs_shape, rhs_dilation)
    ]
    lhs_spatial = [lhs.shape[i] for i in lhs_perm[2:]]
    padding = tuple(
        lax.padtype_to_pads(
            lhs_spatial, effective_rhs_shape, window_strides, padding
        )
    )
  elif padding is None:
    padding = ((0, 0),) * num_spatial
  else:
    padding = tuple(padding)

  args = (lhs, rhs) if acc is None else (lhs, rhs, acc)
  return conv_p.bind(
      *args,
      dimension_numbers=dimension_numbers,
      window_strides=window_strides,
      padding=padding,
      lhs_dilation=lhs_dilation,
      rhs_dilation=rhs_dilation,
      window_reversal=window_reversal,
      feature_group_count=feature_group_count,
      batch_group_count=batch_group_count,
      precision=precision,
      preferred_element_type=preferred_element_type,
  )


@conv_p.def_abstract_eval
def _conv_abstract_eval(
    *args,
    dimension_numbers,
    window_strides=None,
    padding=None,
    lhs_dilation=None,
    rhs_dilation=None,
    window_reversal=None,
    feature_group_count: int = 1,
    batch_group_count: int = 1,
    precision=None,
    preferred_element_type=None,
):
  lhs, rhs = args[0], args[1]
  acc = args[2] if len(args) > 2 else None
  if acc is not None:
    return jax_core.ShapedArray(acc.shape, acc.dtype)

  if isinstance(dimension_numbers, tuple):
    dimension_numbers = convolution.conv_dimension_numbers(
        lhs.shape, rhs.shape, dimension_numbers
    )
  num_spatial = len(dimension_numbers.lhs_spec) - 2
  if window_strides is None:
    window_strides = (1,) * num_spatial
  if padding is None:
    padding = ((0, 0),) * num_spatial
  if lhs_dilation is None:
    lhs_dilation = (1,) * num_spatial
  if rhs_dilation is None:
    rhs_dilation = (1,) * num_spatial
  out_shape = convolution._conv_general_dilated_shape_rule(
      lhs,
      rhs,
      window_strides=window_strides,
      padding=padding,
      lhs_dilation=lhs_dilation,
      rhs_dilation=rhs_dilation,
      dimension_numbers=dimension_numbers,
      feature_group_count=feature_group_count,
      batch_group_count=batch_group_count,
  )
  out_dtype = preferred_element_type or lhs.dtype
  return jax_core.ShapedArray(out_shape, out_dtype)


def annotate(
    ref: Any,
    *,
    no_store: bool = False,
    no_bank_conflict: bool = False,
    no_hazard: bool = False,
    no_hazard_no_deps: bool = False,
) -> state_types.TransformedRef:
  """Annotates a memory reference or slice with access assumptions.

  Attaches memory access assumptions to the underlying reference when lowering
  to Mosaic/TPU, allowing the compiler to override default scheduling, alias
  analysis, bundle packing, or hazard latency.

  Supported keyword arguments:

  * ``no_store``: (VMEM/SMEM) Marks the reference as pure and
    rematerializable. There are no stores to this buffer within the kernel, so
    instead of spilling registers to memory, the compiler can reload the value
    from VMEM/SMEM. DMAs are still permitted.
  * ``no_bank_conflict``: (VMEM/SMEM) Asserts that accesses will not experience
    bank conflicts between slots, improving bundle packing. Always sound to
    add, but can cause VLIW bundle delays if conflicts actually happen.
  * ``no_hazard``: (VMEM-only) Sets the read-after-write (RAW) hazard latency
    to 1 cycle while keeping data dependencies. Always sound to add, but
    if there is a legitimate read-after-write dependency then there will be a
    significant performance penalty.
  * ``no_hazard_no_deps``: (VMEM-only) Drops all memory dependencies between
    loads and stores to this buffer, except across global memory barriers.
    Register data dependencies are preserved, but loads and stores to the
    annotated ref may be reordered.

  ``no_bank_conflict`` can be combined with at most one of ``no_store``,
  ``no_hazard``, or ``no_hazard_no_deps``. On TPUs older than TPU v4, some
  attributes (such as ``no_hazard`` and ``no_bank_conflict``) will be stripped.

  Args:
    ref: The reference or slice to annotate.
    no_store: Whether the buffer is rematerializable and has no stores.
    no_bank_conflict: Asserts accesses will not experience bank conflicts.
    no_hazard: Sets RAW hazard latency to 1 cycle.
    no_hazard_no_deps: Drops memory dependencies between loads and stores.

  Returns:
    The annotated reference as a ``TransformedRef``.
  """
  assumption = tpu_core.AccessAssumption(
      no_store=no_store,
      no_bank_conflict=no_bank_conflict,
      no_hazard=no_hazard,
      no_hazard_no_deps=no_hazard_no_deps,
  )
  if not isinstance(ref, state_types.TransformedRef) and not isinstance(
      jax_core.typeof(ref), state.AbstractRef):
    raise TypeError(f"ref must be a reference, got {ref}")
  ref = state_types.apply_transform(
      ref, tpu_core.AccessAssumptionTransform(assumption))
  if isinstance(memory_space := ref.memory_space, pl_core.CoreMemorySpace):
    memory_space = memory_space.memory_space
  if assumption.no_hazard or assumption.no_hazard_no_deps:
    if memory_space != tpu_core.MemorySpace.VMEM:
      raise ValueError(
          "Hazard overrides ('no_hazard' or 'no_hazard_no_deps') are only"
          f" valid for VMEM references, but got memory space: {memory_space}"
      )
  return ref


has_memory_space_p = jax_core.Primitive("has_memory_space")


def has_memory_space(
    ref: jax.Ref | state.TransformedRef, memory_space: tpu_core.MemorySpace
) -> jax.Array:
  """Returns a dynamic boolean indicating whether ``ref`` is in ``memory_space``.

  Unlike ``ref.memory_space``, which returns the trace-time memory space
  annotation, this primitive emits a delayed check that is resolved against
  the physical memory space of ``ref`` at compilation time.

  Use this with :func:`jax.lax.cond` or :func:`jax.experimental.pallas.when`
  to specialize kernel branches for :data:`jax.experimental.pallas.ANY`
  references.
  """
  if isinstance(ref, state.TransformedRef):
    if ref.multiref:
      raise NotImplementedError(
          "has_memory_space with multiref is not supported."
      )
    ref_memory_space = ref.memory_space
  else:
    ref_memory_space = jax.typeof(ref).memory_space
  if ref_memory_space is not pl_core.MemorySpace.ANY:
    raise ValueError(
        f"Ref must have pl.ANY memory space, but got {ref_memory_space}"
    )
  if memory_space is pl_core.MemorySpace.ANY:
    raise ValueError(
        "has_memory_space(..., pl.ANY) is not supported. Please specify a"
        " concrete memory space."
    )
  return has_memory_space_p.bind(_get_ref(ref), memory_space=memory_space)


@has_memory_space_p.def_abstract_eval
def _has_memory_space_abstract_eval(ref_aval, *, memory_space):
  del ref_aval, memory_space
  return jax_core.ShapedArray((), jnp.bool_)
