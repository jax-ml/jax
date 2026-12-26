# Copyright 2022 The JAX Authors.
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
"""Module for discharging state primitives."""
from __future__ import annotations

from collections.abc import Callable, Sequence
import dataclasses
from functools import partial
import math
import operator
from typing import Any, Protocol

from jax._src import ad_util
from jax._src import api_util
from jax._src import core
from jax._src import flattree as ft
from jax._src import pjit
from jax._src import sharding_impls
from jax._src import source_info_util
from jax._src import tree_util
from jax._src import custom_batching
from jax._src import custom_derivatives
from jax._src.interpreters import ad
from jax._src.interpreters import mlir
from jax._src.interpreters import partial_eval as pe
from jax._src.lax import lax
from jax._src.lax import slicing as lax_slicing
from jax._src.state import indexing
from jax._src.state.primitives import (
    addupdate_p, get_p, swap_p, pin, unpin, with_memory_space_constraint
)
from jax._src.state.types import (
    AbstractLinVal, AbstractRef, BitcastTransform, RefEffect, ReshapeTransform,
    get_ref_aval_from_value, uninitialized,)
from jax._src.state.utils import bitcast, hoist_consts_to_refs
from jax._src.typing import Array
from jax._src.util import (foreach, safe_map, safe_zip, split_list, unzip2,
                           weakref_lru_cache)
import numpy as np

## JAX utilities

map, unsafe_map = safe_map, map
zip, unsafe_zip = safe_zip, zip
PyTreeDef = tree_util.PyTreeDef

## Discharging state

def discharged_aval(
    aval: core.AbstractValue, *, discharge: bool, strip_memory_space: bool
) -> core.AbstractValue:
  """Returns the abstract value after state discharge.

  Args:
    aval: The abstract value to discharge.
    discharge: Whether to discharge `AbstractRef`s into their inner array
      values. Has no effect on `ShapedArray`s.
    strip_memory_space: Whether to strip non-default memory spaces on
      inner arrays of discharged `AbstractRef`s to `core.MemorySpace.Device`.
      Has no effect on `AbstractRef`s if `discharge=False`.
  """
  if not isinstance(aval, AbstractRef) or not discharge:
    return aval

  inner = aval.inner_aval
  if isinstance(inner, core.ShapedArray) and aval.memory_space is not None:
    if strip_memory_space:
      return inner.update(memory_space=core.MemorySpace.Device)
    return inner.update(memory_space=aval.memory_space)
  return inner


def discharge_state(
    closed_jaxpr: core.Jaxpr,
    *,
    should_discharge: bool | Sequence[bool] = True,
    lower: bool = True,
    strip_memory_space: bool = False,
) -> core.Jaxpr:
  """Converts a stateful jaxpr into a pure one.

  Discharging replaces ``Ref`` inputs with regular values, threads updates
  through the computation, and returns updated ``Ref``s as additional outputs.

  Args:
    closed_jaxpr: A stateful jaxpr with ``Ref`` inputs.
    should_discharge: Whether to discharge each ``Ref`` input. If a single bool,
      applies to all inputs.
    lower: Whether to lower hijax to lojax while discharging.
    strip_memory_space: Whether to strip the memory space from discharged ``Ref``
      inputs.

  Returns:
    A pure jaxpr with no ``Read``/``Write``/``Accum`` effects. Discharged
    ``Ref`` inputs become regular value inputs, and their updated values are
    appended to the outputs.
  """
  if isinstance(should_discharge, bool):
    should_discharge = (should_discharge,) * len(closed_jaxpr.in_avals)
  return _discharge_state(closed_jaxpr, tuple(should_discharge), lower, strip_memory_space)

@weakref_lru_cache
def _discharge_state(
    closed_jaxpr: core.Jaxpr,
    should_discharge: tuple[bool, ...],
    lower: bool,
    strip_memory_space: bool,
) -> core.Jaxpr:
  in_avals = [
      discharged_aval(
          v.aval, discharge=d, strip_memory_space=strip_memory_space
      )
      for v, d in zip(closed_jaxpr.invars, should_discharge)
  ]
  new_jaxpr, _ = pe.trace_to_jaxpr(
      partial(
          _eval_jaxpr_discharge_state,
          closed_jaxpr,
          should_discharge,
          closed_jaxpr.consts,
          strip_memory_space,
      ),
      ft.flatten_args(*in_avals),
      closed_jaxpr.debug_info.with_unknown_names(),
      requires_low=lower)
  return new_jaxpr

@dataclasses.dataclass(slots=True)
class Environment:
  env: dict[core.Var, Any]

  def read(self, v: core.Atom) -> Any:
    if type(v) is core.Literal:
      return v.val
    assert isinstance(v, core.Var)
    return self.env[v]

  def write(self, v: core.Var, val: Any) -> None:
    self.env[v] = val


@dataclasses.dataclass(frozen=True, slots=True)
class DischargeContext:
  """Per-rule context information for state discharging."""
  in_avals: Sequence[core.AbstractValue]
  out_avals: Sequence[core.AbstractValue]
  should_discharge: Sequence[bool]
  strip_memory_space: bool

  replace = dataclasses.replace


class DischargeRule(Protocol):

  def __call__(
      self,
      ctx: DischargeContext,
      *args: Any,
      **params: Any,
  ) -> tuple[Sequence[Any | None], Any | Sequence[Any]]:
    """Discharge rule for a primitive.

    See :func:`discharge_state` for an explanation of what discharge means.

    Args:
      ctx: Discharge context containing abstract values and options.
      *args: Input values.
      **params: Primitive parameters.

    Returns:
      A tuple of ``(new_invals, new_outvals)`` where:

      * ``new_invals`` contains updated values for discharged ``Ref`` inputs,
        or ``None`` if the input is not a ``Ref`` or was not updated.
      * ``new_outvals`` is the primitive's output. A sequence if the primitive
        has multiple results, otherwise a single value.
    """


_discharge_rules: dict[core.Primitive, DischargeRule] = {}


def _unpin_linvals_discharge_rule(rule: DischargeRule) -> DischargeRule:
  # TODO(mattjj): Revise this unpin/re-pin spelling to use analogous ops on
  # AbstractLinVal types (lowering to analogous HLO ops on pinned buffers).
  def wrapped(ctx: DischargeContext, *args: Any, **params: Any):
    unpinned: dict[int, tuple[Any, Any]] = {}
    lin_keys: list[int | None] = []
    new_args = []
    for should, arg in zip(ctx.should_discharge, args):
      if should and isinstance(aval := core.typeof(arg), AbstractLinVal):
        key = id(arg)
        if key not in unpinned:
          unpinned[key] = (unpin(arg), aval.memory_space)
        new_args.append(unpinned[key][0])
        lin_keys.append(key)
      else:
        new_args.append(arg)
        lin_keys.append(None)

    if not unpinned:
      return rule(ctx, *args, **params)

    new_invals, ans = rule(ctx, *new_args, **params)
    new_invals = list(new_invals)

    # Re-pin each unique unpinned AbstractLinVal once (using its final updated
    # value, or the unpinned value if unchanged) to preserve the linear chain.
    last_idx: dict[int, int] = {}
    final_val: dict[int, Any] = {}
    for i, (key, new_inval) in enumerate(zip(lin_keys, new_invals)):
      if key is not None:
        last_idx[key] = i
        if new_inval is not None:
          final_val[key] = new_inval

    for i, key in enumerate(lin_keys):
      if key is not None:
        if i == last_idx[key]:
          uval, ms = unpinned[key]
          new_invals[i] = pin(final_val.get(key, uval), to=ms)
        else:
          new_invals[i] = None

    return new_invals, ans

  return wrapped


def register_discharge_rule(
    prim: core.Primitive, *, unpin_linvals: bool = False
):
  def register(f: DischargeRule):
    _discharge_rules[prim] = (
        _unpin_linvals_discharge_rule(f) if unpin_linvals else f
    )
    return f

  return register


_neutral_memory_spaces: set[Any] = {
    None,
    core.MemorySpace.Device,
    core.MemorySpace.Any,
}

def register_neutral_memory_space(ms):
  _neutral_memory_spaces.add(ms)

def is_neutral_memory_space(ms) -> bool:
  return ms in _neutral_memory_spaces

def unconstrain(
    x, ms, strip: bool, *, neutral_ms: Sequence[Any] = ()
):
  if not isinstance(core.typeof(x), core.ShapedArray):
    return x
  if strip or ms in _neutral_memory_spaces or ms in neutral_ms:
    return x
  return with_memory_space_constraint(x, core.MemorySpace.Device)

def constrain(
    x, ms, strip: bool, *, neutral_ms: Sequence[Any] = ()
):
  if not isinstance(core.typeof(x), core.ShapedArray):
    return x
  if strip or ms in _neutral_memory_spaces or ms in neutral_ms:
    return x
  return with_memory_space_constraint(x, ms)

def _eval_jaxpr_discharge_state(
    jaxpr: core.Jaxpr, should_discharge: Sequence[bool], consts: Sequence[Any],
    strip_memory_space: bool, *args: Any):
  env = Environment({})

  foreach(env.write, jaxpr.constvars, consts)
  # Here some args may correspond to `Ref` avals but they'll be treated like
  # regular values in this interpreter.
  foreach(env.write, jaxpr.invars, args)

  refs_to_discharge = {id(v.aval) for v, d in zip(jaxpr.invars, should_discharge)
                       if d and isinstance(v.aval, AbstractRef)}

  for eqn in jaxpr.eqns:
    name_stack = source_info_util.current_name_stack() + eqn.source_info.name_stack
    traceback = eqn.source_info.traceback
    with source_info_util.user_context(
        traceback, name_stack=name_stack), eqn.ctx.manager:
      should_discharge = [id(v.aval) in refs_to_discharge for v in eqn.invars]
      if eqn.primitive is core.ref_p:
        [invar], [outvar] = eqn.invars, eqn.outvars
        ans = env.read(invar)
        if eqn.params['pin']:
          ans = pin(ans)
        else:
          ms = getattr(outvar.aval, "memory_space", None)
          ans = constrain(ans, ms, strip_memory_space)
        refs_to_discharge.add(id(outvar.aval))
      elif eqn.primitive is core.empty_ref_p:
        [], [outvar] = eqn.invars, eqn.outvars
        assert isinstance(outvar.aval, AbstractRef)
        aval = outvar.aval.inner_aval
        if not isinstance(aval, core.ShapedArray):
          raise NotImplementedError  # TODO(sergei)
        ans = lax.empty(aval.shape, aval.dtype, out_sharding=aval.sharding)
        if eqn.params['pin']:
          # TODO(mattjj,yashkatariya): switch to create_linear once the
          # CreateBuffer custom call is implemented in the runtime
          ans = pin(ans)
        else:
          ms = getattr(outvar.aval, "memory_space", None)
          ans = constrain(ans, ms, strip_memory_space)
        refs_to_discharge.add(id(outvar.aval))
      elif eqn.primitive is core.free_ref_p:
        [invar], [] = eqn.invars, eqn.outvars
        val = env.read(invar)
        if isinstance(core.typeof(val), AbstractLinVal):
          unpin(val)  # terminate the linear chain; the value is discarded
        refs_to_discharge.remove(id(invar.aval))
        ans = ()
      elif eqn.primitive is core.freeze_p:
        [invar], [outvar] = eqn.invars, eqn.outvars
        ans = env.read(invar)
        # A LinVal here means the ref was created with new_ref(..., pin=True)
        # and discharged to a pinned buffer, so its final value must be
        # unpinned.
        if isinstance(core.typeof(ans), AbstractLinVal):
          ans = unpin(ans)
        else:
          ms = getattr(invar.aval, "memory_space", None)
          ans = unconstrain(ans, ms, strip_memory_space)
        refs_to_discharge.remove(id(invar.aval))
      elif any(should_discharge) or core.internal_mutable_array_effect in eqn.effects:
        if eqn.primitive in _discharge_rules:
          rule = _discharge_rules[eqn.primitive]
        else:
          raise NotImplementedError(
              f"No state discharge rule implemented for primitive: {eqn.primitive}")
        invals = map(env.read, eqn.invars)
        in_avals = [v.aval for v in eqn.invars]
        out_avals = [v.aval for v in eqn.outvars]
        ctx = DischargeContext(
            in_avals, out_avals, should_discharge, strip_memory_space
        )
        new_invals, ans = rule(ctx, *invals, **eqn.params)
        for invar, should, new_inval in zip(eqn.invars, should_discharge, new_invals):
          if new_inval is not None:
            if not should:
              raise ValueError(
                  f"Did not ask for inval to be discharged but it was. ({invar=},"
                  f" {new_inval=})"
              )
            env.write(invar, new_inval)  # pyrefly: ignore[bad-argument-type]
      else:
        # Default primitive rule, similar to `core.eval_jaxpr`. Note that here
        # we assume any higher-order primitives inside of the jaxpr are *not*
        # stateful.
        bind_params = eqn.primitive.get_bind_params(eqn.params)
        ans = eqn.primitive.bind(*map(env.read, eqn.invars), **bind_params)
    if eqn.primitive.multiple_results:
      foreach(env.write, eqn.outvars, ans)
    else:
      env.write(eqn.outvars[0], ans)
  # By convention, we return the outputs of the jaxpr first and then the final
  # values of the `Ref`s. Callers to this function should be able to split
  # them up by looking at `len(jaxpr.outvars)`.
  out_vals = map(env.read, jaxpr.outvars)
  ref_vals = map(
      env.read, [v for v in jaxpr.invars if id(v.aval) in refs_to_discharge])
  return [*out_vals, *ref_vals]

def _is_trivial_indexer(indexer: indexing.NDIndexer):
  """Returns whether the indexer selects the entire shape."""
  for s, idx in zip(indexer.shape, indexer.indices):
    if not isinstance(idx, indexing.Slice):
      return False
    if idx.is_dynamic_start or idx.is_dynamic_size:
      return False
    if idx.start != 0 or idx.size != s:
      return False
  return True


def _maybe_convert_to_slice(
    indexer: indexing.NDIndexer
) -> list[tuple[int, int, int]] | None:
  args = []

  for i in indexer.indices:
    if not isinstance(i, indexing.Slice):
      return None

    start = i.start
    end = i.start + (i.size - 1) * i.stride + 1
    stride = i.stride

    # cannot convert to static `slice` if `start` or `end` is dynamic
    if not isinstance(start, int) or not isinstance(end, int):
      return None

    args.append((start, end, stride))

  return args


def _maybe_convert_to_dynamic_slice(
    indexer: indexing.NDIndexer,
) -> (
    tuple[tuple[Array | int, ...], tuple[Array | int, ...], tuple[int, ...]]
    | None
):
  # An NDIndexer only corresponds to a `dynamic_slice` or `dynamic_update_slice`
  # if each of the indexers is a `Slice` or a ()-shaped value.
  if not all(isinstance(i, indexing.Slice) or not np.shape(i)
             for i in indexer.indices):
    return None

  # `lax.dynamic_slice` does not handle striding
  for i in indexer.indices:
    if isinstance(i, indexing.Slice) and i.stride > 1:
      return None

  # Keep in-range static ints as np.int32 so lax.dynamic_slice's static fast
  # path does not stage convert_element_type ops.
  def _convert_i32(x):
    if (
        isinstance(x, (int, np.integer))
        and not isinstance(x, (bool, np.bool_))
        and np.iinfo(np.int32).min <= int(x) <= np.iinfo(np.int32).max
    ):
      return np.int32(x)
    return lax.convert_element_type(x, np.dtype("int32"))
  starts = tuple(
      _convert_i32(i.start) if isinstance(i, indexing.Slice)
      else _convert_i32(i) for i in indexer.indices
  )
  sizes = tuple(
      i.size if isinstance(i, indexing.Slice) else 1 for i in indexer.indices
  )
  squeeze_dims = tuple(
      i
      for i, idx in enumerate(indexer.indices)
      if not isinstance(idx, indexing.Slice)
  )
  return starts, sizes, squeeze_dims


# In this code, indexing is handled in three ways: `slice`, `dynamic_slice`, and
# gather. For the gather case, the goal is to create a gather array, which means
# that we need to convert all other types of indexers into integer array
# indexers. This is done by looping over all indexers and checking if they are
# not integer array indexers, and if not, performing the conversion. However,
# during this process, the indexing semantics may change. Specifically,
# according to the indexing rules of NumPy, when there are integer array
# indexers separated by other indexers, the axes corresponding to the integer
# array indexers need to be moved to the front. After we convert all other
# indexers to integer array indexers, the distinction between integer array
# indexers and other types of indexers is lost. As a result, it becomes
# impossible to determine which axes should be moved to the front. In this case,
# we need to transpose the target array before the gather operation. We also
# need to transpose the target array back after the gather operation, if it is
# used in subsequent computations.
def _maybe_transpose_before_gather(
    indexer: indexing.NDIndexer
) -> tuple[int, ...] | None:
  is_int_indexing, _, _ = indexing.unpack_ndindexer(indexer)

  int_indexers_contiguous = bool(
      np.all(np.diff(np.where(is_int_indexing)[0]) == 1)
  )
  if int_indexers_contiguous:
    return None  # no transpose needed

  int_indexer_idxs: list[int] = []
  non_int_indexer_idxs: list[int] = []
  for i, is_int_index in enumerate(is_int_indexing):
    (int_indexer_idxs if is_int_index else non_int_indexer_idxs).append(i)
  transpose_order = (*int_indexer_idxs, *non_int_indexer_idxs)
  return transpose_order


def _perform_transpose_before_gather(
    target_arr: Array,
    indexer: indexing.NDIndexer,
    transpose_order: tuple[int, ...],
) -> tuple[Array, indexing.NDIndexer]:
  new_target_arr = target_arr.transpose(transpose_order)
  reordered_indices = tuple(indexer.indices[i] for i in transpose_order)
  new_indexer = indexing.NDIndexer(
      indices=reordered_indices,
      shape=indexer.shape,
      int_indexer_shape=indexer.int_indexer_shape,
  )
  return new_target_arr, new_indexer


def _convert_to_gather_arrays(indexer: indexing.NDIndexer) -> tuple[Array, ...]:
  # This is the general gather case. We need to create the gather arrays.
  total_shape = indexer.get_indexer_shape()
  is_int_indexing, _, _ = indexing.unpack_ndindexer(indexer)

  if any(is_int_indexing):
    n_idxers = len(indexer.indices)
    int_indexer_shape = indexer.int_indexer_shape
    n_int_indexers = sum(1 for p in is_int_indexing if p)
    last_int_index_idx = n_idxers - 1 - is_int_indexing[::-1].index(True)
    n_slice_index_dims_after_int = n_idxers - last_int_index_idx - 1
  else:
    n_idxers = 0
    last_int_index_idx = 0

  def get_idx_in_shape_after_indexing(i):
    if not any(is_int_indexing):
      return i

    if i < n_idxers - n_slice_index_dims_after_int - n_int_indexers:
      return i
    if i < n_idxers - n_slice_index_dims_after_int:
      raise ValueError
    return i - n_int_indexers + len(int_indexer_shape)

  arrs: list[Any] = []
  for i, idxer in enumerate(indexer.indices):
    if isinstance(idxer, indexing.Slice):
      idx_in_shape_after_indexing = get_idx_in_shape_after_indexing(i)
      arr = (
          lax.iota(np.int32, total_shape[idx_in_shape_after_indexing])
          * idxer.stride
          + idxer.start
      )
      diff = len(total_shape) - idx_in_shape_after_indexing - 1
      arr = arr.reshape(arr.shape + (1,) * diff)
      arrs.append(arr)
    elif isinstance(idxer, (np.ndarray, Array)):
      diff = n_idxers - 1 - last_int_index_idx
      arr = idxer.reshape(idxer.shape + (1,) * diff)
      arrs.append(arr)
    else:
      raise ValueError(f"Invalid type of idxer: {type(idxer).__name__}")

  return tuple(arrs)


@register_discharge_rule(get_p)
def _get_discharge_rule(
    ctx: DischargeContext, x, *idx,
    tree):
  ms = getattr(ctx.in_avals[0], 'memory_space', None)
  x = unconstrain(x, ms, ctx.strip_memory_space)
  # TODO(mattjj): Revise this unpin/re-pin spelling to use analogous ops on
  # AbstractLinVal types (lowering to analogous HLO ops on pinned buffers).
  if is_lin := isinstance(x_aval := core.typeof(x), AbstractLinVal):
    x = unpin(x)
  y = _get_discharge(x, idx, tree)
  x_new = pin(x, to=x_aval.memory_space) if is_lin else None
  return (x_new,) + (None,) * len(idx), y


def _index_array(x, indexer: indexing.NDIndexer):
  if _is_trivial_indexer(indexer):
    return x
  # Try the three APIs in the following order: `lax.slice`,
  # `lax.dynamic_slice` and gather
  if maybe_slice := _maybe_convert_to_slice(indexer):
    x = lax_slicing.slice(x, *zip(*maybe_slice))
  # If everything in the indexer is a slice or ()-shaped, we can also
  # use `lax.dynamic_slice` with 1-sized slices for ()-shaped indices.
  # We need to squeeze out the 1-sized slices at the end.
  elif maybe_dynamic_slice := _maybe_convert_to_dynamic_slice(indexer):
    starts, sizes, squeeze_dims = maybe_dynamic_slice
    y = lax_slicing.dynamic_slice(x, starts, sizes)
    x = lax.squeeze(y, squeeze_dims)
  else:
    transpose_order = _maybe_transpose_before_gather(indexer)
    if transpose_order is not None:
      x, indexer = _perform_transpose_before_gather(x, indexer, transpose_order)
    arrays = _convert_to_gather_arrays(indexer)
    x = x[arrays]
  return x


def transform_array(x, transforms):
  if transforms is None:
    transforms = []
  result = x
  for transform in transforms:
    if transform is None:
      continue
    match transform:
      case indexing.NDIndexer():
        result = _index_array(result, transform)
      case BitcastTransform():
        result = bitcast(result, transform.dtype)
      case ReshapeTransform():
        result = lax.reshape(result, transform.shape)
      case _:
        result = transform.transform_array(result)
  return result

def transform_swap_array(x, transforms, val):
  from jax._src.numpy import lax_numpy  # pyrefly: ignore[missing-import]

  if transforms is None:
    transforms = []

  # Will hold the value read from `x` before the swap, and will have the same
  # shape as `val`.
  new_val = x
  # List of intermediate results by transforming `x`.
  intermediates = [x]

  # Read phase (forward loop)
  for transform in transforms:
    match transform:
      case indexing.NDIndexer():
        indexer = transform
        if _is_trivial_indexer(indexer):
          intermediates.append(intermediates[-1])
          continue
        # If everything in the indexer is a slice or ()-shaped, we can also
        # use `lax.dynamic_slice` with 1-sized slices for ()-shaped indices.
        # We need to squeeze out the 1-sized slices at the end.
        if maybe_slice := _maybe_convert_to_dynamic_slice(indexer):
          starts, sizes, squeeze_dims = maybe_slice
          new_val = lax.squeeze(
              lax_slicing.dynamic_slice(new_val, starts, sizes), squeeze_dims
          )
        else:
          transpose_order = _maybe_transpose_before_gather(indexer)
          if transpose_order is not None:
            new_val, indexer = _perform_transpose_before_gather(
                new_val, indexer, transpose_order
            )
          arrays = _convert_to_gather_arrays(indexer)
          new_val = new_val[arrays]
          # Here, we don't need to transpose `new_val` back because it now holds
          # the result of the indexing, and is no longer the original array that
          # was indexed into.
        intermediates.append(new_val)
      case BitcastTransform():
        new_val = bitcast(new_val, transform.dtype)
        intermediates.append(new_val)
      case ReshapeTransform():
        new_val = lax.reshape(new_val, transform.shape)
        intermediates.append(new_val)
      case _:
        new_val = transform.transform_array(new_val)
        intermediates.append(new_val)

  # Will hold the final state of the `x` after `val` has been written to the
  # transformed location, and will have the same shape as `x`.
  new_x = val

  # Write phase (reversed loop)
  for intermediate, transform in reversed(zip(intermediates[:-1], transforms)):
    if isinstance(transform, indexing.NDIndexer):
      indexer = transform
      if _is_trivial_indexer(indexer):
        continue
      if maybe_slice := _maybe_convert_to_dynamic_slice(indexer):
        starts, _, squeeze_dims = maybe_slice
        new_x = lax_slicing.dynamic_update_slice(
            intermediate, lax.expand_dims(new_x, squeeze_dims), starts
        )
      else:
        transpose_order = _maybe_transpose_before_gather(indexer)
        if transpose_order is not None:
          intermediate, indexer = _perform_transpose_before_gather(
              intermediate, indexer, transpose_order
          )
        arrays = _convert_to_gather_arrays(indexer)
        # `asarray` ensures `intermediate` has an `.at` attribute; it may be a
        # plain value (e.g. after a reshape/bitcast reverse) rather than a
        # jax array.
        new_x = lax_numpy.asarray(intermediate).at[arrays].set(new_x)
        if transpose_order is not None:
          transpose_order_inversed = np.argsort(transpose_order)
          new_x = new_x.transpose(transpose_order_inversed)
    elif isinstance(transform, ReshapeTransform):
      new_x = lax.reshape(new_x, np.shape(intermediate))
    elif isinstance(transform, BitcastTransform):
      new_x = bitcast(new_x, intermediate.dtype)
    else:
      new_x = transform.undo(intermediate).transform_array(new_x)

  return new_val, new_x


def _get_discharge(x, idx, tree):
  transforms = tree_util.tree_unflatten(tree, idx)
  return transform_array(x, transforms)

@register_discharge_rule(swap_p)
def _swap_discharge_rule(
    ctx: DischargeContext, x, val, *idx,
    tree):
  ms = getattr(ctx.in_avals[0], 'memory_space', None)
  x = unconstrain(x, ms, ctx.strip_memory_space)
  # TODO(mattjj): Revise this unpin/re-pin spelling to use analogous ops on
  # AbstractLinVal types (lowering to analogous HLO ops on pinned buffers).
  if is_lin := isinstance(x_aval := core.typeof(x), AbstractLinVal):
    x = unpin(x)
  z, x_new = _swap_discharge(x, val, idx, tree)
  if is_lin:
    x_new = pin(x_new, to=x_aval.memory_space)
  x_new = constrain(x_new, ms, ctx.strip_memory_space)
  return (x_new, None) + (None,) * len(idx), z

def _swap_discharge(x, val, idx, tree):
  transforms = tree_util.tree_unflatten(tree, idx)
  return transform_swap_array(x, transforms, val)

@register_discharge_rule(addupdate_p)
def _addupdate_discharge_rule(
    ctx: DischargeContext, x, val, *idx,
    tree):
  ms = getattr(ctx.in_avals[0], 'memory_space', None)
  x = unconstrain(x, ms, ctx.strip_memory_space)
  # TODO(mattjj): Revise this unpin/re-pin spelling to use analogous ops on
  # AbstractLinVal types (lowering to analogous HLO ops on pinned buffers).
  if is_lin := isinstance(x_aval := core.typeof(x), AbstractLinVal):
    x = unpin(x)
  ans = _addupdate_discharge(x, val, idx, tree)
  if is_lin:
    ans = pin(ans, to=x_aval.memory_space)
  ans = constrain(ans, ms, ctx.strip_memory_space)
  return (ans, None) + (None,) * len(idx), []

@register_discharge_rule(lax.optimization_barrier_p)
def _optimization_barrier_discharge_rule(
    ctx: DischargeContext, *args):
  # A discharged ref's value is threaded through the barrier and written back,
  # so the underlying buffer is pinned like any other barrier operand.
  outs = lax.optimization_barrier(list(args))
  is_ref = [isinstance(a, AbstractRef) for a in ctx.in_avals]
  new_invals = [o if d else None for o, d in zip(outs, ctx.should_discharge)]
  return new_invals, [o for o, r in zip(outs, is_ref) if not r]

def _addupdate_discharge(x, val, idx, tree):
  from jax._src.numpy import lax_numpy  # pyrefly: ignore[missing-import]

  # Drop trivial indexers (e.g. [:]) before the multi-indexer check below.
  transforms = [
      t for t in tree_util.tree_unflatten(tree, idx)
      if not (isinstance(t, indexing.NDIndexer) and _is_trivial_indexer(t))
  ]
  if any(isinstance(t, BitcastTransform) for t in transforms):
    raise NotImplementedError(
        "`addupdate` (`+=`) is not supported on bitcast views. Use explicit"
        " read-modify-write (`ref.bitcast(...)[...] = ...`) or `.swap(...)`"
        " instead."
    )

  for t in transforms:
    if not isinstance(t, (ReshapeTransform, indexing.NDIndexer)):
      raise NotImplementedError(
          f"Unsupported transform for `addupdate`: {t}"
      )

  indexer_indices = [
      i for i, t in enumerate(transforms) if isinstance(t, indexing.NDIndexer)
  ]
  if len(indexer_indices) > 1:
    raise NotImplementedError(
        f"Multiple indexers are not supported for `addupdate`, got {transforms}."
    )

  if not indexer_indices:
    if transforms:
      val = lax_numpy.broadcast_to(val, transforms[-1].shape)
      val = lax.reshape(val, x.shape)
    return x + val

  (indexer_idx,) = indexer_indices
  indexer: indexing.NDIndexer = transforms[indexer_idx]
  leading_reshapes = transforms[:indexer_idx]
  trailing_reshapes = transforms[indexer_idx + 1 :]

  # Reshape x to match the domain expected by the indexer.
  x_reshaped = (
      lax.reshape(x, leading_reshapes[-1].shape) if leading_reshapes else x
  )

  # Reshape val to match the slice shape produced by the indexer.
  if trailing_reshapes:
    val = lax_numpy.broadcast_to(val, trailing_reshapes[-1].shape)
    val = lax.reshape(val, indexer.get_indexer_shape())

  if maybe_slice := _maybe_convert_to_dynamic_slice(indexer):
    starts, sizes, squeeze_dims = maybe_slice
    x_old = lax_slicing.dynamic_slice(x_reshaped, starts, sizes)
    val = lax.expand_dims(val, squeeze_dims)
    x_updated = lax_slicing.dynamic_update_slice(x_reshaped, x_old + val, starts)
  else:
    transpose_order = _maybe_transpose_before_gather(indexer)
    if transpose_order is not None:
      x_reshaped, indexer = _perform_transpose_before_gather(
          x_reshaped, indexer, transpose_order
      )
    arrays = _convert_to_gather_arrays(indexer)
    # `asarray` ensures `x_reshaped` has an `.at` attribute; it may be a plain
    # value rather than a jax array.
    x_updated = lax_numpy.asarray(x_reshaped).at[arrays].add(val)
    if transpose_order is not None:
      transpose_order_inversed = np.argsort(transpose_order)
      x_updated = x_updated.transpose(transpose_order_inversed)

  # Invert leading reshapes back to original x shape.
  if leading_reshapes:
    x_updated = lax.reshape(x_updated, x.shape)

  return x_updated


@weakref_lru_cache
def _cached_closed_jaxpr_discharge(closed_jaxpr: core.Jaxpr, *, strip_memory_space: bool):
  num_outs = len(closed_jaxpr.outvars)
  discharged_closed_jaxpr = discharge_state(closed_jaxpr, strip_memory_space=strip_memory_space)
  return discharged_closed_jaxpr, num_outs

def _eval_jaxpr_discharge_rule(
    prim, ctx: DischargeContext, *args, call_jaxpr: core.Jaxpr, **params):
  discharged_jaxpr, num_outs = _cached_closed_jaxpr_discharge(
      call_jaxpr, strip_memory_space=ctx.strip_memory_space)
  out_and_ref_vals = prim.bind(*args, call_jaxpr=discharged_jaxpr, **params)
  out_vals, ref_vals = split_list(out_and_ref_vals, [num_outs])
  ref_vals_iter = iter(ref_vals)
  new_invals = tuple(next(ref_vals_iter) if isinstance(aval, AbstractRef)
                     else None for aval in ctx.in_avals)
  sentinel = object()
  assert next(ref_vals_iter, sentinel) is sentinel
  return new_invals, out_vals
register_discharge_rule(pe.eval_jaxpr_p)(partial(_eval_jaxpr_discharge_rule, pe.eval_jaxpr_p))


# # `run_state`

run_state_p = core.Primitive("run_state")
run_state_p.multiple_results = True

def _run_state_is_high(*_, jaxpr, **__):
  return jaxpr.is_high
run_state_p.is_high = _run_state_is_high

def _run_state_to_lojax(*args, jaxpr, is_initialized, **params):
  assert not jaxpr.constvars
  closed_jaxpr = jaxpr
  arg_avals = map(core.typeof, args)
  lo_args, is_initialized = unzip2(
      (lo_val, is_init) for a, x, is_init in zip(arg_avals, args, is_initialized)
      for lo_val in a.lower_val(x))
  lo_jaxpr = pe.lower_jaxpr2(closed_jaxpr)
  lo_outs = run_state_p.bind(*lo_jaxpr.consts, *lo_args, jaxpr=lo_jaxpr,
                             is_initialized=is_initialized, **params)
  return pe.raise_lo_outs(arg_avals, lo_outs)
run_state_p.to_lojax = _run_state_to_lojax

def _default_initialization(x):
  assert hasattr(x, 'shape')
  assert hasattr(x, 'dtype')
  dtype = np.dtype(x)
  if np.issubdtype(dtype, np.integer):
    value = np.iinfo(dtype).min
  else:
    value = math.nan
  return lax.full(x.shape, value, dtype)

def _run_state_impl(*args: Any, jaxpr: core.Jaxpr,
                    which_linear: tuple[bool, ...],
                    is_initialized: tuple[bool, ...]):
  del which_linear
  discharged_closed_jaxpr = discharge_state(jaxpr)
  discharged_jaxpr, consts = discharged_closed_jaxpr, discharged_closed_jaxpr.consts
  # Initialize the args that are not initialized.
  args_it = iter(args)
  args = tuple(
      next(args_it) if is_init else _default_initialization(var.aval)
      for is_init, var in zip(is_initialized, discharged_jaxpr.invars)
  )
  return core.eval_jaxpr(discharged_jaxpr, consts, *args)
run_state_p.def_impl(_run_state_impl)
mlir.register_lowering(run_state_p, mlir.lower_fun(_run_state_impl))

def _run_state_partition_rule(in_avals, out_avals, *args, jaxpr, which_linear,
                              is_initialized):
  del in_avals, out_avals
  if not all(is_initialized):
    raise NotImplementedError(
        "Uninitialized Refs are not supported in partitioning.")
  from jax._src.interpreters import pxla  # pyrefly: ignore[missing-module-attribute]
  discharged = discharge_state(jaxpr)
  return pxla.partition_eval_jaxpr(discharged, discharged.consts, *args)
core.decompose_partition_rules[run_state_p] = _run_state_partition_rule

def _run_state_abstract_eval(*avals: core.AbstractValue, jaxpr: core.Jaxpr,
                             which_linear: tuple[bool, ...],
                             is_initialized: tuple[bool, ...]):
  del which_linear
  assert sum(is_initialized) == len(avals)
  # When we abstractly evaluate `run_state`, we want to keep track of which
  # input avals are `Ref`s and which are not. If an aval is a `Ref`, we want to
  # "propagate" out its inner effects. Otherwise, the effects are local to this
  # `run_state`.
  inner_to_outer_aval_mapping = {}
  outer_ref_index = 0
  for i, is_init in enumerate(is_initialized):
    if not is_init:
      pass
    inner_to_outer_aval_mapping[i] = outer_ref_index
    outer_ref_index += 1
  nonlocal_effects = set()
  is_ref = {i for i, aval in enumerate(avals) if isinstance(aval, AbstractRef)}
  for eff in core.positional_effects(jaxpr):
    if not isinstance(eff, RefEffect):
      nonlocal_effects.add(eff)
      continue
    if eff.input not in inner_to_outer_aval_mapping:
      # This means that this effect corresponds to an uninitialized Ref and
      # should not propagate out of the primitive.
      continue
    # If we do propagate the effect, we need to update the input index to
    # correspond to the outer index.
    outer_index = inner_to_outer_aval_mapping[eff.input]
    if outer_index in is_ref:
      # This means that the effect corresponds to a Ref from an outside scope.
      nonlocal_effects.add(eff.replace(outer_index))
  assert len(jaxpr.invars) == len(is_initialized)
  if not all(is_initialized):
    raise NotImplementedError  # Uninitialized refs are not in avals.
  return avals, nonlocal_effects
run_state_p.def_effectful_abstract_eval(_run_state_abstract_eval)

def _run_state_jvp(primals: Sequence[Any], tangents: Sequence[Any], *,
                   jaxpr: core.Jaxpr, which_linear: tuple[bool, ...],
                   is_initialized: tuple[bool, ...]):
  if not all(is_initialized):
    raise NotImplementedError("Uninitialized Refs are not supported in jvp.")
  nonzero_tangents: list[bool] = [not isinstance(t, ad_util.Zero) for t in tangents]
  discharged_jaxpr = discharge_state(jaxpr)
  for _ in range(len(nonzero_tangents)):
    _, out_nonzero_tangents = ad.jvp_jaxpr(
        discharged_jaxpr, nonzero_tangents, instantiate=nonzero_tangents)
    if out_nonzero_tangents == nonzero_tangents:
      break
    nonzero_tangents = map(operator.or_, nonzero_tangents, out_nonzero_tangents)
  else:
    raise Exception("Invalid fixpoint")
  del discharged_jaxpr, out_nonzero_tangents
  tangents = [ad.instantiate_zeros(t) if inst else t
              for t, inst in zip(tangents, nonzero_tangents)]
  tangents = [t for t in tangents if type(t) is not ad_util.Zero]
  closed_jvp_jaxpr, _ = ad.jvp_jaxpr(jaxpr, nonzero_tangents, [])
  jvp_jaxpr_, jvp_consts = closed_jvp_jaxpr, closed_jvp_jaxpr.consts
  jvp_jaxpr = hoist_consts_to_refs(jvp_jaxpr_)
  jvp_which_linear = (*(False,) * len(jvp_consts), *which_linear, *(True,) * len(tangents))
  out = run_state_p.bind(*jvp_consts, *primals, *tangents, jaxpr=jvp_jaxpr,
                         which_linear=jvp_which_linear,
                         # TODO(sharadmv): compute this in the general case
                         is_initialized=(True,) * len(jvp_jaxpr.invars))
  out_consts, out_primals, out_tangents = split_list(out, [len(jvp_consts),
                                                           len(primals)])
  del out_consts
  out_tangents_iter = iter(out_tangents)
  out_tangents = [next(out_tangents_iter) if nz else ad_util.p2tz(p)
                  for p, nz in zip(out_primals, nonzero_tangents)]
  return out_primals, out_tangents
ad.primitive_jvps[run_state_p] = _run_state_jvp

@register_discharge_rule(run_state_p)
def _run_state_discharge_rule(ctx: DischargeContext,
                              *args: Any, jaxpr: core.Jaxpr,
                              which_linear: Sequence[bool],
                              is_initialized: tuple[bool, ...]):
  if not all(is_initialized):
    raise NotImplementedError(
        "Uninitialized Refs are not supported in discharge."
    )
  out_vals = run_state_p.bind(*args, jaxpr=jaxpr, which_linear=which_linear,
                              is_initialized=is_initialized)
  new_invals = []
  for discharge, out_val in zip(ctx.should_discharge, out_vals):
    new_invals.append(out_val if discharge else None)
  return new_invals, out_vals

def initial_style_jaxpr(
    fun: Callable, in_tree: PyTreeDef, in_avals: Sequence[core.AbstractValue],
    dbg: core.DebugInfo,
  ) -> core.Jaxpr:
  return _initial_style_jaxpr(fun, in_tree, tuple(in_avals), dbg)

@weakref_lru_cache
def _initial_style_jaxpr(fun: Callable,
                         in_tree: api_util.PyTreeDef,
                         in_avals: Sequence[core.AbstractValue],
                         debug: core.DebugInfo):
  avals_ft = ft.pack(((ft.FTPyTree(list(in_avals), in_tree),), {}))
  jaxpr, _ = pe.trace_to_jaxpr(fun, avals_ft, debug)
  return jaxpr


def run_state[T](f: Callable[..., None]) -> Callable[[T], T]:
  def wrapped(args):
    dbg = api_util.debug_info("run_state", f, (args,), {})
    flat_args, in_tree = tree_util.tracing_registry.flatten(args)
    ref_avals, ref_args = unzip2(map(get_ref_aval_from_value, flat_args))
    # There may be some uninitialized values here in ref_args.
    jaxpr_ = initial_style_jaxpr(f, in_tree, ref_avals, dbg)
    consts = jaxpr_.consts
    jaxpr = hoist_consts_to_refs(jaxpr_)
    which_linear = (False,) * (len(consts) + len(ref_args))
    refs_is_initialized = tuple(r is not uninitialized for r in ref_args)
    init_args = tuple(r for r in ref_args if r is not uninitialized)
    # Consts are always initialized.
    is_initialized = (True,) * len(consts) + refs_is_initialized
    out_const_flat = run_state_p.bind(*consts, *init_args, jaxpr=jaxpr,
                                      which_linear=which_linear,
                                      is_initialized=is_initialized)
    _, out_flat = split_list(out_const_flat, [len(consts)])
    return in_tree.unflatten(out_flat)
  return wrapped

def run_state_reference(f: Callable[..., None]):
  def wrapped(args):
    dbg = api_util.debug_info("run_state", f, (args,), {})
    flat_args, in_tree = tree_util.tracing_registry.flatten(args)
    ref_avals, ref_args = unzip2(map(get_ref_aval_from_value, flat_args))
    jaxpr_ = initial_style_jaxpr(f, in_tree, ref_avals, dbg)
    consts = jaxpr_.consts
    jaxpr = hoist_consts_to_refs(jaxpr_)
    discharged_closed_jaxpr = discharge_state(jaxpr)
    discharged_jaxpr, discharged_consts = discharged_closed_jaxpr, discharged_closed_jaxpr.consts

    # Initialize any uninitialized values here in ref_args in the reference.
    ref_args = [
        _default_initialization(aval) if r is uninitialized else r
        for r, aval in zip(ref_args, ref_avals)
    ]

    out_const_flat = core.eval_jaxpr(discharged_jaxpr, discharged_consts,
                                     *consts, *ref_args)
    _, out_flat = split_list(out_const_flat, [len(consts)])
    return in_tree.unflatten(out_flat)
  return wrapped

@register_discharge_rule(pjit.jit_p, unpin_linvals=True)
def _pjit_state_discharge_rule(
    ctx: DischargeContext, *args, jaxpr, in_shardings, out_shardings,
    in_layouts, out_layouts, **params):
  if not (any(isinstance(e, RefEffect) for e in jaxpr.effects)
          or any(isinstance(a, AbstractRef) for a in jaxpr.in_avals)):
    # Only internal ref effects
    jaxpr_ = discharge_state(jaxpr, strip_memory_space=ctx.strip_memory_space)
    out = pjit.jit_p.bind(
        *args,
        jaxpr=jaxpr_,
        in_shardings=in_shardings,
        out_shardings=out_shardings,
        in_layouts=in_layouts,
        out_layouts=out_layouts,
        **params,
    )
    new_invals = [None] * len(ctx.in_avals)
    return new_invals, out
  if not all(isinstance(s, sharding_impls.UnspecifiedValue) for s in (*in_shardings, *out_shardings)):
    raise NotImplementedError

  if not (all(l is None for l in in_layouts) and
          all(l is None for l in out_layouts)):
    raise NotImplementedError

  discharged_jaxpr = discharge_state(jaxpr, strip_memory_space=ctx.strip_memory_space)
  new_in_shardings = (sharding_impls.UNSPECIFIED,) * len(discharged_jaxpr.in_avals)
  new_out_shardings = (sharding_impls.UNSPECIFIED,) * len(discharged_jaxpr.out_avals)
  new_in_layouts = (None,) * len(discharged_jaxpr.in_avals)
  new_out_layouts = (None,) * len(discharged_jaxpr.out_avals)
  out_and_ref_vals = pjit.jit_p.bind(
      *args, jaxpr=discharged_jaxpr, in_shardings=new_in_shardings,
      out_shardings=new_out_shardings, in_layouts=new_in_layouts,
      out_layouts=new_out_layouts, **params)
  out_vals, ref_vals = split_list(out_and_ref_vals, [len(jaxpr.out_avals)])
  ref_vals_iter = iter(ref_vals)
  new_invals = tuple(next(ref_vals_iter) if isinstance(aval, AbstractRef)
                     else None for aval in ctx.in_avals)
  sentinel = object()
  assert next(ref_vals_iter, sentinel) is sentinel
  return new_invals, out_vals


@register_discharge_rule(custom_derivatives.custom_vjp_call_p, unpin_linvals=True)
def custom_vjp_call_discharge(ctx: DischargeContext, *args, call_jaxpr,
                              fwd_jaxpr_thunk, bwd, out_trees, symbolic_zeros,
                              num_consts):
  # Discharge happens after all AD is done, so we can discard the AD rules.
  del fwd_jaxpr_thunk, bwd, out_trees, symbolic_zeros, num_consts
  dis_closed_jaxpr = discharge_state(call_jaxpr, strip_memory_space=ctx.strip_memory_space)
  dis_jaxpr, dis_consts = dis_closed_jaxpr, dis_closed_jaxpr.consts
  outs = _eval_jaxpr_ad_error(dis_jaxpr, dis_consts, args)
  out_vals, ref_vals = split_list(outs, [len(call_jaxpr.out_avals)])
  ref_vals_ = iter(ref_vals)
  new_invals = [next(ref_vals_) if isinstance(aval, AbstractRef) else None
                for aval in ctx.in_avals]
  assert next(ref_vals_, None) is None
  return new_invals, out_vals

@partial(custom_derivatives.custom_jvp, nondiff_argnums=(0,))
def _eval_jaxpr_ad_error(dis_jaxpr, consts, args):
  return core.eval_jaxpr(dis_jaxpr, consts, *args)
@_eval_jaxpr_ad_error.defjvp
def _eval_jaxpr_ad_error_jvp(*_):
  raise Exception("should be unreachable, AD after discharge")


@register_discharge_rule(custom_batching.custom_vmap_p, unpin_linvals=True)
def custom_vmap_call_discharge(
    ctx: DischargeContext, *args, call, rule, in_tree, out_tree
):
  dis_closed_jaxpr = discharge_state(call, strip_memory_space=ctx.strip_memory_space)
  if not any(isinstance(a, AbstractRef) for a in ctx.in_avals):
    # No Refs cross the boundary; keep the primitive for subsequent batching.
    out = custom_batching.custom_vmap_p.bind(
        *args,
        call=dis_closed_jaxpr,
        rule=rule,
        in_tree=in_tree,
        out_tree=out_tree,
    )
    return [None] * len(ctx.in_avals), out
  # Refs cross the boundary: drop the batching rule (discharge runs after
  # batching) and inline the discharged body, threading updated Ref values
  # back to their inputs.
  outs = _eval_jaxpr_batching_error(
      dis_closed_jaxpr, dis_closed_jaxpr.consts, args)
  out_vals, ref_vals = split_list(outs, [len(call.out_avals)])
  ref_vals_iter = iter(ref_vals)
  new_invals = [
      next(ref_vals_iter) if isinstance(aval, AbstractRef) else None
      for aval in ctx.in_avals
  ]
  sentinel = object()
  assert next(ref_vals_iter, sentinel) is sentinel
  return new_invals, out_vals

def _eval_jaxpr_batching_error(dis_jaxpr, consts, args):
  @custom_batching.custom_vmap
  def run(*args):
    return core.eval_jaxpr(dis_jaxpr, consts, *args)
  @run.def_vmap
  def _(*_):
    raise Exception("should be unreachable, batching after discharge")
  return run(*args)
