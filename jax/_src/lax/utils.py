# Copyright 2018 The JAX Authors.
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

# This module contains utility functions split out of jax._src.lax.lax to
# avoid cyclic dependencies. Definitions that are used at import time by
# multiple modules can go here.

from functools import partial

import numpy as np
from typing import cast

from jax._src import config
from jax._src import core
from jax._src import dispatch
from jax._src import dtypes
from jax._src import mesh as mesh_lib
from jax._src import state
from jax._src.named_sharding import (DuplicateSpecError, NamedSharding,
                                     flatten_spec_no_none)
from jax._src.partition_spec import PartitionSpec as P
from jax._src.layout import (AutoLayoutSingleton, AutoLayout, get_layout_mode,
                             LayoutMode)
from jax._src.util import safe_zip
from jax._src.typing import DimSize, DType, Shape

zip, unsafe_zip = safe_zip, zip


def _axis_pos(partitions, axis) -> tuple[int, tuple] | None:
  """Dim that `axis` is sharded on, and the axes before it on that dim.

  E.g. _axis_pos((None, ('x', 'y')), 'y') == (1, ('x',)),
       _axis_pos((None, ('x', 'y')), 'x') == (1, ()), and
       _axis_pos((None, ('x', 'y')), 'z') is None.
  """
  for i, p in enumerate(partitions):
    if p is None:
      continue
    p = p if isinstance(p, tuple) else (p,)
    if axis in p:
      return i, p[:p.index(axis)]
  return None


def _check_no_collectives_dim_change(prim_name: str, in_parts, out_parts):
  forbidden_axes = config.no_collectives.value
  if not forbidden_axes:
    return
  in_axes = set(flatten_spec_no_none(in_parts))
  out_axes = set(flatten_spec_no_none(out_parts))
  for r in forbidden_axes:
    if (r in in_axes and r in out_axes and
        _axis_pos(in_parts, r) != _axis_pos(out_parts, r)):
      raise core.ForbiddenCollectiveError(
          f"Collective across axis '{r}' is forbidden by `no_collectives`, but"
          f" `{prim_name}` changes the sharded dimension or sub-axis position"
          f" of axis '{r}'.")


def _check_no_collectives(prim, out_s_list, avals):
  forbidden_axes = config.no_collectives.value
  if not forbidden_axes or not avals:
    return
  avals = [a for a in avals if isinstance(a, core.ShapedArray)]
  if not avals or not out_s_list:
    return

  in_mesh = _get_abstract_mesh_from_avals(avals)
  if isinstance(in_mesh, AllAutoArgs):
    return
  out_mesh = out_s_list[0].mesh

  in_specs = [a.sharding.spec for a in avals]
  out_specs = [s.spec for s in out_s_list]

  in_part = {a for s in in_specs for a in flatten_spec_no_none(s)}
  in_unreduced = set().union(*(s.unreduced for s in in_specs))

  for out_s in out_specs:
    out_part = set(flatten_spec_no_none(out_s))
    out_unreduced = out_s.unreduced
    for r in forbidden_axes:
      if (in_mesh._name_to_type.get(r) != mesh_lib.AxisType.Explicit or
          out_mesh._name_to_type.get(r) != mesh_lib.AxisType.Explicit):
        continue
      if r in in_unreduced and r not in out_unreduced:
        raise core.ForbiddenCollectiveError(
            f"Collective across axis '{r}' is forbidden by `no_collectives`, but"
            f" `{prim.name}` consumes unreduced axis '{r}' without keeping it"
            " unreduced in the output."
        )
      if r in in_part and r not in out_part and r not in out_unreduced:
        raise core.ForbiddenCollectiveError(
            f"Collective across axis '{r}' is forbidden by `no_collectives`, but"
            f" `{prim.name}` loses sharding axis '{r}' in the output without"
            " marking it unreduced."
        )


def input_dtype(x, *_, out_dtype=None, **__):
  if out_dtype is not None:
    return dtypes.canonicalize_dtype(out_dtype)
  return x.dtype

def _argnum_weak_type(*argnums):
  return lambda *args, **_: all(args[i].weak_type for i in argnums)

def unreduced_is_high(sharding_param: str | None = None):
  def _is_high(*avals, **params):
    if any(a.is_high for a in avals):
      return True
    if sharding_param is not None:
      s = params.get(sharding_param)
      return isinstance(s, NamedSharding) and bool(s.spec.unreduced)
    return False
  return _is_high


def register_unreduced_lojax(prim: core.Primitive,
                             sharding_param: str | None = None):
  def _to_lojax(*hi_args, **params):
    from jax._src import pjit, shard_map  # pyrefly: ignore[missing-import]
    from jax._src.lax import lax  # pyrefly: ignore[missing-import]

    in_avals = [core.typeof(x) for x in hi_args]
    out_avals, _ = prim.abstract_eval(*in_avals, **params)
    if not any(a.is_high for a in in_avals):
      assert sharding_param is not None and params[sharding_param].spec.unreduced
      mid = prim.bind(*hi_args, **(params | {sharding_param: None}))
      return pjit.reshard(mid, params[sharding_param])

    out_avals = out_avals if prim.multiple_results else [out_avals]
    out_u_set = out_avals[0].sharding.spec.unreduced
    assert all(a.sharding.spec.unreduced == out_u_set for a in out_avals)
    lo_args = [lo_x for x, a in zip(hi_args, in_avals)
               for lo_x in a.lower_val(x)]
    if not out_u_set:
      assert any(a.mat.unreduced for a in in_avals)
      with config.auto_pcast(True):
        lo_args = core.auto_insert_reshard(*lo_args)
      lo_outs = prim.bind(*lo_args, **params)
    else:
      mesh = out_avals[0].sharding.mesh
      u_axes = core.order_wrt_mesh(mesh, out_u_set)
      u_dims = tuple(range(len(u_axes)))
      out_specs = [P(*u_axes, *(None,) * a.ndim) for a in out_avals]
      if not prim.multiple_results:
        out_specs, = out_specs

      def _local_fn(*local_args):
        squeezed = [lax.squeeze(v, u_dims) if a.is_high else v
                    for v, a in zip(local_args, in_avals)]
        with config.auto_pcast(True):
          squeezed = core.auto_insert_reshard(*squeezed)
        lo_params = params
        if (sharding_param is not None and
            isinstance(s := params.get(sharding_param), NamedSharding)):
          lo_s = NamedSharding(
              mesh_lib.get_abstract_mesh(),
              s.spec.update(unreduced=frozenset(), unreduced_kind=None))
          lo_params = params | {sharding_param: lo_s}
        outs = prim.bind(*squeezed, **lo_params)
        if prim.multiple_results:
          return [lax.expand_dims(o, u_dims) for o in outs]
        return lax.expand_dims(outs, u_dims)
      lo_outs = shard_map.shard_map(_local_fn, mesh=mesh, out_specs=out_specs,
                                    axis_names=frozenset(u_axes))(*lo_args)
    if prim.multiple_results:
      return [a.raise_val(o) for a, o in zip(out_avals, lo_outs)]
    out_aval, = out_avals
    return out_aval.raise_val(lo_outs)

  prim.is_high = unreduced_is_high(sharding_param)  # type: ignore
  prim.to_lojax = _to_lojax  # type: ignore


def standard_primitive(shape_rule, dtype_rule, name,
                       weak_type_rule=None, sharding_rule=None, vma_rule=None,
                       ur_rule=None, memory_space_rule=None, layout_rule=None):
  weak_type_rule = weak_type_rule or _standard_weak_type_rule
  prim = core.Primitive(name)
  prim.def_impl(partial(dispatch.apply_primitive, prim))
  prim.def_abstract_eval(
      partial(standard_abstract_eval, prim, shape_rule, dtype_rule,
              weak_type_rule, sharding_rule, vma_rule, ur_rule,
              memory_space_rule, layout_rule))
  return prim

def _get_array_abstraction_level(a): return a.array_abstraction_level

class AllAutoArgs:
  pass
all_auto_args = AllAutoArgs()

def _get_abstract_mesh_from_avals(in_avals) -> mesh_lib.AbstractMesh | AllAutoArgs:
  m = None
  all_auto = False
  for a in in_avals:
    if a is core.abstract_token:
      continue
    if a.sharding.mesh.empty:
      continue
    if m is not None and m != a.sharding.mesh:
      if m.are_all_axes_auto and a.sharding.mesh.are_all_axes_auto:
        all_auto = True
        continue
      raise ValueError(
          f'Mesh for all inputs should be equal. Got one mesh: {m} and'
          f' another mesh: {a.sharding.mesh}')
    m = a.sharding.mesh
  if all_auto:
    return all_auto_args
  return mesh_lib.empty_abstract_mesh if m is None else m

def call_ur_rule(prim, ur_rule, out_s, num_out, *avals, **kwargs):
  if ur_rule is not None:
    return ur_rule(*avals, **kwargs)

  if any(a.sharding.spec.unreduced or a.sharding.spec.reduced or
         a.mat.unreduced or a.mat.reduced for a in avals):
    raise NotImplementedError(
        f'unreduced/reduced rule for {prim.name} is not implemented. Please'
        ' file an issue at https://github.com/jax-ml/jax/issues')
  # Only handles explicit mode. No need to handle manual mode here.
  if any(s.spec.unreduced or s.spec.reduced
         for s in ([out_s] if num_out is None else out_s) if s is not None):
    raise NotImplementedError(
        f'unreduced/reduced rule for {prim.name} is not implemented. Please'
        ' file an issue at https://github.com/jax-ml/jax/issues')
  return ((frozenset(), frozenset(), None) if num_out is None else
          ([frozenset()] * num_out, [frozenset()] * num_out, [None] * num_out))

def call_sharding_rule(prim, sh_rule, ur_rule, num_out, *avals, **kwargs):
  cur_mesh = mesh_lib.get_abstract_mesh()
  aval_mesh = _get_abstract_mesh_from_avals(avals)
  all_auto = isinstance(aval_mesh, AllAutoArgs)
  if ((cur_mesh.empty or cur_mesh._are_all_axes_auto_or_manual) and
      (all_auto or aval_mesh._are_all_axes_auto_or_manual or
       (aval_mesh.empty and cur_mesh._are_all_axes_auto_or_manual))):
    out_mesh = cur_mesh if (all_auto or aval_mesh.empty) else aval_mesh
    out_s = NamedSharding(out_mesh, P())
    return out_s if num_out is None else [out_s] * num_out
  if sh_rule is None:
    raise core.ShardingTypeError(
        f'sharding rule for {prim.name} is not implemented. Please file an'
        ' issue at https://github.com/jax-ml/jax/issues. You can work around'
        ' this error by dropping that operation into full auto sharding'
        ' mode via: `jax.sharding.auto_axes(fun, out_shardings=...)`')
  out_s = sh_rule(*avals, **kwargs)
  unreduced, reduced, u_kind = call_ur_rule(
      prim, ur_rule, out_s, num_out, *avals, **kwargs)
  up = lambda sh, u, r, k: sh.update(spec=sh.spec.update(unreduced=u, reduced=r,
                                                         unreduced_kind=k))
  res = (up(out_s, unreduced, reduced, u_kind) if num_out is None else
         [up(s, u, r, k) for s, u, r, k in zip(out_s, unreduced, reduced, u_kind)])
  _check_no_collectives(prim, [res] if num_out is None else res, avals)
  return res

def call_shape_dtype_sharding_rule(
    prim, shape_rule, dtype_rule, sharding_rule, ur_rule, multi_out, *avals,
    **kwargs):
  out_shapes = shape_rule(*avals, **kwargs)
  out_dtypes = dtype_rule(*avals, **kwargs)
  num_out = len(out_shapes) if multi_out else None
  try:
    out_shardings = call_sharding_rule(prim, sharding_rule, ur_rule, num_out,
                                       *avals, **kwargs)
  except DuplicateSpecError as e:
    if multi_out:
      raise
    avals_str = ', '.join(i.str_short(short_dtypes=True) for i in avals)
    mesh = mesh_lib.empty_abstract_mesh if e.mesh is None else e.mesh
    out_aval_str = core.str_short_aval(
        out_shapes, out_dtypes, mesh, e.pspec, core.empty_mat,
        core.MemorySpace.Device, short_dtypes=True)
    raise core.ShardingTypeError(
        f'{prim} operation with inputs: {avals_str} produces an illegally'
        f' sharded result: {out_aval_str}') from e
  return out_shapes, out_dtypes, out_shardings

mosaic_tpu_layout_rule = None

def _shard_aval(aval):
  mesh = aval.sharding.mesh
  if mesh.are_all_axes_manual or mesh.empty:
    shard_shape = aval.shape
  else:
    assert mesh.are_all_axes_explicit
    shard_shape = aval.sharding.shard_shape(aval.shape)
  return aval.update(shape=shard_shape, sharding=None,
                     manual_axis_type=core.empty_mat)

def check_minor_dims_tile_size(prim_name: str, in_aval, out_aval):
  if not in_aval.layout.tiling:
    return
  tiles = in_aval.layout.tiling[0]
  for d, tile_size in zip(in_aval.layout.major_to_minor[-len(tiles):], tiles):
    in_size, out_size = in_aval.shape[d], out_aval.shape[d]
    if in_size != out_size and (in_size < tile_size or out_size < tile_size):
      raise ValueError(
          f'`{prim_name}` cannot change the shard shape of a tiled minor'
          f' dimension below its tile size. Dimension {d} has tile size'
          f' {tile_size}, input shard shape {in_aval.shape}, and output shard'
          f' shape {out_aval.shape} with layout {in_aval.layout}.')

def call_layout_rule(prim, layout_rule, in_avals, out_avals, **kwargs):
  cur_layout_mode = get_layout_mode()
  if cur_layout_mode is LayoutMode.AUTO:
    assert all(isinstance(a.layout, AutoLayoutSingleton) for a in in_avals)
    return (AutoLayout,) * len(out_avals) if prim.multiple_results else AutoLayout
  if cur_layout_mode is LayoutMode.PALLAS_TPU:
    return mosaic_tpu_layout_rule(prim, in_avals, out_avals, **kwargs)  # type: ignore
  if cur_layout_mode is LayoutMode.PALLAS_GPU:
    from jax._src.pallas.mosaic_gpu.layout_rules import mgpu_layout_rule
    return mgpu_layout_rule(prim, in_avals, out_avals, **kwargs)

  assert cur_layout_mode is LayoutMode.JAX
  cur_mesh = mesh_lib.get_abstract_mesh()
  if not cur_mesh.empty and not cur_mesh.are_all_axes_explicit_or_manual:
    raise ValueError('Layout in Types can only be used in Explicit mode or '
                     'Manual mode.')
  if layout_rule is None:
    raise NotImplementedError(
        f'Missing layout rule for {prim}. Please file an issue at'
        ' https://github.com/jax-ml/jax/issues')
  in_avals = [_shard_aval(a) for a in in_avals]
  out_avals = [_shard_aval(a) for a in out_avals]
  return layout_rule(out_avals if prim.multiple_results else out_avals[0],
                     *in_avals, **kwargs)


def _default_memory_space_rule(prim, *avals, **kwargs):
  if all(a.memory_space == core.MemorySpace.Any for a in avals):
    return core.MemorySpace.Any
  prev_aval = None
  for a in avals:
    if not a.ndim:
      continue
    if prev_aval is not None and prev_aval.memory_space != a.memory_space:
      raise ValueError(
          f'memory_space of all inputs passed to `{prim.name}` must be the'
          f' same. Got one operand with type: {prev_aval.str_short()} and'
          f' another operand with type: {a.str_short()}')
    prev_aval = a
  if prev_aval is None:
    return core.MemorySpace.Device
  return prev_aval.memory_space

def multi_mem_space_rule(prim, num_out, *avals, **kwargs):
  out_mem_space = _default_memory_space_rule(prim, *avals, **kwargs)
  return [out_mem_space] * num_out

def manual_rule(prim, vma_rule, ur_rule, multi_out, *avals, **kwargs):
  out_vma = vma_rule(*avals, **kwargs)
  num_out = len(out_vma) if multi_out else None
  if mesh_lib.get_abstract_mesh().are_all_axes_manual:
    out_s = None if num_out is None else [None] * num_out
    out_unreduced, out_reduced, u_kind = call_ur_rule(
        prim, ur_rule, out_s, num_out, *avals, **kwargs)
  else:
    # TODO(yashkatariya): Handle partial manual unreduced/reduced.
    if any(a.mat.unreduced or a.mat.reduced for a in avals):
      raise NotImplementedError(
          f'{prim.name}: unreduced/reduced on manual axes is only supported when'
          ' all mesh axes are manual.')
    out_unreduced, out_reduced, u_kind = (
        (frozenset(), frozenset(), None) if num_out is None else
        ([frozenset()] * num_out, [frozenset()] * num_out, [None] * num_out))
  if num_out is None:
    return core.ManualAxisType(varying=out_vma, unreduced=out_unreduced,
                               reduced=out_reduced, unreduced_kind=u_kind)  # type: ignore
  else:
    return [core.ManualAxisType(varying=v, unreduced=u, reduced=r, unreduced_kind=k)
            for v, u, r, k in zip(out_vma, out_unreduced, out_reduced, u_kind)]  # type: ignore


def standard_abstract_eval(
    prim, shape_rule, dtype_rule, weak_type_rule, sharding_rule, vma_rule,
    ur_rule, memory_space_rule, layout_rule, *avals, **kwargs):
  assert not prim.multiple_results
  for a in avals:
    if isinstance(a, state.AbstractRef):
      raise ValueError(f'Attempting to pass a Ref {a} to a primitive: '
                       f'{prim} -- did you forget to unpack ([...]) the ref?')
    if not isinstance(a, core.ShapedArray):
      raise ValueError(f'Attempting to pass an unexpected type {a} to a '
                       f'primitive: {prim}')
  weak_type = weak_type_rule(*avals, **kwargs)
  least_specialized = type(max(avals, key=_get_array_abstraction_level))
  if least_specialized is core.ShapedArray:
    core.check_avals_context_mesh(avals, prim.name)
    out_shape, out_dtype, out_sharding = call_shape_dtype_sharding_rule(
        prim, shape_rule, dtype_rule, sharding_rule, ur_rule, False,
        *avals, **kwargs)
    out_mat = manual_rule(prim, vma_rule, ur_rule, False, *avals, **kwargs)
    out_mem_space = (_default_memory_space_rule(prim, *avals, **kwargs)
                     if memory_space_rule is None else
                     memory_space_rule(*avals, **kwargs))
    out_aval = core.ShapedArray(
        out_shape, out_dtype, weak_type=weak_type, sharding=out_sharding,
        manual_axis_type=out_mat, memory_space=out_mem_space)
    out_layout = call_layout_rule(
        prim, layout_rule, in_avals=avals, out_avals=[out_aval], **kwargs)
    out_aval = out_aval.update(layout=out_layout)
    core.check_avals_context_mesh([out_aval], prim.name)
    return out_aval
  else:
    raise TypeError(avals, least_specialized)

def standard_multi_result_abstract_eval(
    prim, shape_rule, dtype_rule, weak_type_rule, sharding_rule, vma_rule,
    ur_rule, layout_rule, *avals, **kwargs):
  assert prim.multiple_results
  assert all(isinstance(aval, core.ShapedArray) for aval in avals), avals
  least_specialized = max(map(type, avals), key=_get_array_abstraction_level)
  weak_types = weak_type_rule(*avals, **kwargs)
  if least_specialized is core.ShapedArray:
    core.check_avals_context_mesh(avals, prim.name)
    out_shapes, out_dtypes, out_shardings = call_shape_dtype_sharding_rule(
        prim, shape_rule, dtype_rule, sharding_rule, ur_rule, True,
        *avals, **kwargs)
    out_mats = manual_rule(prim, vma_rule, ur_rule, True, *avals, **kwargs)
    out_mem_spaces = multi_mem_space_rule(prim, len(out_shapes), *avals, **kwargs)
    if isinstance(weak_types, bool):
      weak_types = (weak_types,) * len(out_shapes)
    out_avals = [core.ShapedArray(s, d, weak_type=weak_type, sharding=sh,
                                  manual_axis_type=mat, memory_space=ms)
                 for s, d, weak_type, sh, mat, ms in zip(
                     out_shapes, out_dtypes, weak_types, out_shardings,
                     out_mats, out_mem_spaces)]
    out_layouts = call_layout_rule(
        prim, layout_rule, in_avals=avals, out_avals=out_avals, **kwargs)
    out_avals = [o.update(layout=l) for o, l in zip(out_avals, out_layouts)]
    core.check_avals_context_mesh(out_avals, prim.name)
    return out_avals
  else:
    raise TypeError(avals, least_specialized)


def _standard_weak_type_rule(*avals, **kwargs):
  return all(aval.weak_type for aval in avals)

def dtype_to_string(dtype):
  try:
    return str(np.dtype(dtype).name)
  except TypeError:
    pass
  try:
    return dtype.name
  except AttributeError:
    pass
  return str(dtype)

_int32_max = np.iinfo(np.int32).max
_uint32_max = np.iinfo(np.uint32).max

def int_dtype_for_dim(d: DimSize, *, signed: bool) -> DType:
  """Returns a integer dtype large enough to contain indices in dimension d."""
  if signed:
    if not core.is_constant_dim(d):
      return dtypes.default_int_dtype()
    return np.dtype(np.int64) if d > _int32_max else np.dtype(np.int32)
  else:
    if not core.is_constant_dim(d):
      return dtypes.default_uint_dtype()
    return np.dtype(np.uint64) if d > _uint32_max else np.dtype(np.uint32)

def int_dtype_for_shape(shape: Shape, *, signed: bool) -> DType:
  """Returns a integer dtype large enough to contain indices in `shape`."""
  if signed:
    for d in shape:
      if core.is_constant_dim(d):
        if d > _int32_max:
          return np.dtype(np.int64)
      else:
        return dtypes.default_int_dtype()
    return np.dtype(np.int32)
  else:
    for d in shape:
      if core.is_constant_dim(d):
        if d > _uint32_max:
          return np.dtype(np.uint64)
      else:
        return dtypes.default_uint_dtype()
    return np.dtype(np.uint32)


def ensure_shaped(*avals: core.AbstractValue) -> tuple[core.ShapedArray | state.AbstractRef, ...]:
  """Cast all inputs to ShapedArray with a runtime instance check."""
  if any(not isinstance(aval, (core.ShapedArray, state.AbstractRef)) for aval in avals):
    raise ValueError(f"Expected ShapedArray; got {[type(aval) for aval in avals]}")
  return tuple(cast(core.ShapedArray | state.AbstractRef, aval) for aval in avals)


def index_dtype_for_axis_size(
    indices_dtype: DType,
    axis_size: DimSize,
    wrap_negative_indices: bool,
) -> DType:
  """Upcast indices_dtype if necessary to avoid overflow."""
  # The primary way we can overflow is negative index + axis_size if axis_size
  # is larger than indices_dtype max. For simplicity, though, we just upcast
  # whenever wrapping negative indices. This could be changed in the future.
  if not wrap_negative_indices or dtypes.issubdtype(indices_dtype, np.unsignedinteger):
    return indices_dtype
  return int_dtype_for_dim(axis_size, signed=True)
