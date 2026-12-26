# Copyright 2021 The JAX Authors.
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

from __future__ import annotations

from collections.abc import Callable, Sequence, Iterable
import contextlib
from dataclasses import dataclass, replace
from functools import partial
import inspect
import logging
import math
import weakref
from typing import NamedTuple, Any, Concatenate, overload
import warnings

import numpy as np

from jax._src import api
from jax._src import api_util
from jax._src import config
from jax._src import core
from jax._src import dispatch
from jax._src import dtypes
from jax._src import effects as effects_lib
from jax._src import mesh as mesh_lib
from jax._src import op_shardings
from jax._src import profiler
from jax._src import reduction_order as reduction_order_lib
from jax._src import sharding_impls
from jax._src import source_info_util
from jax._src import stages
from jax._src import traceback_util
from jax._src import tree_util
from jax._src import util
from jax._src import xla_bridge as xb
from jax._src.core import typeof
from jax._src.api_util import (
    flatten_axes, donation_vector, check_callable, resolve_argnums, debug_info,
    check_no_aliased_ref_args, _check_no_aliased_closed_over_refs,
    flatten_axis_resources)
from jax._src.interpreters import partial_eval as pe
from jax._src.partition_spec import PartitionSpec, UnreducedKind
from jax._src.interpreters import ad
from jax._src.interpreters import batching
from jax._src.interpreters import mlir
from jax._src.interpreters import pxla
from jax._src.interpreters import remat
from jax._src.lib.mlir import ir
from jax._src.lib.mlir.dialects import func as func_dialect
from jax._src.lib import _jax
from jax._src.lib import xla_client as xc
from jax._src.lib import jax_mlir_ext
from jax._src.mesh import AbstractMesh
from jax._src.sharding import Sharding, IndivisibleError
from jax._src.named_sharding import remove_size_one_mesh_axis_from_spec
from jax._src.sharding_impls import (
    NamedSharding, GSPMDSharding,
    make_single_device_sharding, UNSPECIFIED, UnspecifiedValue,
    prepare_axis_resources, parse_flatten_op_sharding, canonicalize_sharding,
    _internal_use_concrete_mesh)
from jax._src.layout import (Format, Layout, AutoLayoutSingleton,
                             get_layout_for_vmap, AutoLayout, use_layout_mode,
                             LayoutMode)
from jax._src.state.types import RefEffect
from jax._src.traceback_util import api_boundary
from jax._src import flattree as ft
from jax._src.tree_util import (
    tree_flatten, tree_unflatten, tree_leaves, tree_structure, treedef_children,
    PyTreeDef, none_leaf_registry as none_lr, tree_map)
from jax._src.typing import Array, ArrayLike
from jax._src.util import (
    HashableFunction, safe_map, safe_zip, wraps, distributed_debug_log,
    split_list, split_list_checked, weakref_lru_cache, merge_lists, subs_list,
    fun_name)
from jax._src.lib import jax_jit

map, unsafe_map = safe_map, map
zip, unsafe_zip = safe_zip, zip

traceback_util.register_exclusion(__file__)

PjitSharding = GSPMDSharding | UnspecifiedValue
P = PartitionSpec

logger = logging.getLogger(__name__)


class PjitInfo(NamedTuple):
  """Things that we know about a jit instance before it is called.

  In other words, this structure contains arguments to jit()/pjit(),
  preprocessed and validated.
  """
  fun_sourceinfo: str
  fun_signature: inspect.Signature | None
  # Shardings, as specified by the user. These can either be UNSPECIFIED or they
  # can be a tree (prefix) of shardings or None.
  user_specified_in_shardings: bool
  in_shardings_treedef: PyTreeDef
  in_shardings_leaves: tuple[Any, ...]
  out_shardings_treedef: PyTreeDef
  out_shardings_leaves: tuple[Any, ...]
  in_layouts_treedef: PyTreeDef
  in_layouts_leaves: tuple[Any, ...]
  out_layouts_treedef: PyTreeDef
  out_layouts_leaves: tuple[Any, ...]
  static_argnums: tuple[int, ...]
  static_argnames: tuple[str, ...]
  donate_argnums: tuple[int, ...]
  donate_argnames: tuple[str, ...]
  device: xc.Device | None
  backend: str | None
  keep_unused: bool
  inline: bool | api.Inline
  use_resource_env: bool  # False for jit, True for pjit
  compiler_options_kvs: tuple[tuple[str, Any], ...]

  # Hash and compare PjitInfo by identity when used as a cache key.
  def __hash__(self):
    return id(self)

  def __eq__(self, other):
    return self is other


def _run_python_pjit(p, args_flat, fun: Callable, args, kwargs):
  for arg in args_flat:
    dispatch.check_arg(arg)

  jaxpr = p.params['jaxpr']
  try:
    if (core.trace_state_clean() and not config.debug_key_reuse.value
        and not any(a.is_high for a in (*jaxpr.in_avals, *jaxpr.out_avals))):
      params = p.params
      if jaxpr.is_high:
        # Only intermediates are hijax. Lower to lojax here so that we compile
        # directly, which lets the C++ dispatch path call the executable.
        params = dict(params, jaxpr=pe.lower_jaxpr2(jaxpr))
        jaxpr = params['jaxpr']
      args_flat = map(core.full_lower, args_flat)
      core.check_eval_args(args_flat)
      out_flat, compiled, profiler, const_args = _pjit_call_impl_python(
          *args_flat, **params)
    else:
      out_flat = jit_p.bind(*args_flat, **p.params)
      compiled = None
      profiler = None
      const_args = []
  except stages.DeviceAssignmentMismatchError as e:
    fails, = e.args
    fun_name = getattr(fun, '__qualname__', getattr(fun, '__name__', str(fun)))
    arg_types = map(convert_to_metaty, args_flat)
    msg = stages._device_assignment_mismatch_error(
        fun_name, fails, arg_types, 'jit', p.arg_names)
    raise ValueError(msg) from None
  except dtypes.InvalidInputException as e:
    arg_names = [''] * len(args_flat) if p.arg_names is None else p.arg_names
    # Run canonicalization again to figure out which arg failed.
    if p.params['jaxpr'].consts:
      raise TypeError(e.args[0]) from e
    else:
      for arg, name, aval in zip(args_flat, arg_names, p.in_avals):
        try:
          val = dtypes.canonicalize_value(arg)
          if type(val) not in pxla.shard_arg_handlers:
            raise dtypes.InvalidInputException(
                f"Argument '{name}' of type {type(arg)} is not a valid JAX type.")
        except dtypes.InvalidInputException as _:
          # Reraise as TypeError with the new message.
          raise TypeError(
              f"Argument '{name}' of shape {aval.str_short()} of type"
              f' {type(arg)} is not a valid JAX type.') from e
      raise AssertionError("Unreachable") from e
  except api_util.InternalFloatingPointError as e:
    if getattr(fun, '_apply_primitive', False):
      raise FloatingPointError(
          f"invalid value ({e.ty}) encountered in {fun.__qualname__}") from None
    api_util.maybe_recursive_nan_check(e, fun, args, kwargs)  # should always raise.
    raise RuntimeError("Internal error") from e  # fall-back error to be safe.
  outs = tree_unflatten(p.out_tree, out_flat)
  return (outs, out_flat, p.out_tree, args_flat, jaxpr, compiled, profiler,
          const_args)


def _need_to_rebuild_with_fdo(pgle_profiler):
  return (pgle_profiler is not None and pgle_profiler.is_enabled()
          and not pgle_profiler.is_fdo_consumed())

def _get_fastpath_data(
    executable, out_tree, args_flat, out_flat, effects,
    pgle_profiler, const_args: Sequence[ArrayLike]
    ) -> pxla.MeshExecutableFastpathData | None:
  if (
      executable is None
      or not isinstance(executable, pxla.MeshExecutable)
      or not isinstance(executable.unsafe_call, pxla.ExecuteReplicated)
      # No effects in computation
      or executable.unsafe_call.ordered_effects
      or executable.unsafe_call.has_unordered_effects
      # no ref state effects
      or any(isinstance(e, RefEffect) for e in effects)
      or _need_to_rebuild_with_fdo(pgle_profiler)
      or config.no_execution.value
  ):
    return None

  out_reflattened, out_tree = pxla.reflatten_outputs_for_dispatch(out_tree, out_flat)
  if not all(isinstance(x, xc.ArrayImpl) for x in out_reflattened):
    return None

  out_avals = [o.aval for o in out_reflattened]
  out_committed = [o._committed for o in out_reflattened]
  kept_var_bitvec = [i in executable._kept_var_idx
                      for i in range(len(const_args) + len(args_flat))]
  in_shardings = [
      sharding_impls.physical_sharding(a, s)
      if a is not core.abstract_token and dtypes.issubdtype(a.dtype, dtypes.extended)
      else s for s, a in zip(executable._in_shardings, executable.in_avals)
  ]
  out_shardings = [
      sharding_impls.physical_sharding(a, s)
      if a is not core.abstract_token and dtypes.issubdtype(a.dtype, dtypes.extended)
      else s for s, a in zip(executable._out_shardings, executable.out_avals)
  ]
  return pxla.MeshExecutableFastpathData(
      executable.xla_executable, out_tree, in_shardings,
      out_shardings, out_avals, out_committed, kept_var_bitvec,
      executable._dispatch_in_layouts, const_args)

def make_jit_cpp_cache(capacity):
  return _jax.PjitFunctionCache(capacity=capacity)

# The entries are doubled here from the default 4096 because _pjit_call_impl
# also has a cpp dispatch path and that would double the number of entries in
# the global shared cache.
# This cache is only used for jit's with only fun. For example: jax.jit(f)
_cpp_pjit_cache_fun_only = make_jit_cpp_cache(8192)

# This cache is used for jit where extra arguments are defined other than the
# fun. For example: jax.jit(f, donate_argnums=...) OR
# jax.jit(f, out_shardings=...), etc. We don't use the same cache because the
# capacity might get full very fast because of all the jitted function in JAX
# which might evict train_step for example.
_cpp_pjit_cache_explicit_attributes = make_jit_cpp_cache(8192)


def _get_cpp_global_cache(contains_explicit_attributes: bool):
  if contains_explicit_attributes:
    return _cpp_pjit_cache_explicit_attributes
  else:
    return _cpp_pjit_cache_fun_only


def _cpp_pjit(fun: Callable, jit_info: PjitInfo):

  @api_boundary
  def cache_miss(*args, **kwargs):
    # args do not include the const args
    # See https://docs.jax.dev/en/latest/internals/constants.html.
    if config.no_tracing.value:
      raise RuntimeError(f"re-tracing function {jit_info.fun_sourceinfo} for "
                         "`jit`, but 'no_tracing' is set")
    p, args_flat = _infer_params(fun, jit_info, args, kwargs)
    (outs, out_flat, out_tree, args_flat, jaxpr,
     executable, pgle_profiler, const_args) = _run_python_pjit(
         p, args_flat, fun, args, kwargs)

    maybe_fastpath_data = _get_fastpath_data(
        executable, out_tree, args_flat, out_flat, jaxpr.effects,
        pgle_profiler, const_args)

    return outs, maybe_fastpath_data, _need_to_rebuild_with_fdo(pgle_profiler)

  cache_key = pxla.JitGlobalCppCacheKeys(
      static_argnums=jit_info.static_argnums,
      static_argnames=jit_info.static_argnames,
      donate_argnums=jit_info.donate_argnums,
      donate_argnames=jit_info.donate_argnames,
      device=jit_info.device, backend=jit_info.backend,
      in_shardings_treedef=jit_info.in_shardings_treedef,
      in_shardings_leaves=jit_info.in_shardings_leaves,
      out_shardings_treedef=jit_info.out_shardings_treedef,
      out_shardings_leaves=jit_info.out_shardings_leaves,
      in_layouts_treedef=jit_info.in_layouts_treedef,
      in_layouts_leaves=jit_info.in_layouts_leaves,
      out_layouts_treedef=jit_info.out_layouts_treedef,
      out_layouts_leaves=jit_info.out_layouts_leaves,
      compiler_options_kvs=jit_info.compiler_options_kvs,
      keep_unused=jit_info.keep_unused)

  cpp_cache = (cache
               if ((cache := config.jax_jit_cpp_cache_obj.value) is not None
                   and core.trace_ctx.is_top_level())
               else _get_cpp_global_cache(cache_key.contains_explicit_attributes))

  cpp_pjit_f = _jax.pjit(
      fun_name(fun), fun, cache_miss, jit_info.static_argnums,
      jit_info.static_argnames, cache_key, tree_util.dispatch_registry,
      pxla.cc_shard_arg, cpp_cache)

  cpp_pjitted_f = wraps(fun)(cpp_pjit_f)
  cpp_pjitted_f._fun = fun  # pyrefly: ignore[missing-attribute]
  cpp_pjitted_f._jit_info = jit_info  # pyrefly: ignore[missing-attribute]
  cpp_jitted_f_class = type(cpp_pjitted_f)
  cpp_jitted_f_class.clear_cache = jit_evict_fn
  cpp_jitted_f_class.lower = jit_lower
  cpp_jitted_f_class.trace = jit_trace
  cpp_jitted_f_class.eval_shape = jit_eval_shape
  return cpp_pjitted_f


@api_boundary
def jit_trace(jit_func, *args, **kwargs) -> stages.Traced:
  p, args_flat = _infer_params(jit_func._fun, jit_func._jit_info, args, kwargs)
  arg_types = map(convert_to_metaty, args_flat)
  return stages.Traced(arg_types, p.params, p.in_tree, p.out_tree, p.consts,
                       jit_func._jit_info.fun_sourceinfo)

@api_boundary
def jit_lower(jit_func, *args, **kwargs):
  return jit_trace(jit_func, *args, **kwargs).lower()

@api_boundary
def jit_eval_shape(jit_func, *args, **kwargs):
  return jit_trace(jit_func, *args, **kwargs).out_info

def jit_evict_fn(self):
  self._clear_cache()
  pe.trace_to_jaxpr.evict_weakref(self._fun)
  _infer_params_cached.cache_clear()


def _split_layout_and_sharding(entries):
  entries_flat, treedef = tree_flatten(entries, is_leaf=lambda x: x is None)
  layouts, shardings = [], []

  for e in entries_flat:
    if isinstance(e, Format):
      layouts.append(e.layout)
      shardings.append(e.sharding)
    elif isinstance(e, (Layout, AutoLayoutSingleton)):
      raise ValueError(
          '`jax.jit` does not accept device-local layouts directly. Create '
          'a `Format` instance wrapping this device-local layout and pass '
          f'that to `jit` instead. Got {e}')
    else:
      layouts.append(None)
      shardings.append(e)

  assert len(layouts) == len(shardings)
  return tree_unflatten(treedef, layouts), tree_unflatten(treedef, shardings)

def _canonicalize_inline(inline: bool | api.Inline) -> api.Inline:
  if isinstance(inline, api.Inline):
    return inline
  if isinstance(inline, bool):
    return api.Inline.JAX_LATE if inline else api.Inline.AUTO
  raise ValueError(f"Invalid inline option: {inline!r}")


def _parse_jit_arguments(fun: Callable, *, in_shardings: Any,
                         out_shardings: Any,
                         static_argnums: int | Sequence[int] | None,
                         static_argnames: str | Iterable[str] | None,
                         donate_argnums: int | Sequence[int] | None,
                         donate_argnames: str | Iterable[str] | None,
                         keep_unused: bool, device: xc.Device | None,
                         backend: str | None, inline: bool | api.Inline,
                         compiler_options: dict[str, Any] | None,
                         use_resource_env: bool) -> PjitInfo:
  """Parses the arguments to jit/pjit.

  Performs any preprocessing and validation of the arguments that we can do
  ahead of time before the jit()-ed function is invoked.
  """
  check_callable(fun)

  inline = _canonicalize_inline(inline)

  if backend is not None or device is not None:
    warnings.warn(
        'backend and device argument on jit is deprecated. You can use'
        ' `jax.device_put(..., jax.local_devices(backend="cpu")[0])` on the'
        ' inputs to the jitted function to get the same behavior.',
        category=DeprecationWarning, stacklevel=5
    )
    if device is not None and backend is not None:
      raise ValueError("can't specify both a device and a backend for jit, "
                       f"got {device=} and {backend=}")
    if in_shardings is not None and not isinstance(in_shardings, UnspecifiedValue):
      raise ValueError('If backend or device is specified on jit, then '
                       'in_shardings should not be specified.')
    if out_shardings is not None and not isinstance(out_shardings, UnspecifiedValue):
      raise ValueError('If backend or device is specified on jit, then '
                       'out_shardings should not be specified.')

  if isinstance(in_shardings, list):
    # To be a tree prefix of the positional args tuple, in_axes can never be a
    # list: if in_axes is not a leaf, it must be a tuple of trees. However,
    # in cases like these users expect tuples and lists to be treated
    # essentially interchangeably, so we canonicalize lists to tuples here
    # rather than raising an error. https://github.com/jax-ml/jax/issues/2367
    in_shardings = tuple(in_shardings)

  in_layouts, in_shardings = _split_layout_and_sharding(in_shardings)
  out_layouts, out_shardings = _split_layout_and_sharding(out_shardings)

  in_shardings = prepare_axis_resources(in_shardings, 'in_shardings')
  out_shardings = prepare_axis_resources(out_shardings, 'out_shardings')

  user_specified_in_shardings = (in_shardings is not None and
                                 not isinstance(in_shardings, UnspecifiedValue))

  in_shardings_leaves, in_shardings_treedef = none_lr.flatten(in_shardings)
  out_shardings_leaves, out_shardings_treedef = none_lr.flatten(out_shardings)
  in_layouts_leaves, in_layouts_treedef = none_lr.flatten(in_layouts)
  out_layouts_leaves, out_layouts_treedef = none_lr.flatten(out_layouts)

  fun_sourceinfo = api_util.fun_sourceinfo(fun)
  fun_signature = api_util.fun_signature(fun)

  donate_argnums, donate_argnames, static_argnums, static_argnames = resolve_argnums(
      fun, fun_signature, donate_argnums, donate_argnames, static_argnums,
      static_argnames)

  compiler_options_kvs = (() if compiler_options is None else
                          tuple(compiler_options.items()))
  return PjitInfo(
        fun_sourceinfo=fun_sourceinfo,
        fun_signature=fun_signature,
        user_specified_in_shardings=user_specified_in_shardings,
        in_shardings_treedef=in_shardings_treedef,
        in_shardings_leaves=tuple(in_shardings_leaves),
        out_shardings_treedef=out_shardings_treedef,
        out_shardings_leaves=tuple(out_shardings_leaves),
        in_layouts_treedef=in_layouts_treedef,
        in_layouts_leaves=tuple(in_layouts_leaves),
        out_layouts_treedef=out_layouts_treedef,
        out_layouts_leaves=tuple(out_layouts_leaves),
        static_argnums=static_argnums,
        static_argnames=static_argnames, donate_argnums=donate_argnums,
        donate_argnames=donate_argnames, device=device, backend=backend,
        keep_unused=keep_unused, inline=inline,
        use_resource_env=use_resource_env,
        compiler_options_kvs=compiler_options_kvs)

def make_jit(fun: Callable,
             *,
             in_shardings: Any,
             out_shardings: Any,
             static_argnums: int | Sequence[int] | None,
             static_argnames: str | Iterable[str] | None,
             donate_argnums: int | Sequence[int] | None,
             donate_argnames: str | Iterable[str] | None,
             keep_unused: bool,
             device: xc.Device | None,
             backend: str | None,
             inline: bool | api.Inline,
             compiler_options: dict[str, Any] | None,
             use_resource_env: bool) -> Any:
  """jit() and pjit() are thin wrappers around this function."""
  jit_info = _parse_jit_arguments(
        fun, in_shardings=in_shardings, out_shardings=out_shardings,
        static_argnums=static_argnums, static_argnames=static_argnames,
        donate_argnums=donate_argnums, donate_argnames=donate_argnames,
        keep_unused=keep_unused, device=device, backend=backend, inline=inline,
        compiler_options=compiler_options,
        use_resource_env=use_resource_env)
  return _cpp_pjit(fun, jit_info)


class PjitParams(NamedTuple):
  # Only jaxpr constants, we can't keep other arguments alive. These go as
  # first arguments for `params['jaxpr']`.
  consts: list[ArrayLike]  # Corresponding to jaxpr.constvars
  # Everything we need to trace, lower, and compile the jit function; passed
  # to `pjit_call_impl_python`, along with the `args_flat`
  params: dict[str, Any]
  in_avals: tuple[core.AbstractValue, ...]  # Not including the const_args
  in_tree: PyTreeDef  # Not including the const_args
  out_tree: PyTreeDef
  arg_names: tuple[str, ...]  # Not including the const_args


def _trace_for_jit(
    fun: Callable, ji: PjitInfo, ctx_mesh: mesh_lib.Mesh,
    dbg: core.DebugInfo, avals, args, kwargs) -> PjitParams:
  util.test_event("infer_params_cache_miss")
  args_ft, in_tree_nones, in_tree_filtered = ft.flatten_static_argnums_argnames_and_return_various_trees(
      args, kwargs, ji.static_argnums, ji.static_argnames)
  avals_ft = args_ft.update(avals)

  has_kwargs = bool(kwargs)
  if has_kwargs and ji.user_specified_in_shardings:
    raise ValueError(
        "pjit does not support kwargs when in_shardings is specified.")

  if not ctx_mesh.empty and (ji.backend or ji.device):
    raise ValueError(
        "Mesh context manager should not be used with jit when backend or "
        "device is also specified as an argument to jit.")

  if (ji.donate_argnums or ji.donate_argnames) and not config.debug_nans.value:
    donated_invars = donation_vector(ji.donate_argnums, ji.donate_argnames,
                                     in_tree_nones)
  else:
    donated_invars = (False,) * len(avals_ft)

  # If backend or device is set as an arg on jit, then resolve them to
  # in_shardings and out_shardings as if user passed in in_shardings
  # and out_shardings.
  device_or_backend_set = bool(ji.backend or ji.device)
  if device_or_backend_set:
    sharding = _create_sharding_with_device_backend(ji.device, ji.backend)
    leaves, treedef = tree_flatten(sharding)
    in_shardings_leaves = out_shardings_leaves = tuple(leaves)
    in_shardings_treedef = out_shardings_treedef = treedef
  else:
    api_name = 'pjit' if ji.use_resource_env else 'jit'
    in_shardings_leaves = tuple(
        _create_sharding_for_array(ctx_mesh, x, 'in_shardings', api_name)
        for x in ji.in_shardings_leaves)
    out_shardings_leaves = tuple(
        _create_sharding_for_array(ctx_mesh, x, 'out_shardings', api_name)
        for x in ji.out_shardings_leaves)
    in_shardings_treedef = ji.in_shardings_treedef
    out_shardings_treedef = ji.out_shardings_treedef

  assert None not in in_shardings_leaves
  assert None not in out_shardings_leaves

  assert avals_ft is not None

  in_shardings_flat, in_layouts_flat = _process_in_axis_resources(
      in_shardings_treedef, in_shardings_leaves,
      ji.in_layouts_treedef, ji.in_layouts_leaves,
      avals_ft, in_tree_filtered, dbg, device_or_backend_set, has_kwargs)

  elapsed_time_ctx = (
      dispatch.log_elapsed_time(
          "Finished tracing {fun_name} for jit in {elapsed_time:.9f} sec",
          fun_name(fun), event=dispatch.JAXPR_TRACE_EVENT)
      if core.trace_ctx.is_top_level() else contextlib.nullcontext())
  with elapsed_time_ctx:
    if ji.use_resource_env:  # pjit
      with (_internal_use_concrete_mesh(ctx_mesh),
            mesh_lib.use_abstract_mesh(ctx_mesh.abstract_mesh)):
        jaxpr, out_avals = pe.trace_to_jaxpr(fun, avals_ft, dbg)
    else:
      jaxpr, out_avals = pe.trace_to_jaxpr(fun, avals_ft, dbg)

  if config.debug_key_reuse.value:
    # Import here to avoid circular imports
    from jax.experimental.key_reuse._core import check_key_reuse_jaxpr  # pyrefly: ignore[missing-import]
    check_key_reuse_jaxpr(jaxpr)

  result_paths = tuple(f"result{core._clean_keystr_arg_names(path)}"
                       for path in out_avals.paths)
  jaxpr._debug_info = jaxpr.debug_info._replace(result_paths=result_paths)

  # TODO(mattjj,yashkatariya): if we take the 'true' path then we *must* fall
  # off the C++ dispatch fast path for correctness. Ensure that happens.
  if any(isinstance(c, core.Tracer) for c in jaxpr.consts):
    jaxpr, consts = pe.separate_consts(jaxpr)
  else:
    consts = []

  if config.mutable_array_checks.value:
    _check_no_aliased_closed_over_refs(dbg, (*jaxpr.consts, *consts), args_ft.vals)

  out_shardings_flat, out_layouts_flat = _check_and_canonicalize_out_shardings(
      out_shardings_treedef, out_shardings_leaves, ji.out_layouts_treedef,
      ji.out_layouts_leaves, out_avals.tree,
      tuple(out_avals), jaxpr._debug_info, device_or_backend_set)

  assert len(args_ft.vals) == len(in_shardings_flat) == len(in_layouts_flat)

  num_extra_args = len(consts)
  in_shardings_flat = (UNSPECIFIED,) * num_extra_args + in_shardings_flat
  in_layouts_flat = (None,) * num_extra_args + in_layouts_flat
  donated_invars = (False,) * num_extra_args + donated_invars
  assert (len(in_shardings_flat) == len(in_layouts_flat) ==
          len(donated_invars) == len(consts) + len(avals_ft))

  params = dict(
      jaxpr=jaxpr,
      in_shardings=in_shardings_flat,
      out_shardings=out_shardings_flat,
      in_layouts=in_layouts_flat,
      out_layouts=out_layouts_flat,
      donated_invars=donated_invars,
      ctx_mesh=ctx_mesh,
      name=fun_name(fun),
      keep_unused=ji.keep_unused,
      inline=ji.inline,
      compiler_options_kvs=ji.compiler_options_kvs,
  )
  return PjitParams(consts, params, avals_ft.vals, in_tree_filtered,
                    out_avals.tree, dbg.safe_arg_names(len(avals_ft)))


@dataclass(slots=True)
class InferParamsCacheEntry:
  pjit_params: PjitParams | None = None

@weakref_lru_cache
def _infer_params_cached(
    fun: Callable, jit_info: PjitInfo, signature: jax_jit.ArgumentSignature,
    in_avals: tuple[core.AbstractValue, ...], ctx_mesh: mesh_lib.Mesh
    ) -> InferParamsCacheEntry:
  return InferParamsCacheEntry()

def get_ctx_mesh(use_resource_env):
  if use_resource_env:
    return mesh_lib.thread_resources.env.physical_mesh
  else:
    conc_mesh = mesh_lib.get_concrete_mesh()
    if not conc_mesh.empty:
      return conc_mesh
    else:
      abs_mesh = mesh_lib.get_abstract_mesh()
      # TODO(yashkatariya): Make top-level use_abstract_mesh work with Auto mode
      # too. But there are failures in user code so restricting it to Explicit
      # mode for now.
      if not abs_mesh.empty and abs_mesh._any_axis_explicit:
        return abs_mesh
      return conc_mesh

def _infer_params(
    fun: Callable, ji: PjitInfo, args: tuple[Any, ...], kwargs: dict[str, Any]
  ) -> tuple[PjitParams, list[core.Value]]:
  ctx_mesh = get_ctx_mesh(ji.use_resource_env)
  dbg_fn = lambda: debug_info(
      'jit', fun, args, kwargs, static_argnums=ji.static_argnums,
      static_argnames=ji.static_argnames, sourceinfo=ji.fun_sourceinfo,
      signature=ji.fun_signature)
  arg_signature, dynargs = jax_jit.parse_arguments(
      args, tuple(kwargs.values()), tuple(kwargs.keys()), ji.static_argnums,
      ji.static_argnames, tree_util.tracing_registry)
  avals = _infer_input_type(fun, dbg_fn, dynargs)
  entry = _infer_params_cached(fun, ji, arg_signature, avals, ctx_mesh)

  if entry.pjit_params is not None:
    return entry.pjit_params, entry.pjit_params.consts + dynargs

  p = _trace_for_jit(fun, ji, ctx_mesh, dbg_fn(), avals, args, kwargs)
  entry.pjit_params = p
  return p, p.consts + dynargs


def _infer_input_type(fun: Callable, dbg_fn: Callable[[], core.DebugInfo],
                      explicit_args) -> tuple[core.AbstractValue, ...]:
  avals = []
  i = -1
  x = None
  try:
    for i, x in enumerate(explicit_args):
      avals.append(core.shaped_abstractify(x))
  except OverflowError:
    dbg = dbg_fn()
    arg_path = f"argument path is {dbg.arg_names[i] if dbg.arg_names is not None else 'unknown'}"
    raise OverflowError(
      "An overflow was encountered while parsing an argument to a jitted "
      f"computation, whose {arg_path}. Got {type(x)} with value {x}"
    ) from None
  except TypeError as e:
    dbg = dbg_fn()
    arg_description = f"path {dbg.arg_names[i] if dbg.arg_names is not None else 'unknown'}"
    raise TypeError(
      f"Error interpreting argument to {fun} as an abstract array."
      f" The problematic value is of type {type(x)} and was passed to"
      f" the function at {arg_description}.\n"
      "This typically means that a jit-wrapped function was called with a non-array"
      " argument, and this argument was not marked as static using the"
      " static_argnums or static_argnames parameters of jax.jit."
    ) from e
  if config.mutable_array_checks.value:
    check_no_aliased_ref_args(dbg_fn, avals, explicit_args)
  return tuple(avals)


class JitWrapped[**P, R](stages.Wrapped[P, R]):

  def eval_shape(self, *args, **kwargs):
    """See ``jax.eval_shape``."""
    raise NotImplementedError

  def trace(self, *args, **kwargs) -> stages.Traced:
    raise NotImplementedError

  @overload
  def __get__(
      self, instance: None, owner: type | None = None
  ) -> JitWrapped[P, R]: ...

  @overload
  def __get__[**P2](
      self: JitWrapped[Concatenate[Any, P2], R],
      instance: object,
      owner: type | None = None,
  ) -> Callable[P2, R]: ...

  @overload
  def __get__(
      self, instance: object, owner: type | None = None
  ) -> Callable[..., R]: ...

  def __get__(self, instance: object | None, owner: type | None = None):
    raise NotImplementedError


# in_shardings and out_shardings can't be None as the default value
# because `None` means that the input is fully replicated.
@partial(api_boundary, repro_api_name="pjit.pjit")
def pjit[**P, R](
    fun: Callable[P, R],
    in_shardings: Any = UNSPECIFIED,
    out_shardings: Any = UNSPECIFIED,
    static_argnums: int | Sequence[int] | None = None,
    static_argnames: str | Iterable[str] | None = None,
    donate_argnums: int | Sequence[int] | None = None,
    donate_argnames: str | Iterable[str] | None = None,
    keep_unused: bool = False,
    device: xc.Device | None = None,
    backend: str | None = None,
    inline: bool = False,
    compiler_options: dict[str, Any] | None = None,
) -> JitWrapped[P, R]:
  """`jax.experimental.pjit.pjit` has been deprecated. Please use `jax.jit`."""
  return make_jit(
      fun, in_shardings=in_shardings, out_shardings=out_shardings,
      static_argnums=static_argnums, static_argnames=static_argnames,
      donate_argnums=donate_argnums, donate_argnames=donate_argnames,
      keep_unused=keep_unused, device=device, backend=backend, inline=inline,
      compiler_options=compiler_options, use_resource_env=True)


def hashable_pytree(pytree):
  vals, treedef = tree_flatten(pytree)
  vals = tuple(vals)
  return HashableFunction(lambda: tree_unflatten(treedef, vals),
                          closure=(treedef, vals))


def _create_sharding_for_array(mesh, x, name, api_name):
  if x is None:
    if api_name == 'jit' or mesh.empty:
      return UNSPECIFIED
    return sharding_impls.cached_named_sharding(mesh, PartitionSpec())
  if isinstance(x, (UnspecifiedValue, Sharding)):
    return x
  if mesh.empty:
    raise RuntimeError(
        f'{api_name} requires a non-empty mesh in context if you are passing'
        f' `PartitionSpec`s to {name}. You can define a context mesh via'
        ' `jax.set_mesh(mesh)`. Alternatively, provide `Sharding`s to'
        f' {name} and then the mesh context manager is not required.')
  assert isinstance(x, PartitionSpec), x
  return sharding_impls.cached_named_sharding(mesh, x)


def _create_sharding_with_device_backend(device, backend):
  if device is not None:
    assert backend is None
    out = make_single_device_sharding(device)
  elif backend is not None:
    assert device is None
    out = make_single_device_sharding(
        xb.get_backend(backend).local_devices()[0])
  else:
    raise AssertionError('Unreachable!')
  out._device_backend = True
  return out


@util.cache(max_size=4096, trace_context_in_key=False)
def _process_in_axis_resources(in_shardings_treedef, in_shardings_leaves,
                               in_layouts_treedef, in_layouts_leaves,
                               in_avals, in_tree, dbg: core.DebugInfo,
                               device_or_backend_set, kws):
  if not kws:
    in_tree, _ = treedef_children(in_tree)

  orig_in_shardings = tree_unflatten(in_shardings_treedef, in_shardings_leaves)
  # Only do this if original in_shardings are unspecified.
  if isinstance(orig_in_shardings, UnspecifiedValue):
    in_shardings_flat = (orig_in_shardings,) * len(in_avals)
  else:
    in_shardings_flat = flatten_axis_resources(
        "pjit in_shardings", in_tree, orig_in_shardings, tupled_args=True)

  in_layouts = tree_unflatten(in_layouts_treedef, in_layouts_leaves)
  if in_layouts is None:
    in_layouts_flat = (in_layouts,) * len(in_avals)
  else:
    in_layouts_flat = flatten_axis_resources(
        "pjit in_layouts", in_tree, in_layouts, tupled_args=True)

  pjit_check_aval_sharding(in_shardings_flat, in_avals,
                           dbg.safe_arg_names(len(in_avals)),
                           "pjit arguments", allow_uneven_sharding=False)
  check_aval_layout_compatibility(
      in_layouts_flat, in_avals,
      dbg.safe_arg_names(len(in_avals)), "jit arguments")
  return in_shardings_flat, in_layouts_flat

@util.cache(max_size=4096, trace_context_in_key=False)
def _check_and_canonicalize_out_shardings(
    out_shardings_treedef, out_shardings_leaves, out_layouts_treedef,
    out_layouts_leaves, out_tree, out_avals,
    debug_info: core.DebugInfo,
    device_or_backend_set):
  orig_out_shardings = tree_unflatten(out_shardings_treedef, out_shardings_leaves)
  if isinstance(orig_out_shardings, (UnspecifiedValue, Sharding)):
    out_shardings_flat = (orig_out_shardings,) * len(out_avals)
  else:
    out_shardings_flat = flatten_axis_resources(
        "pjit out_shardings", out_tree, orig_out_shardings,
        tupled_args=False)

  out_layouts = tree_unflatten(out_layouts_treedef, out_layouts_leaves)
  if out_layouts is None:
    out_layouts_flat = (out_layouts,) * len(out_avals)
  else:
    out_layouts_flat = flatten_axis_resources(
        "pjit out_layouts", out_tree, out_layouts, tupled_args=False)

  pjit_check_aval_sharding(
      out_shardings_flat, out_avals,
      debug_info.safe_result_paths(len(out_avals)),
      "pjit outputs", allow_uneven_sharding=False)
  check_aval_layout_compatibility(
      out_layouts_flat, out_avals,
      debug_info.safe_result_paths(len(out_avals)),
      "jit outputs")
  return out_shardings_flat, out_layouts_flat

@dataclass(frozen=True, slots=True)
class IgnoreKey:
  val: Any
  def __hash__(self):
    return hash(self.__class__)
  def __eq__(self, other):
    return isinstance(other, IgnoreKey)  # ignore self.val!


def pjit_check_aval_sharding(
    shardings, flat_avals, names: Sequence[str],
    what_aval: str, allow_uneven_sharding: bool):
  for aval, s, name in zip(flat_avals, shardings, names):
    if isinstance(s, UnspecifiedValue):
      continue
    name_str = f' with pytree key path {name}' if name else ''
    if aval.is_high and not isinstance(aval, core.ShapedArray):
      raise NotImplementedError(
          f'One of {what_aval}{name_str} has non-array (hijax) type {aval} '
          f'with a specified sharding {s}, which is not supported; only '
          'unspecified shardings are allowed for non-array types. If this '
          'would be useful to you, please open an issue at '
          'https://github.com/jax-ml/jax/issues.')
    if (what_aval == 'pjit outputs' and
        isinstance(aval, core.ShapedArray) and isinstance(s, NamedSharding) and
        aval.sharding.spec.unreduced != s.spec.unreduced):
      raise ValueError(
          'Changing `unreduced` via `jax.jit(..., out_shardings=...)` is not'
          f' supported (got output aval sharding {aval.sharding.spec} and'
          f' out_sharding {s.spec}). Use `jax.reshard` inside `jax.jit`'
          ' instead.')
    shape = aval.shape
    try:
      s.check_compatible_aval(shape)
    except ValueError as e:
      raise ValueError(
          f'One of {what_aval}{name_str} is incompatible with its sharding '
          f'annotation {s}: {e}')

    if not allow_uneven_sharding:
      try:
        s.shard_shape(aval.shape)  # will check for divisibility
      except IndivisibleError as e:
        print(source_info_util.summarize(source_info_util.current()))
        raise IndivisibleError(
            f'One of {what_aval}{name_str} was given the sharding {str(e)}.'
            ' This error occurs at source: '
            f' {source_info_util.summarize(source_info_util.current())}'
        ) from None

def check_aval_layout_compatibility(
    layouts, flat_avals, names: Sequence[str], what_aval: str):
  for aval, l, name in zip(flat_avals, layouts, names):
    if l is None or isinstance(l, AutoLayoutSingleton):
      continue
    name_str = f' with pytree key path {name}' if name else ''
    try:
      l.check_compatible_aval(aval.shape)
    except ValueError as e:
      raise ValueError(
          f'One of {what_aval}{name_str} is incompatible with its layout '
          f'annotation {l}: {e}')


# -------------------- pjit rules --------------------

jit_p = core.Primitive("jit")
jit_p.is_effectful = lambda params: bool(params['jaxpr'].effects)
jit_p.multiple_results = True
jit_p.skip_canonicalization = True

def _is_high(*_, jaxpr, **__) -> bool:
  return jaxpr.is_high
jit_p.is_high = _is_high

def _to_lojax(*hi_args, jaxpr, **params):
  lo_args_lol = [aval.lower_val(x) for aval, x in zip(jaxpr.in_avals, hi_args)]
  lo_args = [x for xs in lo_args_lol for x in xs]

  in_avals = ft.flatten(([[typeof(x) for x in xs] for xs in lo_args_lol], {}))
  lo_jaxpr, out_avals = pe.lower_jaxpr(jaxpr, in_avals)
  params = _lojax_expand_params(in_avals, out_avals, **params)

  all_outs = jit_p.bind(*lo_args, jaxpr=lo_jaxpr, **params)
  lo_outs = out_avals.update(all_outs)
  return [a.raise_val2(y) for a, y in zip(jaxpr.out_avals, lo_outs.unpack())]
jit_p.to_lojax = _to_lojax


def _lojax_expand_params(
    in_avals_, out_avals, donated_invars, in_shardings, in_layouts,
    out_shardings, out_layouts, **params):
  in_avals, () = in_avals_.unpack()
  in_lol = in_avals.unpack()
  out_lol = out_avals.unpack()

  def _lower_sharding(s):
    if isinstance(s, NamedSharding) and s.spec.unreduced:
      u_axes = core.order_wrt_mesh(s.mesh, s.spec.unreduced)
      lo_spec = s.spec.update(
          partitions=(*u_axes, *s.spec.partitions),
          unreduced=frozenset(), unreduced_kind=None)
      return s.update(spec=lo_spec)
    return s

  def _lower_layout(lay, lo_aval):
    if (isinstance(lay, Layout) and isinstance(lo_aval, core.ShapedArray) and
        (k := lo_aval.ndim - len(lay.major_to_minor))):
      return lay.update(
          major_to_minor=(*range(k), *(m + k for m in lay.major_to_minor)))
    return lay

  def expand(lol, stuff, lower_s=False, lower_l=False):
    return tuple(_lower_sharding(x) if lower_s else
                 _lower_layout(x, a) if lower_l else x
                 for l, x in zip(lol, stuff) for a in l)
  donated_invars = expand(in_lol , donated_invars)
  in_shardings   = expand(in_lol , in_shardings  , lower_s=True)
  in_layouts     = expand(in_lol , in_layouts    , lower_l=True)
  out_shardings  = expand(out_lol, out_shardings , lower_s=True)
  out_layouts    = expand(out_lol, out_layouts   , lower_l=True)

  new_params = dict(params, donated_invars=donated_invars,
                    in_shardings=in_shardings, in_layouts=in_layouts,
                    out_shardings=out_shardings, out_layouts=out_layouts)
  return new_params


def _resolve_in_layouts(args, jit_in_layouts, resolved_in_shardings,
                        in_avals) -> Sequence[Layout | AutoLayoutSingleton | None]:
  # If device or backend is set, return the default layout. This is because you
  # can pass arrays on cpu (with untiled layouts) to jit with backend='tpu'
  # which causes error checks to fail. Returning the default layout allows
  # this to exist. It's the same for handling shardings.
  if pxla.check_device_backend_on_shardings(resolved_in_shardings):
    return (None,) * len(jit_in_layouts)

  resolved_in_layouts: list[Layout | AutoLayoutSingleton | None] = []
  for arg, jit_in_l, rs, aval in safe_zip(
      args, jit_in_layouts, resolved_in_shardings, in_avals):
    committed = arg.committed
    # `arg_layout` is only used for checking purposes in the `else` branch
    # below. We cannot replace default layout with None to raise nicer errors.
    # `dispatch_arg_layout` replaces default layouts with `None` to simplify
    # dispatch and lowering logic downstream.
    if arg.format is not None:
      arg_layout = arg.format.layout
      dispatch_arg_layout = (None if pxla.is_default_layout(arg_layout, rs, aval)
                             else arg_layout)
    else:
      arg_layout, dispatch_arg_layout = None, None
    if jit_in_l is None:
      if committed:
        if isinstance(rs, UnspecifiedValue):
          resolved_in_layouts.append(None)
        else:
          resolved_in_layouts.append(dispatch_arg_layout)
      else:
        resolved_in_layouts.append(None)
    else:
      # arg_layout can be None because some backends don't implement the
      # required layout methods. Hence `arr.format` can return
      # `Format(None, sharding)`
      if (committed
          and not isinstance(rs, UnspecifiedValue)
          and arg_layout is not None
          and not pxla.is_user_xla_layout_equal(jit_in_l, arg_layout)):
        extra_msg = ''
        if isinstance(jit_in_l, AutoLayoutSingleton):
          extra_msg = (
              ' The layout given to `jax.jit` is `Layout.AUTO` but'
              ' the corresponding argument passed is a `jax.Array` with a'
              ' concrete layout. Consider passing a `jax.ShapeDtypeStruct`'
              ' instead of `jax.Array` as an argument to the jitted function '
              ' when using `Layout.AUTO`.'
          )
        raise ValueError('Layout passed to jit does not match the layout '
                          'on the respective arg. '
                          f'Got jit layout: {jit_in_l},\n'
                          f'arg layout: {arg_layout} for arg type: {arg.aval}.'
                          f'{extra_msg}')
      jit_in_l = (None if isinstance(jit_in_l, Layout) and
                  pxla.is_default_layout(jit_in_l, rs, aval) else jit_in_l)
      resolved_in_layouts.append(jit_in_l)
  return tuple(resolved_in_layouts)

def _resolve_out_layouts(out_layouts, out_shardings, out_avals):
  new_out_layouts = []
  for out_l, out_s, out_aval in safe_zip(out_layouts, out_shardings, out_avals):
    if out_l is None:
      new_out_layouts.append(None)
    elif (isinstance(out_l, Layout) and
          pxla.is_default_layout(out_l, out_s, out_aval)):
      new_out_layouts.append(None)
    else:
      new_out_layouts.append(out_l)
  return tuple(new_out_layouts)

def finalize_arg_sharding(arg_s, committed):
  if isinstance(arg_s, UnspecifiedValue):
    return arg_s
  else:
    if committed:
      return arg_s
    else:
      assert isinstance(arg_s, Sharding)
      if arg_s.num_devices == 1:
        return UNSPECIFIED
      raise NotImplementedError('Having uncommitted Array sharded on '
                                'multiple devices is not supported.')

def _resolve_in_shardings(args, pjit_in_shardings: Sequence[PjitSharding]
                          ) -> Sequence[PjitSharding]:
  # If True, means that device or backend is set by the user on pjit and it
  # has the same semantics as device_put i.e. doesn't matter which device the
  # arg is on, reshard it to the device mentioned. So don't do any of the
  # checks and just return the pjit_in_shardings directly. `shard_args` will
  # handle the resharding.
  if pxla.check_device_backend_on_shardings(pjit_in_shardings):
    return pjit_in_shardings

  resolved_in_shardings: list[PjitSharding] = []
  for i, (arg, pjit_in_s) in enumerate(zip(args, pjit_in_shardings)):
    # arg sharding can be None in case of ShapeDtypeStruct. jax.Array does
    # not allow None as the sharding.
    arg_s, committed = ((arg.sharding, arg.committed) if arg.sharding is not None
                        else (UNSPECIFIED, False))
    if isinstance(arg_s, NamedSharding) and arg_s.mesh.empty:
      arg_s, committed = UNSPECIFIED, False
    if isinstance(pjit_in_s, UnspecifiedValue):
      resolved_in_shardings.append(finalize_arg_sharding(arg_s, committed))
    else:
      if (arg.is_np_array and not pjit_in_s.is_fully_replicated and
          xb.process_count() > 1):
        raise ValueError(
            'Passing non-trivial shardings for numpy '
            'inputs is not allowed. To fix this error, either specify a '
            'replicated sharding explicitly or use '
            '`jax.make_array_from_process_local_data(...)` '
            'to convert your host local numpy inputs to a jax.Array which you '
            'can pass to jit. '
            'If the numpy input is the same on each process, then you can use '
            '`jax.make_array_from_callback(...) to create a `jax.Array` which '
            f'you can pass to jit. Got arg type: {arg.aval}')
      if not isinstance(arg_s, UnspecifiedValue) and arg_s._is_concrete:
        # jax.jit does not allow resharding across different memory kinds even
        # if the argument is uncommitted. Use jax.device_put for those cases,
        # either outside or inside jax.jit.
        if pjit_in_s.memory_kind != arg_s.memory_kind:
          raise ValueError(
              'Memory kinds passed to jax.jit does not match memory kind on the'
              f' respective arg. Got jit memory kind: {pjit_in_s.memory_kind}, '
              f'arg memory kind: {arg_s.memory_kind} for arg type: {arg.aval}')
        if (committed and
            not op_shardings.are_hlo_shardings_equal(
                pjit_in_s._to_xla_hlo_sharding(arg.ndim),
                arg_s._to_xla_hlo_sharding(arg.ndim))):
          raise ValueError('Sharding passed to jit does not match the sharding '
                           'on the respective arg. '
                           f'Got jit sharding: {pjit_in_s},\n'
                           f'arg sharding: {arg_s} for arg type: {arg.aval}')
      resolved_in_shardings.append(pjit_in_s)

  return tuple(resolved_in_shardings)


def _finalize_lojax(
    args, jaxpr: core.Jaxpr, in_shardings, out_shardings, in_layouts,
    out_layouts, donated_invars, keep_unused) -> stages.FinalizedLoJax:
  in_shardings = _resolve_in_shardings(args, in_shardings)
  in_layouts = _resolve_in_layouts(args, in_layouts, in_shardings,
                                   jaxpr.in_avals)
  out_layouts = _resolve_out_layouts(out_layouts, out_shardings, jaxpr.out_avals)

  all_args_info = pxla.AllArgsInfo(tuple(jaxpr.in_avals), jaxpr._debug_info)

  jaxpr, donated_invars, kept_var_idx = pxla._dce_jaxpr(
      jaxpr, keep_unused, tuple(donated_invars))
  in_shardings = tuple(s for i, s in enumerate(in_shardings) if i in kept_var_idx)
  in_layouts = tuple(l for i, l in enumerate(in_layouts) if i in kept_var_idx)

  (jaxpr, inout_aliases, mut, in_shardings, in_layouts,
   donated_invars, out_shardings, out_layouts) = pxla._discharge_refs_jaxpr(
       jaxpr, in_shardings, in_layouts, donated_invars, out_shardings,
       out_layouts)
  return stages.FinalizedLoJax(
      jaxpr, in_shardings, out_shardings, in_layouts, out_layouts,
      donated_invars, kept_var_idx, inout_aliases, mut, all_args_info)


def _resolve_and_lower(
    args, jaxpr: core.Jaxpr, in_shardings, out_shardings, in_layouts,
    out_layouts, donated_invars, ctx_mesh, name, keep_unused, inline,
    lowering_platforms, lowering_parameters, pgle_profiler,
    compiler_options_kvs) -> pxla.MeshComputation:
  fin = _finalize_lojax(
      args, jaxpr, in_shardings, out_shardings, in_layouts, out_layouts,
      donated_invars, keep_unused)
  return _pjit_lower(
      fin.jaxpr, fin.in_shardings, fin.out_shardings, fin.in_layouts,
      fin.out_layouts, fin.donated_invars, ctx_mesh, name, inline,
      compiler_options_kvs, all_args_info=fin._all_args_info,
      kept_var_idx=fin.kept_var_idx, inout_aliases=fin.inout_aliases,
      mut=fin.mut, lowering_platforms=lowering_platforms,
      lowering_parameters=lowering_parameters,
      pgle_profiler=pgle_profiler)

_pgle_profiler_dict = weakref.WeakKeyDictionary()


@dataclass(frozen=True, slots=True)
class MetaTy:
  aval: Any
  sharding: Any
  format: Any
  committed: bool
  is_np_array: bool

  replace = replace

  @property
  def shape(self):
    return self.aval.shape

  @property
  def ndim(self):
    return self.aval.ndim

@util.cache(max_size=4096, trace_context_in_key=False)
def create_meta_ty(aval, arg_sharding, arg_format, arg_committed, is_np_array):
  return MetaTy(aval, arg_sharding, arg_format, arg_committed, is_np_array)

def convert_to_metaty(arg):
  # TODO(yashkatariya): Remove this Tracer special case after
  # getattr(Tracer, 'sharding') is fast.
  if isinstance(arg, core.Tracer):
    return create_meta_ty(arg.aval, None, None, True, False)
  aval = core.shaped_abstractify(arg)
  arg_sharding = getattr(arg, 'sharding', None)
  arg_format = getattr(arg, 'format', None)
  arg_committed = getattr(arg, '_committed', True)
  is_np_array = isinstance(arg, np.ndarray)
  return create_meta_ty(aval, arg_sharding, arg_format, arg_committed,
                        is_np_array)


def _pjit_call_impl_python(
    *args,
    jaxpr: core.Jaxpr,
    in_shardings, out_shardings, in_layouts, out_layouts,
    donated_invars, ctx_mesh, name, keep_unused, inline,
    compiler_options_kvs):
  util.test_event("jit_cpp_cache_miss")
  pgle_compile_options, pgle_profiler = {}, None
  if config.enable_pgle.value and config.pgle_profiling_runs.value > 0:
    compilation_target_key = jaxpr
    pgle_profiler = _pgle_profiler_dict.get(compilation_target_key)
    if pgle_profiler is None:
      pgle_profiler = profiler.PGLEProfiler(
          config.pgle_profiling_runs.value,
          config.pgle_aggregation_percentile.value)
      _pgle_profiler_dict[compilation_target_key] = pgle_profiler

    # The method below will return FDO profile when module was profiled
    # config.jax_pgle_profiling_runs amount of times, otherwise the result will
    # be None.
    fdo_profile = pgle_profiler.consume_fdo_profile()
    if fdo_profile is not None:
      pgle_compile_options['fdo_profile'] = fdo_profile

  compiler_options_kvs = compiler_options_kvs + tuple(pgle_compile_options.items())
  # Passing mutable PGLE profile here since it should be extracted by JAXPR to
  # initialize the fdo_profile compile option.
  arg_types = map(convert_to_metaty, args)
  computation = _resolve_and_lower(
      arg_types, jaxpr=jaxpr, in_shardings=in_shardings,
      out_shardings=out_shardings, in_layouts=in_layouts,
      out_layouts=out_layouts, donated_invars=donated_invars,
      ctx_mesh=ctx_mesh, name=name, keep_unused=keep_unused,
      inline=inline, lowering_platforms=None,
      lowering_parameters=mlir.LoweringParameters(),
      pgle_profiler=pgle_profiler,
      compiler_options_kvs=compiler_options_kvs,
  )
  compiled = computation.compile()
  sharded_const_args = compiled.shard_const_args(computation.const_args)

  if config.distributed_debug.value:
    # Defensively only perform fingerprint logic if debug logging is enabled
    fingerprint = None
    if hasattr(compiled.runtime_executable(), "fingerprint"):
      fingerprint = compiled.runtime_executable().fingerprint
    if fingerprint is not None:
      fingerprint = fingerprint.hex()
    distributed_debug_log(
        ("Running pjit'd function", name), ("in_shardings", in_shardings),
        ("out_shardings", out_shardings), ("in_layouts", in_layouts),
        ("out_layouts", out_layouts), ("abstract args", map(core.typeof, args)),
        ("fingerprint", fingerprint))
  return (compiled.unsafe_call(*sharded_const_args, *args),
          compiled, pgle_profiler, sharded_const_args)

@weakref_lru_cache
def _get_jaxpr_as_fun(jaxpr, in_shardings, out_shardings, in_layouts,
                      out_layouts, donated_invars, ctx_mesh, name,
                      keep_unused, inline, compiler_options_kvs):
  # The input jaxpr to `_get_jaxpr_as_fun` is under a weakref_lru_cache so
  # returning `core.jaxpr_as_fun(jaxpr)` directly creates a strong reference to
  # the jaxpr defeating the purpose of weakref_lru_cache. So return a function
  # that closes over a weakrefed jaxpr and gets called inside that function.
  # This way there won't be a strong reference to the jaxpr from the output
  # function.
  jaxpr = weakref.ref(jaxpr)
  return lambda *args: core.jaxpr_as_fun(jaxpr())(*args)


def _pjit_call_impl(*args, jaxpr: core.Jaxpr,
                    in_shardings, out_shardings, in_layouts, out_layouts,
                    donated_invars, ctx_mesh, name, keep_unused, inline,
                    compiler_options_kvs):
  def call_impl_cache_miss(*args_, **kwargs_):
    # args_ do not include the const args
    # See https://docs.jax.dev/en/latest/internals/constants.html.
    out_flat, compiled, pgle_profiler, const_args = _pjit_call_impl_python(
        *args, jaxpr=jaxpr, in_shardings=in_shardings,
        out_shardings=out_shardings, in_layouts=in_layouts,
        out_layouts=out_layouts, donated_invars=donated_invars,
        ctx_mesh=ctx_mesh, name=name, keep_unused=keep_unused,
        inline=inline, compiler_options_kvs=compiler_options_kvs)
    fastpath_data = _get_fastpath_data(
        compiled, tree_structure(out_flat), args, out_flat,
        jaxpr.effects, pgle_profiler, const_args)
    return out_flat, fastpath_data, _need_to_rebuild_with_fdo(pgle_profiler)

  f = _get_jaxpr_as_fun(
      jaxpr, in_shardings, out_shardings, in_layouts, out_layouts,
      donated_invars, ctx_mesh, name, keep_unused, inline,
      compiler_options_kvs)
  donated_argnums = tuple(i for i, d in enumerate(donated_invars) if d)
  cache_key = pxla.JitGlobalCppCacheKeys(
      donate_argnums=donated_argnums, donate_argnames=None,
      device=None, backend=None,
      in_shardings_treedef=None, in_shardings_leaves=in_shardings,
      out_shardings_treedef=None, out_shardings_leaves=out_shardings,
      in_layouts_treedef=None, in_layouts_leaves=in_layouts,
      out_layouts_treedef=None, out_layouts_leaves=out_layouts,
      keep_unused=keep_unused)
  try:
    return _jax.pjit(
        name, f, call_impl_cache_miss, [], [], cache_key,
        tree_util.dispatch_registry, pxla.cc_shard_arg,
        _get_cpp_global_cache(cache_key.contains_explicit_attributes))(*args)
  except api_util.InternalFloatingPointError as e:
    api_util.maybe_recursive_nan_check(
        e, partial(core.eval_jaxpr, jaxpr, jaxpr.consts), args, {})

jit_p.def_impl(_pjit_call_impl)

# This cache is important for python dispatch performance.
@weakref_lru_cache
def _pjit_lower(
    jaxpr: core.Jaxpr,
    in_shardings,
    out_shardings,
    in_layouts: pxla.MaybeLayout,
    out_layouts: pxla.MaybeLayout,
    donated_invars,
    ctx_mesh,
    name: str,
    inline: bool,
    compiler_options_kvs: tuple[tuple[str, Any], ...],
    *,
    all_args_info: pxla.AllArgsInfo,
    kept_var_idx: frozenset[int],
    inout_aliases: tuple[int | None, ...] | None,
    mut: pxla.MutationData | None,
    lowering_platforms: tuple[str, ...] | None,
    lowering_parameters: mlir.LoweringParameters,
    pgle_profiler: profiler.PGLEProfiler | None) -> pxla.MeshComputation:
  return pxla.lower_sharding_computation(
      jaxpr, 'jit', name, in_shardings, out_shardings,
      in_layouts, out_layouts, tuple(donated_invars),
      all_args_info=all_args_info, kept_var_idx=kept_var_idx,
      inout_aliases=inout_aliases, mut=mut,
      context_mesh=ctx_mesh,
      compiler_options_kvs=compiler_options_kvs,
      lowering_platforms=lowering_platforms,
      lowering_parameters=lowering_parameters,
      pgle_profiler=pgle_profiler)


def pjit_staging_rule(trace, source_info, *args, **params):
  # If we're inlining, no need to compute forwarding information; the inlined
  # computation will in effect forward things. Don't inline jits with
  # compiler_options, so top-level transformations (e.g. linearize) keep them.
  if (params["inline"] is api.Inline.JAX_EARLY and
      not params["compiler_options_kvs"] and
      all(isinstance(i, UnspecifiedValue) for i in params["in_shardings"]) and
      all(isinstance(o, UnspecifiedValue) for o in params["out_shardings"]) and
      all(i is None for i in params["in_layouts"]) and
      all(o is None for o in params["out_layouts"])):
    jaxpr = params["jaxpr"]
    out = pe.inline_jaxpr_into_trace(
        trace, source_info, jaxpr, jaxpr.consts, *args)
    return [trace.to_jaxpr_tracer(x, source_info) for x in out]

  jaxpr = params['jaxpr']
  if any(isinstance(c, core.Ref) for c in jaxpr.consts):
    jaxpr, consts = pxla._move_mutable_consts(jaxpr)
    consts = [trace.new_const(c, source_info) for c in consts]
    in_shardings = (*params['in_shardings'],) + (UNSPECIFIED,) * len(consts)
    in_layouts = (*params['in_layouts'],) + (None,) * len(consts)
    donated_invars = (*params['donated_invars'],) + (False,) * len(consts)
    new_params = dict(params, jaxpr=jaxpr, in_shardings=in_shardings,
                      in_layouts=in_layouts, donated_invars=donated_invars)
    out_tracers = trace.default_process_primitive(
        jit_p, (*args, *consts), new_params, source_info=source_info)
  else:
    out_tracers = trace.default_process_primitive(
        jit_p, args, params, source_info=source_info)
  return out_tracers
pe.custom_staging_rules[jit_p] = pjit_staging_rule


def pjit_forwarding_rule(eqn):
  return [None] * len(eqn.outvars), eqn
# TODO(mattjj): Remove pjit_forwarding_rule and also in staging rule.
pe.forwarding_rules[jit_p] = pjit_forwarding_rule


def _pjit_typecheck(ctx_factory, *in_atoms, jaxpr, **params):
  return core._check_call(ctx_factory, jit_p, in_atoms,
                          dict(params, call_jaxpr=jaxpr))
core.custom_typechecks[jit_p] = _pjit_typecheck


def _pjit_abstract_eval(*args, jaxpr, out_shardings, **_):
  return jaxpr.out_avals, core.positional_effects(jaxpr)
jit_p.def_effectful_abstract_eval(_pjit_abstract_eval)


@dataclass(frozen=True, slots=True)
class PjitLoweringResult:
  func: func_dialect.FuncOp
  flat_output_types: list[ir.Type]
  output_treedef: PyTreeDef
  const_args_and_avals: Sequence[tuple[ArrayLike, core.AbstractValue]]
  effects: Sequence[core.Effect]
  symbol_ref: ir.FlatSymbolRefAttr
  wrapped_name: str


def _pjit_lower_jaxpr_to_fun(
    ctx: mlir.LoweringRuleContext, name: str, jaxpr: core.Jaxpr,
    in_shardings, out_shardings,
    in_layouts, out_layouts, *, detached: bool = False) -> PjitLoweringResult:
  effects = tuple(effects_lib.ordered_effects.filter_in(jaxpr.effects))
  const_args_and_avals = core.jaxpr_const_args(jaxpr)
  const_args, const_arg_avals = util.unzip2(const_args_and_avals)
  in_avals = (*const_arg_avals, *jaxpr.in_avals)
  device_or_backend_set = (
      pxla.check_device_backend_on_shardings(in_shardings) or
      pxla.check_device_backend_on_shardings(out_shardings))
  ca_shardings = const_args_shardings(
      const_args,
      device_or_backend_set=device_or_backend_set)
  in_shardings_expanded = ca_shardings + in_shardings
  ca_layouts = const_args_layouts(const_args, const_arg_avals, ca_shardings)
  in_layouts_expanded = ca_layouts + in_layouts

  assert len(in_avals) == len(const_args) + len(jaxpr.in_avals)
  assert len(in_avals) == len(in_shardings_expanded)
  assert len(in_avals) == len(in_layouts_expanded)
  mod_ctx = ctx.module_context
  arg_shardings = [None if isinstance(i, UnspecifiedValue) else i
                   for i in in_shardings_expanded]
  result_shardings = [None if isinstance(o, UnspecifiedValue) else o
                      for o in out_shardings]
  # TODO(b/228598865): non-top-level functions cannot have shardings set
  # directly on the inputs or outputs because they are lost during MLIR->HLO
  # conversion. using_sharding_annotation=False means we add an identity
  # operation instead.
  func = mlir.lower_jaxpr_to_fun(
      mod_ctx, name, jaxpr, effects,
      num_const_args=len(const_args), in_avals=in_avals,
      out_avals=jaxpr.out_avals,
      arg_shardings=arg_shardings, result_shardings=result_shardings,
      use_sharding_annotations=False,
      arg_layouts=in_layouts_expanded, result_layouts=out_layouts,
      detached=detached)
  output_types = [mlir.aval_to_ir_types(mod_ctx, a) for a in ctx.avals_out]
  output_types = [mlir.token_type()] * len(effects) + output_types
  flat_output_types, output_treedef = mlir.ir_tree_registry.flatten(output_types)
  symbol_ref = ir.FlatSymbolRefAttr.get(func.name.value)
  wrapped_name = util.wrap_name('jit', name)
  return PjitLoweringResult(func, flat_output_types, output_treedef, const_args_and_avals, effects, symbol_ref, wrapped_name)


def _pjit_lowering(ctx: mlir.LoweringRuleContext, *args, name: str,
                   jaxpr: core.Jaxpr, in_shardings,
                   out_shardings, in_layouts, out_layouts, donated_invars,
                   ctx_mesh, keep_unused, inline, compiler_options_kvs):
  if compiler_options_kvs:
    log_priority = logging.WARNING if config.log_compiles.value else logging.DEBUG
    if logger.isEnabledFor(log_priority):
      source_info = source_info_util.summarize(
          source_info_util.SourceInfo(ctx.traceback, ctx.name_stack)
      )
      loc = f" ({source_info})" if source_info else ""
      logger.log(
          log_priority,
          "Ignoring compiler_options=%s specified on nested jit '%s'%s; only"
          " top-level jit compiler_options take effect.",
          dict(compiler_options_kvs), name, loc,
      )
  mod_ctx = ctx.module_context
  axis_ctx = ctx.module_context.axis_context
  num_devices = None
  if isinstance(axis_ctx, sharding_impls.ShardingContext):
    num_devices = axis_ctx.num_devices
  elif isinstance(axis_ctx, sharding_impls.SPMDAxisContext):
    num_devices = axis_ctx.mesh.size
  is_jax_late = inline is api.Inline.JAX_LATE
  key = (jit_p, name, jaxpr, num_devices,
         pxla.SemanticallyEqualShardings(in_shardings, jaxpr.in_avals),
         pxla.SemanticallyEqualShardings(out_shardings, jaxpr.out_avals),
         in_layouts, out_layouts, tuple(mod_ctx.platforms), is_jax_late)

  result = mod_ctx.cached_primitive_lowerings.get(key, None)
  if result is None:
    result = _pjit_lower_jaxpr_to_fun(
        ctx, name, jaxpr, in_shardings, out_shardings,
        in_layouts, out_layouts, detached=is_jax_late)
    mod_ctx.cached_primitive_lowerings[key] = result

  effects = result.effects
  hoisted_const_values, _ = mlir.ir_tree_registry.flatten([
      mlir.ir_constants(c, const_lowering=ctx.const_lowering, aval=aval)
      for c, aval in result.const_args_and_avals
  ])
  if effects:
    tokens_in = [ctx.tokens_in.get(eff) for eff in effects]
    args = (*ctx.dim_var_values, *tokens_in, *hoisted_const_values, *args)
  else:
    args = (*ctx.dim_var_values, *hoisted_const_values, *args)
  flat_args, _ = mlir.ir_tree_registry.flatten(args)
  with mlir.source_info_to_location(
      ctx.module_context, None,
      ctx.name_stack.extend(result.wrapped_name), ctx.traceback):
    if is_jax_late:
      results = jax_mlir_ext.inlined_func_call(result.func.operation, flat_args)
    else:
      call = func_dialect.CallOp(
          result.flat_output_types, result.symbol_ref, flat_args)
      if inline in (api.Inline.XLA_EARLY, api.Inline.XLA_LATE):
        dict_attr = {'inlineable': ir.StringAttr.get(inline.value)}
        call.operation.attributes['mhlo.frontend_attributes'] = ir.DictAttr.get(dict_attr)  # type: ignore
      mlir.wrap_compute_type_in_place(ctx, call.operation)
      results = call.results
  tokens, res = split_list(results, [len(effects)])
  res = tokens + [mlir.lower_with_sharding_in_types(ctx, o, a)
                  for o, a in zip(res, ctx.avals_out)]
  out_nodes = result.output_treedef.unflatten(res)
  if effects:
    tokens, out_nodes = split_list(out_nodes, [len(effects)])
    tokens_out = ctx.tokens_in.update_tokens(mlir.TokenSet(dict(zip(effects, tokens))))
    ctx.set_tokens_out(tokens_out)
  return out_nodes
# TODO(phawkins): this is marked uncacheable because it has its own cache and
# because the cache breaks jaxpr metadata like source locations. We should fix
# the metadata problem and consolidate the caches.
mlir.register_lowering(jit_p, _pjit_lowering, cacheable=False)


def _pjit_partition_rule(in_avals, out_avals, *args, jaxpr, **params):
  del in_avals, out_avals
  return jit_p.bind(*args, jaxpr=pxla.partition_jaxpr(jaxpr), **params)
core.decompose_partition_rules[jit_p] = _pjit_partition_rule

def const_args_shardings(
    const_args: Sequence[Array | np.ndarray],
    *,
    device_or_backend_set: bool = False,
) -> Sequence[PjitSharding]:
  if device_or_backend_set:
    return (sharding_impls.UNSPECIFIED,) * len(const_args)
  const_args_types = map(convert_to_metaty, const_args)
  return _resolve_in_shardings(
      const_args_types, (sharding_impls.UNSPECIFIED,) * len(const_args))

def const_args_layouts(
    const_args: Sequence[ArrayLike],
    avals: Sequence[core.AbstractValue],
    shardings: Sequence[PjitSharding]
    ) -> Sequence[Layout | AutoLayoutSingleton | None]:
  const_args_types = map(convert_to_metaty, const_args)
  return _resolve_in_layouts(
      const_args_types, (None,) * len(const_args), shardings, avals)

def _pjit_batcher(axis_data, vals_in,
                  dims_in: tuple[int, ...],
                  jaxpr: core.Jaxpr,
                  in_shardings, out_shardings, in_layouts, out_layouts,
                  donated_invars, ctx_mesh, name, keep_unused, inline,
                  compiler_options_kvs):
  new_jaxpr, axes_out = batching.batch_jaxpr2(jaxpr, axis_data, dims_in)
  in_shardings = tuple(
      _pjit_batcher_for_sharding(i, axis_in, axis_data.spmd_name, ctx_mesh,
                                 aval)
      if axis_in is not None else i
      for axis_in, i, aval in zip(dims_in, in_shardings, new_jaxpr.in_avals))
  out_shardings = tuple(
      _pjit_batcher_for_sharding(o, axis_out, axis_data.spmd_name, ctx_mesh,
                                 aval)
      if axis_out is not None else o
      for axis_out, o, aval in zip(axes_out, out_shardings, new_jaxpr.out_avals))
  # TODO(yashkatariya): Figure out layouts should change under vmap.
  if not (all(l is None for l in in_layouts) and
          all(l is None for l in out_layouts)):
    raise NotImplementedError(
        'Concrete layouts are not supported for vmap(jit).')

  vals_out = jit_p.bind(
    *vals_in,
    jaxpr=new_jaxpr,
    in_shardings=in_shardings,
    out_shardings=out_shardings,
    in_layouts=in_layouts,
    out_layouts=out_layouts,
    donated_invars=donated_invars,
    ctx_mesh=ctx_mesh,
    name=name,
    keep_unused=keep_unused,
    inline=inline,
    compiler_options_kvs=compiler_options_kvs)

  return vals_out, axes_out

batching.fancy_primitive_batchers[jit_p] = _pjit_batcher


def _pjit_batcher_for_sharding(
    s, dim: int, spmd_axis_name: tuple[str, ...] | None,
    mesh, aval: core.AbstractValue):
  if isinstance(s, UnspecifiedValue):
    return s
  if not hasattr(aval, 'ndim'):
    # TODO(mattjj,yashkatariya): implement this?
    raise NotImplementedError(
        f'vmap-of-jit with a specified sharding {s} on a value of non-array '
        f'type {aval} is not supported; only unspecified shardings are '
        'supported for non-array types.')
  ndim = aval.ndim
  hlo_s = s._to_xla_hlo_sharding(ndim)
  if spmd_axis_name is None:
    if sharding_impls.is_hlo_sharding_replicated(hlo_s):
      return s
    if isinstance(s, NamedSharding) and isinstance(s.mesh, AbstractMesh):
      return NamedSharding(
          s.mesh, pxla.batch_spec(s.spec, dim, PartitionSpec.UNCONSTRAINED))
    new_op = hlo_s.to_proto().clone()
    tad = list(new_op.tile_assignment_dimensions)
    tad.insert(dim, 1)
    new_op.tile_assignment_dimensions = tad
    new_gs = GSPMDSharding(s._device_assignment, new_op)
    return pxla._get_out_sharding_from_orig_sharding(
        [new_gs], [None], s, None, None)[0]
  else:
    if isinstance(s, NamedSharding) and isinstance(s.mesh, AbstractMesh):
      return NamedSharding(
          s.mesh, pxla.batch_spec(s.spec, dim, spmd_axis_name))
    if isinstance(s, NamedSharding):
      mesh = s.mesh
    if mesh.empty or mesh.is_scalar:
      raise ValueError(
          'If you are using spmd_axis_name parameter of jax.vmap,'
          ' please make sure to run your jitted function inside the mesh'
          ' context manager. Only `jax.lax.with_sharding_constraint` with'
          ' `jax.sharding.NamedSharding` as an input can be transformed with'
          ' spmd_axis_name batching rules outside of an explicit mesh context'
          f' manager scope {s!r}')
    spec = parse_flatten_op_sharding(hlo_s, mesh)[0]
    return NamedSharding(
        mesh, pxla.batch_spec(spec, dim, spmd_axis_name))


def _pjit_jvp(primals_in, tangents_in,
              jaxpr, in_shardings, out_shardings, in_layouts, out_layouts,
              donated_invars, ctx_mesh, name, keep_unused, inline,
              compiler_options_kvs):
  is_nz_tangents_in = [type(t) is not ad.Zero for t in tangents_in]
  jaxpr_jvp, is_nz_tangents_out = ad.jvp_jaxpr(
      jaxpr, is_nz_tangents_in, instantiate=False)

  def _filter_zeros(is_nz_l, l):
    return (x for nz, x in zip(is_nz_l, l) if nz)
  _filter_zeros_in = partial(_filter_zeros, is_nz_tangents_in)
  _filter_zeros_out = partial(_filter_zeros, is_nz_tangents_out)
  outputs = jit_p.bind(
      *primals_in, *_filter_zeros_in(tangents_in),
      jaxpr=jaxpr_jvp,
      in_shardings=(*in_shardings, *_filter_zeros_in(in_shardings)),
      out_shardings=(*out_shardings, *_filter_zeros_out(out_shardings)),
      in_layouts=(*in_layouts, *_filter_zeros_in(in_layouts)),
      out_layouts=(*out_layouts, *_filter_zeros_out(out_layouts)),
      donated_invars=(*donated_invars, *_filter_zeros_in(donated_invars)),
      ctx_mesh=ctx_mesh,
      name=name,
      keep_unused=keep_unused,
      inline=inline,
      compiler_options_kvs=compiler_options_kvs)

  primals_out, tangents_out = split_list(outputs, [len(jaxpr.outvars)])
  assert len(primals_out) == len(jaxpr.outvars)
  tangents_out_it = iter(tangents_out)
  return primals_out, [next(tangents_out_it) if nz else ad.Zero(aval)
                       for nz, aval in zip(is_nz_tangents_out, jaxpr.out_avals)]
ad.primitive_jvps[jit_p] = _pjit_jvp


def _clear_forwarded_donations(donated, num_consts, in_fwd_res, in_fwd_sres=()):
  if not any(donated):
    return donated
  saved = {i - num_consts for i in in_fwd_res
           if i is not None and i >= num_consts}
  saved.update(i for i in in_fwd_sres if i is not None)
  return tuple(d and i not in saved for i, d in enumerate(donated))


def _pjit_linearize(is_vjp, nzs, *primals_in, jaxpr, in_shardings, out_shardings,
                    in_layouts, out_layouts, donated_invars, ctx_mesh, name,
                    keep_unused, inline, compiler_options_kvs):
  fwd_jaxpr, fwd_out_tree, nzs_out, in_fwd_res, tangent_jaxpr = \
      ad.linearize_jaxpr(jaxpr, nzs, is_vjp=is_vjp)
  primal_out_avals, ures_out_avals, sres_out_avals = fwd_out_tree.unpack()
  num_residuals_out = len(ures_out_avals) + len(sres_out_avals)
  primal_out_shardings = tuple(out_shardings) + (UNSPECIFIED,) * num_residuals_out
  primal_out_layouts = tuple(out_layouts) + (None,) * num_residuals_out

  config.enable_checks.value and core.check_jaxpr(fwd_jaxpr)
  config.enable_checks.value and core.check_jaxpr(tangent_jaxpr)

  def keep_where(l, should_keep):
    return tuple(x for x, keep in zip(l, should_keep) if keep)

  # Input-to-output forwarding. Forwarded ures were already pruned by
  # linearize_jaxpr (hence the assert); sres keep their tree structure either
  # way, so we can forward them here and re-duplicate after the bind below.
  in_fwd = pe._jaxpr_forwarding(fwd_jaxpr)
  in_fwd_primal, in_fwd_ures, in_fwd_sres = \
      split_list(in_fwd, [len(primal_out_avals), len(ures_out_avals)])
  assert all(f is None for f in in_fwd_ures)
  fwd_donated_invars = _clear_forwarded_donations(
      donated_invars, len(jaxpr.consts), in_fwd_res, in_fwd_sres)
  in_fwd = [
      fwd if (fwd is not None and isinstance(os, UnspecifiedValue)
              and ol is None and not fwd_donated_invars[fwd]) else None
      for os, ol, fwd in zip(out_shardings, out_layouts, in_fwd_primal)
  ] + in_fwd_ures + in_fwd_sres
  del in_fwd_primal, in_fwd_ures, in_fwd_sres
  keep = [f is None for f in in_fwd]
  fwd_jaxpr = pe.prune_closed_jaxpr_outputs(fwd_jaxpr, keep)
  primal_out_shardings = keep_where(primal_out_shardings, keep)
  primal_out_layouts = keep_where(primal_out_layouts, keep)
  _, kept_res = split_list(keep, [len(primal_out_avals)])
  num_kept_residuals = sum(kept_res)
  del keep, kept_res, primal_out_avals

  # Output-to-output forwarding. A residual can duplicate a primal output or
  # an earlier residual (e.g. structured residuals can carry the same value in
  # multiple tree positions), so return one copy of each and re-duplicate
  # after the bind below.
  num_primals_out = len(fwd_jaxpr.out_avals) - num_kept_residuals
  fwd_jaxpr, out_fwd = pe.dedup_jaxpr_outputs(fwd_jaxpr, num_primals_out)
  keep = [f is None for f in out_fwd]
  primal_out_shardings = keep_where(primal_out_shardings, keep)
  primal_out_layouts = keep_where(primal_out_layouts, keep)
  del keep

  tangent_avals_out = [a.to_tangent_aval() for a in jaxpr.out_avals]

  def _pad(nzs, primal_stuff, filler):
    return ((filler,) * len(in_fwd_res) + _filter_zeros(nzs, primal_stuff) +
            (filler,) * len(sres_out_avals))

  def tangent_fun(residuals, structured_residuals, *tangents):
    tangents_nz = _filter_zeros(nzs, tangents)
    sres_flat = tree_leaves(structured_residuals)
    prim = ad.vjp_node(jit_p) if is_vjp else jit_p
    nz_tangents_out = prim.bind(
        *residuals, *tangents_nz, *sres_flat, jaxpr=tangent_jaxpr,
        in_shardings=_pad(nzs, in_shardings, UNSPECIFIED),
        in_layouts=_pad(nzs, in_layouts, None),
        donated_invars=_pad(nzs, donated_invars, False),
        out_shardings=_filter_zeros(nzs_out, out_shardings),
        out_layouts=_filter_zeros(nzs_out, out_layouts),
        ctx_mesh=ctx_mesh, name=name, keep_unused=keep_unused, inline=inline,
        compiler_options_kvs=compiler_options_kvs)
    nz_tangents_out_ = iter(nz_tangents_out)
    tangents_out = [next(nz_tangents_out_) if nz else ad.Zero(aval)
                   for (aval, nz) in zip(tangent_avals_out, nzs_out)]
    assert next(nz_tangents_out_, sentinel := object()) is sentinel
    return tangents_out

  def _filter_zeros(is_nz_l, l):
    return tuple(x for nz, x in zip(is_nz_l, l) if nz)

  assert len(in_shardings) == len(fwd_jaxpr.in_avals)
  ans = jit_p.bind(*primals_in, jaxpr=fwd_jaxpr,
                   in_shardings=in_shardings,
                   out_shardings=primal_out_shardings,
                   in_layouts=in_layouts,
                   out_layouts=primal_out_layouts,
                   donated_invars=fwd_donated_invars,
                   ctx_mesh=ctx_mesh,
                   name=name,
                   keep_unused=keep_unused,
                   inline=inline,
                   compiler_options_kvs=compiler_options_kvs)
  ans = subs_list(out_fwd, ans, ans)
  ans = subs_list(in_fwd, primals_in, ans)
  primal_ans, residuals_ans = split_list(ans, [len(ans) - num_residuals_out])
  ures, sres_flat = split_list_checked(residuals_ans, [len(ures_out_avals), len(sres_out_avals)])
  ures = subs_list(in_fwd_res, [*jaxpr.consts, *primals_in], ures)
  sres = sres_out_avals.update(sres_flat).unflatten()
  return primal_ans, nzs_out, ures, sres, tangent_fun
ad.primitive_linearizations[jit_p] = _pjit_linearize


def _pjit_remat(trace, *args, jaxpr, **params):
  jaxpr_fwd, jaxpr_rem, fwds = remat.remat_jaxpr(
      jaxpr, trace.policy, trace.custom_vjp_rules, allow_fwds=True)
  num_res_out = sum(f is None for f in fwds)
  params_fwd, params_rem = _add_res_to_params(num_res_out, len(fwds), **params)
  primals_res_out = jit_p.bind(*args, jaxpr=jaxpr_fwd, **params_fwd)
  primals_out, res = split_list(primals_res_out, [len(jaxpr.outvars)])
  res_ = iter(res)
  res_full = [primals_out[f] if f is not None else next(res_) for f in fwds]
  assert next(res_, None) is None
  rem = lambda res_full, *args: jit_p.bind(*res_full, *args, jaxpr=jaxpr_rem, **params_rem)
  return primals_out, res_full, rem
remat.rules[jit_p] = _pjit_remat

def _add_res_to_params(num_res_out, num_res_in, in_shardings, out_shardings,
                       in_layouts, out_layouts, donated_invars, **params):
  params_fwd = dict(params,
                    in_shardings=in_shardings,
                    out_shardings=out_shardings + (UNSPECIFIED,) * num_res_out,
                    in_layouts=in_layouts,
                    out_layouts=out_layouts + (None,) * num_res_out,
                    donated_invars=donated_invars)
  params_rem = dict(params,
                    in_shardings=(UNSPECIFIED,) * num_res_in + in_shardings,
                    out_shardings=out_shardings,
                    in_layouts=(None,) * num_res_in + in_layouts,
                    out_layouts=out_layouts,
                    donated_invars=(False,) * num_res_in + donated_invars)
  return params_fwd, params_rem


def _pjit_partial_eval(trace: pe.JaxprTrace,
                       *in_tracers,
                       jaxpr: core.Jaxpr, in_shardings, out_shardings,
                       in_layouts, out_layouts, donated_invars, ctx_mesh,
                       name, keep_unused, inline, compiler_options_kvs):
  in_pvals = [t.pval for t in in_tracers]
  known_ins = tuple(pv.is_known() for pv in in_pvals)
  unknown_ins = tuple(not k for k in known_ins)
  known_jaxpr, unknown_jaxpr, unknown_outs, res_out_avals, in_fwd_res = \
      pe.partial_eval_jaxpr_nounits_fwd(jaxpr, unknown_ins, instantiate=False)
  unknown_outs = tuple(unknown_outs)
  known_outs = tuple(not uk for uk in unknown_outs)

  # out_shardings and out_layouts for residual values output by known_jaxpr
  def keep_where(l, should_keep):
    return tuple(x for x, keep in zip(l, should_keep) if keep)

  known_out_shardings = (keep_where(out_shardings, known_outs)
                         + (UNSPECIFIED,) * len(res_out_avals))
  known_out_layouts = (keep_where(out_layouts, known_outs)
                       + (None,) * len(res_out_avals))

  # Input-to-output forwarding: compute which outputs are just forwarded inputs.
  num_out_primals = len(known_jaxpr.out_avals) - len(res_out_avals)
  in_fwd: list[int | None] = pe._jaxpr_forwarding(known_jaxpr)
  in_fwd_primal, in_fwd_res_ = split_list(in_fwd, [num_out_primals])
  assert all(f is None for f in in_fwd_res_)
  known_donated_invars = _clear_forwarded_donations(
      keep_where(donated_invars, known_ins), len(jaxpr.consts), in_fwd_res)
  in_fwd = [
      fwd if (fwd is not None and isinstance(os, UnspecifiedValue)
              and ol is None and not known_donated_invars[fwd]) else None
      for os, ol, fwd in zip(
          keep_where(out_shardings, known_outs),
          keep_where(out_layouts, known_outs), in_fwd_primal)
  ] + in_fwd_res_
  del in_fwd_primal, in_fwd_res_
  # Prune jaxpr outputs and out_shardings by removing the input-forwards.
  keep = [f is None for f in in_fwd]
  known_jaxpr = pe.prune_closed_jaxpr_outputs(known_jaxpr, keep)
  known_out_shardings = keep_where(known_out_shardings, keep)
  known_out_layouts = keep_where(known_out_layouts, keep)
  # Update num_out_primals to reflect pruning.
  kept_primals, kept_res = split_list(keep, [num_out_primals])
  num_out_primals = sum(kept_primals)
  del keep, kept_primals, kept_res

  # Output-to-output forwarding: compute which residuals are just primal outputs
  out_vars, res_vars = split_list(known_jaxpr.outvars, [num_out_primals])
  idx_map = {id(v): i for i, v in enumerate(out_vars)}
  out_fwd = [None] * num_out_primals + [idx_map.get(id(v)) for v in res_vars]
  # Prune jaxpr outputs and out_shardings by removing forwarded residuals.
  keep = [f is None for f in out_fwd]
  known_jaxpr = pe.prune_closed_jaxpr_outputs(known_jaxpr, keep)
  known_out_shardings = keep_where(known_out_shardings, keep)
  known_out_layouts = keep_where(known_out_layouts, keep)
  del keep

  known_params = dict(
      jaxpr=known_jaxpr, in_shardings=keep_where(in_shardings, known_ins),
      out_shardings=known_out_shardings,
      in_layouts=keep_where(in_layouts, known_ins),
      out_layouts=known_out_layouts,
      donated_invars=known_donated_invars,
      ctx_mesh=ctx_mesh,
      name=name, keep_unused=keep_unused, inline=inline,
      compiler_options_kvs=compiler_options_kvs)
  assert len(known_params['out_shardings']) == len(known_params['jaxpr'].out_avals)
  assert len(known_params['out_layouts']) == len(known_params['jaxpr'].out_avals)

  # Bind known things to pjit_p.
  known_inputs = [pv.get_known() for pv in in_pvals if pv.is_known()]
  all_known_outs = jit_p.bind(*known_inputs, **known_params)
  # Add back in the output fwds.
  all_known_outs = subs_list(out_fwd, all_known_outs, all_known_outs)
  # Add back in the input fwds.
  all_known_outs = subs_list(in_fwd, known_inputs, all_known_outs)

  known_out_vals, residual_vals = split_list(
      all_known_outs, [len(all_known_outs) - len(res_out_avals)])
  residual_vals_ = iter(residual_vals)
  residual_vals = [next(residual_vals_) if f is None
                   else [*jaxpr.consts, *known_inputs][f] for f in in_fwd_res]
  assert next(residual_vals_, None) is None
  residual_tracers = map(trace.new_instantiated_const, residual_vals)

  # The convention of partial_eval_jaxpr_nounits is to place residual binders at
  # the front of the jaxpr produced, so we move them to the back since both the
  # jaxpr equation built below and the pjit transpose rule assume a
  # residual-inputs-last convention.
  unknown_jaxpr = pe.move_binders_to_back(
      unknown_jaxpr, [True] * len(residual_vals) + [False] * sum(unknown_ins))

  # Set up staged-out 'unknown' eqn
  unknown_in_shardings = (keep_where(in_shardings, unknown_ins)
                          + (UNSPECIFIED,) * len(residual_tracers))
  unknown_in_layouts = (keep_where(in_layouts, unknown_ins)
                        + (None,) * len(residual_tracers))
  unknown_donated_invars = (keep_where(donated_invars, unknown_ins)
                            + (False,) * len(residual_tracers))
  unknown_params = dict(
      jaxpr=unknown_jaxpr,
      in_shardings=unknown_in_shardings,
      in_layouts=unknown_in_layouts,
      out_shardings=keep_where(out_shardings, unknown_outs),
      out_layouts=keep_where(out_layouts, unknown_outs),
      donated_invars=unknown_donated_invars,
      ctx_mesh=ctx_mesh,
      name=name,
      keep_unused=keep_unused,
      inline=inline,
      compiler_options_kvs=compiler_options_kvs)
  unknown_tracers_in = [t for t in in_tracers if not t.pval.is_known()]
  unknown_out_avals = unknown_jaxpr.out_avals
  unknown_tracers_out = [
      pe.JaxprTracer(trace, pe.PartialVal.unknown(aval), None)
      for aval in unknown_out_avals
  ]
  unknown_tracers_in = [*unknown_tracers_in, *residual_tracers]
  eqn = pe.new_eqn_recipe(trace, unknown_tracers_in,
                          unknown_tracers_out,
                          jit_p,
                          unknown_params,
                          core.positional_effects(unknown_jaxpr),
                          source_info_util.current())
  for t in unknown_tracers_out: t.recipe = eqn
  if effects_lib.partial_eval_kept_effects.filter_in(unknown_jaxpr.effects):
    trace.effect_handles.append(pe.EffectHandle(unknown_tracers_in, eqn))
  return merge_lists(unknown_outs, known_out_vals, unknown_tracers_out)

pe.custom_partial_eval_rules[jit_p] = _pjit_partial_eval


def _pjit_partial_eval_custom_params_updater(
    unks_in: Sequence[bool], inst_in: Sequence[bool],
    kept_outs_known: Sequence[bool], kept_outs_staged: Sequence[bool],
    num_res_out: int, num_res_in: int, params_known: dict, params_staged: dict
  ) -> tuple[dict, dict]:
  # prune inputs to jaxpr_known according to unks_in
  donated_invars_known, _ = pe.partition_list(unks_in, params_known['donated_invars'])
  in_shardings_known, _ = pe.partition_list(unks_in, params_known['in_shardings'])
  _, out_shardings_known = pe.partition_list(kept_outs_known, params_known['out_shardings'])
  in_layouts_known, _ = pe.partition_list(unks_in, params_known['in_layouts'])
  _, out_layouts_known = pe.partition_list(kept_outs_known, params_known['out_layouts'])

  new_params_known = dict(params_known,
                          in_shardings=tuple(in_shardings_known),
                          out_shardings=(*out_shardings_known,
                                         *[UNSPECIFIED] * num_res_out),
                          in_layouts=tuple(in_layouts_known),
                          out_layouts=(*out_layouts_known, *[None] * num_res_out),
                          donated_invars=tuple(donated_invars_known))
  assert len(new_params_known['in_shardings']) == len(params_known['jaxpr'].in_avals)
  assert len(new_params_known['out_shardings']) == len(params_known['jaxpr'].out_avals)
  assert len(new_params_known['in_layouts']) == len(params_known['jaxpr'].in_avals)
  assert len(new_params_known['out_layouts']) == len(params_known['jaxpr'].out_avals)

  # added num_res new inputs to jaxpr_staged, and pruning according to inst_in
  _, donated_invars_staged = pe.partition_list(inst_in, params_staged['donated_invars'])
  donated_invars_staged = [False] * num_res_in + donated_invars_staged
  _, in_shardings_staged = pe.partition_list(inst_in, params_staged['in_shardings'])
  in_shardings_staged = [*[UNSPECIFIED] * num_res_in, *in_shardings_staged]
  _, out_shardings_staged = pe.partition_list(kept_outs_staged, params_staged['out_shardings'])
  _, in_layouts_staged = pe.partition_list(inst_in, params_staged['in_layouts'])
  in_layouts_staged = [*[None] * num_res_in, *in_layouts_staged]
  _, out_layouts_staged = pe.partition_list(kept_outs_staged, params_staged['out_layouts'])

  new_params_staged = dict(params_staged,
                           in_shardings=tuple(in_shardings_staged),
                           out_shardings=tuple(out_shardings_staged),
                           in_layouts=tuple(in_layouts_staged),
                           out_layouts=tuple(out_layouts_staged),
                           donated_invars=tuple(donated_invars_staged))
  assert len(new_params_staged['in_shardings']) == len(params_staged['jaxpr'].in_avals)
  assert len(new_params_staged['out_shardings']) == len(params_staged['jaxpr'].out_avals)
  assert len(new_params_staged['in_layouts']) == len(params_staged['jaxpr'].in_avals)
  assert len(new_params_staged['out_layouts']) == len(params_staged['jaxpr'].out_avals)
  return new_params_known, new_params_staged

pe.partial_eval_jaxpr_custom_rules[jit_p] = \
    partial(pe.closed_call_partial_eval_custom_rule, 'jaxpr',
            _pjit_partial_eval_custom_params_updater)


def _pjit_transpose_fancy(
    cts_in, *args, jaxpr, in_shardings, out_shardings, in_layouts,
    out_layouts, donated_invars, ctx_mesh, name, keep_unused, inline,
    compiler_options_kvs):
  primals_ctrefs, specs = ad.project_accums(args)
  in_flat, in_tree = tree_flatten((primals_ctrefs, cts_in))
  in_avals = [typeof(x) for x in in_flat]
  trans_jaxpr, out_tree = _transpose_jaxpr_fancy(jaxpr, in_tree, (*in_avals,), specs)

  trans_in_shardings = (
      [s for (k, _), s in zip(specs, in_shardings)
       if k is None or k is ad.RefAccum] +
      [s for x, s in zip(cts_in, out_shardings) if not isinstance(x, ad.Zero)])
  trans_in_layouts = (
      [l for (k, _), l in zip(specs, in_layouts)
       if k is None or k is ad.RefAccum] +
      [l for x, l in zip(cts_in, out_layouts) if not isinstance(x, ad.Zero)])
  cts_out_, logs_ = tree_unflatten(out_tree, trans_jaxpr.out_avals)
  num_log_leaves = len(tree_leaves(logs_))
  trans_out_shardings = tuple(s for x, s in zip(cts_out_, in_shardings)
                              if isinstance(x, core.AbstractValue)
                              ) + (UNSPECIFIED,) * num_log_leaves
  trans_out_layouts   = tuple(l for x, l in zip(cts_out_, in_layouts  )
                              if isinstance(x, core.AbstractValue)
                              ) + (None,) * num_log_leaves

  try:
    cts_out = jit_p.bind(
        *in_flat, jaxpr=trans_jaxpr, in_shardings=tuple(trans_in_shardings),
        in_layouts=tuple(trans_in_layouts), out_shardings=trans_out_shardings,
        out_layouts=trans_out_layouts, donated_invars=(False,) * len(in_flat),
        ctx_mesh=ctx_mesh, name=name, keep_unused=keep_unused, inline=inline,
        compiler_options_kvs=compiler_options_kvs)
  except api_util.InternalFloatingPointError as e:
    print("Invalid nan value encountered in the backward pass of a jax.jit "
          "function. Calling the de-optimized backward pass.")
    try:
      ad.backward_pass3(jaxpr, False, jaxpr.consts, args, cts_in)
    except (FloatingPointError, ZeroDivisionError) as e2:
      raise e2 from None  # great
    else:
      # If control reaches this line, we got a NaN on the output of `compiled`
      # but not `backward_pass3` on the same arguments. Let's tell the user.
      api_util._raise_no_nan_in_deoptimized(e)

  # pyrefly: ignore[unbound-name]  # pyrefly#2219
  cts_out, logs = tree_unflatten(out_tree, cts_out)
  for x, ct in zip(args, cts_out):
    if isinstance(x, ad.ValAccum): x.accum(ct)
  return logs

@weakref_lru_cache
def _transpose_jaxpr_fancy(jaxpr, in_tree, in_avals, specs):
  out_tree: PyTreeDef | None = None
  def transposed(*in_flat):
    nonlocal out_tree
    primals_ctrefs, cts_in = tree_unflatten(in_tree, in_flat)
    args = ad.unproject_accums(specs, primals_ctrefs)
    logs = ad.backward_pass3(jaxpr, False, jaxpr.consts, args, cts_in)
    cts_out = [x.freeze() if isinstance(x, ad.ValAccum) else None for x in args]
    outs, out_tree = tree_flatten((cts_out, logs))
    return outs
  dbg = jaxpr.debug_info.with_unknown_names()
  trans_jaxpr, _ = pe.trace_to_jaxpr(
      transposed, ft.flatten_args(*in_avals), dbg)
  assert out_tree is not None
  return trans_jaxpr, out_tree
ad.fancy_transposes[jit_p] = _pjit_transpose_fancy

def _dce_jaxpr_pjit(
    jaxpr: core.Jaxpr, used_outputs: tuple[bool, ...],
    live_inputs: tuple[bool, ...],
) -> tuple[core.Jaxpr, list[bool]]:
  # dce_jaxpr preserves attached consts (constvars are never pruned).
  instantiate = [v.aval is core.abstract_token for v in jaxpr.invars]
  return pe.dce_jaxpr(jaxpr, used_outputs, instantiate=instantiate,
                      live_inputs=live_inputs)


def dce_jaxpr_pjit_rule(used_outputs: list[bool], live_ins: list[bool],
                        eqn: core.JaxprEqn
                        ) -> tuple[list[bool], core.JaxprEqn | None]:
  if not any(used_outputs) and not pe.has_effects(eqn, live_ins):
    return [False] * len(eqn.invars), None

  dced_jaxpr, used_inputs = _dce_jaxpr_pjit(
      eqn.params['jaxpr'], tuple(used_outputs), tuple(live_ins))
  if not any(used_inputs) and not any(used_outputs) and not dced_jaxpr.effects:
    return used_inputs, None
  if (dced_jaxpr is eqn.params['jaxpr'] and
      all(used_inputs) and all(used_outputs)):
    return used_inputs, eqn

  def keep_where(xs, keeps):
    return tuple(x for x, keep in zip(xs, keeps) if keep)

  eqn_params = eqn.params
  new_params = dict(
      eqn_params,
      jaxpr=dced_jaxpr,
      in_shardings=keep_where(eqn_params["in_shardings"], used_inputs),
      out_shardings=keep_where(eqn_params["out_shardings"], used_outputs),
      in_layouts=keep_where(eqn_params["in_layouts"], used_inputs),
      out_layouts=keep_where(eqn_params["out_layouts"], used_outputs),
      donated_invars=keep_where(eqn_params["donated_invars"], used_inputs),
  )
  new_invars = [v for v, used in zip(eqn.invars, used_inputs) if used]
  new_effs = core.eqn_effects(dced_jaxpr, new_invars)
  new_eqn = core.new_jaxpr_eqn(
      new_invars,
      [v for v, used in zip(eqn.outvars, used_outputs) if used],
      eqn.primitive, new_params, new_effs, eqn.source_info, eqn.ctx)
  return used_inputs, new_eqn

pe.dce_rules[jit_p] = dce_jaxpr_pjit_rule


def _pjit_pp_rule(eqn: core.JaxprEqn,
                  context: core.JaxprPpContext,
                  settings: core.JaxprPpSettings) -> core.pp.Doc:
  params = dict(eqn.params)
  del params['inline']
  if not any(params['donated_invars']):
    del params['donated_invars']
  if all(isinstance(s, UnspecifiedValue) for s in params['in_shardings']):
    del params['in_shardings']
  if all(isinstance(s, UnspecifiedValue) for s in params['out_shardings']):
    del params['out_shardings']
  if all(l is None for l in params['in_layouts']):
    del params['in_layouts']
  if all(l is None for l in params['out_layouts']):
    del params['out_layouts']
  if not params['keep_unused']:
    del params['keep_unused']
  if params['ctx_mesh'].empty:
    del params['ctx_mesh']
  if not params['compiler_options_kvs']:
    del params['compiler_options_kvs']

  if params['jaxpr'] not in context.shared_jaxprs:
    context.suggest_same_var_names(params['jaxpr'].invars, eqn.invars)
    context.suggest_same_var_names(params['jaxpr'].outvars, eqn.outvars)

  # Move name= to the front to make the resulting equation easier to scan.
  del params["name"]
  return core._pp_eqn(eqn, context, settings, params=["name"] + sorted(params))

core.pp_eqn_rules[jit_p] = _pjit_pp_rule


# -------------------- with_sharding_constraint --------------------

def check_shardings_are_auto(s: Sharding) -> None:
  if not isinstance(s, NamedSharding):
    return
  mesh = s.mesh.abstract_mesh
  if not all(mesh._name_to_type[i] == mesh_lib.AxisType.Auto
              for axes in s.spec
              if axes is not PartitionSpec.UNCONSTRAINED and axes is not None
              for i in (axes if isinstance(axes, tuple) else (axes,))):
    raise ValueError(
        'The spec of NamedSharding passed to with_sharding_constraint can'
        f' only refer to Auto axes of the mesh. Got spec={s.spec} and'
        f' mesh={mesh}. You probably meant to use `reshard` API?')

def assert_shardings_equal(x_aval, user_sharding: NamedSharding):
  x_spec = x_aval.sharding.spec
  user_spec = user_sharding.spec._normalized_spec_for_aval(x_aval.ndim)
  if config.remove_size_one_mesh_axis_from_type.value:
    user_spec = remove_size_one_mesh_axis_from_spec(user_spec, user_sharding.mesh)
  for x, s in zip(x_spec, user_spec):
    if s is PartitionSpec.UNCONSTRAINED:
      continue
    else:
      if x != s:
        raise AssertionError(
            '`with_sharding_constraint` acts as an assert when all axes of'
            f' mesh are of type `Explicit`. The array sharding: {x_spec} did'
            f' not match the sharding provided: {user_spec}. Please use'
            ' `jax.sharding.reshard` to shard your input to the sharding you'
            ' want.')


def with_sharding_constraint(x, shardings):
  """Mechanism to constrain the sharding of an Array inside a jitted computation

  This is a strict constraint for the GSPMD partitioner and not a hint. For examples
  of how to use this function, see `Distributed arrays and automatic parallelization`_.

  Inside of a jitted computation, with_sharding_constraint makes it possible to
  constrain intermediate values to an uneven sharding. However, if such an
  unevenly sharded value is output by the jitted computation, it will come out
  as fully replicated, no matter the sharding annotation given.

  Args:
    x: PyTree of jax.Arrays which will have their shardings constrained
    shardings: PyTree of sharding specifications. Valid values are the same as for
      the ``in_shardings`` argument of :func:`jax.experimental.pjit`.
  Returns:
    x_with_shardings: PyTree of jax.Arrays with specified sharding constraints.

  .. _Distributed arrays and automatic parallelization: https://docs.jax.dev/en/latest/201/sharding.html
  """
  x_flat, tree = tree_flatten(x)
  x_avals_flat = [core.shaped_abstractify(x) for x in x_flat]
  layouts, shardings = _split_layout_and_sharding(shardings)

  user_shardings = prepare_axis_resources(
      shardings, "shardings", allow_unconstrained_dims=True)
  del shardings

  user_shardings_flat = tuple(
      flatten_axes("with_sharding_constraint shardings", tree, user_shardings))
  del user_shardings

  user_layouts_flat = tuple(
      flatten_axes("with_sharding_constraint layouts", tree, layouts))
  del layouts

  if not mesh_lib.get_concrete_mesh().empty:
    context_mesh = mesh_lib.get_abstract_mesh()
  elif not mesh_lib.get_abstract_mesh().empty:
    context_mesh = mesh_lib.get_abstract_mesh()
  else:
    context_mesh = mesh_lib.thread_resources.env.physical_mesh

  shardings_flat = [_create_sharding_for_array(context_mesh, a, 'shardings',
                                               'with_sharding_constraint')
                    for a in user_shardings_flat]
  for s, u in zip(shardings_flat, user_shardings_flat):
    if isinstance(s, UnspecifiedValue):
      raise ValueError(
          f'One of with_sharding_constraint arguments got sharding {u} which is'
          ' not allowed. Please only pass `jax.sharding.Sharding` instances.')
  del user_shardings_flat

  pjit_check_aval_sharding(
      shardings_flat, x_avals_flat, ("",) * len(shardings_flat),
      "with_sharding_constraint arguments",
      allow_uneven_sharding=True)
  check_aval_layout_compatibility(user_layouts_flat, x_avals_flat,
                                  ("",) * len(user_layouts_flat),
                                  "with_sharding_constraint arguments")

  outs = []
  for xf, x_aval, s, l in zip(x_flat, x_avals_flat, shardings_flat,
                              user_layouts_flat):
    if (mesh_lib.get_abstract_mesh().are_all_axes_explicit and l is None and
        isinstance(s, NamedSharding)):
      assert_shardings_equal(x_aval, s)
      outs.append(xf)
    else:
      check_shardings_are_auto(s)
      outs.append(sharding_constraint_p.bind(
          xf, sharding=s, layout=l, context_mesh=context_mesh))
  return tree_unflatten(tree, outs)

def _identity_fn(x): return x

def _sharding_constraint_impl(x, sharding, layout, context_mesh):
  if (isinstance(sharding, NamedSharding) and
      isinstance(sharding.mesh, AbstractMesh)):
    if (not context_mesh.empty and isinstance(context_mesh, AbstractMesh) and
        not hasattr(x, 'sharding')):
      concrete_mesh = mesh_lib.get_concrete_mesh()
      assert not concrete_mesh.empty
      sharding = NamedSharding(concrete_mesh, sharding.spec)
    else:
      aval = core.shaped_abstractify(x)
      if not hasattr(x, 'sharding'):
        raise ValueError(
            'Target sharding contains a `jax.sharding.AbstractMesh` which'
            ' requires the input passed should be a `jax.Array`. Got'
            f' {type(x)} with shape {aval.str_short()}')
      if not isinstance(x.sharding, NamedSharding) or x.sharding.mesh.is_scalar:  # pyrefly: ignore[missing-attribute]
        raise TypeError(
            'The sharding on the input must be a `NamedSharding` since the'
            ' target sharding has an `AbstractMesh` in it. Got sharding type'
            f' {type(x.sharding)} for shape {aval.str_short()}')
      if x.sharding.mesh.shape_tuple != sharding.mesh.shape_tuple:
        raise ValueError(
            f'Mesh shape of the input {x.sharding.mesh.shape_tuple} does not'
            ' match the mesh shape of the target sharding'
            f' {sharding.mesh.shape_tuple} for shape {aval.str_short()}')
      sharding = NamedSharding(x.sharding.mesh, sharding.spec)

  if layout is None:
    if mlir.contains_unconstrained(sharding):
      # Can't do identity_jit because UNCONSTRAINED in out_shardings parameter
      # of jit is not supported.
      return dispatch.apply_primitive(
          sharding_constraint_p, x, sharding=sharding, layout=layout,
          context_mesh=context_mesh)
    else:
      return api.jit(_identity_fn, out_shardings=sharding)(x)
  else:
    return api.jit(_identity_fn, out_shardings=Format(layout, sharding))(x)


sharding_constraint_p = core.Primitive("sharding_constraint")
sharding_constraint_p.def_impl(_sharding_constraint_impl)
ad.deflinear2(sharding_constraint_p,
              lambda ct, _, **params: (sharding_constraint_p.bind(ct, **params),))

def _sharding_constraint_abstract_eval(
    x_aval, *, sharding, layout, context_mesh):
  if isinstance(sharding, NamedSharding):
    return x_aval.update(
        sharding=x_aval.sharding.update(mesh=sharding.mesh.abstract_mesh))
  return x_aval.update(sharding=None)
sharding_constraint_p.def_abstract_eval(_sharding_constraint_abstract_eval)

def _sharding_constraint_hlo_lowering(ctx, x_node, *, sharding, layout,
                                      context_mesh):
  in_aval, = ctx.avals_in
  out_aval, = ctx.avals_out
  axis_ctx = ctx.module_context.axis_context

  if (isinstance(sharding, NamedSharding) and
      any(o is not None for o in out_aval.sharding.spec)):
    spec = sharding.spec._normalized_spec_for_aval(in_aval.ndim)
    new_spec = []
    for user_spec, aval_spec in zip(spec, out_aval.sharding.spec):
      if aval_spec is None:
        new_spec.append(user_spec)
      else:
        aval_spec = aval_spec if isinstance(aval_spec, tuple) else (aval_spec,)
        if user_spec is PartitionSpec.UNCONSTRAINED:
          raise NotImplementedError
        if user_spec is None:
          new_spec.append(aval_spec)
        elif isinstance(user_spec, tuple):
          new_spec.append(aval_spec + user_spec)
        else:
          new_spec.append(aval_spec + (user_spec,))
    sharding = sharding.update(spec=new_spec)

  if dtypes.issubdtype(in_aval.dtype, dtypes.extended):
    in_aval = core.physical_aval(in_aval)
  if (isinstance(axis_ctx, sharding_impls.SPMDAxisContext) and
      axis_ctx.manual_axes):
    sharding = mlir.add_manual_axes(axis_ctx, sharding, in_aval.ndim)
  sharding = sharding._to_sdy_sharding(in_aval.ndim)
  out = mlir.wrap_with_sharding_op(ctx, x_node, out_aval, sharding)
  if layout is not None:
    out = mlir.wrap_with_layout_op(ctx, out, out_aval, layout, in_aval)
  return [out]
mlir.register_lowering(sharding_constraint_p,
                       _sharding_constraint_hlo_lowering)


def _sharding_constraint_batcher(
    axis_data, vals_in, dims_in, sharding, layout, context_mesh):
  x, = vals_in
  d, = dims_in
  if d is None:
    out = sharding_constraint_p.bind(
        x, sharding=sharding, layout=layout, context_mesh=context_mesh)
    return out, None

  if axis_data.spmd_name is not None and isinstance(sharding, NamedSharding):
    used = {n for ns in sharding.spec
            for n in (ns if isinstance(ns, tuple) else (ns,))}
    if set(axis_data.spmd_name) & used:
      raise ValueError(f"vmap spmd_axis_name {axis_data.spmd_name} cannot appear in "
                       "with_sharding_constraint spec, but got spec "
                       f"{sharding.spec}")
  unconstrained = {
      ud + (d <= ud) for ud, axes in enumerate(sharding.spec)
      if axes is PartitionSpec.UNCONSTRAINED
  } if isinstance(sharding, NamedSharding) else set()
  if axis_data.spmd_name is None:
    unconstrained.add(d)

  aval = core.typeof(x)
  vmapped_sharding = _pjit_batcher_for_sharding(
      sharding, d, axis_data.spmd_name, context_mesh, aval)
  if unconstrained and isinstance(vmapped_sharding, NamedSharding):
    new_spec = list(vmapped_sharding.spec) + [None] * (aval.ndim - len(vmapped_sharding.spec))
    for u in unconstrained:
      new_spec[u] = PartitionSpec.UNCONSTRAINED
    vmapped_sharding = NamedSharding(
        vmapped_sharding.mesh, PartitionSpec(*new_spec))

  vmapped_layout = (get_layout_for_vmap(d, layout) if layout is not None else
                    layout)

  y = sharding_constraint_p.bind(
      x,
      sharding=vmapped_sharding,
      layout=vmapped_layout,
      context_mesh=context_mesh)
  return y, d
batching.fancy_primitive_batchers[sharding_constraint_p] = _sharding_constraint_batcher

# -------------------- reshard ------------------------------------

def _canonicalize_reshard_sharding(s, aval, error_on_none=True):
  ds = canonicalize_sharding(s, 'reshard', check_mesh_consistency=False)
  if error_on_none and ds is None:
    raise ValueError(
        'Reshard should only be used with out_shardings which are non-None '
        f'and have a non-empty mesh. Got sharding {s}.')
  if hasattr(aval, 'ndim') and ds is not None:
    ds = ds.update(spec=ds.spec._normalized_spec_for_aval(aval.ndim))
  return ds

def reshard(xs, out_shardings, *, reduction_order: Any = None):
  from jax._src.hijax import HiPspec  # type: ignore
  reduction_order = reduction_order_lib.normalize_order(reduction_order)
  x_flat, treedef = tree_flatten(xs)
  shardings_flat = flatten_axis_resources(
      "reshard out_shardings", treedef, out_shardings, tupled_args=True)
  x_avals_flat = [core.shaped_abstractify(x) for x in x_flat]
  out_flat = []
  for x, x_aval, s in safe_zip(x_flat, x_avals_flat, shardings_flat):
    ds = (s if isinstance(s, HiPspec) else
          _canonicalize_reshard_sharding(s, x_aval))
    cmesh = (s.mesh if (isinstance(s, NamedSharding) and
                        isinstance(s.mesh, mesh_lib.Mesh))
             else None)
    out_flat.append(
        reshard_p.bind(
            x, dst_sharding=ds, concrete_mesh=cmesh,
            reduction_order=reduction_order))
  return tree_unflatten(treedef, out_flat)

reshard_p = core.Primitive('reshard')
reshard_p.skip_canonicalization = True

def _reshard_is_high(aval, *, dst_sharding, concrete_mesh, reduction_order):
  return (aval.is_high or reduction_order is not None or
          (isinstance(dst_sharding, NamedSharding)
           and bool(dst_sharding.spec.unreduced)))
reshard_p.is_high = _reshard_is_high


def _tupleize_spec(p):
  if p is None:
    return ()
  return p if isinstance(p, tuple) else (p,)


def _peeled_axes(src_p, dst_p, added_u) -> tuple[Any, ...]:
  src_p, dst_p = _tupleize_spec(src_p), _tupleize_spec(dst_p)
  tail = src_p[len(dst_p):]
  # Non-empty when `src_p == (*dst_p, *tail)` with `tail <= added_u`, e.g.
  # P('x') -> P(unreduced={'x'}) or P(('y', 'x')) -> P('y', unreduced={'x'}).
  return (tail if src_p[:len(dst_p)] == dst_p and set(tail) <= added_u
          else ())


def _lower_shaped_reshard(
    lo_val, in_aval: core.ShapedArray, out_aval: core.ShapedArray,
    concrete_mesh):
  from jax._src import shard_map  # type: ignore
  from jax._src.lax import lax, parallel as lax_parallel, slicing as lax_slicing  # type: ignore

  assert in_aval.is_high or out_aval.is_high

  src_s, dst_s = in_aval.sharding, out_aval.sharding
  removed_u = src_s.spec.unreduced - dst_s.spec.unreduced
  added_u = dst_s.spec.unreduced - src_s.spec.unreduced
  assert removed_u or added_u

  # Can't do this: src_u = ("x",) and dst_u = ("y",)
  if removed_u and added_u:
    raise NotImplementedError(
        'Cannot both reduce and introduce unreduced axes in one reshard: '
        f'{src_s.spec} -> {dst_s.spec}')

  assert not dst_s.mesh.empty
  if not src_s.mesh.empty:
    assert src_s.mesh.shape_tuple == dst_s.mesh.shape_tuple
  mesh = dst_s.mesh

  src_u = core.order_wrt_mesh(src_s.mesh, src_s.spec.unreduced)
  dst_u = core.order_wrt_mesh(mesh, dst_s.spec.unreduced)

  if removed_u:
    if dst_u:
      assert src_s.spec.unreduced_kind == dst_s.spec.unreduced_kind
    else:
      assert dst_s.spec.unreduced_kind is None
    reduce_fn: Callable[..., Any] = {
        UnreducedKind.sum: lax.reduce_sum,
        UnreducedKind.max: lax.reduce_max,
        UnreducedKind.min: lax.reduce_min,
    }[src_s.spec.unreduced_kind]

    # `lo_val` has one leading dim per unreduced axis, e.g. f32[4, 4]{U:x} is
    # f32[2@x, 4, 4]. Before reducing, slice `lo_val` on any `dst_s` axis that
    # it doesn't use yet, so the reduction collectives move less data:
    #
    #   f32[4, 4]{U:x} -> f32[4, 4@y]
    #     f32[2@x, 4, 4] -> f32[2@x, 4, 4@y]  slice 'y' (no communication)
    #                    -> f32[4, 4@y]       all_reduce 'x' on half the data
    #
    #   f32[4, 4]{U:x} -> f32[4@(y, x), 4]
    #     f32[2@x, 4, 4] -> f32[2@x, 4@y, 4]  slice 'y'
    #                    -> f32[4@(y, x), 4]  reduce_scatter 'x'
    #
    # An axis after a reduced axis can't be sliced first: for f32[4@(x, y), 4]
    # 'y' would land before 'x'; `reduce_fn` slices 'y' after scattering 'x'.
    lo_s = typeof(lo_val).sharding
    cur = [_tupleize_spec(p) for p in lo_s.spec.partitions]
    # The leading unreduced dims stay as they are.
    dst = cur[:len(src_u)] + [_tupleize_spec(p) for p in dst_s.spec.partitions]
    if any(slice_axes := _free_slice_axes(cur, dst)):
      pre_dst = lo_s.update(spec=lo_s.spec.update(
          partitions=[c + s for c, s in zip(cur, slice_axes)]))
      lo_val = reshard_p.bind(lo_val, dst_sharding=pre_dst,
                              concrete_mesh=concrete_mesh, reduction_order=None)

    red_axes = tuple(i for i, a in enumerate(src_u) if a in removed_u)
    rem_s = dst_s.update(spec=P(*dst_u, *dst_s.spec.partitions))
    lo_out = reduce_fn(lo_val, axes=red_axes, out_sharding=rem_s)
    return out_aval.raise_val(lo_out)

  new_u_pos, new_u = util.unzip2((i, a) for i, a in enumerate(dst_u)
                                 if a in added_u)
  src_parts, dst_parts = src_s.spec.partitions, dst_s.spec.partitions

  # Keep src partitions intact so that we don't reshard them and instead
  # just 0-pad them inside shard_map. But when src -> dst dim partition changes
  # (without going to unreduced), we need to use dst and reshard it first.
  peeled = [_peeled_axes(s, d, added_u) for s, d in zip(src_parts, dst_parts)]
  src_parts = [s if p else d for s, d, p in zip(src_parts, dst_parts, peeled)]

  pre_s = NamedSharding(mesh, PartitionSpec(*src_u, *src_parts))
  if typeof(lo_val).sharding != pre_s:
    lo_val = reshard_p.bind(lo_val, dst_sharding=pre_s,
                            concrete_mesh=concrete_mesh, reduction_order=None)

  sharded_u = frozenset(a for t in peeled for a in t)
  rep_u = tuple(a for a in new_u if a not in sharded_u)
  u_per_dim = [()] * len(src_u) + peeled
  manual_axes = (frozenset(dst_u) |
                 frozenset(a for p in dst_parts for a in _tupleize_spec(p)))

  def _to_unreduced(v):
    if sharded_u:
      # Sharded -> unreduced, e.g. P('x') -> P(unreduced={'x'}):
      # dev 0: [a, b] -> [a, b, 0, 0], dev 1: [c, d] -> [0, 0, c, d].
      out_shape = tuple(s * math.prod(mesh.shape[a] for a in u_d)
                        for s, u_d in zip(v.shape, u_per_dim))
      starts = [lax_parallel.axis_index(u_d) * s if u_d else np.int32(0)
                for s, u_d in zip(v.shape, u_per_dim)]
      v = lax_slicing.dynamic_update_slice(lax.full_like(v, 0, shape=out_shape),
                                           v, starts)
    if rep_u:
      # Replicated -> unreduced, e.g. P() -> P(unreduced={'x'}):
      # dev 0 keeps [a, b], non-zero replicas along `rep_u` get [0, 0].
      v = lax.select(lax_parallel.axis_index(rep_u) == 0, v, lax.full_like(v, 0))
    return lax.expand_dims(v, new_u_pos)

  lo_out = shard_map.shard_map(
      _to_unreduced, mesh=mesh, out_specs=PartitionSpec(*dst_u, *dst_parts),
      axis_names=manual_axes)(lo_val)
  return out_aval.raise_val(lo_out)


def _reshard_to_lojax(
    hi_val, *, dst_sharding, concrete_mesh, reduction_order):
  reduction_order_lib.check_xla_lowering('reshard', reduction_order)
  in_aval = core.typeof(hi_val)
  out_aval = _reshard_abstract_eval(
      in_aval, dst_sharding=dst_sharding, concrete_mesh=concrete_mesh,
      reduction_order=reduction_order)
  if (isinstance(in_aval, core.ShapedArray) and
      isinstance(out_aval, core.ShapedArray) and
      in_aval.sharding.spec.unreduced != out_aval.sharding.spec.unreduced):
    lo_val, = in_aval.lower_val(hi_val)
    return _lower_shaped_reshard(lo_val, in_aval, out_aval, concrete_mesh)
  lo_vals = in_aval.lower_val(hi_val)
  lo_out_avals = out_aval.lo_ty()
  lo_outs = [reshard_p.bind(lo_val, dst_sharding=lo_out_aval.sharding,  # type: ignore
                            concrete_mesh=concrete_mesh, reduction_order=None)
             for lo_val, lo_out_aval in safe_zip(lo_vals, lo_out_avals)]
  return out_aval.raise_val(*lo_outs)
reshard_p.to_lojax = _reshard_to_lojax

def _check_unreduced_reshard(aval, dst_sharding):
  if dst_sharding is None:
    return
  # dst_sharding can't be more unreduced than src_sharding in case of
  # UnreducedKind.{max,min}.
  if (dst_sharding.spec.unreduced and
      dst_sharding.spec.unreduced_kind != UnreducedKind.sum and
      dst_sharding.spec.unreduced - aval.sharding.spec.unreduced):
      raise ValueError(
          'out_sharding passed to `jax.reshard` cannot be more unreduced than'
          f' the input. Got input pspec: {aval.sharding.spec},'
          f' out pspec: {dst_sharding.spec}')

  if (aval.sharding.spec.unreduced and dst_sharding.spec.unreduced and
      aval.sharding.spec.unreduced_kind != dst_sharding.spec.unreduced_kind):
      raise ValueError(
          'The unreduced_kind of input and output sharding passed to'
          ' `jax.reshard` should be the same. Got input spec:'
          f' {aval.sharding.spec} and output spec: {dst_sharding.spec}')

def _check_no_collectives_reshard(aval, dst_sharding):
  if not config.no_collectives.value or dst_sharding is None:
    return
  from jax._src.lax import utils as lax_utils  # type: ignore
  lax_utils._check_no_collectives(reshard_p, [dst_sharding], [aval])
  lax_utils._check_no_collectives_dim_change(
      'reshard', aval.sharding.spec.partitions, dst_sharding.spec.partitions)

def _reshard_layout_rule(out_aval, operand, *, dst_sharding):
  from jax._src.lax import utils as lax_utils  # type: ignore
  lax_utils.check_minor_dims_tile_size('reshard', operand, out_aval)
  return operand.layout

def _reshard_shaped_array(aval: core.ShapedArray, dst_sharding
                          ) -> core.ShapedArray:
  from jax._src.lax import utils as lax_utils  # type: ignore
  assert isinstance(aval, core.ShapedArray)
  dst_sharding = _canonicalize_reshard_sharding(dst_sharding, aval, False)
  _check_unreduced_reshard(aval, dst_sharding)
  _check_no_collectives_reshard(aval, dst_sharding)
  if aval.sharding == dst_sharding:
    return aval
  out_aval = aval.update(sharding=dst_sharding)
  out_layout = lax_utils.call_layout_rule(
      reshard_p, _reshard_layout_rule, [aval], [out_aval],
      dst_sharding=dst_sharding)
  return out_aval.update(layout=out_layout)
core.reshard_aval_handlers[core.ShapedArray] = _reshard_shaped_array

def _reshard_abstract_eval(
    aval, *, dst_sharding, concrete_mesh, reduction_order):
  del concrete_mesh, reduction_order
  return core.reshard_aval(aval, dst_sharding)
reshard_p.def_abstract_eval(_reshard_abstract_eval)

def _reshard_impl(x, *, dst_sharding, concrete_mesh, reduction_order):
  thunk = lambda: dispatch.apply_primitive(
      reshard_p, x, dst_sharding=dst_sharding, concrete_mesh=concrete_mesh,
      reduction_order=reduction_order)
  if concrete_mesh is None:
    return thunk()
  else:
    with sharding_impls.set_mesh(concrete_mesh):
      return thunk()
reshard_p.def_impl(_reshard_impl)

def _reshard_jvp_rule(
    primals, tangents, *, dst_sharding, concrete_mesh, reduction_order):
  (p,), (t,) = primals, tangents
  primal_out = reshard_p.bind(p, dst_sharding=dst_sharding,
                              concrete_mesh=concrete_mesh,
                              reduction_order=reduction_order)
  if type(t) is ad.Zero:
    return primal_out, ad.p2tz(primal_out)
  else:
    tangent_out = reshard_p.bind(t, dst_sharding=dst_sharding,
                                 concrete_mesh=concrete_mesh,
                                 reduction_order=None)
    return primal_out, tangent_out
ad.primitive_jvps[reshard_p] = _reshard_jvp_rule

def _reshard_linearize(
    is_vjp, nzs, x, *, dst_sharding, concrete_mesh, reduction_order):
  (nz,) = nzs
  primal_out = reshard_p.bind(x, dst_sharding=dst_sharding,
                              concrete_mesh=concrete_mesh,
                              reduction_order=reduction_order)

  def linearized(residuals, _, tangent):
    assert not residuals
    return (reshard_p.bind(tangent, dst_sharding=dst_sharding,
                           concrete_mesh=concrete_mesh, reduction_order=None)
            if nz else ad.p2tz(tangent))
  return primal_out, nz, (), None, linearized
ad.primitive_linearizations[reshard_p] = _reshard_linearize

def _reshard_transpose_fancy(
    ct, x, *, dst_sharding, concrete_mesh, reduction_order):
  del reduction_order
  assert isinstance(x, ad.GradAccum)
  if type(ct) is ad.Zero or isinstance(x, ad.NullAccum):
    return
  out_sharding = x.aval.sharding  # type: ignore
  ctx = (mesh_lib.use_abstract_mesh(out_sharding.mesh)  # type: ignore
         if isinstance(out_sharding, NamedSharding)
         else contextlib.nullcontext())
  with ctx:
    x_bar = reshard_p.bind(ct, dst_sharding=out_sharding,
                           concrete_mesh=concrete_mesh, reduction_order=None)
    x.accum(x_bar)
ad.fancy_transposes[reshard_p] = _reshard_transpose_fancy

def _reshard_hlo_lowering(
    ctx, x_node, *, dst_sharding, concrete_mesh, reduction_order):
  aval_out, = ctx.avals_out
  return [mlir.lower_with_explicit_types(ctx, x_node, aval_out)]

def _dst_starts_with_cur(dst, cur) -> bool:
  """For example:

  * _dst_starts_with_cur(('x', 'y'), ('x',)) is True
  * _dst_starts_with_cur(('x', 'y'), ('y',)) is False
  """
  return dst[:len(cur)] == cur

def _dst_has_all(dst, cur) -> bool:
  return set(cur).issubset(dst)

def _a2a_target(cur: list[tuple], dst: list[tuple], axes: tuple,
                match) -> int | None:
  """Returns the dim that `axes` can be moved to with one all_to_all, or None.

  `axes` are the last axes of some dim in `cur` that has axes outside its
  target. With `match=_dst_starts_with_cur`, they land directly in target order;
  with `match=_dst_has_all`, they land on a dim holding a subset of its target
  (preserving shape divisibility) to be ordered later by a ppermute.

  For example:

  * cur = [('x',), ()], dst = [(), ('x', 'y')], axes = ('x',), return = 1
    Dim 1 is empty and 'x' goes first.
  * cur = [('y',), ('x',)], dst = [(), ('x', 'y')], axes = ('y',), return = 1
    'x' is already on dim 1, so 'y' goes next.
  * cur = [('x', 'y'), ()], dst = [(), ('x', 'y')], axes = ('x', 'y'),
    return = 1
    Both axes move to dim 1 together.
  * cur = [('x',), ('y',)], dst = [(), ('x', 'y')], axes = ('x',):
    return = None with `_dst_starts_with_cur`, 1 with `_dst_has_all`.
  * cur = [('z',), ()], dst = [(), ('x', 'y')], axes = ('z',), return = None
    'z' isn't sharded anywhere in `dst`.
  """
  for i, (c, d) in enumerate(zip(cur, dst)):
    if match(d, c + axes):
      return i
  return None

@dataclass(frozen=True, slots=True)
class ReshardA2A:
  """Takes mesh `axes` off the end of `src_dim`.

  They're moved to `dst_dim` with an all_to_all.
  """
  axes: tuple
  src_dim: int
  dst_dim: int


@dataclass(frozen=True, slots=True)
class ReshardAG:
  """Takes mesh `axes` off the end of `src_dim`.

  They're dropped with an all_gather.
  """
  axes: tuple
  src_dim: int


@dataclass(frozen=True, slots=True)
class ReshardSlice:
  """Further shards each dim `i` over `axes_per_dim[i]` with a local slice."""
  axes_per_dim: tuple[tuple, ...]


@dataclass(frozen=True, slots=True)
class ReshardPermute:
  """Sends each device's whole block to another device with one ppermute.

  `perm` holds `(src, dst)` device pairs, numbered row-major over `axes`.
  """
  axes: tuple
  perm: tuple[tuple[int, int], ...]


_ReshardStep = ReshardA2A | ReshardAG | ReshardSlice | ReshardPermute


def _free_slice_axes(cur: list[tuple], dst: list[tuple]) -> tuple[tuple, ...]:
  """Axes each dim can be sliced over right now, without any communication.

  A dim can take its next missing axes if it's already a prefix of its target
  and no dim in `cur` uses those axes yet. If a dim already holds an
  out-of-order subset of its target, all unused target axes can be sliced
  immediately since the dim will be permuted into final order anyway. Slicing
  them before the collectives makes the collectives move less data.

  For example:

  * cur = [('x',), ()], dst = [(), ('y',)], return = ((), ('y',))
    'y' is free, so dim 1 can be sliced on it before 'x' is gathered.
  * cur = [('x',), ()], dst = [(), ('x',)], return = ((), ())
    'x' is still on dim 0, so dim 1 has to wait for it to arrive.
  """
  used = {a for c in cur for a in c}
  out = []
  for c, d in zip(cur, dst):
    if _dst_starts_with_cur(d, c):
      n = len(c)
      while n < len(d) and d[n] not in used:
        n += 1
      out.append(d[len(c):n])
    elif _dst_has_all(d, c):
      out.append(tuple(a for a in d if a not in used))
    else:
      out.append(())
  return tuple(out)

def _next_move(cur: list[tuple], dst: list[tuple]) -> ReshardA2A | ReshardAG:
  """Takes axes off the end of a dim that has axes outside its target.

  Prefers moving axes with an all_to_all (in target order first, then any target
  subset) over dropping them with an all_gather, trying longer trailing suffixes
  first.
  """
  out_of_place = [i for i, (c, d) in enumerate(zip(cur, dst))
                  if not _dst_has_all(d, c)]
  for match in (_dst_starts_with_cur, _dst_has_all):
    for i in out_of_place:
      for k in range(len(cur[i])):
        axes = cur[i][k:]
        target = _a2a_target(cur, dst, axes, match)
        if target is not None:
          return ReshardA2A(axes, i, target)

  # No all_to_all is possible, so all_gather on an out-of-place dim.
  # Prefer gathering trailing axes that `dst` doesn't need at once, so any
  # leading axes `dst` still needs stay sharded, e.g. P(('x', 'y', 'z'), None)
  # -> P('x', None) gathers ('y', 'z') together without gathering 'x'. If every
  # out-of-place dim ends with an axis still needed in `dst`, gather just that
  # last axis.
  dst_axes = {a for d in dst for a in d}
  i = next((j for j in out_of_place if cur[j][-1] not in dst_axes),
           out_of_place[0])
  k = len(cur[i])
  while k > 0 and cur[i][k - 1] not in dst_axes:
    k -= 1
  axes = cur[i][-1:] if k == len(cur[i]) else cur[i][k:]
  return ReshardAG(axes, i)


def _num_shards(axes: tuple, mesh) -> int:
  return math.prod(mesh.shape[a] for a in axes)

def _permute_step(cur: list[tuple], dst: list[tuple], mesh
                  ) -> ReshardPermute | None:
  """One ppermute that turns `cur` into `dst`, or None if one isn't enough.

  One ppermute suffices when the changed dims shard over the same mesh axes and
  every dim keeps the same number of shards.
  """
  cur_flat, dst_flat = [], []
  for c, d in zip(cur, dst):
    if c == d:
      continue
    if _num_shards(c, mesh) != _num_shards(d, mesh):
      return None
    cur_flat.extend(c)
    dst_flat.extend(d)
  if not cur_flat or set(cur_flat) != set(dst_flat):
    return None

  axes = core.order_wrt_mesh(mesh, cur_flat)
  sizes = [mesh.shape[a] for a in axes]
  # `ppermute(x, axes, perm)` treats `axes` as one flat group of `prod(sizes)`
  # devices, with `devices[i, j, ...]` giving the device ID at `(i, j, ...)`.
  # Transposing into `cur_flat` / `dst_flat` order and raveling lists device IDs
  # in flat shard order (0..N-1); since each dim keeps the same shard count,
  # flat index `k` names the same array block in both. E.g. for mesh shape
  # (2, 4) on ('x', 'y') (8 devices) and P(('x', 'y')) -> P(('y', 'x')):
  #   devices = [[0, 1, 2, 3], [4, 5, 6, 7]]
  #   src_devs = devices.transpose([0, 1]).ravel()  # [0, 1, 2, 3, 4, 5, 6, 7]
  #   dst_devs = devices.transpose([1, 0]).ravel()  # [0, 4, 1, 5, 2, 6, 3, 7]
  #   perm = ((0, 0), (1, 4), (2, 1), (3, 5), (4, 2), (5, 6), (6, 3), (7, 7))
  devices = np.arange(math.prod(sizes)).reshape(sizes)
  src_devs = devices.transpose([axes.index(a) for a in cur_flat]).ravel()
  dst_devs = devices.transpose([axes.index(a) for a in dst_flat]).ravel()
  perm = tuple(zip(src_devs.tolist(), dst_devs.tolist()))
  return ReshardPermute(axes, perm)

def _plan_reshard(src_spec, dst_spec, mesh) -> list[_ReshardStep]:
  """Per-shard steps that reshard `src_spec` into `dst_spec`.

  Slices happen as early as possible, so that collectives move less data:

    f32[4@x, 4] -> f32[4@x, 4@y]    slice 'y' ('y' is free, so slice first)
                -> f32[4, 4@y]      all_gather 'x'

    f32[4@(x,y), 4] -> f32[4, 4@(x,y)]  all_to_all ('x', 'y') to dim 1

  When only the order of the axes changes and every dim keeps the same number
  of shards, one ppermute does it (with x=2, y=2):

    f32[4@x, 4@y] -> f32[4@y, 4@x]  ppermute

  With x=2, y=4, dim 0 goes from 2 to 4 shards, so a ppermute isn't enough:

    f32[8@x, 8@y] -> f32[8, 8@y]    all_gather 'x' (dim 1 isn't ready for it)
                  -> f32[8@y, 8]    all_to_all 'y' to dim 0
                  -> f32[8@y, 8@x]  slice 'x'
  """
  cur = [_tupleize_spec(p) for p in src_spec]
  dst = [_tupleize_spec(p) for p in dst_spec]
  steps: list[_ReshardStep] = []
  while True:
    if any(slice_axes := _free_slice_axes(cur, dst)):
      steps.append(ReshardSlice(slice_axes))
      cur = [c + s for c, s in zip(cur, slice_axes)]
    if cur == dst:
      return steps
    if (permute := _permute_step(cur, dst, mesh)) is not None:
      return [*steps, permute]
    # Reorder kept axes ahead of outgoing axes within each dim (across all dims
    # in one ppermute) so outgoing axes peel off the end, e.g.:
    #   f32[8@(d,s),8] -> f32[8@(s,d),8] -> f32[8@s,8@d]
    #   f32[8@(a,b),16@(c,d),4] -> f32[8@(b,a),16@(d,c),4]
    #                           -> f32[8@b,16@d,4@(a,c)]
    mid = [tuple(a for a in c if a in d) + tuple(a for a in c if a not in d)
           for c, d in zip(cur, dst)]
    if (permute := _permute_step(cur, mid, mesh)) is not None:
      steps.append(permute)
      cur = mid
    # Some dim is still out of place, so it needs a collective.
    move = _next_move(cur, dst)
    steps.append(move)
    cur[move.src_dim] = cur[move.src_dim][:-len(move.axes)]
    if isinstance(move, ReshardA2A):
      cur[move.dst_dim] += move.axes

def _slice_to_shard(x, axes_per_dim: Sequence[tuple], mesh):
  """Further shards each dim of `x` over `axes_per_dim` with a local slice."""
  from jax._src.lax import parallel, slicing  # type: ignore
  if not any(axes_per_dim):
    return x
  starts, sizes = [], []
  for size, axes in zip(x.shape, axes_per_dim):
    local_size = size // _num_shards(axes, mesh)
    starts.append(parallel.axis_index(axes) * local_size if axes
                  else np.int32(0))
    sizes.append(local_size)
  return slicing.dynamic_slice(x, starts, sizes, allow_negative_indices=False)

def _apply_reshard_steps(x, steps: Sequence[_ReshardStep], mesh):
  from jax._src.lax import parallel  # type: ignore
  for step in steps:
    if isinstance(step, ReshardSlice):
      x = _slice_to_shard(x, step.axes_per_dim, mesh)
    elif isinstance(step, ReshardPermute):
      x = parallel.ppermute(x, step.axes, step.perm)
    elif isinstance(step, ReshardAG):
      x = parallel.all_gather(x, step.axes, axis=step.src_dim, tiled=True)
    else:
      assert isinstance(step, ReshardA2A)
      x = parallel.all_to_all(x, step.axes, split_axis=step.dst_dim,
                              concat_axis=step.src_dim, tiled=True)
  return x


def _reshard_collective_rule(
    in_avals, out_avals, *, dst_sharding, concrete_mesh, reduction_order):
  assert reduction_order is None
  (in_aval,), (out_aval,) = in_avals, out_avals
  in_s, out_s = in_aval.sharding, out_aval.sharding
  assert not in_s.spec.unreduced and not out_s.spec.unreduced

  mesh = mesh_lib.get_abstract_mesh()
  if (mesh.auto_axes or (not in_s.mesh.empty and in_s.mesh != mesh) or
      out_s.mesh != mesh):
    raise NotImplementedError

  if in_s.spec.partitions == out_s.spec.partitions:
    return core.PartitioningRule(bind_prim=False)

  steps = _plan_reshard(in_s.spec.partitions, out_s.spec.partitions, mesh)

  def in_collective(x):
    return (_apply_reshard_steps(x, steps, mesh),)

  return core.PartitioningRule(in_collective=in_collective, bind_prim=False)

mlir.register_lowering(reshard_p, _reshard_hlo_lowering)
core.collective_rules[reshard_p] = _reshard_collective_rule

def _reshard_batcher(
    axis_data, vals_in, dims_in, dst_sharding, concrete_mesh, reduction_order):
  x, = vals_in
  d, = dims_in
  if d is None:
    out = reshard_p.bind(x, dst_sharding=dst_sharding,
                         concrete_mesh=concrete_mesh,
                         reduction_order=reduction_order)
    return out, None
  vmapped_dst_sharding = batching.get_sharding_for_vmap(
      axis_data, dst_sharding, d)
  reduction_order = reduction_order_lib.shift_order_for_vmap(
      reduction_order, d, x.ndim - 1)
  y = reshard_p.bind(x, dst_sharding=vmapped_dst_sharding,
                     concrete_mesh=concrete_mesh,
                     reduction_order=reduction_order)
  return y, d
batching.fancy_primitive_batchers[reshard_p] = _reshard_batcher

def _pp_reshard(eqn, ctx, settings):
  params = {
      k: v for k, v in eqn.params.items()
      if k == 'reduction_order' and v is not None
  }
  return core._pp_eqn(eqn.replace(params=params), ctx, settings)
core.pp_eqn_rules[reshard_p] = _pp_reshard

# -------------------- Auto and Explicit mode -------------------------

@dataclass(frozen=True, kw_only=True, slots=True)
class MeshInfo:
  prev: AbstractMesh
  new: AbstractMesh
  axes: Any

def _get_new_mesh(axes: str | tuple[str, ...] | None,
                  axis_type: mesh_lib.AxisType, name: str, shardings=None
                  ) -> MeshInfo | None:
  cur_mesh = mesh_lib.get_abstract_mesh()
  flat_shardings, _ = tree_flatten(shardings)
  sharding_mesh = mesh_lib.empty_abstract_mesh
  for i in flat_shardings:
    if isinstance(i, NamedSharding):
      if not sharding_mesh.empty and sharding_mesh != i.mesh.abstract_mesh:
        raise ValueError(
            f'Shardings passed to {name} should have the same mesh. Got one'
            f' mesh {sharding_mesh} and another {i.mesh}')
      sharding_mesh = i.mesh.abstract_mesh

  if sharding_mesh.empty and cur_mesh.empty:
    return None
  if not sharding_mesh.empty and not cur_mesh.empty:
    if sharding_mesh != cur_mesh:
      raise ValueError(
          f'Context mesh {cur_mesh} must match the mesh passed to shardings'
          f' {sharding_mesh}. Recommended approach is to use'
          ' `jax.set_mesh` context manager.')
    mesh_to_use = cur_mesh
  elif sharding_mesh.empty and not cur_mesh.empty:
    mesh_to_use = cur_mesh
  else:
    assert not sharding_mesh.empty and cur_mesh.empty
    mesh_to_use = sharding_mesh

  if axes is None:
    axes = mesh_to_use.axis_names
  if not isinstance(axes, tuple):
    axes = (axes,)
  for a in axes:
    if (mesh_to_use._name_to_type[a] == mesh_lib.AxisType.Manual and
        axis_type in {mesh_lib.AxisType.Auto, mesh_lib.AxisType.Explicit}):
      raise NotImplementedError(
          'Going from `Manual` AxisType to `Auto` or `Explicit` AxisType is not'
          ' allowed. Please file a bug at https://github.com/jax-ml/jax/issues'
          ' with your use case')
  new_mesh = mesh_to_use.update_axis_types({a: axis_type for a in axes})
  return MeshInfo(prev=mesh_to_use, new=new_mesh, axes=axes)


def _modify_spec_for_auto_manual_hi(x, mesh):
  from jax._src.hijax import HiPspec  # type: ignore
  s = core.typeof(x).sharding
  if isinstance(s, HiPspec):
    return s.from_lo([core.modify_spec_for_auto_manual(ls, mesh)
                      for ls in s.to_lo()])
  return s.strip_auto_manual_mesh_axes(mesh)


def auto_axes(f=None, /, *, axes: str | tuple[str, ...] | None = None,
              out_sharding=None):
  kwargs = dict(axes_=axes, out_sharding=out_sharding)
  if f is None:
    return lambda g: _auto_axes(g, **kwargs)
  return _auto_axes(f, **kwargs)

def _auto_axes(fun, *, axes_, out_sharding):
  @wraps(fun)
  def decorator(*args, **kwargs):
    if out_sharding is None:
      if "out_sharding" in kwargs:
        _out_sharding = kwargs.pop("out_sharding")
      else:
        raise TypeError("Missing required keyword argument: 'out_sharding'")
    else:
      _out_sharding = out_sharding
    mesh_info = _get_new_mesh(
        axes_, mesh_lib.AxisType.Auto, 'auto_axes', shardings=_out_sharding)
    if mesh_info is None:
      return fun(*args, **kwargs)
    if config.jax_partitioning.value:
      raise ValueError(
          '`auto_axes` is not supported when `jax_partitioning` is enabled.')
    if set(mesh_info.prev.auto_axes) == set(mesh_info.axes):
      return fun(*args, **kwargs)
    in_avals = [core.typeof(a) for a in tree_leaves(args)]
    def _strip_auto_reduced(a):
      aval = core.typeof(a)
      if not isinstance(aval, core.ShapedArray):
        return a
      spec = aval.sharding.spec
      new_reduced = spec.reduced - set(mesh_info.axes)
      if new_reduced != spec.reduced:
        return reshard(a, spec.update(reduced=new_reduced))
      return a
    with mesh_lib.use_abstract_mesh(mesh_info.prev):
      args = tree_map(_strip_auto_reduced, args)
    with mesh_lib.use_abstract_mesh(mesh_info.new):
      in_specs = tree_map(
          lambda a: _modify_spec_for_auto_manual_hi(a, mesh_info.new), args)
      args = reshard(args, in_specs)
      out = fun(*args, **kwargs)
    res = reshard(out, _out_sharding)
    if config.no_collectives.value:
      from jax._src.lax import utils as lax_utils  # type: ignore
      out_shardings = [core.typeof(o).sharding for o in tree_leaves(res)
                       if isinstance(core.typeof(o), core.ShapedArray)]
      lax_utils._check_no_collectives(reshard_p, out_shardings, in_avals)
    return res
  return decorator


def explicit_axes(f=None, /, *, axes: str | tuple[str, ...] | None = None,
                  in_sharding=None):
  kwargs = dict(axes=axes, in_sharding=in_sharding)
  if f is None:
    return lambda g: _explicit_axes(g, **kwargs)
  return _explicit_axes(f, **kwargs)

def _explicit_axes(fun, *, axes, in_sharding):
  @wraps(fun)
  def decorator(*args, **kwargs):
    if in_sharding is None:
      if "in_sharding" in kwargs:
        _in_sharding = kwargs.pop("in_sharding")
      else:
        raise TypeError("Missing required keyword argument: 'in_sharding'")
    else:
      _in_sharding = in_sharding
    mesh_info = _get_new_mesh(axes, mesh_lib.AxisType.Explicit, 'explicit_axes')
    if mesh_info is None:
      raise ValueError(
          'Context mesh cannot be empty. Please use `jax.set_mesh` API to enter'
          ' into a mesh context when using `explicit_axes` API.')
    if (config.jax_partitioning.value and
        not mesh_info.prev.are_all_axes_explicit_or_manual):
      raise ValueError(
          '`explicit_axes` is only supported on an all-Explicit mesh when'
          f' `jax_partitioning` is enabled. Got mesh: {mesh_info.prev}')
    with mesh_lib.use_abstract_mesh(mesh_info.new):
      args = reshard(args, _in_sharding)
      out = fun(*args, **kwargs)
    out_specs = tree_map(
        lambda o: _modify_spec_for_auto_manual_hi(o, mesh_lib.get_abstract_mesh()),
        out)
    return reshard(out, out_specs)
  return decorator

# -------------------- with_layout_constraint --------------------

def assert_layouts_equal(x_aval, user_layout: Layout):
  if x_aval.layout != user_layout:
    raise AssertionError(
        '`with_layout_constraint` acts as an assert when layouts exist in'
        f' types. The array layout: {x_aval.layout} did not match the layout'
        f' provided: {user_layout}. Please use `relayout` to change the layout'
        ' of your input to the layout you want.')

def with_layout_constraint(x, layouts):
  x_flat, tree = tree_flatten(x)
  x_avals_flat = [core.shaped_abstractify(x) for x in x_flat]
  layouts_flat = tuple(flatten_axes("with_layout_constraint layouts", tree,
                                    layouts))
  if any(not isinstance(l, Layout) for l in layouts_flat):
    raise ValueError(
        'layouts passed to `with_layout_constraint` must be of type'
        f' `Layout`. Got {[type(l) for l in layouts_flat]}')
  check_aval_layout_compatibility(
      layouts_flat, x_avals_flat, ("",) * len(layouts_flat),
      "with_layout_constraint arguments")
  outs = []
  for xf, x_aval, l in zip(x_flat, x_avals_flat, layouts_flat):
    if not isinstance(x_aval.layout, AutoLayoutSingleton):
      assert_layouts_equal(x_aval, l)
      outs.append(xf)
    else:
      outs.append(layout_constraint_p.bind(xf, layout=l))
  return tree_unflatten(tree, outs)

def _lower_layout_for_unreduced(layout, aval):
  if isinstance(layout, Layout) and (k := len(aval.sharding.spec.unreduced)):
    return layout.update(
        major_to_minor=(*range(k), *(m + k for m in layout.major_to_minor)))
  return layout

layout_constraint_p = core.Primitive('layout_constraint')
layout_constraint_p.def_abstract_eval(lambda x, **_: x)
ad.deflinear2(layout_constraint_p,
              lambda ct, _, **params: (layout_constraint_p.bind(ct, **params),))
layout_constraint_p.is_high = lambda aval, **_: aval.is_high  # type: ignore

def _layout_constraint_to_lojax(x, *, layout):
  aval = core.typeof(x)
  lo_val, = aval.lower_val(x)
  lo_layout = _lower_layout_for_unreduced(layout, aval)
  lo_out = layout_constraint_p.bind(lo_val, layout=lo_layout)
  return aval.raise_val(lo_out)
layout_constraint_p.to_lojax = _layout_constraint_to_lojax  # type: ignore

def _layout_constraint_impl(x, *, layout):
  if not isinstance(x, xc.ArrayImpl):
    raise ValueError(
        'with_layout_constraint in eager mode can only be applied to'
        f' jax.Arrays. Got {type(x)}')
  if x.format.layout == layout:
    return x
  return api.jit(_identity_fn, out_shardings=Format(layout, x.sharding))(x)
layout_constraint_p.def_impl(_layout_constraint_impl)

def _layout_constraint_hlo_lowering(ctx, x_node, *, layout):
  aval, = ctx.avals_in
  out_aval, = ctx.avals_out
  out = mlir.wrap_with_layout_op(ctx, x_node, out_aval, layout, aval)
  return [mlir.lower_with_sharding_in_types(ctx, out, out_aval)]
mlir.register_lowering(layout_constraint_p, _layout_constraint_hlo_lowering)
core.collective_rules[layout_constraint_p] = (
    lambda *_, **__: core.PartitioningRule())

def _layout_constraint_batcher(axis_data, vals_in, dims_in, layout):
  x, = vals_in
  d, = dims_in
  if d is None:
    return layout_constraint_p.bind(x, layout=layout), None
  vmapped_layout = get_layout_for_vmap(d, layout)
  y = layout_constraint_p.bind(x, layout=vmapped_layout)
  return y, d
batching.fancy_primitive_batchers[layout_constraint_p] = _layout_constraint_batcher

# ----------------------------- explicit layout --------------------------------

def get_layout_mode_from_layout(l):
  if isinstance(l, Layout):
    return LayoutMode.JAX
  # TODO(yashkatariya): Replace this with `isinstance(l, ArrayLayout)`.
  elif type(l).__name__ == 'ArrayLayout':
    return LayoutMode.PALLAS_TPU
  elif type(l).__name__ == 'GPUTiledLayout':
    return LayoutMode.PALLAS_GPU
  else:
    return LayoutMode.AUTO

def get_layout_mode_from_args(args):
  layouts = [core.typeof(a).layout for a in args]
  if not all(type(l) is type(layouts[0]) for l in layouts):
    raise TypeError(
        'All args passed to `explicit_layout` must have the same type of'
        f' layout. Got {layouts=}')
  return get_layout_mode_from_layout(layouts[0])


def explicit_layout(f=None, /, *, in_layouts=None):
  kwargs = dict(in_layouts=in_layouts)
  if f is None:
    return lambda g: _explicit_layout(g, **kwargs)
  return _explicit_layout(f, **kwargs)

def _explicit_layout(fun, *, in_layouts):
  def decorator(*args, **kwargs):
    if in_layouts is None:
      if "in_layouts" in kwargs:
        _in_layouts = kwargs.pop("in_layouts")
      else:
        raise TypeError("Missing required keyword argument: 'in_layouts'")
    else:
      _in_layouts = in_layouts
    args = relayout(args, _in_layouts)
    mode = get_layout_mode_from_args(args)
    with use_layout_mode(mode):
      out = fun(*args)
    return relayout(out, AutoLayout)
  return decorator


def relayout(xs, out_layouts):
  x_flat, treedef = tree_flatten(xs)
  layouts_flat = flatten_axis_resources(
      "relayout out_layouts", treedef, out_layouts, tupled_args=True)
  out_flat = [relayout_p.bind(x, dst_layout=l)
              for x, l in zip(x_flat, layouts_flat)]
  return tree_unflatten(treedef, out_flat)

relayout_p = core.Primitive('relayout')

def _relayout_abstract_eval(aval, *, dst_layout):
  assert isinstance(aval, core.ShapedArray)
  return aval.update(layout=dst_layout)
relayout_p.def_abstract_eval(_relayout_abstract_eval)
relayout_p.is_high = lambda aval, **_: aval.is_high  # type: ignore

def _relayout_to_lojax(x, *, dst_layout):
  in_aval = core.typeof(x)
  out_aval = _relayout_abstract_eval(in_aval, dst_layout=dst_layout)
  lo_val, = in_aval.lower_val(x)
  lo_layout = _lower_layout_for_unreduced(dst_layout, in_aval)
  lo_out = relayout_p.bind(lo_val, dst_layout=lo_layout)
  return out_aval.raise_val(lo_out)
relayout_p.to_lojax = _relayout_to_lojax  # type: ignore

def _relayout_impl(x, *, dst_layout):
  raise NotImplementedError
relayout_p.def_impl(_relayout_impl)

def _relayout_hlo_lowering(ctx, x_node, *, dst_layout):
  aval_out, = ctx.avals_out
  return [mlir.lower_with_explicit_types(ctx, x_node, aval_out)]
mlir.register_lowering(relayout_p, _relayout_hlo_lowering)
core.collective_rules[relayout_p] = (
    lambda *_, **__: core.PartitioningRule())

def _relayout_jvp_rule(primals, tangents, *, dst_layout):
  (p,), (t,) = primals, tangents
  primal_out = relayout_p.bind(p, dst_layout=dst_layout)
  if type(t) is ad.Zero:
    return primal_out, ad.p2tz(primal_out)
  else:
    tangent_out = relayout_p.bind(t, dst_layout=dst_layout)
    return primal_out, tangent_out
ad.primitive_jvps[relayout_p] = _relayout_jvp_rule

def _relayout_linearize(_, nzs, x, *, dst_layout):
  (nz,) = nzs
  primal_out = relayout_p.bind(x, dst_layout=dst_layout)

  def linearized(residuals, _, tangent):
    assert not residuals
    return (relayout_p.bind(tangent, dst_layout=dst_layout)
            if nz else ad.p2tz(tangent))
  return primal_out, nz, (), None, linearized
ad.primitive_linearizations[relayout_p] = _relayout_linearize

def _relayout_transpose_fancy(ct, x, *, dst_layout):
  assert isinstance(x, ad.GradAccum)
  if type(ct) is ad.Zero or isinstance(x, ad.NullAccum):
    return
  out_layout = x.aval.layout  # type: ignore
  mode = get_layout_mode_from_layout(out_layout)
  with use_layout_mode(mode):
    x_bar = relayout_p.bind(ct, dst_layout=out_layout)
    x.accum(x_bar)
ad.fancy_transposes[relayout_p] = _relayout_transpose_fancy
