# Copyright 2025 The JAX Authors.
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

from dataclasses import dataclass
from contextlib import contextmanager
from functools import partial, reduce, update_wrapper
import inspect
from typing import Any, NoReturn, NamedTuple
from collections.abc import Hashable, Callable, Sequence

from jax._src import api
from jax._src import config
from jax._src import core
from jax._src import dtypes
from jax._src import effects
from jax._src.effects import Effect
from jax._src.api_util import (
    resolve_kwargs, infer_argnums_and_argnames, debug_info, is_hashable,
    dyn_args_fun, WrapHashably)
from jax._src import flattree as ft
from jax._src import pretty_printer as pp
from jax._src import source_info_util
from jax._src import stages
from jax._src import traceback_util
from jax._src.core import typeof
from jax._src.interpreters import ad
from jax._src.interpreters import batching
from jax._src.interpreters import partial_eval as pe
from jax._src.interpreters import remat
from jax._src.partition_spec import PartitionSpec
from jax._src.custom_derivatives import (
    _custom_vjp_call_transpose,
    CustomVJPPrimal, _temporary_dtype_exception, _check_for_returned_refs,
    _check_for_aliased_refs, _stop_gradient)
from jax._src.errors import UnexpectedTracerError
from jax._src.state.types import AbstractRef
from jax._src import ad_util
from jax._src.util import (
    safe_zip, safe_map, split_list, partition_list, merge_lists,
    fun_name, unzip2)
from jax._src.tree_util import (
    tree_map, tree_flatten, tree_unflatten, tree_leaves, tree_leaves_checked,
    broadcast_flattened_prefix_with_treedef, register_static, register_pytree_node,
    keystr, tracing_registry)
map, unsafe_map = safe_map, map
zip, unsafe_zip = safe_zip, zip

PyTreeOfAvals = Any
PyTreeDef = Any
LoVal = Any
HiVal = Any

traceback_util.register_exclusion(__file__)


# Hijax extension API

Ty = core.AbstractValue
LoType = core.AbstractValue
ShapedArray = core.ShapedArray

AxisName = Any

def _must_override(ty, method: str, needed_for: str) -> NoReturn:
  raise NotImplementedError(
      f"{needed_for} requires {type(ty).__name__} to implement the "
      f"`{method}` method")

class HiType(core.AbstractValue):
  is_high = True

  # type equality
  def __hash__(self):
    _must_override(self, "__hash__", "type equality")
  def __eq__(self, other):
    _must_override(self, "__eq__", "type equality")

  # lowering from hijax type to lojax types
  def lo_ty(self) -> list[core.AbstractValue]:
    _must_override(self, "lo_ty", "lowering (e.g. under jit)")

  # define lowering from hijax value to lojax values and back (like pytrees)
  def lower_val(self, hi_val: HiVal, /) -> list[LoVal]:  # TODO(mattjj): not lovals
    _must_override(self, "lower_val", "lowering values (e.g. under jit)")
  def raise_val(self, *lo_vals: LoVal) -> HiVal:
    _must_override(self, "raise_val", "raising lowered values (e.g. under jit)")

  # autodiff interface
  def to_tangent_aval(self) -> HiType:
    _must_override(self, "to_tangent_aval", "autodiff")
  def to_ct_aval(self) -> HiType:
    return self.to_tangent_aval()
  # the next two are required if this type is itself a tangent type
  def vspace_zero(self) -> HiVal:
    _must_override(self, "vspace_zero", "use as a tangent/cotangent type")
  def vspace_add(self, x: HiVal, y: HiVal) -> HiVal:
    _must_override(self, "vspace_add", "use as a tangent/cotangent type")

  # vmap interface (also needed for scan)
  def dec_rank(self, size: int | None, spec: MappingSpec) -> HiType:
    _must_override(self, "dec_rank", "vmap")
  def inc_rank(self, size: int | None, spec: MappingSpec) -> HiType:
    _must_override(self, "inc_rank", "vmap")

  # scan interface
  def leading_axis_spec(self) -> MappingSpec:
    _must_override(self, "leading_axis_spec", "scan")

  # shard_map interface
  def shard(self, mesh, manual_axes: frozenset, check_vma: bool, spec: HiPspec
            ) -> HiType:
    _must_override(self, "shard", "shard_map")
  def unshard(self, mesh, check_vma: bool, spec: HiPspec) -> HiType:
    _must_override(self, "unshard", "shard_map")
  def nospec(self, mesh, check_vma: bool, all_names: tuple[AxisName, ...]
             ) -> HiPspec:
    _must_override(self, "nospec", "autodiff through shard_map")

  # reshard / explicit_axes interface
  def reshard(self, sharding) -> HiType:
    _must_override(self, "reshard", "reshard")


def register_hitype(val_cls, typeof_fn) -> None:
  core.pytype_aval_mappings[val_cls] = typeof_fn
  dtypes.register_canonicalize_value_handler(val_cls, None)

def hijax_method(f):
  return core.aval_method(f)


# === new-style hijax primitive implementation ===

class HiPrim:
  in_avals: tuple[PyTreeOfAvals, ...]
  out_aval: PyTreeOfAvals
  params: dict[str, Hashable]
  effects: frozenset[Effect] = frozenset()

  def __init__(self):
    if not hasattr(self, 'in_avals'):
      raise AttributeError("subclass __init__ should set `self.in_avals`")
    if not hasattr(self, 'out_aval'):
      raise AttributeError("subclass __init__ should set `self.out_aval`")
    if not hasattr(self, 'params'):
      raise AttributeError("subclass __init__ should set `self.params`")
    self.in_avals_flat, self.in_tree = tracing_registry.flatten(self.in_avals)
    self.out_avals_flat, self.out_tree = tracing_registry.flatten(self.out_aval)
    self.__dict__.update(self.params)
    self.check(*self.in_avals)

  # Operation implementation in terms of lojax primitives
  def expand(self, *args):
    raise NotImplementedError(f"subclass {type(self)} must implement `expand`")

  # physicalization interface for fuser
  def physicalize(self, ctx, *args):
    return call_hi_primitive_p.bind(*args, _prim=self)

  # reverse-mode AD interface
  def vjp_fwd(self, nzs_in, /, *args):
    raise NotImplementedError(
        f"for grad support, subclass {type(self)} must implement `vjp_fwd`, "
        "or derive its reverse-mode rules from its jvp or lin rules by "
        "setting `vjp_fwd, vjp_bwd_retval = vjp_from_jvp` (or `= "
        "vjp_from_lin`)")

  skip_linearization_on_zero_tangents: bool = False

  def vjp_bwd(self, res, outgrad, /, *arg_accums):
    args_grad, logs = self.vjp_bwd_retval_logs(res, outgrad)
    _accum_args_grad(arg_accums, args_grad)
    return logs

  def vjp_bwd_retval_logs(self, res, outgrad, /):
    if type(self).vjp_bwd is not HiPrim.vjp_bwd:
      return _vjp_bwd_to_retval_logs(self, (res,), outgrad)
    return self.vjp_bwd_retval(res, outgrad), None

  def vjp_bwd_retval(self, res, outgrad, /):
    # Classic API: returns values instead of using accumulators
    raise NotImplementedError(
        f"for grad support, subclass {type(self)} must implement `vjp_bwd` or "
        "`vjp_bwd_retval`, or derive its reverse-mode rules by setting "
        "`vjp_fwd, vjp_bwd_retval = vjp_from_jvp` (or `= vjp_from_lin`)")

  # optional forward-mode AD interfaces
  def jvp(self, primals, tangents):
    raise NotImplementedError(f"for jvp support, subclass {type(self)} must "
                              "implement `jvp`")

  def lin(self, nzs_in, *primals):
    raise NotImplementedError(
        f"for linearize support, subclass {type(self)} must implement `lin` "
        "and `linearized`, or derive them from its `jvp` rule by setting "
        "`lin, linearized = linearize_from_jvp`")

  def linearized(self, residuals, *tangents):
    raise NotImplementedError(
        f"for linearize support, subclass {type(self)} must implement `lin` "
        "and `linearized`, or derive them from its `jvp` rule by setting "
        "`lin, linearized = linearize_from_jvp`")

  # optional transpose rule, for primitives that are linear in some inputs
  def transpose(self, out_ct, *maybe_accums):
    raise NotImplementedError(f"for transpose support, subclass {type(self)} "
                              "must implement `transpose`")

  # vmap interface
  def batch(self, axis_data, args, dims):
    raise NotImplementedError(f"for vmap support, subclass {type(self)} must "
                              "implement `batch`")

  # optional dce control
  def dce(self, used_outs, live_ins):
    del live_ins
    used_outs_flat = api.tuptree_flags(
        used_outs, self.out_tree, 'used_outs', 'dce used_outs')
    if not any(used_outs_flat) and not self.effects:
      return False, False, None
    else:
      return True, True, self

  # optional remat control
  def remat(self, trace, *args):
    del trace
    return self(*args), (), lambda _, *args: self(*args)  # full remat by default

  def __call__(self, *args):
    args_flat = tree_leaves_checked(self.in_tree, args)
    ans_flat = call_hi_primitive_p.bind(*args_flat, _prim=self)
    return tree_unflatten(self.out_tree, ans_flat)

  def check(self, *arg_tys):
    return  # subclass can optionally override this to add checking logic

  def staging(self, trace, source_info, *args):
    args_flat = tree_leaves_checked(self.in_tree, args)
    ans_flat = trace.default_process_primitive(
        call_hi_primitive_p, args_flat, dict(_prim=self), source_info)
    return tree_unflatten(self.out_tree, ans_flat)

  # optional pretty-printing control: the params shown when printing jaxprs
  def pp_params(self) -> dict[str, Any]:
    return {k: v for k, v in self.params.items() if not k.startswith('_')}

  def __repr__(self):
    return str(_pp_hi_prim(self, core.JaxprPpContext(), core.JaxprPpSettings()))

  def __hash__(self):
    return hash((self.__class__.__name__, tuple(self.params.items()),
                 self.effects, tuple(self.in_avals_flat), self.in_tree,
                 tuple(self.out_avals_flat), self.out_tree))

  def __eq__(self, other):
    return (type(self) is type(other) and self.params == other.params
            and self.effects == other.effects
            and self.in_avals_flat == other.in_avals_flat
            and self.in_tree == other.in_tree
            and self.out_avals_flat == other.out_avals_flat
            and self.out_tree == other.out_tree)


@contextmanager
def _explain_overbatched(err):
  try:
    yield
  except ValueError as e:
    if ('but output was batched' not in str(e) and
        'vmap has mapped output' not in str(e)):
      raise
    raise err() from e

def _overbatched_rule_error(prim, member_name):
  fix = ("Pass generic_batching=True to defvjp to use the first example's "
         "value, which is right for a correct bwd rule, or" if member_name == 'fwd rule'
         else "If the tangent is the same for every example, compute it without "
         "that input. Otherwise,")
  return ValueError(
      f"under vmap, the {member_name} of {prim.traced.fun_name} produced an "
      "output batched along the mapped axis where the application itself was "
      "inferred to be unbatched. The batchedness of a custom_jvp/custom_vjp "
      "application under vmap is inferred from its primal function alone, but "
      "a rule may produce more-batched outputs (e.g. if it uses a batched input "
      f"that the primal function ignores). {fix} define the operation as a "
      "jax.experimental.hijax.HiPrim with an explicit `batch` rule that declares "
      f"the batched outputs. See {batching.SHARED_OUTPUTS_DOCS}")

def check_custom_effects(effs, name):
  disallowed = effects.custom_derivatives_allowed_effects.filter_not_in(effs)
  if disallowed:
    raise NotImplementedError(f'Effects not supported in `{name}`: {disallowed}')

def _accum_args_grad(arg_accums, args_grad):
  accums_flat, treedef = tree_flatten(arg_accums)
  grads_flat = api.tuptree_flat(
      args_grad, treedef, lambda x: x is None or isinstance(x, ad_util.Zero)
      or tracing_registry.flatten_one_level(x) is None)
  for acc, v in zip(accums_flat, grads_flat):
    if isinstance(acc, ad.GradAccum):
      acc.accum(v)

def _vjp_bwd_to_retval_logs(prim, res_args, outgrad):
  # Run an accumulator-style `vjp_bwd` rule as a retval-style one, returning
  # the pair `(arg_cts, logs)`, by handing it value accumulators.
  accums_flat = [ad.ValAccum(_ref_inner_aval(a).to_ct_aval())
                 for a in prim.in_avals_flat]
  logs = prim.vjp_bwd(*res_args, outgrad,
                      *tree_unflatten(prim.in_tree, accums_flat))
  return tree_unflatten(prim.in_tree, [a.freeze() for a in accums_flat]), logs

def _ref_inner_aval(a):
  return a.inner_aval if isinstance(a, AbstractRef) else a

def _is_axis_spec(x):
  return (x is None or type(x) in {int, *batching.spec_types} or
          isinstance(x, MappingSpec))

def _tuptree_axes(prefix, treedef) -> list[Any]:
  return api.tuptree_flat(prefix, treedef, _is_axis_spec)

def _tuptree_axes_map(f, tree, *axes, is_leaf=None):
  flat, treedef = tracing_registry.flatten(tree, is_leaf)
  axes_flat = [_tuptree_axes(a, treedef) for a in axes]
  return tree_unflatten(treedef, map(f, flat, *axes_flat))

def unmap_avals(axis_data, avals, dims):
  unmap = lambda a, d: core.unmapped_aval(axis_data.size, d, a,
                                          axis_data.explicit_mesh_axis)
  return _tuptree_axes_map(unmap, avals, dims)

def bdims_at_front(axis_data, args, dims):
  bdim = lambda x, d: batching.bdim_at_front(x, d, axis_data.size,
                                             axis_data.explicit_mesh_axis)
  return _tuptree_axes_map(bdim, args, dims, is_leaf=batching.is_vmappable)

def vmap_rule(axis_data, f, in_axes, out_axes, *, sum_match=False):
  """Returns ``f`` vmapped along ``axis_data``, as a ``batch`` rule needs it.

  Symbolic zeros among the arguments and results have their avals mapped and
  unmapped, so that tangents and cotangents can pass through.
  """
  zero = lambda x: isinstance(x, ad_util.Zero)
  map_zero = lambda x, d: (ad_util.Zero(core.mapped_aval(axis_data.size, d, x.aval))
                           if zero(x) else x)
  unmap_zero = lambda x, d: (ad_util.Zero(unmap_avals(axis_data, x.aval, d))
                             if zero(x) and d is not batching.sum_axis
                             and d is not batching.infer else x)
  infer = any(d is batching.infer for d in tree_leaves(out_axes))
  assert not (axis_data.spmd_name and axis_data.explicit_mesh_axis)
  vmapped = api._vmap(f, in_axes=in_axes, out_axes=out_axes,
                      axis_size=axis_data.size, axis_name=axis_data.name,
                      spmd_axis_name=axis_data.spmd_name or axis_data.explicit_mesh_axis,
                      sum_match=sum_match, transform_stack=False)
  def batched(*args):
    args = _tuptree_axes_map(map_zero, args, in_axes, is_leaf=zero)
    out, inferred = vmapped(*args) if infer else (vmapped(*args), None)
    out = _tuptree_axes_map(unmap_zero, out, out_axes, is_leaf=zero)
    return (out, inferred) if infer else out
  return batched

def _infer_shared(dims):
  return tree_map(lambda d: batching.infer if d is None else d, dims,
                  is_leaf=lambda x: x is None)

def _take_first_example(dims, inferred, xs):
  from jax._src.lax import slicing  # pyrefly: ignore[missing-import]
  zero = lambda x: isinstance(x, ad_util.Zero)
  take = lambda x, d, i: (x if d is not None or i is None or zero(x)
                          else slicing.index_in_dim(x, 0, i, keepdims=False))
  return _tuptree_axes_map(take, xs, dims, inferred, is_leaf=zero)

def _pad_first_example(axis_data, dims, xs):
  from jax._src.lax import lax  # pyrefly: ignore[missing-import]
  xs_flat, tree = tree_flatten(xs, is_leaf=lambda x: isinstance(x, ad_util.Zero))
  d_flat = _tuptree_axes(dims, tree)
  def pad(d, x):
    if d is not None or isinstance(x, ad_util.Zero):
      return x, d
    x = lax.broadcast(x, (1,))
    return lax.pad(x, lax._zero(x), [(0, axis_data.size - 1, 0)] +
                   [(0, 0, 0)] * (x.ndim - 1)), 0
  xs, ds = unzip2(map(pad, d_flat, xs_flat))
  return tree_unflatten(tree, xs), api.mirror_tree_map(lambda x: x, tree, ds)


call_hi_primitive_p = core.Primitive("call_hi_primitive")
call_hi_primitive_p.multiple_results = True
call_hi_primitive_p.skip_canonicalization = True
call_hi_primitive_p.is_high = lambda *args, _prim: True
call_hi_primitive_p.is_effectful = lambda params: bool(params['_prim'].effects)
@call_hi_primitive_p.def_effectful_abstract_eval
def _call_hi_primitive_abstract_eval(*_args, _prim):
  return _prim.out_avals_flat, _prim.effects

def _call_hi_primitive_typecheck(_ctx_factory, *in_atoms_flat, _prim):
  in_avals = [x.aval for x in in_atoms_flat]
  if not all(map(core.typematch, in_avals, _prim.in_avals_flat)):
    raise TypeError(f"input type mismatch for {_prim}")
  _prim.check()
  return _prim.out_avals_flat, _prim.effects
core.custom_typechecks[call_hi_primitive_p] = _call_hi_primitive_typecheck

def _call_hi_primitive_staging(trace, source_info, *args_flat, _prim):
  trace.frame.is_high = True
  with core.set_current_trace(trace):
    args = tree_unflatten(_prim.in_tree, args_flat)
    ans = _prim.staging(trace, source_info, *args)
    return tree_leaves_checked(_prim.out_tree, ans)
pe.custom_staging_rules[call_hi_primitive_p] = _call_hi_primitive_staging

def _call_hi_primitive_to_lojax(*args_flat, _prim):
  args = tree_unflatten(_prim.in_tree, args_flat)
  ans = _prim.expand(*args)
  return tree_leaves_checked(_prim.out_tree, ans)
call_hi_primitive_p.to_lojax = _call_hi_primitive_to_lojax

# print applications as `Name[k=v ...] args`, e.g. `Foo[power=3] a`, rather
# than as `call_hi_primitive[_prim=...] args`
def _call_hi_primitive_prettyprint(eqn, context, settings):
  prim = eqn.params['_prim']
  core.pp_vars(eqn.outvars, context)  # name outvars before any in params
  params = _pp_hi_params(prim, context, settings)
  return core._pp_eqn(eqn.replace(params=params), context, settings,
                      params=list(params), name=type(prim).__name__)
core.pp_eqn_rules[call_hi_primitive_p] = _call_hi_primitive_prettyprint

def _pp_hi_prim(prim, context, settings):
  params = _pp_hi_params(prim, context, settings)
  return pp.text(type(prim).__name__) + core.pp_kv_pairs(
      params.items(), context, settings)

def _pp_hi_params(prim, context, settings):
  return {k: _pp_hi_param(v, context, settings)
          for k, v in prim.pp_params().items()}

def _pp_hi_param(v, context, settings):
  if isinstance(v, HiPrim):
    return _pp_hi_prim(v, context, settings)
  elif isinstance(v, stages.Traced):
    return v.jaxpr
  elif isinstance(v, core.AbstractValue):
    return pp.text(core.pp_aval(v, context))
  elif inspect.isfunction(v) or isinstance(v, partial):
    return pp.text(fun_name(v))
  else:
    return v  # core.pp_kv_pair handles jaxprs and everything else

# the jaxprs printed by the rule above, so that shared ones can be hoisted
def _call_hi_primitive_pp_subjaxprs(eqn):
  return _pp_hi_subjaxprs(eqn.params['_prim'])
core.pp_subjaxprs_rules[call_hi_primitive_p] = _call_hi_primitive_pp_subjaxprs

def _pp_hi_subjaxprs(prim):
  params = prim.pp_params()
  name = params.get('name') if isinstance(params.get('name'), str) else None
  for k, v in params.items():
    if isinstance(v, HiPrim):
      yield from _pp_hi_subjaxprs(v)
    elif isinstance(v, stages.Traced):
      yield name, v.jaxpr
    else:
      yield from ((name, j) for j in core.jaxprs_in_params({k: v}))

def _call_hi_primitive_batcher(axis_data, args_flat, dims_flat, _prim):
  args = tree_unflatten(_prim.in_tree, args_flat)
  dims = api.mirror_tree_map(lambda x: x, _prim.in_tree, dims_flat)
  ans, dims = _prim.batch(axis_data, args, dims)
  ans_flat = tree_leaves_checked(_prim.out_tree, ans)
  dims_flat = _tuptree_axes(dims, _prim.out_tree)
  return ans_flat, dims_flat
batching.fancy_primitive_batchers[call_hi_primitive_p] = _call_hi_primitive_batcher

# A `lin` or `vjp_fwd` rule may return (ans, res), (ans, res, nzs_out), or
# (ans, res, nzs_out, sres). When it returns structured residuals, the paired
# backward rule receives them explicitly: `linearized(res, sres, *tangents)`,
# and `vjp_bwd(res, sres, outgrad, *arg_accums)` (which must be overridden).
def _call_hi_primitive_linearize(is_vjp, nz_in_flat, *args_flat, _prim):
  zero_in = (not any(nz_in_flat) and
             not any(isinstance(typeof(x), AbstractRef) for x in args_flat))
  if zero_in and _prim.skip_linearization_on_zero_tangents:
    ans_flat = call_hi_primitive_p.bind(*args_flat, _prim=_prim)
    linearized = lambda _, __, *ts: [ad_util.p2tz(x) for x in ans_flat]
    return ans_flat, [False] * len(ans_flat), None, None, linearized
  args = tree_unflatten(_prim.in_tree, args_flat)
  nzs_in = api.mirror_tree_map(lambda x: x, _prim.in_tree, nz_in_flat)
  if is_vjp:
    ans, residuals, *rest = _prim.vjp_fwd(nzs_in, *args)
    linearized = partial(fake_linear_op, _prim, nz_in_flat)
  else:
    ans, residuals, *rest = _prim.lin(nzs_in, *args)
    linearized = partial(flatten_user_linearized, _prim)
  ans_flat = tree_leaves_checked(_prim.out_tree, ans)
  nzs_out = rest[0] if rest else not zero_in
  sres = rest[1] if len(rest) > 1 else None
  if (sres is not None and is_vjp and
      type(_prim).vjp_bwd is HiPrim.vjp_bwd):
    raise TypeError(
        f"{type(_prim).__name__} returned structured residuals from `vjp_fwd`, "
        "which requires overriding `vjp_bwd(res, sres, outgrad, *arg_accums)`")
  nzs_out_flat = api.tuptree_flags(
      nzs_out, _prim.out_tree, 'nzs_out',
      f'the nzs_out returned by {type(_prim).__name__}.'
      f'{"vjp_fwd" if is_vjp else "lin"}')
  linearized = partial(linearized, nzs_out_flat) if is_vjp else linearized
  return ans_flat, nzs_out_flat, residuals, sres, linearized
ad.primitive_linearizations[call_hi_primitive_p] = _call_hi_primitive_linearize
ad.linearize_on_zero_tangents.add(call_hi_primitive_p)

def _linearized_effects(prim, num_res, nz_in_flat):
  idx = {i: j for j, i in enumerate(
      (i for i, nz in enumerate(nz_in_flat) if nz), num_res)}
  return frozenset(e.replace(idx[e.input]) for e in prim.effects if
                   isinstance(e, effects.JaxprInputEffect) and e.input in idx)

def fake_linear_op(prim, nz_in_flat, nz_out_flat, rs, sres, *tangents):
  if not any(nz_out_flat) and not any(
      isinstance(e, effects.JaxprInputEffect) and nz_in_flat[e.input]
      and not pe.dceable_effects.contains(e) for e in prim.effects):
    return [ad_util.Zero(a.to_tangent_aval()) for a in prim.out_avals_flat]
  rs = rs if sres is None else (rs, sres)  # unpacked in the transpose rule
  residuals_flat, residuals_tree = tree_flatten(rs)
  residuals_flat = map(dtypes.canonicalize_value, residuals_flat)
  assert nz_in_flat == [not isinstance(t, ad_util.Zero) for t in tangents]
  nz_tangents = tree_leaves(tangents)
  out_nz = call_hi_primitive_linearized_p.bind(
      *residuals_flat, *nz_tangents, residuals_tree=residuals_tree, _prim=prim,
      nz_in_flat=tuple(nz_in_flat), nz_out_flat=tuple(nz_out_flat),
      has_sres=sres is not None)
  out_nz_iter = iter(out_nz)
  out = [next(out_nz_iter) if nz else ad_util.Zero(a.to_tangent_aval())
         for a, nz in zip(prim.out_avals_flat, nz_out_flat)]
  assert next(out_nz_iter, sentinel := object()) is sentinel
  return out

def flatten_user_linearized(prim, residuals, sres, *tangents_flat):
  tangents = tree_unflatten(prim.in_tree, tangents_flat)
  tangents_out = (prim.linearized(residuals, *tangents) if sres is None else
                  prim.linearized(residuals, sres, *tangents))
  flat_vals, treedef_actual = tracing_registry.flatten(
      tangents_out, lambda x: isinstance(x, ad_util.Zero))
  if treedef_actual != prim.out_tree:
    raise RuntimeError(
        f"tree mismatch during linearization of {prim=}."
        f" Expected: {prim.out_tree} got: {treedef_actual}"
    )
  return flat_vals

call_hi_primitive_linearized_p = core.Primitive("call_hi_primitive_linearized")
call_hi_primitive_linearized_p.multiple_results = True
call_hi_primitive_linearized_p.is_high = lambda *args, _prim, **_: True
@call_hi_primitive_linearized_p.def_effectful_abstract_eval
def _call_hi_primitive_linearized_abstract_eval(
    *_args, _prim, residuals_tree, nz_in_flat, nz_out_flat, has_sres):
  out_avals = [t.to_tangent_aval()
               for t, nz in zip(_prim.out_avals_flat, nz_out_flat) if nz]
  return out_avals, _linearized_effects(
      _prim, residuals_tree.num_leaves, nz_in_flat)

def _call_hi_primitive_linearized_transpose(
    cts_flat_, *args, _prim, residuals_tree, nz_in_flat, nz_out_flat, has_sres):
  residuals_flat, accums_flat = split_list(args, [residuals_tree.num_leaves])
  residuals = tree_unflatten(residuals_tree, residuals_flat)
  accums_flat_ = iter(accums_flat)
  accums_flat = [next(accums_flat_) if nz else ad.NullAccum(aval.to_ct_aval())
                 for aval, nz in zip(_prim.in_avals_flat, nz_in_flat)]
  assert next(accums_flat_, None) is None
  if (getattr(_prim, 'bwd_accums', None) is None and
      type(_prim).vjp_bwd in (HiPrim.vjp_bwd, CustomVJPTraced.vjp_bwd)):
    accums = api.mirror_tree_map(lambda x: x, _prim.in_tree, accums_flat)
  else:
    accums = tree_unflatten(_prim.in_tree, accums_flat)
  cts_flat_iter = iter(cts_flat_)
  cts_flat = [next(cts_flat_iter) if nz else ad_util.Zero(a.to_ct_aval())
              for a, nz in zip(_prim.out_avals_flat, nz_out_flat)]
  assert next(cts_flat_iter, sentinel := object()) is sentinel
  cts = tree_unflatten(_prim.out_tree, cts_flat)
  # A vjp_bwd rule may return a dict of pytrees to log out of the backward
  # pass (see VJP.with_logs), or None (the usual case) to log nothing.
  if has_sres:
    residuals, sres = residuals
    log = _prim.vjp_bwd(residuals, sres, cts, *accums)
  else:
    log = _prim.vjp_bwd(residuals, cts, *accums)
  if log is not None and type(log) is not dict:
    raise TypeError(
        f"{type(_prim).__name__}.vjp_bwd should return None or a dict of "
        f"backward-pass log entries, got {type(log).__name__}")
  return log
ad.fancy_transposes[call_hi_primitive_linearized_p] = _call_hi_primitive_linearized_transpose
ad.vjp_nodes.add(call_hi_primitive_linearized_p)

def _call_hi_primitive_linearized_prettyprint(eqn, context, settings):
  params = dict(nz_in_flat=eqn.params['nz_in_flat'],
                nz_out_flat=eqn.params['nz_out_flat'])
  if eqn.params['has_sres']:
    params['has_sres'] = True
  name = f"{type(eqn.params['_prim']).__name__}.linearized"
  return core._pp_eqn(eqn.replace(params=params), context, settings,
                      params=list(params), name=name)
core.pp_eqn_rules[call_hi_primitive_linearized_p] = _call_hi_primitive_linearized_prettyprint

def _call_hi_primitive_linearized_dce(used_outs, live_ins, eqn):
  if not any(used_outs) and not pe.has_effects(eqn, live_ins):
    return [False] * len(eqn.invars), None
  if all(used_outs):
    return [True] * len(eqn.invars), eqn
  used_iter = iter(used_outs)
  nz_out_flat = tuple(nz and next(used_iter) for nz in eqn.params['nz_out_flat'])
  assert next(used_iter, None) is None
  new_outvars = [v for v, u in zip(eqn.outvars, used_outs) if u]
  new_eqn = eqn.replace(outvars=new_outvars,
                        params=dict(eqn.params, nz_out_flat=nz_out_flat))
  return [True] * len(eqn.invars), new_eqn
pe.dce_rules[call_hi_primitive_linearized_p] = _call_hi_primitive_linearized_dce

def _call_hi_primitive_jvp(primals, tangents, *, _prim):
  primals = tree_unflatten(_prim.in_tree, primals)
  tangents = tree_unflatten(_prim.in_tree, tangents)
  out_primals, out_tangents = _prim.jvp(primals, tangents)
  out_primals_flat = tree_leaves_checked(_prim.out_tree, out_primals)
  out_tangents_flat = _prim.out_tree.flatten_up_to(out_tangents)
  return out_primals_flat, out_tangents_flat
ad.primitive_jvps[call_hi_primitive_p] = _call_hi_primitive_jvp

def _call_hi_primitive_transpose(cts_flat, *primals_flat, _prim):
  cts = tree_unflatten(_prim.out_tree, cts_flat)
  primals = tree_unflatten(_prim.in_tree, primals_flat)
  log = _prim.transpose(cts, *primals)  # a returned dict logs entries
  if log is not None and type(log) is not dict:
    raise TypeError(
        f"{type(_prim).__name__}.transpose should return None or a dict of "
        f"backward-pass log entries, got {type(log).__name__}")
  return log
ad.fancy_transposes[call_hi_primitive_p] = _call_hi_primitive_transpose

def _call_hi_primitive_dce(used_outs_flat, live_ins_flat, eqn):
  _prim = eqn.params['_prim']
  used_out = api.mirror_tree_map(lambda x: x, _prim.out_tree, used_outs_flat)
  live_in = api.mirror_tree_map(lambda x: x, _prim.in_tree, live_ins_flat)
  used_ins, produced_outs, new_prim = _prim.dce(used_out, live_in)
  if new_prim is None:
    if pe.has_effects(eqn, live_ins_flat):
      return [True] * len(eqn.invars), eqn
    return [False] * len(eqn.invars), None
  name = f'{type(_prim).__name__}.dce'
  used_ins_flat = api.tuptree_flags(
      used_ins, _prim.in_tree, 'used_ins',
      f'the first (used inputs) return value of {name}')
  produced_outs_flat = api.tuptree_flags(
      produced_outs, _prim.out_tree, 'produced_outs',
      f'the second (produced outputs) return value of {name}')
  if new_prim is _prim and all(used_ins_flat) and all(produced_outs_flat):
    return used_ins_flat, eqn
  new_invars = [x for x, u in zip(eqn.invars, used_ins_flat) if u]
  new_outvars = [v for v, u in zip(eqn.outvars, produced_outs_flat) if u]
  new_effs = core.resolve_input_effects(new_prim.effects, new_invars)
  new_eqn = eqn.replace(invars=new_invars, outvars=new_outvars,
                        params=dict(_prim=new_prim), effects=new_effs)
  return used_ins_flat, new_eqn
pe.dce_rules[call_hi_primitive_p] = _call_hi_primitive_dce

call_hi_primitive_linearized_p.to_lojax = ad.raise_custom_vjp_error_on_jvp
batching.fancy_primitive_batchers[call_hi_primitive_linearized_p] = ad.raise_custom_vjp_error_on_jvp

def _call_hi_primitive_remat(trace, *args_flat, _prim):
  args = tree_unflatten(_prim.in_tree, args_flat)
  out, res, rem_ = _prim.remat(trace, *args)
  def rem(res, *args_flat):
    args = tree_unflatten(_prim.in_tree, args_flat)
    out = rem_(res, *args)
    return tree_leaves_checked(_prim.out_tree, out)
  return tree_leaves_checked(_prim.out_tree, out), res, rem
remat.rules[call_hi_primitive_p] = _call_hi_primitive_remat


# === deriving lin and vjp rules from jvp and lin rules ===

class DerivedLinearization:
  """Residuals of `linearize_from_jvp`, closing over the linear map."""
  __slots__ = ['consts', 'apply']

  def __init__(self, consts, apply):
    self.consts = consts
    self.apply = apply

register_pytree_node(DerivedLinearization,
                     lambda res: ((res.consts,), res.apply),
                     lambda apply, children: DerivedLinearization(children[0], apply))

def _lin_from_jvp(self, nzs_in, *primals):
  """The `lin` half of the `linearize_from_jvp` pair."""
  primals_flat = tree_leaves_checked(self.in_tree, primals)
  nzs_in_flat = api.tuptree_flags(nzs_in, self.in_tree, 'nzs_in', 'lin nzs_in')

  def jvp_flat(primals_flat, tangents_flat):
    primals = tree_unflatten(self.in_tree, primals_flat)
    tangents = tree_unflatten(self.in_tree, tangents_flat)
    out_primals, out_tangents = self.jvp(primals, tangents)
    out_primals_flat = tree_leaves_checked(self.out_tree, out_primals)
    out_tangents_flat = self.out_tree.flatten_up_to(out_tangents)
    return out_primals_flat, out_tangents_flat

  dbg = debug_info('linearize_from_jvp', self.jvp, (primals, primals), {})
  out_primals_flat, nzs_out_flat, consts, _, linearized = ad.linearize_from_jvp(
      jvp_flat, True, nzs_in_flat, False, False, primals_flat, {},
      debug_info=dbg)
  out_primals = tree_unflatten(self.out_tree, out_primals_flat)
  nzs_out = api.mirror_tree_map(lambda x: x, self.out_tree, list(nzs_out_flat))
  return out_primals, DerivedLinearization(consts, linearized), nzs_out

def _linearized_from_jvp(self, residuals, *tangents):
  """The `linearized` half of the `linearize_from_jvp` pair."""
  tangents_flat = self.in_tree.flatten_up_to(tangents)
  out_tangents_flat = residuals.apply(residuals.consts, None, *tangents_flat)
  return tree_unflatten(self.out_tree, out_tangents_flat)

def jvp_from_lin(self, primals, tangents):
  if type(self).lin is _lin_from_jvp:
    raise TypeError(
        f"subclass {type(self)} can't set both `jvp = jvp_from_lin` and "
        "`lin, linearized = linearize_from_jvp`, since each would be defined "
        "in terms of the other")
  tangents_flat = self.in_tree.flatten_up_to(tangents)
  nzs_in = api.mirror_tree_map(
      lambda t: not isinstance(t, ad_util.Zero), self.in_tree, tangents_flat)
  out_primals, residuals, *rest = self.lin(nzs_in, *primals)
  out_tangents = (self.linearized(residuals, *tangents) if len(rest) < 2 else
                  self.linearized(residuals, rest[1], *tangents))
  return out_primals, out_tangents

def _vjp_fwd_from_jvp(self, nzs_in, *primals):
  """The `vjp_fwd` half of the `vjp_from_jvp` pair."""
  return self(*primals), (primals, nzs_in)

def _transpose_jvp(self, res, out_ct):
  """The `vjp_bwd_retval` half of the `vjp_from_jvp` pair."""
  primals, nzs_in = res
  nzs_flat = api.tuptree_flags(nzs_in, self.in_tree, 'nzs_in', 'vjp_fwd nzs_in')
  def tangent_map(*tangents_flat):
    return self.jvp(primals, tree_unflatten(self.in_tree, tangents_flat))[1]
  dummies = [a.to_tangent_aval() if nz else ad_util.a2tz(a)
             for a, nz in zip(self.in_avals_flat, nzs_flat)]
  in_cts_flat = api._linear_transpose(
      tangent_map, *dummies, instantiate=False)(out_ct)
  return api.mirror_tree_map(lambda x: x, self.in_tree, in_cts_flat)

def _vjp_fwd_from_lin(self, nzs_in, *primals):
  """The `vjp_fwd` half of the `vjp_from_lin` pair."""
  out, res, *rest = self.lin(nzs_in, *primals)
  return out, (res, Static(nzs_in)), *rest

def _transpose_linearized(self, residuals, out_ct):
  """The `vjp_bwd_retval` half of the `vjp_from_lin` pair."""
  res, nzs = residuals
  nzs_in = api.tuptree_flags(nzs.val, self.in_tree, 'nzs_in', 'vjp_fwd nzs_in')
  def tangent_map(*tangents_flat):
    return self.linearized(res, *tree_unflatten(self.in_tree, tangents_flat))
  dummies = [a.to_tangent_aval() if nz else ad_util.a2tz(a)
             for a, nz in zip(self.in_avals_flat, nzs_in)]
  in_cts_flat = api._linear_transpose(
      tangent_map, *dummies, instantiate=False)(out_ct)
  return api.mirror_tree_map(lambda x: x, self.in_tree, in_cts_flat)

class _LinearizeFromJVP(NamedTuple):
  lin: Callable
  linearized: Callable
  def __call__(self, *args, **kwargs):
    raise TypeError(
        "`linearize_from_jvp` is a pair of rules, not a single rule; unpack "
        "it in the class body: `lin, linearized = linearize_from_jvp`")

class _VJPFromJVP(NamedTuple):
  vjp_fwd: Callable
  vjp_bwd_retval: Callable
  def __call__(self, *args, **kwargs):
    raise TypeError(
        "`vjp_from_jvp` is a pair of rules, not a single rule; unpack it in "
        "the class body: `vjp_fwd, vjp_bwd_retval = vjp_from_jvp`")

class _VJPFromLin(NamedTuple):
  vjp_fwd: Callable
  vjp_bwd_retval: Callable
  def __call__(self, *args, **kwargs):
    raise TypeError(
        "`vjp_from_lin` is a pair of rules, not a single rule; unpack it in "
        "the class body: `vjp_fwd, vjp_bwd_retval = vjp_from_lin`")

linearize_from_jvp = _LinearizeFromJVP(_lin_from_jvp, _linearized_from_jvp)
vjp_from_jvp = _VJPFromJVP(_vjp_fwd_from_jvp, _transpose_jvp)
vjp_from_lin = _VJPFromLin(_vjp_fwd_from_lin, _transpose_linearized)


# Residuals cross the HiPrim boundary flat, never in user pytree nodes.
def _flatten_out_res(out, res):
  res_flat, res_tree = tracing_registry.flatten(res)
  return tracing_registry.flatten(out)[0], (res_flat, Static(res_tree))


class CustomVJPTraced(HiPrim):
  """Applications take ``(consts, fwd_consts, *args)``.

  The two leading arguments are synthetic, and both get zero cotangents:
  ``consts`` is the primal function's closure environment promoted to an
  argument (see ``Traced.with_consts_as_arg``), and ``fwd_consts`` is extra
  inputs consumed only by the fwd rule and ignored by the primal (ordinarily
  ``()``; the ``remat`` rule uses it to pass replay residuals to the helper
  primitive it builds). Any value a rule needs beyond the primal arguments
  must arrive through these slots as an explicit input, never by closure: the
  rules are re-invoked by transformations after the trace of application time
  is gone, so closed-over tracers go stale. The primal ``traced`` takes
  ``(consts, *args)``; ``drop_fwd_consts`` maps the application signature
  onto it.

  The rules take arguments structured like the application's, with flat leaves
  for the user's non-static arguments and internal symbolic zeros:
  ``fwd(nzs_in, *args)`` returns primal outputs and residuals, and
  ``bwd(res, out_ct)`` returns cotangents for ``args[2:]`` and a dict of logs
  (or None). ``custom_vjp3`` builds them from the user's rules with
  ``_custom_vjp_fwd`` and ``_custom_vjp_bwd``, and ``batch`` builds them by
  vmapping another application's rules. ``remat_rules`` is None, or
  ``(fwd, rem, bwd)`` from defremat, with ``fwd(*args)`` and
  ``rem(res, *args)``. ``bwd_accums`` is None, or for a rule from
  defvjp_with_accums, ``bwd_accums(res, out_ct, *arg_accums)``, which
  ``vjp_bwd`` calls with the caller's accumulators; ``batch`` drops it, and
  sets ``disallow_ref_accums`` so that ``vjp_bwd`` raises if given a RefAccum.
  """
  skip_linearization_on_zero_tangents = True  # run the primal, not the fwd rule
  traced: Any
  fwd: Any
  bwd: Any
  symbolic_zeros: Any
  opt_remat: bool
  with_logs: bool
  remat_rules: Any
  bwd_accums: Any
  generic_batching: bool
  disallow_ref_accums: bool

  @staticmethod
  def drop_fwd_consts(consts, fwd_consts, *args):
    del fwd_consts
    return (consts, *args)

  def __init__(self, traced, fwd, bwd, in_avals, sym_zeros, opt_remat,
               with_logs=False, remat_rules=None, bwd_accums=None,
               generic_batching=False, disallow_ref_accums=False):
    self.in_avals = in_avals
    self.out_aval = traced.out_avals
    n, k = (len(tracing_registry.flatten(a)[0]) for a in in_avals[:2])
    self.effects = (frozenset(
        e.replace(e.input + k) if isinstance(e, effects.JaxprInputEffect)
        and e.input >= n else e for e in traced.effects)
        if k else traced.effects)
    self.params = dict(traced=traced, fwd=fwd, bwd=bwd, symbolic_zeros=sym_zeros,
                       opt_remat=opt_remat, with_logs=with_logs,
                       remat_rules=remat_rules, bwd_accums=bwd_accums,
                       generic_batching=generic_batching,
                       disallow_ref_accums=disallow_ref_accums)
    super().__init__()

  def pp_params(self):
    params = dict(name=self.traced.fun_name, call_jaxpr=self.traced.jaxpr,
                  fwd=fun_name(self.fwd), bwd=fun_name(self.bwd),
                  symbolic_zeros=self.symbolic_zeros)
    if self.opt_remat: params['optimize_remat'] = True
    if self.with_logs: params['with_logs'] = True
    if self.bwd_accums is not None: params['with_accums'] = True
    if self.generic_batching: params['generic_batching'] = True
    return params

  def expand(self, *args):
    return self.traced(*self.drop_fwd_consts(*args))

  def physicalize_self(self, ctx):
    phys = lambda f: update_wrapper(lambda *args: ctx.physicalize(f)(*args), f)
    fwd = self.fwd
    new_fwd = update_wrapper(
        lambda nzs_in, *args: ctx.physicalize(partial(fwd, nzs_in))(*args), fwd)
    remat_rules = self.remat_rules and tuple(map(phys, self.remat_rules))
    return CustomVJPTraced(
        self.traced.physicalize(ctx), new_fwd, phys(self.bwd),
        tree_map(ctx.physicalize_aval, self.in_avals), self.symbolic_zeros,
        self.opt_remat, self.with_logs, remat_rules,
        generic_batching=self.generic_batching,
        disallow_ref_accums=self.disallow_ref_accums)

  def physicalize(self, ctx, *args):
    new_prim = self.physicalize_self(ctx)
    return call_hi_primitive_p.bind(*args, _prim=new_prim)

  def vjp_fwd(self, nzs_in, *args):
    if any(tree_leaves(nzs_in[0])):
      raise ad.CustomVJPException()
    return self.fwd(nzs_in, *args)

  lin = vjp_fwd

  def linearized(self, residuals, *tangents):
    tangents_flat, in_tree = tracing_registry.flatten(
        tangents, lambda x: isinstance(x, ad_util.Zero))
    assert in_tree == self.in_tree
    nz_in_flat = [not isinstance(t, ad_util.Zero) for t in tangents_flat]
    outs_flat = fake_linear_op(self, nz_in_flat, [True] * len(self.out_avals_flat),
                               residuals, None, *tangents_flat)
    return tree_unflatten(self.out_tree, outs_flat)

  def vjp_bwd(self, res, outgrad, /, *arg_accums):
    with source_info_util.extend_traceback(), source_info_util.TracebackScope():
      if self.bwd_accums is not None:
        return self.bwd_accums(res, outgrad, *arg_accums[2:])
      if self.disallow_ref_accums and any(
          isinstance(acc, ad.RefAccum) for acc in tree_leaves(arg_accums[2:])):
        raise batching.ref_accum_error(self.traced.fun_name)
      in_cts, logs = self.bwd(res, outgrad)
    _accum_args_grad(arg_accums[2:], in_cts)
    return logs

  def transpose(self, out_ct, *maybe_accums):
    _custom_vjp_call_transpose()

  def jvp(self, primals, tangents):
    zero = lambda x: isinstance(x, ad_util.Zero)
    nzs_in = api.mirror_tree_map(
        lambda t: not zero(t), self.in_tree,
        tracing_registry.flatten(tangents, zero)[0])
    if self.opt_remat:
      fwd_traced = api.jit(partial(self.vjp_fwd, nzs_in)).trace(*primals)
      primals_out, residuals = OptRemat(self, fwd_traced)(*primals)
    else:
      primals_out, residuals = self.vjp_fwd(nzs_in, *primals)
    return primals_out, self.linearized(residuals, *tangents)

  def batch(self, axis_data, args, dims):
    _, primal_in_tree = tracing_registry.flatten(self.drop_fwd_consts(*self.in_avals))
    traced, out_dims_flat = self.traced._batch(
        axis_data, _tuptree_axes(self.drop_fwd_consts(*dims), primal_in_tree))
    out_dims = api.mirror_tree_map(lambda x: x, self.out_tree, out_dims_flat)
    ct_dims = tuple(batching.sum_axis if d is None else d for d in dims[2:])
    take_first = self.generic_batching and None in out_dims_flat

    def vmap_fwd(f, in_dims, *args):
      out_axes = (_infer_shared(out_dims) if take_first else out_dims, batching.infer)
      with _explain_overbatched(lambda: _overbatched_rule_error(self, 'fwd rule')):
        (out, res), (out_dims_, res_dims) = vmap_rule(axis_data, f, in_dims, out_axes)(*args)
      if take_first:
        out = _take_first_example(out_dims, out_dims_, out)
      return out, (res, Static(res_dims))

    def vmap_bwd(bwd):
      def batched_bwd(res, out_ct):
        (res, res_dims), ct_in_dims, left_dims = res, out_dims, ct_dims
        if any(d is None and not isinstance(ct, ad_util.Zero) for d, ct in
               zip(out_dims_flat, self.out_tree.flatten_up_to(out_ct))):
          if self.generic_batching:
            out_ct, ct_in_dims = _pad_first_example(axis_data, out_dims, out_ct)
          else:
            left_dims = dims[2:]
        with _explain_overbatched(
            lambda: batching.shared_cotangent_error(self.traced.fun_name)):
          return vmap_rule(axis_data, bwd, (res_dims.val, ct_in_dims), (left_dims, 0),
                           sum_match=left_dims is ct_dims)(res, out_ct)
      return update_wrapper(batched_bwd, bwd)

    fwd = lambda nzs_in, *args: vmap_fwd(partial(self.fwd, nzs_in), dims, *args)
    remat_rules = None
    if self.remat_rules is not None:
      rfwd, rem, rbwd = self.remat_rules
      remat_rules = (
          update_wrapper(lambda *args: vmap_fwd(rfwd, dims, *args), rfwd),
          update_wrapper(lambda res, *args: vmap_fwd(
              rem, (res[1].val, *dims), res[0], *args), rem),
          vmap_bwd(rbwd))
    new_prim = CustomVJPTraced(
        traced, update_wrapper(fwd, self.fwd), vmap_bwd(self.bwd),
        unmap_avals(axis_data, self.in_avals, dims), self.symbolic_zeros,
        self.opt_remat, self.with_logs, remat_rules,
        generic_batching=self.generic_batching,
        disallow_ref_accums=(self.bwd_accums is not None or
                             self.disallow_ref_accums))
    return new_prim(*args), out_dims

  def check(self, *_):
    check_custom_effects(self.traced.jaxpr.effects, 'custom_vjp')

  def remat(self, trace, *args):  # type: ignore
    if not trace.custom_vjp_rules or (self.opt_remat and not self.remat_rules):
      return self(*args), (), lambda _, *args: self(*args)  # see https://github.com/jax-ml/jax/pull/38914
    # On the rem side we apply a helper custom_vjp with the same primal, whose
    # fwd rule computes the residuals for bwd from the values `res` saved here.
    bwd_accums = None
    if self.remat_rules:
      rfwd, rem, bwd = self.remat_rules
      out, res = rfwd(*args)
    else:
      # custom_vjp_rules=False so that custom_vjp applications inside fwd hit
      # the early return above rather than recursively tracing their fwds.
      nzs_in = api.mirror_tree_map(
          lambda _: True, self.in_tree, [True] * self.in_tree.num_leaves)
      fwd = partial(self.fwd, nzs_in)
      (out, _), rem_ = remat.remat_transform(trace.policy, fwd, *args,
                                             custom_vjp_rules=False)
      res, rem, bwd = tuple(rem_.args[0]), rem_.func, self.bwd
      bwd_accums = self.bwd_accums
    fwd2 = lambda _, consts, fc_res, *rest: rem(fc_res[1], consts, fc_res[0], *rest)
    in_avals = (self.in_avals[0],
                (self.in_avals[1], tree_map(typeof, res)),
                *self.in_avals[2:])
    helper = CustomVJPTraced(self.traced, fwd2, bwd, in_avals, False, False,
                             self.with_logs, bwd_accums=bwd_accums,
                             generic_batching=self.generic_batching,
                             disallow_ref_accums=self.disallow_ref_accums)
    return out, res, lambda res, consts, fc, *rest: helper(consts, (fc, res), *rest)

def _custom_vjp_fwd(traced, fwd, symbolic_zeros, args_ft):
  """A user's custom_vjp fwd rule, called like ``CustomVJPTraced.fwd``."""
  out_tree = traced.out_tree
  def rule(nzs_in, *args):
    args = tree_map(lambda x: core.stage_p.bind(x) if not isinstance(x, core.Array) and type(x) in core.literalable_types else x, args)
    args_ = args[2:]
    if symbolic_zeros:
      args_ = map(CustomVJPPrimal, args_, nzs_in[2:])
    out, res = fwd(*args_ft.update(args_).unflatten())
    if config.mutable_array_checks.value:
      _check_for_returned_refs(fwd, (out, res), "fwd", tree_leaves(args),
                               out_tree.num_leaves)
    path_leaves, tree = tracing_registry.flatten_with_path(out)
    if tree != out_tree:
      raise TypeError(_vjp_primal_fwd_tree_mismatch_err(fwd, traced, tree, out_tree))
    for (p, x), a in zip(path_leaves, traced.jaxpr.out_avals):
      _vjp_fwd_aval_mismatch_err(p, a, x)
    return _flatten_out_res(out, res)
  rule.__name__ = fun_name(fwd)
  return rule

def _bwd_out_ct(out_tree, out_ct, symbolic_zeros):
  inst = ad_util.replace_internal_symbolic_zeros if symbolic_zeros else ad_util.instantiate
  return tree_unflatten(out_tree, map(inst, out_ct))

def _custom_vjp_bwd_accums(traced, bwd, args_ft, symbolic_zeros):
  """A user's defvjp_with_accums bwd rule, called like ``CustomVJPTraced.vjp_bwd``."""
  static_args = tuple(x.val for x in args_ft.unpack() if isinstance(x, ft.FTStatic))
  def rule(res, out_ct, *arg_accums):
    logs = bwd(*static_args, tree_unflatten(res[1].val, res[0]),
               _bwd_out_ct(traced.out_tree, out_ct, symbolic_zeros),
               *[a.unflatten() for a in args_ft.update(arg_accums).unpack()
                 if not isinstance(a, ft.FTStatic)])
    if logs is not None and type(logs) is not dict:
      raise TypeError(
          f"Custom VJP bwd rule {bwd} was registered with defvjp_with_accums, "
          "and so must return None or a dict of backward-pass log entries, "
          f"but got {type(logs).__name__}.")
    return logs
  rule.__name__ = fun_name(bwd)
  return rule

def _custom_vjp_bwd(traced, bwd, in_avals, paths_ft, symbolic_zeros, with_logs,
                    bwd_accums=None):
  """A user's custom_vjp bwd rule, called like ``CustomVJPTraced.bwd``."""
  in_avals_flat = in_avals[2:]
  if bwd_accums is not None:
    def accums_rule(res, out_ct):
      accums = [ad.ValAccum(_ref_inner_aval(a).to_ct_aval()) for a in in_avals_flat]
      logs = bwd_accums(res, out_ct, *accums)
      return tuple(a.freeze() for a in accums), logs
    accums_rule.__name__ = fun_name(bwd)
    return accums_rule
  static_args = tuple(x.val for x in paths_ft.unpack() if isinstance(x, ft.FTStatic))
  dyn_tree = ft.pack(tuple(x for x in paths_ft.unpack()
                           if not isinstance(x, ft.FTStatic))).tree
  def rule(res, out_ct):
    in_cts = bwd(*static_args, tree_unflatten(res[1].val, res[0]),
                 _bwd_out_ct(traced.out_tree, out_ct, symbolic_zeros))
    logs = None
    if with_logs:
      if not (isinstance(in_cts, (list, tuple)) and len(in_cts) == 2):
        raise TypeError(
            f"Custom VJP bwd rule {bwd} was registered with "
            "defvjp_with_logs and so must produce a pair (in_cts, logs), "
            f"but got {in_cts}.")
      in_cts, logs = in_cts
      if logs is not None and type(logs) is not dict:
        raise TypeError(
            f"Custom VJP bwd rule {bwd} was registered with "
            "defvjp_with_logs, and so the second element of the pair it "
            "returns must be None or a dict of backward-pass log entries, "
            f"but got {type(logs).__name__}.")
    if isinstance(in_cts, list):
      in_cts = tuple(in_cts)
    if not isinstance(in_cts, tuple):
      raise TypeError(f"Custom VJP bwd rule {bwd} must produce a tuple "
                      f"but got {type(in_cts)}.")
    if len(in_cts) != len(dyn_tree.children()):
      raise ValueError(f"Custom VJP bwd rule {bwd} must produce a tuple "
                       "of length equal to the primal args tuple, but got "
                       f"length {len(in_cts)}")
    cts_flat, cts_tree = tracing_registry.flatten(in_cts, lambda x: x is None)
    try:
      in_cts = broadcast_flattened_prefix_with_treedef(cts_flat, cts_tree, dyn_tree)
    except ValueError as e:
      raise ValueError(f"Custom VJP bwd rule {bwd} output structure {cts_tree} "
                       f"isn't a prefix of the args' {dyn_tree}") from e
    in_cts = tuple(map(_replace_none, in_avals_flat, in_cts))
    for p, a, ct in zip(paths_ft, in_avals_flat, in_cts):
      _vjp_bwd_aval_mismatch_err(traced._fun_sourceinfo, p, a, ct)
    if symbolic_zeros:
      in_cts = tree_map(ad_util.replace_rule_output_symbolic_zeros, in_cts)
    return in_cts, logs
  rule.__name__ = fun_name(bwd)
  return rule


def _vjp_primal_fwd_tree_mismatch_err(fwd, traced, tree, out_tree):
  return (f"Custom VJP fwd rule {fun_name(fwd)} for function {traced.fun_name} "
          "must produce a pair (list or tuple of length two) where the first "
          "element represents the primal output "
          "(equal to the output of the custom_vjp-decorated function "
          f"{traced.fun_name}) and the "
          "second element represents residuals (i.e. values stored from the "
          "forward pass for use on the backward pass), but "
          f"instead the fwd rule output's first element had container/pytree "
          "structure:\n"
          f"""    {str(tree ).replace("'", "")}\n"""
          f"while the custom_vjp-decorated function {traced.fun_name} had output "
          "container/pytree structure:\n"
          f"""    {str(out_tree).replace("'", "")}.""")

def _vjp_fwd_aval_mismatch_err(path, primal_aval, fwd_val):
  if not core.typematch(ty := typeof(fwd_val), primal_aval):
    raise TypeError(f"at {keystr(path)}, got fwd output type {ty.str_short()} "
                    f"which doesn't match primal output type {primal_aval.str_short()}")

def _vjp_bwd_aval_mismatch_err(primal_sourceinfo, path, primal_aval, ct):
  if config.disable_bwd_checks.value:
    return
  if isinstance(ct, ad_util.Zero):
    return
  if isinstance(primal_aval, AbstractRef):
    primal_aval = primal_aval.inner_aval
  expected = primal_aval.to_ct_aval()
  ct_aval = ct.aval if isinstance(ct, ad_util.SymbolicZero) else typeof(ct)
  if (not core.typematch(expected, ct_aval) and
      not _temporary_dtype_exception(expected, ct_aval) and
      getattr(expected, 'dtype', None) is not dtypes.float0):
    result = f"at output{keystr(path)} " if path else ""
    msg = (f"Custom VJP bwd rule attached to {primal_sourceinfo} must produce an "
           "output with the same type as the args tuple of the primal function, "
           f"but {result}the bwd rule produced an output of type "
           f"{ct_aval.str_short()} corresponding to an input of type "
           f"{expected.str_short()}{core.aval_mismatch_extra(expected, ct_aval)}")
    if isinstance(ct, ad_util.SymbolicZero):
      msg += (". Consider just returning a None here instead of a SymbolicZero"
              " object.")
    raise ValueError(msg)

def _replace_none(primal_in_aval, maybe_ct):
  ct_aval = primal_in_aval.to_ct_aval()
  if maybe_ct is None or getattr(ct_aval, 'dtype', None) is dtypes.float0:
    return ad_util.Zero(ct_aval)
  else:
    return maybe_ct

class custom_vjp3:
  fwd: Callable | None = None
  bwd: Callable | None = None
  symz: bool = False
  opt_remat: bool = False
  with_logs: bool = False
  with_accums: bool = False
  remat_rules: tuple[Callable, Callable, Callable, bool] | None = None
  generic_batching: bool = False

  def __init__(self, f, nondiff_argnums=(), nondiff_argnames=()):
    self.static_argnums = _set_up_nondiff(f, nondiff_argnums, nondiff_argnames)
    update_wrapper(self, f)
    self.f = f

  def defvjp(self, fwd, bwd, *, symbolic_zeros=False, optimize_remat=False):
    self.fwd = fwd
    self.bwd = bwd
    self.symz = symbolic_zeros
    self.opt_remat = optimize_remat

  def defvjp_with_logs(self, fwd, bwd, *, symbolic_zeros=False,
                       optimize_remat=False):
    self.defvjp(fwd, bwd, symbolic_zeros=symbolic_zeros,
                optimize_remat=optimize_remat)
    self.with_logs = True

  def defvjp_with_accums(self, fwd, bwd, *, symbolic_zeros=False,
                         optimize_remat=False):
    self.defvjp(fwd, bwd, symbolic_zeros=symbolic_zeros,
                optimize_remat=optimize_remat)
    self.with_accums = True

  def defremat(self, fwd, rem, bwd):
    self.remat_rules = (fwd, rem, bwd, False)

  def defremat_with_logs(self, fwd, rem, bwd):
    self.remat_rules = (fwd, rem, bwd, True)

  def __call__(self, *args, **kwargs):
    if not (self.fwd and self.bwd) and not self.remat_rules:
      msg = (f"No VJP defined for custom_vjp function {self.f.__name__} using "
             "defvjp or defremat.")
      raise AttributeError(msg)

    args = resolve_kwargs(self.f, args, kwargs)
    if any(isinstance(l, core.Tracer) for i in self.static_argnums
           for l in tree_leaves(args[i])):
      raise UnexpectedTracerError("custom_vjp inputs marked with nondiff_argnums "
                                  "must be static, not Tracers")
    if core.trace_state_clean() and not any(isinstance(l, core.Tracer) for l in tree_leaves(args)):
      if config.mutable_array_checks.value:
        debug = debug_info("custom_vjp fun", self.f, args, {},
                           static_argnums=tuple(self.static_argnums))  # type: ignore
        _check_for_aliased_refs(self.f, tuple(self.static_argnums), debug, args)  # type: ignore
        out = self.f(*args)
        _check_for_returned_refs(self.f, out, 'primal', [], 0)
        return out
      return self.f(*args)
    if all(is_hashable(args[i]) for i in self.static_argnums):
      traced = api.jit(self.f, static_argnums=(*self.static_argnums,)).trace(*args)
    else:
      # jit requires hashable static_argnums values, but classic custom_vjp
      # accepted unhashable nondiff_argnums values, so close over them instead
      which_static = [i in self.static_argnums for i in range(len(args))]
      dyn_args, static_args = partition_list(which_static, args)
      f = dyn_args_fun(self.f, self.static_argnums,
                       tuple(map(WrapHashably, static_args)), len(args))
      traced = api.jit(f).trace(*dyn_args)
    if any(isinstance(eff, effects.ErrorEffect) for eff in traced.effects):
      raise NotImplementedError(
          "checkify effects (e.g. checkify.check) are not supported in"
          " custom_vjp-decorated primal functions under jax_custom_vjp3. Place"
          " the check outside the custom_vjp decorator, or in the fwd/bwd"
          " rules."
      )
    args_ft, _ = ft.flatten_static_argnums_argnames(args, {}, self.static_argnums, ()).unpack()
    # args_ft with the key paths of its leaves, for the rules and error messages
    paths_ft = args_ft.update(p for p, _ in tracing_registry.flatten_with_path(
        tuple(None if i in self.static_argnums else x for i, x in enumerate(args)))[0])
    consts, flat_traced = traced.with_consts_as_arg()
    fwd, bwd, with_logs = self.fwd, self.bwd, self.with_logs
    if fwd is None:
      assert self.remat_rules is not None  # checked above
      fwd, bwd, with_logs = _vjp_from_remat_rules(*self.remat_rules)
    in_avals = tree_map(typeof, (consts, (), *args_ft))
    remat_rules = None
    if self.remat_rules is not None:
      rfwd, rrem, rbwd, rlogs = self.remat_rules
      unwrap = lambda args: paths_ft.update(args[2:]).unflatten()
      remat_rules = (
          update_wrapper(lambda *args: _flatten_out_res(*rfwd(*unwrap(args))), rfwd),
          update_wrapper(lambda res, *args: _flatten_out_res(
              *rrem(tree_unflatten(res[1].val, res[0]), *unwrap(args))), rrem),
          _custom_vjp_bwd(traced, rbwd, in_avals, paths_ft, False, rlogs))
    bwd_accums = (_custom_vjp_bwd_accums(traced, bwd, paths_ft, self.symz)
                  if self.with_accums else None)
    prim = CustomVJPTraced(
        flat_traced, _custom_vjp_fwd(traced, fwd, self.symz, paths_ft),
        _custom_vjp_bwd(traced, bwd, in_avals, paths_ft, self.symz, with_logs, bwd_accums),
        in_avals, self.symz, self.opt_remat, with_logs, remat_rules, bwd_accums,
        generic_batching=self.generic_batching)
    return tree_unflatten(traced.out_tree, prim(consts, (), *args_ft))

def _vjp_from_remat_rules(remat_fwd, rem, bwd, with_logs):
  # Not under jax.remat, run rem right after fwd on the forward pass, saving what
  # bwd needs. (Running rem on the backward pass instead is what jax.remat does.)
  def fwd(*args):
    out, res = remat_fwd(*args)
    _, res2 = rem(res, *args)
    return out, res2
  return update_wrapper(fwd, remat_fwd), bwd, with_logs

class OptRemat(HiPrim):
  orig: CustomVJPTraced
  traced_fwd: Any

  def __init__(self, orig, traced_fwd):
    self.in_avals = orig.in_avals
    self.out_aval = traced_fwd.out_avals
    self.effects = traced_fwd.effects
    self.params = dict(orig=orig, traced_fwd=traced_fwd)
    super().__init__()

  def pp_params(self):
    return dict(name=self.orig.traced.fun_name, fwd_jaxpr=self.traced_fwd.jaxpr,
                bwd=fun_name(self.orig.bwd))

  def expand(self, *primals):
    return self.traced_fwd(*primals)

  def physicalize(self, ctx, *args):
    new_orig = self.orig.physicalize_self(ctx)
    new_traced_fwd = self.traced_fwd.physicalize(ctx)
    new_prim = OptRemat(new_orig, new_traced_fwd)
    return call_hi_primitive_p.bind(*args, _prim=new_prim)

  def dce(self, used_outs, live_ins):
    del live_ins
    used_primals, used_res = used_outs
    if any(tree_leaves(used_res)):
      return True, (True, True), self  # if any res used, no dce at all
    elif any(tree_leaves(used_primals)):
      return True, (True, False), self.orig  # if only primals used, undo AD
    else:
      return False, (False, False), None

  # TODO(mattjj): jvp and transpose? does anyone rely on them?


def _set_up_nondiff(f, argnums_, argnames) -> frozenset[int]:
  argnums = set(argnums_)
  if argnames:
    sig = inspect.signature(f)  # needed for static_argnames
    argnums |= set(infer_argnums_and_argnames(sig, None, argnames)[0])
  return frozenset(argnums)

@register_static
@dataclass(frozen=True, slots=True)
class Static:
  val: Any


class CustomJVPTraced(HiPrim):
  skip_linearization_on_zero_tangents = True  # run the primal, not the jvp rule
  traced: Any
  jvp_rule: Any  # named to avoid shadowing the jvp method via params
  symbolic_zeros: Any

  def __init__(self, traced, jvp_rule, in_avals, sym_zeros):
    self.in_avals = in_avals
    self.out_aval = traced.out_avals
    self.effects = traced.effects
    self.params = dict(traced=traced, jvp_rule=jvp_rule, symbolic_zeros=sym_zeros)
    super().__init__()

  def pp_params(self):
    return dict(name=self.traced.fun_name, call_jaxpr=self.traced.jaxpr,
                jvp=fun_name(self.jvp_rule), symbolic_zeros=self.symbolic_zeros)

  def expand(self, *args):
    return self.traced(*args)

  def physicalize(self, ctx, *args):
    jvp_rule = self.jvp_rule
    new_jvp_rule = update_wrapper(
        lambda *args: ctx.physicalize(jvp_rule)(*args), jvp_rule)
    new_prim = CustomJVPTraced(
        self.traced.physicalize(ctx), new_jvp_rule,
        tree_map(ctx.physicalize_aval, self.in_avals), self.symbolic_zeros)
    return call_hi_primitive_p.bind(*args, _prim=new_prim)

  def jvp(self, primals, tangents):
    return self.jvp_rule(primals, tangents)

  lin, linearized = linearize_from_jvp
  vjp_fwd, vjp_bwd_retval = vjp_from_lin

  def transpose(self, out_ct, *args):
    # The application must be linear in the accumulated args
    args_flat = tree_leaves_checked(self.in_tree, args)
    is_lin = [isinstance(x, ad.GradAccum) for x in args_flat]
    vals = [x for x, l in zip(args_flat, is_lin) if not l]

    def lin_map(*lin_flat):
      full = merge_lists(is_lin, vals, list(lin_flat))
      return self.expand(*tree_unflatten(self.in_tree, full))

    dummies = [a for a, l in zip(self.in_avals_flat, is_lin) if l]
    cts = iter(api._linear_transpose(
        lin_map, *dummies, instantiate=False)(out_ct))
    for x in args_flat:
      if isinstance(x, ad.GradAccum): x.accum(next(cts))
    assert next(cts, None) is None

  def batch(self, axis_data, args, dims):
    traced, out_dims_flat = self.traced._batch(
        axis_data, _tuptree_axes(dims, self.in_tree))
    out_dims = api.mirror_tree_map(lambda x: x, self.out_tree, out_dims_flat)
    jvp = vmap_rule(axis_data, self.jvp_rule, (dims, dims), (out_dims, out_dims))
    def jvp_rule(primals, tangents):
      with _explain_overbatched(lambda: _overbatched_rule_error(self, 'jvp rule')):
        return jvp(primals, tangents)
    new_prim = CustomJVPTraced(
        traced, update_wrapper(jvp_rule, self.jvp_rule),
        unmap_avals(axis_data, self.in_avals, dims), self.symbolic_zeros)
    return new_prim(*args), out_dims

  def check(self, *_):
    check_custom_effects(self.traced.jaxpr.effects, 'custom_jvp')

def _custom_jvp_rule(traced, jvp_fun, symbolic_zeros, static_argnums, args_ft):
  """A user's custom_jvp rule, called like ``CustomJVPTraced.jvp_rule``."""
  out_avals_flat, out_tree = traced.jaxpr.out_avals, traced.out_tree
  primal_name, jvp_name = traced.fun_name, getattr(jvp_fun, '__name__', str(jvp_fun))
  inst = (ad_util.replace_internal_symbolic_zeros if symbolic_zeros
          else ad_util.instantiate)
  def rule(primals, tangents):
    primals = args_ft.update(primals[1:]).unpack()
    tangents = args_ft.update(tangents[1:]).unpack()
    static_args = tuple(x.unflatten() for i, x in enumerate(primals) if i in static_argnums)
    primals_ = tuple(x.unflatten() for i, x in enumerate(primals) if i not in static_argnums)
    tangents_ = tuple(t.map(inst).unflatten() for i, t in enumerate(tangents)
                      if i not in static_argnums)
    pair_out = jvp_fun(*static_args, primals_, tangents_)
    if not isinstance(pair_out, (list, tuple)) or len(pair_out) != 2:
      raise TypeError(
          f"Custom JVP rule {jvp_name} for function {primal_name} "
          "must produce a pair (list or tuple of length two) representing "
          f"primal and tangent outputs, but got {pair_out}.")
    out, out_tangent = pair_out
    if (tree := tracing_registry.flatten(out)[1]) != out_tree:
      raise TypeError(_jvp_primal_tree_mismatch_err(
          primal_name, jvp_name, out_tree, out_avals_flat, out))
    _jvp_check_primal_avals(primal_name, jvp_name, out_tree, out_avals_flat, out)
    zero_ = lambda x: isinstance(x, (ad_util.Zero, ad_util.SymbolicZero))
    if (tree := tracing_registry.flatten(out_tangent, zero_)[1]) != out_tree:
      raise TypeError(
          f"Custom JVP rule {jvp_name} for function {primal_name} "
          "must produce primal and tangent outputs with equal container "
          f"(pytree) structures, but got {out_tree} and {tree} "
          "respectively.")
    _jvp_check_tangent_avals(out_tree, out, out_tangent)
    out_tangent = tree_map(ad_util.replace_rule_output_symbolic_zeros,
                           out_tangent, is_leaf=zero_)
    return out_tree.flatten_up_to(out), out_tree.flatten_up_to(out_tangent)
  rule.__name__ = fun_name(jvp_fun)
  return rule

def _jvp_primal_tree_mismatch_err(primal_name, jvp_name, out_tree, out_avals_flat, out):
  flat, tree = tracing_registry.flatten(out)
  ty_tree = tree_unflatten(tree, [typeof(x).str_short() for x in flat])
  ty_tree_ = tree_unflatten(out_tree,
                            [a.str_short() for a in out_avals_flat])
  return (f"Custom JVP rule {jvp_name} for function {primal_name} "
          "must produce a pair (list or tuple of length two) "
          "where the first element represents the primal output "
          "(equal in value to the output of the custom_jvp-decorated function "
          f"{primal_name}, "
          "and in particular of the same container/pytree structure), but "
          "instead the JVP rule output's first element had container/pytree "
          "structure:\n"
          f"""    {str(ty_tree ).replace("'", "")}\n"""
          f"while the custom_jvp-decorated function {primal_name} "
          "had output container/pytree structure:\n"
          f"""    {str(ty_tree_).replace("'", "")}.""")

def _jvp_check_primal_avals(primal_name, jvp_name, out_tree, out_avals_flat, out):
  out_flat = tree_leaves_checked(out_tree, out)
  avals = [typeof(x) for x in out_flat]
  if not all(map(core.typematch, avals, out_avals_flat)):
    ty_tree = tree_unflatten(out_tree, [a.str_short() for a in avals])
    ty_tree_ = tree_unflatten(out_tree,
                              [a.str_short() for a in out_avals_flat])
    raise TypeError(
        f"Custom JVP rule {jvp_name} for function {primal_name} "
        "must produce a pair (list or tuple of length two) "
        "where the first element represents the primal output "
        "(equal in value to the output of the custom_jvp-decorated function "
        f"{primal_name}, "
        "and in particular with leaves of the same shape/dtype), but "
        "instead the JVP rule output's first element had shapes/dtypes of:\n"
        f"""    {str(ty_tree ).replace("'", "")}\n"""
        f"while the custom_jvp-decorated function {primal_name} "
        "had output shapes/dtypes of:\n"
        f"""    {str(ty_tree_).replace("'", "")}""")

def _jvp_check_tangent_avals(out_tree, out, out_tangent):
  strip = lambda a: a.strip_weak_type() if hasattr(a, 'strip_weak_type') else a
  out_flat = tree_leaves_checked(out_tree, out)
  tangents_flat = out_tree.flatten_up_to(out_tangent)
  primal_avals_out = [strip(typeof(x)) for x in out_flat]
  expected_tangent_avals_out = [a.to_tangent_aval() for a in primal_avals_out]
  tangent_avals_out = [
      strip(t.aval) if isinstance(t, (ad_util.Zero, ad_util.SymbolicZero))
      else strip(typeof(t)) for t in tangents_flat]
  if not all(map(core.typematch, expected_tangent_avals_out, tangent_avals_out)):
    if len(expected_tangent_avals_out) == 1:
      (av_p,), (av_et,), (av_t,) = (primal_avals_out,
                                    expected_tangent_avals_out,
                                    tangent_avals_out)
      msg = ("Custom JVP rule must produce primal and tangent outputs with "
             "corresponding shapes and dtypes. "
             "Expected {} (tangent type of {}) but got {}.")
      raise TypeError(msg.format(av_et.str_short(), av_p.str_short(),
                                 av_t.str_short()))
    else:
      disagreements = "\n".join(
          f"  primal {av_p.str_short()} with tangent {av_t.str_short()}, "
          f"expecting tangent {av_et}"
          for av_p, av_et, av_t in zip(primal_avals_out,
                                       expected_tangent_avals_out,
                                       tangent_avals_out)
          if not core.typematch(av_et, av_t))
      raise TypeError(
          "Custom JVP rule must produce primal and tangent outputs with "
          f"corresponding shapes and dtypes, but got:\n{disagreements}")


class custom_jvp3:
  jvp_fun: Callable | None = None
  symz: bool = False

  def __init__(self, f, nondiff_argnums=(), nondiff_argnames=()):
    self.static_argnums = _set_up_nondiff(f, nondiff_argnums, nondiff_argnames)
    update_wrapper(self, f)
    self.f = f

  def defjvp(self, jvp, symbolic_zeros=False):
    self.jvp_fun = jvp
    self.symz = symbolic_zeros
    return jvp

  def defjvps(self, *jvps):
    if self.static_argnums:
      raise TypeError("Can't use ``defjvps`` with ``nondiff_argnums``.")
    def jvp(primals, tangents):
      primal_out = self(*primals)
      zeros = tree_map(ad_util.p2tz, primal_out)
      all_tangents_out = [j(t, primal_out, *primals) if j else zeros
                          for t, j in zip(tangents, jvps)]
      sum_tangents = lambda _, x, *xs: reduce(ad.add_tangents, xs, x)
      tangent_out = tree_map(sum_tangents, primal_out, *all_tangents_out)
      return primal_out, tangent_out
    self.defjvp(jvp)

  def __call__(self, *args, **kwargs):
    if not self.jvp_fun:
      msg = (f"No JVP defined for custom_jvp function {self.f.__name__} "
             "using defjvp.")
      raise AttributeError(msg)

    try:
      args = resolve_kwargs(self.f, args, kwargs)
    except TypeError as e:
      raise TypeError(
          "The input arguments to the custom_jvp-decorated function "
          f"{self.f.__name__} could not be resolved to positional-only "
          f"arguments. Binding failed with the error:\n{e}") from e
    if self.static_argnums:
      args = tuple(_stop_gradient(x) if i in self.static_argnums else x
                   for i, x in enumerate(args))
    static_argnums = frozenset(
        i for i in self.static_argnums if not isinstance(args[i], core.Tracer))
    if all(is_hashable(args[i]) for i in static_argnums):
      traced = api.jit(self.f, static_argnums=(*static_argnums,)).trace(*args)
    else:
      # jit requires hashable static_argnums values, but classic custom_jvp
      # accepted unhashable nondiff_argnums values, so close over them instead
      which_static = [i in static_argnums for i in range(len(args))]
      dyn_args, static_args = partition_list(which_static, args)
      f = dyn_args_fun(self.f, static_argnums,
                       tuple(map(WrapHashably, static_args)), len(args))
      traced = api.jit(f).trace(*dyn_args)
    args_ft, _ = ft.flatten_static_argnums_argnames(args, {}, static_argnums, ()).unpack()
    consts, flat_traced = traced.with_consts_as_arg()
    in_avals = tree_map(typeof, (consts, *args_ft))
    jvp_rule = _custom_jvp_rule(traced, self.jvp_fun, self.symz, self.static_argnums,
                                args_ft.void())
    prim = CustomJVPTraced(flat_traced, jvp_rule, in_avals, self.symz)
    return tree_unflatten(traced.out_tree, prim(consts, *args_ft))


class MappingSpec: pass
class HiPspec:
  def to_lo(self) -> tuple[PartitionSpec, ...]:
    _must_override(self, "to_lo", "shard_map")
  def from_lo(self, lo_specs: Sequence[PartitionSpec]) -> HiPspec:
    _must_override(self, "from_lo", "explicit_axes / auto_axes")
  def to_tangent_spec(self) -> HiPspec:
    _must_override(self, "to_tangent_spec", "autodiff through shard_map")
  def to_ct_spec(self) -> HiPspec:
    _must_override(self, "to_ct_spec", "autodiff through shard_map")
  # TODO(yashkatariya): Define a way to strip away auto/manual axes on HiPspec
  # for full generality instead of doing `to_lo -> strip -> from_lo`.
  # Look at strip_auto_manual_mesh_axes on NamedSharding as an API to expose.
