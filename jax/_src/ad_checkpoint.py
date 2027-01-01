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
from functools import partial
import logging
from typing import Any
import types

import numpy as np

from jax._src import ad_util
from jax._src import api
from jax._src import config
from jax._src import core
from jax._src import dtypes
from jax._src import effects
from jax._src import source_info_util
from jax._src import traceback_util
from jax._src import api_util
from jax._src.interpreters import ad
from jax._src.interpreters import batching
from jax._src.interpreters import mlir
from jax._src.interpreters import partial_eval as pe
from jax._src.interpreters import pxla
from jax._src.interpreters.remat import remat_transform, reduce_precision as remat_reduce_precision
from jax._src.hijax import HiPrim, call_hi_primitive_p, Static
from jax._src.lax import lax as lax_internal
from jax._src.lax import convolution as lax_convolution
from jax._src.state import discharge
from jax._src.state.types import AbstractRef, AccumEffect, RefEffect, WriteEffect
from jax._src.traceback_util import api_boundary
from jax._src import flattree as ft
from jax._src.tree_util import (
    PyTreeDef, tree_flatten, tree_unflatten, tree_structure, broadcast_prefix,
    tree_map, tree_leaves, tree_leaves_checked, Partial, tracing_registry)
from jax._src.util import (unzip2, wraps, split_list, partition_list, safe_map,
                           safe_zip, merge_lists, subs_list, weakref_lru_cache)
from jax._src.core import typeof

source_info_util.register_exclusion(__file__)
traceback_util.register_exclusion(__file__)

map = safe_map
zip = safe_zip
def identity(x): return x

logger = logging.getLogger(__name__)

### Policies

def everything_saveable(*_, **__) -> bool:
  """The default strategy, as if ``jax.checkpoint`` were not being used at all.

  This is the effective policy without any use of jax.remat."""
  return True

def nothing_saveable(*_, **__) -> bool:
  """Rematerialize everything, as if a custom policy were not being used at all.

  This is the effective policy when using jax.remat without explicit policy."""
  return False

def dots_saveable(prim, *_, **__) -> bool:
  return (prim in {lax_internal.dot_general_p,
                   lax_convolution.conv_general_dilated_p} or
          prim.name == "scaled_matmul_wrapper")  # avoid cudnn import
checkpoint_dots = dots_saveable

def dots_with_no_batch_dims_saveable(prim, *args, **params) -> bool:
  """This is a useful heuristic for transformers."""
  if prim is lax_internal.dot_general_p:
    (_, _), (lhs_b, rhs_b) = params['dimension_numbers']
    if not lhs_b and not rhs_b:
      return True

  if prim.name == "scaled_matmul_wrapper":  # avoid cudnn import
    return args[0].shape[0] == 1

  return False

def offload_dot_with_no_batch_dims(offload_src, offload_dst):
  """Same as ``dots_with_no_batch_dims_saveable``, but offload to CPU memory
  instead of recomputing.

  This is a useful heuristic for transformers."""
  def policy(prim, *_, **params):
    if prim is lax_internal.dot_general_p:
      (_, _), (lhs_b, rhs_b) = params['dimension_numbers']
      if not lhs_b and not rhs_b:
        return pe.Offloadable(src=offload_src, dst=offload_dst)
    return pe.Recompute
  return policy


name_p = core.Primitive('name')


# TODO TODO this policy probably just doesn't work, split off this change
def save_anything_except_these_names(*names_not_to_save):
  """Save any values (not just named ones) excluding the names given."""
  return lambda *_, **__: True

def save_any_names_but_these(*names_not_to_save):
  """Save only named values, i.e. any outputs of `checkpoint_name`, excluding
  the names given."""
  names_not_to_save = frozenset(names_not_to_save)
  def policy(prim, *_, **params):
    if prim is name_p:
      return params['name'] not in names_not_to_save
    return False  # only allow saving named values
  return policy

def save_only_these_names(*names_which_can_be_saved):
  """Save only named values, and only among the names given."""
  names_which_can_be_saved = set(names_which_can_be_saved)
  def policy(prim, *_, **params):
    if prim is name_p:
      return params['name'] in names_which_can_be_saved
    return False  # not saveable unless it's in the allow-list
  return policy

def save_and_offload_only_these_names(
    *, names_which_can_be_saved, names_which_can_be_offloaded,
    offload_src, offload_dst):
  """Same as ``save_only_these_names``, but offload to CPU memory instead of
  recomputing."""
  names_which_can_be_saved = set(names_which_can_be_saved)
  names_which_can_be_offloaded = set(names_which_can_be_offloaded)
  intersection = names_which_can_be_saved.intersection(names_which_can_be_offloaded)
  if intersection:
    raise ValueError(
        "The names should be exclusive and should not intersect in"
        " `names_which_can_be_saved` and `names_which_can_be_offloaded`. Got"
        f" names_which_can_be_saved={names_which_can_be_saved},"
        f" names_which_can_be_offloaded={names_which_can_be_offloaded} and"
        f" the intersection={intersection}")
  def policy(prim, *_, **params):
    if prim is name_p and params['name'] in names_which_can_be_saved:
      return pe.Saveable
    if prim is name_p and params['name'] in names_which_can_be_offloaded:
      return pe.Offloadable(src=offload_src, dst=offload_dst)
    return pe.Recompute  # not saveable unless it's in the allow-list
  return policy


def save_from_both_policies(policy_1, policy_2):
  """Logical OR of the given policies.

  A residual is saveable iff it is saveable according to either policy."""
  if policy_1 is everything_saveable or policy_2 is everything_saveable:
    return everything_saveable
  if policy_1 is nothing_saveable:
    return policy_2
  if policy_2 is nothing_saveable:
    return policy_1
  def policy(prim, *args, **params):
    out1 = policy_1(prim, *args, **params)
    out2 = policy_2(prim, *args, **params)
    if not (isinstance(out1, bool) and isinstance(out2, bool)):
      raise ValueError(
          "The return value of the policies should be a boolean. Got:"
          f" {out1} and {out2}. Please write a custom policy function directly,"
          " rather than using this helper function.")
    return out1 or out2
  return policy


# Please update the file docs/gradient-checkpointing.md with any new
# policies to keep the doc in sync.
checkpoint_policies = types.SimpleNamespace(
    everything_saveable=everything_saveable,
    nothing_saveable=nothing_saveable,
    dots_saveable=dots_saveable,
    checkpoint_dots=dots_saveable,
    dots_with_no_batch_dims_saveable=dots_with_no_batch_dims_saveable,
    checkpoint_dots_with_no_batch_dims=dots_with_no_batch_dims_saveable,
    offload_dot_with_no_batch_dims=offload_dot_with_no_batch_dims,
    save_anything_except_these_names=save_anything_except_these_names,
    save_any_names_but_these=save_any_names_but_these,
    save_only_these_names=save_only_these_names,
    save_from_both_policies=save_from_both_policies,
    save_and_offload_only_these_names=save_and_offload_only_these_names)


def _static_argnums(f, argnums, argnames) -> tuple[int, ...]:
  argnums = set(argnums)
  if argnames:
    sig = api_util.fun_signature(f)
    if sig is not None:
      inferred, _ = api_util.infer_argnums_and_argnames(sig, None, argnames)
      argnums |= set(inferred)
  return tuple(argnums)


### Main API

@partial(api_boundary, repro_api_name="jax.checkpoint")
def checkpoint(fun: Callable, *, prevent_cse: bool | Sequence[bool] = True,
               policy: Callable[..., bool] | None = None,
               static_argnums: int | tuple[int, ...] = (),
               static_argnames: str | Iterable[str] = ()) -> Callable:
  """Make ``fun`` recompute internal linearization points when differentiated.

  The :func:`jax.checkpoint` decorator, aliased to :func:`jax.remat`, provides a
  way to trade off computation time and memory cost in the context of automatic
  differentiation, especially with reverse-mode autodiff like :func:`jax.grad`
  and :func:`jax.vjp` but also with :func:`jax.linearize`.

  When differentiating a function in reverse-mode, by default all the
  linearization points (e.g. inputs to elementwise nonlinear primitive
  operations) are stored when evaluating the forward pass so that they can be
  reused on the backward pass. This evaluation strategy can lead to a high
  memory cost, or even to poor performance on hardware accelerators where memory
  access is much more expensive than FLOPs.

  An alternative evaluation strategy is for some of the linearization points to
  be recomputed (i.e. rematerialized) rather than stored. This approach can
  reduce memory usage at the cost of increased computation.

  This function decorator produces a new version of ``fun`` which follows
  the rematerialization strategy rather than the default store-everything
  strategy. That is, it returns a new version of ``fun`` which, when
  differentiated, doesn't store any of its intermediate linearization points.
  Instead, these linearization points are recomputed from the function's saved
  inputs.

  See the examples below.

  Args:
    fun: Function for which the autodiff evaluation strategy is to be changed
      from the default of storing all intermediate linearization points to
      recomputing them. Its arguments and return value should be arrays,
      scalars, or (nested) standard Python containers (tuple/list/dict) thereof.
    prevent_cse: Optional, boolean keyword-only argument indicating whether to
      prevent common subexpression elimination (CSE) optimizations in the HLO
      generated from differentiation. This CSE prevention has costs because it
      can foil other optimizations, and because it can incur high overheads on
      some backends, especially GPU. The default is True because otherwise,
      under a :func:`~jax.jit` or :func:`~jax.pmap`, CSE can defeat the purpose
      of this decorator.
      But in some settings, like when used inside a :func:`~jax.lax.scan`, this
      CSE prevention mechanism is unnecessary, in which case ``prevent_cse`` can
      be set to False.
      ``prevent_cse`` may also be a pytree prefix of the arguments with bool
      leaves — or equivalently a tuple-tree prefix (bools and tuples only,
      with tuples matched against argument containers by their number of
      children) — selecting which arguments' saved values to pin. Computed
      (policy-saved) residuals are always pinned when any prevention is on.
      Under ``jax_remat3``, cotangents are likewise pinned unless the
      ``jax_remat_barrier_no_cotangents`` upgrade flag is enabled.
    static_argnums: Optional, int or sequence of ints, a keyword-only argument
      indicating which argument values on which to specialize for tracing and
      caching purposes. Specifying arguments as static can avoid
      ConcretizationTypeErrors when tracing, but at the cost of more retracing
      overheads. See the example below.
    policy: Optional, callable keyword-only argument. It should be one of the
      attributes of ``jax.checkpoint_policies``. The callable takes as input a
      type-level specification of a first-order primitive application and
      returns a boolean indicating whether the corresponding output value(s) can
      be saved as residuals (or instead must be recomputed in the (co)tangent
      computation if needed).

  Returns:
    A function (callable) with the same input/output behavior as ``fun`` but
    which, when differentiated using e.g. :func:`jax.grad`, :func:`jax.vjp`, or
    :func:`jax.linearize`, recomputes rather than stores intermediate
    linearization points, thus potentially saving memory at the cost of extra
    computation.

  Here is a simple example:

  >>> import jax
  >>> import jax.numpy as jnp

  >>> @jax.checkpoint
  ... def g(x):
  ...   y = jnp.sin(x)
  ...   z = jnp.sin(y)
  ...   return z
  ...
  >>> jax.value_and_grad(g)(2.0)
  (Array(0.78907233, dtype=float32, weak_type=True), Array(-0.2556391, dtype=float32, weak_type=True))

  Here, the same value is produced whether or not the :func:`jax.checkpoint`
  decorator is present. When the decorator is not present, the values
  ``jnp.cos(2.0)`` and ``jnp.cos(jnp.sin(2.0))`` are computed on the forward
  pass and are stored for use in the backward pass, because they are needed
  on the backward pass and depend only on the primal inputs. When using
  :func:`jax.checkpoint`, the forward pass will compute only the primal outputs
  and only the primal inputs (``2.0``) will be stored for the backward pass.
  At that time, the value ``jnp.sin(2.0)`` is recomputed, along with the values
  ``jnp.cos(2.0)`` and ``jnp.cos(jnp.sin(2.0))``.

  While :func:`jax.checkpoint` controls what values are stored from the
  forward-pass to be used on the backward pass, the total amount of memory
  required to evaluate a function or its VJP depends on many additional internal
  details of that function. Those details include which numerical primitives are
  used, how they're composed, where jit and control flow primitives like scan
  are used, and other factors.

  The :func:`jax.checkpoint` decorator can be applied recursively to express
  sophisticated autodiff rematerialization strategies. For example:

  >>> def recursive_checkpoint(funs):
  ...   if len(funs) == 1:
  ...     return funs[0]
  ...   elif len(funs) == 2:
  ...     f1, f2 = funs
  ...     return lambda x: f1(f2(x))
  ...   else:
  ...     f1 = recursive_checkpoint(funs[:len(funs)//2])
  ...     f2 = recursive_checkpoint(funs[len(funs)//2:])
  ...     return lambda x: f1(jax.checkpoint(f2)(x))
  ...

  If ``fun`` involves Python control flow that depends on argument values,
  it may be necessary to use the ``static_argnums`` parameter. For example,
  consider a boolean flag argument::

    from functools import partial

    @partial(jax.checkpoint, static_argnums=(1,))
    def foo(x, is_training):
      if is_training:
        ...
      else:
        ...

  Here, the use of ``static_argnums`` allows the ``if`` statement's condition
  to depends on the value of ``is_training``. The cost to using
  ``static_argnums`` is that it introduces re-tracing overheads across calls:
  in the example, ``foo`` is re-traced every time it is called with a new value
  of ``is_training``. In some situations, ``jax.ensure_compile_time_eval``
  is needed as well::

    @partial(jax.checkpoint, static_argnums=(1,))
    def foo(x, y):
      with jax.ensure_compile_time_eval():
        y_pos = y > 0
      if y_pos:
        ...
      else:
        ...

  As an alternative to using ``static_argnums`` (and
  ``jax.ensure_compile_time_eval``), it may be easier to compute some values
  outside the :func:`jax.checkpoint`-decorated function and then close over them.
  """
  if isinstance(static_argnums, int):
    static_argnums = static_argnums,
  if isinstance(prevent_cse, Sequence):
    prevent_cse = tuple(prevent_cse)
  if not isinstance(prevent_cse, (tuple, bool)):
    raise TypeError("prevent_cse must be a bool or tuple of bools, got "
                    f"{type(prevent_cse)=}")
  static_argnums = api_util._ensure_index_tuple(static_argnums)
  static_argnames = api_util._ensure_str_tuple(static_argnames)
  sig = api_util.fun_signature(fun)
  if static_argnames:
    static_argnums = _static_argnums(fun, static_argnums, static_argnames)

  @wraps(fun)
  @api_boundary
  def fun_remat(*args, **kwargs):
    if sig is not None and (kwargs or (static_argnums and any(
        d >= len(args) or d < -len(args) for d in static_argnums))):
      try:
        ba = sig.bind(*args, **kwargs)
        ba.apply_defaults()
        args, kwargs = ba.args, dict(ba.kwargs)
      except (TypeError, ValueError):
        pass
    if config.remat3.value:
      return remat3(fun, policy=None if policy is nothing_saveable else policy,
                    static_argnums=static_argnums,
                    static_argnames=static_argnames,
                    prevent_cse=prevent_cse)(*args, **kwargs)
    debug = api_util.debug_info(
        "checkpoint / remat", fun,
        args, kwargs, static_argnums=static_argnums)
    fun_, args = _remat_static_argnums(fun, static_argnums, args)
    args_flat, in_tree = tracing_registry.flatten((args, kwargs))
    api_util.check_no_transformed_refs_args(lambda: debug, args_flat)
    in_avals = [core.shaped_abstractify(x) for x in args_flat]
    if config.mutable_array_checks.value:
      api_util.check_no_aliased_ref_args(lambda: debug, in_avals, args_flat)
    jaxpr, consts, out_tree = _trace_to_jaxpr(fun_, in_tree, tuple(in_avals), debug)
    if config.mutable_array_checks.value:
      api_util._check_no_aliased_closed_over_refs(debug, consts, args_flat)
    if isinstance(prevent_cse, tuple):
      cse_args = (tuple(args), kwargs) if kwargs else tuple(args)
      cse = (False,) * len(consts) + tuple(broadcast_prefix(prevent_cse, cse_args))
    else:
      cse = prevent_cse
    out_flat = remat_p.bind(
        *consts, *args_flat, jaxpr=jaxpr, prevent_cse=cse, differentiated=False,
        policy=policy)
    return tree_unflatten(out_tree, out_flat)
  return fun_remat


def remat(fun: Callable, *, prevent_cse: bool | Sequence[bool] = True,
          policy: Callable[..., bool] | None = None,
          static_argnums: int | tuple[int, ...] = (),
          static_argnames: str | Iterable[str] = ()) -> Callable:
  """Alias of :func:`jax.checkpoint`."""
  return checkpoint(fun, prevent_cse=prevent_cse, policy=policy,
                    static_argnums=static_argnums,
                    static_argnames=static_argnames)

# This function is similar to api_util.argnums_partial, except the error
# messages are specific to jax.remat (and thus more actionable), the
# hashing/caching behavior is slightly different, and this function accepts a
# boolean for static_argnums. Perhaps the two could be de-duplicated.
def _remat_static_argnums(fun, static_argnums, args):
  if type(static_argnums) is int:
    static_argnums = (static_argnums,)
  elif not (type(static_argnums) is tuple and
            all(type(d) is int for d in static_argnums)):
    raise TypeError("the `static_argnums` argument to `jax.checkpoint` / "
                    "`jax.remat` must be an int, tuple of ints or, bool, but "
                    f"got value {static_argnums}")

  if not all(-len(args) <= d < len(args) for d in static_argnums):
    raise ValueError("the `static_argnums` argument to `jax.checkpoint` / "
                     "`jax.remat` can only take integer values greater than or "
                     "equal to `-len(args)` and less than `len(args)`, but got "
                     f"{static_argnums}, while `len(args)` = {len(args)}")

  if not static_argnums:
    return fun, args
  nargs = len(args)
  static_argnums_ = frozenset(d % len(args) for d in static_argnums)
  dyn_args, static_args = [], []
  for i, x in enumerate(args):
    if i in static_argnums_: static_args.append(WrapHashably(x))
    else: dyn_args.append(x)
  new_fun = _dyn_args_fun(fun, static_argnums_, tuple(static_args), nargs)
  return new_fun, dyn_args

WrapHashably = api_util.WrapHashably
_dyn_args_fun = api_util.dyn_args_fun

# This helper is similar to those in control_flow/common.py, but with
# remat-specific errors.
@weakref_lru_cache
def _trace_to_jaxpr(fun: Callable,
                    in_tree: PyTreeDef,
                    in_avals: Sequence[core.AbstractValue],
                    debug: core.DebugInfo
                    ) -> tuple[core.Jaxpr, Sequence[Any], PyTreeDef]:
  in_avals_flat_tree = ft.treedef_args_to_ft(in_tree, in_avals)
  try:
    closed_jaxpr, out_avals = pe.trace_to_jaxpr(fun, in_avals_flat_tree, debug)
  except core.ConcretizationTypeError as e:
    msg, = e.args
    if 'for checkpoint' in msg:
      msg += "\n\n" + (
          "Consider using the `static_argnums` parameter for `jax.remat` or "
          "`jax.checkpoint`. See the `jax.checkpoint` docstring and its example "
          "involving `static_argnums`:\n"
          "https://docs.jax.dev/en/latest/_autosummary/jax.checkpoint.html"
          "\n")
      e.args = msg,
    raise
  return pe.convert_constvars_jaxpr(closed_jaxpr), closed_jaxpr.consts, out_avals.tree


### Utilities

def saved_residuals(f: Callable,
                    *args, **kwargs) -> list[tuple[core.AbstractValue, str]]:
  in_leaves, in_tree = tree_flatten((args, kwargs))

  def f_(*args):
    args, kwargs = tree_unflatten(in_tree, args)
    return f(*args, **kwargs)

  debug_info = api_util.debug_info("saved_residuals", f, args, kwargs)
  out = api.make_jaxpr(lambda *args: api.vjp(f_, *args),
                       return_shape=True)(*in_leaves)
  assert isinstance(out, tuple)
  jaxpr_, out_shape_ = out
  jaxpr = jaxpr_
  out_shape = out_shape_[1]
  num_res = tree_structure(out_shape).num_leaves
  jaxpr = jaxpr.replace(
      outvars=jaxpr.outvars[len(jaxpr.outvars) - num_res:],
      debug_info=debug_info._replace(result_paths=None))
  assert len(jaxpr.invars) == len(in_leaves)
  return _saved_residuals(jaxpr, debug_info.arg_names or ("unknown",) * len(jaxpr.invars))

def _saved_residuals(jaxpr: core.Jaxpr,
                     arg_names: Sequence[str]) -> list[tuple[core.AbstractValue, str]]:
  res_lits = [x for x in jaxpr.outvars if     isinstance(x, core.Literal)]
  res_vars = {x for x in jaxpr.outvars if not isinstance(x, core.Literal)}

  # don't count reduce_precision_p as the producer, look through it instead
  subst = {e.outvars[0]: e.invars[0] for e in jaxpr.eqns
           if e.primitive is lax_internal.reduce_precision_p}
  def look_through(v):
    while v in subst:
      v = subst[v]
    return v
  res_vars = {look_through(v) for v in res_vars}

  results = []

  for x in res_lits:
    results.append((x.aval, 'from a literal'))

  for v in jaxpr.constvars:
    if v in res_vars:
      results.append((v.aval, 'from a constant'))

  for i, v in enumerate(jaxpr.invars):
    if v in res_vars:
      if arg_names[i]:
        src = f'from the argument {arg_names[i]}'
      else:
        src = 'from the argument at flattened index {i}'
      results.append((v.aval, src))

  def get_name(eqn) -> str | None:
    if eqn.primitive is name_p:
      return eqn.params['name']
    elif (eqn.primitive is call_hi_primitive_p
          and isinstance(p := eqn.params['_prim'],
                         (CheckpointName, CheckpointNameFwd))):
      return p.name

  # TODO(mattjj): actually we want to flag this case as problematic, ie some
  # other consumer of the input to a name_p
  # named_vars = {v: e for e in jaxpr.eqns if e.primitive is name_p
  #               for v in e.invars}

  for eqn in jaxpr.eqns:
    for v in eqn.outvars:
      if v in res_vars:
        src = source_info_util.summarize(eqn.source_info)
        if name := get_name(eqn):
          results.append((v.aval, f"named '{name}' from {src}"))
        elif eqn.primitive.name == 'jit':
          results.append((v.aval,
                          f"output of jitted function '{eqn.params['name']}' "
                          f"from {src}"))
        else:
          results.append((v.aval, f'output of {eqn.primitive.name} from {src}'))

  assert len(results) == len(jaxpr.outvars)
  return results

def print_saved_residuals(f, *args, **kwargs):
  for aval, src in saved_residuals(f, *args, **kwargs):
    print(f'{aval.str_short(short_dtypes=True)} {src}')


### Implementation

remat_p = core.Primitive('remat2')
remat_p.multiple_results = True

def _remat_bind(*args, jaxpr, prevent_cse, differentiated, policy):
  assert isinstance(prevent_cse, bool) or len(prevent_cse) == len(args)
  return core.Primitive.bind(remat_p, *args, jaxpr=jaxpr, prevent_cse=prevent_cse,
                             differentiated=differentiated, policy=policy)
remat_p.bind = _remat_bind

@remat_p.def_impl
def remat_impl(*args, jaxpr, prevent_cse, differentiated, policy):
  del prevent_cse, differentiated, policy  # Unused.
  return core.eval_jaxpr(jaxpr, (), *args)

@remat_p.def_effectful_abstract_eval
def remat_abstract_eval(*args, jaxpr, prevent_cse, differentiated, policy):
  del args, prevent_cse, differentiated, policy  # Unused.
  return [v.aval for v in jaxpr.outvars], core.positional_effects(jaxpr)

def remat_jvp(primals, tangents, jaxpr, prevent_cse, differentiated, policy):
  assert not jaxpr.constvars
  in_nonzeros = [type(t) is not ad_util.Zero for t in tangents]
  jaxpr_jvp_, out_nz = ad.jvp_jaxpr(jaxpr, in_nonzeros, False)
  nonzero_tangents = [t for t in tangents if type(t) is not ad_util.Zero]
  jaxpr_jvp = pe.convert_constvars_jaxpr(jaxpr_jvp_)
  if isinstance(prevent_cse, tuple):
    prevent_cse = ((False,) * len(jaxpr_jvp_.consts) + prevent_cse +
                   (True,) * len(nonzero_tangents))
  outs = remat_p.bind(
      *jaxpr_jvp_.consts, *primals, *nonzero_tangents, jaxpr=jaxpr_jvp,
      prevent_cse=prevent_cse, differentiated=differentiated, policy=policy)
  out_primals, out_tangents_ = split_list(outs, [len(jaxpr.outvars)])
  out_tangents_ = iter(out_tangents_)
  out_tangents = [next(out_tangents_) if nz else ad_util.p2tz(p)
                  for p, nz in zip(out_primals, out_nz)]
  return out_primals, out_tangents
ad.primitive_jvps[remat_p] = remat_jvp

def remat_partial_eval(trace: pe.JaxprTrace, *tracers: core.Tracer,
                       jaxpr: core.Jaxpr, prevent_cse, **params):
  assert not jaxpr.constvars
  disallowed_effects = effects.remat_allowed_effects.filter_not_in(jaxpr.effects)
  if disallowed_effects:
    raise NotImplementedError(
        f'Effects not supported in AD of `checkpoint`/`remat`: {disallowed_effects}')
  policy = params['policy'] or nothing_saveable
  in_unknowns = [not t.is_known() for t in tracers]
  grad_refs = {v for v, unk in zip(jaxpr.invars, in_unknowns)
               if not unk and isinstance(v.aval, AbstractRef) and v.aval.kind.grad}
  if grad_refs and any(isinstance(e, RefEffect) and e.input in grad_refs
                       for e in jaxpr.effects):
    raise NotImplementedError(
        "Differentiating `jax.remat` with an external `grad=True` Ref requires "
        "`jax_remat3=True` (or `jax.new_ref(..., grad=False)`).")
  jaxpr_known, jaxpr_staged, out_unknowns, out_inst, num_res = \
      pe.partial_eval_jaxpr_custom(
          jaxpr, in_unknowns, [True] * len(in_unknowns), False, False, policy)

  # DCE jaxpr_staged, keeping only instantiated outputs which are unknown
  _, out_inst_unknown = partition_list(out_inst, out_unknowns)
  jaxpr_unknown, in_used_staged = pe.dce_jaxpr(jaxpr_staged, out_inst_unknown)
  used_res, in_used_staged = split_list(in_used_staged, [num_res])

  # DCE jaxpr_known, keeping all known outputs but discarding dce'd res
  out_used_known = [True] * (len(out_unknowns) - sum(out_unknowns)) + used_res
  jaxpr_known, in_used_known = pe.dce_jaxpr(jaxpr_known, out_used_known)
  num_res = sum(used_res)

  # To avoid precision mismatches in fwd and bwd passes due to XLA excess
  # precision, insert explicit x = reduce_precision(x, **finfo(x.dtype)) calls
  # on producers of any residuals. See https://github.com/jax-ml/jax/pull/22244.
  jaxpr_known_ = _insert_reduce_precision(jaxpr_known, num_res)

  # Compute known outputs and residuals (hoisted out of remat primitive)
  _, in_consts_ = unzip2(t.pval for t in tracers if t.pval.is_known())
  _, in_consts = partition_list(in_used_known, in_consts_)
  out_consts = core.eval_jaxpr(jaxpr_known_, (), *in_consts)
  out_knowns, residuals = split_list(out_consts, [len(out_consts)-num_res])

  # set up unknown outputs with a recipe to call remat
  res_tracers = map(trace.new_instantiated_const, residuals)
  _, tracers_staged = partition_list(in_used_staged, tracers)
  in_jaxpr_tracers = res_tracers + map(trace.instantiate_const, tracers_staged)  # pyrefly: ignore[bad-argument-type]
  out_jaxpr_tracers = [pe.JaxprTracer(trace, pe.PartialVal.unknown(x.aval), None)
                       for x in jaxpr_unknown.outvars]
  if isinstance(prevent_cse, tuple):
    _, prevent_cse_ = partition_list(in_used_staged, prevent_cse)
    prevent_cse = (True,) * len(res_tracers) + tuple(prevent_cse_)
  new_params = dict(params, jaxpr=jaxpr_unknown, differentiated=True,
                    prevent_cse=prevent_cse)
  recipe = pe.new_eqn_recipe(trace, in_jaxpr_tracers, out_jaxpr_tracers, remat_p,
                             new_params, core.positional_effects(jaxpr_unknown),
                             source_info_util.current())

  # log info about saved residuals
  log_level = logging.WARNING if config.log_checkpoint_residuals.value else logging.DEBUG
  if logger.isEnabledFor(log_level):
    try:
      _, staged_unk = partition_list(in_used_staged, in_unknowns)
      res_invars, _ = partition_list(staged_unk, jaxpr_unknown.invars[num_res:])
      res_outvars = jaxpr_known.outvars[len(jaxpr_known.outvars) - num_res:]
      body_res = _saved_residuals(jaxpr_known.replace(outvars=res_outvars),
                                  ("",) * len(jaxpr_known.invars))
      logger.log(log_level,
                'remat-decorated function ' +
                'saving inputs with shapes:\n' * bool(res_invars) +
                '  %s\n' * len(res_invars) +
                'and ' * bool(res_invars) * bool(body_res) +
                'saving these intermediates:\n' * bool(body_res) +
                '  %s from %s\n' * len(body_res),
                *[v.aval.str_short() for v in res_invars],
                *[elt for (a, s) in body_res for elt in [a.str_short(), s]])
    except:
      pass  # just don't log anything on failure

  for t in out_jaxpr_tracers: t.recipe = recipe

  # zip together known and unknown outputs
  return merge_lists(out_unknowns, out_knowns, out_jaxpr_tracers)
pe.custom_partial_eval_rules[remat_p] = remat_partial_eval

@weakref_lru_cache
def _insert_reduce_precision(jaxpr: core.Jaxpr, num_res: int) -> core.Jaxpr:
  res_vars = jaxpr.outvars[len(jaxpr.outvars) - num_res:]
  used_vars = {x for e in jaxpr.eqns for x in e.invars if isinstance(x, core.Var)}
  invars, constvars, eqns = jaxpr.invars[:], jaxpr.constvars[:], jaxpr.eqns[:]
  for v in res_vars:
    if (not isinstance(v.aval, core.ShapedArray) or
        not dtypes.issubdtype(v.aval.dtype, np.inexact)):
      continue
    if v not in used_vars:
      continue
    assert isinstance(v, core.Var)
    newvar = core.Var(v.aval)
    finfo = dtypes.finfo(v.aval.dtype)
    params = dict(exponent_bits=finfo.nexp, mantissa_bits=finfo.nmant)
    if v in constvars or v in invars:
      lst = constvars if v in constvars else invars
      new_eqn = core.new_jaxpr_eqn(
          [newvar], [v], lax_internal.reduce_precision_p, params, set())
      lst[lst.index(v)] = newvar
      eqns.insert(0, new_eqn)
    else:
      (eqn_idx, eqn), = ((i, e) for i, e in enumerate(eqns) if v in e.outvars)
      if (eqn.primitive == lax_internal.reduce_precision_p and
          eqn.params == params):
        continue
      replace_eqn = eqn.replace(outvars=[v_ if v_ != v else newvar
                                         for v_ in eqn.outvars])
      new_eqn = core.new_jaxpr_eqn(
          [newvar], [v], lax_internal.reduce_precision_p, params, set(),
          eqn.source_info, eqn.ctx)
      eqns[eqn_idx] = replace_eqn
      eqns.insert(eqn_idx+1, new_eqn)
  new_jaxpr = jaxpr.replace(invars=invars, constvars=constvars, eqns=eqns)
  config.enable_checks.value and core.check_jaxpr(new_jaxpr)
  return new_jaxpr

def remat_partial_eval_custom_params_updater(*args):
  unks_in, inst_in, *_, params_known, params_staged = args
  prevent_cse = params_known['prevent_cse']
  assert prevent_cse == params_staged['prevent_cse']
  if isinstance(prevent_cse, tuple):
    prevent_cse_known, _ = partition_list(unks_in, prevent_cse)
    _, prevent_cse_staged = partition_list(inst_in, prevent_cse)
    params_known = dict(params_known, prevent_cse=tuple(prevent_cse_known))
    params_staged = dict(params_staged, prevent_cse=tuple(prevent_cse_staged))
  return params_known, dict(params_staged, differentiated=True)
pe.partial_eval_jaxpr_custom_rules[remat_p] = \
    partial(pe.call_partial_eval_custom_rule, 'jaxpr',
            remat_partial_eval_custom_params_updater)

def remat_transpose(out_cts, *args, jaxpr, prevent_cse, **params):
  assert not jaxpr.constvars
  primals_refs, specs = ad.project_accums(args)
  in_avals = tuple(map(core.typeof, primals_refs))
  out_zeros = tuple(type(ct) is ad_util.Zero for ct in out_cts)
  transposed_jaxpr_, out_tree = _transpose_jaxpr(
      jaxpr, specs, in_avals, out_zeros)
  transposed_jaxpr, consts = transposed_jaxpr_, transposed_jaxpr_.consts
  transposed_jaxpr = pe.convert_constvars_jaxpr(transposed_jaxpr)
  out_cts_nz = [ct for ct in out_cts if type(ct) is not ad_util.Zero]
  if isinstance(prevent_cse, tuple):
    _, prevent_cse_ = partition_list(
        [k is None or k is ad.RefAccum for k, _ in specs], prevent_cse)
    prevent_cse = ((False,) * len(consts) + tuple(prevent_cse_) +
                   (True,) * len(out_cts_nz))
  outs = remat_p.bind(*consts, *primals_refs, *out_cts_nz,
                      jaxpr=transposed_jaxpr, prevent_cse=prevent_cse, **params)
  cts, logs = tree_unflatten(out_tree, outs)
  for x, ct in zip(args, cts):
    if isinstance(x, ad.ValAccum):
      x.accum(ct)
  return logs
ad.fancy_transposes[remat_p] = remat_transpose

@weakref_lru_cache
def _transpose_jaxpr(jaxpr: core.Jaxpr, specs, in_avals, out_zeros):
  in_lin = [k is not None for k, _ in specs]
  ct_avals = [a.to_ct_aval() for a, zero in zip(jaxpr.out_avals, out_zeros)
              if not zero]
  out_tree: PyTreeDef | None = None

  def transposed(*args_flat):
    nonlocal out_tree
    primals_refs, out_cts_flat = split_list(args_flat, [len(in_avals)])
    args = ad.unproject_accums(specs, primals_refs)
    ins_flat, accums = partition_list(in_lin, args)

    # Evaluate nonlinear parts using partial evaluation to get a linear jaxpr.
    jaxpr_rematted, lin_jaxpr, out_uk, res_avals, in_fwd_res = \
        pe.partial_eval_jaxpr_nounits_fwd(jaxpr, in_lin, False)
    with source_info_util.extend_name_stack('rematted_computation'):
      consts = core.jaxpr_as_fun(jaxpr_rematted)(*ins_flat)
    consts = subs_list(in_fwd_res, [*jaxpr.consts, *ins_flat], consts)

    # Transpose the linear jaxpr (which only has linear inputs).
    out_cts_iter = iter(out_cts_flat)
    out_cts = [ad_util.Zero(aval.to_ct_aval()) if zero else next(out_cts_iter)
               for aval, zero in zip(jaxpr.out_avals, out_zeros)]
    assert next(out_cts_iter, None) is None
    logs = ad.backward_pass3(lin_jaxpr, False, lin_jaxpr.consts,
                             [*consts, *accums], out_cts)
    cts = [x.freeze() if isinstance(x, ad.ValAccum) else None for x in args]
    outs, out_tree = tree_flatten((cts, logs))
    return outs

  dbg = jaxpr.debug_info.with_unknown_names()
  in_avals_flat_tree = ft.flatten(((*in_avals, *ct_avals), {}))
  transposed_closed_jaxpr, _ = pe.trace_to_jaxpr(
      transposed, in_avals_flat_tree, dbg)
  assert out_tree is not None
  return transposed_closed_jaxpr, out_tree

def remat_vmap(axis_data, args, dims, *, jaxpr, prevent_cse, **params):
  assert not jaxpr.constvars
  jaxpr_batched_, out_dims = batching.batch_jaxpr2(jaxpr, axis_data, dims)
  jaxpr_batched, consts = jaxpr_batched_, jaxpr_batched_.consts
  if consts:
    jaxpr_batched = pe.convert_constvars_jaxpr(jaxpr_batched)
  if isinstance(prevent_cse, tuple):
    prevent_cse = (False,) * len(consts) + prevent_cse
  return remat_p.bind(*consts, *args, jaxpr=jaxpr_batched,
                      prevent_cse=prevent_cse, **params), out_dims
batching.fancy_primitive_batchers[remat_p] = remat_vmap

# TODO(mattjj,sharadmv): de-duplicate with pe.dce_jaxpr_call_rule
def remat_dce(used_outputs: list[bool], live_ins: list[bool],
              eqn: core.JaxprEqn
              ) -> tuple[list[bool], core.JaxprEqn | None]:
  if not any(used_outputs) and not pe.has_effects(eqn, live_ins):
    return [False] * len(eqn.invars), None
  new_jaxpr, used_inputs = pe.dce_jaxpr(eqn.params['jaxpr'], used_outputs,
                                        live_inputs=live_ins)
  if (not any(used_inputs) and not any(used_outputs) and
      not _has_effects(new_jaxpr.effects)):
    return used_inputs, None
  if (new_jaxpr is eqn.params['jaxpr'] and
      all(used_inputs) and all(used_outputs)):
    return used_inputs, eqn
  prevent_cse = eqn.params['prevent_cse']
  if isinstance(prevent_cse, tuple):
    prevent_cse = tuple(p for p, u in zip(prevent_cse, used_inputs) if u)
  new_params = dict(eqn.params, jaxpr=new_jaxpr, prevent_cse=prevent_cse)
  new_invars = [v for v, used in zip(eqn.invars, used_inputs) if used]
  new_eqn = pe.new_jaxpr_eqn(
      new_invars,
      [v for v, used in zip(eqn.outvars, used_outputs) if used],
      eqn.primitive, new_params, core.eqn_effects(new_jaxpr, new_invars),
      eqn.source_info, eqn.ctx)
  return used_inputs, new_eqn
pe.dce_rules[remat_p] = remat_dce

def _has_effects(effects) -> bool:
  not_really_effects = (core.NamedAxisEffect, core.InternalMutableArrayEffect)
  return any(not isinstance(e, not_really_effects) for e in effects)


def _remat_lowering(
    ctx: mlir.LoweringRuleContext,
    *args,
    jaxpr: core.Jaxpr,
    prevent_cse: bool | tuple[bool, ...],
    differentiated: bool,
    policy,
):
  if isinstance(prevent_cse, bool):
    prevent_cse = (prevent_cse,) * len(ctx.avals_in)
  assert isinstance(prevent_cse, tuple)
  if differentiated and any(prevent_cse):
    _, barrier_avals = partition_list(prevent_cse, ctx.avals_in)
    other_args, barrier_args = partition_list(prevent_cse, args)
    barrier_lowering = mlir.lower_fun(
        lax_internal.optimization_barrier_p.bind, multiple_results=True)
    barrier_results = barrier_lowering(
        ctx.replace(avals_in=barrier_avals, avals_out=barrier_avals),
        *barrier_args)
    args = merge_lists(prevent_cse, other_args, barrier_results)
  outs, tokens_out = mlir.jaxpr_subcomp(
      ctx.module_context, jaxpr, ctx.name_stack.extend('checkpoint'),
      ctx.tokens_in, (), *args, dim_var_values=ctx.dim_var_values,
      const_lowering=ctx.const_lowering, outer_traceback=ctx.traceback)
  ctx.set_tokens_out(tokens_out)
  return outs

def _remat_partition_rule(in_avals, out_avals, *args, jaxpr, prevent_cse,
                          differentiated, policy):
  del out_avals
  cse = ((prevent_cse,) * len(args)
         if isinstance(prevent_cse, bool) else prevent_cse)
  new_cse = prevent_cse
  if differentiated and any(cse):
    _, barred_avals = partition_list(cse, in_avals)
    other, barred = partition_list(cse, args)
    barrier = pxla.partition_fun(lax_internal.optimization_barrier_p.bind)
    barred = barrier(barred_avals, barred_avals, *barred)
    args = tuple(merge_lists(cse, other, barred))
    new_cse = False
  new_jaxpr = pxla.partition_jaxpr(jaxpr)
  if consts := new_jaxpr.consts:
    new_jaxpr = pe.convert_constvars_jaxpr(new_jaxpr)
    if isinstance(new_cse, tuple):
      new_cse = (False,) * len(consts) + new_cse
  return remat_p.bind(
      *consts, *args, jaxpr=new_jaxpr, prevent_cse=new_cse,
      differentiated=differentiated, policy=policy)

mlir.register_lowering(remat_p, _remat_lowering)
core.decompose_partition_rules[remat_p] = _remat_partition_rule


def _remat_is_high(*_, jaxpr, **__) -> bool:
  return jaxpr.is_high
remat_p.is_high = _remat_is_high


def _remat_to_lojax(*hi_args, jaxpr, prevent_cse, **kwds):
  closed_lo_jaxpr = pe.lower_jaxpr2(jaxpr)
  lo_args_lol = [aval.lower_val(x) for aval, x in zip(jaxpr.in_avals, hi_args)]
  lo_jaxpr = pe.convert_constvars_jaxpr(closed_lo_jaxpr)
  if isinstance(prevent_cse, tuple):
    prevent_cse = (
        (False,) * len(closed_lo_jaxpr.consts) +
        tuple(p for p, xs in zip(prevent_cse, lo_args_lol) for _ in xs))
  lo_args = (*closed_lo_jaxpr.consts, *(x for xs in lo_args_lol for x in xs))
  lo_outs = remat_p.bind(*lo_args, jaxpr=lo_jaxpr, prevent_cse=prevent_cse, **kwds)
  return pe.raise_lo_outs(jaxpr.out_avals, lo_outs)
remat_p.to_lojax = _remat_to_lojax


def checkpoint_name(x, name):
  """Identifies a value with a name within :func:`jax.checkpoint`.

  This function acts as an identity function at runtime (returning ``x``
  unchanged) but attaches a string name to the value in the JAX trace.
  These names can be targeted by specific checkpointing policies (see
  :ref:`checkpoint-policies`) to control which intermediate values
  are saved during the forward pass and which are recomputed during the
  backward pass.

  Args:
    x: array or PyTree of arrays to be named.
    name: A string name to associate with the value ``x``.

  Returns:
    The input ``x``, unchanged.

  See Also:
    - :func:`jax.checkpoint` (alias: :func:`jax.remat`): decorator to
      enable checkpointing.
    - :mod:`jax.checkpoint_policies`: a namespace containing policies
      that use names marked via ``checkpoint_name`` to determine behavior.

  Example:
    >>> import jax
    >>> import jax.numpy as jnp
    >>> from jax.ad_checkpoint import checkpoint_name

    >>> # Define a function where we explicitly name an intermediate value
    >>> def f(x):
    ...   y = jnp.sin(x)
    ...   z = checkpoint_name(y, "my_intermediate")
    ...   return jnp.cos(z)

    >>> # Use a policy that saves only the named value
    >>> policy = jax.checkpoint_policies.save_only_these_names("my_intermediate")
    >>> f_checkpointed = jax.checkpoint(f, policy=policy)

    For further examples, see the `gradient checkpointing guide
    <https://docs.jax.dev/en/latest/301/remat.html>`_.
  """
  if config.remat3.value:
    return tree_map(lambda x: checkpoint_name3(name, x), x)
  return tree_map(partial(name_p.bind, name=name), x)

def checkpoint_name_fwd(x, name):
  if config.remat3.value:
    return tree_map(lambda x: CheckpointNameFwd(name, typeof(x))(x), x)
  return tree_map(partial(name_p.bind, name=name), x)

name_p.def_impl(lambda x, *, name: x)
name_p.def_abstract_eval(lambda x, *, name: x)
name_p.is_high = lambda aval, **_: aval.is_high  # type: ignore

def _name_to_lojax(hi_x, *, name):
  aval = typeof(hi_x)
  return aval.raise_val(*(name_p.bind(x, name=name) for x in aval.lower_val(hi_x)))
name_p.to_lojax = _name_to_lojax  # type: ignore

def name_jvp(primals, tangents, *, name):
  (x,), (xdot,) = primals, tangents
  return name_p.bind(x, name=name), xdot  # don't name the tangent value
ad.primitive_jvps[name_p] = name_jvp

mlir.register_lowering(name_p, lambda ctx, x, *, name: [x])
core.noop_partition_primitives.add(name_p)

def name_batcher(args, dims, *, name):
  (x,), (d,) = args, dims
  return name_p.bind(x, name=name), d
batching.primitive_batchers[name_p] = name_batcher


@discharge.register_discharge_rule(remat_p)
def _remat_state_discharge_rule(
    ctx, *args, jaxpr, **params):
  discharged_jaxpr = discharge.discharge_state(jaxpr, strip_memory_space=ctx.strip_memory_space)
  if discharged_jaxpr.consts:
    raise NotImplementedError
  out_vals_ref_vals = remat_p.bind(
      *args, jaxpr=discharged_jaxpr, **params
  )
  out_vals, ref_vals = split_list(out_vals_ref_vals, [len(jaxpr.outvars)])
  ref_vals_ = iter(ref_vals)
  new_invals = [next(ref_vals_) if isinstance(a, AbstractRef) else None
                for a in ctx.in_avals]
  assert next(ref_vals_, None) is None
  return new_invals, out_vals


# -------------------- Remat 3 --------------------

# TODO
#  [ ] zeros propagation (needs separate ruleset, maybe jax.vjp improvement)

def checkpoint_name3(name, x):
  return CheckpointName(name, typeof(x))(x)

def remat3(f=None, /, policy=None, static_argnums=(), static_argnames=(),
           prevent_cse=True):
  """Rematerialization decorator (new implementation, ``jax_remat3``).

  Note on interaction with :func:`jax.custom_vjp`: when differentiating
  rematted code, a custom_vjp application that appears *inside another
  custom_vjp's fwd rule* is rematerialized as an opaque unit. For the
  conventional idiom of a fwd rule calling its own custom_vjp-decorated
  function to compute the primal output, that is exactly the intended
  semantics. Values and gradients are unaffected at every order of
  differentiation. The one observable consequence arises only under
  higher-order AD: differentiating a second time runs the inner application's
  own fwd rule (at first order it never runs, since the outer bwd rule
  discharges the derivative), and values inside it (e.g.
  ``checkpoint_name``-tagged intermediates) cannot be marked saveable by the
  checkpoint ``policy`` there; they are always recomputed.
  """
  kwargs = dict(policy=policy, static_argnums=static_argnums,
                static_argnames=static_argnames, prevent_cse=prevent_cse)
  if f is None: return lambda g: _remat3(g, **kwargs)
  return _remat3(f, **kwargs)

def _remat3(f, *, policy, static_argnums, static_argnames, prevent_cse=True):
  if not isinstance(prevent_cse, bool) and (static_argnums or static_argnames):
    raise NotImplementedError(
        "non-bool prevent_cse together with static_argnums/static_argnames")
  static_argnums = api_util._ensure_index_tuple(static_argnums)
  static_argnames = api_util._ensure_str_tuple(static_argnames)
  sig = api_util.fun_signature(f)
  if static_argnames:
    static_argnums = _static_argnums(f, static_argnums, static_argnames)
  @wraps(f)
  def decorator(*args, **kwargs):
    if sig is not None and (kwargs or (static_argnums and any(
        d >= len(args) or d < -len(args) for d in static_argnums))):
      try:
        ba = sig.bind(*args, **kwargs)
        ba.apply_defaults()
        args, kwargs = ba.args, dict(ba.kwargs)
      except (TypeError, ValueError):
        pass
    args_ft = ft.flatten_static_argnums_argnames(
        args, kwargs, static_argnums, static_argnames)
    avals_ft = args_ft.map(typeof)
    dbg = api_util.debug_info(
        'remat3', f, args, kwargs, static_argnums=static_argnums,
        static_argnames=static_argnames)
    args_flat = list(args_ft)
    if config.mutable_array_checks.value:
      api_util.check_no_aliased_ref_args(lambda: dbg, list(avals_ft), args_flat)
    jaxpr_, out_avals_ft = pe.trace_to_jaxpr(f, avals_ft, dbg)
    jaxpr, consts = pe.separate_consts(jaxpr_)
    if config.mutable_array_checks.value:
      api_util._check_no_aliased_closed_over_refs(dbg, consts, args_flat)
    if isinstance(prevent_cse, bool):
      prevent_cse_ = prevent_cse
    else:
      cse_args = (args, kwargs) if kwargs else args
      prevent_cse_ = (False,) * len(consts) + tuple(api.tuptree_flags(
          prevent_cse, tracing_registry.flatten(cse_args)[1], 'prevent_cse',
          'the prevent_cse argument to jax.checkpoint'))
    out_flat = RematTraced(jaxpr, policy, prevent_cse_)(*consts, *args_ft)
    return out_avals_ft.update(out_flat).unflatten()
  return decorator


def _read_snapshot(r):
  s = r[...]
  if (typeof(r).memory_space is core.MemorySpace.Host and
      isinstance(typeof(s), core.ShapedArray)):
    s = api.device_put(s, core.MemorySpace.Host, src=core.MemorySpace.Device)
  return s

def dce(traced, policy, snaps=None, pin_refs=None):
  jaxpr_, attached = pe.separate_consts(traced.jaxpr)
  consts = [*attached, *traced._consts]
  in_fwd = pe._jaxpr_forwarding(jaxpr_)
  for f, v in zip(in_fwd, jaxpr_.outvars):
    if f is None and isinstance(v.aval, AbstractRef):
      raise ValueError(
          "the rematted computation's closure contains a mutable array "
          f"reference of type {v.aval.str_short()} that is not one of the "
          "rematted function's inputs, but such refs cannot be saved")
  jaxpr = pe.prune_jaxpr_outputs(jaxpr_, [f is None for f in in_fwd])
  jaxpr, used = pe.dce_jaxpr(jaxpr, True, live_inputs=False)
  fwds = {*in_fwd}
  keep = [u or i in fwds for i, u in enumerate(used)]
  kept_idx = {i: p for p, i in enumerate(i for i, k in enumerate(keep) if k)}
  in_fwd = tuple(kept_idx[f] if f is not None else None for f in in_fwd)
  take = tuple(kept_idx[i] for i, u in enumerate(used) if u)
  keep_res, keep_primals = split_list(keep, [len(consts)])
  snap = [snaps is not None and isinstance(v.aval, AbstractRef)
          and not v.aval.kind.reread for v in jaxpr_.invars]
  if snaps is not None and (non_in := {
      v for c, v in zip(consts, jaxpr_.invars[:len(consts)])
      if isinstance(v.aval, AbstractRef) and id(c) not in snaps}):
    if (any(u and s and v in non_in
            for u, s, v in zip(used, snap, jaxpr_.invars)) or
        any(isinstance(e, (WriteEffect, AccumEffect)) and e.input in non_in
            for e in jaxpr_.effects)):
      raise NotImplementedError(
          "a custom derivative rule inside `jax.remat` uses a closed-over Ref "
          "that is not used in the primal computation; pass it as an argument "
          "(or use `reread=True` if unmutated)")
  snap_avals = tuple(jaxpr_.invars[i].aval if snap[i] else None
                     for i, u in enumerate(used) if u)
  both = frozenset(kept_idx[i] for i, (u, s) in enumerate(zip(used, snap))
                   if u and s and i in fwds)
  def pack(i, r):
    if not (used[i] and snap[i]) or snaps is None: return r
    return (snaps[id(r)], r) if i in fwds else snaps[id(r)]
  res = [pack(i, r) for i, (r, k) in enumerate(zip(consts, keep_res)) if k]
  pin_res = ((True,) * len(res) if pin_refs is None else tuple(
      not isinstance(typeof(r), AbstractRef) or id(r) in pin_refs
      for r, k in zip(consts, keep_res) if k))
  return keep_primals, pin_res, Partial(
      partial(_dced, jaxpr, in_fwd, take, snap_avals, both, traced.out_tree,
              policy), res)

@source_info_util.extend_name_stack('rematted_computation')
def _dced(jaxpr, in_fwd, take, snap_avals, both, out_tree, policy, res, *args):
  ins = [*res, *args]
  def bind(i, a):
    x = ins[i][0] if i in both else ins[i]
    if a is None: return x
    if a.memory_space is core.MemorySpace.Host and isinstance(typeof(x), core.ShapedArray):
      x = api.device_put(x, core.MemorySpace.Device, src=core.MemorySpace.Host)
    return core.new_ref(x, memory_space=a.memory_space, kind=a.kind)
  outs = RematTraced(jaxpr, policy)(*map(bind, take, snap_avals))
  fwd_ins = [x[1] if i in both else x for i, x in enumerate(ins)]
  return tree_unflatten(out_tree, subs_list(in_fwd, fwd_ins, outs))

def _barrier_replay(primals, rem, cse, *extra):
  if cse is False:
    return primals, rem, *extra
  (res,), (p_cse, r_cse) = rem.args, cse
  unpinned_p, pinned_p = partition_list(p_cse, primals)
  unpinned_r, pinned_r = partition_list(r_cse, res)
  if tree_leaves((pinned_p, pinned_r, *extra)):
    pinned_p, pinned_r, *extra = lax_internal.optimization_barrier(
        (pinned_p, pinned_r, *extra))
  return (merge_lists(p_cse, unpinned_p, pinned_p),
          Partial(rem.func, merge_lists(r_cse, unpinned_r, pinned_r)), *extra)


class RematTraced(HiPrim):
  skip_linearization_on_zero_tangents = True
  jaxpr: core.Jaxpr
  policy: Any
  prevent_cse: bool | tuple[bool, ...]

  def __init__(self, jaxpr, policy, prevent_cse=True):
    assert (isinstance(prevent_cse, bool) or
            len(prevent_cse) == len(jaxpr.in_avals))
    self.in_avals = tuple(jaxpr.in_avals)
    self.out_aval = jaxpr.out_avals
    self.params = dict(jaxpr=jaxpr, policy=policy, prevent_cse=prevent_cse)
    self.effects = frozenset(core.positional_effects(jaxpr))
    super().__init__()

  def _check_differentiable(self):
    disallowed = effects.remat_allowed_effects.filter_not_in(self.jaxpr.effects)
    if disallowed:
      raise NotImplementedError(
          'Effects not supported in partial-eval of `checkpoint`/`remat`: '
          f'{disallowed}')

  def _trace_replay(self, ad_fn, in_nzs, primals):
    is_ref = [isinstance(typeof(p), AbstractRef) for p in primals]
    vals, refs = partition_list(is_ref, primals)
    snaps = {id(r): None if typeof(r).kind.reread else _read_snapshot(r)
             for r in refs}
    primals_out, fwd2 = remat_transform(self.policy, core.jaxpr_as_fun(self.jaxpr),
                                        *primals, custom_vjp_rules=True)
    out_nzs_cell = []
    checks = config.mutable_array_checks.value
    def make_bwd(*xs):  # close over refs so tracing dedups them with rule closures
      with config.mutable_array_checks(checks):
        _, fn = ad_fn(fwd2, *merge_lists(is_ref, xs, refs), in_nzs=in_nzs)
      out_nzs_cell.append(fn.out_nzs)  # pyrefly: ignore[missing-attribute]
      return fn
    with config.mutable_array_checks(False):
      traced_bwd = api.jit(make_bwd).trace(*vals)
    cse = self.prevent_cse
    val_cse, ref_cse = partition_list(
        is_ref, [cse] * len(primals) if isinstance(cse, bool) else cse)
    pin_refs = (None if isinstance(cse, bool) else
                {id(r) for r, f in zip(refs, ref_cse) if f})
    used, pin_res, rem = dce(traced_bwd, self.policy, snaps, pin_refs)
    prevent_cse = cse is not False and (
        tuple(f for f, u in zip(val_cse, used) if u), pin_res)
    primals_ = [x for x, u in zip(vals, used) if u]
    out_nzs, = out_nzs_cell
    return primals_out, primals_, prevent_cse, rem, out_nzs

  @source_info_util.extend_name_stack('checkpoint')
  def expand(self, *args):
    return core.eval_jaxpr_p.bind(*args, call_jaxpr=self.jaxpr)

  def physicalize(self, ctx, *args):
    new_jaxpr = ctx.physicalize_closed_jaxpr(self.jaxpr)
    new_prim = RematTraced(new_jaxpr, self.policy, self.prevent_cse)
    return call_hi_primitive_p.bind(*args, _prim=new_prim)

  def vjp_fwd(self, nzs_in, *primals):
    # TODO eval_jaxpr_p trace time
    self._check_differentiable()
    in_nzs = tuple(tree_leaves(nzs_in))
    if self.policy is everything_saveable:
      primals_out, f_vjp = api.vjp(
          core.jaxpr_as_fun(self.jaxpr), *primals, in_nzs=in_nzs)
      out_nzs = f_vjp.out_nzs  # pyrefly: ignore[missing-attribute]
      rem = Partial(lambda res, *_: res, f_vjp)
      return primals_out, ([], Static(False), rem), list(out_nzs)
    primals_out, primals_, prevent_cse, rem, out_nzs = self._trace_replay(
        api.vjp, in_nzs, primals)
    return primals_out, (primals_, Static(prevent_cse), rem), list(out_nzs)

  def vjp_bwd(self, primals_rem, outgrad, *arg_accums):
    if (all(isinstance(x, (ad_util.Zero, ad_util.SymbolicZero))
            for x in tree_leaves(outgrad)) and
        not any(isinstance(acc := arg_accums[e.input], ad.RefAccum) and
                acc.ref is not None for e in self.effects
                if isinstance(e, (WriteEffect, AccumEffect)))):
      return None
    primals, prevent_cse, rem = primals_rem
    if config.remat_barrier_no_cotangents.value:
      primals, rem = _barrier_replay(primals, rem, prevent_cse.val)
    else:
      primals, rem, outgrad = _barrier_replay(
          primals, rem, prevent_cse.val, outgrad)
    bwd = rem(*primals)
    _, logs = bwd.with_logs.with_refs(*arg_accums)(outgrad)
    return logs

  def jvp(self, primals, tangents):
    traced = core.jaxpr_as_fun(self.jaxpr)
    tangents = tuple(map(ad_util.instantiate, tangents))  # TODO don't instantiate
    return api.jvp(traced, primals, tangents)

  def lin(self, nzs_in, *primals):
    self._check_differentiable()
    in_nzs = tuple(tree_leaves(nzs_in))
    if self.policy is everything_saveable:
      primals_out, f_lin = api.linearize(
          core.jaxpr_as_fun(self.jaxpr), *primals, in_nzs=in_nzs)
      out_nzs = f_lin.out_nzs  # pyrefly: ignore[missing-attribute]
      rem = Partial(lambda res, *_: res, f_lin)
      return (primals_out, ([], Static(False), rem, tuple(out_nzs)),
              list(out_nzs))
    primals_out, primals_, prevent_cse, rem, out_nzs = self._trace_replay(
        api.linearize, in_nzs, primals)
    return (primals_out, (primals_, Static(prevent_cse), rem, tuple(out_nzs)),
            list(out_nzs))

  def linearized(self, residuals, *tangents):
    primals, prevent_cse, rem, out_nzs = residuals
    primals, rem = _barrier_replay(primals, rem, prevent_cse.val)
    lin = rem(*primals)
    tangents = map(ad_util.instantiate, tangents)  # TODO
    outs = lin(*tangents)
    return [o if nz else ad_util.Zero(typeof(o))
            for o, nz in zip(outs, out_nzs)]

  def batch(self, axis_data, args, dims):
    jaxpr_batched, out_dims = batching.batch_jaxpr2(
        self.jaxpr, axis_data, dims)
    return RematTraced(jaxpr_batched, self.policy,
                       self.prevent_cse)(*args), out_dims

  def remat(self, trace, *args):
    traced = core.jaxpr_as_fun(self.jaxpr)
    out, rem_ = remat_transform(trace.policy, traced, *args,
                                custom_vjp_rules=trace.custom_vjp_rules)
    (jaxpr, in_tree, out_tree), (res,) = rem_.func.args, rem_.args
    def rem(res, *args_):
      args_flat = tree_leaves_checked(in_tree, args_)
      out_flat = RematTraced(jaxpr, trace.policy)(*res, *args_flat)
      return tree_unflatten(out_tree, out_flat)
    return out, res, rem

  def dce(self, used_outs, live_ins):
    used_outs_flat = tree_leaves_checked(self.out_tree, used_outs)
    live_ins_flat = tree_leaves_checked(self.in_tree, live_ins)
    if not any(used_outs_flat):
      return False, False, None
    new_jaxpr, used_ins = pe.dce_jaxpr(self.jaxpr, used_outs_flat,
                                       live_inputs=live_ins_flat)
    if new_jaxpr is self.jaxpr and all(used_ins) and all(used_outs_flat):
      return True, True, self
    if isinstance(self.prevent_cse, bool):
      prevent_cse = self.prevent_cse
    else:
      prevent_cse = tuple(f for f, u in zip(self.prevent_cse, used_ins) if u)
    return (tuple(used_ins), tuple(used_outs_flat),
            RematTraced(new_jaxpr, self.policy, prevent_cse))

class CheckpointName(HiPrim):
  name: str

  def __init__(self, name, aval):
    self.in_avals = aval,
    self.out_aval = aval
    self.params = dict(name=name)
    super().__init__()

  def expand(self, x):  # pyrefly: ignore[bad-override]
    return x

  def remat(self, trace, x):  # pyrefly: ignore[bad-override]
    policy = trace.policy
    x = CheckpointName(self.name, self.in_avals[0])(x)
    if policy is None:
      return x, (), lambda _, x: x  # full remat
    case = pe.ensure_enum(policy(name_p, self.in_avals[0], name=self.name))
    if isinstance(case, pe.SaveableType):
      x = remat_reduce_precision(x)
      return x, x, primal_left_tangent_right
    elif isinstance(case, pe.Offloadable):
      x = remat_reduce_precision(x)
      x_host = api.device_put(x, core.mem_kind_to_space(case.dst),
                              may_alias=False)
      src_space = core.mem_kind_to_space(case.src)
      def rem(x_host, x_rem):
        x_dev = api.device_put(x_host, src_space, may_alias=False)
        return primal_left_tangent_right(x_dev, x_rem)
      return x, x_host, rem
    else:
      return x, (), lambda _, x: x  # full remat

  def jvp(self, primals, tangents):
    (x,), (xdot,) = primals, tangents
    return CheckpointName(self.name, self.in_avals[0])(x), xdot

  def vjp_fwd(self, _nzs_in, x):  # type: ignore
    return CheckpointName(self.name, self.in_avals[0])(x), None

  def vjp_bwd_retval(self, _, g):
    return g,

  def lin(self, nzs_in, x):  # type: ignore
    return CheckpointName(self.name, self.in_avals[0])(x), None

  def linearized(self, _, g):  # type: ignore
    return g

  def batch(self, axis_data, args, dims):
    (x,), (d,) = args, dims
    return CheckpointName(self.name, typeof(x))(x), d

class CheckpointNameFwd(HiPrim):
  name: str

  def __init__(self, name, aval):
    self.in_avals = aval,
    self.out_aval = aval
    self.params = dict(name=name)
    super().__init__()

  def expand(self, x):  # pyrefly: ignore[bad-override]
    return x

  def remat(self, trace, x):  # pyrefly: ignore[bad-override]
    policy = trace.policy
    x = CheckpointNameFwd(self.name, self.in_avals[0])(x)
    if policy is None:
      return x, (), lambda _, x: x  # full remat
    case = pe.ensure_enum(policy(name_p, self.in_avals[0], name=self.name))
    if isinstance(case, pe.SaveableType):
      x = remat_reduce_precision(x)
      return x, x, lambda x, _: x
    elif isinstance(case, pe.Offloadable):
      x = remat_reduce_precision(x)
      x_host = api.device_put(x, core.mem_kind_to_space(case.dst),
                              may_alias=False)
      src_space = core.mem_kind_to_space(case.src)
      return x, x_host, lambda x_host, _: api.device_put(x_host, src_space, may_alias=False)
    else:
      return x, (), lambda _, x: x  # full remat

  def jvp(self, primals, tangents):
    (x,), (xdot,) = primals, tangents
    return CheckpointNameFwd(self.name, self.in_avals[0])(x), xdot

  def vjp_fwd(self, _nzs_in, x):  # type: ignore
    return CheckpointNameFwd(self.name, self.in_avals[0])(x), None

  def vjp_bwd_retval(self, _, g):
    return g,

  def lin(self, nzs_in, x):  # type: ignore
    return CheckpointNameFwd(self.name, self.in_avals[0])(x), None

  def linearized(self, _, g):  # type: ignore
    return g

  def batch(self, axis_data, args, dims):
    (x,), (d,) = args, dims
    return CheckpointNameFwd(self.name, typeof(x))(x), d

class PrimalLeftTangentRight(HiPrim):
  def __init__(self, aval_x, aval__x):
    self.in_avals = aval_x, aval__x
    self.out_aval = aval_x
    self.params = {}
    super().__init__()

  def expand(self, x, _x):  # pyrefly: ignore[bad-override]
    return x

  def lin(self, nzs_in, x, _x):  # type: ignore
    return x, None, nzs_in[1]

  def linearized(self, _, xdot, _xdot):  # type: ignore
    return _xdot

  def vjp_fwd(self, nzs_in, x, _x):  # type: ignore
    return x, None, nzs_in[1]

  def vjp_bwd_retval(self, _, g):
    return None, g

  def jvp(self, primals, tangents):
    assert False

  def batch(self, axis_data, args, dims):
    (x, _x), (d1, d2) = args, dims
    assert d1 == d2
    return PrimalLeftTangentRight(typeof(x), typeof(_x))(x, _x), d1

def primal_left_tangent_right(x, _x):
  return PrimalLeftTangentRight(typeof(x), typeof(_x))(x, _x)
